from __future__ import annotations

import json
import py_compile
import re
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deals_store import apply_curator_summary, compute_deals_fingerprint, ensure_deals_metadata
from evaluator import (
    ComponentDeal,
    ComponentValuation,
    CuratorSummary,
    DealLiquidityTag,
    EvaluationResult,
    PCDeal,
    TopPick,
    _build_cached_system_instruction,
    _build_thinking_config,
    _with_thinking_level,
)
from geo_cz import estimate_travel_from_prague
from monitor import format_liquidity_context_for_curator, save_seen_summary_for_dashboard
from notifier import build_html_email, build_plain_text
from price_guide import (
    _czech_sales_for_catalog_item,
    lookup_guide_price_for_canonical,
    normalize_and_dedupe_items,
)
from scrapers import Listing
from scrapers.aukro import AukroClient
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price
from scrapers.filters import get_junk_reason
from scrapers.market_prices import (
    _BucketData,
    _SoldSample,
    _UnsoldSample,
    annotate_aukro_rows_with_price_context,
    compile_aukro_bucket_stats,
)
from scrapers.policy import has_structural_bundle_plus, is_external_or_non_nvme_ssd, is_in_price_guide_scope
from scrapers.proxy_pool import parse_proxy_env
from scrapers.sbazar import _infer_kind_and_component, _parse_sbazar_price
from velocity_tracker import export_velocity_stats_summary, format_velocity_history_for_prompt, update_velocity_history


class TestSyntaxAllModules(unittest.TestCase):
    def test_all_python_files_compile_and_dead_code_removed(self) -> None:
        root = Path(__file__).resolve().parent.parent
        py_files = [
            p
            for p in root.rglob("*.py")
            if ".git" not in p.parts and ".venv" not in p.parts and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 10)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)
        # Verify dead legacy module & dead playwright dependency stay removed
        self.assertFalse((root / "bazos_tracker.py").exists())
        req_text = (root / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("playwright", req_text)
        # Also verify top-level monitor module imports cleanly
        import monitor  # noqa: F401
        self.assertTrue(callable(monitor.main))

    def test_persisted_json_and_dashboard_js_valid(self) -> None:
        root = Path(__file__).resolve().parent.parent
        json_files = [
            "market_prices.json",
            "docs/market_prices.json",
            "price_history.json",
            "docs/deals.json",
            "docs/market_stats.json",
            "docs/seen_summary.json",
            "seen.json",
        ]
        for rel in json_files:
            p = root / rel
            if not p.exists():
                continue
            raw_bytes = p.read_bytes()
            self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}")
            json.loads(raw_bytes.decode("utf-8"))

        # Verify cleaned data invariants on disk
        mp = json.loads((root / "market_prices.json").read_text(encoding="utf-8"))
        for k in mp.get("items", {}):
            self.assertEqual(k, k.strip(), f"Trailing whitespace key in market_prices.json: {k!r}")

        ph = json.loads((root / "price_history.json").read_text(encoding="utf-8"))
        self.assertFalse(
            any(k.startswith("aukro:") for k in ph.get("listings", {})),
            "Legacy aukro: keys must not remain in price_history.json",
        )

        ms = json.loads((root / "docs/market_stats.json").read_text(encoding="utf-8"))
        for r in ms.get("aukro_comps", []):
            if r.get("q1") is not None and r.get("median") is not None and r.get("q3") is not None:
                self.assertLessEqual(r["q1"], r["median"], f"Q1 > median in {r['name']}")
                self.assertLessEqual(r["median"], r["q3"], f"median > Q3 in {r['name']}")

        # Syntax-check inline JS inside docs/index.html when node is available (GitHub Actions runner)
        node_bin = shutil.which("node")
        html_path = root / "docs/index.html"
        if node_bin and html_path.exists():
            html_text = html_path.read_text(encoding="utf-8")
            m = re.search(r"<script>([\s\S]*)</script>", html_text)
            self.assertIsNotNone(m, "Missing <script> block in docs/index.html")
            assert m is not None
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(m.group(1))
                tmp_js = Path(tf.name)
            try:
                proc = subprocess.run([node_bin, "--check", str(tmp_js)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"docs/index.html JS syntax error:\n{proc.stderr}")
            finally:
                tmp_js.unlink(missing_ok=True)


class TestCanonicalClassifierAndPolicy(unittest.TestCase):
    def test_gpu_disambiguation(self) -> None:
        cases = [
            ("ASUS TUF RTX 4070 Ti Super 16GB OC", "gpu", "RTX 4070 Ti Super 16GB"),
            ("GIGABYTE GeForce RTX 4070 Ti EAGLE OC 12G", "gpu", "RTX 4070 Ti 12GB"),
            ("MSI GeForce RTX 4070 SUPER GAMING X SLIM", "gpu", "RTX 4070 Super 12GB"),
            ("MSI RTX 4070 GAMING X TRIO 12GB", "gpu", None),  # Plain 4070 is outside target tier
            ("INNO3D GeForce RTX 4080 SUPER X3 16 GB", "gpu", "RTX 4080 Super 16GB"),
            ("INNO3D GeForce RTX 4080 iChill X3 16GB", "gpu", "RTX 4080 16GB"),
            ("Gainward GeForce RTX 5070 Ti Phoenix-S 16G", "gpu", "RTX 5070 Ti 16GB"),
            ("ASUS Prime GeForce RTX 5070 12GB", "gpu", "RTX 5070 12GB"),
            ("Sapphire Pulse AMD Radeon RX 7900 XT 20GB", "gpu", "RX 7900 XT 20GB"),
            ("Sapphire Nitro+ RX 7900 XTX 24GB", "gpu", "RX 7900 XTX 24GB"),
            ("PowerColor Hellhound RX 9070 XT 16GB", "gpu", "RX 9070 XT 16GB"),
            ("ASUS Dual RX 9070 16GB", "gpu", "RX 9070 16GB"),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)

    def test_gpu_rejections_custom_loop_and_structural_bundles(self) -> None:
        rejected = [
            ("Vyměním RTX 4080 za RTX 4090 s doplatkem", "gpu"),
            ("RTX 4070 Super (výkonnější než RTX 3080)", "gpu"),
            ("Vodní blok EKWB pro RTX 4090", "gpu"),
            ("INNO3D RTX 4090 iCHILL FROSTBITE 24GB", "gpu"),
            ("ASUS TUF RTX 4080 16GB s vodním blokem EK", "gpu"),
            ("Grafická karta Repasované - GIGABYTE RTX 4080", "gpu"),
            ("ASUS RTX 4080 16GB nefunkční na díly", "gpu"),
            ("Prázdná krabice od RTX 5090", "gpu"),
            ("Koupím RTX 5080 do 30 000 Kč", "gpu"),
            ("Herní PC s RTX 4080 Super a Ryzen 7800X3D", "gpu"),
            ("Ryzen 7 9800X3D + NZXT Kraken Elite 280", "cpu"),
            ("ASRock B850 Pro RS + Arctic Freezer + skříň", "motherboard"),
        ]
        for title, hint in rejected:
            with self.subTest(title=title):
                self.assertIsNone(classify_component_title(title, category_hint=hint))

        # Benign '+' attributes must NOT be flagged as multi-item bundles
        self.assertTrue(has_structural_bundle_plus("Ryzen 7 9800X3D + NZXT Kraken 280"))
        self.assertFalse(has_structural_bundle_plus("ASRock B650M-HDV/M.2 + WiFi 6E"))
        self.assertFalse(has_structural_bundle_plus("ASUS TUF RTX 4080 + krabice + záruka"))
        self.assertFalse(has_structural_bundle_plus("Sapphire Nitro+ RX 7900 XTX 24GB"))

    def test_cpu_disambiguation_and_no_gpu_collision(self) -> None:
        cases = [
            ("AMD Ryzen 9 9950X3D BOX záruka Alza", "cpu", "Ryzen 9 9950X3D"),
            ("AMD Ryzen 9 9950X AM5", "cpu", "Ryzen 9 9950X"),
            ("AMD Ryzen 9 9900X", "cpu", "Ryzen 9 9900X"),
            ("AMD Ryzen 7 9800X3D", "cpu", "Ryzen 7 9800X3D"),
            ("AMD Ryzen 7 9700X", "cpu", "Ryzen 7 9700X"),
            ("AMD Ryzen 5 9600X", "cpu", "Ryzen 5 9600X"),
            ("AMD Ryzen 9 7900X3D", "cpu", "Ryzen 9 7900X3D"),
            ("AMD Ryzen 9 7900 (v záruce)", "cpu", "Ryzen 9 7900 / 7900X"),
            ("Intel Core Ultra 7 265KF nový", "cpu", "Intel Core Ultra 7 265K / 265KF"),
            ("Intel Core Ultra 9 285K", "cpu", "Intel Core Ultra 9 285K"),
            # No-hint RX 7900 XT must classify as GPU, NEVER as Ryzen 7900 CPU
            ("Sapphire Pulse RX 7900 XT 20GB", "", "RX 7900 XT 20GB"),
            # Combo with motherboard must be rejected from standalone CPU stats
            ("AMD Ryzen 7 7800X3D + deska ASUS B650", "cpu", None),
            ("Ryzen 7 7800X3D nebo 9800X3D", "cpu", None),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)

    def test_ram_desktop_vs_sodimm_and_capacity(self) -> None:
        cases = [
            ("Kingston FURY Beast 64GB (2x32GB) DDR5 6000MHz CL30", "ram", "DDR5 64GB (desktop)"),
            ("Corsair Vengeance 32GB KIT DDR5 6000 CL36", "ram", "DDR5 32GB (desktop)"),
            ("Crucial 16GB DDR5 5600MHz desktop DIMM", "ram", "DDR5 16GB (desktop)"),
            ("Crucial Pro 96GB (2x48GB) DDR5 5600MHz", "ram", "DDR5 96GB (desktop)"),
            # Must reject laptop SO-DIMM, ECC, DDR4, and multi-capacity ads
            ("KIT SO-DIMM DDR5 6400 32GB CL38 (2x16GB)", "ram", None),
            ("Kingston FURY SO-DIMM 64GB DDR5 do notebooku", "ram", None),
            ("Serverová ECC RDIMM 64GB DDR5", "ram", None),
            ("Paměti DDR5 32GB a 64GB kity", "ram", None),
            ("Kingston Fury 64GB DDR4 3600MHz", "ram", None),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)
                if res:
                    self.assertEqual(res.max_age_days, 45)

    def test_ssd_qlc_vs_tlc_vs_unknown_and_sata_or_external(self) -> None:
        cases = [
            ("Samsung 990 PRO 2TB NVMe M.2", "ssd", "NVMe M.2 2TB (kvalitní 3D TLC)"),
            ("WD Black SN850X 1TB M.2 NVMe", "ssd", "NVMe M.2 1TB (kvalitní 3D TLC)"),
            ("Kingston NV3 1TB NVMe M.2", "ssd", "NVMe M.2 1TB (entry / QLC)"),
            ("WD Black SN850X 4TB M.2 NVMe", "ssd", "NVMe M.2 4TB (kvalitní 3D TLC)"),
            ("ADATA Legend 860 2TB NVMe M.2", "ssd", "NVMe M.2 2TB (entry / QLC)"),
            ("Kingston NV3 2TB M.2 PCIe 4.0", "ssd", "NVMe M.2 2TB (entry / QLC)"),
            ("NVMe M.2 SSD 2TB bez modelu", "ssd", "NVMe M.2 2TB (směs)"),
            ('WD Blue SA510 4TB 2.5" SATA SSD', "ssd", None),
            ("Samsung T9 Portable Externí SSD 4TB", "ssd", None),
            ("Samsung T9 SSD 4TB – NOVÝ, nerozbalený", "ssd", None),
            ("Crucial X10 Pro 4TB USB-C SSD", "ssd", None),
            ("SSD NVMe 1TB a 2TB", "ssd", None),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)
        self.assertTrue(is_external_or_non_nvme_ssd("Samsung T9 SSD 4TB – NOVÝ"))
        self.assertFalse(is_external_or_non_nvme_ssd("Samsung 990 PRO 4TB NVMe M.2"))

    def test_motherboard_classification(self) -> None:
        self.assertEqual(
            classify_component_title("ASRock B850 Pro RS WiFi AM5", "motherboard").canonical_key,
            "AM5 B650/B850 deska",
        )
        self.assertEqual(
            classify_component_title("ASUS ROG Crosshair X870E HERO AM5", "motherboard").canonical_key,
            "AM5 X670/X870 deska",
        )
        self.assertEqual(
            classify_component_title("MSI MAG Z890 TOMAHAWK WIFI LGA 1851", "motherboard").canonical_key,
            "LGA 1851 B860/Z890 deska",
        )


class TestPriceStatsAukroCompsAndSanity(unittest.TestCase):
    def test_iqr_drops_broken_outlier_and_quantiles_always_monotone(self) -> None:
        self.assertFalse(is_sane_price("RTX 4080 16GB", 4899))
        self.assertTrue(is_sane_price("RTX 4080 16GB", 18200))

        # Test strict monotonicity Q1 <= weighted_median <= Q3 across tricky N=1,2,3,5,6 samples
        sample_sets = [
            [(18200, 1.0)],
            [(18201, 2.0), (20000, 45.0)],  # Exact historical RTX 4080 inversion case
            [(2900, 45.0), (3400, 2.0)],    # Exact historical AM5 X670/X870 inversion case
            [(5905, 1.0), (10100, 50.0)],   # Exact historical Ryzen 9 7950X3D inversion case
            [(4899, 55.0), (18200, 12.0), (19000, 5.0), (19500, 3.0), (20000, 25.0), (20500, 40.0)],
        ]
        for samples in sample_sets:
            with self.subTest(samples=samples):
                stats = compute_price_stats(samples)
                self.assertIsNotNone(stats)
                assert stats is not None
                self.assertLessEqual(stats.q1, stats.weighted_median)
                self.assertLessEqual(stats.weighted_median, stats.q3)

    def test_single_window_str_and_overpriced_str_annotation(self) -> None:
        # 4 sales <= 30d + 1 old sale > 30d, plus 2 unsold <= 30d + 5 old unsold > 30d:
        # Window MUST lock to <= 30d for BOTH sold and unsold -> 4 / (4 + 2) = 67% STR!
        bucket = _BucketData(
            canonical_key="RTX 5070 12GB",
            category="gpu",
            max_age_days=60,
            sold=[
                _SoldSample("1", "MSI RTX 5070", 17500, 3.0, "2026-12-17", "aukce", 5),
                _SoldSample("2", "ASUS RTX 5070", 18000, 8.0, "2026-12-12", "Kup teď", 1),
                _SoldSample("3", "Gigabyte RTX 5070", 18500, 15.0, "2026-12-05", "aukce", 4),
                _SoldSample("4", "Gainward RTX 5070", 19000, 25.0, "2026-11-25", "Kup teď", 1),
                _SoldSample("5", "Old RTX 5070", 21000, 45.0, "2026-11-05", "Kup teď", 1),
            ],
            unsold=[
                _UnsoldSample(19500, 10.0),
                _UnsoldSample(20500, 20.0),
                _UnsoldSample(17000, 42.0),  # > 30d -> must NOT pollute <= 30d min_unsold or count
                _UnsoldSample(22000, 50.0),
            ],
        )
        overpriced_bucket = _BucketData(
            canonical_key="RTX 4070 Super 12GB",
            category="gpu",
            max_age_days=60,
            sold=[],
            unsold=[_UnsoldSample(19490, 5.0), _UnsoldSample(21000, 12.0)],
        )
        _, _, rows = compile_aukro_bucket_stats(
            {"RTX 5070 12GB": bucket, "RTX 4070 Super 12GB": overpriced_bucket}
        )
        by_name = {r["name"]: r for r in rows}
        r5070 = by_name["RTX 5070 12GB"]
        self.assertEqual(r5070["window"], "≤30 dní")
        self.assertEqual(r5070["sold_count"], 4)
        self.assertEqual(r5070["unsold_count"], 2)
        self.assertEqual(r5070["str_pct"], 67)
        self.assertEqual(r5070["min_unsold_czk"], 19500)

        annotated = annotate_aukro_rows_with_price_context(
            rows,
            lambda k: {"RTX 5070 12GB": 18500, "RTX 4070 Super 12GB": 14000}.get(k),
        )
        ann_map = {r["name"]: r for r in annotated}
        self.assertTrue(ann_map["RTX 4070 Super 12GB"]["str_overpriced_only"])
        self.assertFalse(ann_map["RTX 5070 12GB"]["str_overpriced_only"])


class TestSbazarParserAndVelocityTracker(unittest.TestCase):
    def test_sbazar_kind_and_price_parsing(self) -> None:
        self.assertEqual(_infer_kind_and_component("Herní PC | Ryzen 7 9800X3D, RTX 4080 Super", 68), ("pc", ""))
        self.assertEqual(_infer_kind_and_component("ASUS ROG Strix RTX 4080 16GB GDDR6X", 68), ("component", "gpu"))
        self.assertEqual(_infer_kind_and_component("Samsung 990 PRO 2TB NVMe M.2", 144), ("component", "ssd"))
        self.assertEqual(_infer_kind_and_component("Kingston Fury 64GB DDR5 6000 CL30", 57), ("component", "ram"))
        self.assertEqual(_parse_sbazar_price({"price": 24500, "price_by_agreement": False}), ("24 500 Kč", 24500))
        self.assertEqual(_parse_sbazar_price({"price": 1, "price_by_agreement": True}), ("Dohodou", None))

    def test_two_portal_velocity_strips_aukro_and_exports_raw_items(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        # Seed a legacy aukro: entry to ensure update_velocity_history strips it cleanly
        history: dict = {
            "updated_at": None,
            "listings": {
                "aukro:legacy": {
                    "source": "Aukro",
                    "canonical_key": "RTX 5070 Ti 16GB",
                    "category": "gpu",
                    "last_price": 30000,
                    "status": "active",
                    "first_seen": t0.isoformat(),
                    "last_seen": t0.isoformat(),
                }
            },
        }

        observed_day0 = {
            "bazos:1": {
                "id": "bazos:1",
                "source": "Bazoš",
                "url": "https://pc.bazos.cz/inzerat/1/a.php",
                "title": "MSI RTX 5070 Ti 16GB Gaming",
                "price_czk": 27000,
                "component_type": "gpu",
            },
            "sbazar:2": {
                "id": "sbazar:2",
                "source": "Sbazar",
                "url": "https://www.sbazar.cz/inzerat/2-rtx-5070-ti",
                "title": "Gainward RTX 5070 Ti 16GB Phoenix",
                "price_czk": 28000,
                "component_type": "gpu",
            },
            "bazos:3": {
                "id": "bazos:3",
                "source": "Bazoš",
                "url": "https://pc.bazos.cz/inzerat/3/b.php",
                "title": "ASUS TUF RTX 5070 Ti 16GB OC",
                "price_czk": 34500,
                "component_type": "gpu",
            },
            "aukro:999": {
                "id": "aukro:999",
                "source": "Aukro",
                "url": "https://aukro.cz/rtx-5070-ti-999",
                "title": "ASUS TUF RTX 5070 Ti 16GB OC",
                "price_czk": 31000,
                "component_type": "gpu",
            },
        }
        update_velocity_history(history, observed_day0, now_utc=t0, status_checker=lambda *_: "alive")
        self.assertEqual(len(history["listings"]), 3)
        self.assertNotIn("aukro:legacy", history["listings"])
        self.assertNotIn("aukro:999", history["listings"])

        # Day 2: bazos:1 and sbazar:2 disappear (deleted -> fast_sale)
        t2 = t0 + timedelta(days=2)
        update_velocity_history(
            history,
            {"bazos:3": observed_day0["bazos:3"]},
            now_utc=t2,
            status_checker=lambda *_: "gone",
        )
        self.assertEqual(history["listings"]["bazos:1"]["status"], "fast_sale")
        self.assertEqual(history["listings"]["sbazar:2"]["status"], "fast_sale")

        # Day 15: bazos:3 is still listed -> stale_unsold ceiling!
        t15 = t0 + timedelta(days=15)
        update_velocity_history(
            history,
            {"bazos:3": observed_day0["bazos:3"]},
            now_utc=t15,
            status_checker=lambda *_: "alive",
        )
        self.assertTrue(history["listings"]["bazos:3"]["is_stale_unsold"])

        # Day 16: seller drops bazos:3 price by >3% -> stale flag resets so lower price isn't falsely a ceiling!
        t16 = t0 + timedelta(days=16)
        discounted_bazos = {**observed_day0["bazos:3"], "price_czk": 29500}
        update_velocity_history(
            history,
            {"bazos:3": discounted_bazos},
            now_utc=t16,
            status_checker=lambda *_: "alive",
        )
        self.assertFalse(history["listings"]["bazos:3"]["is_stale_unsold"])
        # Restore stale flag at original price for summary check below
        history["listings"]["bazos:3"]["is_stale_unsold"] = True
        history["listings"]["bazos:3"]["last_price"] = 34500

        txt, counts = format_velocity_history_for_prompt(history, now_utc=t15)
        self.assertEqual(counts.get("RTX 5070 Ti 16GB"), 2)
        self.assertIn("[Bazoš]", txt)
        self.assertIn("[Sbazar]", txt)
        self.assertIn("27 000", txt)
        self.assertIn("34 500", txt)
        self.assertIn("neprodáno ≥14d", txt)

        summary = export_velocity_stats_summary(history, now_utc=t15)
        self.assertEqual(summary["total_tracked"], 3)
        self.assertEqual(summary["counts_by_source"], {"Bazoš": 2, "Sbazar": 1})
        self.assertEqual(summary["counts_by_status"]["fast_sale"], 2)
        self.assertEqual(summary["counts_by_status"]["stale_unsold"], 1)
        self.assertEqual(len(summary["rows"]), 1)
        self.assertEqual(summary["rows"][0]["min_stale_czk"], 34500)
        self.assertEqual(len(summary["items"]), 3)

        # Day 70: closed entries >60 days old are pruned automatically
        t70 = t0 + timedelta(days=70)
        update_velocity_history(history, {}, now_utc=t70, status_checker=lambda *_: "alive")
        self.assertNotIn("bazos:1", history["listings"])
        self.assertNotIn("sbazar:2", history["listings"])


class TestPriceGuideGeoFiltersAndNotifier(unittest.TestCase):
    def test_filters_scope_nvme_ram_and_custom_loop(self) -> None:
        ram_16 = Listing(id="b:1", source="Bazoš", kind="component", component_type="ram", title="Kingston Fury 16GB DDR5 6000", price_raw="1 Kč", location="", url="")
        ram_8 = Listing(id="b:2", source="Bazoš", kind="component", component_type="ram", title="Crucial 8GB DDR5 4800", price_raw="500 Kč", location="", url="")
        ssd_1tb = Listing(id="b:3", source="Bazoš", kind="component", component_type="ssd", title="Samsung 990 PRO 1TB NVMe M.2", price_raw="1500 Kč", location="", url="", description="1TB NVMe")
        ssd_512 = Listing(id="b:4", source="Bazoš", kind="component", component_type="ssd", title="Samsung 980 512GB NVMe M.2", price_raw="800 Kč", location="", url="", description="512GB")
        ssd_sata = Listing(id="b:5", source="Bazoš", kind="component", component_type="ssd", title='Crucial MX500 2TB 2.5" SSD', price_raw="2000 Kč", location="", url="", description="2TB")
        ssd_ext = Listing(id="b:6", source="Bazoš", kind="component", component_type="ssd", title="Samsung T9 SSD 4TB – NOVÝ, nerozbalený", price_raw="10900 Kč", location="", url="", description="Externí USB-C disk")
        gpu_wb = Listing(id="b:7", source="Bazoš", kind="component", component_type="gpu", title="INNO3D RTX 4090 iCHILL FROSTBITE 24GB", price_raw="36000 Kč", location="", url="")
        self.assertIsNone(get_junk_reason(ram_16, check_description=True))
        self.assertEqual(get_junk_reason(ram_8, check_description=True), "RAM < 16GB")
        self.assertIsNone(get_junk_reason(ssd_1tb, check_description=True))
        self.assertEqual(get_junk_reason(ssd_512, check_description=True), "SSD < 1TB")
        self.assertEqual(get_junk_reason(ssd_sata, check_description=True), "HDD/SATA/external non-NVMe")
        self.assertEqual(get_junk_reason(ssd_ext, check_description=True), "HDD/SATA/external non-NVMe")
        self.assertEqual(get_junk_reason(gpu_wb, check_description=True), "custom-loop waterblock GPU")

    def test_price_guide_dedup_scope_gate_and_keywords(self) -> None:
        raw_items = {
            "DDR5 32GB (2x16GB 6000 CL30)": {
                "name": "DDR5 32GB (2x16GB 6000 CL30)",
                "category": "ram",
                "price_warranty_czk": 9000,
                "price_no_warranty_czk": 8200,
                "updated_at": "2026-12-19T10:00:00+01:00",
                "keywords": ["32gb"],
            },
            "DDR5 32GB (2x16GB 6000 CL30) ": {
                "name": "DDR5 32GB (2x16GB 6000 CL30) ",
                "category": "ram",
                "price_warranty_czk": 10200,
                "price_no_warranty_czk": 9300,
                "updated_at": "2026-12-20T00:56:00+01:00",
                "keywords": ["32gb"],
            },
            "AM5 střední deska (B650 ATX / B650E / B850 — TUF, Pro RS, Tomahawk) ": {
                "name": "AM5 střední deska (B650 ATX / B650E / B850 — TUF, Pro RS, Tomahawk) ",
                "category": "motherboard",
                "price_warranty_czk": 3100,
                "price_no_warranty_czk": 2500,
                "updated_at": "2026-12-20T00:56:00+01:00",
                "keywords": ["am5", "edn", "b650"],
            },
            "DDR5 16GB SO-DIMM (5600 MHz, notebooková)": {
                "name": "DDR5 16GB SO-DIMM (5600 MHz, notebooková)",
                "category": "ram",
                "price_warranty_czk": 4500,
                "price_no_warranty_czk": 3800,
                "updated_at": "2026-12-20T01:38:00+01:00",
            },
            "Externí USB SSD 4TB (2000 MB/s)": {
                "name": "Externí USB SSD 4TB (2000 MB/s)",
                "category": "ssd",
                "price_warranty_czk": 12000,
                "price_no_warranty_czk": 10000,
                "updated_at": "2026-12-20T01:38:00+01:00",
            },
            "AMD EPYC 4245P (AM5)": {
                "name": "AMD EPYC 4245P (AM5)",
                "category": "cpu",
                "price_warranty_czk": 5500,
                "price_no_warranty_czk": 4800,
                "updated_at": "2026-12-20T00:56:00+01:00",
            },
        }
        cleaned = normalize_and_dedupe_items(raw_items)
        self.assertEqual(len(cleaned), 2)
        self.assertIn("DDR5 32GB (2x16GB 6000 CL30)", cleaned)
        self.assertEqual(cleaned["DDR5 32GB (2x16GB 6000 CL30)"]["price_warranty_czk"], 10200)
        mb_entry = cleaned["AM5 střední deska (B650 ATX / B650E / B850 — TUF, Pro RS, Tomahawk)"]
        self.assertNotIn("edn", mb_entry["keywords"])
        self.assertIn("b850", mb_entry["keywords"])
        self.assertFalse(is_in_price_guide_scope("Samsung 870 QVO 8TB SATA SSD", "ssd"))
        self.assertEqual(
            lookup_guide_price_for_canonical("DDR5 32GB (desktop)", {"items": cleaned}),
            10200,
        )

    def test_geo_cz_travel_estimator_and_no_substring_collision(self) -> None:
        praha = estimate_travel_from_prague("Praha 5, 150 00")
        trutnov = estimate_travel_from_prague("Trutnov, 541 01")
        kostelec = estimate_travel_from_prague("Kostelec nad Černými lesy, Praha-východ")
        frenstat = estimate_travel_from_prague("Frenštát pod Radhoštěm, Nový Jičín")
        ostrava = estimate_travel_from_prague("Ostrava, 700 30")

        assert praha and trutnov and kostelec and frenstat and ostrava
        self.assertEqual(praha.distance_km, 0)
        self.assertEqual(praha.fuel_roundtrip_czk, 0)
        self.assertEqual(trutnov.distance_km, 150)
        self.assertEqual(trutnov.fuel_roundtrip_czk, 1050)
        self.assertEqual(kostelec.distance_km, 35)
        # Critical regression test: "Nový Jičín" must NEVER match shorter "Jičín" (95 km)!
        self.assertGreaterEqual(frenstat.distance_km, 340)
        self.assertEqual(ostrava.distance_km, 375)
        self.assertIsNone(estimate_travel_from_prague("Neuvedena"))

    def test_ensure_deals_metadata_and_seen_summary_export(self) -> None:
        deals_data = {
            "pc_deals": [
                {"id": "bazos:1", "listed_price": "35 000 Kč", "location": "Trutnov, 541 01", "current_price_czk": None}
            ],
            "component_deals": [],
        }
        ensure_deals_metadata(deals_data)
        d = deals_data["pc_deals"][0]
        self.assertEqual(d["current_price_czk"], 35000)
        self.assertEqual(d["travel_km"], 150)
        self.assertEqual(d["travel_fuel_czk"], 1050)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "seen_summary.json"
            save_seen_summary_for_dashboard(
                {
                    "bazos:1": {"price": 35000, "last_seen": "2026-12-20T18:00:00+01:00", "title": "Herní PC", "emailed": True, "emailed_price": 35000},
                    "sbazar:2": {"price": None, "last_seen": "2026-12-20T17:00:00+01:00", "title": "Dohodou PC", "emailed": False, "emailed_price": None},
                },
                path=out_path,
            )
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["total"], 2)
            self.assertEqual(payload["emailed_count"], 1)
            self.assertEqual(payload["null_price_count"], 1)
            self.assertEqual(payload["counts_by_source"]["Bazoš"], 1)
            self.assertEqual(payload["counts_by_source"]["Sbazar"], 1)

    def test_proxy_env_parsing_and_normalization(self) -> None:
        raw = "socks5://1.2.3.4:1080,\nhttp://5.6.7.8:3128; socks5h://1.2.3.4:1080  socks5://9.9.9.9:1080"
        self.assertEqual(
            parse_proxy_env(raw),
            ["socks5h://1.2.3.4:1080", "http://5.6.7.8:3128", "socks5h://9.9.9.9:1080"],
        )

    def test_low_liquidity_mapping(self) -> None:
        counts = {"DDR5 16GB (desktop)": 5, "DDR5 32GB (desktop)": 7, "DDR5 64GB (desktop)": 4, "DDR5 96GB (desktop)": 0, "RTX 5090 32GB": 1}
        self.assertEqual(_czech_sales_for_catalog_item("DDR5 16GB (1x16GB / 2x8GB desktop)", counts), 5)
        self.assertEqual(_czech_sales_for_catalog_item("DDR5 32GB (2x16GB 6000 CL30)", counts), 7)
        self.assertEqual(_czech_sales_for_catalog_item("DDR5 64GB (2x32GB 6000 CL30)", counts), 4)
        self.assertEqual(_czech_sales_for_catalog_item("DDR5 96GB (2x48GB 6000 CL30)", counts), 0)
        self.assertEqual(_czech_sales_for_catalog_item("RTX 5090 32GB", counts), 1)

    def test_curator_fingerprint_and_top_pick_stamping(self) -> None:
        deals_data = {
            "pc_deals": [
                {"id": "bazos:10", "listed_price": "40 000 Kč", "total_min_czk": 48000, "total_max_czk": 52000},
                {"id": "bazos:20", "listed_price": "50 000 Kč", "total_min_czk": 54000, "total_max_czk": 56000},
            ],
            "component_deals": [
                {"id": "aukro:30", "listed_price": "12 000 Kč", "estimated_market_min_czk": 15000, "estimated_market_max_czk": 16000},
            ],
        }
        fp1 = compute_deals_fingerprint(deals_data)
        fp2 = compute_deals_fingerprint(deals_data)
        self.assertEqual(fp1, fp2)

        summary = CuratorSummary(
            pc_summary="Nejlepší je bazos:10 přímo v Praze.",
            pc_top_picks=[TopPick(id="bazos:10", reason="Praha, +8–12 tis. Kč bez práce.")],
            component_summary="Aukro:30 má Ochranu kupujících a rychlý zisk.",
            component_top_picks=[TopPick(id="aukro:30", reason="Aukro ochrana + 20% marže.")],
            liquidity_backfill=[
                DealLiquidityTag(id="bazos:10", liquidity="high", liquidity_note="Čistá sestava v Praze, rychlý prodej.", verification_risk="low"),
                DealLiquidityTag(id="aukro:30", liquidity="low", liquidity_note="Nízké STR 12 %.", verification_risk="high"),
            ],
        )
        deals_data["pc_deals"][1]["liquidity"] = "medium"
        deals_data["pc_deals"][1]["liquidity_note"] = "Stávající Phase 2 odhad."
        apply_curator_summary(deals_data, summary, fp1)
        self.assertTrue(deals_data["pc_deals"][0]["is_top_pick"])
        self.assertFalse(deals_data["pc_deals"][1]["is_top_pick"])
        self.assertTrue(deals_data["component_deals"][0]["is_top_pick"])
        self.assertEqual(deals_data["pc_deals"][0]["liquidity"], "high")
        self.assertEqual(deals_data["pc_deals"][1]["liquidity"], "medium")
        self.assertEqual(deals_data["component_deals"][0]["liquidity"], "low")
        self.assertEqual(deals_data["component_deals"][0]["verification_risk"], "high")
        self.assertEqual(deals_data["executive_summary"]["deals_fingerprint"], fp1)

        deals_data["pc_deals"][0]["listed_price"] = "38 000 Kč"
        self.assertNotEqual(compute_deals_fingerprint(deals_data), fp1)

    def test_thinking_level_and_cached_system_instruction(self) -> None:
        from google.genai import types

        tc_neon = _build_thinking_config("gemini-4-neon", "medium")
        tc_helium = _build_thinking_config("gemini-helium", "medium")
        tc_default = _build_thinking_config("gemini-4-neon", None)
        self.assertIsNotNone(tc_neon)
        self.assertIsNotNone(tc_helium)
        self.assertIsNone(tc_default)

        base_cfg = types.GenerateContentConfig(
            system_instruction=_build_cached_system_instruction("SYS_PROMPT", "MARKET_CTX_DATA"),
            temperature=0.0,
        )
        self.assertIn("SYS_PROMPT", base_cfg.system_instruction)
        self.assertIn("MARKET_CTX_DATA", base_cfg.system_instruction)
        med_cfg = _with_thinking_level(base_cfg, "gemini-4-neon", "medium")
        self.assertIsNotNone(med_cfg.thinking_config)
        # Curator uses thinking_level=None -> preserves default (thinking_config stays None)
        curator_cfg = _with_thinking_level(base_cfg, "gemini-4-neon", None)
        self.assertIsNone(curator_cfg.thinking_config)

    def test_liquidity_context_overpriced_warning_and_aukro_404_proxy_safe(self) -> None:
        import requests as req

        ctx = format_liquidity_context_for_curator(
            aukro_rows=[
                {
                    "name": "RTX 5070 Ti 16GB",
                    "str_pct": 64,
                    "sold_count": 7,
                    "unsold_count": 4,
                    "window": "≤30 dní",
                },
                {
                    "name": "RTX 4070 Super 12GB",
                    "str_pct": 0,
                    "sold_count": 0,
                    "unsold_count": 11,
                    "min_unsold_czk": 19490,
                    "window": "≤60 dní",
                },
            ],
            velocity_history={"listings": {}},
            price_guide={"items": {"RTX 4070 Super 12GB": {"price_warranty_czk": 14000}}},
        )
        self.assertIn("RTX 5070 Ti 16GB", ctx)
        self.assertIn("STR 64%", ctx)
        self.assertIn("PŘESTŘELENÉ NABÍDKY", ctx)

        # Verify HTTP 404 from Aukro does NOT rotate/blacklist a working proxy
        client = AukroClient()
        try:
            client.proxy_list = ["http://1.2.3.4:8080", "http://5.6.7.8:8080"]
            client._proxy_index = 0
            client.proxy_url = "http://1.2.3.4:8080"

            class _Fake404:
                status_code = 404
                text = "Not Found"

            rotated = {"called": False}
            client._rotate_proxy = lambda: rotated.__setitem__("called", True) or True  # type: ignore[method-assign]
            client.session.request = lambda **_: _Fake404()  # type: ignore[method-assign]

            with self.assertRaises(req.HTTPError):
                client.request_json("GET", "https://aukro.cz/backend-web/api/offers/1/offerDetail")
            self.assertFalse(rotated["called"])
            self.assertEqual(client.proxy_url, "http://1.2.3.4:8080")
        finally:
            client.close()

    def test_email_renders_ranges_bundle_travel_risk_and_aukro_fee(self) -> None:
        res = EvaluationResult(
            pc_deals=[
                PCDeal(
                    id="bazos:999",
                    title="Test PC RTX 5070 Ti / 9800X3D",
                    listed_price="45 000 Kč",
                    location="Praha",
                    travel_km=0,
                    travel_time="v Praze",
                    travel_fuel_czk=0,
                    component_breakdown=[
                        ComponentValuation(
                            part="GPU",
                            spec="RTX 5070 Ti",
                            estimated_min_czk=27000,
                            estimated_max_czk=29000,
                            estimated_resale_czk=28000,
                            price_note="Solidní 3-fan edice",
                        )
                    ],
                    total_min_czk=50000,
                    total_max_czk=56000,
                    total_estimated_value_czk=53000,
                    profit_min_czk=5000,
                    profit_max_czk=11000,
                    estimated_profit_or_savings_czk=8000,
                    range_summary="Rozptyl dán nejasnou fakturou k RAM.",
                    verdict="Samotné PC má hodnotu 50–56 tis. Kč.",
                    liquidity="high",
                    liquidity_note="Žádaný základ v záruce, prodá se do týdne.",
                    verification_risk="high",
                    url="https://pc.bazos.cz/inzerat/999/test.php",
                    source="Bazoš",
                )
            ],
            component_deals=[
                ComponentDeal(
                    id="bazos:888",
                    component_type="Grafická karta",
                    title="Sapphire Pulse RX 7900 XT 20GB",
                    listed_price="12 500 Kč",
                    location="Brno",
                    travel_km=205,
                    travel_time="~2 h 20 min",
                    travel_fuel_czk=1450,
                    estimated_market_min_czk=14500,
                    estimated_market_max_czk=15500,
                    estimated_market_price_czk=15000,
                    price_basis="Entry 2-fan Pulse -7 %",
                    estimated_discount_min_czk=2000,
                    estimated_discount_max_czk=3000,
                    estimated_discount_czk=2500,
                    estimated_discount_min_pct=14,
                    estimated_discount_max_pct=19,
                    estimated_discount_pct=17,
                    verdict="Výborná cena pod trhem.",
                    liquidity="low",
                    liquidity_note="Starší RDNA 3 bez faktury, pomalejší prodej.",
                    verification_risk="low",
                    url="https://pc.bazos.cz/inzerat/888/test.php",
                    source="Bazoš",
                )
            ],
        )
        html_out = build_html_email(res)
        txt_out = build_plain_text(res)
        self.assertIn("Individuální rozprodej", html_out)
        self.assertIn("Prodej vcelku", html_out)
        self.assertIn("Aukro:", html_out)
        self.assertIn("⚡ Rychlý prodej", html_out)
        self.assertIn("🐢 Pomalý prodej", html_out)
        self.assertIn("⚠️ Nutno ověřit", html_out)
        self.assertIn("~205 km", html_out)
        self.assertIn("palivo ~1 450 Kč", html_out)
        self.assertIn("Likvidita: Vysoká", txt_out)
        self.assertIn("Likvidita: Nízká", txt_out)
        self.assertIn("50 000 – 56 000 Kč", html_out)
        self.assertIn("44 000 – 49 280 Kč", html_out)  # 50000*0.88 .. 56000*0.88
        self.assertIn("Individuální rozprodej: 50 000 – 56 000 Kč", txt_out)
        self.assertIn("Prodej vcelku (bundle -12 %): 44 000 – 49 280 Kč", txt_out)


if __name__ == "__main__":
    unittest.main()
