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
from unittest.mock import patch

from deals_store import (
    _is_aukro_listing_alive,
    _is_bazos_listing_alive,
    apply_curator_summary,
    compute_deals_fingerprint,
    ensure_deals_metadata,
    find_deals_needing_recheck,
    merge_new_deals,
    save_deals,
)
from evaluator import (
    PHASE1_SYSTEM_PROMPT,
    PHASE2_SYSTEM_PROMPT,
    ComponentDeal,
    ComponentValuation,
    CuratorSummary,
    DealLiquidityTag,
    DiscoveredPrice,
    EvaluationResult,
    PCDeal,
    Phase1Candidate,
    Phase1Result,
    TopPick,
    _ModelChainRunner,
    _build_cached_system_instruction,
    _build_thinking_config,
    _is_whole_unit_only_pc,
    _with_thinking_level,
    curate_top_deals,
    evaluate_listings,
)
from geo_cz import estimate_travel_from_prague
from monitor import (
    format_liquidity_context_for_curator,
    save_market_stats_for_dashboard,
    save_seen_summary_for_dashboard,
)
from notifier import build_html_email, build_plain_text
from price_guide import (
    PriceEntry,
    PriceGuideResponse,
    _build_guide_batches,
    _czech_sales_for_catalog_item,
    extract_hardware_tags,
    extract_monitor_tags,
    get_missing_seed_entries,
    listing_matches_moved_components,
    lookup_guide_price_for_canonical,
    merge_discovered_prices,
    normalize_and_dedupe_items,
    refresh_price_guide,
)
from scrapers import Listing, is_newly_priced_listing
from scrapers.aukro import AukroClient
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price
from scrapers.filters import filter_listings_locally, get_junk_reason
from scrapers.market_prices import (
    REFERENCE_QUERIES,
    _BucketData,
    _SoldSample,
    _UnsoldSample,
    annotate_aukro_rows_with_price_context,
    compile_aukro_bucket_stats,
)
from scrapers.policy import has_structural_bundle_plus, is_external_or_non_nvme_ssd, is_in_price_guide_scope
from scrapers.proxy_pool import parse_proxy_env
from scrapers.sbazar import (
    SBAZAR_ALL_HARDWARE_CATEGORIES,
    SBAZAR_COMPUTERS_PARENT_CATEGORY,
    _build_sbazar_query_plan,
    _fetch_sbazar_search_page,
    _infer_kind_and_component,
    _parse_sbazar_price,
    is_sbazar_listing_alive,
)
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
            ("MSI GeForce RTX 4060 VENTUS 2X BLACK 8G OC", "gpu", "RTX 4060 8GB"),
            ("ASUS DUAL GeForce RTX 4060 Ti 8GB OC", "gpu", "RTX 4060 Ti 8GB"),
            ("GIGABYTE GeForce RTX 4060 Ti GAMING OC 16G", "gpu", "RTX 4060 Ti 16GB"),
            ("MSI GeForce RTX 4060 Ti GAMING X", "gpu", None),  # Ambiguous VRAM (8 vs 16GB) excluded from precision stats
            ("ASUS TUF RTX 4070 Ti Super 16GB OC", "gpu", "RTX 4070 Ti Super 16GB"),
            ("GIGABYTE GeForce RTX 4070 Ti EAGLE OC 12G", "gpu", "RTX 4070 Ti 12GB"),
            ("MSI GeForce RTX 4070 SUPER GAMING X SLIM", "gpu", "RTX 4070 Super 12GB"),
            ("MSI RTX 4070 GAMING X TRIO 12GB", "gpu", "RTX 4070 12GB"),
            ("INNO3D GeForce RTX 4080 SUPER X3 16 GB", "gpu", "RTX 4080 Super 16GB"),
            ("INNO3D GeForce RTX 4080 iChill X3 16GB", "gpu", "RTX 4080 16GB"),
            ("ASUS DUAL GeForce RTX 5060 8GB OC", "gpu", "RTX 5060 8GB"),
            ("MSI GeForce RTX 5060 Ti 8GB VENTUS 2X", "gpu", "RTX 5060 Ti 8GB"),
            ("ASUS TUF GeForce RTX 5060 Ti 16GB OC", "gpu", "RTX 5060 Ti 16GB"),
            ("MSI GeForce RTX 5060 Ti VENTUS", "gpu", None),  # Ambiguous VRAM excluded from precision stats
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
            ("Kingston FURY Beast 64GB (2x32GB) DDR5 6000MHz CL30", "ram", "DDR5 64GB (6000+ MHz)"),
            ("Corsair Vengeance 32GB KIT DDR5 6000 CL36", "ram", "DDR5 32GB (6000+ MHz)"),
            ("Crucial 32GB (2x16GB) DDR5 5200MHz", "ram", "DDR5 32GB (≤5600 MHz / běžné)"),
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
            classify_component_title("ASRock B650M-HDV/M.2 AM5", "motherboard").canonical_key,
            "AM5 entry deska (A620/B650M)",
        )
        self.assertEqual(
            classify_component_title("ASRock B850 Pro RS WiFi AM5", "motherboard").canonical_key,
            "AM5 střední deska (B650/B650E/B850)",
        )
        self.assertEqual(
            classify_component_title("MSI MAG X670E TOMAHAWK WIFI AM5", "motherboard").canonical_key,
            "AM5 vyšší deska (X670/X870)",
        )
        self.assertEqual(
            classify_component_title("ASUS ROG Crosshair X870E HERO AM5", "motherboard").canonical_key,
            "AM5 vlajková deska (X670E/X870E)",
        )
        self.assertEqual(
            classify_component_title("MSI MAG Z890 TOMAHAWK WIFI LGA 1851", "motherboard").canonical_key,
            "LGA 1851 B860/Z890 deska",
        )

    def test_monitor_classification_and_rejections(self) -> None:
        cases = [
            ('AOC 24G2SPU 24" Full HD 165Hz IPS herní monitor', "monitor", 'Monitor 24" Full HD herní (144–240 Hz, IPS/VA)'),
            ('AOC 27G2ZN3 27" Full HD 280Hz herní monitor', "monitor", 'Monitor 27" Full HD herní (144–280 Hz, IPS/VA)'),
            ('ASUS TUF Gaming 27" QHD 180Hz IPS', "monitor", 'Monitor 27" QHD herní (144–180 Hz, IPS/VA)'),
            ('Gigabyte M27Q X 27" QHD 240Hz IPS monitor', "monitor", 'Monitor 27" QHD rychlý herní (240–360 Hz, IPS/VA)'),
            ('MSI MAG 271QPX 26,5" QD-OLED 360Hz monitor', "monitor", 'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)'),
            ('Dell UltraSharp U2723QE 27" 4K IPS Black USB-C', "monitor", 'Monitor 27" 4K pracovní IPS (60 Hz, USB-C)'),
            ('LG UltraGear 27GR93U 27" 4K 144Hz IPS', "monitor", 'Monitor 27" 4K herní IPS/VA (144–160 Hz)'),
            ('Gigabyte M32U 32" 4K 144Hz herní monitor', "monitor", 'Monitor 32" 4K herní IPS/VA (144–160 Hz)'),
            ('Samsung Odyssey OLED G8 32" 4K 240Hz', "monitor", 'Monitor 32" 4K OLED / QD-OLED (240 Hz)'),
            ('Xiaomi Mi Curved 34" UWQHD 144Hz herní monitor', "monitor", 'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)'),
            ('Alienware AW3423DWF 34" QD-OLED 165Hz monitor', "monitor", 'Monitor 34" Ultrawide UWQHD OLED (165–240 Hz)'),
            ('Samsung Odyssey G9 49" DQHD 240Hz VA prohnutý', "monitor", 'Monitor 49" Super-Ultrawide VA (DQHD 144–240 Hz)'),
            ('GIGABYTE AORUS CO49DQ 49" OLED 144Hz monitor', "monitor", 'Monitor 49" Super-Ultrawide OLED (DQHD 240 Hz)'),
            # Must reject mounts/stands, burned-in/cracked panels, TVs, laptops, ambiguous titles, and PC bundles
            ('Držák rameno na 27" monitor VESA', "monitor", None),
            ('MSI 27" QD-OLED monitor - lehce vypálený panel', "monitor", None),
            ('LG 49" Smart TV OLED 4K', "monitor", None),
            ('Herní PC RTX 4080 + 27" OLED monitor', "monitor", None),
            ('Herní monitor Samsung 240Hz bez úhlopříčky', "monitor", None),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)
                if res:
                    self.assertEqual(res.category, "monitor")

        # Sbazar classifier returns ("component", "monitor") so Sbazar records it ONLY to velocity DB, never to AI deals
        self.assertEqual(_infer_kind_and_component('Alienware AW3423DWF 34" QD-OLED 165Hz monitor', 57), ("component", "monitor"))
        # Model-specific monitors must NOT be auto-added to market_prices.json via discovered_prices
        guide = {"updated_at": None, "updated_at_cz": "", "items": {}}
        with patch("price_guide.save_price_guide", lambda *_, **__: None):
            added = merge_discovered_prices(
                guide,
                [{"name": "MSI MAG 271QPX QD-OLED", "category": "monitor", "price_warranty_czk": 11000, "price_no_warranty_czk": 8500}],
            )
        self.assertEqual(added, 0)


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


class TestEndToEndPipeline(unittest.TestCase):
    def test_end_to_end_pipeline_reset_flow_transient_retry_and_invariants(self) -> None:
        future_iso = (datetime.now(timezone.utc) + timedelta(hours=40)).isoformat()
        raw_listings = [
            Listing(
                id="bazos:227922715",
                source="Bazoš",
                kind="pc",
                title="Herní PC sestava s OLED monitorem",
                price_raw="35 000 Kč",
                price_czk=35000,
                location="Trutnov, 541 01",
                date_posted="19.12.2026",
                url="https://pc.bazos.cz/inzerat/227922715/herni-pc-sestava-s-oled-monitorem.php",
                description="Ryzen 7 7800X3D, Patriot 64GB DDR5 6000 CL30 (Alza záruka), MSI 271QPX QD-OLED, bez GPU.",
            ),
            Listing(
                id="sbazar:999001",
                source="Sbazar",
                kind="pc",
                title="Herní PC AlzaPC i5-14400F RTX 4060 32GB",
                price_raw="19 500 Kč",
                price_czk=19500,
                location="Kostelec nad Černými lesy, Praha-východ",
                date_posted="20.12.2026",
                url="https://www.sbazar.cz/inzerat/999001-test",
                description="AlzaPC bez upřesnění DDR4/DDR5 a bez faktury.",
            ),
            Listing(
                id="bazos:junk_ext",
                source="Bazoš",
                kind="component",
                component_type="ssd",
                title="Samsung T9 SSD 4TB – NOVÝ, nerozbalený",
                price_raw="10 900 Kč",
                price_czk=10900,
                location="Strakonice, 386 01",
                url="https://pc.bazos.cz/inzerat/1/t9.php",
                description="Externí USB-C SSD 4TB",
            ),
            Listing(
                id="aukro:deferred_1",
                source="Aukro",
                kind="component",
                component_type="gpu",
                title="ASUS TUF RTX 5070 Ti 16GB OC",
                price_raw="10 000 Kč (Aukce)",
                price_czk=10000,
                location="Praha",
                url="https://aukro.cz/rtx-5070-ti-1",
                ending_time=future_iso,
                is_auction_only=True,
                bids_count=3,
                description="Aukce končí za 40 hodin.",
            ),
        ]

        # 1) Local pre-filter drops external USB SSD and defers >15h auction, keeps both PCs
        kept, junk_ids, deferred_ids = filter_listings_locally(raw_listings, max_auction_hours=15)
        self.assertEqual([x.id for x in kept], ["bazos:227922715", "sbazar:999001"])
        self.assertEqual(junk_ids, ["bazos:junk_ext"])
        self.assertEqual(deferred_ids, ["aukro:deferred_1"])

        # 2) Mocked Gemini client testing:
        #    - Phase 1: thinking_level=MEDIUM + market_context in system_instruction
        #    - Phase 2: transient 503 on 1st attempt -> automatic retry succeeds! + thinking_level=MEDIUM
        #    - Curator: thinking_config=None (default full reasoning!)
        recorded_calls: list[dict] = []
        p2_attempts = {"count": 0}

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                recorded_calls.append(
                    {
                        "model": model,
                        "contents": contents,
                        "system_instruction": config.system_instruction,
                        "thinking_config": config.thinking_config,
                        "schema": config.response_schema,
                    }
                )
                if config.response_schema is Phase1Result:
                    return _FakeResp(
                        Phase1Result(
                            candidates=[
                                Phase1Candidate(id="bazos:227922715", priority_score=9, short_note="7800X3D + 64GB + OLED za 35k"),
                                Phase1Candidate(id="sbazar:999001", priority_score=6, short_note="Nejasné DDR4/DDR5, nutno ověřit"),
                            ]
                        ).model_dump_json()
                    )
                if config.response_schema is EvaluationResult:
                    p2_attempts["count"] += 1
                    if p2_attempts["count"] == 1:
                        raise RuntimeError("503 UNAVAILABLE: transient Google backend error")
                    # Deliberately give slightly off total/profit so deterministic math enforcement is tested
                    return _FakeResp(
                        EvaluationResult(
                            pc_deals=[
                                PCDeal(
                                    id="bazos:227922715",
                                    title="Herní PC bez GPU (7800X3D, 64GB DDR5 CL30) + MSI 271QPX QD-OLED",
                                    listed_price="35 000 Kč",
                                    location="Trutnov, 541 01",
                                    component_breakdown=[
                                        ComponentValuation(part="CPU", spec="Ryzen 7 7800X3D", estimated_min_czk=5500, estimated_max_czk=6300, estimated_resale_czk=5900),
                                        ComponentValuation(part="RAM", spec="64GB DDR5 6000 CL30", estimated_min_czk=16500, estimated_max_czk=19500, estimated_resale_czk=18000),
                                        ComponentValuation(part="Zbytek + OLED", spec="B650E + 1000W + 271QPX OLED", estimated_min_czk=17800, estimated_max_czk=23100, estimated_resale_czk=20450),
                                    ],
                                    total_min_czk=1,  # intentionally wrong -> Python MUST fix to 39800!
                                    total_max_czk=2,  # intentionally wrong -> Python MUST fix to 48900!
                                    total_estimated_value_czk=3,
                                    profit_min_czk=0,
                                    profit_max_czk=0,
                                    estimated_profit_or_savings_czk=0,
                                    verdict="Samotné PC 33–40k + OLED 7k.",
                                    is_without_gpu=True,
                                    liquidity="medium",
                                    liquidity_note="7800X3D + 64GB DDR5 solidní odbyt.",
                                    verification_risk="low",
                                ),
                                PCDeal(
                                    id="sbazar:999001",
                                    title="AlzaPC i5-14400F RTX 4060 32GB (neověřená RAM)",
                                    listed_price="19 500 Kč",
                                    location="Kostelec nad Černými lesy, Praha-východ",
                                    component_breakdown=[
                                        ComponentValuation(part="PC", spec="i5-14400F + RTX 4060 + DDR4/DDR5", estimated_min_czk=15000, estimated_max_czk=26000, estimated_resale_czk=20500),
                                    ],
                                    total_min_czk=15000,
                                    total_max_czk=26000,
                                    total_estimated_value_czk=20500,
                                    profit_min_czk=-4500,
                                    profit_max_czk=6500,
                                    estimated_profit_or_savings_czk=1000,
                                    verdict="Široký rozptyl — nutno ověřit DDR5 vs DDR4.",
                                    liquidity="medium",
                                    verification_risk="high",
                                ),
                            ],
                            discovered_prices=[
                                DiscoveredPrice(name="Externí USB SSD 4TB", category="ssd", price_warranty_czk=11000, price_no_warranty_czk=9000, source_tier=2, basis="out of scope"),
                                DiscoveredPrice(name="RX 9080 XT 24GB", category="gpu", price_warranty_czk=24000, price_no_warranty_czk=21000, source_tier=2, basis="new chip"),
                            ],
                        ).model_dump_json()
                    )
                if config.response_schema is CuratorSummary:
                    return _FakeResp(
                        CuratorSummary(
                            pc_summary="Nejlepší ověřený deal je Trutnov (150 km / ~1h 40m, +4 800 až +13 900 Kč); Kostelec má neověřené DDR4/DDR5.",
                            pc_top_picks=[TopPick(id="bazos:227922715", reason="Ověřený zisk +4,8 až +13,9 tis. Kč, rozumný dojezd z Prahy.")],
                        ).model_dump_json()
                    )
                raise AssertionError(f"Unexpected schema: {config.response_schema}")

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.models = _FakeModels()

        market_ctx = "STATIC_PRICE_GUIDE_CONTEXT_BLOCK_FOR_CACHE"
        with patch("evaluator.genai.Client", _FakeClient), patch("evaluator.time.sleep", lambda *_: None):
            eval_res, eval_ids = evaluate_listings(
                kept,
                market_context=market_ctx,
                api_key="test-key",
                max_finalists=None,
            )

        # Verify transient 503 retry succeeded cleanly & both listings evaluated
        self.assertEqual(p2_attempts["count"], 2)
        self.assertEqual(set(eval_ids), {"bazos:227922715", "sbazar:999001"})
        self.assertEqual(len(eval_res.pc_deals), 2)

        # Verify Trutnov deterministic math + Prague travel (WITHOUT subtracting fuel from profit!)
        trutnov = next(d for d in eval_res.pc_deals if d.id == "bazos:227922715")
        self.assertEqual(trutnov.total_min_czk, 39800)
        self.assertEqual(trutnov.total_max_czk, 48900)
        self.assertEqual(trutnov.total_estimated_value_czk, 44350)
        self.assertEqual(trutnov.profit_min_czk, 4800)
        self.assertEqual(trutnov.profit_max_czk, 13900)
        self.assertEqual(trutnov.estimated_profit_or_savings_czk, 9350)
        self.assertEqual(trutnov.travel_km, 150)
        self.assertEqual(trutnov.travel_fuel_czk, 1050)
        self.assertEqual(trutnov.date_posted, "19.12.2026")
        self.assertEqual(trutnov.verification_risk, "low")

        # Verify Phase 1 & Phase 2 put market_ctx in system_instruction (cache!) + MEDIUM thinking
        p1_call = next(c for c in recorded_calls if c["schema"] is Phase1Result)
        p2_call = next(c for c in recorded_calls if c["schema"] is EvaluationResult)
        self.assertIn(market_ctx, p1_call["system_instruction"])
        self.assertNotIn(market_ctx, p1_call["contents"])
        self.assertIsNotNone(p1_call["thinking_config"])
        self.assertIn(market_ctx, p2_call["system_instruction"])
        self.assertNotIn(market_ctx, p2_call["contents"])
        self.assertIsNotNone(p2_call["thinking_config"])

        # 3) Verify auto-learned discovered_prices scope gate rejects external USB SSD, accepts RX 9080 XT
        guide: dict = {"updated_at": None, "updated_at_cz": "", "items": {}}
        with patch("price_guide.save_price_guide", lambda *_, **__: None):
            added = merge_discovered_prices(guide, [d.model_dump() for d in eval_res.discovered_prices])
        self.assertEqual(added, 1)
        self.assertIn("RX 9080 XT 24GB", guide["items"])
        self.assertNotIn("Externí USB SSD 4TB", guide["items"])

        # 4) Verify deals_store + Curator (DEFAULT thinking_config=None!) + Email + Dashboard JSON exports
        deals_data = {"updated_at": None, "updated_at_cz": "", "price_guide_updated_cz": "", "executive_summary": None, "pc_deals": [], "component_deals": []}
        merge_new_deals(deals_data, eval_res)
        ensure_deals_metadata(deals_data)

        with patch("evaluator.genai.Client", _FakeClient):
            curator_summary = curate_top_deals(
                deals_data["pc_deals"],
                deals_data["component_deals"],
                liquidity_context="TEST_LIQ",
                api_key="test-key",
            )
        assert curator_summary is not None
        curator_call = next(c for c in recorded_calls if c["schema"] is CuratorSummary)
        self.assertIsNone(curator_call["thinking_config"])  # Curator keeps DEFAULT reasoning!

        fp = compute_deals_fingerprint(deals_data)
        apply_curator_summary(deals_data, curator_summary, fp)
        trutnov_card = next(d for d in deals_data["pc_deals"] if d["id"] == "bazos:227922715")
        kostelec_card = next(d for d in deals_data["pc_deals"] if d["id"] == "sbazar:999001")
        self.assertTrue(trutnov_card["is_top_pick"])
        self.assertFalse(kostelec_card["is_top_pick"])

        # Verify email rendering & disk JSON serialization in temp dir
        html_mail = build_html_email(eval_res)
        self.assertIn("~150 km", html_mail)
        self.assertIn("palivo ~1 050 Kč", html_mail)
        self.assertIn("⚠️ Nutno ověřit", html_mail)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            save_deals(deals_data, price_guide_updated_cz="21.12.2026 00:15", path=tmp_path / "deals.json")
            save_market_stats_for_dashboard(
                [{"name": "RTX 4070 Super 12GB", "category": "gpu", "window": "≤60 dní", "sold_count": 0, "unsold_count": 11, "str_pct": 0, "min_unsold_czk": 19490}],
                {"listings": {}},
                price_guide={"items": {"RTX 4070 Super 12GB": {"price_warranty_czk": 14000}}},
                path=tmp_path / "market_stats.json",
            )
            save_seen_summary_for_dashboard({"bazos:227922715": {"price": 35000, "last_seen": "2026-12-21T00:15:00", "title": "Trutnov", "emailed": True}}, path=tmp_path / "seen_summary.json")
            saved_deals = json.loads((tmp_path / "deals.json").read_text(encoding="utf-8"))
            saved_stats = json.loads((tmp_path / "market_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved_deals["pc_deals"]), 2)
            self.assertTrue(saved_stats["aukro_comps"][0]["str_overpriced_only"])

    def test_runner_falls_back_cleanly_on_400_thinking_unsupported(self) -> None:
        from google.genai import types

        calls = {"n": 0}

        class _Fake400Models:
            def generate_content(self, *, model, contents, config):
                calls["n"] += 1
                if calls["n"] == 1 and config.thinking_config is not None:
                    raise RuntimeError("400 INVALID_ARGUMENT: thinking_level is not supported on this model")
                return type("_R", (), {"text": '{"candidates": []}'})()

        fake_client = type("_C", (), {"models": _Fake400Models()})()
        runner = _ModelChainRunner(client=fake_client, models=["gemini-3.5-flash-lite"], transient_wait_seconds=0)
        resp = runner.generate(
            "test",
            types.GenerateContentConfig(temperature=0.0),
            thinking_level="medium",
        )
        self.assertEqual(calls["n"], 2)
        self.assertEqual(resp.text, '{"candidates": []}')

    def test_batched_price_guide_caching_partial_resilience_and_shift_direction(self) -> None:
        # 1) Verify batch builder groups by category with <=20 items per batch and zero loss
        sample_cat = {
            **{f"RTX {i}": "gpu" for i in range(25)},
            **{f"Ryzen {i}": "cpu" for i in range(22)},
            "DDR5 32GB": "ram",
            "NVMe 2TB": "ssd",
            "AM5 B850": "motherboard",
        }
        batches = _build_guide_batches(sample_cat, max_per_batch=20)
        self.assertGreaterEqual(len(batches), 5)
        all_names = [name for _, chunk in batches for name, _ in chunk]
        self.assertEqual(len(all_names), len(sample_cat))
        self.assertEqual(set(all_names), set(sample_cat.keys()))
        for _, chunk in batches:
            self.assertLessEqual(len(chunk), 20)

        # 2) Run batched refresh_price_guide with mocked Gemini client
        guide = {
            "updated_at": None,
            "updated_at_cz": "",
            "items": {
                "RTX 5070 12GB": {
                    "name": "RTX 5070 12GB",
                    "category": "gpu",
                    "price_warranty_czk": 18000,
                    "price_no_warranty_czk": 16000,
                    "last_reeval_price_czk": 18000,
                    "source_tier": 1,
                    "basis": "old",
                    "updated_at": "2026-12-19T00:00:00+01:00",
                },
                "Ryzen 7 7800X3D": {
                    "name": "Ryzen 7 7800X3D",
                    "category": "cpu",
                    "price_warranty_czk": 6000,
                    "price_no_warranty_czk": 5400,
                    "last_reeval_price_czk": 6000,
                    "source_tier": 1,
                    "basis": "old",
                    "updated_at": "2026-12-19T00:00:00+01:00",
                },
            },
        }
        sys_instructions: list[str] = []
        thinking_cfgs = []

        class _GuideFakeModels:
            def generate_content(self, *, model, contents, config):
                sys_instructions.append(config.system_instruction)
                thinking_cfgs.append(config.thinking_config)
                if "RTX 5070 12GB" in contents:
                    # +16.7% UP shift
                    return type(
                        "_R",
                        (),
                        {
                            "text": PriceGuideResponse(
                                items=[
                                    PriceEntry(
                                        name="RTX 5070 12GB",
                                        category="gpu",
                                        price_warranty_czk=21000,
                                        price_no_warranty_czk=18500,
                                        source_tier=1,
                                        basis="Aukro up",
                                    )
                                ]
                            ).model_dump_json()
                        },
                    )()
                if "Ryzen 7 7800X3D" in contents:
                    # -16.7% DOWN shift
                    return type(
                        "_R",
                        (),
                        {
                            "text": PriceGuideResponse(
                                items=[
                                    PriceEntry(
                                        name="Ryzen 7 7800X3D",
                                        category="cpu",
                                        price_warranty_czk=5000,
                                        price_no_warranty_czk=4400,
                                        source_tier=1,
                                        basis="Aukro down",
                                    )
                                ]
                            ).model_dump_json()
                        },
                    )()
                return type("_R", (), {"text": PriceGuideResponse(items=[]).model_dump_json()})()

        class _GuideFakeClient:
            def __init__(self, api_key: str) -> None:
                self.models = _GuideFakeModels()

        with (
            patch("price_guide.genai.Client", _GuideFakeClient),
            patch("price_guide.save_price_guide", lambda *_, **__: None),
            patch("price_guide.time.sleep", lambda *_: None),
        ):
            updated, moved = refresh_price_guide(
                guide,
                api_key="test-key",
                aukro_context="SHARED_AUKRO_COMPS_BLOCK",
                bazos_context="SHARED_VELOCITY_BLOCK",
                max_per_batch=20,
            )

        # Every batch shares byte-for-byte identical system_instruction (95% Context Caching!) + medium thinking
        self.assertGreaterEqual(len(sys_instructions), 4)
        self.assertEqual(len(set(sys_instructions)), 1)
        self.assertIn("SHARED_AUKRO_COMPS_BLOCK", sys_instructions[0])
        self.assertIn("SHARED_VELOCITY_BLOCK", sys_instructions[0])
        self.assertTrue(all(tc is not None for tc in thinking_cfgs))

        # Verify directional shift metadata ('up' vs 'down')
        moved_by_name = {m["name"]: m for m in moved}
        self.assertEqual(moved_by_name["RTX 5070 12GB"]["shift_direction"], "up")
        self.assertEqual(moved_by_name["Ryzen 7 7800X3D"]["shift_direction"], "down")
        self.assertEqual(updated["items"]["RTX 5070 12GB"]["price_warranty_czk"], 21000)

        # 3) Incremental backfill (`only_names`) runs ONLY 1 batch for missing monitor seeds and preserves existing items + updated_at!
        missing = get_missing_seed_entries(updated)
        self.assertIn('Monitor 27" QHD OLED / QD-OLED (240–360 Hz)', missing)
        only_mon_calls = {"count": 0}

        class _MonOnlyModels:
            def generate_content(self, *, model, contents, config):
                only_mon_calls["count"] += 1
                self.assertIn_monitor = 'Monitor 27" QHD OLED' in contents
                return type(
                    "_R",
                    (),
                    {
                        "text": PriceGuideResponse(
                            items=[
                                PriceEntry(
                                    name='Monitor 27" QHD OLED / QD-OLED (240–360 Hz)',
                                    category="monitor",
                                    price_warranty_czk=10500,
                                    price_no_warranty_czk=8500,
                                    source_tier=2,
                                    basis="Alza 14.5k -28%",
                                )
                            ]
                        ).model_dump_json()
                    },
                )()

        class _MonOnlyClient:
            def __init__(self, api_key: str) -> None:
                self.models = _MonOnlyModels()

        updated["updated_at"] = "2026-12-21T00:30:00+01:00"
        updated["updated_at_cz"] = "21.12.2026 00:30"
        with (
            patch("price_guide.genai.Client", _MonOnlyClient),
            patch("price_guide.save_price_guide", lambda *_, **__: None),
            patch("price_guide.time.sleep", lambda *_: None),
        ):
            backfilled, _ = refresh_price_guide(
                updated,
                api_key="test-key",
                aukro_context="AUKRO_MON",
                only_names={n for n in missing if n.startswith("Monitor ")},
            )
        self.assertEqual(only_mon_calls["count"], 1)  # Exactly 1 single batch!
        self.assertEqual(backfilled["updated_at"], "2026-12-21T00:30:00+01:00")  # Preserved weekly schedule!
        self.assertIn('Monitor 27" QHD OLED / QD-OLED (240–360 Hz)', backfilled["items"])
        self.assertEqual(backfilled["items"]["RTX 5070 12GB"]["price_warranty_czk"], 21000)  # Existing untouched!

    def test_extract_hardware_tags_and_directional_matching(self) -> None:
        # Generic title PC (like Trutnov) -> extracts internal HW tags from full description
        tags_trutnov = extract_hardware_tags(
            "Herní PC sestava s OLED monitorem",
            "CPU: AMD Ryzen 7 7800X3D\nRAM: Patriot Viper 64GB (2x32GB) DDR5 6000MHz CL30\n"
            "Deska: ASUS ROG Strix B650E-F\nSSD: Patriot VP4300 1TB NVMe",
        )
        self.assertIn("7800x3d", tags_trutnov)
        self.assertIn("64gb ddr5", tags_trutnov)
        self.assertIn("b650e", tags_trutnov)
        self.assertIn("1tb nvme", tags_trutnov)

        # GPU 16GB VRAM must NOT pollute RAM capacity when listing has 64GB DDR5!
        tags_4080s = extract_hardware_tags(
            "Herní počítač",
            "Grafika: RTX 4080 Super 16GB\nPaměť: 64GB DDR5 6000\nDisk: Samsung 990 PRO 2TB NVMe",
        )
        self.assertIn("4080 super", tags_4080s)
        self.assertNotIn("4080", tags_4080s)
        self.assertIn("64gb ddr5", tags_4080s)
        self.assertNotIn("16gb ddr5", tags_4080s)
        self.assertIn("2tb nvme", tags_4080s)

        # Generic title matches upward-moved 64GB DDR5 via hw_tags, but plain '4080' does NOT falsely match '4080 super'
        moved_64gb = [{"name": "DDR5 64GB", "keywords": ["64gb ddr5", "2x32gb ddr5"], "shift_direction": "up"}]
        moved_4080 = [{"name": "RTX 4080 16GB", "keywords": ["4080"], "shift_direction": "up"}]
        self.assertTrue(listing_matches_moved_components("Herní PC sestava s OLED monitorem", moved_64gb, hw_tags=tags_trutnov))
        self.assertFalse(listing_matches_moved_components("Herní počítač", moved_4080, hw_tags=tags_4080s))

    def test_sbazar_liveness_rate_limit_safety_and_query_plan(self) -> None:
        class _FakeResp:
            def __init__(self, status_code: int, payload: object = None, headers: dict | None = None) -> None:
                self.status_code = status_code
                self._payload = payload
                self.headers = headers or {}

            def json(self) -> object:
                if isinstance(self._payload, Exception):
                    raise self._payload
                return self._payload

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

        class _SeqSession:
            def __init__(self, responses: list[_FakeResp]) -> None:
                self._responses = list(responses)
                self.calls = 0

            def get(self, url: str, **kwargs):
                self.calls += 1
                return self._responses.pop(0)

        with patch("scrapers.sbazar.time.sleep", lambda *_: None):
            # 1) Critical regression: HTTP 200 JSON missing "result" (rate-limit/error envelope) MUST return None, NEVER False!
            self.assertIsNone(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(200, {"status_code": 429, "status_message": "Too many"})]), "sbazar:1")
            )
            self.assertIsNone(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(200, {"result": None})]), "sbazar:2")
            )
            self.assertIsNone(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(200, {"result": {}})]), "sbazar:3")
            )
            self.assertIsNone(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(403, {})]), "sbazar:4")
            )
            # 2) HTTP 429 retries and recovers when a subsequent attempt succeeds
            retry_sess = _SeqSession([
                _FakeResp(429, {}, {"Retry-After": "2"}),
                _FakeResp(200, {"result": {"id": 236806489, "status": "active"}}),
            ])
            self.assertTrue(is_sbazar_listing_alive(retry_sess, "sbazar:236806489"))
            self.assertEqual(retry_sess.calls, 2)
            # 3) Persistent HTTP 429 after retries returns None (keeps active deals safe)
            self.assertIsNone(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(429), _FakeResp(429), _FakeResp(429)]), "sbazar:5")
            )
            # 4) Explicit deletion / inactive status returns False
            self.assertFalse(is_sbazar_listing_alive(_SeqSession([_FakeResp(404)]), "sbazar:6"))
            self.assertFalse(
                is_sbazar_listing_alive(_SeqSession([_FakeResp(200, {"result": {"id": 7, "status": "deleted"}})]), "sbazar:7")
            )
            self.assertFalse(
                is_sbazar_listing_alive(
                    _SeqSession([_FakeResp(200, {"result": {"id": 8, "status": "active", "deactivation_reason": "sold"}})]),
                    "sbazar:8",
                )
            )
            # 5) Search page helper backs off on 429 and recovers cleanly
            search_sess = _SeqSession([_FakeResp(429), _FakeResp(200, {"results": [{"id": 99}]})])
            data, err = _fetch_sbazar_search_page(search_sess, {"category_id": 32, "phrase": "RTX 4080"})
            self.assertIsNone(err)
            self.assertEqual(len(data["results"]), 1)
            self.assertEqual(search_sess.calls, 2)
            # Persistent 429 reports fatal error
            data_fail, err_fail = _fetch_sbazar_search_page(
                _SeqSession([_FakeResp(429), _FakeResp(429), _FakeResp(429)]),
                {"category_id": 32, "phrase": "RTX 4080"},
            )
            self.assertIsNone(data_fail)
            self.assertIn("429", err_fail or "")

        # 6) Compact query plan uses parent cat 32 for targeted phrases (<=45 total requests instead of 85)
        plan = _build_sbazar_query_plan()
        self.assertLessEqual(len(plan), 45)
        rtx_cats = [cat for cat, phrase, _ in plan if phrase == "RTX 4080"]
        self.assertEqual(rtx_cats, [SBAZAR_COMPUTERS_PARENT_CATEGORY])
        ddr5_cats = [cat for cat, phrase, _ in plan if phrase == "DDR5"]
        self.assertEqual(tuple(ddr5_cats), SBAZAR_ALL_HARDWARE_CATEGORIES)

        # 7) Aukro monitor Comps must use verified live slug "monitory-k-pc" (never 404 "monitory")
        mon_slugs = {slug for _, slug, cat_hint in REFERENCE_QUERIES if cat_hint == "monitor"}
        self.assertEqual(mon_slugs, {"monitory-k-pc"})

    def test_monitor_hw_tags_wakeups_and_one_shot_recheck_self_disarm(self) -> None:
        # 1) Exact monitor tags extracted from PC bundle titles & descriptions
        self.assertEqual(
            extract_monitor_tags("Herní PC Ryzen 7 7800X3D\nMonitor: MSI MAG 271QPX 27\" QD-OLED 360Hz"),
            ["mon:27-qhd-oled"],
        )
        self.assertEqual(
            extract_monitor_tags("Herní PC + Dell UltraSharp U2723QE 4K"),
            ["mon:27-4k-ips"],
        )
        self.assertEqual(
            extract_monitor_tags("Herní PC Ryzen 7 7700X + RTX 4070, 34” monitor 180 H"),
            ["mon:34-uwqhd"],
        )
        self.assertEqual(
            extract_monitor_tags("HIGH-END GAMING SET – RTX 5080 + RYZEN 7 9800X3D + 34\" OLED"),
            ["mon:34-uwqhd-oled"],
        )

        # 2) Zero false positives on marketing '4K gaming', 'bez monitoru', or AIO cooler OLED screens
        self.assertEqual(extract_monitor_tags("RTX 5080 16GB ideální na 4K 240Hz hraní"), [])
        self.assertEqual(extract_monitor_tags("Herní PC RTX 4080, prodávám bez monitoru"), [])
        self.assertEqual(extract_monitor_tags("Vodní chlazení NZXT Kraken Elite 360 s OLED displejem"), [])

        # 3) Directional monitor wakeup matching (exact + size-less fallback, never false-waking GPUs or mon:generic)
        moved_oled = [{
            "name": 'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)',
            "category": "monitor",
            "keywords": ["mon:27-qhd-oled", "qd-oled", "271qpx", "aw2725df", "27 oled"],
            "shift_direction": "up",
        }]
        self.assertTrue(listing_matches_moved_components("Herní PC", moved_oled, hw_tags=["7800x3d", "mon:27-qhd-oled"]))
        self.assertTrue(listing_matches_moved_components("Herní PC", moved_oled, hw_tags=["7800x3d", "mon:oled"]))
        self.assertFalse(listing_matches_moved_components("Herní PC", moved_oled, hw_tags=["7800x3d", "mon:27-4k-ips"]))
        self.assertFalse(listing_matches_moved_components("Herní PC", moved_oled, hw_tags=["7800x3d", "mon:generic"]))
        self.assertFalse(listing_matches_moved_components("RTX 5080 16GB pro 4K hraní", moved_oled, hw_tags=["5080"]))

        # 4) find_deals_needing_recheck: monitor shift matches active PC deals (NOT component deals)
        #    AND one-shot old rechecked_at self-disarms immediately after merge_new_deals!
        deals_data = {
            "pc_deals": [
                {
                    "id": "bazos:100",
                    "title": "Herní PC s OLED monitorem",
                    "listed_price": "35 000 Kč",
                    "found_at": "2026-12-20T10:00:00+01:00",
                    "rechecked_at": "2026-12-01T00:00:00+01:00",  # one-shot queued (>14d old)
                    "component_breakdown": [{"part": "Monitor", "spec": "Alienware AW2725DF 27\" QD-OLED"}],
                }
            ],
            "component_deals": [
                {
                    "id": "bazos:200",
                    "title": "RTX 5080 16GB ideální pro 27\" 4K",
                    "listed_price": "25 000 Kč",
                    "found_at": "2026-12-21T01:00:00+01:00",
                    "rechecked_at": "2026-12-21T01:00:00+01:00",
                }
            ],
        }
        self.assertEqual(find_deals_needing_recheck(deals_data, []), {"bazos:100"})
        # Simulate surviving re-evaluation -> merge_new_deals stamps fresh rechecked_at and self-disarms!
        fresh_pc = PCDeal(
            id="bazos:100",
            title="Herní PC s OLED monitorem",
            listed_price="35 000 Kč",
            location="Trutnov",
            component_breakdown=[
                ComponentValuation(part="Monitor", spec="Alienware AW2725DF 27\" QD-OLED", estimated_min_czk=9500, estimated_max_czk=12500, estimated_resale_czk=11000)
            ],
            total_min_czk=39000,
            total_max_czk=45000,
            total_estimated_value_czk=42000,
            profit_min_czk=4000,
            profit_max_czk=10000,
            estimated_profit_or_savings_czk=7000,
            verdict="Výhodná sestava.",
        )
        merge_new_deals(deals_data, EvaluationResult(pc_deals=[fresh_pc]))
        # Self-disarmed! Subsequent normal run without moved components MUST NOT re-trigger bazos:100
        self.assertEqual(find_deals_needing_recheck(deals_data, []), set())
        # Monitor price shift matches bazos:100 (PC with OLED), NEVER bazos:200 (standalone GPU)
        self.assertEqual(find_deals_needing_recheck(deals_data, moved_oled), {"bazos:100"})

        # 5) Verify both Phase 1 and Phase 2 prompts cover [monitor] cascade parity
        self.assertIn("[monitor]", PHASE1_SYSTEM_PROMPT)
        self.assertIn("STEJNÁ 4-STUPŇOVÁ KASKÁDA", PHASE2_SYSTEM_PROMPT)

        # 6) Verify tightened HW tag extraction: non-K 14700F, spaced 7800 X3D, 8700F, b650m, and no 5060 Ti 8GB -> 16GB leak
        tags_raiko = extract_hardware_tags("Herní počítač Raiko Pro – RTX 5060 Ti (8GB), Intel i7-14700F, 16GB DDR5, ASRock B650M-HDV")
        self.assertIn("5060 ti 8gb", tags_raiko)
        self.assertNotIn("5060 ti 16gb", tags_raiko)
        self.assertIn("14700f", tags_raiko)
        self.assertIn("b650m", tags_raiko)
        self.assertNotIn("b650", tags_raiko)

        tags_am5_extra = extract_hardware_tags("PC Ryzen 7 7800 X3D + Ryzen 7 8700F + Ryzen 5 7600X3D")
        self.assertIn("7800x3d", tags_am5_extra)
        self.assertIn("8700f", tags_am5_extra)
        self.assertIn("7600x3d", tags_am5_extra)

        # 7) RAM filter must NOT drop desktop DDR5 just because description footer mentions 'notebooky',
        #    while still dropping explicit SO-DIMM in description or notebook in title!
        ram_footer = Listing(
            id="bazos:227648058",
            source="Bazoš",
            kind="component",
            component_type="ram",
            title="G.SKILL Trident Z5 NEO RGB 48GB (2×24GB) DDR5 6400MHz CL32",
            price_raw="25 000 Kč",
            location="Praha 1",
            url="",
            description="Typ: DDR5 DIMM. Vykupuji a prodávám notebooky, počítače a mobily.",
        )
        ram_sodimm_desc = Listing(
            id="bazos:227906264",
            source="Bazoš",
            kind="component",
            component_type="ram",
            title="32 GB DDR5 4800 MHz- G.SKILL Ripjaws",
            price_raw="7 500 Kč",
            location="Praha",
            url="",
            description="Kapacita: 32 GB, Typ: DDR5 SO-DIMM",
        )
        self.assertIsNone(get_junk_reason(ram_footer, check_description=True))
        self.assertEqual(get_junk_reason(ram_sodimm_desc, check_description=True), "laptop/server RAM")

        # 8) Sbazar PC with 'Intel Ultra 7' (without 'Core') + RTX 5060 must be classified as 'pc', not 'component:ram'
        self.assertEqual(
            _infer_kind_and_component("Herní 20jádro Intel Ultra 7, 16GB DDR5,RTX5060 8GB", 68),
            ("pc", ""),
        )

    def test_full_audit_fixes_and_typo_safety(self) -> None:
        # 1) CPU negative denylist rejects car parts & ancient LGA1151/Core 2 Duo,
        #    while NEVER dropping typos or shorthand like "AMD 7600", "Rizen 7800 X3D", or "265k novy"!
        car_part = Listing(id="a:1", source="Aukro", kind="component", component_type="cpu", title="TELESKOPICKÝ VÁLEC AUDI A7 C8 2.0 265KM", price_raw="1000 Kč", location="", url="")
        old_i7 = Listing(id="a:2", source="Aukro", kind="component", component_type="cpu", title="Procesor Intel Core i7-7700K - Socket 1151", price_raw="2000 Kč", location="", url="")
        old_c2d = Listing(id="a:3", source="Aukro", kind="component", component_type="cpu", title="Intel Core 2 Duo E7600", price_raw="200 Kč", location="", url="")
        typo_ryzen = Listing(id="b:1", source="Bazoš", kind="component", component_type="cpu", title="Rizen 7800 X3D bez krabice", price_raw="6500 Kč", location="", url="")
        short_7600 = Listing(id="b:2", source="Bazoš", kind="component", component_type="cpu", title="AMD 7600 zanovni", price_raw="3200 Kč", location="", url="")
        short_265k = Listing(id="b:3", source="Bazoš", kind="component", component_type="cpu", title="265k novy", price_raw="6000 Kč", location="", url="")
        self.assertEqual(get_junk_reason(car_part), "non-PC auto part")
        self.assertEqual(get_junk_reason(old_i7), "legacy pre-AM5/LGA1700 CPU")
        self.assertEqual(get_junk_reason(old_c2d), "legacy pre-AM5/LGA1700 CPU")
        self.assertIsNone(get_junk_reason(typo_ryzen))
        self.assertIsNone(get_junk_reason(short_7600))
        self.assertIsNone(get_junk_reason(short_265k))

        # 2) Unicode multiplication sign '2×8GB' MUST NOT be dropped as 'RAM < 16GB'
        ram_unicode = Listing(id="b:4", source="Bazoš", kind="component", component_type="ram", title="Kingston Fury DDR5 2×8GB 6000MHz", price_raw="2000 Kč", location="", url="")
        self.assertIsNone(get_junk_reason(ram_unicode))

        # 3) Broad keywords 'ultra' / 'plus' must be stripped & repaired by normalize_and_dedupe_items
        repaired = normalize_and_dedupe_items({
            "Intel Core Ultra 9 295K Plus": {
                "name": "Intel Core Ultra 9 295K Plus",
                "category": "cpu",
                "price_warranty_czk": 7500,
                "price_no_warranty_czk": 6500,
                "keywords": ["ultra", "295k", "plus"],
                "updated_at": "2026-12-21T00:00:00+01:00",
            }
        })
        kws = repaired["Intel Core Ultra 9 295K Plus"]["keywords"]
        self.assertEqual(kws, ["295k"])
        self.assertNotIn("ultra", kws)
        self.assertNotIn("plus", kws)

        # 4) Live Aukro auction syncs bid price & auto-prunes when current bid > max_bid_czk
        class _FakeAukroClient:
            def __init__(self, payload: dict) -> None:
                self._payload = payload

            def request_json(self, *args, **kwargs):
                return self._payload

        active_deal = {"id": "aukro:7144992215", "is_auction": True, "max_bid_czk": 1800, "current_price_czk": 764, "listed_price": "764 Kč", "auction_bids": 7}
        alive_ok = _is_aukro_listing_alive(
            _FakeAukroClient({"itemState": "ACTIVE", "quantity": 1, "endingTime": "2099-01-01T12:00:00Z", "price": {"amount": 1250, "currency": "CZK"}, "buyNowActive": False, "buyersCountRelative": 11}),
            "aukro:7144992215",
            deal=active_deal,
        )
        self.assertTrue(alive_ok)
        self.assertEqual(active_deal["current_price_czk"], 1250)
        self.assertEqual(active_deal["auction_bids"], 11)

        outbid_ok = _is_aukro_listing_alive(
            _FakeAukroClient({"itemState": "ACTIVE", "quantity": 1, "endingTime": "2099-01-01T12:00:00Z", "price": {"amount": 2100, "currency": "CZK"}, "buyNowActive": False, "buyersCountRelative": 16}),
            "aukro:7144992215",
            deal=active_deal,
        )
        self.assertFalse(outbid_ok)

        # 5) Bazoš liveness returns None (NEVER False) on HTTP 200 transient page missing both deletion banner & popisdetail
        class _FakeBazosSess:
            def get(self, url, **kwargs):
                return type("_R", (), {"status_code": 200, "url": url, "encoding": "utf-8", "text": "<html><body>Maintenance</body></html>"})()

        self.assertIsNone(_is_bazos_listing_alive(_FakeBazosSess(), "https://pc.bazos.cz/inzerat/12345/pc.php"))

        # 6) 'Dohodou' (price: None) listing re-evaluates once when seller later adds a real numeric price
        self.assertTrue(is_newly_priced_listing(None, 28000, outcome="evaluated", was_emailed=False))
        self.assertFalse(is_newly_priced_listing(None, 28000, outcome="junk", was_emailed=False))
        self.assertFalse(is_newly_priced_listing(30000, 28000, outcome="evaluated", was_emailed=False))

        # 7) All 76 Czech districts covered (including Vyšší Brod, Český Krumlov without PSČ)
        ck = estimate_travel_from_prague("Vyšší Brod, Český Krumlov")
        self.assertIsNotNone(ck)
        assert ck is not None
        self.assertGreaterEqual(ck.distance_km, 170)

        # 8) Generic NVMe 'směs' sales count toward Czech liquidity in price_guide
        self.assertEqual(_czech_sales_for_catalog_item("NVMe M.2 2TB (kvalitní 3D TLC)", {"NVMe M.2 2TB (směs)": 5}), 5)

        # 9) Dashboard includes private Gist inventory, own-PC builder, split single/group sell, tooltips & mobile CSS
        html_text = (Path(__file__).resolve().parent.parent / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("syncLedgerFromGist", html_text)
        self.assertIn("recommendItemStrategy", html_text)
        self.assertIn("openSingleSaleModal", html_text)
        self.assertIn("openGroupSaleModal", html_text)
        self.assertIn("toggleKeepItem", html_text)
        self.assertIn("renderMyPcTab", html_text)
        self.assertIn("openImportLedgerModal", html_text)
        self.assertIn("setupGlobalTooltips", html_text)
        self.assertIn("autoSyncLedgerGuidePrices", html_text)
        self.assertIn("openEditItemEstModal", html_text)
        self.assertIn("@media (max-width: 720px)", html_text)
        self.assertNotIn("Utrženo ze starých dílů", html_text)
        # 10) Mini PC / NUC / laptop-GPU boxes must be detected as whole-unit-only (never part-out)
        self.assertTrue(_is_whole_unit_only_pc("Mini PC ASUS ROG GR70 (RTX 5070 Laptop 8GB)"))
        self.assertTrue(_is_whole_unit_only_pc("ASUS ROG NUC 970"))
        self.assertTrue(_is_whole_unit_only_pc("Minisforum AtomMan G7"))
        self.assertFalse(_is_whole_unit_only_pc("Herní PC Ryzen 7 7800X3D + RTX 5070 12GB"))
        self.assertIn("is_whole_unit_only", html_text)
        self.assertIn("Prodej vcelku (nerozebíratelné Mini PC)", html_text)
        self.assertNotIn("ghp_", html_text.replace("ghp_...", ""))

    def test_velocity_repost_detection_age_inheritance_and_overpriced_cap(self) -> None:
        from velocity_tracker import (
            export_velocity_stats_summary,
            format_velocity_history_for_prompt,
            update_velocity_history,
        )

        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        t_repost = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
        t_stale = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)

        hist: dict = {"listings": {}}
        # Day 1: seller posts RTX 5070 in Brno (602 00) AND another overpriced RTX 5070 in Ostrava
        update_velocity_history(
            hist,
            {
                "bazos:100": {
                    "source": "Bazoš",
                    "title": "ASUS TUF RTX 5070 12GB OC záruka Alza",
                    "location": "Brno, 602 00",
                    "description": "Použitá 2 měsíce v tichém PC, kompletní balení, předání Brno střed.",
                    "price_czk": 14500,
                    "component_type": "gpu",
                    "url": "https://pc.bazos.cz/inzerat/100/rtx.php",
                },
                "bazos:200": {
                    "source": "Bazoš",
                    "title": "MSI Ventus RTX 5070 12GB nová",
                    "location": "Ostrava, 700 30",
                    "description": "Úplně nová nerozbalená karta, cena pevná.",
                    "price_czk": 21000,  # > 115% of 14 500 ref -> overpriced removal!
                    "component_type": "gpu",
                    "url": "https://pc.bazos.cz/inzerat/200/rtx.php",
                },
            },
            now_utc=t0,
        )

        # Day 3: bazos:100 disappears and same seller re-posts as bazos:101 in Brno (602 00);
        #        bazos:200 disappears at 21 000 Kč (> 115% of 14 500 Kč reference);
        #        bazos:300 is a DIFFERENT seller in Prague with a different RTX 5070 (must NOT match bazos:100).
        st = update_velocity_history(
            hist,
            {
                "bazos:101": {
                    "source": "Bazoš",
                    "title": "ASUS TUF RTX 5070 12GB OC se zárukou Alza",
                    "location": "Brno, 602 00",
                    "description": "Použitá 2 měsíce v tichém PC, kompletní balení, osobní předání Brno střed.",
                    "price_czk": 14500,
                    "component_type": "gpu",
                    "url": "https://pc.bazos.cz/inzerat/101/rtx.php",
                },
                "bazos:300": {
                    "source": "Bazoš",
                    "title": "Gigabyte Windforce RTX 5070 12GB",
                    "location": "Praha 5, 150 00",
                    "description": "Koupeno v Datartu, bez krabice, jen osobka Smíchov.",
                    "price_czk": 13500,
                    "component_type": "gpu",
                    "url": "https://pc.bazos.cz/inzerat/300/rtx.php",
                },
            },
            now_utc=t_repost,
            status_checker=lambda _id, _url: "gone",
            reference_prices={"RTX 5070 12GB": 14500},
        )
        self.assertEqual(hist["listings"]["bazos:100"]["status"], "repost")
        self.assertEqual(hist["listings"]["bazos:100"]["repost_of_id"], "bazos:101")
        self.assertEqual(hist["listings"]["bazos:200"]["status"], "removed_overpriced")
        self.assertEqual(st["reposts_detected"], 1)
        self.assertEqual(st["overpriced_removed"], 1)
        # bazos:101 MUST inherit original_first_seen from bazos:100 (Dec 1)
        self.assertEqual(hist["listings"]["bazos:101"]["original_first_seen"], t0.isoformat())

        # Day 16: bazos:101 is still active -> inherited age (15 days >= 14d) MUST mark it stale_unsold!
        update_velocity_history(
            hist,
            {
                "bazos:101": {
                    "source": "Bazoš",
                    "title": "ASUS TUF RTX 5070 12GB OC se zárukou Alza",
                    "location": "Brno, 602 00",
                    "description": "Použitá 2 měsíce v tichém PC, kompletní balení, osobní předání Brno střed.",
                    "price_czk": 14500,
                    "component_type": "gpu",
                    "url": "https://pc.bazos.cz/inzerat/101/rtx.php",
                },
            },
            now_utc=t_stale,
            status_checker=lambda _id, _url: "alive",
        )
        self.assertTrue(hist["listings"]["bazos:101"]["is_stale_unsold"])

        summary = export_velocity_stats_summary(hist, now_utc=t_stale)
        self.assertEqual(summary["counts_by_status"]["repost"], 1)
        self.assertEqual(summary["counts_by_status"]["removed_overpriced"], 1)
        self.assertEqual(summary["counts_by_status"]["fast_sale"], 0)
        prompt_txt, counts = format_velocity_history_for_prompt(hist, now_utc=t_stale, min_sales_to_report=1)
        self.assertEqual(counts.get("RTX 5070 12GB", 0), 0)
        self.assertIn("strop ČR", prompt_txt)

    def test_sbazar_observed_components_records_location_and_description(self) -> None:
        from scrapers.sbazar import scrape_sbazar_listings

        fake_item = {
            "id": 998877,
            "name": "ASUS TUF RTX 5070 12GB OC",
            "seo_name": "998877-asus-tuf-rtx-5070",
            "price": 14500,
            "price_by_agreement": False,
            "category": {"id": 57},
            "locality": {"municipality": "Brno", "district": "Brno-město"},
            "description": "Plně funkční karta v záruce Alza.",
        }
        fake_resp = type(
            "_R",
            (),
            {
                "status_code": 200,
                "raise_for_status": lambda self: None,
                "json": lambda self: {"results": [fake_item]},
            },
        )()

        class _FakeSess:
            headers: dict = {}

            def get(self, *args, **kwargs):
                return fake_resp

            def close(self):
                pass

        observed: dict[str, dict] = {}
        with patch("scrapers.sbazar.requests.Session", return_value=_FakeSess()):
            scrape_sbazar_listings(
                include_pcs=False,
                include_components=True,
                seen_map={},
                fetch_details=False,
                delay_seconds=0.0,
                observed_components_out=observed,
            )
        self.assertIn("sbazar:998877", observed)
        self.assertIn("Brno", observed["sbazar:998877"]["location"])
        self.assertIn("Alza", observed["sbazar:998877"]["description"])

    def test_full_codebase_audit_guards_and_fixes(self) -> None:
        from deals_store import prune_inactive_deals
        from notifier import build_html_email, build_plain_text
        from price_guide import lookup_guide_price_for_canonical
        from scrapers.policy import is_in_price_guide_scope

        # 1) Workstation / PRO / hallucinated entries rejected by policy scope & LEGACY_OBSOLETE_KEYS
        self.assertFalse(is_in_price_guide_scope("NVIDIA RTX 2000 Ada 16GB", "gpu"))
        self.assertFalse(is_in_price_guide_scope("Radeon AI PRO R9700 32GB", "gpu"))
        self.assertFalse(is_in_price_guide_scope("AMD Ryzen 9 PRO 9965X3D", "cpu"))

        # 2) Slow DDR5 canonical key applies -12% vs 6000 CL30 guide reference
        sample_guide = {
            "items": {
                "DDR5 32GB (2x16GB 6000 CL30)": {
                    "name": "DDR5 32GB (2x16GB 6000 CL30)",
                    "category": "ram",
                    "price_warranty_czk": 10000,
                    "price_no_warranty_czk": 10000,
                }
            }
        }
        self.assertEqual(lookup_guide_price_for_canonical("DDR5 32GB (6000+ MHz)", sample_guide), 10000)
        self.assertEqual(lookup_guide_price_for_canonical("DDR5 32GB (≤5600 MHz / běžné)", sample_guide), 8800)

        # 3) deals_store prunes locally expired Aukro auctions with 0 HTTP calls
        deals_data = {
            "pc_deals": [
                {
                    "id": "aukro:7777777",
                    "title": "Expired Aukro Auction",
                    "is_auction": True,
                    "auction_end_iso": "2020-01-01T12:00:00Z",
                    "url": "https://aukro.cz/expired-7777777",
                }
            ],
            "component_deals": [],
        }
        with patch("deals_store.AukroClient") as mock_aukro_cls:
            removed = prune_inactive_deals(deals_data, delay_seconds=0.0)
            self.assertEqual(removed, 1)
            self.assertEqual(deals_data["pc_deals"], [])
            mock_aukro_cls.return_value.request_json.assert_not_called()

        # 4) Notifier renders whole-unit Mini PC without fake 'Individuální rozprodej'
        mini_pc = PCDeal(
            id="bazos:777001",
            title="ASUS ROG NUC 970 Mini PC",
            listed_price="28 000 Kč",
            location="Praha 4",
            component_breakdown=[
                ComponentValuation(part="Mini PC (celek)", spec="ROG NUC 970", estimated_min_czk=33000, estimated_max_czk=37000, estimated_resale_czk=35000),
            ],
            total_min_czk=33000,
            total_max_czk=37000,
            total_estimated_value_czk=35000,
            profit_min_czk=5000,
            profit_max_czk=9000,
            estimated_profit_or_savings_czk=7000,
            verdict="Prodej vcelku.",
            is_whole_unit_only=True,
            liquidity="low",
        )
        res_mini = EvaluationResult(pc_deals=[mini_pc])
        html_out = build_html_email(res_mini)
        txt_out = build_plain_text(res_mini)
        self.assertIn("Mini PC (jen vcelku)", html_out)
        self.assertIn("Prodej vcelku (nerozebíratelné Mini PC)", html_out)
        self.assertNotIn("Individuální rozprodej", html_out)
        self.assertIn("[MINI PC JEN VCELKU]", txt_out)
        self.assertIn("Prodej vcelku (Mini PC)", txt_out)
        self.assertIn("(prodej vcelku)", txt_out)

        # 5) Truncated Phase 1 finalists stay UNSEEN (not in evaluated_ids) + deterministic post-math guards
        listings = [
            Listing(id="bazos:p1_keep", source="Bazoš", kind="pc", title="Herní PC RTX 5070 7800X3D", price_raw="30 000 Kč", price_czk=30000, location="Praha", url="https://pc.bazos.cz/1"),
            Listing(id="bazos:p1_defer", source="Bazoš", kind="pc", title="Herní PC RTX 4080 9800X3D", price_raw="45 000 Kč", price_czk=45000, location="Brno", url="https://pc.bazos.cz/2"),
            Listing(id="aukro:p2_overbid", source="Aukro", kind="pc", title="Herní PC RTX 4090 Aukce", price_raw="71 500 Kč (Aukce)", price_czk=71500, location="Praha", url="https://aukro.cz/1", is_auction_only=True),
            Listing(id="bazos:comp_weak", source="Bazoš", kind="component", component_type="gpu", title="RTX 4070 12GB", price_raw="11 200 Kč", price_czk=11200, location="Praha", url="https://pc.bazos.cz/3"),
        ]

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                if config.response_schema is Phase1Result:
                    return _FakeResp(
                        Phase1Result(
                            candidates=[
                                Phase1Candidate(id="bazos:p1_keep", priority_score=9, short_note="top"),
                                Phase1Candidate(id="bazos:comp_weak", priority_score=8, short_note="weak comp"),
                                Phase1Candidate(id="bazos:p1_defer", priority_score=6, short_note="deferred by cap"),
                            ]
                        ).model_dump_json()
                    )
                if config.response_schema is EvaluationResult:
                    return _FakeResp(
                        EvaluationResult(
                            pc_deals=[
                                # Sub-threshold fixed-price PC (+1500 Kč < 2500 Kč floor) -> MUST be dropped!
                                PCDeal(
                                    id="bazos:p1_keep",
                                    title="Herní PC RTX 5070",
                                    listed_price="30 000 Kč",
                                    location="Praha",
                                    component_breakdown=[ComponentValuation(part="PC", spec="RTX 5070", estimated_min_czk=30500, estimated_max_czk=32500, estimated_resale_czk=31500)],
                                    total_min_czk=30500,
                                    total_max_czk=32500,
                                    total_estimated_value_czk=31500,
                                    profit_min_czk=500,
                                    profit_max_czk=2500,
                                    estimated_profit_or_savings_czk=1500,
                                    verdict="Malý zisk.",
                                    verification_risk="low",
                                ),
                                # Auction where AI over-recommended max_bid=72000 on high-risk 72.4k min -> Python caps to 70400 < curr 71500 -> MUST be dropped!
                                PCDeal(
                                    id="aukro:p2_overbid",
                                    title="HP OMEN RTX 4090",
                                    listed_price="71 500 Kč (Aukce)",
                                    location="Praha",
                                    component_breakdown=[ComponentValuation(part="PC", spec="4090 OEM", estimated_min_czk=72400, estimated_max_czk=85200, estimated_resale_czk=78800)],
                                    total_min_czk=72400,
                                    total_max_czk=85200,
                                    total_estimated_value_czk=78800,
                                    profit_min_czk=900,
                                    profit_max_czk=13700,
                                    estimated_profit_or_savings_czk=7300,
                                    verdict="Aukce.",
                                    is_auction=True,
                                    max_bid_czk=72000,
                                    verification_risk="high",
                                ),
                            ],
                            component_deals=[
                                # Sub-threshold component (+300 Kč < 500 Kč floor) -> MUST be dropped!
                                ComponentDeal(
                                    id="bazos:comp_weak",
                                    component_type="GPU",
                                    title="RTX 4070 12GB",
                                    listed_price="11 200 Kč",
                                    location="Praha",
                                    estimated_market_min_czk=11000,
                                    estimated_market_max_czk=12000,
                                    estimated_market_price_czk=11500,
                                    price_basis="ceník",
                                    estimated_discount_min_czk=-200,
                                    estimated_discount_max_czk=800,
                                    estimated_discount_czk=300,
                                    estimated_discount_min_pct=-2,
                                    estimated_discount_max_pct=7,
                                    estimated_discount_pct=3,
                                    verdict="Slabá sleva.",
                                ),
                            ],
                        ).model_dump_json()
                    )
                raise AssertionError(f"Unexpected schema: {config.response_schema}")

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.models = _FakeModels()

        with patch("evaluator.genai.Client", _FakeClient), patch("evaluator.time.sleep", lambda *_: None):
            eval_res, eval_ids = evaluate_listings(
                listings,
                market_context="CTX",
                api_key="test",
                skip_phase1_ids={"aukro:p2_overbid"},
                max_finalists=2,  # bazos:p1_keep + bazos:comp_weak fit; bazos:p1_defer is truncated!
            )
        # Deferred finalist MUST NOT be permanently locked in evaluated_ids!
        self.assertIn("bazos:p1_keep", eval_ids)
        self.assertIn("bazos:comp_weak", eval_ids)
        self.assertIn("aukro:p2_overbid", eval_ids)
        self.assertNotIn("bazos:p1_defer", eval_ids)
        # Deterministic guards dropped weak PC, weak component, and over-bid high-risk auction!
        self.assertEqual(eval_res.pc_deals, [])
        self.assertEqual(eval_res.component_deals, [])

        # 6) migrate_velocity_canonical_keys upgrades legacy AM5 & DDR5 buckets without data loss
        from velocity_tracker import migrate_velocity_canonical_keys

        legacy_hist = {
            "listings": {
                "bazos:m1": {
                    "canonical_key": "AM5 X670/X870 deska",
                    "category": "motherboard",
                    "max_age_days": 60,
                    "title": "ASUS ROG CROSSHAIR X870E HERO AM5",
                },
                "bazos:r1": {
                    "canonical_key": "DDR5 32GB (desktop)",
                    "category": "ram",
                    "max_age_days": 45,
                    "title": "Kingston FURY Beast 32GB (2x16GB) DDR5 6000MHz CL30",
                },
                "bazos:r2": {
                    "canonical_key": "DDR5 32GB (desktop)",
                    "category": "ram",
                    "max_age_days": 45,
                    "title": "Crucial 32GB DDR5 4800MHz",
                },
            }
        }
        migrated_n = migrate_velocity_canonical_keys(legacy_hist)
        self.assertEqual(migrated_n, 3)
        self.assertIn("vlajková", legacy_hist["listings"]["bazos:m1"]["canonical_key"])
        self.assertEqual(legacy_hist["listings"]["bazos:r1"]["canonical_key"], "DDR5 32GB (6000+ MHz)")
        self.assertEqual(legacy_hist["listings"]["bazos:r2"]["canonical_key"], "DDR5 32GB (≤5600 MHz / běžné)")

    def test_fast_mode_and_fail_open_phase2_context_slicing(self) -> None:
        from deals_store import prune_inactive_deals
        from evaluator import resolve_phase2_categories
        from price_guide import format_price_guide_for_prompt
        from scrapers.market_prices import format_aukro_rows_for_prompt
        from velocity_tracker import format_velocity_history_for_prompt

        clean_gpu = Listing(id="b:g1", source="Bazoš", kind="component", component_type="gpu", title="ASUS TUF RTX 5070 Ti 16GB OC", price_raw="21 000 Kč", price_czk=21000, location="Praha", url="")
        clean_ram = Listing(id="b:r1", source="Bazoš", kind="component", component_type="ram", title="Kingston FURY 32GB (2x16GB) DDR5 6000MHz CL30", price_raw="8 000 Kč", price_czk=8000, location="Praha", url="")
        clean_cpu = Listing(id="b:c1", source="Bazoš", kind="component", component_type="cpu", title="AMD Ryzen 7 9800X3D", price_raw="9 000 Kč", price_czk=9000, location="Praha", url="")
        typo_gpu = Listing(id="b:g2", source="Bazoš", kind="component", component_type="gpu", title="ASUS TUF RTX 5071TI 16GB", price_raw="19 000 Kč", price_czk=19000, location="Praha", url="")
        whole_pc = Listing(id="b:pc1", source="Bazoš", kind="pc", title="Herní PC RTX 5070 Ti 7800X3D", price_raw="39 000 Kč", price_czk=39000, location="Praha", url="")
        combo_plus = Listing(id="b:cb1", source="Bazoš", kind="component", component_type="cpu", title="Ryzen 7 7800X3D + MSI B650 Tomahawk", price_raw="9 500 Kč", price_czk=9500, location="Praha", url="")
        combo_cross = Listing(id="b:cb2", source="Bazoš", kind="component", component_type="cpu", title="Ryzen 7 7800X3D B650 Tomahawk", price_raw="9 500 Kč", price_czk=9500, location="Praha", url="")
        bundle_desc = Listing(id="b:bd1", source="Bazoš", kind="component", component_type="gpu", title="ASUS TUF RTX 5070 Ti 16GB", price_raw="22 000 Kč", price_czk=22000, location="Praha", url="", description="V ceně i deska AM5.")

        # 1) Strict fail-open guarantees
        self.assertIsNone(resolve_phase2_categories([whole_pc]))
        self.assertIsNone(resolve_phase2_categories([typo_gpu]))
        self.assertIsNone(resolve_phase2_categories([clean_gpu, typo_gpu]))
        self.assertIsNone(resolve_phase2_categories([clean_gpu, whole_pc]))
        self.assertIsNone(resolve_phase2_categories([combo_plus]))
        self.assertIsNone(resolve_phase2_categories([combo_cross]))
        self.assertIsNone(resolve_phase2_categories([bundle_desc]))
        self.assertIsNone(resolve_phase2_categories([clean_gpu, clean_ram, clean_cpu]))  # >=3 categories -> full context
        self.assertEqual(resolve_phase2_categories([clean_gpu]), {"gpu"})
        self.assertEqual(resolve_phase2_categories([clean_gpu, clean_ram]), {"gpu", "ram"})

        # 2) Category filtering & compact Phase 1 guide formatting
        sample_guide = {
            "updated_at_cz": "24.12.2026",
            "items": {
                "RTX 5070 Ti 16GB": {"name": "RTX 5070 Ti 16GB", "category": "gpu", "price_warranty_czk": 22500, "price_no_warranty_czk": 20000, "source_tier": 1, "basis": "Aukro median"},
                "Ryzen 7 9800X3D": {"name": "Ryzen 7 9800X3D", "category": "cpu", "price_warranty_czk": 10500, "price_no_warranty_czk": 9200, "source_tier": 1, "basis": "Aukro median"},
            },
        }
        compact_txt = format_price_guide_for_prompt(sample_guide, compact=True)
        self.assertIn("RTX 5070 Ti 16GB", compact_txt)
        self.assertIn("Ryzen 7 9800X3D", compact_txt)
        self.assertNotIn("Aukro median", compact_txt)

        gpu_only_guide = format_price_guide_for_prompt(sample_guide, categories={"gpu"})
        self.assertIn("RTX 5070 Ti 16GB", gpu_only_guide)
        self.assertNotIn("Ryzen 7 9800X3D", gpu_only_guide)

        # 3) Cached Aukro Comps reconstruction & category filtering
        cached_aukro_rows = [
            {"name": "RTX 5070 Ti 16GB", "category": "gpu", "window": "≤60 dní", "sold_count": 3, "unsold_count": 1, "str_pct": 75, "q1": 21000, "median": 22500, "q3": 23500, "min_unsold_czk": 24900, "samples": [{"title": "TUF 5070 Ti", "price_czk": 22500, "sale_type": "aukce", "date": "2026-12-20"}]},
            {"name": "DDR5 32GB (6000+ MHz)", "category": "ram", "window": "≤30 dní", "sold_count": 4, "unsold_count": 2, "str_pct": 67, "q1": 9000, "median": 9500, "q3": 10000, "min_unsold_czk": 10900, "samples": []},
        ]
        aukro_gpu_txt = format_aukro_rows_for_prompt(cached_aukro_rows, categories={"gpu"})
        self.assertIn("RTX 5070 Ti 16GB", aukro_gpu_txt)
        self.assertNotIn("DDR5 32GB", aukro_gpu_txt)

        # 4) Velocity DB category filtering
        now_dt = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
        vel_hist = {
            "listings": {
                "bazos:v1": {"canonical_key": "RTX 5070 Ti 16GB", "category": "gpu", "max_age_days": 60, "last_price": 22000, "status": "active", "is_stale_unsold": True},
                "bazos:v2": {"canonical_key": "DDR5 32GB (6000+ MHz)", "category": "ram", "max_age_days": 45, "last_price": 11000, "status": "active", "is_stale_unsold": True},
            }
        }
        vel_gpu_txt, _ = format_velocity_history_for_prompt(vel_hist, now_utc=now_dt, categories={"gpu"})
        self.assertIn("RTX 5070 Ti 16GB", vel_gpu_txt)
        self.assertNotIn("DDR5 32GB", vel_gpu_txt)

        # 5) local_only=True in prune_inactive_deals performs 0 HTTP calls & prunes expired Aukro auction
        deals_data = {
            "pc_deals": [
                {"id": "bazos:123", "title": "Active Bazos PC", "url": "https://pc.bazos.cz/inzerat/123/pc.php"},
                {"id": "aukro:999", "title": "Expired Auction", "is_auction": True, "auction_end_iso": "2020-01-01T10:00:00Z", "url": "https://aukro.cz/x-999"},
                {"id": "aukro:888", "title": "Future Auction", "is_auction": True, "auction_end_iso": "2099-01-01T10:00:00Z", "url": "https://aukro.cz/x-888"},
            ],
            "component_deals": [],
        }
        with patch("deals_store.requests.Session") as mock_sess, patch("deals_store.AukroClient") as mock_aukro:
            removed = prune_inactive_deals(deals_data, local_only=True)
            self.assertEqual(removed, 1)
            self.assertEqual([d["id"] for d in deals_data["pc_deals"]], ["bazos:123", "aukro:888"])
            mock_sess.assert_not_called()
            mock_aukro.assert_not_called()

        # 6) evaluate_listings sends slim context to Phase 1 and calls phase2_context_builder per batch
        seen_prompts: dict[str, list[str]] = {"p1": [], "p2": []}

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                if config.response_schema is Phase1Result:
                    seen_prompts["p1"].append(str(config.system_instruction))
                    return _FakeResp(
                        Phase1Result(candidates=[Phase1Candidate(id="b:g1", priority_score=9, short_note="snipe")]).model_dump_json()
                    )
                if config.response_schema is EvaluationResult:
                    seen_prompts["p2"].append(str(config.system_instruction))
                    return _FakeResp(EvaluationResult().model_dump_json())
                raise AssertionError(f"Unexpected schema: {config.response_schema}")

        class _FakeClient:
            def __init__(self, api_key: str) -> None:
                self.models = _FakeModels()

        with patch("evaluator.genai.Client", _FakeClient), patch("evaluator.time.sleep", lambda *_: None):
            evaluate_listings(
                [clean_gpu],
                market_context="FULL_CONTEXT_ALL_CATEGORIES",
                phase1_market_context="SLIM_P1_GUIDE_ONLY",
                phase2_context_builder=lambda batch: "SCOPED_GPU_CONTEXT" if resolve_phase2_categories(batch) == {"gpu"} else "FULL_CONTEXT_ALL_CATEGORIES",
                api_key="test",
            )
        self.assertEqual(len(seen_prompts["p1"]), 1)
        self.assertIn("SLIM_P1_GUIDE_ONLY", seen_prompts["p1"][0])
        self.assertNotIn("FULL_CONTEXT_ALL_CATEGORIES", seen_prompts["p1"][0])
        self.assertEqual(len(seen_prompts["p2"]), 1)
        self.assertIn("SCOPED_GPU_CONTEXT", seen_prompts["p2"][0])

    def test_fast_mode_scraper_plans_and_no_junk_price_drop_spam(self) -> None:
        from scrapers.aukro import _collect_aukro_category
        from scrapers.sbazar import _build_sbazar_query_plan, scrape_sbazar_listings

        # 1) Sbazar fast_mode uses ONLY 3 newest chronological feeds (vs ~41 in full mode)
        full_plan = _build_sbazar_query_plan(fast_mode=False)
        fast_plan = _build_sbazar_query_plan(fast_mode=True)
        self.assertEqual(len(fast_plan), 3)
        self.assertGreater(len(full_plan), 20)
        self.assertTrue(all(phrase is None and offset == 0 for _, phrase, offset in fast_plan))

        # 2) Junk or previously-junk listings dropping in price MUST NOT spam 'price drop detected'
        junk_item = {
            "id": 555111,
            "name": "Procesor Intel Core i7-7700K LGA1151",
            "seo_name": "555111-i7-7700k",
            "price": 1200,
            "price_by_agreement": False,
            "category": {"id": 57},
            "locality": {"municipality": "Praha"},
            "description": "",
        }
        fake_resp = type(
            "_R",
            (),
            {
                "status_code": 200,
                "raise_for_status": lambda self: None,
                "json": lambda self: {"results": [junk_item]},
            },
        )()

        class _FakeSess:
            headers: dict = {}

            def get(self, *args, **kwargs):
                return fake_resp

            def close(self):
                pass

        with patch("scrapers.sbazar.requests.Session", return_value=_FakeSess()):
            with self.assertLogs("scrapers.sbazar", level="INFO") as cm:
                res = scrape_sbazar_listings(
                    include_pcs=False,
                    include_components=True,
                    seen_map={"sbazar:555111": {"price": 2500, "outcome": "evaluated", "emailed": False}},
                    fetch_details=False,
                    delay_seconds=0.0,
                    fast_mode=True,
                )
        self.assertEqual(res, [])
        self.assertFalse(any("price drop detected" in msg.lower() for msg in cm.output))

        # 3) Aukro fast_mode skips keyword queries (only 2 feed calls per category) & suppresses >15h auction price-drop spam
        calls: list[tuple[str | None, str]] = []

        def _fake_search(client, kw, cat, page_size=60, sort="startingTime:DESC", page=0):
            calls.append((kw, sort))
            return [
                {
                    "itemId": 9990001,
                    "itemName": "Herní PC RTX 5070 32GB DDR5",
                    "seoUrl": "herni-pc",
                    "price": {"amount": 25000, "currency": "CZK"},
                    "auction": True,
                    "buyNowActive": False,
                    "endingTime": "2099-01-01T12:00:00Z",  # >15h away -> deferred!
                }
            ]

        discovered: dict[str, Listing] = {}
        with patch("scrapers.aukro._search_aukro_query", side_effect=_fake_search):
            with self.assertLogs("scrapers.aukro", level="DEBUG") as cm_aukro:
                _collect_aukro_category(
                    client=None,  # type: ignore[arg-type]
                    category_seo_url="stolni-pocitace",
                    keywords=["rtx 5070", "ryzen 7800x3d"],
                    kind="pc",
                    component_type="",
                    seen_map={"aukro:9990001": {"price": 32000, "outcome": "evaluated", "emailed": False}},
                    force_reeval_ids=set(),
                    discovered=discovered,
                    delay_seconds=0.0,
                    fast_mode=True,
                )
        self.assertEqual(calls, [(None, "startingTime:DESC"), (None, "endingTime:ASC")])
        self.assertEqual(discovered, {})
        self.assertFalse(any("price drop detected" in msg.lower() for msg in cm_aukro.output))

    def test_eu_proxy_pool_exclude_before_slice_and_transient_retry(self) -> None:
        import requests
        import scrapers.aukro as aukro_mod
        from scrapers.proxy_pool import fetch_public_eu_proxies, normalize_proxy_url

        # 1) socks4/socks5 normalization forces remote DNS (socks4a/socks5h)
        self.assertEqual(normalize_proxy_url("socks5://1.2.3.4:1080"), "socks5h://1.2.3.4:1080")
        self.assertEqual(normalize_proxy_url("socks4://5.6.7.8:1080"), "socks4a://5.6.7.8:1080")

        # 2) Wave 2 exclude happens BEFORE slicing max_candidates (never returns empty on wave 2!)
        def _fake_get(url, **kwargs):
            if "proxyscrape" in url:
                txt = "socks5://10.0.0.1:1080\nsocks4://10.0.0.2:1080\nsocks5://10.0.0.3:1080\n"
                return type("_R", (), {"text": txt, "raise_for_status": lambda self: None})()
            if "geonode" in url:
                return type("_R", (), {"json": lambda self: {"data": []}, "raise_for_status": lambda self: None})()
            return type("_R", (), {"json": lambda self: [], "raise_for_status": lambda self: None})()

        with patch("scrapers.proxy_pool.requests.get", side_effect=_fake_get):
            wave1 = fetch_public_eu_proxies(max_candidates=2)
            self.assertEqual(wave1, ["socks5h://10.0.0.1:1080", "socks4a://10.0.0.2:1080"])
            wave2 = fetch_public_eu_proxies(max_candidates=2, exclude=set(wave1))
            self.assertEqual(wave2, ["socks5h://10.0.0.3:1080"])

        # 3) AukroClient retries 1 transient timeout on the SAME proxy without blacklisting it
        old_pool = list(aukro_mod._RUNTIME_PROXY_POOL)
        old_failed = set(aukro_mod._FAILED_PROXIES)
        old_idx = aukro_mod._LAST_WORKING_PROXY_INDEX
        old_waves = aukro_mod._AUTO_DISCOVERY_WAVES
        try:
            aukro_mod._RUNTIME_PROXY_POOL = ["socks5h://10.0.0.9:1080"]
            aukro_mod._FAILED_PROXIES = set()
            aukro_mod._LAST_WORKING_PROXY_INDEX = 0
            aukro_mod._AUTO_DISCOVERY_WAVES = 0

            attempts = {"n": 0}

            def _flaky_request(method, url, **kwargs):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise requests.ReadTimeout("transient 1-shot blip")
                return type(
                    "_R",
                    (),
                    {
                        "status_code": 200,
                        "raise_for_status": lambda self: None,
                        "json": lambda self: {"content": [{"itemId": 1}]},
                    },
                )()

            with aukro_mod.AukroClient() as client:
                with patch.object(client.session, "request", side_effect=_flaky_request), patch("scrapers.aukro.time.sleep", lambda *_: None):
                    data = client.request_json("POST", "https://aukro.cz/test", json_body={})
            self.assertEqual(attempts["n"], 2)
            self.assertEqual(data, {"content": [{"itemId": 1}]})
            self.assertEqual(aukro_mod._FAILED_PROXIES, set())
        finally:
            aukro_mod._RUNTIME_PROXY_POOL = old_pool
            aukro_mod._FAILED_PROXIES = old_failed
            aukro_mod._LAST_WORKING_PROXY_INDEX = old_idx
            aukro_mod._AUTO_DISCOVERY_WAVES = old_waves


if __name__ == "__main__":
    unittest.main()
