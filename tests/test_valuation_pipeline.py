from __future__ import annotations

import py_compile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from deals_store import apply_curator_summary, compute_deals_fingerprint
from evaluator import ComponentDeal, ComponentValuation, CuratorSummary, DealLiquidityTag, EvaluationResult, PCDeal, TopPick
from monitor import format_liquidity_context_for_curator
from notifier import build_html_email, build_plain_text
from price_guide import _czech_sales_for_catalog_item
from scrapers import Listing
from scrapers.aukro import AukroClient
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price
from scrapers.filters import get_junk_reason
from scrapers.proxy_pool import parse_proxy_env
from scrapers.sbazar import _infer_kind_and_component, _parse_sbazar_price
from velocity_tracker import export_velocity_stats_summary, format_velocity_history_for_prompt, update_velocity_history


class TestSyntaxAllModules(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        root = Path(__file__).resolve().parent.parent
        py_files = [
            p
            for p in root.rglob("*.py")
            if ".git" not in p.parts and ".venv" not in p.parts and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 10)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)
        # Also verify top-level monitor module imports cleanly
        import monitor  # noqa: F401
        self.assertTrue(callable(monitor.main))


class TestCanonicalClassifier(unittest.TestCase):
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

    def test_gpu_rejections_and_multi_model(self) -> None:
        rejected = [
            "Vyměním RTX 4080 za RTX 4090 s doplatkem",
            "RTX 4070 Super (výkonnější než RTX 3080)",
            "Vodní blok EKWB pro RTX 4090",
            "Grafická karta Repasované - GIGABYTE RTX 4080",
            "ASUS RTX 4080 16GB nefunkční na díly",
            "Prázdná krabice od RTX 5090",
            "Koupím RTX 5080 do 30 000 Kč",
            "Herní PC s RTX 4080 Super a Ryzen 7800X3D",
        ]
        for title in rejected:
            with self.subTest(title=title):
                self.assertIsNone(classify_component_title(title, category_hint="gpu"))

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

    def test_ssd_qlc_vs_tlc_vs_unknown_and_sata(self) -> None:
        cases = [
            ("Samsung 990 PRO 2TB NVMe M.2", "ssd", "NVMe M.2 2TB (kvalitní 3D TLC)"),
            ("WD Black SN850X 1TB M.2 NVMe", "ssd", "NVMe M.2 1TB (kvalitní 3D TLC)"),
            ("Kingston NV3 1TB NVMe M.2", "ssd", "NVMe M.2 1TB (entry / QLC)"),
            ("WD Black SN850X 4TB M.2 NVMe", "ssd", "NVMe M.2 4TB (kvalitní 3D TLC)"),
            ("ADATA Legend 860 2TB NVMe M.2", "ssd", "NVMe M.2 2TB (entry / QLC)"),
            ("Kingston NV3 2TB M.2 PCIe 4.0", "ssd", "NVMe M.2 2TB (entry / QLC)"),
            ("NVMe M.2 SSD 2TB bez modelu", "ssd", "NVMe M.2 2TB (směs)"),
            ("WD Blue SA510 4TB 2.5\" SATA SSD", "ssd", None),
            ("Samsung T9 Portable Externí SSD 4TB", "ssd", None),
            ("SSD NVMe 1TB a 2TB", "ssd", None),
        ]
        for title, hint, expected in cases:
            with self.subTest(title=title):
                res = classify_component_title(title, category_hint=hint)
                self.assertEqual(res.canonical_key if res else None, expected)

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


class TestPriceStatsAndSanity(unittest.TestCase):
    def test_iqr_drops_broken_outlier_and_weights_recency(self) -> None:
        # Realistic 4080 sample with one broken 4,899 CZK outlier
        self.assertFalse(is_sane_price("RTX 4080 16GB", 4899))
        self.assertTrue(is_sane_price("RTX 4080 16GB", 18200))

        # Even if a low outlier slips into compute_price_stats, IQR drops it
        stats = compute_price_stats(
            [
                (4899, 55.0),  # extreme low outlier
                (18200, 12.0),
                (19000, 5.0),
                (19500, 3.0),
                (20000, 25.0),
                (20500, 40.0),
            ]
        )
        self.assertIsNotNone(stats)
        assert stats is not None
        self.assertEqual(stats.count_raw, 6)
        self.assertEqual(stats.count_clean, 5)
        self.assertGreaterEqual(stats.q1, 18200)
        self.assertLessEqual(stats.q3, 20500)


class TestSbazarParserAndVelocityTracker(unittest.TestCase):
    def test_sbazar_kind_and_price_parsing(self) -> None:
        self.assertEqual(_infer_kind_and_component("Herní PC | Ryzen 7 9800X3D, RTX 4080 Super", 68), ("pc", ""))
        self.assertEqual(_infer_kind_and_component("ASUS ROG Strix RTX 4080 16GB GDDR6X", 68), ("component", "gpu"))
        self.assertEqual(_infer_kind_and_component("Samsung 990 PRO 2TB NVMe M.2", 144), ("component", "ssd"))
        self.assertEqual(_infer_kind_and_component("Kingston Fury 64GB DDR5 6000 CL30", 57), ("component", "ram"))
        self.assertEqual(_parse_sbazar_price({"price": 24500, "price_by_agreement": False}), ("24 500 Kč", 24500))
        self.assertEqual(_parse_sbazar_price({"price": 1, "price_by_agreement": True}), ("Dohodou", None))

    def test_three_portal_fast_sale_stale_ceiling_and_retention(self) -> None:
        t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
        history: dict = {"updated_at": None, "listings": {}}

        # Day 0: observe 3 cards across Bazoš, Sbazar, and Aukro Buy-It-Now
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
            "aukro:3": {
                "id": "aukro:3",
                "source": "Aukro",
                "url": "https://aukro.cz/rtx-5070-ti-3",
                "title": "ASUS TUF RTX 5070 Ti 16GB OC",
                "price_czk": 34500,
                "component_type": "gpu",
            },
        }
        update_velocity_history(history, observed_day0, now_utc=t0, status_checker=lambda *_: "alive")
        self.assertEqual(len(history["listings"]), 3)

        # Day 2: bazos:1 and sbazar:2 disappear (deleted -> fast_sale)
        t2 = t0 + timedelta(days=2)
        update_velocity_history(
            history,
            {"aukro:3": observed_day0["aukro:3"]},
            now_utc=t2,
            status_checker=lambda *_: "gone",
        )
        self.assertEqual(history["listings"]["bazos:1"]["status"], "fast_sale")
        self.assertEqual(history["listings"]["sbazar:2"]["status"], "fast_sale")

        # Day 15: aukro:3 is still listed -> stale_unsold ceiling!
        t15 = t0 + timedelta(days=15)
        update_velocity_history(
            history,
            {"aukro:3": observed_day0["aukro:3"]},
            now_utc=t15,
            status_checker=lambda *_: "alive",
        )
        self.assertTrue(history["listings"]["aukro:3"]["is_stale_unsold"])

        # Day 16: seller drops aukro:3 price by >3% -> stale flag resets so lower price isn't falsely a ceiling!
        t16 = t0 + timedelta(days=16)
        discounted_aukro = {**observed_day0["aukro:3"], "price_czk": 29500}
        update_velocity_history(
            history,
            {"aukro:3": discounted_aukro},
            now_utc=t16,
            status_checker=lambda *_: "alive",
        )
        self.assertFalse(history["listings"]["aukro:3"]["is_stale_unsold"])
        # Restore stale flag at original price for summary check below
        history["listings"]["aukro:3"]["is_stale_unsold"] = True
        history["listings"]["aukro:3"]["last_price"] = 34500

        txt, counts = format_velocity_history_for_prompt(history, now_utc=t15)
        self.assertEqual(counts.get("RTX 5070 Ti 16GB"), 2)
        self.assertIn("[Bazoš]", txt)
        self.assertIn("[Sbazar]", txt)
        self.assertIn("27 000", txt)
        self.assertIn("34 500", txt)
        self.assertIn("neprodáno ≥14d", txt)

        summary = export_velocity_stats_summary(history, now_utc=t15)
        self.assertEqual(summary["total_tracked"], 3)
        self.assertEqual(summary["counts_by_source"]["Bazoš"], 1)
        self.assertEqual(summary["counts_by_source"]["Sbazar"], 1)
        self.assertEqual(summary["counts_by_source"]["Aukro"], 1)
        self.assertEqual(summary["counts_by_status"]["fast_sale"], 2)
        self.assertEqual(summary["counts_by_status"]["stale_unsold"], 1)
        self.assertEqual(len(summary["rows"]), 1)
        self.assertEqual(summary["rows"][0]["min_stale_czk"], 34500)

        # Day 70: closed entries >60 days old are pruned automatically
        t70 = t0 + timedelta(days=70)
        update_velocity_history(history, {}, now_utc=t70, status_checker=lambda *_: "alive")
        self.assertNotIn("bazos:1", history["listings"])
        self.assertNotIn("sbazar:2", history["listings"])


class TestCatalogMappingAndNotifier(unittest.TestCase):
    def test_filters_allow_16gb_ddr5_and_1tb_nvme(self) -> None:
        ram_16 = Listing(id="b:1", source="Bazoš", kind="component", component_type="ram", title="Kingston Fury 16GB DDR5 6000", price_raw="1 Kč", location="", url="")
        ram_8 = Listing(id="b:2", source="Bazoš", kind="component", component_type="ram", title="Crucial 8GB DDR5 4800", price_raw="500 Kč", location="", url="")
        ssd_1tb = Listing(id="b:3", source="Bazoš", kind="component", component_type="ssd", title="Samsung 990 PRO 1TB NVMe M.2", price_raw="1500 Kč", location="", url="", description="1TB NVMe")
        ssd_512 = Listing(id="b:4", source="Bazoš", kind="component", component_type="ssd", title="Samsung 980 512GB NVMe M.2", price_raw="800 Kč", location="", url="", description="512GB")
        ssd_sata = Listing(id="b:5", source="Bazoš", kind="component", component_type="ssd", title='Crucial MX500 2TB 2.5" SSD', price_raw="2000 Kč", location="", url="", description="2TB")
        self.assertIsNone(get_junk_reason(ram_16, check_description=True))
        self.assertEqual(get_junk_reason(ram_8, check_description=True), "RAM < 16GB")
        self.assertIsNone(get_junk_reason(ssd_1tb, check_description=True))
        self.assertEqual(get_junk_reason(ssd_512, check_description=True), "SSD < 1TB")
        self.assertEqual(get_junk_reason(ssd_sata, check_description=True), "HDD/SATA non-NVMe")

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
                DealLiquidityTag(id="bazos:10", liquidity="high", liquidity_note="Čistá sestava v Praze, rychlý prodej."),
                DealLiquidityTag(id="aukro:30", liquidity="low", liquidity_note="Nízké STR 12 %."),
            ],
        )
        # Pre-populate bazos:20 with an existing Phase 2 liquidity tag to verify backfill does not overwrite it
        deals_data["pc_deals"][1]["liquidity"] = "medium"
        deals_data["pc_deals"][1]["liquidity_note"] = "Stávající Phase 2 odhad."
        apply_curator_summary(deals_data, summary, fp1)
        self.assertTrue(deals_data["pc_deals"][0]["is_top_pick"])
        self.assertFalse(deals_data["pc_deals"][1]["is_top_pick"])
        self.assertTrue(deals_data["component_deals"][0]["is_top_pick"])
        self.assertEqual(deals_data["pc_deals"][0]["liquidity"], "high")
        self.assertEqual(deals_data["pc_deals"][1]["liquidity"], "medium")
        self.assertEqual(deals_data["component_deals"][0]["liquidity"], "low")
        self.assertEqual(deals_data["executive_summary"]["deals_fingerprint"], fp1)

        # Price change must alter fingerprint
        deals_data["pc_deals"][0]["listed_price"] = "38 000 Kč"
        self.assertNotEqual(compute_deals_fingerprint(deals_data), fp1)

    def test_liquidity_context_and_aukro_404_does_not_blacklist_proxy(self) -> None:
        import requests as req

        ctx = format_liquidity_context_for_curator(
            aukro_rows=[
                {
                    "name": "RTX 5070 Ti 16GB",
                    "str_pct": 64,
                    "sold_count": 7,
                    "unsold_count": 4,
                    "window": "≤30 dní",
                }
            ],
            velocity_history={"listings": {}},
        )
        self.assertIn("RTX 5070 Ti 16GB", ctx)
        self.assertIn("STR 64%", ctx)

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

    def test_email_renders_ranges_bundle_and_aukro_fee(self) -> None:
        res = EvaluationResult(
            pc_deals=[
                PCDeal(
                    id="bazos:999",
                    title="Test PC RTX 5070 Ti / 9800X3D",
                    listed_price="45 000 Kč",
                    location="Praha",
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
        self.assertIn("⚡ Vysoká likvidita", html_out)
        self.assertIn("🐢 Nízká likvidita", html_out)
        self.assertIn("Likvidita: Vysoká", txt_out)
        self.assertIn("Likvidita: Nízká", txt_out)
        self.assertIn("50 000 – 56 000 Kč", html_out)
        self.assertIn("44 000 – 49 280 Kč", html_out)  # 50000*0.88 .. 56000*0.88
        self.assertIn("Individuální rozprodej: 50 000 – 56 000 Kč", txt_out)
        self.assertIn("Prodej vcelku (bundle -12 %): 44 000 – 49 280 Kč", txt_out)


if __name__ == "__main__":
    unittest.main()
