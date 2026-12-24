from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from evaluator import _ModelChainRunner, _build_cached_system_instruction
from scrapers.classifier import _classify_monitor
from scrapers.market_prices import fetch_aukro_market_stats
from scrapers.policy import is_in_price_guide_scope

logger = logging.getLogger(__name__)

PRAGUE_TZ = ZoneInfo("Europe/Prague")
MARKET_PRICES_FILE = Path(__file__).resolve().parent / "market_prices.json"
DOCS_MARKET_PRICES_FILE = Path(__file__).resolve().parent / "docs" / "market_prices.json"
PRICE_GUIDE_TTL_DAYS = 7
CUMULATIVE_SHIFT_THRESHOLD = 0.10  # 10% cumulative shift vs last_reeval_price_czk

DEFAULT_GUIDE_MODELS: list[str] = [
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-hydrogen",
]

# Clean canonical hardware catalog (~44 logical categories).
# Rules:
# - Merge only models within ~300–500 CZK resale of each other (e.g. 7900/7900X, 265K/265KF).
# - Split wherever resale differs by >= 1,000 CZK or architecture/tier differs (QLC vs 3D TLC, 9600X vs 9700X, etc.).
# - GPU AIB editions, DDR5 speeds/CL/4x kits, PCIe 5.0 SSDs, and peripherals are handled by the correction matrix in evaluator.py.
SEED_COMPONENTS: list[dict[str, str]] = [
    # GPUs (21 chips — full RTX 40 + RTX 50 series + AMD RX 7900/9070; AIB editions handled via correction matrix)
    {"name": "RTX 4060 8GB", "category": "gpu", "keywords": "4060"},
    {"name": "RTX 4060 Ti 8GB", "category": "gpu", "keywords": "4060 ti 8gb,4060 ti,4060ti"},
    {"name": "RTX 4060 Ti 16GB", "category": "gpu", "keywords": "4060 ti 16gb,4060ti 16gb"},
    {"name": "RTX 4070 12GB", "category": "gpu", "keywords": "4070"},
    {"name": "RTX 4070 Super 12GB", "category": "gpu", "keywords": "4070 super,4070s"},
    {"name": "RTX 4070 Ti 12GB", "category": "gpu", "keywords": "4070 ti,4070ti"},
    {"name": "RTX 4070 Ti Super 16GB", "category": "gpu", "keywords": "4070 ti super,4070ti super"},
    {"name": "RTX 4080 16GB", "category": "gpu", "keywords": "4080"},
    {"name": "RTX 4080 Super 16GB", "category": "gpu", "keywords": "4080 super,4080s"},
    {"name": "RTX 4090 24GB", "category": "gpu", "keywords": "4090"},
    {"name": "RTX 5060 8GB", "category": "gpu", "keywords": "5060"},
    {"name": "RTX 5060 Ti 8GB", "category": "gpu", "keywords": "5060 ti 8gb,5060 ti,5060ti"},
    {"name": "RTX 5060 Ti 16GB", "category": "gpu", "keywords": "5060 ti 16gb,5060ti 16gb"},
    {"name": "RTX 5070 12GB", "category": "gpu", "keywords": "5070"},
    {"name": "RTX 5070 Ti 16GB", "category": "gpu", "keywords": "5070 ti,5070ti"},
    {"name": "RTX 5080 16GB", "category": "gpu", "keywords": "5080"},
    {"name": "RTX 5090 32GB", "category": "gpu", "keywords": "5090"},
    {"name": "RX 7900 XT 20GB", "category": "gpu", "keywords": "7900 xt,7900xt"},
    {"name": "RX 7900 XTX 24GB", "category": "gpu", "keywords": "7900 xtx,7900xtx"},
    {"name": "RX 9070 16GB", "category": "gpu", "keywords": "9070"},
    {"name": "RX 9070 XT 16GB", "category": "gpu", "keywords": "9070 xt,9070xt"},
    # CPUs (16 clean tiers — no coarse merges across different price brackets)
    {"name": "Ryzen 5 7500F / 7600 / 7600X", "category": "cpu", "keywords": "7500f,ryzen 5 7600,ryzen 7600,7600x"},
    {"name": "Ryzen 5 9600X", "category": "cpu", "keywords": "9600x"},
    {"name": "Ryzen 7 7700 / 7700X", "category": "cpu", "keywords": "ryzen 7 7700,ryzen 7700,7700x"},
    {"name": "Ryzen 7 9700X", "category": "cpu", "keywords": "9700x"},
    {"name": "Ryzen 7 7800X3D", "category": "cpu", "keywords": "7800x3d"},
    {"name": "Ryzen 7 9800X3D", "category": "cpu", "keywords": "9800x3d"},
    {"name": "Ryzen 9 7900 / 7900X", "category": "cpu", "keywords": "ryzen 9 7900,ryzen 7900,7900x"},
    {"name": "Ryzen 9 7900X3D", "category": "cpu", "keywords": "7900x3d"},
    {"name": "Ryzen 9 7950X", "category": "cpu", "keywords": "7950x"},
    {"name": "Ryzen 9 7950X3D", "category": "cpu", "keywords": "7950x3d"},
    {"name": "Ryzen 9 9900X", "category": "cpu", "keywords": "9900x"},
    {"name": "Ryzen 9 9950X", "category": "cpu", "keywords": "9950x"},
    {"name": "Ryzen 9 9950X3D", "category": "cpu", "keywords": "9950x3d"},
    {"name": "Intel Core Ultra 5 245K / 245KF", "category": "cpu", "keywords": "245k,245kf,ultra 5"},
    {"name": "Intel Core Ultra 7 265K / 265KF", "category": "cpu", "keywords": "265k,265kf,ultra 7"},
    {"name": "Intel Core Ultra 9 285K", "category": "cpu", "keywords": "285k,ultra 9"},
    # DDR5 RAM (4 reference sweet-spot capacities — slower/4x kits handled via correction matrix)
    {"name": "DDR5 16GB (1x16GB / 2x8GB desktop)", "category": "ram", "keywords": "16gb ddr5,16 gb ddr5,1x16gb ddr5"},
    {"name": "DDR5 32GB (2x16GB 6000 CL30)", "category": "ram", "keywords": "32gb ddr5,32 gb ddr5,2x16gb ddr5"},
    {"name": "DDR5 64GB (2x32GB 6000 CL30)", "category": "ram", "keywords": "64gb ddr5,64 gb ddr5,2x32gb ddr5"},
    {"name": "DDR5 96GB (2x48GB 6000 CL30)", "category": "ram", "keywords": "96gb ddr5,96 gb ddr5,2x48gb ddr5"},
    # NVMe SSDs (7 tiers — clear separation between QLC/DRAM-less vs quality 3D TLC)
    {"name": "NVMe M.2 1TB (entry / QLC / DRAM-less)", "category": "ssd", "keywords": "1tb,1 tb"},
    {"name": "NVMe M.2 1TB (kvalitní 3D TLC)", "category": "ssd", "keywords": "1tb,1 tb"},
    {"name": "NVMe M.2 2TB (entry / QLC / DRAM-less — NV2/NV3, Legend 800/860, P3)", "category": "ssd", "keywords": "2tb,2 tb,legend 860,nv2,nv3,crucial p3"},
    {"name": "NVMe M.2 2TB (kvalitní 3D TLC — 990 PRO, SN850X, KC3000, NM790)", "category": "ssd", "keywords": "2tb,2 tb,990 pro,sn850x,kc3000,nm790"},
    {"name": "NVMe M.2 4TB (entry / QLC / DRAM-less)", "category": "ssd", "keywords": "4tb,4 tb"},
    {"name": "NVMe M.2 4TB (kvalitní 3D TLC — 990 PRO, SN850X, KC3000, NM790)", "category": "ssd", "keywords": "4tb,4 tb"},
    {"name": "NVMe M.2 8TB (kvalitní 3D TLC)", "category": "ssd", "keywords": "8tb,8 tb"},
    # Motherboards (6 logical socket + class tiers)
    {"name": "AM5 entry deska (A620 / základní B650 mATX — HDV/M.2, DS3H)", "category": "motherboard", "keywords": "a620,b650m,matx"},
    {"name": "AM5 střední deska (B650 ATX / B650E / B850 — TUF, Pro RS, Tomahawk)", "category": "motherboard", "keywords": "b650,b650e,b850"},
    {"name": "AM5 vyšší deska (X670E / X870 / X870E mainstream — AORUS Elite, Riptide)", "category": "motherboard", "keywords": "x670,x870,x870e"},
    {"name": "AM5 vlajková deska (X670E / X870E high-end — Crosshair Hero, Taichi, Master)", "category": "motherboard", "keywords": "crosshair,hero,taichi,aorus master"},
    {"name": "LGA 1851 entry/střední deska (B860 / základní Z890)", "category": "motherboard", "keywords": "b860,lga 1851"},
    {"name": "LGA 1851 vyšší deska (Z890 ATX střední/vyšší)", "category": "motherboard", "keywords": "z890,lga 1851"},
    # Reference-only monitors (13 parametric tiers by size x resolution x panel x Hz — used solely to value monitors inside PC bundles)
    {"name": 'Monitor 24" Full HD herní (144–240 Hz, IPS/VA)', "category": "monitor", "keywords": 'mon:24-fhd,24" fhd,24" 144hz,24" 165hz,24" 240hz'},
    {"name": 'Monitor 27" Full HD herní (144–280 Hz, IPS/VA)', "category": "monitor", "keywords": 'mon:27-fhd,27" fhd,27" full hd,27" 240hz,27" 280hz'},
    {"name": 'Monitor 27" QHD herní (144–180 Hz, IPS/VA)', "category": "monitor", "keywords": 'mon:27-qhd-144,27" qhd,27" 1440p,qhd 165hz,qhd 180hz'},
    {"name": 'Monitor 27" QHD rychlý herní (240–360 Hz, IPS/VA)', "category": "monitor", "keywords": 'mon:27-qhd-240,27" qhd 240hz,qhd 240hz,qhd 300hz'},
    {"name": 'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)', "category": "monitor", "keywords": "mon:27-qhd-oled,qd-oled,271qpx,aw2725df,27 oled"},
    {"name": 'Monitor 27" 4K pracovní IPS (60 Hz, USB-C)', "category": "monitor", "keywords": 'mon:27-4k-ips,ultrasharp,u2723qe,27" 4k'},
    {"name": 'Monitor 27" 4K herní IPS/VA (144–160 Hz)', "category": "monitor", "keywords": 'mon:27-4k-144,27" 4k 144hz,27" 4k 160hz'},
    {"name": 'Monitor 32" 4K herní IPS/VA (144–160 Hz)', "category": "monitor", "keywords": 'mon:32-4k-144,32" 4k 144hz,32" 4k 160hz'},
    {"name": 'Monitor 32" 4K OLED / QD-OLED (240 Hz)', "category": "monitor", "keywords": 'mon:32-4k-oled,32" oled,32" 4k oled,32" qd-oled'},
    {"name": 'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)', "category": "monitor", "keywords": 'mon:34-uwqhd,34" ultrawide,uwqhd,3440x1440'},
    {"name": 'Monitor 34" Ultrawide UWQHD OLED (165–240 Hz)', "category": "monitor", "keywords": 'mon:34-uwqhd-oled,34" oled,34" qd-oled,aw3423'},
    {"name": 'Monitor 49" Super-Ultrawide VA (DQHD 144–240 Hz)', "category": "monitor", "keywords": 'mon:49-va,49" ultrawide,49" dqhd,odyssey g9'},
    {"name": 'Monitor 49" Super-Ultrawide OLED (DQHD 240 Hz)', "category": "monitor", "keywords": 'mon:49-oled,49" oled,oled g9,co49dq'},
]

# Obsolete merged/superseded keys dropped automatically on the next price-guide refresh
LEGACY_OBSOLETE_KEYS: set[str] = {
    "AM5 B650 mATX základní deska (základní třída)",
    "AM5 B650 základní deska (střední třída)",
    "AM5 B650E základní deska",
    "AM5 B850 základní deska",
    "AM5 X870 základní deska (střední třída)",
    "AM5 X670E / X870E high-end deska",
    "LGA 1851 B860 základní deska (mATX)",
    "LGA 1851 Z890 základní deska",
    "Ryzen 5 7500F / 7600",
    "Ryzen 5 9600X / Ryzen 7 9700X",
    "Ryzen 9 7900X / 7900X3D",
    "Ryzen 9 7950X / 7950X3D",
    "Ryzen 9 9900X / 9950X / 9950X3D",
    "Intel Core Ultra 5 245K",
    "Intel Core Ultra 7 265K",
    "DDR5 16GB (1x16GB)",
    "DDR5 96GB (2x48GB DDR5)",
    "NVMe M.2 1TB (běžné 3D TLC)",
    "NVMe M.2 2TB (kvalitní 3D TLC)",
    "NVMe M.2 2TB PCIe 5.0 (Crucial T705 / Samsung 9100 PRO)",
    "NVMe M.2 4TB (kvalitní 3D TLC)",
    "Samsung 9100 PRO 2TB (PCIe 5.0 NVMe)",
    "Samsung 9100 PRO 4TB (PCIe 5.0 NVMe)",
    "Samsung 9100 PRO 8TB (PCIe 5.0 NVMe)",
    "Ryzen 9 9950X3D2",
    "Ryzen 7 9850X3D",
    "Intel Core Ultra 7 270K Plus",
    "AMD Ryzen 9 PRO 9965X3D",
    "NVIDIA RTX 2000 Ada 16GB",
    "Radeon AI PRO R9700 32GB",
}

PRICE_GUIDE_SYSTEM_PROMPT = """Jsi expert na český bazarový trh s PC hardwarem (pc.bazos.cz, sbazar.cz, aukro.cz, Alza.cz, Heureka.cz) v prosinci 2026.
Tvým úkolem je sestavit STŘÍZLIVÝ ceník referenčních reálných prodejních cen v ČR (za kolik se komponenta opravdu prodá do 1–2 týdnů na Bazoši/Aukru, NE přestřelené nabídkové ceny).
Referenční cena v ceníku představuje **střední/solidní edici** dané kategorie (u GPU běžnou 3-větrákovou edici typu Gaming OC / TUF; konkrétní 2-větrákové entry nebo prémiové edice se upravují korekční maticí při oceňování).

POVINNÁ 4-STUPŇOVÁ KASKÁDA OCEŇOVÁNÍ (v pořadí priority):
1. Úroveň 1 (nejvyšší priorita): Přiložená statistika UKONČENÝCH PRODEJŮ NA AUKRO.CZ (aukce i prodané Kup teď, očištěné IQR od anomálií, ≤30–60 dní — Q1/Medián/Q3 + STR % likvidita + neprodaný strop + konkrétní vzorky k ověření edice) a VLASTNÍ 3-PORTÁLOVÁ DATABÁZE PRODEJŮ (Bazoš + Sbazar + Aukro Kup teď). Vždy zkontroluj přiložené názvy vzorků — pokud v nich převažují prémiové/slabší edice nebo se připletl podezřelý kus, zohledni to!
2. Úroveň 2: Aktuální cena nového kusu v ČR (Alza / Heureka přes Google Search) minus srážka za stav a záruku:
   - Použité se zárukou v ČR: -22 % až -30 % z nejnižší seriózní nové ceny (bez DPH efektu).
   - Použité bez záruky / bez faktury: -30 % až -40 %.
   - U entry/QLC/DRAM-less SSD počítej s ještě přísnější bazarovou srážkou (-30 až -42 % z nové ceny entry disku, NE z ceny 990 PRO!).
   - U drahých nízkolikvidních dílů (64–96 GB DDR5, 4–8 TB NVMe SSD, vlajkové desky) ještě konzervativnější; respektuj neprodaný strop z Aukra/Bazoše.
3. Úroveň 3 (když se model už nový neprodává ani nemá dostatek českých prodejů):
   - Najdi nejbližší výkonnostní ekvivalent aktuální generace, který se dnes nový prodává, a odečti generační/stáří diskont -25 % až -40 % (u unikátních 24 GB VRAM karet jako RTX 4090 zohledni AI/VRAM poptávku).
4. Úroveň 4 (EU / eBay.de — POVINNÉ pro položky označené `[NÍZKÁ LIKVIDITA V ČR — OVĚŘ EU/EBAY.DE <= 60 DNÍ]`):
   - Dohledej přes Google Search aktuální (≤ 60 dní) **UKONČENÉ / PRODANÉ** ceny na **eBay.de / Geizhals.de / Idealo.de** v EUR, přepočítej kurzem na Kč a porovnej s českým trhem (nikdy neber půl roku staré ceny!).

TVRDÉ SYSTÉMOVÉ POJISTKY PROTI NADHODNOCENÍ (POVINNÉ PRO VŠECHNY POLOŽKY BEZ ČISTÝCH AUKRO COMPS):
- **ZÁKAZ BRÁT AKTIVNÍ NABÍDKOVÉ CENY Z BAZOŠE / SBAZARU JAKO PRODEJNÍ CENU:** Aktivní inzeráty na Bazoši/Sbazaru jsou neprodaná přání prodejců! Pokud cena nejde z čistých ukončených prodejů (Aukro / eBay.de), MUSÍŠ z nejnižších seriózních aktivních bazarových nabídek odečíst **-15 % až -20 %** (smlouvací a rychloprodejní rezerva).
- **VÝKONOVÁ A GENERAČNÍ HIERARCHIE UVNITŘ SKUPINY:** Před vrácením JSONu zkontroluj vzájemnou logiku všech položek v dávce: starší/slabší model MUSÍ být citelně levnější než výkonnější nebo novější sourozenec (např. `RTX 3080 10GB` citelně pod `RTX 4070 12GB` < `RTX 4070 Super` < `RTX 4070 Ti` < `RTX 5070`; `RTX 4060 8GB` min. -25 až -35 % pod novou `RTX 5060 8GB`; `4060 Ti 8GB` citelně pod `4060 Ti 16GB`; `5060 Ti 8GB` pod `5060 Ti 16GB`; u monitorů `FHD < QHD 144–180Hz < QHD 240Hz < QHD OLED < 32" 4K OLED` a zohledni vyšší bazarovou srážku za horší přepravu a riziko vypálení u OLED bez záruky). U 4+ let starých karet bez záruky (RTX 30xx) nevymýšlej nereálnou „záruční“ prémii.

Vrať POUZE validní JSON odpovídající schématu `PriceGuideResponse` pro všechny požadované komponenty.
"""


class PriceEntry(BaseModel):
    name: str = Field(description="Přesný název komponenty.")
    category: str = Field(description="Kategorie: gpu, cpu, ram, ssd, motherboard nebo monitor.")
    price_warranty_czk: int = Field(description="Střízlivá reálná bazarová prodejní cena v ČR se zárukou (Kč).")
    price_no_warranty_czk: int = Field(description="Střízlivá reálná bazarová prodejní cena v ČR bez záruky (Kč).")
    source_tier: int = Field(ge=1, le=4, description="Použitá úroveň kaskády 1–4.")
    basis: str = Field(description="Stručný podklad ceny (např. 'Aukro prodáno 19–21 tis. Kč' nebo 'Alza nová 28 tis. -25 %').")


class PriceGuideResponse(BaseModel):
    items: list[PriceEntry] = Field(default_factory=list)


def normalize_catalog_name(name: str) -> str:
    """Canonicalize catalog entry names (strip leading/trailing whitespace & collapse internal spaces)."""
    return " ".join(str(name or "").strip().split())


def _catalog_dedup_key(name: str) -> str:
    """Case- and punctuation-insensitive dedup key so comma/space variants never duplicate."""
    cleaned = normalize_catalog_name(name).lower()
    cleaned = re.sub(r"\s*,\s*", " ", cleaned)
    return " ".join(cleaned.split())


def normalize_and_dedupe_items(items: dict[str, dict]) -> dict[str, dict]:
    """
    Clean and deduplicate `market_prices.json` items deterministically:
      - Strips whitespace from all keys & `name` fields
      - Drops `LEGACY_OBSOLETE_KEYS` and out-of-scope entries (SO-DIMM, SATA, external USB, server EPYC)
      - Merges case/whitespace/comma duplicates keeping the newest `updated_at`
      - Repairs broken ASCII-chopped keywords using seed keywords or Unicode-safe tokens.
    """
    seed_by_dedup = {_catalog_dedup_key(s["name"]): s for s in SEED_COMPONENTS}
    best_by_dedup: dict[str, tuple[str, dict]] = {}

    for raw_key, raw_entry in (items or {}).items():
        if not isinstance(raw_entry, dict):
            continue
        raw_name = normalize_catalog_name(raw_entry.get("name") or raw_key)
        if not raw_name or raw_name in LEGACY_OBSOLETE_KEYS or "->" in raw_name:
            continue
        cat = str(raw_entry.get("category") or "component").strip().lower()
        dedup = _catalog_dedup_key(raw_name)
        seed = seed_by_dedup.get(dedup)
        canonical_name = seed["name"] if seed else raw_name

        # Preserve seed entries always; apply scope gate to non-seed auto-discovered entries
        if not seed and not is_in_price_guide_scope(canonical_name, cat):
            continue

        entry = dict(raw_entry)
        entry["name"] = canonical_name
        entry["category"] = seed["category"] if seed else cat
        # Repair keywords from seed or Unicode-safe extractor when missing/broken/overly broad
        existing_kws = entry.get("keywords") if isinstance(entry.get("keywords"), list) else []
        has_broken_kw = any(
            k in {"edn", "kvalitn", "vlajkov", "extern", "ultra", "plus", "pro", "gaming", "super", "max"}
            for k in existing_kws
        )
        if seed:
            entry["keywords"] = [k.strip() for k in seed["keywords"].split(",") if k.strip()]
        elif not existing_kws or has_broken_kw:
            entry["keywords"] = _default_keywords_for_name(canonical_name)

        prev_pair = best_by_dedup.get(dedup)
        if prev_pair is None:
            best_by_dedup[dedup] = (canonical_name, entry)
        else:
            prev_ts = str(prev_pair[1].get("updated_at") or "")
            curr_ts = str(entry.get("updated_at") or "")
            if curr_ts >= prev_ts:
                # Preserve earliest known last_reeval_price_czk only if current lacks one
                if not entry.get("last_reeval_price_czk") and prev_pair[1].get("last_reeval_price_czk"):
                    entry["last_reeval_price_czk"] = prev_pair[1]["last_reeval_price_czk"]
                best_by_dedup[dedup] = (canonical_name, entry)

    return dict(sorted((name, entry) for name, entry in best_by_dedup.values()))


def load_price_guide(path: Path = MARKET_PRICES_FILE) -> dict:
    if not path.exists():
        return {"updated_at": None, "updated_at_cz": "", "items": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), dict):
            data["items"] = normalize_and_dedupe_items(data["items"])
            return data
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", path, exc)
    return {"updated_at": None, "updated_at_cz": "", "items": {}}


def save_price_guide(guide: dict, path: Path = MARKET_PRICES_FILE) -> None:
    serialized = json.dumps(guide, ensure_ascii=False, indent=2) + "\n"
    path.write_text(serialized, encoding="utf-8")
    # Mirror to docs/market_prices.json only when saving the real catalog file
    if path.resolve() == MARKET_PRICES_FILE.resolve():
        try:
            DOCS_MARKET_PRICES_FILE.parent.mkdir(parents=True, exist_ok=True)
            DOCS_MARKET_PRICES_FILE.write_text(serialized, encoding="utf-8")
        except OSError as exc:
            logger.debug("Could not mirror market_prices.json to docs/: %s", exc)


def get_missing_seed_entries(guide: dict | None) -> set[str]:
    """
    Return canonical names from `SEED_COMPONENTS` that do not yet exist in `market_prices.json`.
    Enables incremental auto-backfill (e.g. pricing only 13 newly added monitor tiers in 1 batch
    without wasting API calls refreshing 78 already-current components).
    """
    items = normalize_and_dedupe_items((guide or {}).get("items") or {})
    existing_dedups = {_catalog_dedup_key(k) for k in items}
    return {
        s["name"]
        for s in SEED_COMPONENTS
        if _catalog_dedup_key(s["name"]) not in existing_dedups
    }


def is_price_guide_stale(guide: dict, ttl_days: int = PRICE_GUIDE_TTL_DAYS) -> bool:
    if not guide.get("items") or not guide.get("updated_at"):
        return True
    try:
        updated = datetime.fromisoformat(str(guide["updated_at"]))
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=PRAGUE_TZ)
        return (datetime.now(PRAGUE_TZ) - updated) >= timedelta(days=ttl_days)
    except ValueError:
        return True


def _extract_json_object(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _default_keywords_for_name(name: str) -> list[str]:
    norm = normalize_catalog_name(name)
    dedup = _catalog_dedup_key(norm)
    for seed in SEED_COMPONENTS:
        if _catalog_dedup_key(seed["name"]) == dedup:
            return [k.strip() for k in seed["keywords"].split(",") if k.strip()]
    # Unicode-safe alphanumeric tokens (preserves Czech diacritics cleanly!)
    tokens = re.findall(r"[^\W_]{3,}", norm.lower())
    stop = {
        "rtx", "amd", "intel", "nvidia", "ryzen", "core", "gb", "tb", "ddr5", "nvme",
        "deska", "pro", "kvalitní", "střední", "vyšší", "vlajková", "entry", "základní",
        "desktop", "apod", "dram", "less", "externí", "ultra", "plus", "gaming", "wifi",
        "super", "max", "mini", "slim", "black", "white", "rgb", "argb", "edition", "series",
    }
    filtered = [t for t in tokens if t not in stop]
    return filtered[:3] if filtered else [norm.lower()]


def lookup_guide_price_for_canonical(canonical_key: str, guide: dict | None) -> int | None:
    """
    Map a canonical classifier key (e.g. 'RTX 4070 Super 12GB', 'DDR5 32GB (desktop)')
    to its reference `price_warranty_czk` in `market_prices.json`.
    """
    items = (guide or {}).get("items") or {}
    if not items or not canonical_key:
        return None
    norm = normalize_catalog_name(canonical_key)
    if norm in items:
        return int(items[norm].get("price_warranty_czk") or 0) or None

    low = norm.lower()
    # Map shortened classifier bucket keys onto SEED_COMPONENTS catalog entries
    for name, entry in items.items():
        nlow = name.lower()
        if low == nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low.startswith("ddr5 ") and ("(desktop)" in low or "mhz" in low):
            cap = low.split()[1]  # 16gb / 32gb / 64gb / 96gb
            if f"ddr5 {cap}" in nlow and "so-dimm" not in nlow:
                base_p = int(entry.get("price_warranty_czk") or 0)
                if base_p <= 0:
                    return None
                # Slower <=5600 MHz kits trade ~12% below 6000 CL30 sweet-spot reference
                return int(round(base_p * 0.88)) if "5600" in low else base_p
        if low.startswith("nvme m.2 "):
            cap_m = re.search(r"\b([1248]tb)\b", low)
            if cap_m and cap_m.group(1) in nlow and "nvme m.2" in nlow:
                if "qlc" in low and "qlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
                if "tlc" in low and "tlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
                if "směs" in low and "qlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
        if low in ("am5 entry deska (a620/b650m)",) and "am5 entry deska" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low in ("am5 b650/b850 deska", "am5 střední deska (b650/b650e/b850)") and "am5 střední deska" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low in ("am5 x670/x870 deska", "am5 vyšší deska (x670/x870)") and "am5 vyšší deska" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low in ("am5 vlajková deska (x670e/x870e)",) and "am5 vlajková deska" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low == "lga 1851 b860/z890 deska" and "lga 1851 entry" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
    return None


def _czech_sales_for_catalog_item(name: str, sale_counts: dict[str, int]) -> int:
    """Map a catalog item name to its combined Czech recent sale count (Aukro + Bazoš)."""
    if not sale_counts:
        return 0
    if name in sale_counts:
        return sale_counts[name]
    low = name.lower()
    if "96gb" in low and "ddr5" in low:
        return sale_counts.get("DDR5 96GB (desktop)", 0)
    if "64gb" in low and "ddr5" in low:
        return (
            sale_counts.get("DDR5 64GB (6000+ MHz)", 0)
            + sale_counts.get("DDR5 64GB (≤5600 MHz / běžné)", 0)
            + sale_counts.get("DDR5 64GB (desktop)", 0)
        )
    if "32gb" in low and "ddr5" in low:
        return (
            sale_counts.get("DDR5 32GB (6000+ MHz)", 0)
            + sale_counts.get("DDR5 32GB (≤5600 MHz / běžné)", 0)
            + sale_counts.get("DDR5 32GB (desktop)", 0)
        )
    if "16gb" in low and "ddr5" in low:
        return sale_counts.get("DDR5 16GB (desktop)", 0)
    if "1tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 1TB (entry / QLC)", 0) + sale_counts.get("NVMe M.2 1TB (směs)", 0)
    if "1tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 1TB (kvalitní 3D TLC)", 0) + sale_counts.get("NVMe M.2 1TB (směs)", 0)
    if "2tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 2TB (entry / QLC)", 0) + sale_counts.get("NVMe M.2 2TB (směs)", 0)
    if "2tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 2TB (kvalitní 3D TLC)", 0) + sale_counts.get("NVMe M.2 2TB (směs)", 0)
    if "4tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 4TB (entry / QLC)", 0) + sale_counts.get("NVMe M.2 4TB (směs)", 0)
    if "4tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 4TB (kvalitní 3D TLC)", 0) + sale_counts.get("NVMe M.2 4TB (směs)", 0)
    if "am5" in low and "entry" in low:
        return sale_counts.get("AM5 entry deska (A620/B650M)", 0)
    if "am5" in low and ("střední" in low or "b650" in low or "b850" in low):
        return sale_counts.get("AM5 střední deska (B650/B650E/B850)", 0) + sale_counts.get("AM5 B650/B850 deska", 0)
    if "am5" in low and "vlajkov" in low:
        return sale_counts.get("AM5 vlajková deska (X670E/X870E)", 0)
    if "am5" in low and ("vyšší" in low or "x670" in low or "x870" in low):
        return sale_counts.get("AM5 vyšší deska (X670/X870)", 0) + sale_counts.get("AM5 X670/X870 deska", 0)
    if "1851" in low:
        return sale_counts.get("LGA 1851 B860/Z890 deska", 0)
    return 0


def _build_guide_batches(
    catalog_by_name: dict[str, str],
    max_per_batch: int = 20,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """
    Split catalog items into thematic category batches of <= `max_per_batch` items
    so every hardware family gets dedicated Google Search grounding depth instead of
    cramming ~75 items into a single lazy request.
    """
    groups: list[tuple[str, set[str]]] = [
        ("Grafické karty (GPU)", {"gpu"}),
        ("Procesory (CPU)", {"cpu"}),
        ("DDR5 RAM & NVMe SSD", {"ram", "ssd"}),
        ("Základní desky (AM5 & LGA 1851)", {"motherboard"}),
        ("Monitory (herní, OLED & 4K)", {"monitor"}),
    ]
    assigned: set[str] = set()
    batches: list[tuple[str, list[tuple[str, str]]]] = []

    for label, cats in groups:
        bucket = [(name, cat) for name, cat in sorted(catalog_by_name.items()) if cat in cats]
        for name, _ in bucket:
            assigned.add(name)
        for i in range(0, len(bucket), max_per_batch):
            chunk = bucket[i : i + max_per_batch]
            part_label = f"{label} ({i // max_per_batch + 1})" if len(bucket) > max_per_batch else label
            batches.append((part_label, chunk))

    leftovers = [(name, cat) for name, cat in sorted(catalog_by_name.items()) if name not in assigned]
    for i in range(0, len(leftovers), max_per_batch):
        batches.append(("Ostatní komponenty", leftovers[i : i + max_per_batch]))

    return batches


def _run_price_guide_batch(
    runner: _ModelChainRunner,
    batch_label: str,
    batch_lines: list[str],
    shared_system_instruction: str,
) -> PriceGuideResponse | None:
    prompt = (
        f"Skupina: {batch_label}\n"
        "Vytvoř aktuální ceník střízlivých českých bazarových prodejních cen (prosinec 2026) "
        "pro všechny následující komponenty. Použij přiložené české statistiky (Aukro + Bazoš/Sbazar) "
        "ze systémového kontextu a Google Search (Alza/Heureka + u položek s nízkou likviditou v ČR "
        "cíleně eBay.de/Geizhals.de ≤ 60 dní):\n\n"
        + "\n".join(batch_lines)
    )
    search_tool = types.Tool(google_search=types.GoogleSearch())
    schema_json = json.dumps(PriceGuideResponse.model_json_schema(), ensure_ascii=False)
    grounded_json_prompt = (
        f"{prompt}\n\n"
        "Vrať POUZE čistý JSON objekt (bez dalšího textu okolo), který přesně odpovídá tomuto JSON schématu:\n"
        f"{schema_json}"
    )

    try:
        resp = runner.generate(
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=shared_system_instruction,
                tools=[search_tool],
                response_mime_type="application/json",
                response_schema=PriceGuideResponse,
                temperature=0.0,
            ),
            allow_rpm_retry=True,
            thinking_level="medium",
        )
        return PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
    except Exception as exc:
        is_429 = "429" in str(exc) or "resource_exhausted" in str(exc).lower()
        if not is_429:
            logger.warning(
                "Price guide batch '%s' schema+search failed (%s); waiting 5s and retrying WITH Google Search via JSON prompt...",
                batch_label,
                exc,
            )
            time.sleep(5)
            try:
                resp = runner.generate(
                    contents=grounded_json_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=shared_system_instruction,
                        tools=[search_tool],
                        temperature=0.0,
                    ),
                    allow_rpm_retry=True,
                    thinking_level="medium",
                )
                return PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
            except Exception as exc_gs:
                logger.warning("Price guide batch '%s' grounded JSON prompt failed: %s", batch_label, exc_gs)

        logger.warning("Price guide batch '%s' retrying WITHOUT Google Search...", batch_label)
        try:
            resp = runner.generate(
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=shared_system_instruction,
                    response_mime_type="application/json",
                    response_schema=PriceGuideResponse,
                    temperature=0.0,
                ),
                allow_rpm_retry=True,
                thinking_level="medium",
            )
            return PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
        except Exception as exc2:
            logger.error("Price guide batch '%s' failed completely: %s", batch_label, exc2)
            return None


def refresh_price_guide(
    guide: dict,
    api_key: str | None = None,
    aukro_context: str | None = None,
    bazos_context: str = "",
    czech_sale_counts: dict[str, int] | None = None,
    errors_out: list[str] | None = None,
    max_per_batch: int = 20,
    only_names: set[str] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Rebuild weekly `market_prices.json` in focused thematic batches (<=20 items each:
    GPU / CPU / RAM+SSD / Motherboards / Monitors) using Aukro Comps + Bazoš/Sbazar DB placed in
    `system_instruction` (for 95% Google Implicit Context Caching across batches) and
    `gemini-4-neon` (`thinking_level="medium"`) + Google Search grounding.

    When `only_names` is provided, prices ONLY those specific items (e.g. newly added seed
    categories) while keeping all other existing catalog items and the weekly `updated_at`
    schedule intact!

    Detects cumulative >= 10% shifts compared to `last_reeval_price_czk` and tags each
    moved entry with `shift_direction` ('up' or 'down') so downward price drops NEVER
    waste API waking up already-rejected overpriced listings in `seen.json`.
    Returns `(updated_guide, moved_entries)`.
    """
    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        logger.warning("Cannot refresh market_prices.json: GEMINI_API_KEY missing.")
        return guide, []

    merged_counts: dict[str, int] = dict(czech_sale_counts or {})
    if aukro_context is None:
        aukro_context, aukro_counts = fetch_aukro_market_stats()
        for k, v in aukro_counts.items():
            merged_counts[k] = merged_counts.get(k, 0) + v

    existing_items: dict[str, dict] = normalize_and_dedupe_items(guide.get("items") or {})

    # Combine seed catalog with any previously auto-discovered components (dropping obsolete/out-of-scope keys)
    catalog_by_name: dict[str, str] = {s["name"]: s["category"] for s in SEED_COMPONENTS}
    for name, entry in existing_items.items():
        if name in LEGACY_OBSOLETE_KEYS:
            continue
        cat = str(entry.get("category") or "component").strip().lower()
        if name not in catalog_by_name and is_in_price_guide_scope(name, cat):
            catalog_by_name[name] = cat

    is_partial_backfill = bool(only_names)
    if only_names:
        target_dedups = {_catalog_dedup_key(n) for n in only_names}
        catalog_by_name = {
            name: cat
            for name, cat in catalog_by_name.items()
            if _catalog_dedup_key(name) in target_dedups
        }
        if not catalog_by_name:
            return guide, []

    context_parts = [p for p in (aukro_context, bazos_context) if p]
    shared_context = "\n\n".join(context_parts)
    shared_system = _build_cached_system_instruction(PRICE_GUIDE_SYSTEM_PROMPT, shared_context)

    batches = _build_guide_batches(catalog_by_name, max_per_batch=max_per_batch)
    client = genai.Client(api_key=resolved_api_key)
    runner = _ModelChainRunner(client=client, models=DEFAULT_GUIDE_MODELS)

    collected_items: list[PriceEntry] = []
    failed_batches: list[str] = []

    for b_idx, (batch_label, batch_pairs) in enumerate(batches, start=1):
        batch_lines: list[str] = []
        for name, cat in batch_pairs:
            cz_cnt = _czech_sales_for_catalog_item(name, merged_counts)
            low_liq_tag = " [NÍZKÁ LIKVIDITA V ČR — OVĚŘ EU/EBAY.DE <= 60 DNÍ]" if cz_cnt < 3 else ""
            batch_lines.append(f"- {name} ({cat}){low_liq_tag}")

        logger.info(
            "Refreshing market_prices.json batch %d/%d [%s, %d items] via %s + Google Search...",
            b_idx,
            len(batches),
            batch_label,
            len(batch_lines),
            runner.active_model,
        )
        batch_parsed = _run_price_guide_batch(runner, batch_label, batch_lines, shared_system)
        if batch_parsed and batch_parsed.items:
            collected_items.extend(batch_parsed.items)
        else:
            failed_batches.append(batch_label)
        if b_idx < len(batches):
            time.sleep(1.5)

    if not collected_items:
        msg = "Nepodařilo se aktualizovat ceník market_prices.json přes Gemini API (všechny dávky selhaly)."
        logger.error(msg)
        if errors_out is not None:
            errors_out.append(msg)
        return guide, []

    if failed_batches and errors_out is not None:
        errors_out.append(
            f"Částečná aktualizace ceníku market_prices.json — selhaly skupiny: {', '.join(failed_batches)} "
            "(ponechány předchozí ceny pro tyto skupiny)."
        )

    now_prague = datetime.now(PRAGUE_TZ)
    now_iso = now_prague.isoformat()
    now_cz = now_prague.strftime("%d.%m.%Y %H:%M")

    seed_by_dedup = {_catalog_dedup_key(s["name"]): s for s in SEED_COMPONENTS}
    new_items: dict[str, dict] = dict(existing_items)
    moved_entries: list[dict] = []

    for item in collected_items:
        clean_name = normalize_catalog_name(item.name)
        if not clean_name or clean_name in LEGACY_OBSOLETE_KEYS:
            continue
        dedup = _catalog_dedup_key(clean_name)
        seed = seed_by_dedup.get(dedup)
        canonical_name = seed["name"] if seed else clean_name
        cat = seed["category"] if seed else str(item.category or "component").strip().lower()
        if not seed and not is_in_price_guide_scope(canonical_name, cat):
            continue

        prev = existing_items.get(canonical_name)
        prev_reeval_price = None
        if isinstance(prev, dict):
            prev_reeval_price = prev.get("last_reeval_price_czk") or prev.get("price_warranty_czk")

        new_price = int(item.price_warranty_czk)
        shifted = False
        shift_pct = 0.0
        if prev_reeval_price and prev_reeval_price > 0 and new_price > 0:
            shift_pct = (new_price - prev_reeval_price) / prev_reeval_price
            if abs(shift_pct) >= CUMULATIVE_SHIFT_THRESHOLD:
                shifted = True

        # Only advance `last_reeval_price_czk` when threshold actually triggers (or on initial entry)
        # so cumulative multi-week drift (+9% then +9% = +18.8%) is NEVER missed!
        next_reeval_price = new_price if (prev_reeval_price is None or shifted) else int(prev_reeval_price)

        entry = {
            "name": canonical_name,
            "category": cat,
            "price_warranty_czk": new_price,
            "price_no_warranty_czk": int(item.price_no_warranty_czk),
            "last_reeval_price_czk": next_reeval_price,
            "source_tier": int(item.source_tier),
            "basis": item.basis,
            "keywords": _default_keywords_for_name(canonical_name),
            "updated_at": now_iso,
        }
        new_items[canonical_name] = entry

        if shifted:
            direction = "up" if new_price > prev_reeval_price else "down"
            logger.info(
                "Market price cumulative shift >= 10%% (%s) for '%s': %d -> %d Kč (%+.1f%%)",
                direction.upper(),
                canonical_name,
                prev_reeval_price,
                new_price,
                shift_pct * 100,
            )
            moved_entries.append(
                {
                    **entry,
                    "shift_direction": direction,
                    "shift_pct": round(shift_pct * 100, 1),
                }
            )

    updated_guide = {
        "updated_at": (guide.get("updated_at") or now_iso) if is_partial_backfill else now_iso,
        "updated_at_cz": (guide.get("updated_at_cz") or now_cz) if is_partial_backfill else now_cz,
        "items": normalize_and_dedupe_items(new_items),
    }
    save_price_guide(updated_guide)
    logger.info(
        "Saved market_prices.json with %d components across %d batch(es) (%d triggered >=10%% cumulative shift).",
        len(updated_guide["items"]),
        len(batches),
        len(moved_entries),
    )
    return updated_guide, moved_entries


# Brands / edition markers that indicate an AIB/variant rather than a distinct chip/tier
_EDITION_NOISE_RE = re.compile(
    r"\b(?:asus|msi|gigabyte|sapphire|palit|gainward|inno3d|zotac|xfx|powercolor|asrock|pny|"
    r"ventus|pulse|nitro\+?|tuf|rog|strix|suprim|aorus|windforce|eagle|ghost|phoenix|hellhound|"
    r"kingston|corsair|g\.?skill|patriot|crucial|adata|samsung|wd\s+black|lexar)\b",
    re.IGNORECASE,
)


def merge_discovered_prices(guide: dict, discovered: list[dict]) -> int:
    """
    Auto-learn newly priced components returned by Phase 2 (`discovered_prices`)
    and persist them into `market_prices.json` for future weekly refreshes.
    Guards against polluting the catalog with brand-specific AIB editions or
    variants already covered by canonical categories + correction matrix.
    """
    if not discovered:
        return 0
    items = normalize_and_dedupe_items(guide.get("items") or {})
    guide["items"] = items
    existing_dedup = {_catalog_dedup_key(k) for k in items}
    now_iso = datetime.now(PRAGUE_TZ).isoformat()
    added = 0

    for entry in discovered:
        name = normalize_catalog_name(entry.get("name") or "")
        cat = str(entry.get("category") or "component").strip().lower()
        price_w = int(entry.get("price_warranty_czk") or 0)
        price_nw = int(entry.get("price_no_warranty_czk") or 0)
        if not name or price_w <= 0:
            continue
        dedup = _catalog_dedup_key(name)
        if dedup in existing_dedup or name in LEGACY_OBSOLETE_KEYS:
            continue
        # Enforce unified desktop scope gate (rejects SO-DIMM, SATA, external USB, server EPYC)
        if not is_in_price_guide_scope(name, cat):
            logger.debug("Skipping out-of-scope discovered price '%s' (%s).", name, cat)
            continue
        # Skip brand-specific AIB editions and monitor models (monitors stay strictly parametric tiers!)
        if cat == "monitor":
            logger.debug("Skipping model-specific discovered monitor '%s' (monitors use parametric tiers).", name)
            continue
        if cat in ("gpu", "ram", "ssd", "motherboard") and _EDITION_NOISE_RE.search(name):
            logger.debug("Skipping brand/edition-specific discovered price '%s' to keep catalog clean.", name)
            continue
        items[name] = {
            "name": name,
            "category": cat,
            "price_warranty_czk": price_w,
            "price_no_warranty_czk": price_nw if price_nw > 0 else int(round(price_w * 0.85)),
            "last_reeval_price_czk": price_w,
            "source_tier": int(entry.get("source_tier") or 2),
            "basis": str(entry.get("basis") or "auto-discovered in Phase 2"),
            "keywords": _default_keywords_for_name(name),
            "updated_at": now_iso,
        }
        existing_dedup.add(dedup)
        added += 1

    if added:
        guide["items"] = dict(sorted(items.items()))
        save_price_guide(guide)
        logger.info("Auto-learned %d new component(s) into market_prices.json.", added)
    return added


def format_price_guide_for_prompt(
    guide: dict,
    categories: set[str] | None = None,
    compact: bool = False,
) -> str:
    items = guide.get("items") or {}
    if not items:
        return ""
    allowed = {c.strip().lower() for c in categories} if categories is not None else None
    lines = [
        f"CENTRÁLNÍ CENÍK REÁLNÝCH BAZAROVÝCH PRODEJNÍCH CEN V ČR (aktualizováno {guide.get('updated_at_cz', 'nedávno')}):"
    ]
    matched = 0
    for entry in items.values():
        cat = str(entry.get("category") or "").strip().lower()
        if allowed is not None and cat not in allowed:
            continue
        pw = f"{int(entry['price_warranty_czk']):,}".replace(",", " ")
        pnw = f"{int(entry['price_no_warranty_czk']):,}".replace(",", " ")
        if compact:
            lines.append(f"- [{cat}] {entry['name']}: záruka ~{pw} Kč | bez záruky ~{pnw} Kč")
        else:
            lines.append(
                f"- [{cat}] {entry['name']}: se zárukou ~{pw} Kč | bez záruky ~{pnw} Kč "
                f"(úroveň {entry.get('source_tier', '?')}: {entry.get('basis', '')})"
            )
        matched += 1
    if matched == 0:
        return ""
    return "\n".join(lines)


# Precision-first Python HW fingerprint patterns extracted from title + description + attributes
# into `seen.json["hw_tags"]` at zero AI cost so market price shifts can wake up even generic-title PCs.
_HW_GPU_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:rtx\s*)?3080\b(?!\s*ti\b)", re.IGNORECASE), "3080"),
    (re.compile(r"\b(?:rtx\s*)?4070\s*ti\s*super\b", re.IGNORECASE), "4070 ti super"),
    (re.compile(r"\b(?:rtx\s*)?4070\s*ti\b(?!\s*super)", re.IGNORECASE), "4070 ti"),
    (re.compile(r"(?<!ti\s)\b(?:rtx\s*)?4070\s*(?:super|s)\b", re.IGNORECASE), "4070 super"),
    (re.compile(r"\brtx\s*4070\b(?!\s*(?:ti|super|s)\b)", re.IGNORECASE), "4070"),
    (re.compile(r"\b(?:rtx\s*)?4080\s*(?:super|s)\b", re.IGNORECASE), "4080 super"),
    (re.compile(r"\b(?:rtx\s*)?4080\b(?!\s*(?:super|s)\b)", re.IGNORECASE), "4080"),
    (re.compile(r"\b(?:rtx\s*)?4090\b", re.IGNORECASE), "4090"),
    (re.compile(r"\b(?:rtx\s*)?5070\s*ti\b", re.IGNORECASE), "5070 ti"),
    (re.compile(r"\b(?:rtx\s*)?5070\b(?!\s*ti\b)", re.IGNORECASE), "5070"),
    (re.compile(r"\b(?:rtx\s*)?5080\b", re.IGNORECASE), "5080"),
    (re.compile(r"\b(?:rtx\s*)?5090\b", re.IGNORECASE), "5090"),
    (re.compile(r"\b(?:rtx\s*)?4060\s*ti\b[^,\n;|]{0,18}\b16\s*g(?:b)?\b", re.IGNORECASE), "4060 ti 16gb"),
    (re.compile(r"\b(?:rtx\s*)?4060\s*ti\b[^,\n;|]{0,18}\b8\s*g(?:b)?\b", re.IGNORECASE), "4060 ti 8gb"),
    (re.compile(r"\b(?:rtx\s*)?4060\s*ti\b(?![^,\n;|]{0,18}\b(?:8|16)\s*g(?:b)?\b)", re.IGNORECASE), "4060 ti"),
    (re.compile(r"\brtx\s*4060\b(?!\s*ti\b)", re.IGNORECASE), "4060"),
    (re.compile(r"\b(?:rtx\s*)?5060\s*ti\b[^,\n;|]{0,18}\b16\s*g(?:b)?\b", re.IGNORECASE), "5060 ti 16gb"),
    (re.compile(r"\b(?:rtx\s*)?5060\s*ti\b[^,\n;|]{0,18}\b8\s*g(?:b)?\b", re.IGNORECASE), "5060 ti 8gb"),
    (re.compile(r"\b(?:rtx\s*)?5060\s*ti\b(?![^,\n;|]{0,18}\b(?:8|16)\s*g(?:b)?\b)", re.IGNORECASE), "5060 ti"),
    (re.compile(r"\brtx\s*5060\b(?!\s*ti\b)", re.IGNORECASE), "5060"),
    (re.compile(r"\b(?:rx\s*)?7900\s*xtx\b", re.IGNORECASE), "7900 xtx"),
    (re.compile(r"\b(?:rx\s*)?7900\s*xt\b(?!x)", re.IGNORECASE), "7900 xt"),
    (re.compile(r"\b(?:rx\s*)?7800\s*xt\b", re.IGNORECASE), "7800 xt"),
    (re.compile(r"\b(?:rx\s*)?9070\s*xt\b", re.IGNORECASE), "9070 xt"),
    (re.compile(r"\b(?:rx\s*)?9070\b(?!\s*xt\b)", re.IGNORECASE), "9070"),
    (re.compile(r"\b(?:rx\s*)?9060\s*xt\b", re.IGNORECASE), "9060 xt"),
]

_HW_CPU_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b9950\s*x3d\b", re.IGNORECASE), "9950x3d"),
    (re.compile(r"\b9950\s*x\b(?!\s*3d)", re.IGNORECASE), "9950x"),
    (re.compile(r"\b9900\s*x3d\b", re.IGNORECASE), "9900x3d"),
    (re.compile(r"\b9900\s*x\b(?!\s*3d)", re.IGNORECASE), "9900x"),
    (re.compile(r"\b9800\s*x3d\b", re.IGNORECASE), "9800x3d"),
    (re.compile(r"\b9700\s*x\b", re.IGNORECASE), "9700x"),
    (re.compile(r"\b9600\s*x\b", re.IGNORECASE), "9600x"),
    (re.compile(r"\bryzen\s*(?:5\s*)?9600\b(?!\s*(?:x|xt))", re.IGNORECASE), "ryzen 5 9600"),
    (re.compile(r"\b7950\s*x3d\b", re.IGNORECASE), "7950x3d"),
    (re.compile(r"\b7950\s*x\b(?!\s*3d)", re.IGNORECASE), "7950x"),
    (re.compile(r"\b7900\s*x3d\b", re.IGNORECASE), "7900x3d"),
    (re.compile(r"\b7900\s*x\b(?!\s*(?:3d|t))", re.IGNORECASE), "7900x"),
    (re.compile(r"\bryzen\s*(?:9\s*)?7900\b(?!\s*(?:xt|xtx|x))", re.IGNORECASE), "ryzen 9 7900"),
    (re.compile(r"\b7800\s*x3d\b", re.IGNORECASE), "7800x3d"),
    (re.compile(r"\b7700\s*x\b(?!\s*t)", re.IGNORECASE), "7700x"),
    (re.compile(r"\bryzen\s*(?:7\s*)?7700\b(?!\s*(?:x|xt))", re.IGNORECASE), "ryzen 7 7700"),
    (re.compile(r"\b7600\s*x3d\b", re.IGNORECASE), "7600x3d"),
    (re.compile(r"\b7600\s*x\b(?!\s*(?:3d|t))", re.IGNORECASE), "7600x"),
    (re.compile(r"\bryzen\s*(?:5\s*)?7600\b(?!\s*(?:xt|x))", re.IGNORECASE), "ryzen 5 7600"),
    (re.compile(r"\b7500\s*f\b", re.IGNORECASE), "7500f"),
    (re.compile(r"\b8700\s*f\b", re.IGNORECASE), "8700f"),
    (re.compile(r"\b8700\s*g\b", re.IGNORECASE), "8700g"),
    (re.compile(r"\b8600\s*g\b", re.IGNORECASE), "8600g"),
    (re.compile(r"\b8400\s*f\b", re.IGNORECASE), "8400f"),
    (re.compile(r"\b285\s*k\b", re.IGNORECASE), "285k"),
    (re.compile(r"\b265\s*kf?\b", re.IGNORECASE), "265k"),
    (re.compile(r"\b245\s*kf?\b", re.IGNORECASE), "245k"),
    (re.compile(r"\b(?:core\s+|intel\s+)?ultra\s*9\b", re.IGNORECASE), "ultra 9"),
    (re.compile(r"\b(?:core\s+|intel\s+)?ultra\s*7\b", re.IGNORECASE), "ultra 7"),
    (re.compile(r"\b(?:core\s+|intel\s+)?ultra\s*5\b", re.IGNORECASE), "ultra 5"),
    (re.compile(r"\b14900\s*kf?s?\b", re.IGNORECASE), "14900k"),
    (re.compile(r"\b14900\s*f?\b(?!\s*k)", re.IGNORECASE), "14900f"),
    (re.compile(r"\b13900\s*ks\b", re.IGNORECASE), "13900ks"),
    (re.compile(r"\b13900\s*kf?\b", re.IGNORECASE), "13900k"),
    (re.compile(r"\b14700\s*kf?\b", re.IGNORECASE), "14700k"),
    (re.compile(r"\b14700\s*f?\b(?!\s*k)", re.IGNORECASE), "14700f"),
    (re.compile(r"\b14600\s*kf?\b", re.IGNORECASE), "14600k"),
    (re.compile(r"\b14600\s*f?\b(?!\s*k)", re.IGNORECASE), "14600f"),
    (re.compile(r"\b14400\s*f?\b", re.IGNORECASE), "14400f"),
]

_HW_MB_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bx870e\b", re.IGNORECASE), "x870e"),
    (re.compile(r"\bx870\b(?!e)", re.IGNORECASE), "x870"),
    (re.compile(r"\bx670e?\b", re.IGNORECASE), "x670"),
    (re.compile(r"\bb850\b", re.IGNORECASE), "b850"),
    (re.compile(r"\bb650e\b", re.IGNORECASE), "b650e"),
    (re.compile(r"\bb650m\b", re.IGNORECASE), "b650m"),
    (re.compile(r"\bb650\b(?![em])", re.IGNORECASE), "b650"),
    (re.compile(r"\ba620m?\b", re.IGNORECASE), "a620"),
    (re.compile(r"\bz890\b", re.IGNORECASE), "z890"),
    (re.compile(r"\bb860\b", re.IGNORECASE), "b860"),
]

_DDR5_CAP_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:\b96\s*gb\b|2\s*[x×]\s*48\s*gb)", re.IGNORECASE), "96gb ddr5"),
    (re.compile(r"(?:\b64\s*gb\b|2\s*[x×]\s*32\s*gb|4\s*[x×]\s*16\s*gb)", re.IGNORECASE), "64gb ddr5"),
    (re.compile(r"(?:\b32\s*gb\b|2\s*[x×]\s*16\s*gb)", re.IGNORECASE), "32gb ddr5"),
    (re.compile(r"(?:\b16\s*gb\b|2\s*[x×]\s*8\s*gb)", re.IGNORECASE), "16gb ddr5"),
]

_NVME_HINT_RE = re.compile(
    r"\b(?:nvme|m\.?2|990\s*(?:pro|evo)|980\s*pro|9100\s*pro|sn850x?|kc3000|nm790|fury\s*renegade|vp4300|legend\s*8\d0|nv[23])\b",
    re.IGNORECASE,
)
_SSD_CAP_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b8\s*tb\b", re.IGNORECASE), "8tb nvme"),
    (re.compile(r"\b4\s*tb\b", re.IGNORECASE), "4tb nvme"),
    (re.compile(r"\b2\s*tb\b", re.IGNORECASE), "2tb nvme"),
    (re.compile(r"\b1\s*tb\b", re.IGNORECASE), "1tb nvme"),
]

# 1:1 mapping between canonical monitor buckets in `scrapers/classifier.py` and compact `mon:*` tags in `seen.json`
MONITOR_CANONICAL_TO_TAG: dict[str, str] = {
    'Monitor 24" Full HD herní (144–240 Hz, IPS/VA)': "mon:24-fhd",
    'Monitor 27" Full HD herní (144–280 Hz, IPS/VA)': "mon:27-fhd",
    'Monitor 27" QHD herní (144–180 Hz, IPS/VA)': "mon:27-qhd-144",
    'Monitor 27" QHD rychlý herní (240–360 Hz, IPS/VA)': "mon:27-qhd-240",
    'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)': "mon:27-qhd-oled",
    'Monitor 27" 4K pracovní IPS (60 Hz, USB-C)': "mon:27-4k-ips",
    'Monitor 27" 4K herní IPS/VA (144–160 Hz)': "mon:27-4k-144",
    'Monitor 32" 4K herní IPS/VA (144–160 Hz)': "mon:32-4k-144",
    'Monitor 32" 4K OLED / QD-OLED (240 Hz)': "mon:32-4k-oled",
    'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)': "mon:34-uwqhd",
    'Monitor 34" Ultrawide UWQHD OLED (165–240 Hz)': "mon:34-uwqhd-oled",
    'Monitor 49" Super-Ultrawide VA (DQHD 144–240 Hz)': "mon:49-va",
    'Monitor 49" Super-Ultrawide OLED (DQHD 240 Hz)': "mon:49-oled",
}

# Exact well-known monitor model signatures that uniquely identify a tier even when size/Hz is omitted
_MONITOR_MODEL_TAG_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:aw2725df|mag\s*271qpx|mpg\s*271qrx|pg27aqdm|pg27aqdp|fo27q3|xg27aqdmg|27gs95qe|27gr95qe)\b", re.IGNORECASE), "mon:27-qhd-oled"),
    (re.compile(r"\b(?:aw3225qf|mpg\s*321urx|mag\s*321upx?|pg32ucdm|pg32ucdp|fo32u2p?|32gs95ue|g80sd)\b", re.IGNORECASE), "mon:32-4k-oled"),
    (re.compile(r"\b(?:aw3423dwf?|aw3425dw|meg\s*342c|mpg\s*341cqpx|pg34wcdm|odyssey\s*oled\s*g8|g85sb)\b", re.IGNORECASE), "mon:34-uwqhd-oled"),
    (re.compile(r"\b(?:g95sc|g93sc|odyssey\s*oled\s*g9|pg49wcd|co49dq|491cqp)\b", re.IGNORECASE), "mon:49-oled"),
    (re.compile(r"\b(?:odyssey\s*(?:neo\s*)?g9|c49g9|s49ag95)\b", re.IGNORECASE), "mon:49-va"),
    (re.compile(r"\b(?:u2723qe|u2724d|u2720q|s2722qc|p2723qe|pd2705u|pd2725u|pa279crv)\b", re.IGNORECASE), "mon:27-4k-ips"),
]

_MONITOR_LINE_HINT_RE = re.compile(
    r"(?:\bmonitor\w*\b|\b(?:ultrasharp|ultragear|odyssey|alienware\s+aw\d|proart)\b|"
    r"\b(?:aw27|aw32|aw34|u272\d|pg27|pg32|pg49|fo27|fo32|271qpx|271qrx|321urx)\w*\b|"
    r"(?:^|[\s,(/+])(?:23[.,]8|24|26[.,]5|27|31[.,]5|32|34|49)\s*(?:\"|''|″|“|”|palc\w*))",
    re.IGNORECASE,
)
_MONITOR_NEGATION_RE = re.compile(
    r"(?:bez\s+monitoru|monitor\s+nen[íi]\s+sou[čc][áa]st[íi]|pouze\s+pc\s+bez\s+monitoru|mo[žz]no\s+dokoupit\s+monitor)",
    re.IGNORECASE,
)
_COOLER_OLED_ONLY_RE = re.compile(
    r"(?:kraken|ryujin|hydroshift|vodn[íi]\s+chlaz|\baio\b|chladi[čc])",
    re.IGNORECASE,
)
# Size-less fallback monitor tags -> which specific `mon:*` catalog tags should wake them up on upward shift
_MONITOR_FALLBACK_COMPAT: dict[str, frozenset[str]] = {
    "mon:oled": frozenset({"mon:27-qhd-oled", "mon:32-4k-oled", "mon:34-uwqhd-oled", "mon:49-oled"}),
    "mon:4k": frozenset({"mon:27-4k-ips", "mon:27-4k-144", "mon:32-4k-144"}),
    "mon:uwqhd": frozenset({"mon:34-uwqhd"}),
    "mon:qhd": frozenset({"mon:27-qhd-144", "mon:27-qhd-240"}),
    "mon:fhd": frozenset({"mon:24-fhd", "mon:27-fhd"}),
}


def extract_monitor_tags(text: str) -> list[str]:
    """
    Precision-first monitor tag extractor for PC bundles (zero AI cost).
    Isolates only lines/segments that actually refer to a bundled monitor (ignoring
    marketing phrases like 'hraní ve 4K', 'bez monitoru', or OLED screens on AIO coolers)
    and maps them to canonical `mon:*` tags matching the 13 monitor tiers in `SEED_COMPONENTS`.
    """
    if not text or not text.strip():
        return []

    mon_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _MONITOR_NEGATION_RE.search(line):
            continue
        if not _MONITOR_LINE_HINT_RE.search(line):
            continue
        # Ignore AIO liquid cooler lines with tiny LCD/OLED screens unless the line also mentions a real monitor
        if _COOLER_OLED_ONLY_RE.search(line) and not re.search(r"\bmonitor\w*\b|(?:24|27|32|34|49)\s*(?:\"|''|″|palc)", line, re.IGNORECASE):
            continue
        mon_lines.append(line)

    if not mon_lines:
        return []

    tags: list[str] = []
    seen_tags: set[str] = set()

    def _add_tag(t: str) -> None:
        if t not in seen_tags:
            seen_tags.add(t)
            tags.append(t)

    # 1) Try exact model signatures + precision classifier line-by-line (handles multi-monitor bundles cleanly)
    for line in mon_lines:
        matched_line = False
        for pat, mtag in _MONITOR_MODEL_TAG_PATTERNS:
            if pat.search(line):
                _add_tag(mtag)
                matched_line = True
        if not matched_line:
            canonical = _classify_monitor(line, category_hint="monitor")
            if canonical and canonical in MONITOR_CANONICAL_TO_TAG:
                _add_tag(MONITOR_CANONICAL_TO_TAG[canonical])
                matched_line = True

    if tags:
        return tags[:2]

    # 2) Try combined monitor lines in case size and resolution/Hz are split across two adjacent lines
    combined = " ".join(mon_lines)
    canonical = _classify_monitor(combined, category_hint="monitor")
    if canonical and canonical in MONITOR_CANONICAL_TO_TAG:
        return [MONITOR_CANONICAL_TO_TAG[canonical]]

    # 3) Controlled fallback tags when a PC title/description clearly bundles a monitor without exact diagonal size/Hz
    if re.search(r"\b(?:qd[\s-]?oled|w[\s-]?oled|oled)\b", combined, re.IGNORECASE):
        if re.search(r"(?:^|[\s,(/+])34\s*(?:\"|''|″|“|”|palc)", combined, re.IGNORECASE):
            return ["mon:34-uwqhd-oled"]
        if re.search(r"(?:^|[\s,(/+])32\s*(?:\"|''|″|“|”|palc)", combined, re.IGNORECASE):
            return ["mon:32-4k-oled"]
        if re.search(r"(?:^|[\s,(/+])49\s*(?:\"|''|″|“|”|palc)", combined, re.IGNORECASE):
            return ["mon:49-oled"]
        return ["mon:oled"]
    if re.search(r"\b(?:uwqhd|3440\s*[x×]\s*1440|ultrawide|ultra[\s-]?wide)\b", combined, re.IGNORECASE) or re.search(
        r"(?:^|[\s,(/+])34\s*(?:\"|''|″|“|”|palc)", combined, re.IGNORECASE
    ):
        return ["mon:34-uwqhd"]
    if re.search(r"\b(?:4k|uhd|2160p?|3840\s*[x×]\s*2160)\b", combined, re.IGNORECASE):
        return ["mon:4k"]
    if re.search(r"\b(?:w?qhd|1440p?|2560\s*[x×]\s*1440|2k)\b", combined, re.IGNORECASE):
        return ["mon:qhd"]
    if re.search(r"\b(?:fhd|full\s*hd|1080p?|\b(?:144|165|180|240|280|360)\s*hz)\b", combined, re.IGNORECASE):
        return ["mon:fhd"]
    if re.search(r"\bmonitor\w*\b", combined, re.IGNORECASE):
        return ["mon:generic"]
    return []


def extract_hardware_tags(
    title: str,
    description: str = "",
    attributes: dict | None = None,
) -> list[str]:
    """
    Deterministically extract compact, normalized hardware tags from a listing's
    full title + description + attributes (zero AI cost). Saved into `seen.json`
    so Python can accurately wake up generic-title PCs (e.g. 'Herní PC s OLED')
    when an internal component or bundled monitor's price rises >= 10% in `market_prices.json`.
    """
    parts = [title or "", description or ""]
    if isinstance(attributes, dict):
        parts.extend(f"{k} {v}" for k, v in attributes.items())
    blob = "\n".join(p for p in parts if p)
    if not blob.strip():
        return []

    tags: list[str] = []
    seen_set: set[str] = set()

    def _add(tag: str) -> None:
        if tag not in seen_set:
            seen_set.add(tag)
            tags.append(tag)

    for pat, tag in _HW_GPU_PATTERNS:
        if pat.search(blob):
            _add(tag)
    for pat, tag in _HW_CPU_PATTERNS:
        if pat.search(blob):
            _add(tag)

    # DDR5 RAM capacities (match only when DDR5 appears in listing; skip VRAM false hits like "16GB" GPU)
    if re.search(r"\bddr5\b", blob, re.IGNORECASE):
        ram_found = False
        # Inspect lines/snippets mentioning DDR5 or RAM first so GPU 16GB/32GB VRAM doesn't pollute RAM capacity
        ram_lines = "\n".join(
            line for line in blob.splitlines()
            if re.search(r"(?:ddr5|\bram\b|pam[ěe][ťt]|fury|vengeance|viper|trident|dominator|cl\s*[234]\d|mhz)", line, re.IGNORECASE)
        )
        ram_scope = ram_lines if ram_lines.strip() else blob
        for pat, tag in _DDR5_CAP_PATTERNS:
            if pat.search(ram_scope):
                _add(tag)
                ram_found = True
                break
        if not ram_found:
            _add("ddr5")

    if _NVME_HINT_RE.search(blob):
        ssd_lines = "\n".join(
            line for line in blob.splitlines()
            if re.search(r"(?:nvme|m\.?2|\bssd\b|disk|úložišt|uložišt|samsung|wd\s|kingston|crucial|lexar|patriot|adata|kioxia)", line, re.IGNORECASE)
        )
        ssd_scope = ssd_lines if ssd_lines.strip() else blob
        for pat, tag in _SSD_CAP_PATTERNS:
            if pat.search(ssd_scope):
                _add(tag)

    for pat, tag in _HW_MB_PATTERNS:
        if pat.search(blob):
            _add(tag)

    for mtag in extract_monitor_tags(blob):
        _add(mtag)

    return tags[:12]


def listing_matches_moved_components(
    title: str,
    moved_entries: list[dict],
    hw_tags: list[str] | None = None,
) -> bool:
    """
    Return True if a listing's stored `hw_tags` (extracted from full description) OR
    its `title` matches any component/monitor whose market price shifted >= 10%.
    Uses exact tag equality for chips/RAM/monitors (so '4080' never falsely wakes up '4080 super'
    and 'mon:27-qhd-oled' wakes up exact 27" OLED PCs or size-less 'mon:oled' bundles).
    """
    if not moved_entries:
        return False
    low_title = (title or "").lower()
    norm_tags = [str(t).strip().lower() for t in (hw_tags or []) if str(t).strip()]
    tag_set = set(norm_tags)

    for entry in moved_entries:
        is_monitor = str(entry.get("category") or "").lower() == "monitor"
        for raw_kw in entry.get("keywords") or []:
            kw = str(raw_kw or "").strip().lower()
            if not kw:
                continue
            # 1) Exact match against extracted Python HW tags (works even on generic titles!)
            if kw in tag_set:
                return True
            # Handle size-less monitor fallback tags (e.g. 'mon:oled' matches 'mon:27-qhd-oled')
            if kw.startswith("mon:"):
                for fallback_tag, compat_targets in _MONITOR_FALLBACK_COMPAT.items():
                    if fallback_tag in tag_set and kw in compat_targets:
                        return True
                continue
            # Handle SSD capacity keyword ('2tb') matching extracted SSD tag ('2tb nvme')
            if kw.endswith("tb") and f"{kw} nvme" in tag_set:
                return True
            # 2) Fallback substring match on title (for legacy entries without hw_tags;
            #    for monitors require monitor context in title so 'RTX 5080 4K' GPUs never falsely match)
            if low_title and kw in low_title:
                if is_monitor and not _MONITOR_LINE_HINT_RE.search(title or ""):
                    continue
                return True
    return False
