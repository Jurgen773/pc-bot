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
    # GPUs (14 chips — edition/cooler tiers handled via correction matrix)
    {"name": "RTX 4070 Super 12GB", "category": "gpu", "keywords": "4070 super,4070s"},
    {"name": "RTX 4070 Ti 12GB", "category": "gpu", "keywords": "4070 ti,4070ti"},
    {"name": "RTX 4070 Ti Super 16GB", "category": "gpu", "keywords": "4070 ti super,4070ti super"},
    {"name": "RTX 4080 16GB", "category": "gpu", "keywords": "4080"},
    {"name": "RTX 4080 Super 16GB", "category": "gpu", "keywords": "4080 super,4080s"},
    {"name": "RTX 4090 24GB", "category": "gpu", "keywords": "4090"},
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
   - Dohledej přes Google Search aktuální (≤ 60 dní) prodané ceny na **eBay.de / Geizhals.de / Idealo.de / Kleinanzeigen** v EUR, přepočítej kurzem na Kč a porovnej s českým trhem (nikdy neber půl roku staré ceny!).

Vrať POUZE validní JSON odpovídající schématu `PriceGuideResponse` pro všechny požadované komponenty.
"""


class PriceEntry(BaseModel):
    name: str = Field(description="Přesný název komponenty.")
    category: str = Field(description="Kategorie: gpu, cpu, ram, ssd nebo motherboard.")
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
        if not raw_name or raw_name in LEGACY_OBSOLETE_KEYS:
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
        # Repair keywords from seed or Unicode-safe extractor when missing/broken
        existing_kws = entry.get("keywords") if isinstance(entry.get("keywords"), list) else []
        has_broken_kw = any(k in {"edn", "kvalitn", "vlajkov", "extern"} for k in existing_kws)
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
        "desktop", "apod", "dram", "less", "externí",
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
        if low.startswith("ddr5 ") and "(desktop)" in low:
            cap = low.split()[1]  # 16gb / 32gb / 64gb / 96gb
            if f"ddr5 {cap}" in nlow and "so-dimm" not in nlow:
                return int(entry.get("price_warranty_czk") or 0) or None
        if low.startswith("nvme m.2 "):
            cap_m = re.search(r"\b([1248]tb)\b", low)
            if cap_m and cap_m.group(1) in nlow and "nvme m.2" in nlow:
                if "qlc" in low and "qlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
                if "tlc" in low and "tlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
                if "směs" in low and "qlc" in nlow:
                    return int(entry.get("price_warranty_czk") or 0) or None
        if low == "am5 b650/b850 deska" and "am5 střední deska" in nlow:
            return int(entry.get("price_warranty_czk") or 0) or None
        if low == "am5 x670/x870 deska" and "am5 vyšší deska" in nlow:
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
        return sale_counts.get("DDR5 64GB (desktop)", 0)
    if "32gb" in low and "ddr5" in low:
        return sale_counts.get("DDR5 32GB (desktop)", 0)
    if "16gb" in low and "ddr5" in low:
        return sale_counts.get("DDR5 16GB (desktop)", 0)
    if "1tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 1TB (entry / QLC)", 0)
    if "1tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 1TB (kvalitní 3D TLC)", 0)
    if "2tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 2TB (entry / QLC)", 0)
    if "2tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 2TB (kvalitní 3D TLC)", 0)
    if "4tb" in low and "qlc" in low:
        return sale_counts.get("NVMe M.2 4TB (entry / QLC)", 0)
    if "4tb" in low and "tlc" in low:
        return sale_counts.get("NVMe M.2 4TB (kvalitní 3D TLC)", 0)
    if "am5" in low and ("b650" in low or "b850" in low):
        return sale_counts.get("AM5 B650/B850 deska", 0)
    if "am5" in low and ("x670" in low or "x870" in low):
        return sale_counts.get("AM5 X670/X870 deska", 0)
    if "1851" in low:
        return sale_counts.get("LGA 1851 B860/Z890 deska", 0)
    return 0


def refresh_price_guide(
    guide: dict,
    api_key: str | None = None,
    aukro_context: str | None = None,
    bazos_context: str = "",
    czech_sale_counts: dict[str, int] | None = None,
    errors_out: list[str] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Rebuild weekly `market_prices.json` using Aukro statistical comps (IQR/Median/STR),
    our passive Bazoš velocity DB, and 1 grounded Gemini call (`gemini-4-neon` + Google Search)
    with explicit EU/eBay.de verification for low-liquidity items (<3 recent Czech sales).
    Detects cumulative >= 10% shifts compared to `last_reeval_price_czk` (catches
    gradual multi-week drift like +9% then +9%!).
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

    existing_items: dict[str, dict] = guide.get("items") or {}

    # Combine seed catalog with any previously auto-discovered components (dropping obsolete merged keys)
    catalog_by_name: dict[str, str] = {s["name"]: s["category"] for s in SEED_COMPONENTS}
    for name, entry in existing_items.items():
        if name in LEGACY_OBSOLETE_KEYS:
            continue
        if name not in catalog_by_name:
            catalog_by_name[name] = str(entry.get("category") or "component")

    catalog_lines: list[str] = []
    for name, cat in catalog_by_name.items():
        cz_cnt = _czech_sales_for_catalog_item(name, merged_counts)
        low_liq_tag = " [NÍZKÁ LIKVIDITA V ČR — OVĚŘ EU/EBAY.DE <= 60 DNÍ]" if cz_cnt < 3 else ""
        catalog_lines.append(f"- {name} ({cat}){low_liq_tag}")

    context_parts = [p for p in (aukro_context, bazos_context) if p]
    context_block = ("\n\n".join(context_parts) + "\n\n") if context_parts else ""

    prompt = (
        f"{context_block}"
        "Vytvoř aktuální ceník střízlivých českých bazarových prodejních cen (prosinec 2026) "
        "pro všechny následující komponenty. Použij přiložené české statistiky (Aukro + Bazoš) "
        "a Google Search (Alza/Heureka + u položek s nízkou likviditou v ČR cíleně eBay.de/Geizhals.de ≤ 60 dní):\n\n"
        + "\n".join(catalog_lines)
    )

    client = genai.Client(api_key=resolved_api_key)
    search_tool = types.Tool(google_search=types.GoogleSearch())
    parsed: PriceGuideResponse | None = None

    schema_json = json.dumps(PriceGuideResponse.model_json_schema(), ensure_ascii=False)
    grounded_json_prompt = (
        f"{prompt}\n\n"
        "Vrať POUZE čistý JSON objekt (bez dalšího textu okolo), který přesně odpovídá tomuto JSON schématu:\n"
        f"{schema_json}"
    )

    for model_name in DEFAULT_GUIDE_MODELS:
        logger.info("Refreshing market_prices.json (%d items) via %s + Google Search...", len(catalog_lines), model_name)
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=PRICE_GUIDE_SYSTEM_PROMPT,
                    tools=[search_tool],
                    response_mime_type="application/json",
                    response_schema=PriceGuideResponse,
                    temperature=0.0,
                ),
            )
            parsed = PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
            break
        except Exception as exc:
            is_429 = "429" in str(exc) or "resource_exhausted" in str(exc).lower()
            if not is_429:
                logger.warning(
                    "Price guide schema+search failed on '%s' (%s); waiting 5s and retrying WITH Google Search via JSON prompt...",
                    model_name,
                    exc,
                )
                time.sleep(5)
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=grounded_json_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=PRICE_GUIDE_SYSTEM_PROMPT,
                            tools=[search_tool],
                            temperature=0.0,
                        ),
                    )
                    parsed = PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
                    break
                except Exception as exc_gs:
                    logger.warning("Price guide grounded JSON prompt failed on '%s': %s", model_name, exc_gs)

            logger.warning("Price guide retrying WITHOUT Google Search on '%s'...", model_name)
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=PRICE_GUIDE_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=PriceGuideResponse,
                        temperature=0.0,
                    ),
                )
                parsed = PriceGuideResponse.model_validate_json(_extract_json_object(resp.text))
                break
            except Exception as exc2:
                logger.warning("Price guide fallback failed on '%s': %s", model_name, exc2)

    if parsed is None or not parsed.items:
        msg = "Nepodařilo se aktualizovat ceník market_prices.json přes Gemini API (všechny modely selhaly)."
        logger.error(msg)
        if errors_out is not None:
            errors_out.append(msg)
        return guide, []

    now_prague = datetime.now(PRAGUE_TZ)
    now_iso = now_prague.isoformat()
    now_cz = now_prague.strftime("%d.%m.%Y %H:%M")

    existing_items: dict[str, dict] = normalize_and_dedupe_items(guide.get("items") or {})
    seed_by_dedup = {_catalog_dedup_key(s["name"]): s for s in SEED_COMPONENTS}
    new_items: dict[str, dict] = dict(existing_items)
    moved_entries: list[dict] = []

    for item in parsed.items:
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
            logger.info(
                "Market price cumulative shift >= 10%% for '%s': %d -> %d Kč (%+.1f%%)",
                canonical_name,
                prev_reeval_price,
                new_price,
                shift_pct * 100,
            )
            moved_entries.append(entry)

    updated_guide = {
        "updated_at": now_iso,
        "updated_at_cz": now_cz,
        "items": normalize_and_dedupe_items(new_items),
    }
    save_price_guide(updated_guide)
    logger.info(
        "Saved market_prices.json with %d components (%d triggered >=10%% cumulative shift).",
        len(new_items),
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
        # Skip brand-specific AIB editions of GPUs/RAM/SSDs/MBs already covered by canonical tiers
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


def format_price_guide_for_prompt(guide: dict) -> str:
    items = guide.get("items") or {}
    if not items:
        return ""
    lines = [
        f"CENTRÁLNÍ CENÍK REÁLNÝCH BAZAROVÝCH PRODEJNÍCH CEN V ČR (aktualizováno {guide.get('updated_at_cz', 'nedávno')}):"
    ]
    for entry in items.values():
        pw = f"{int(entry['price_warranty_czk']):,}".replace(",", " ")
        pnw = f"{int(entry['price_no_warranty_czk']):,}".replace(",", " ")
        lines.append(
            f"- [{entry.get('category', '')}] {entry['name']}: se zárukou ~{pw} Kč | bez záruky ~{pnw} Kč "
            f"(úroveň {entry.get('source_tier', '?')}: {entry.get('basis', '')})"
        )
    return "\n".join(lines)


def listing_matches_moved_components(title: str, moved_entries: list[dict]) -> bool:
    """Return True if a listing title matches any keyword of components whose market price shifted >= 10%."""
    if not moved_entries or not title:
        return False
    low = title.lower()
    for entry in moved_entries:
        for kw in entry.get("keywords") or []:
            if kw and kw.lower() in low:
                return True
    return False
