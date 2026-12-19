from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from scrapers.market_prices import fetch_aukro_sold_price_context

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

# Core tracked hardware catalog (extended automatically via discovered_prices)
SEED_COMPONENTS: list[dict[str, str]] = [
    # GPUs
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
    # CPUs
    {"name": "Ryzen 5 7500F / 7600", "category": "cpu", "keywords": "7500f,7600"},
    {"name": "Ryzen 7 7700 / 7700X", "category": "cpu", "keywords": "7700"},
    {"name": "Ryzen 7 7800X3D", "category": "cpu", "keywords": "7800x3d"},
    {"name": "Ryzen 9 7900X / 7900X3D", "category": "cpu", "keywords": "7900x,7900x3d"},
    {"name": "Ryzen 9 7950X / 7950X3D", "category": "cpu", "keywords": "7950x,7950x3d"},
    {"name": "Ryzen 5 9600X / Ryzen 7 9700X", "category": "cpu", "keywords": "9600x,9700x"},
    {"name": "Ryzen 7 9800X3D", "category": "cpu", "keywords": "9800x3d"},
    {"name": "Ryzen 9 9900X / 9950X / 9950X3D", "category": "cpu", "keywords": "9900x,9950x"},
    {"name": "Intel Core Ultra 5 245K", "category": "cpu", "keywords": "245k,ultra 5"},
    {"name": "Intel Core Ultra 7 265K", "category": "cpu", "keywords": "265k,ultra 7"},
    {"name": "Intel Core Ultra 9 285K", "category": "cpu", "keywords": "285k,ultra 9"},
    # RAM
    {"name": "DDR5 32GB (2x16GB 6000 CL30)", "category": "ram", "keywords": "32gb ddr5,32 gb ddr5,2x16gb ddr5"},
    {"name": "DDR5 64GB (2x32GB 6000 CL30)", "category": "ram", "keywords": "64gb ddr5,64 gb ddr5,2x32gb ddr5"},
    {"name": "DDR5 96GB (2x48GB DDR5)", "category": "ram", "keywords": "96gb ddr5,96 gb ddr5,2x48gb ddr5"},
    # SSDs
    {"name": "NVMe M.2 2TB (kvalitní 3D TLC)", "category": "ssd", "keywords": "2tb,2 tb"},
    {"name": "NVMe M.2 4TB (kvalitní 3D TLC)", "category": "ssd", "keywords": "4tb,4 tb"},
    {"name": "NVMe M.2 8TB (kvalitní 3D TLC)", "category": "ssd", "keywords": "8tb,8 tb"},
    # Motherboards
    {"name": "AM5 B650 základní deska (střední třída)", "category": "motherboard", "keywords": "b650"},
    {"name": "AM5 B850 základní deska", "category": "motherboard", "keywords": "b850"},
    {"name": "AM5 X670E / X870E high-end deska", "category": "motherboard", "keywords": "x670,x870"},
    {"name": "LGA 1851 Z890 základní deska", "category": "motherboard", "keywords": "z890,lga 1851"},
]

PRICE_GUIDE_SYSTEM_PROMPT = """Jsi expert na český bazarový trh s PC hardwarem (pc.bazos.cz, aukro.cz, Alza.cz, Heureka.cz) v prosinci 2026.
Tvým úkolem je sestavit STŘÍZLIVÝ ceník reálných prodejních cen v ČR (za kolik se komponenta opravdu prodá do 1–2 týdnů na Bazoši/Aukru, NE přestřelené nabídkové ceny).

POVINNÁ 4-STUPŇOVÁ KASKÁDA OCEŇOVÁNÍ (v pořadí priority):
1. Úroveň 1 (nejvyšší priorita): Ukončené aukce s příhozy na Aukro.cz (přiložené v promptu).
2. Úroveň 2: Aktuální cena nového kusu v ČR (Alza / Heureka přes Google Search) minus srážka za stav a záruku:
   - Použité se zárukou v ČR: -22 % až -30 % z nejnižší seriózní nové ceny (bez DPH efektu).
   - Použité bez záruky / bez faktury: -30 % až -40 %.
   - U drahých nízkolikvidních dílů (64–96 GB DDR5, 4–8 TB NVMe SSD) ještě konzervativnější.
3. Úroveň 3 (když se model už nový neprodává ani nemá ukončené aukce):
   - Najdi nejbližší výkonnostní ekvivalent aktuální generace, který se dnes nový prodává, a odečti generační/stáří diskont -25 % až -40 % (u unikátních 24 GB VRAM karet jako RTX 4090 zohledni AI/VRAM poptávku).
4. Úroveň 4: EU prodané bazarové ceny (např. eBay.de v EUR -> Kč) nebo nejnižší aktivní Bazoš minus smlouvací rezerva -10 % až -15 %.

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


def load_price_guide(path: Path = MARKET_PRICES_FILE) -> dict:
    if not path.exists():
        return {"updated_at": None, "updated_at_cz": "", "items": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), dict):
            return data
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", path, exc)
    return {"updated_at": None, "updated_at_cz": "", "items": {}}


def save_price_guide(guide: dict, path: Path = MARKET_PRICES_FILE) -> None:
    serialized = json.dumps(guide, ensure_ascii=False, indent=2) + "\n"
    path.write_text(serialized, encoding="utf-8")
    # Mirror to docs/market_prices.json so GitHub Pages can display the live price table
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
    low = name.lower()
    for seed in SEED_COMPONENTS:
        if seed["name"].lower() == low:
            return [k.strip() for k in seed["keywords"].split(",") if k.strip()]
    # Extract meaningful alphanumeric tokens (e.g. "5080", "9800x3d", "x870e")
    tokens = re.findall(r"[a-z0-9]{3,}", low)
    stop = {"rtx", "amd", "intel", "nvidia", "ryzen", "core", "gb", "tb", "ddr5", "nvme", "deska", "pro", "kvalitní"}
    filtered = [t for t in tokens if t not in stop]
    return filtered[:3] if filtered else [low]


def refresh_price_guide(
    guide: dict,
    api_key: str | None = None,
    aukro_context: str | None = None,
    errors_out: list[str] | None = None,
) -> tuple[dict, list[dict]]:
    """
    Rebuild weekly `market_prices.json` using Aukro ended auctions + 1 grounded
    Gemini call (`gemini-4-neon` + Google Search).
    Detects cumulative >= 10% shifts compared to `last_reeval_price_czk` (catches
    gradual multi-week drift like +9% then +9%!).
    Returns `(updated_guide, moved_entries)`.
    """
    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        logger.warning("Cannot refresh market_prices.json: GEMINI_API_KEY missing.")
        return guide, []

    if aukro_context is None:
        aukro_context = fetch_aukro_sold_price_context()

    existing_items: dict[str, dict] = guide.get("items") or {}

    # Combine seed catalog with any previously auto-discovered components
    catalog_by_name: dict[str, str] = {s["name"]: s["category"] for s in SEED_COMPONENTS}
    for name, entry in existing_items.items():
        if name not in catalog_by_name:
            catalog_by_name[name] = str(entry.get("category") or "component")

    catalog_lines = [f"- {name} ({cat})" for name, cat in catalog_by_name.items()]
    context_block = f"{aukro_context}\n\n" if aukro_context else ""

    prompt = (
        f"{context_block}"
        "Vytvoř aktuální ceník střízlivých českých bazarových prodejních cen (prosinec 2026) "
        "pro všechny následující komponenty. Použij Google Search pro ověření aktuálních cen na Alza/Heureka/EU:\n\n"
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
                    "Price guide schema+search failed on '%s' (%s); retrying WITH Google Search via JSON prompt...",
                    model_name,
                    exc,
                )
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

    new_items: dict[str, dict] = dict(existing_items)
    moved_entries: list[dict] = []

    for item in parsed.items:
        prev = existing_items.get(item.name)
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
            "name": item.name,
            "category": item.category,
            "price_warranty_czk": new_price,
            "price_no_warranty_czk": int(item.price_no_warranty_czk),
            "last_reeval_price_czk": next_reeval_price,
            "source_tier": int(item.source_tier),
            "basis": item.basis,
            "keywords": (prev.get("keywords") if isinstance(prev, dict) and prev.get("keywords") else _default_keywords_for_name(item.name)),
            "updated_at": now_iso,
        }
        new_items[item.name] = entry

        if shifted:
            logger.info(
                "Market price cumulative shift >= 10%% for '%s': %d -> %d Kč (%+.1f%%)",
                item.name,
                prev_reeval_price,
                new_price,
                shift_pct * 100,
            )
            moved_entries.append(entry)

    updated_guide = {
        "updated_at": now_iso,
        "updated_at_cz": now_cz,
        "items": dict(sorted(new_items.items())),
    }
    save_price_guide(updated_guide)
    logger.info(
        "Saved market_prices.json with %d components (%d triggered >=10%% cumulative shift).",
        len(new_items),
        len(moved_entries),
    )
    return updated_guide, moved_entries


def merge_discovered_prices(guide: dict, discovered: list[dict]) -> int:
    """
    Auto-learn newly priced components returned by Phase 2 (`discovered_prices`)
    and persist them into `market_prices.json` for future weekly refreshes.
    """
    if not discovered:
        return 0
    items = guide.setdefault("items", {})
    now_iso = datetime.now(PRAGUE_TZ).isoformat()
    added = 0

    for entry in discovered:
        name = str(entry.get("name") or "").strip()
        price_w = int(entry.get("price_warranty_czk") or 0)
        price_nw = int(entry.get("price_no_warranty_czk") or 0)
        if not name or price_w <= 0:
            continue
        if name in items:
            continue
        items[name] = {
            "name": name,
            "category": str(entry.get("category") or "component"),
            "price_warranty_czk": price_w,
            "price_no_warranty_czk": price_nw if price_nw > 0 else int(round(price_w * 0.85)),
            "last_reeval_price_czk": price_w,
            "source_tier": int(entry.get("source_tier") or 2),
            "basis": str(entry.get("basis") or "auto-discovered in Phase 2"),
            "keywords": _default_keywords_for_name(name),
            "updated_at": now_iso,
        }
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
