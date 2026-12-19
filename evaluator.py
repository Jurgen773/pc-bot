from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable, Iterable

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from scrapers import COMPONENT_LABELS_CZ, Listing

logger = logging.getLogger(__name__)

# Cost-optimized hybrid model chains:
# Phase 1: fast modern triage in batches of 25 grounded with market_prices.json + Aukro sold prices
DEFAULT_PHASE1_MODELS: list[str] = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# Phase 2: flagship gemini-4-neon (with Google Search grounding) ONLY for top finalists,
# with automatic fallback if credit/quota runs out.
DEFAULT_PHASE2_MODELS: list[str] = [
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

PHASE1_SYSTEM_PROMPT = """Jsi rychlý předvýběrový filtr pro český bazarový trh s PC hardwarem (pc.bazos.cz, aukro.cz) v prosinci 2026.
Tvým úkolem v této 1. fázi (BEZ vyhledávání na webu) je z předložené dávky inzerátů vybrat všechny nadějné, výhodné kandidáty pro detailní ocenění v 2. fázi.
Při odhadu výhodnosti se aktivně řiď přiloženým CENTRÁLNÍM CENÍKEM a přehledem ukončených aukcí z Aukro.cz.
DŮLEŽITÉ: Pokud narazíš na zajímavou moderní komponentu, která v ceníku ještě není, NEVYŘAZUJ JI — pošli ji do 2. fáze, kde si její cenu živě dohledá model s Google Search!

OKAMŽITĚ VYŘAĎ:
- jasně předražené nebo běžné nudné nabídky bez výhody,
- komerční překupníky / eshopy / stavitele s marží (`is_company=true`, šablonové texty, "@instagram", desítky stejných sestav),
- nefunkční, poškozené, netestované věci, PC na díly, prázdné krabice, příslušenství, samostatné chladiče,
- DDR4 sestavy a slabé/staré komponenty mimo cílovku,
- běžné sestavy s Intel 13./14. gen (pusť jen pokud jde o opravdu silný cenový snipe),
- inzeráty s cenou "Dohodou" / "Nabídněte" / "Zdarma", pokud v textu popisu není uvedena konkrétní reálná částka.

PUSŤ DÁL DO FÁZE 2 (finalisté):
- Celé PC sestavy (AM5 Ryzen 7000/9000 hlavně X3D/Ryzen 9 nebo Intel Core Ultra, min. 32 GB DDR5, silné GPU RTX 4070S–5090 / RX 7900 XT/XTX / RX 9070/XT), kde se zdá být reálná úspora/zisk alespoň ~2 500–3 000+ Kč (bez horního cenového stropu — i drahé sestavy 80–120 tis. Kč s 64–96 GB DDR5 nebo 4–8 TB NVMe).
- **PC sestavy BEZ GPU (polosestavy / barebone) a kombo sety (např. AM5/Core Ultra CPU + deska + DDR5 RAM)** — jsou naprosto validní cíl, pokud je jejich cena výrazně pod součtem bazarových hodnot dílů!
- Samostatné komponenty (cílové GPU, AM5/Core Ultra CPU, 32–96 GB DDR5 RAM, 2–8 TB NVMe SSD, AM5/LGA1851 desky), které vypadají alespoň ~8–10 % pod běžnou českou bazarovou cenou.
- **Aukro aukce bez „Kup teď“ (`is_auction_only=true`, končí do 15 h):** pusť dál každou aukci s cílovým funkčním hardwarem, jejíž aktuální cena ještě NEPŘELEZLA přes rozumnou maximální cenu (ve 2. fázi pro ni určíme doporučený maximální příhoz).
- Zvláštní pozornost věnuj zlevněným inzerátům (`price_drop_info`) a přehodnocovaným inzerátům po změně cen (`reeval_reason="market_update"`).

Pokud žádný inzerát v dávce nevypadá výhodně, vrať `candidates: []`.
"""

PHASE2_SYSTEM_PROMPT = """Jsi expert na český bazarový trh s PC hardwarem (pc.bazos.cz, aukro.cz, Alza.cz, Heureka.cz) v prosinci 2026.
Toto je 2. FÁZE (FINÁLNÍ OCENĚNÍ S GOOGLE SEARCH GROUNDINGEM). Dostáváš předvybrané finalisty z 1. fáze.

POVINNÁ 4-STUPŇOVÁ KASKÁDA OCEŇOVÁNÍ (STŘÍZLIVÁ REÁLNÁ PRODEJNÍ CENA V ČR):
1. Úroveň 1: Přiložený CENTRÁLNÍ CENÍK (`market_prices.json`) a ukončené aukce s příhozy na Aukro.cz.
2. Úroveň 2: Aktuální cena nového kusu v ČR (Alza / Heureka přes Google Search) minus srážka za stav/záruku:
   - Zánovní se zárukou: -15 až -20 % | Použité se zárukou: -22 až -30 % | Bez záruky/faktury: -30 až -40 %.
   - U drahých nízkolikvidních dílů (64–96 GB DDR5, 4–8 TB NVMe SSD) ještě konzervativnější (chybějící odpočet DPH).
3. Úroveň 3 (když se model už nový neprodává ani nemá ukončené aukce):
   - Najdi nejbližší výkonnostní ekvivalent aktuální generace, který se dnes nový prodává, a odečti generační/stáří diskont -25 až -40 % (u 24 GB VRAM karet jako RTX 4090 zohledni AI/VRAM poptávku).
4. Úroveň 4: Prodané kusy v EU (např. eBay.de v EUR -> Kč) nebo nejnižší aktivní Bazoš minus smlouvací rezerva -10 až -15 %.

AUTOMATICKÉ UČENÍ CENÍKU (`discovered_prices`):
- Pokud při oceňování narazíš na konkrétní moderní komponentu, která ještě NENÍ v přiloženém CENTRÁLNÍM CENÍKU, dohledej její cenu přes Google Search a přidej ji do pole `discovered_prices`, aby se od příště automaticky hlídala v ceníku!

PRAHOVÉ PODMÍNKY PRO FINÁLNÍ VÝBĚR (ŽÁDNÝ HORNÍ CENOVÝ STROP):
- **Celé PC sestavy a polosestavy BEZ GPU / kombo sety (`pc_deals`)**: Pusť sestavu (včetně PC bez GPU nebo kombo setu CPU+deska+RAM — u těch nastav `is_without_gpu=true`), kde je součet střízlivých reálných prodejních cen komponent alespoň o **~3 000 Kč a více** vyšší než reálná cena inzerátu.
- **Dílčí komponenty (`component_deals`)**: Pusť komponentu, která je alespoň **~10 % a více pod střízlivou reálnou bazarovou cenou** v ČR.
- **SPECIÁLNÍ REŽIM PRO AUKRO AUKCE BEZ „KUP TEĎ“ (`is_auction_only=true`):**
  - U aukce bez „Kup teď“ NEBER aktuální nízký příhoz jako finální cenu a neslibuj fiktivní zisk!
  - Místo toho spočítej **střízlivou reálnou prodejní hodnotu** a vyplň **`max_bid_czk`** = doporučený maximální příhoz, do kterého se ještě vyplatí přihazovat (u PC/polosestav `celková hodnota - 3 000 Kč`, u komponent `~85–88 % reálné prodejní ceny`).
  - Pokud je aktuální cena aukce ZATÍM POD `max_bid_czk` (a jde o funkční cílový hardware), zařaď ji do výsledku a ve verdiktu jasně doporuč maximální příhoz. Pokud aktuální cena už `max_bid_czk` přelezla, aukci vyřaď!
- Stále vyřaď průměrné/předražené nabídky, DDR4, nefunkční/na díly a překupníky.

VÝSTUP:
Vrať POUZE validní JSON odpovídající schématu `EvaluationResult` (pole `pc_deals`, `component_deals` a případně `discovered_prices`). U každého vybraného inzerátu uveď přesné `id` ze vstupního JSONu.
"""


class Phase1Candidate(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupního JSONu.")
    priority_score: int = Field(
        ge=1,
        le=10,
        description="Odhadovaná atraktivita dealu 1–10 (10 = naprostý cenový snipe).",
    )
    short_note: str = Field(description="Stručný 1-větý důvod, proč stojí za detailní prověření v 2. fázi.")


class Phase1Result(BaseModel):
    candidates: list[Phase1Candidate] = Field(default_factory=list)


class ComponentValuation(BaseModel):
    part: str = Field(description="Typ komponenty (např. CPU, GPU, RAM, SSD, Deska + Zdroj + Skříň + Chlazení).")
    spec: str = Field(description="Konkrétní model / specifikace z inzerátu.")
    estimated_resale_czk: int = Field(description="Střízlivá reálná prodejní cena v Kč (prodatelná do 1–2 týdnů).")


class DiscoveredPrice(BaseModel):
    name: str = Field(description="Název nově objevené komponenty mimo stávající ceník.")
    category: str = Field(description="Kategorie: gpu, cpu, ram, ssd nebo motherboard.")
    price_warranty_czk: int = Field(description="Střízlivá reálná prodejní cena v ČR se zárukou (Kč).")
    price_no_warranty_czk: int = Field(description="Střízlivá reálná prodejní cena v ČR bez záruky (Kč).")
    source_tier: int = Field(ge=1, le=4, description="Použitá úroveň kaskády 1–4.")
    basis: str = Field(description="Stručný podklad ocenění.")


class PCDeal(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupu (např. bazos:123456 nebo aukro:7142423933).")
    title: str = Field(description="Přehledný název inzerátu.")
    listed_price: str = Field(description="Inzerovaná nebo z textu popisu vyčtená reálná cena (např. '48 000 Kč').")
    location: str = Field(description="Lokalita inzerátu.")
    component_breakdown: list[ComponentValuation] = Field(
        description="Rozpis odhadované prodejní ceny po jednotlivých komponentách (CPU, GPU, RAM, SSD, deska/zdroj/skříň/chlazení)."
    )
    total_estimated_value_czk: int = Field(description="Celkový součet střízlivých reálných prodejních cen komponent v Kč.")
    estimated_profit_or_savings_czk: int = Field(
        description="Odhadovaný rozdíl / úspora / zisk v Kč (total_estimated_value_czk minus cena inzerátu)."
    )
    verdict: str = Field(
        description="1–2 věty: jestli je lepší nechat si základ a prodat přebytky, nebo rozprodat celé, a případná rizika."
    )
    url: str = Field(default="", description="Přímý odkaz na inzerát.")
    source: str = Field(default="", description="Zdroj (Bazoš nebo Aukro).")
    previous_price_czk: int | None = Field(default=None, description="Původní cena před slevou (doplňuje systém).")
    current_price_czk: int | None = Field(default=None, description="Aktuální cena po slevě (doplňuje systém).")
    deal_status: str = Field(default="new", description="Stav: new, price_drop nebo market_update (doplňuje systém).")
    is_without_gpu: bool = Field(default=False, description="True pokud jde o polosestavu bez GPU nebo kombo set CPU+MB+RAM.")
    is_auction: bool = Field(default=False, description="True pokud jde o Aukro aukci bez Kup teď (doplňuje systém).")
    auction_end_iso: str = Field(default="", description="ISO čas konce aukce (doplňuje systém).")
    auction_bids: int = Field(default=0, description="Počet příhozů v aukci (doplňuje systém).")
    max_bid_czk: int | None = Field(
        default=None,
        description="Pouze pro Aukro aukce bez Kup teď: doporučený maximální výhodný příhoz v Kč.",
    )


class ComponentDeal(BaseModel):
    id: str = Field(description="Přesné ID inzerátu ze vstupu.")
    component_type: str = Field(description="Kategorie komponenty (Grafická karta, Procesor, DDR5 RAM, NVMe SSD, Základní deska).")
    title: str = Field(description="Přehledný název inzerátu.")
    listed_price: str = Field(description="Cena v inzerátu (nebo vyčtená z textu).")
    location: str = Field(description="Lokalita inzerátu.")
    estimated_market_price_czk: int = Field(description="Střízlivá reálná prodejní cena v ČR v Kč.")
    price_basis: str = Field(
        description="Stručná poznámka, o co se odhad opírá (např. 'ukončené Aukro 19–21 tis. Kč / nová na Alze 29 tis. Kč')."
    )
    estimated_discount_czk: int = Field(description="Odhadovaná sleva / potenciální zisk v Kč.")
    estimated_discount_pct: int = Field(description="Odhadovaná sleva / marže v procentech (celé číslo, např. 18).")
    verdict: str = Field(
        description="1–2 věty: proč jde o dobrou cenu + upozornění na případná rizika (chybějící záruka, podezřele nízká cena apod.)."
    )
    url: str = Field(default="", description="Přímý odkaz na inzerát.")
    source: str = Field(default="", description="Zdroj (Bazoš nebo Aukro).")
    previous_price_czk: int | None = Field(default=None, description="Původní cena před slevou (doplňuje systém).")
    current_price_czk: int | None = Field(default=None, description="Aktuální cena po slevě (doplňuje systém).")
    deal_status: str = Field(default="new", description="Stav: new, price_drop nebo market_update (doplňuje systém).")
    is_auction: bool = Field(default=False, description="True pokud jde o Aukro aukci bez Kup teď (doplňuje systém).")
    auction_end_iso: str = Field(default="", description="ISO čas konce aukce (doplňuje systém).")
    auction_bids: int = Field(default=0, description="Počet příhozů v aukci (doplňuje systém).")
    max_bid_czk: int | None = Field(
        default=None,
        description="Pouze pro Aukro aukce bez Kup teď: doporučený maximální výhodný příhoz v Kč.",
    )


class EvaluationResult(BaseModel):
    pc_deals: list[PCDeal] = Field(default_factory=list)
    component_deals: list[ComponentDeal] = Field(default_factory=list)
    discovered_prices: list[DiscoveredPrice] = Field(default_factory=list)


def _parse_model_list(env_name: str, default: list[str]) -> list[str]:
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return list(default)
    models = [m.strip() for m in raw.split(",") if m.strip()]
    return models or list(default)


def _chunked(items: list[Listing], size: int) -> Iterable[list[Listing]]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def _fmt_czk_plain(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ") + " Kč"


def _serialize_listing(listing: Listing, max_desc_chars: int = 1800) -> dict:
    desc = listing.description.strip()
    if len(desc) > max_desc_chars:
        desc = desc[:max_desc_chars] + "…"
    payload: dict = {
        "id": listing.id,
        "source": listing.source,
        "kind": listing.kind,
        "reeval_reason": listing.reeval_reason,
        "title": listing.title,
        "price_header": listing.price_raw,
        "location": listing.location,
        "date_posted": listing.date_posted,
        "url": listing.url,
        "description": desc,
    }
    if listing.price_czk is not None:
        payload["price_czk"] = listing.price_czk
    if listing.previous_price_czk is not None and listing.price_czk is not None:
        diff = listing.previous_price_czk - listing.price_czk
        pct = round((diff / listing.previous_price_czk) * 100)
        payload["price_drop_info"] = (
            f"SLEVA: {_fmt_czk_plain(listing.previous_price_czk)} -> "
            f"{_fmt_czk_plain(listing.price_czk)} (-{_fmt_czk_plain(diff)} / -{pct} %)"
        )
    if listing.component_type:
        payload["component_type"] = COMPONENT_LABELS_CZ.get(listing.component_type, listing.component_type)
    if listing.ending_time:
        payload["auction_ending_time"] = listing.ending_time
    if listing.is_auction_only:
        payload["is_auction_only"] = True
        payload["bids_count"] = listing.bids_count
    if listing.seller:
        payload["seller"] = listing.seller
    if listing.is_company is not None:
        payload["is_company"] = listing.is_company
    if listing.attributes:
        payload["attributes"] = listing.attributes
    return payload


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


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "too many requests" in msg
    )


def _is_daily_or_zero_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "perday" in msg
        or "per day" in msg
        or "limit: 0" in msg
        or "quotavalue" in msg
    )


class _ModelChainRunner:
    """
    Executes Gemini generate_content calls across a prioritized chain of models:
      - On daily quota exhaustion (RPD / limit: 0), immediately advances to the next
        model in the chain for the rest of the run (no wasted sleep).
      - On short-term RPM rate limits, waits briefly once before retrying or advancing.
    """

    def __init__(self, client: genai.Client, models: list[str], rpm_wait_seconds: int = 8) -> None:
        self.client = client
        self.models = list(models)
        self.index = 0
        self.rpm_wait_seconds = rpm_wait_seconds

    @property
    def active_model(self) -> str:
        return self.models[self.index]

    def generate(
        self,
        contents: str,
        config: types.GenerateContentConfig,
        allow_rpm_retry: bool = True,
    ):
        last_exc: Exception | None = None

        while self.index < len(self.models):
            model_name = self.models[self.index]
            try:
                return self.client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc):
                    raise

                if allow_rpm_retry and not _is_daily_or_zero_quota_error(exc):
                    logger.warning(
                        "Model '%s' hit RPM rate limit; waiting %ds for one retry...",
                        model_name,
                        self.rpm_wait_seconds,
                    )
                    time.sleep(self.rpm_wait_seconds)
                    try:
                        return self.client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=config,
                        )
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        if not _is_rate_limit_error(retry_exc):
                            raise

                if self.index + 1 < len(self.models):
                    next_model = self.models[self.index + 1]
                    logger.warning(
                        "Model '%s' exhausted (429); switching immediately to '%s' for the rest of this phase.",
                        model_name,
                        next_model,
                    )
                    self.index += 1
                    continue
                break

        assert last_exc is not None
        raise last_exc


def _run_phase1_batch(
    runner: _ModelChainRunner,
    batch: list[Listing],
    market_context: str = "",
) -> Phase1Result:
    serialized = [_serialize_listing(item, max_desc_chars=1000) for item in batch]
    context_block = f"{market_context}\n\n" if market_context else ""
    prompt = (
        f"{context_block}"
        "Proveď rychlý předvýběr následujících inzerátů (1. fáze s centrálním ceníkem a referencemi z Aukra) "
        "a vrať všechny nadějné kandidáty pro detailní ocenění v 2. fázi:\n\n"
        + json.dumps(serialized, ensure_ascii=False, indent=2)
    )
    config = types.GenerateContentConfig(
        system_instruction=PHASE1_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=Phase1Result,
        temperature=0.0,
    )
    response = runner.generate(prompt, config)
    return Phase1Result.model_validate_json(_extract_json_object(response.text))


def _run_phase2_batch(
    runner: _ModelChainRunner,
    finalists: list[Listing],
    market_context: str = "",
) -> EvaluationResult:
    serialized = [_serialize_listing(item, max_desc_chars=2400) for item in finalists]
    context_block = f"{market_context}\n\n" if market_context else ""
    prompt = (
        f"{context_block}"
        "Proveď detailní 2. fázi ocenění těchto předvybraných finalistů podle 4-stupňové kaskády. "
        "Ověř aktuální české reálné prodejní ceny (ceník + Aukro + Google Search) "
        "a vrať nabídky splňující prahy zisku/slevy (PC >= 3 000 Kč, komponenty >= 10 %):\n\n"
        + json.dumps(serialized, ensure_ascii=False, indent=2)
    )
    search_tool = types.Tool(google_search=types.GoogleSearch())

    try:
        config = types.GenerateContentConfig(
            system_instruction=PHASE2_SYSTEM_PROMPT,
            tools=[search_tool],
            response_mime_type="application/json",
            response_schema=EvaluationResult,
            temperature=0.0,
        )
        response = runner.generate(prompt, config, allow_rpm_retry=True)
        return EvaluationResult.model_validate_json(_extract_json_object(response.text))
    except Exception as primary_exc:
        if _is_rate_limit_error(primary_exc):
            logger.info(
                "Phase 2 Google Search grounding hit 429; "
                "running Phase 2 directly on '%s' with market_prices.json + Aukro references...",
                runner.active_model,
            )
            no_search_config = types.GenerateContentConfig(
                system_instruction=PHASE2_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=EvaluationResult,
                temperature=0.0,
            )
            response = runner.generate(prompt, no_search_config)
            return EvaluationResult.model_validate_json(_extract_json_object(response.text))

        logger.warning(
            "Phase 2 schema + Google Search failed (%s); retrying WITH Google Search via JSON prompt...",
            primary_exc,
        )
        schema_json = json.dumps(EvaluationResult.model_json_schema(), ensure_ascii=False)
        grounded_json_prompt = (
            f"{prompt}\n\n"
            "Vrať POUZE čistý JSON objekt (bez dalšího textu okolo), který přesně odpovídá tomuto JSON schématu:\n"
            f"{schema_json}"
        )
        grounded_config = types.GenerateContentConfig(
            system_instruction=PHASE2_SYSTEM_PROMPT,
            tools=[search_tool],
            temperature=0.0,
        )
        response = runner.generate(grounded_json_prompt, grounded_config)
        return EvaluationResult.model_validate_json(_extract_json_object(response.text))


def evaluate_listings(
    listings: list[Listing],
    market_context: str = "",
    market_context_provider: Callable[[], str] | None = None,
    api_key: str | None = None,
    phase1_models: list[str] | None = None,
    phase2_models: list[str] | None = None,
    phase1_batch_size: int = 25,
    phase2_batch_size: int = 10,
    max_finalists: int | None = 12,
    skip_phase1_ids: set[str] | None = None,
    errors_out: list[str] | None = None,
) -> tuple[EvaluationResult, list[str]]:
    """
    Two-phase Gemini evaluation:
      - Phase 1 (NO Google Search): fast triage in batches of 25 on `gemini-helium`
        grounded with `market_prices.json` + Aukro ended auctions.
      - Phase 2 (WITH Google Search grounding): deep valuation in batches of 10 on
        `gemini-4-neon` (with 4-tier cascade & self-learning `discovered_prices`).
      - `skip_phase1_ids`: active deals undergoing market-price re-check go straight to Phase 2.
    Returns `(EvaluationResult, successfully_evaluated_ids)`.
    """
    if not listings:
        return EvaluationResult(), []

    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")

    p1_chain = phase1_models or _parse_model_list("GEMINI_PHASE1_MODELS", DEFAULT_PHASE1_MODELS)
    p2_chain = phase2_models or _parse_model_list("GEMINI_PHASE2_MODELS", DEFAULT_PHASE2_MODELS)
    skip_p1 = skip_phase1_ids or set()

    client = genai.Client(api_key=resolved_api_key)
    p1_runner = _ModelChainRunner(client=client, models=p1_chain)
    p2_runner = _ModelChainRunner(client=client, models=p2_chain)

    listings_by_id = {item.id: item for item in listings}

    resolved_context = market_context
    if not resolved_context and market_context_provider is not None:
        resolved_context = market_context_provider()

    direct_p2_listings = [item for item in listings if item.id in skip_p1]
    p1_input_listings = [item for item in listings if item.id not in skip_p1]

    phase1_candidates: dict[str, Phase1Candidate] = {}
    evaluated_ids: list[str] = []

    # --- PHASE 1: Fast batch triage ---
    batches = list(_chunked(p1_input_listings, phase1_batch_size))
    for batch_idx, batch in enumerate(batches, start=1):
        logger.info(
            "Phase 1 (fast triage): batch %d/%d (%d listings) on %s...",
            batch_idx,
            len(batches),
            len(batch),
            p1_runner.active_model,
        )
        try:
            p1_res = _run_phase1_batch(p1_runner, batch, market_context=resolved_context)
        except Exception as exc:
            logger.error("Phase 1 failed for batch %d/%d: %s", batch_idx, len(batches), exc)
            if errors_out is not None:
                errors_out.append(f"Gemini Fáze 1 selhala (dávka {batch_idx}/{len(batches)}): {str(exc)[:220]}")
            continue

        evaluated_ids.extend(item.id for item in batch)
        for cand in p1_res.candidates:
            if cand.id in listings_by_id:
                existing = phase1_candidates.get(cand.id)
                if existing is None or cand.priority_score > existing.priority_score:
                    phase1_candidates[cand.id] = cand

        if batch_idx < len(batches):
            time.sleep(1.0)

    sorted_cands = sorted(
        phase1_candidates.values(),
        key=lambda c: (
            c.priority_score,
            1 if listings_by_id[c.id].previous_price_czk is not None else 0,
        ),
        reverse=True,
    )
    if max_finalists is not None:
        sorted_cands = sorted_cands[:max_finalists]

    finalist_listings: list[Listing] = list(direct_p2_listings)
    seen_fin_ids = {item.id for item in finalist_listings}
    for cand in sorted_cands:
        if cand.id not in seen_fin_ids:
            finalist_listings.append(listings_by_id[cand.id])
            seen_fin_ids.add(cand.id)

    if not finalist_listings:
        logger.info("Phase 1 selected 0 finalists — skipping Phase 2.")
        return EvaluationResult(), evaluated_ids

    logger.info(
        "Phase 2 (deep valuation): evaluating %d finalist(s) in batches of %d on %s...",
        len(finalist_listings),
        phase2_batch_size,
        p2_runner.active_model,
    )

    combined = EvaluationResult()
    failed_finalist_ids: set[str] = set()

    p2_batches = list(_chunked(finalist_listings, phase2_batch_size))
    for p2_idx, p2_batch in enumerate(p2_batches, start=1):
        logger.info(
            "Phase 2: batch %d/%d (%d finalists) on %s...",
            p2_idx,
            len(p2_batches),
            len(p2_batch),
            p2_runner.active_model,
        )
        try:
            parsed = _run_phase2_batch(p2_runner, p2_batch, market_context=resolved_context)
        except Exception as exc:
            logger.error("Phase 2 failed for batch %d/%d: %s", p2_idx, len(p2_batches), exc)
            if errors_out is not None:
                errors_out.append(f"Gemini Fáze 2 selhala (dávka {p2_idx}/{len(p2_batches)}): {str(exc)[:220]}")
            failed_finalist_ids.update(item.id for item in p2_batch)
            continue

        for item in p2_batch:
            if item.id in skip_p1:
                evaluated_ids.append(item.id)

        for pc_deal in parsed.pc_deals:
            orig = listings_by_id.get(pc_deal.id)
            if not orig:
                logger.warning("Phase 2 returned unknown PC listing ID '%s', skipping.", pc_deal.id)
                continue
            pc_deal.url = orig.url
            pc_deal.source = orig.source
            pc_deal.previous_price_czk = orig.previous_price_czk
            pc_deal.current_price_czk = orig.price_czk
            pc_deal.deal_status = "price_drop" if orig.previous_price_czk is not None else orig.reeval_reason
            pc_deal.is_auction = orig.is_auction_only
            pc_deal.auction_end_iso = orig.ending_time if orig.is_auction_only else ""
            pc_deal.auction_bids = orig.bids_count if orig.is_auction_only else 0
            if not orig.is_auction_only:
                pc_deal.max_bid_czk = None
            if not pc_deal.location:
                pc_deal.location = orig.location or "Neuvedena"
            combined.pc_deals.append(pc_deal)

        for comp_deal in parsed.component_deals:
            orig = listings_by_id.get(comp_deal.id)
            if not orig:
                logger.warning("Phase 2 returned unknown component listing ID '%s', skipping.", comp_deal.id)
                continue
            comp_deal.url = orig.url
            comp_deal.source = orig.source
            comp_deal.previous_price_czk = orig.previous_price_czk
            comp_deal.current_price_czk = orig.price_czk
            comp_deal.deal_status = "price_drop" if orig.previous_price_czk is not None else orig.reeval_reason
            comp_deal.is_auction = orig.is_auction_only
            comp_deal.auction_end_iso = orig.ending_time if orig.is_auction_only else ""
            comp_deal.auction_bids = orig.bids_count if orig.is_auction_only else 0
            if not orig.is_auction_only:
                comp_deal.max_bid_czk = None
            if not comp_deal.location:
                comp_deal.location = orig.location or "Neuvedena"
            if not comp_deal.component_type and orig.component_type:
                comp_deal.component_type = COMPONENT_LABELS_CZ.get(orig.component_type, orig.component_type)
            combined.component_deals.append(comp_deal)

        combined.discovered_prices.extend(parsed.discovered_prices)

        if p2_idx < len(p2_batches):
            time.sleep(1.5)

    final_evaluated_ids = [item_id for item_id in evaluated_ids if item_id not in failed_finalist_ids]
    return combined, final_evaluated_ids
