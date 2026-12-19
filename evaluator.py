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
# Phase 1: fast modern triage in batches of 25 grounded with live Aukro sold-price references
DEFAULT_PHASE1_MODELS: list[str] = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# Phase 2: flagship gemini-4-neon (with Google Search grounding) ONLY for top finalists,
# with automatic fallback to Free-tier models if credit/quota runs out.
DEFAULT_PHASE2_MODELS: list[str] = [
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

PHASE1_SYSTEM_PROMPT = """Jsi rychlý předvýběrový filtr pro český bazarový trh s PC hardwarem (pc.bazos.cz, aukro.cz) v prosinci 2026.
Tvým úkolem v této 1. fázi (BEZ vyhledávání na webu) je z předložené dávky inzerátů vybrat všechny nadějné, výhodné kandidáty pro detailní ocenění v 2. fázi.
Při odhadu výhodnosti se aktivně řiď přiloženým přehledem reálně ukončených aukcí s příhozy z Aukro.cz, abys nevyřadil dobrý deal kvůli starším cenám.

OKAMŽITĚ VYŘAĎ:
- jasně předražené nebo běžné nudné nabídky bez výhody,
- komerční překupníky / eshopy / stavitele s marží (`is_company=true`, šablonové texty, "@instagram", desítky stejných sestav),
- nefunkční, poškozené, netestované věci, PC na díly, prázdné krabice, příslušenství, samostatné chladiče,
- DDR4 sestavy a slabé/staré komponenty mimo cílovku,
- běžné sestavy s Intel 13./14. gen (pusť jen pokud jde o opravdu silný cenový snipe),
- inzeráty s cenou "Dohodou" / "Nabídněte" / "Zdarma", pokud v textu popisu není uvedena konkrétní reálná částka.

PUSŤ DÁL DO FÁZE 2 (finalisté):
- Celé PC sestavy (AM5 Ryzen 7000/9000 hlavně X3D/Ryzen 9 nebo Intel Core Ultra, min. 32 GB DDR5, silné GPU RTX 4070S–5090 / RX 7900 XT/XTX / RX 9070/XT), kde se zdá být reálná úspora/zisk alespoň ~2 500–3 000+ Kč (bez horního cenového stropu — i drahé sestavy 80–120 tis. Kč s 64–96 GB DDR5 nebo 4–8 TB NVMe).
- Samostatné komponenty (cílové GPU, AM5/Core Ultra CPU, 32–96 GB DDR5 RAM, 2–8 TB NVMe SSD, AM5/LGA1851 desky), které vypadají alespoň ~8–10 % pod běžnou českou bazarovou cenou.
- Zvláštní pozornost věnuj zlevněným inzerátům (mají vyplněné `price_drop_info`).

Pokud žádný inzerát v dávce nevypadá výhodně, vrať `candidates: []`.
"""

PHASE2_SYSTEM_PROMPT = """Jsi expert na český bazarový trh s PC hardwarem (pc.bazos.cz, aukro.cz, Alza.cz, Heureka.cz) v prosinci 2026.
Toto je 2. FÁZE (FINÁLNÍ OCENĚNÍ). Dostáváš pouze předvybrané finalisty z 1. fáze.

POVINNÉ ZÁSADY OCEŇOVÁNÍ (STŘÍZLIVÁ REÁLNÁ PRODEJNÍ CENA V ČR):
1. OVĚŘUJ AKTUÁLNÍ ČESKÉ CENY: Využij přiložený přehled reálně ukončených aukcí s příhozy z Aukro.cz i Google Search grounding (pokud je aktivní), abys vycházel z aktuálních českých cen v prosinci 2026.
2. POČÍTEJ STŘÍZLIVOU REÁLNOU PRODEJNÍ CENU:
   - Urči cenu, za kterou se komponenta na českém Bazoši/Aukru OPRAVDU prodá do 1–2 týdnů (NE přestřelené nabídkové ceny, které měsíce leží bez kupce).
   - U drahých nadstandardních položek (64–96 GB DDR5, 4–8 TB NVMe SSD, high-end X870/Z890 desky, custom vodníky) zohledni NIŽŠÍ LIKVIDITU a chybějící odpočet DPH na bazaru.
   - Zohledni záruku/fakturu (bez záruky a dokladu počítej nižší prodejní hodnotu).
3. ČTI CELÝ POPIS A SLEVY:
   - Pokud je v hlavičce cena "Zdarma" / "Dohodou" / "V textu", vyčti reálnou požadovanou cenu z textu popisu. Pokud chybí, vyřaď.
   - Pokud má inzerát `price_drop_info`, zohledni novou zlevněnou cenu.
4. PRAHOVÉ PODMÍNKY PRO FINÁLNÍ VÝBĚR (ŽÁDNÝ HORNÍ CENOVÝ STROP):
   - **Celé PC sestavy (`pc_deals`)**: Pusť sestavu, kde je součet střízlivých reálných prodejních cen komponent alespoň o **~3 000 Kč a více** vyšší než reálná cena inzerátu (nebo nabízí výjimečný poměr cena/výkon včetně přebytků k rozprodeji).
   - **Dílčí komponenty (`component_deals`)**: Pusť komponentu, která je alespoň **~10 % a více pod střízlivou reálnou bazarovou cenou** v ČR.
   - Stále vyřaď průměrné/předražené nabídky a překupníky, ale všechny reálně výhodné koupě pusť do výsledku.

VÝSTUP:
Vrať POUZE validní JSON odpovídající schématu `EvaluationResult` (pole `pc_deals` a `component_deals`). U každého vybraného inzerátu uveď přesné `id` ze vstupního JSONu.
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


class EvaluationResult(BaseModel):
    pc_deals: list[PCDeal] = Field(default_factory=list)
    component_deals: list[ComponentDeal] = Field(default_factory=list)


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

                # If this is a short-term RPM limit (not RPD/zero) and retry is allowed, retry once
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

                # Advance to next model in chain if available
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
        "Proveď rychlý předvýběr následujících inzerátů (1. fáze s referenčními cenami z Aukra) "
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


def _run_phase2_finalists(
    runner: _ModelChainRunner,
    finalists: list[Listing],
    market_context: str = "",
) -> EvaluationResult:
    serialized = [_serialize_listing(item, max_desc_chars=2400) for item in finalists]
    context_block = f"{market_context}\n\n" if market_context else ""
    prompt = (
        f"{context_block}"
        "Proveď detailní 2. fázi ocenění těchto předvybraných finalistů. "
        "Ověř aktuální české reálné prodejní ceny (podle přiložených aukcí z Aukra a případně Google Search) "
        "a vrať nabídky splňující prahy zisku/slevy (PC >= 3 000 Kč, komponenty >= 10 %):\n\n"
        + json.dumps(serialized, ensure_ascii=False, indent=2)
    )
    search_tool = types.Tool(google_search=types.GoogleSearch())

    # 1) Try with Google Search grounding + structured JSON on flagship model (gemini-4-neon)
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
                "running Phase 2 directly on '%s' with Aukro sold-price references...",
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

        # Some model/tool combinations reject response_schema + google_search together:
        # retry WITH google_search using explicit JSON schema in prompt.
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
    max_finalists: int = 8,
) -> tuple[EvaluationResult, list[str]]:
    """
    Two-phase Gemini evaluation optimized for Free tier:
      - Phase 1 (NO Google Search): fast triage in batches of 25 on Flash Lite (500 RPD).
      - Phase 2 (deep valuation + Aukro sold prices + optional Search): top <=8 finalists
        on flagship chain `gemini-helium` -> `gemini-4-hydrogen` -> `gemini-3.8-flash` (60 RPD total).
    Returns `(EvaluationResult, successfully_evaluated_ids)`.
    """
    if not listings:
        return EvaluationResult(), []

    resolved_api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")

    p1_chain = phase1_models or _parse_model_list("GEMINI_PHASE1_MODELS", DEFAULT_PHASE1_MODELS)
    p2_chain = phase2_models or _parse_model_list("GEMINI_PHASE2_MODELS", DEFAULT_PHASE2_MODELS)

    client = genai.Client(api_key=resolved_api_key)
    p1_runner = _ModelChainRunner(client=client, models=p1_chain)
    p2_runner = _ModelChainRunner(client=client, models=p2_chain)

    listings_by_id = {item.id: item for item in listings}
    phase1_candidates: dict[str, Phase1Candidate] = {}
    phase1_evaluated_ids: list[str] = []

    # Fetch live Aukro realized-sales context BEFORE Phase 1 so both phases use real current CZ prices
    resolved_context = market_context
    if not resolved_context and market_context_provider is not None:
        resolved_context = market_context_provider()

    # --- PHASE 1: Fast batch triage grounded with Aukro sold prices ---
    batches = list(_chunked(listings, phase1_batch_size))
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
            continue

        phase1_evaluated_ids.extend(item.id for item in batch)
        for cand in p1_res.candidates:
            if cand.id in listings_by_id:
                existing = phase1_candidates.get(cand.id)
                if existing is None or cand.priority_score > existing.priority_score:
                    phase1_candidates[cand.id] = cand

        if batch_idx < len(batches):
            time.sleep(1.5)

    if not phase1_candidates:
        logger.info("Phase 1 selected 0 finalists — skipping Phase 2.")
        return EvaluationResult(), phase1_evaluated_ids

    sorted_cands = sorted(
        phase1_candidates.values(),
        key=lambda c: (
            c.priority_score,
            1 if listings_by_id[c.id].previous_price_czk is not None else 0,
        ),
        reverse=True,
    )[:max_finalists]

    finalist_listings = [listings_by_id[c.id] for c in sorted_cands]
    finalist_id_set = {item.id for item in finalist_listings}

    logger.info(
        "Phase 1 selected %d finalist(s) (capped to %d) for Phase 2 deep valuation.",
        len(phase1_candidates),
        len(finalist_listings),
    )

    # --- PHASE 2: Deep valuation on flagship chain ---
    logger.info(
        "Phase 2 (deep valuation): evaluating %d finalist(s) on %s...",
        len(finalist_listings),
        p2_runner.active_model,
    )
    try:
        parsed = _run_phase2_finalists(p2_runner, finalist_listings, market_context=resolved_context)
    except Exception as exc:
        logger.error("Phase 2 failed across all models: %s", exc)
        non_finalist_evaluated = [item_id for item_id in phase1_evaluated_ids if item_id not in finalist_id_set]
        return EvaluationResult(), non_finalist_evaluated

    combined = EvaluationResult()
    for pc_deal in parsed.pc_deals:
        orig = listings_by_id.get(pc_deal.id)
        if not orig:
            logger.warning("Phase 2 returned unknown PC listing ID '%s', skipping.", pc_deal.id)
            continue
        pc_deal.url = orig.url
        pc_deal.source = orig.source
        pc_deal.previous_price_czk = orig.previous_price_czk
        pc_deal.current_price_czk = orig.price_czk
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
        if not comp_deal.location:
            comp_deal.location = orig.location or "Neuvedena"
        if not comp_deal.component_type and orig.component_type:
            comp_deal.component_type = COMPONENT_LABELS_CZ.get(orig.component_type, orig.component_type)
        combined.component_deals.append(comp_deal)

    return combined, phase1_evaluated_ids
