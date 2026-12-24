from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests

from scrapers import (
    DEFAULT_HEADERS,
    Listing,
    is_newly_priced_listing,
    is_significant_price_drop,
)
from scrapers.classifier import classify_component_title
from scrapers.filters import get_junk_reason, matches_target_hardware

logger = logging.getLogger(__name__)

SBAZAR_BASE_URL = "https://www.sbazar.cz"
SBAZAR_SEARCH_API = f"{SBAZAR_BASE_URL}/api/v1/items/search"
SBAZAR_DETAIL_API = f"{SBAZAR_BASE_URL}/api/v1/items/{{item_id}}"

# Verified live Seznam Sbazar PC & hardware categories:
#   32  -> 32-pocitace (parent category covering 68, 57, 144, plus 143-notebooky / 60-software which we filter out)
#   68  -> 68-pc-sestavy (PC sestavy — also occasionally GPUs/CPUs)
#   57  -> 57-pc-prislusenstvi (PC příslušenství — GPUs, RAM, monitors, parts)
#   144 -> 144-ostatni (Počítače > Ostatní — CPUs, SSDs, RAM, motherboards)
SBAZAR_COMPUTERS_PARENT_CATEGORY = 32
SBAZAR_PC_CATEGORY = 68
SBAZAR_ALL_HARDWARE_CATEGORIES: tuple[int, ...] = (68, 57, 144)

# Only super-broad phrases where laptops (cat 143) saturate limit=60 inside parent cat 32
# need separate per-subcategory queries; all targeted hardware phrases query parent cat 32 once.
SBAZAR_BROAD_PER_CAT_PHRASES: frozenset[str] = frozenset({"DDR5", "NVMe"})

# Focused, high-signal query set across Sbazar hardware categories
SBAZAR_SEARCH_PHRASES: list[str] = [
    "DDR5",
    "AM5",
    "7800X3D",
    "9800X3D",
    "7900X",
    "7950X",
    "9900X",
    "9950X",
    "Core Ultra",
    "RTX 4060",
    "RTX 4070",
    "RTX 4080",
    "RTX 4090",
    "RTX 5060",
    "RTX 5070",
    "RTX 5080",
    "RTX 5090",
    "RX 7900",
    "RX 9070",
    "NVMe",
    "B650",
    "B850",
    "X870",
    "Z890",
]

_PC_TITLE_RE = re.compile(
    r"(?:hern[íi]\s+pc|stoln[íi]\s+pc|pc\s+sestav|po[čc][íi]ta[čc]|workstation|polosestav|\bkombo\b|\bbundle\b|bez\s+gpu)",
    re.IGNORECASE,
)
_GPU_HINT_RE = re.compile(r"(?:\brtx\b|\brx\s*\d{4}\b|radeon|geforce|grafick[áa])", re.IGNORECASE)
_CPU_HINT_RE = re.compile(r"(?:\bryzen\b|(?:core|intel)\s+ultra|\bultra\s*[579]\b|procesor|\bcpu\b|\b(?:7500f|7600x?|7700x?|7800x3d|7900x?3?d?|7950x3?d?|9600x|9700x|9800x3d|9900x|9950x3?d?|245k|265k|285k)\b)", re.IGNORECASE)
_RAM_HINT_RE = re.compile(r"(?:\bddr5\b|opera[čc]n[íi]\s+pam[ěe][ťt]|\bram\b)", re.IGNORECASE)
_SSD_HINT_RE = re.compile(r"(?:\bnvme\b|\bm\.?2\b|\bssd\b)", re.IGNORECASE)
_MB_HINT_RE = re.compile(r"(?:z[áa]kladn[íi]\s+desk|\b(?:b650e?|b850|x670e?|x870e?|b860|z890)\b|motherboard)", re.IGNORECASE)


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    session.headers["Accept"] = "application/json, text/plain, */*"
    return session


def _format_location(locality: dict[str, Any] | None) -> str:
    if not isinstance(locality, dict):
        return ""
    city = (locality.get("quarter") or locality.get("municipality") or "").strip()
    district = (locality.get("district") or "").strip()
    region = (locality.get("region") or "").strip()
    parts: list[str] = []
    if city:
        parts.append(city)
    if district and district.lower() != city.lower():
        parts.append(district)
    elif region and region.lower() != city.lower():
        parts.append(region)
    return ", ".join(parts)


def _infer_kind_and_component(title: str, category_id: int) -> tuple[str, str]:
    """
    Sbazar mixes whole PCs and standalone components across categories 68, 57, and 144.
    Infer whether a listing is a whole/partial PC (`kind="pc"`) or a standalone
    component (`kind="component"`, `component_type="gpu"|"cpu"|"ram"|"ssd"|"motherboard"`).
    """
    if _PC_TITLE_RE.search(title):
        return "pc", ""

    # Count distinct component families mentioned in title FIRST:
    # >= 2 families (e.g. Intel Ultra 7 + 16GB DDR5 + RTX5060) is ALWAYS a PC / combo, never standalone RAM!
    families: list[str] = []
    if _GPU_HINT_RE.search(title):
        families.append("gpu")
    if _CPU_HINT_RE.search(title):
        families.append("cpu")
    if _RAM_HINT_RE.search(title):
        families.append("ram")
    if _SSD_HINT_RE.search(title):
        families.append("ssd")
    if _MB_HINT_RE.search(title):
        families.append("motherboard")

    if len(families) >= 2:
        return "pc", ""

    # Single-family or monitor title: let our precision-first standalone classifier recognize it
    cls = classify_component_title(title)
    if cls is not None:
        return "component", cls.category

    if len(families) == 1:
        return "component", families[0]
    if category_id == SBAZAR_PC_CATEGORY:
        return "pc", ""
    return "component", ""


def _parse_sbazar_price(item: dict[str, Any]) -> tuple[str, int | None]:
    if item.get("price_by_agreement"):
        return "Dohodou", None
    raw_val = item.get("price")
    if raw_val is None:
        return "Dohodou", None
    try:
        val = int(round(float(raw_val)))
    except (TypeError, ValueError):
        return str(raw_val), None
    if val <= 0:
        return "Zdarma / Dohodou", None
    return f"{val:,} Kč".replace(",", " "), val


def _parse_retry_after(resp: requests.Response, default_wait: float, cap_seconds: float = 30.0) -> float:
    raw = (resp.headers.get("Retry-After") or "").strip() if hasattr(resp, "headers") and resp.headers else ""
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return min(val, cap_seconds)
        except ValueError:
            pass
    return min(default_wait, cap_seconds)


def is_sbazar_listing_alive(session: requests.Session, listing_id: str) -> bool | None:
    """
    Verify whether a Sbazar listing (`sbazar:<id>`) is still active via public detail API.
    Returns:
      - False ONLY when definitely deleted/inactive (HTTP 404/410, API status_code 404/410,
        or valid `result` dict with inactive status / deactivation_reason).
      - True when valid `result` dict confirms active status.
      - None on ANY transient/rate-limit/error response (HTTP 403/429/5xx, network error,
        invalid JSON, missing/non-dict `result`, or non-200 API `status_code`), so callers
        NEVER falsely prune active deals during temporary rate-limiting.
    """
    raw_id = listing_id.split(":", 1)[1] if ":" in listing_id else listing_id
    url = SBAZAR_DETAIL_API.format(item_id=raw_id)

    resp: requests.Response | None = None
    for attempt in range(3):
        try:
            resp = session.get(url, timeout=15)
        except requests.RequestException as exc:
            logger.debug("Sbazar liveness check error for %s: %s", listing_id, exc)
            return None

        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            wait_s = _parse_retry_after(resp, default_wait=4.0 * (attempt + 1), cap_seconds=20.0)
            logger.debug("Sbazar liveness HTTP %d for %s; retrying in %.1fs...", resp.status_code, listing_id, wait_s)
            time.sleep(wait_s)
            continue
        break

    if resp is None:
        return None
    if resp.status_code in (404, 410):
        return False
    if resp.status_code != 200:
        return None

    try:
        data = resp.json()
    except ValueError:
        return None

    if not isinstance(data, dict):
        return None

    api_status = data.get("status_code")
    if api_status in (404, 410):
        return False
    if api_status is not None and api_status != 200:
        return None

    result = data.get("result")
    if not isinstance(result, dict):
        # Missing/non-dict "result" on HTTP 200 (e.g. rate-limit or maintenance envelope) is NOT proof of deletion!
        return None

    if not result.get("id") and not result.get("status") and not result.get("deactivation_reason"):
        return None

    status = str(result.get("status") or "").lower()
    if status and status != "active":
        return False
    if result.get("deactivation_reason"):
        return False
    return True


def _enrich_sbazar_detail(session: requests.Session, listing: Listing) -> None:
    raw_id = listing.id.split(":", 1)[1] if ":" in listing.id else listing.id
    url = SBAZAR_DETAIL_API.format(item_id=raw_id)
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code == 429:
            wait_s = _parse_retry_after(resp, default_wait=4.0, cap_seconds=15.0)
            time.sleep(wait_s)
            resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug("Sbazar detail fetch failed for %s: %s", listing.id, exc)
        return

    res = data.get("result")
    if not isinstance(res, dict):
        return

    desc = (res.get("description") or "").strip()
    if desc:
        listing.description = desc

    # Refresh latest price/location if missing (useful for direct re-checks)
    price_raw, price_czk = _parse_sbazar_price(res)
    if price_czk is not None or not listing.price_raw:
        listing.price_raw = price_raw
        listing.price_czk = price_czk

    if not listing.location:
        listing.location = _format_location(res.get("locality"))

    user = res.get("user") or {}
    if isinstance(user, dict):
        svc = user.get("user_service") or {}
        if isinstance(svc, dict):
            shop_name = (svc.get("shop_name") or "").strip()
            if shop_name:
                listing.seller = shop_name

    orig_price = res.get("price_original")
    if orig_price and listing.price_czk and int(orig_price) > listing.price_czk:
        listing.attributes["Původní cena na Sbazaru"] = f"{int(orig_price):,} Kč".replace(",", " ")
    if res.get("is_reserved"):
        listing.attributes["Stav"] = "Rezervováno"


def enrich_sbazar_details(
    listings: list[Listing],
    delay_seconds: float = 0.25,
    max_workers: int = 2,
) -> None:
    """Fetch full descriptions and seller metadata for Sbazar listings concurrently."""
    sbazar_items = [item for item in listings if item.source == "Sbazar"]
    if not sbazar_items:
        return

    total = len(sbazar_items)
    done = 0
    lock = threading.Lock()

    def _worker(item: Listing) -> None:
        nonlocal done
        sess = _create_session()
        try:
            _enrich_sbazar_detail(sess, item)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
        finally:
            sess.close()
            with lock:
                done += 1
                if done % 50 == 0 or done == total:
                    logger.info("Sbazar details fetched: %d/%d", done, total)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker, item) for item in sbazar_items]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                logger.debug("Sbazar detail worker error: %s", exc)


def _fetch_sbazar_search_page(
    session: requests.Session,
    params: dict[str, Any],
    max_retries: int = 2,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Fetch one Sbazar search page with polite backoff retry on HTTP 429 / 5xx.
    Returns `(json_data, fatal_block_error)`.
    """
    backoff_waits = (6.0, 15.0)
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(SBAZAR_SEARCH_API, params=params, timeout=15)
        except requests.RequestException as exc:
            if attempt < max_retries:
                time.sleep(backoff_waits[min(attempt, len(backoff_waits) - 1)])
                continue
            logger.warning(
                "Sbazar search network error (cat=%s, phrase=%s): %s",
                params.get("category_id"),
                params.get("phrase") or "<FEED>",
                exc,
            )
            return None, None

        if resp.status_code == 403:
            return None, "Sbazar API vrátilo HTTP 403 (omezení přístupu)."

        if resp.status_code in (429, 500, 502, 503, 504):
            if attempt < max_retries:
                wait_s = _parse_retry_after(
                    resp,
                    default_wait=backoff_waits[min(attempt, len(backoff_waits) - 1)],
                    cap_seconds=30.0,
                )
                logger.warning(
                    "Sbazar search HTTP %d (cat=%s, phrase=%s); backing off %.1fs (attempt %d/%d)...",
                    resp.status_code,
                    params.get("category_id"),
                    params.get("phrase") or "<FEED>",
                    wait_s,
                    attempt + 1,
                    max_retries + 1,
                )
                time.sleep(wait_s)
                continue
            if resp.status_code == 429:
                return None, "Sbazar API vrátilo HTTP 429 i po opakování (rate limit)."
            logger.warning(
                "Sbazar search HTTP %d persisted (cat=%s, phrase=%s).",
                resp.status_code,
                params.get("category_id"),
                params.get("phrase") or "<FEED>",
            )
            return None, None

        try:
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning(
                "Sbazar search failed (cat=%s, phrase=%s): %s",
                params.get("category_id"),
                params.get("phrase") or "<FEED>",
                exc,
            )
            return None, None

        if isinstance(data, dict):
            return data, None
        return None, None

    return None, None


def _build_sbazar_query_plan(fast_mode: bool = False) -> list[tuple[int, str | None, int]]:
    """
    Build a low-traffic, full-coverage Sbazar query plan:
      - Full mode (~41 requests): chronological feeds + targeted phrases + monitor phrases
      - Fast mode (3 requests, ~1.5s): newest 60 listings in each of the 3 hardware categories
        (68 PC, 57 Components, 144 Other HW) — catches 100% of newly posted listings!
    """
    if fast_mode:
        return [(cat_id, None, 0) for cat_id in SBAZAR_ALL_HARDWARE_CATEGORIES]

    plan: list[tuple[int, str | None, int]] = []
    for cat_id in SBAZAR_ALL_HARDWARE_CATEGORIES:
        offsets = (0, 60, 120, 180) if cat_id == SBAZAR_PC_CATEGORY else (0, 60, 120)
        for off in offsets:
            plan.append((cat_id, None, off))

    for phrase in SBAZAR_SEARCH_PHRASES:
        if phrase in SBAZAR_BROAD_PER_CAT_PHRASES:
            for cat_id in SBAZAR_ALL_HARDWARE_CATEGORIES:
                plan.append((cat_id, phrase, 0))
        else:
            plan.append((SBAZAR_COMPUTERS_PARENT_CATEGORY, phrase, 0))

    # Passive reference-only monitor phrases in cat 57 (recorded to velocity DB only, never sent to AI)
    for mon_phrase in ("OLED monitor", "QHD monitor", "4K monitor"):
        plan.append((57, mon_phrase, 0))

    return plan


def scrape_sbazar_listings(
    include_pcs: bool = True,
    include_components: bool = True,
    seen_map: dict[str, dict] | None = None,
    force_reeval_ids: set[str] | None = None,
    delay_seconds: float = 0.45,
    max_new_details: int | None = None,
    fetch_details: bool = True,
    observed_components_out: dict[str, dict] | None = None,
    errors_out: list[str] | None = None,
    fast_mode: bool = False,
) -> list[Listing]:
    """
    Scrape sbazar.cz via its public JSON REST API (`/api/v1/items/search` + `/api/v1/items/{id}`)
    across PC & hardware categories (68, 57, 144 — via parent 32 for targeted phrases) without price filters.
    Records live standalone components in `observed_components_out` for velocity tracking.
    """
    seen_map = seen_map or {}
    force_reeval = force_reeval_ids or set()
    session = _create_session()
    discovered: dict[str, Listing] = {}
    skipped_ids: set[str] = set()
    blocked_err: str | None = None

    requests_plan = _build_sbazar_query_plan(fast_mode=fast_mode)

    try:
        for cat_id, phrase, offset in requests_plan:
            params: dict[str, Any] = {
                "category_id": cat_id,
                "limit": 60,
                "offset": offset,
            }
            if phrase:
                params["phrase"] = phrase

            data, fatal_err = _fetch_sbazar_search_page(session, params)
            if fatal_err:
                blocked_err = fatal_err
                logger.warning("%s Aborting remaining Sbazar queries for this run.", blocked_err)
                break
            if data is None:
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                continue

            results = data.get("results")
            if not isinstance(results, list):
                continue

            for item in results:
                if not isinstance(item, dict):
                    continue
                if item.get("is_reserved"):
                    continue  # Skip reserved items without marking seen so we catch them if unreserved

                raw_id = item.get("id")
                if not raw_id:
                    continue
                listing_id = f"sbazar:{raw_id}"

                title = (item.get("name") or "").strip()
                if not title:
                    continue

                item_cat_id = int((item.get("category") or {}).get("id") or cat_id)
                # Parent cat 32 (`32-pocitace`) also contains notebooks (143) & software (60) — skip them cleanly
                if item_cat_id not in SBAZAR_ALL_HARDWARE_CATEGORIES:
                    continue

                kind, comp_type = _infer_kind_and_component(title, item_cat_id)

                if kind == "pc" and not include_pcs:
                    continue
                if kind == "component" and not include_components:
                    continue

                # Filter noisy unfiltered fresh category feeds locally; keyword searches may match inside description
                if phrase is None and comp_type != "monitor" and not matches_target_hardware(kind, comp_type, title):
                    continue

                price_raw, price_czk = _parse_sbazar_price(item)
                seo_name = (item.get("seo_name") or str(raw_id)).strip()
                url = f"{SBAZAR_BASE_URL}/inzerat/{seo_name}"

                # Record live standalone component/monitor for passive velocity tracking (even if already seen)
                if (
                    observed_components_out is not None
                    and kind == "component"
                    and price_czk is not None
                    and listing_id not in observed_components_out
                ):
                    observed_components_out[listing_id] = {
                        "id": listing_id,
                        "source": "Sbazar",
                        "url": url,
                        "title": title,
                        "price_czk": price_czk,
                        "component_type": comp_type,
                        "location": _format_location(item.get("locality")),
                        "description": str(item.get("description") or item.get("text") or "")[:300],
                    }

                # Standalone monitors are reference-DB only — never evaluate or alert as standalone component deals
                if kind == "component" and comp_type == "monitor":
                    continue

                if listing_id in discovered or listing_id in skipped_ids:
                    continue

                previous_price_czk: int | None = None
                reeval_reason = "new"
                price_drop_log: tuple[int | None, int | None] | None = None
                gained_price_log: int | None = None
                if listing_id in seen_map:
                    entry = seen_map[listing_id]
                    old_price = entry.get("price")
                    was_emailed = bool(entry.get("emailed", False))
                    outcome = str(entry.get("outcome") or "")
                    if outcome != "junk" and is_significant_price_drop(kind, old_price, price_czk, was_emailed=was_emailed):
                        previous_price_czk = old_price
                        reeval_reason = "price_drop"
                        price_drop_log = (old_price, price_czk)
                    elif is_newly_priced_listing(old_price, price_czk, outcome=outcome, was_emailed=was_emailed):
                        reeval_reason = "new"
                        gained_price_log = price_czk
                    elif listing_id in force_reeval:
                        reeval_reason = "market_update"
                    else:
                        continue

                location = _format_location(item.get("locality"))
                date_posted = str(item.get("create_date") or item.get("sorting_date") or "")[:10]

                listing = Listing(
                    id=listing_id,
                    source="Sbazar",
                    kind=kind,
                    component_type=comp_type,
                    title=title,
                    price_raw=price_raw,
                    price_czk=price_czk,
                    previous_price_czk=previous_price_czk,
                    reeval_reason=reeval_reason,
                    location=location,
                    url=url,
                    date_posted=date_posted,
                    description="",
                )

                if get_junk_reason(listing, check_description=False):
                    skipped_ids.add(listing_id)
                    continue

                if price_drop_log is not None:
                    logger.info(
                        "Sbazar price drop detected for %s: %s Kč -> %s Kč",
                        listing_id,
                        price_drop_log[0],
                        price_drop_log[1],
                    )
                elif gained_price_log is not None:
                    logger.info("Sbazar listing %s gained numeric price (%s Kč) — re-evaluating.", listing_id, gained_price_log)

                discovered[listing_id] = listing

            if delay_seconds > 0:
                time.sleep(delay_seconds)
    finally:
        session.close()

    if blocked_err and errors_out is not None:
        errors_out.append(blocked_err)

    new_listings = list(discovered.values())
    if max_new_details is not None:
        new_listings = new_listings[:max_new_details]

    if fetch_details and new_listings:
        logger.info("Sbazar: found %d candidate listings, fetching full descriptions...", len(new_listings))
        enrich_sbazar_details(new_listings, delay_seconds=0.25)
    else:
        logger.info("Sbazar: found %d candidate listings.", len(new_listings))

    return new_listings
