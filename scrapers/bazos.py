from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

from scrapers import (
    COMPONENT_KEYWORDS,
    DEFAULT_HEADERS,
    PC_KEYWORDS,
    Listing,
    is_newly_priced_listing,
    is_significant_price_drop,
    parse_price_czk,
)
from scrapers.classifier import classify_component_title
from scrapers.filters import get_junk_reason, matches_target_hardware

logger = logging.getLogger(__name__)

BAZOS_BASE_URL = "https://pc.bazos.cz"
INZERAT_ID_RE = re.compile(r"/inzerat/(\d+)/")
DATE_RE = re.compile(r"\[([^\]]+)\]")

# Verified live Bazoš subcategories under pc.bazos.cz
BAZOS_COMPONENT_SUBCATEGORIES: dict[str, str] = {
    "gpu": "graficka",
    "cpu": "procesor",
    "ram": "pamet",
    "ssd": "hdd",
    "motherboard": "motherboard",
}

# Broad queries where TOP reseller ads often crowd page 1 -> crawl pages 1, 2, 3 (offsets 0, 20, 40)
_MULTI_PAGE_KEYWORDS: set[str] = {
    "ddr5",
    "am5",
    "nvme",
    "4060",
    "4070",
    "4080",
    "4090",
    "5060",
    "5070",
    "5080",
    "5090",
    "9070",
}


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def _extract_id(href: str) -> str | None:
    match = INZERAT_ID_RE.search(href)
    return match.group(1) if match else None


def _search_bazos_category(
    session: requests.Session,
    subcat: str,
    keywords: list[str],
    kind: str,
    component_type: str,
    seen_map: dict[str, dict],
    force_reeval_ids: set[str],
    discovered: dict[str, Listing],
    delay_seconds: float,
    observed_components_out: dict[str, dict] | None = None,
    fast_mode: bool = False,
) -> None:
    base_subcat_url = f"{BAZOS_BASE_URL}/{subcat}/"
    # In fast_mode (sniper runs every 20-30 min), browse ONLY the newest category feeds (kw=None)
    # since brand-new listings always land on pages 1-2; full runs 3x/day do the deep keyword crawl.
    queries: list[str | None] = [None] if fast_mode else ([None] + list(keywords))
    skipped_ids: set[str] = set()
    for kw in queries:
        if kw is None:
            if fast_mode:
                if subcat == "pc":
                    offsets: tuple[int, ...] = (0, 20, 40)  # 60 newest PCs (bypasses TOP resellers)
                elif subcat == "ostatni":
                    offsets = (0,)  # 20 newest in /ostatni/
                else:
                    offsets = (0, 20)  # 40 newest per component subcategory
            elif subcat == "pc":
                offsets = (0, 20, 40, 60, 80, 100)  # Pages 1-6 (120 newest PCs, bypasses TOP resellers)
            elif subcat == "ostatni":
                offsets = (0, 20, 40)  # Pages 1-3 (60 newest in /ostatni/ for misfiled HW)
            else:
                offsets = (0, 20, 40, 60)  # Pages 1-4 (80 newest per component category)
        elif subcat == "pc":
            offsets = (0, 20, 40, 60)  # Pages 1-4 (80 results per PC keyword)
        elif kw.lower() in _MULTI_PAGE_KEYWORDS:
            offsets = (0, 20, 40)  # Pages 1-3 for broad keywords
        else:
            offsets = (0,)

        for offset in offsets:
            if kw is None:
                url_to_fetch = f"{base_subcat_url}{offset}/" if offset > 0 else base_subcat_url
                params = None
            else:
                url_to_fetch = base_subcat_url
                params = {
                    "hledat": kw,
                    "rubriky": "pc",
                    "hlokalita": "",
                    "humkreis": "25",
                    "cenaod": "",  # Intentionally empty — no price filtering
                    "cenado": "",  # Intentionally empty — no price filtering
                    "Submit": "Hledat",
                    "order": "",  # Default: newest (TOP first, then fresh)
                    "crp": str(offset) if offset > 0 else "",
                    "kitx": "ano",
                }
            try:
                resp = session.get(url_to_fetch, params=params, timeout=20)
                resp.raise_for_status()
                resp.encoding = "utf-8"
            except requests.RequestException as exc:
                logger.warning("Bazoš /%s/ search failed for '%s' (offset=%d): %s", subcat, kw or "<FRESH_FEED>", offset, exc)
                break

            soup = BeautifulSoup(resp.text, "lxml")
            cards = soup.select("div.inzeraty.inzeratyflex")
            logger.debug("Bazoš /%s/ '%s' (offset=%d): %d cards found", subcat, kw or "<FRESH_FEED>", offset, len(cards))

            if not cards:
                break

            for card in cards:
                link_el = card.select_one("h2.nadpis a")
                if not link_el or not link_el.get("href"):
                    continue

                href = link_el["href"].strip()
                raw_id = _extract_id(href)
                if not raw_id:
                    continue

                listing_id = f"bazos:{raw_id}"
                if listing_id in discovered or listing_id in skipped_ids:
                    continue

                title = link_el.get_text(" ", strip=True)
                preview_el = card.select_one("div.popis")
                preview_desc = preview_el.get_text("\n", strip=True) if preview_el else ""

                eff_kind = kind
                eff_comp_type = component_type
                if subcat == "ostatni":
                    cls = classify_component_title(title)
                    if cls is not None:
                        if cls.category == "monitor":
                            # Monitors are passive reference-DB only (never sent as standalone deals to AI)
                            p_el = card.select_one("div.inzeratycena")
                            p_czk = parse_price_czk(p_el.get_text(" ", strip=True) if p_el else "")
                            if (
                                observed_components_out is not None
                                and p_czk is not None
                                and listing_id not in observed_components_out
                            ):
                                lok_el = card.select_one("div.inzeratylok")
                                loc_txt = lok_el.get_text(" ", strip=True) if lok_el else ""
                                observed_components_out[listing_id] = {
                                    "id": listing_id,
                                    "source": "Bazoš",
                                    "url": urljoin(BAZOS_BASE_URL, href),
                                    "title": title,
                                    "price_czk": p_czk,
                                    "component_type": "monitor",
                                    "location": loc_txt,
                                    "description": preview_desc[:300],
                                }
                            continue
                        eff_kind = "component"
                        eff_comp_type = cls.category
                    elif matches_target_hardware("pc", "", f"{title}\n{preview_desc}"):
                        eff_kind = "pc"
                        eff_comp_type = ""
                    else:
                        continue
                elif kw is None and not matches_target_hardware(eff_kind, eff_comp_type, f"{title}\n{preview_desc}"):
                    continue

                price_el = card.select_one("div.inzeratycena")
                price_raw = price_el.get_text(" ", strip=True) if price_el else ""
                price_czk = parse_price_czk(price_raw)
                url = urljoin(BAZOS_BASE_URL, href)

                # Record live standalone components for passive Bazoš velocity/sold-price tracking
                if (
                    observed_components_out is not None
                    and eff_kind == "component"
                    and price_czk is not None
                    and listing_id not in observed_components_out
                ):
                    lok_el = card.select_one("div.inzeratylok")
                    loc_txt = lok_el.get_text(" ", strip=True) if lok_el else ""
                    observed_components_out[listing_id] = {
                        "id": listing_id,
                        "source": "Bazoš",
                        "url": url,
                        "title": title,
                        "price_czk": price_czk,
                        "component_type": eff_comp_type,
                        "location": loc_txt,
                        "description": preview_desc[:300],
                    }

                previous_price_czk: int | None = None
                reeval_reason = "new"
                price_drop_log: tuple[int | None, int | None] | None = None
                gained_price_log: int | None = None
                if listing_id in seen_map:
                    entry = seen_map[listing_id]
                    old_price = entry.get("price")
                    was_emailed = bool(entry.get("emailed", False))
                    outcome = str(entry.get("outcome") or "")
                    if outcome != "junk" and is_significant_price_drop(eff_kind, old_price, price_czk, was_emailed=was_emailed):
                        previous_price_czk = old_price
                        reeval_reason = "price_drop"
                        price_drop_log = (old_price, price_czk)
                    elif is_newly_priced_listing(old_price, price_czk, outcome=outcome, was_emailed=was_emailed):
                        reeval_reason = "new"
                        gained_price_log = price_czk
                    elif listing_id in force_reeval_ids:
                        reeval_reason = "market_update"
                    else:
                        continue

                loc_el = card.select_one("div.inzeratylok")
                location = loc_el.get_text(", ", strip=True) if loc_el else ""

                meta_el = card.select_one("span.velikost10")
                date_posted = ""
                if meta_el:
                    m_date = DATE_RE.search(meta_el.get_text(" ", strip=True))
                    if m_date:
                        date_posted = m_date.group(1).strip()

                listing = Listing(
                    id=listing_id,
                    source="Bazoš",
                    kind=eff_kind,
                    component_type=eff_comp_type,
                    title=title,
                    price_raw=price_raw,
                    price_czk=price_czk,
                    previous_price_czk=previous_price_czk,
                    reeval_reason=reeval_reason,
                    location=location,
                    url=url,
                    date_posted=date_posted,
                    description=preview_desc,
                )

                # Fast pre-check on title BEFORE logging price drops or spending an HTTP request on detail page
                if get_junk_reason(listing, check_description=False):
                    skipped_ids.add(listing_id)
                    continue

                if price_drop_log is not None:
                    logger.info(
                        "Bazoš price drop detected for %s: %s Kč -> %s Kč",
                        listing_id,
                        price_drop_log[0],
                        price_drop_log[1],
                    )
                elif gained_price_log is not None:
                    logger.info("Bazoš listing %s gained numeric price (%s Kč) — re-evaluating.", listing_id, gained_price_log)

                discovered[listing_id] = listing

            # If fewer than 20 cards were returned on this page, there is no next page
            if len(cards) < 20:
                break

            if delay_seconds > 0:
                time.sleep(delay_seconds)


def scrape_bazos_listings(
    pc_keywords: list[str] | None = None,
    component_keywords: dict[str, list[str]] | None = None,
    include_pcs: bool = True,
    include_components: bool = True,
    seen_map: dict[str, dict] | None = None,
    force_reeval_ids: set[str] | None = None,
    delay_seconds: float = 0.25,
    max_new_details: int | None = None,
    fetch_details: bool = True,
    observed_components_out: dict[str, dict] | None = None,
    fast_mode: bool = False,
) -> list[Listing]:
    """
    Search pc.bazos.cz for whole desktop PCs (/pc/) and standalone components
    without any price filters, deduplicate by ID, re-include seen listings whose
    price dropped or whose market price shifted, and optionally fetch full detail pages.
    When `fast_mode=True`, browses ONLY the newest category feeds (~14 requests, ~4s)
    instead of running all ~150 keyword queries.
    """
    pc_keywords = pc_keywords if pc_keywords is not None else PC_KEYWORDS
    component_keywords = component_keywords if component_keywords is not None else COMPONENT_KEYWORDS
    seen_map = seen_map or {}
    force_reeval = force_reeval_ids or set()
    eff_delay = min(delay_seconds, 0.15) if fast_mode else delay_seconds
    session = _create_session()

    discovered: dict[str, Listing] = {}

    try:
        if include_pcs:
            _search_bazos_category(
                session=session,
                subcat="pc",
                keywords=pc_keywords,
                kind="pc",
                component_type="",
                seen_map=seen_map,
                force_reeval_ids=force_reeval,
                discovered=discovered,
                delay_seconds=eff_delay,
                fast_mode=fast_mode,
            )

        if include_components:
            for comp_type, subcat in BAZOS_COMPONENT_SUBCATEGORIES.items():
                kws = component_keywords.get(comp_type, [])
                if not kws:
                    continue
                _search_bazos_category(
                    session=session,
                    subcat=subcat,
                    keywords=kws,
                    kind="component",
                    component_type=comp_type,
                    seen_map=seen_map,
                    force_reeval_ids=force_reeval,
                    discovered=discovered,
                    delay_seconds=eff_delay,
                    observed_components_out=observed_components_out,
                    fast_mode=fast_mode,
                )

            # Also scan /ostatni/ to catch GPUs/CPUs/RAM/SSDs misfiled outside their main subcategory
            _search_bazos_category(
                session=session,
                subcat="ostatni",
                keywords=[],
                kind="component",
                component_type="",
                seen_map=seen_map,
                force_reeval_ids=force_reeval,
                discovered=discovered,
                delay_seconds=eff_delay,
                observed_components_out=observed_components_out,
                fast_mode=fast_mode,
            )
    finally:
        session.close()

    new_listings = list(discovered.values())
    if max_new_details is not None:
        new_listings = new_listings[:max_new_details]

    if fetch_details and new_listings:
        logger.info("Bazoš: found %d candidate listings, fetching full descriptions...", len(new_listings))
        enrich_bazos_details(new_listings, delay_seconds=0.15)
    else:
        logger.info("Bazoš: found %d candidate listings.", len(new_listings))

    return new_listings


_BAZOS_MONITOR_QUERIES: list[str | None] = [None, "OLED", "QHD", "240Hz", "4K", "34"]


def observe_bazos_monitors(
    observed_components_out: dict[str, dict],
    delay_seconds: float = 0.2,
) -> int:
    """
    Passive reference-only observer for `pc.bazos.cz/monitor/`:
    Collects cleanly classified monitors directly into `observed_components_out`
    for `price_history.json` (used solely to price monitors inside PC bundles).
    Zero detail-page fetches, zero `seen.json` writes, zero Gemini AI calls!
    """
    session = _create_session()
    base_url = f"{BAZOS_BASE_URL}/monitor/"
    added = 0
    try:
        for kw in _BAZOS_MONITOR_QUERIES:
            offsets = (0, 20, 40) if kw is None else (0, 20)
            for offset in offsets:
                if kw is None:
                    url_to_fetch = f"{base_url}{offset}/" if offset > 0 else base_url
                    params = None
                else:
                    url_to_fetch = base_url
                    params = {
                        "hledat": kw,
                        "rubriky": "pc",
                        "hlokalita": "",
                        "humkreis": "25",
                        "cenaod": "",
                        "cenado": "",
                        "Submit": "Hledat",
                        "order": "",
                        "crp": str(offset) if offset > 0 else "",
                        "kitx": "ano",
                    }
                try:
                    resp = session.get(url_to_fetch, params=params, timeout=20)
                    resp.raise_for_status()
                    resp.encoding = "utf-8"
                except requests.RequestException as exc:
                    logger.debug("Bazoš /monitor/ observe failed for '%s': %s", kw or "<FEED>", exc)
                    break

                soup = BeautifulSoup(resp.text, "lxml")
                cards = soup.select("div.inzeraty.inzeratyflex")
                if not cards:
                    break

                for card in cards:
                    link_el = card.select_one("h2.nadpis a")
                    if not link_el or not link_el.get("href"):
                        continue
                    href = link_el["href"].strip()
                    raw_id = _extract_id(href)
                    if not raw_id:
                        continue
                    listing_id = f"bazos:{raw_id}"
                    if listing_id in observed_components_out:
                        continue
                    title = link_el.get_text(" ", strip=True)
                    cls = classify_component_title(title, category_hint="monitor")
                    if cls is None:
                        continue
                    price_el = card.select_one("div.inzeratycena")
                    price_czk = parse_price_czk(price_el.get_text(" ", strip=True) if price_el else "")
                    if price_czk is None:
                        continue
                    lok_el = card.select_one("div.inzeratylok")
                    desc_el = card.select_one("div.popis")
                    observed_components_out[listing_id] = {
                        "id": listing_id,
                        "source": "Bazoš",
                        "url": urljoin(BAZOS_BASE_URL, href),
                        "title": title,
                        "price_czk": price_czk,
                        "component_type": "monitor",
                        "location": lok_el.get_text(" ", strip=True) if lok_el else "",
                        "description": desc_el.get_text(" ", strip=True)[:300] if desc_el else "",
                    }
                    added += 1

                if len(cards) < 20:
                    break
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
    finally:
        session.close()

    if added:
        logger.info("Bazoš /monitor/ passive observer recorded %d classified monitors for velocity DB.", added)
    return added


def enrich_bazos_details(
    listings: list[Listing],
    delay_seconds: float = 0.15,
    max_workers: int = 4,
) -> None:
    """Fetch full descriptions for Bazoš listings concurrently (4 workers)."""
    bazos_items = [item for item in listings if item.source == "Bazoš"]
    if not bazos_items:
        return

    total = len(bazos_items)
    done = 0
    lock = threading.Lock()

    def _worker(item: Listing) -> None:
        nonlocal done
        sess = _create_session()
        try:
            _enrich_bazos_detail(sess, item)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
        finally:
            sess.close()
            with lock:
                done += 1
                if done % 50 == 0 or done == total:
                    logger.info("Bazoš details progress: %d/%d", done, total)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(_worker, bazos_items))


def _enrich_bazos_detail(session: requests.Session, listing: Listing) -> None:
    """Fetch full description, seller name, and fallback metadata from a Bazoš detail page."""
    try:
        resp = session.get(listing.url, timeout=20)
        resp.raise_for_status()
        resp.encoding = "utf-8"
    except requests.RequestException as exc:
        logger.warning("Bazoš detail fetch failed for %s: %s", listing.url, exc)
        return

    soup = BeautifulSoup(resp.text, "lxml")

    desc_el = soup.select_one("div.popisdetail")
    if desc_el:
        listing.description = desc_el.get_text("\n", strip=True)

    title_el = soup.select_one("h1.nadpisdetail")
    if title_el:
        full_title = title_el.get_text(" ", strip=True)
        if full_title:
            listing.title = full_title

    info_table = soup.select_one("td.listadvlevo table")
    if info_table:
        for row in info_table.select("tr"):
            cells = row.select("td")
            if len(cells) < 2:
                continue
            label = cells[0].get_text(" ", strip=True).lower()
            value = " ".join(c.get_text(" ", strip=True) for c in cells[1:]).strip()
            if label.startswith("jméno") and value:
                listing.seller = value
            elif label.startswith("cena") and value:
                listing.price_raw = value
                parsed_p = parse_price_czk(value)
                if parsed_p is not None:
                    listing.price_czk = parsed_p
            elif label.startswith("lokalita") and value and not listing.location:
                listing.location = value
