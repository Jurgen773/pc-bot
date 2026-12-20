from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

import requests
from bs4 import BeautifulSoup

from scrapers import (
    COMPONENT_KEYWORDS,
    DEFAULT_HEADERS,
    PC_KEYWORDS,
    Listing,
    is_significant_price_drop,
)
from scrapers.filters import get_junk_reason, is_long_running_auction, matches_target_hardware
from scrapers.proxy_pool import discover_working_aukro_proxies, parse_proxy_env

logger = logging.getLogger(__name__)

AUKRO_BASE_URL = "https://aukro.cz"
AUKRO_SEARCH_API = f"{AUKRO_BASE_URL}/backend-web/api/offers/searchItemsCommon"
AUKRO_DETAIL_API = f"{AUKRO_BASE_URL}/backend-web/api/offers/{{item_id}}/offerDetail"

# Verified live Aukro categorySeoUrl slugs
AUKRO_PC_CATEGORY = "stolni-pocitace"
AUKRO_COMPONENT_CATEGORIES: dict[str, str] = {
    "gpu": "pc-graficke-karty",
    "cpu": "procesory",
    "ram": "pc-pameti",
    "ssd": "pc-interni-disky",
    "motherboard": "zakladni-desky",
}

PREFIX_STRIP_RE = re.compile(r"^(?:RTX|RX|Ryzen|Intel|NVMe|M\.2)\s+", re.IGNORECASE)

# Runtime-shared proxy state across all AukroClient instances within one run
_RUNTIME_PROXY_POOL: list[str] = []
_LAST_WORKING_PROXY_INDEX: int = 0
_AUTO_DISCOVERY_WAVES: int = 0
_MAX_AUTO_DISCOVERY_WAVES: int = 2
_FAILED_PROXIES: set[str] = set()


class AukroBlockedError(RuntimeError):
    """Raised when Aukro blocks access with HTTP 403 even via Playwright Chromium."""


class AukroClient:
    """
    HTTP client for Aukro's public JSON endpoints with automatic fallback
    from `requests` to Playwright Chromium (`page.evaluate(fetch(...))`) on HTTP 403.
    Optionally supports `AUKRO_PROXY_URL` env var for both modes.
    """

    def __init__(self) -> None:
        global _RUNTIME_PROXY_POOL, _LAST_WORKING_PROXY_INDEX
        if not _RUNTIME_PROXY_POOL:
            _RUNTIME_PROXY_POOL = parse_proxy_env(os.environ.get("AUKRO_PROXY_URL") or "")

        self.proxy_list: list[str] = list(_RUNTIME_PROXY_POOL)
        # Pick the last working non-failed proxy, or the first non-failed proxy in pool
        chosen_idx: int | None = None
        if self.proxy_list:
            if (
                _LAST_WORKING_PROXY_INDEX < len(self.proxy_list)
                and self.proxy_list[_LAST_WORKING_PROXY_INDEX] not in _FAILED_PROXIES
            ):
                chosen_idx = _LAST_WORKING_PROXY_INDEX
            else:
                for idx, candidate in enumerate(self.proxy_list):
                    if candidate not in _FAILED_PROXIES:
                        chosen_idx = idx
                        break

        if chosen_idx is not None:
            self._proxy_index = chosen_idx
            self.proxy_url: str | None = self.proxy_list[chosen_idx]
            logger.info(
                "Aukro: loaded %d proxy(ies) (starting at #%d).",
                len(self.proxy_list),
                self._proxy_index + 1,
            )
        else:
            self._proxy_index = len(self.proxy_list)
            self.proxy_url = None
            if self.proxy_list:
                logger.info("Aukro: all %d previous proxies failed — will trigger auto-discovery on next request.", len(self.proxy_list))
            else:
                logger.info("Aukro: no initial proxy configured — will try direct, then auto-discover CZ/EU proxies on 403.")

        self.session = requests.Session()
        self.session.headers.update(
            {
                **DEFAULT_HEADERS,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Origin": AUKRO_BASE_URL,
                "Referer": f"{AUKRO_BASE_URL}/{AUKRO_PC_CATEGORY}",
            }
        )
        self._apply_current_proxy()

        self._use_playwright = False
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._warmed_requests = False

    def _apply_current_proxy(self) -> None:
        self.session.proxies.clear()
        if self.proxy_url:
            self.session.proxies.update({"http": self.proxy_url, "https": self.proxy_url})

    def _rotate_proxy(self) -> bool:
        global _RUNTIME_PROXY_POOL, _LAST_WORKING_PROXY_INDEX, _AUTO_DISCOVERY_WAVES
        if self.proxy_url:
            _FAILED_PROXIES.add(self.proxy_url)

        # 1) Try any remaining non-failed proxy in current pool
        for idx, candidate in enumerate(self.proxy_list):
            if candidate in _FAILED_PROXIES:
                continue
            self._proxy_index = idx
            _LAST_WORKING_PROXY_INDEX = idx
            self.proxy_url = candidate
            self._apply_current_proxy()
            logger.info("Aukro: rotating to fallback proxy #%d (%s)", idx + 1, self.proxy_url)
            return True

        # 2) Auto-discover fresh working CZ/EU proxies (up to 2 waves per run)
        if _AUTO_DISCOVERY_WAVES < _MAX_AUTO_DISCOVERY_WAVES:
            _AUTO_DISCOVERY_WAVES += 1
            logger.info(
                "Aukro: configured/cached proxies exhausted — running auto-discovery wave %d/%d (ProxyScrape + Proxifly + GeoNode CZ/EU)...",
                _AUTO_DISCOVERY_WAVES,
                _MAX_AUTO_DISCOVERY_WAVES,
            )
            fresh = discover_working_aukro_proxies(exclude=_FAILED_PROXIES, desired_count=5, max_candidates=80)
            if fresh:
                start_idx = len(self.proxy_list)
                self.proxy_list.extend(fresh)
                _RUNTIME_PROXY_POOL = list(self.proxy_list)
                self._proxy_index = start_idx
                _LAST_WORKING_PROXY_INDEX = start_idx
                self.proxy_url = self.proxy_list[self._proxy_index]
                self._apply_current_proxy()
                logger.info(
                    "Aukro: switched to auto-discovered CZ/EU proxy #%d (%s) [%d verified in pool]",
                    self._proxy_index + 1,
                    self.proxy_url,
                    len(fresh),
                )
                return True

        return False

    def __enter__(self) -> AukroClient:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        try:
            if self._context is not None:
                self._context.close()
        except Exception:
            pass
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception:
            pass
        try:
            if self._playwright is not None:
                self._playwright.stop()
        except Exception:
            pass
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None
        self.session.close()

    def _warm_requests_session(self) -> None:
        if self._warmed_requests:
            return
        self._warmed_requests = True
        try:
            self.session.get(
                AUKRO_BASE_URL,
                headers={**DEFAULT_HEADERS, "Accept": "text/html,application/xhtml+xml"},
                timeout=(6, 12),
            )
        except requests.RequestException:
            pass

    def _init_playwright(self) -> None:
        if self._page is not None:
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise AukroBlockedError(
                "Aukro returned 403 via requests and playwright is not installed."
            ) from exc

        logger.info("Aukro: launching Playwright Chromium fallback...")
        self._playwright = sync_playwright().start()
        launch_kwargs: dict[str, Any] = {"headless": True}
        if self.proxy_url:
            launch_kwargs["proxy"] = {"server": self.proxy_url}

        self._browser = self._playwright.chromium.launch(**launch_kwargs)
        self._context = self._browser.new_context(
            locale="cs-CZ",
            timezone_id="Europe/Prague",
            viewport={"width": 1366, "height": 768},
            user_agent=DEFAULT_HEADERS["User-Agent"],
        )
        self._page = self._context.new_page()

        resp = self._page.goto(
            f"{AUKRO_BASE_URL}/{AUKRO_PC_CATEGORY}",
            wait_until="domcontentloaded",
            timeout=30000,
        )
        status = resp.status if resp else 0
        logger.info("Aukro Playwright landing page status: %s (url=%s)", status, self._page.url)
        if status == 403:
            raise AukroBlockedError(
                "Playwright Chromium also received HTTP 403 from Aukro (cloud/datacenter IP blocked)."
            )
        self._page.wait_for_timeout(1500)

    def _playwright_fetch_json(
        self,
        method: str,
        url: str,
        body: dict | None = None,
    ) -> dict:
        self._init_playwright()
        assert self._page is not None

        result = self._page.evaluate(
            """async ({ method, url, body }) => {
                const opts = {
                    method,
                    credentials: "include",
                    headers: {
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                };
                if (body !== null) {
                    opts.body = JSON.stringify(body);
                }
                const resp = await fetch(url, opts);
                const text = await resp.text();
                return { status: resp.status, text };
            }""",
            {"method": method, "url": url, "body": body},
        )
        status = int(result.get("status") or 0)
        text = result.get("text") or ""
        if status == 403:
            raise AukroBlockedError(f"Playwright fetch returned HTTP 403 for {url}")
        if status < 200 or status >= 300:
            raise requests.HTTPError(f"HTTP {status} for {url}: {text[:200]}")

        import json

        return json.loads(text)

    def request_json(
        self,
        method: str,
        url: str,
        params: dict | None = None,
        json_body: dict | None = None,
        timeout: int = 20,
    ) -> dict:
        full_url = url
        if params:
            from urllib.parse import urlencode

            sep = "&" if "?" in url else "?"
            full_url = f"{url}{sep}{urlencode(params)}"

        if not self._use_playwright:
            global _LAST_WORKING_PROXY_INDEX
            while True:
                try:
                    resp = self.session.request(
                        method=method,
                        url=full_url,
                        json=json_body,
                        timeout=(4, timeout),
                    )
                    if resp.status_code == 403:
                        if self._rotate_proxy():
                            continue
                        logger.info("Aukro requests got HTTP 403 — switching to Playwright Chromium...")
                        self._use_playwright = True
                        break
                    # Legitimate 400/404/410 from Aukro (e.g. deleted offer liveness check) must NOT
                    # blacklist a healthy working proxy or trigger proxy rotation!
                    if resp.status_code in (400, 404, 410):
                        if self.proxy_list:
                            _LAST_WORKING_PROXY_INDEX = self._proxy_index
                        raise requests.HTTPError(f"HTTP {resp.status_code} for {full_url}", response=resp)
                    resp.raise_for_status()
                    if self.proxy_list:
                        _LAST_WORKING_PROXY_INDEX = self._proxy_index
                    return resp.json()
                except requests.HTTPError as http_exc:
                    status = http_exc.response.status_code if http_exc.response is not None else 0
                    if status in (400, 404, 410):
                        raise
                    if self._rotate_proxy():
                        logger.warning("Aukro proxy HTTP error (%s) — trying next proxy...", http_exc)
                        continue
                    if self.proxy_list:
                        logger.warning("All Aukro proxies failed (%s); falling back to Playwright...", http_exc)
                        self.proxy_url = None
                        self._apply_current_proxy()
                        self._use_playwright = True
                        break
                    raise
                except requests.RequestException as exc:
                    if self._rotate_proxy():
                        logger.warning("Aukro proxy failed (%s) — trying next proxy...", exc)
                        continue
                    if self.proxy_list:
                        logger.warning("All Aukro proxies (manual + auto-discovered) failed (%s); falling back to Playwright...", exc)
                        self.proxy_url = None
                        self._apply_current_proxy()
                        self._use_playwright = True
                        break
                    raise

        return self._playwright_fetch_json(method=method, url=full_url, body=json_body)


def _extract_numeric_price(item: dict) -> int | None:
    """
    Extract a single comparable CZK integer price for price-drop tracking.
    Prefers active Buy Now price; falls back to current auction/starting price.
    """
    candidates = []
    if item.get("buyNowActive", True) and isinstance(item.get("buyNowPrice"), dict):
        candidates.append(item["buyNowPrice"].get("amount"))
    if isinstance(item.get("price"), dict):
        candidates.append(item["price"].get("amount"))
    if isinstance(item.get("startingPrice"), dict):
        candidates.append(item["startingPrice"].get("amount"))

    for amt in candidates:
        if amt is None:
            continue
        try:
            val = int(round(float(amt)))
            if val > 0:
                return val
        except (ValueError, TypeError):
            continue
    return None


def _format_price_obj(price_obj: dict | None) -> str:
    if not isinstance(price_obj, dict):
        return ""
    amount = price_obj.get("amount")
    if amount is None:
        return ""
    try:
        num = float(amount)
        if num <= 0:
            return ""
        formatted = f"{int(round(num)):,}".replace(",", " ")
    except (ValueError, TypeError):
        formatted = str(amount)
    currency = price_obj.get("currency", "CZK")
    unit = "Kč" if currency == "CZK" else currency
    return f"{formatted} {unit}"


def _build_price_string(item: dict) -> str:
    parts: list[str] = []

    buy_now = _format_price_obj(item.get("buyNowPrice")) if item.get("buyNowActive", True) else ""
    current_price = _format_price_obj(item.get("price"))
    starting_price = _format_price_obj(item.get("startingPrice"))

    if current_price and current_price != buy_now:
        bids = item.get("buyersCountRelative") or item.get("biddersCount") or item.get("bidsCount")
        bid_info = f", {bids} příhozů" if bids else ""
        parts.append(f"{current_price} (Aukce{bid_info})")
    elif starting_price and not buy_now:
        parts.append(f"{starting_price} (Aukce od)")

    if buy_now:
        parts.append(f"{buy_now} (Kup teď)")

    return " / ".join(parts) if parts else "Cena neuvedena"


def _search_aukro_query(
    client: AukroClient,
    query: str | None,
    category_seo_url: str,
    page_size: int = 60,
    sort: str = "startingTime:DESC",
    page: int = 0,
) -> list[dict]:
    """
    Query Aukro's public searchItemsCommon API restricted to `category_seo_url`.
    When `query` is None/empty, fetches listings directly using `sort` (e.g. freshest
    or soonest-ending auctions). If Aukro returns a curated landing-page redirect,
    automatically retries with fallback text.
    """
    params = {
        "page": page,
        "size": page_size,
        "sort": sort,
    }

    if not query:
        payload: dict[str, Any] = {
            "categorySeoUrl": category_seo_url,
            "subbrandExclusive": False,
        }
        try:
            data = client.request_json("POST", AUKRO_SEARCH_API, params=params, json_body=payload)
        except AukroBlockedError:
            raise
        except Exception as exc:
            logger.warning("Aukro fresh feed failed for %s: %s", category_seo_url, exc)
            return []
        content = data.get("content")
        return content if isinstance(content, list) else []

    candidate_queries = [query]
    stripped = PREFIX_STRIP_RE.sub("", query).strip()
    if stripped and stripped.lower() != query.lower():
        candidate_queries.append(stripped)
    if category_seo_url == AUKRO_PC_CATEGORY:
        candidate_queries.append(f"PC {query}")

    for candidate in candidate_queries:
        payload = {
            "text": candidate,
            "categorySeoUrl": category_seo_url,
            "subbrandExclusive": False,
        }
        try:
            data = client.request_json("POST", AUKRO_SEARCH_API, params=params, json_body=payload)
        except AukroBlockedError:
            raise
        except Exception as exc:
            logger.warning("Aukro search failed for '%s' in %s: %s", candidate, category_seo_url, exc)
            return []

        if data.get("redirectUrl"):
            logger.debug(
                "Aukro redirected '%s' -> %s; retrying with category-safe fallback",
                candidate,
                data.get("redirectUrl"),
            )
            continue

        content = data.get("content")
        if isinstance(content, list):
            return content

    return []


def _collect_aukro_category(
    client: AukroClient,
    category_seo_url: str,
    keywords: list[str],
    kind: str,
    component_type: str,
    seen_map: dict[str, dict],
    force_reeval_ids: set[str],
    discovered: dict[str, Listing],
    delay_seconds: float,
    observed_components_out: dict[str, dict] | None = None,
) -> None:
    # 1) Freshest 120 listings in category (startingTime:DESC, pages 0 & 1)
    # 2) Soonest-ending 120 listings in category (endingTime:ASC, pages 0 & 1) -> catches older auctions entering final 15h!
    # 3) Targeted keyword searches (60 items each)
    queries: list[tuple[str | None, int, str, int]] = (
        [
            (None, 60, "startingTime:DESC", 0),
            (None, 60, "startingTime:DESC", 1),
            (None, 60, "endingTime:ASC", 0),
            (None, 60, "endingTime:ASC", 1),
        ]
        + [(kw, 60, "startingTime:DESC", 0) for kw in keywords]
    )

    for kw, page_size, sort_order, page_num in queries:
        items = _search_aukro_query(
            client, kw, category_seo_url, page_size=page_size, sort=sort_order, page=page_num
        )
        logger.debug(
            "Aukro [%s] '%s' (%s p=%d): %d items found",
            category_seo_url,
            kw or "<FEED>",
            sort_order,
            page_num,
            len(items),
        )

        for item in items:
            raw_id = item.get("itemId")
            if not raw_id:
                continue

            listing_id = f"aukro:{raw_id}"
            if listing_id in discovered:
                continue

            title = (item.get("itemName") or "").strip()
            if kw is None and not matches_target_hardware(kind, component_type, title):
                continue

            price_raw = _build_price_string(item)
            price_czk = _extract_numeric_price(item)
            seo_url = (item.get("seoUrl") or "").strip()
            url = f"{AUKRO_BASE_URL}/{seo_url}-{raw_id}" if seo_url else f"{AUKRO_BASE_URL}/nabidka-{raw_id}"
            buy_now_active = bool(item.get("buyNowActive")) and bool(_format_price_obj(item.get("buyNowPrice")))
            is_auction_only = bool(item.get("auction")) and not buy_now_active

            # Record live fixed-price standalone Aukro components for 3-portal velocity tracking
            if (
                observed_components_out is not None
                and kind == "component"
                and not is_auction_only
                and price_czk is not None
                and listing_id not in observed_components_out
            ):
                observed_components_out[listing_id] = {
                    "id": listing_id,
                    "source": "Aukro",
                    "url": url,
                    "title": title,
                    "price_czk": price_czk,
                    "component_type": component_type,
                }

            previous_price_czk: int | None = None
            reeval_reason = "new"
            if listing_id in seen_map:
                entry = seen_map[listing_id]
                old_price = entry.get("price")
                was_emailed = bool(entry.get("emailed", False))
                if is_significant_price_drop(kind, old_price, price_czk, was_emailed=was_emailed):
                    previous_price_czk = old_price
                    reeval_reason = "price_drop"
                    logger.info(
                        "Aukro price drop detected for %s: %s Kč -> %s Kč",
                        listing_id,
                        old_price,
                        price_czk,
                    )
                elif listing_id in force_reeval_ids:
                    reeval_reason = "market_update"
                else:
                    continue

            location = (item.get("location") or "").strip()
            date_posted = (item.get("startingTime") or "")[:10]
            ending_time = (item.get("endingTime") or "").strip()
            bids_count = int(item.get("buyersCountRelative") or 0)

            listing = Listing(
                id=listing_id,
                source="Aukro",
                kind=kind,
                component_type=component_type,
                title=title,
                price_raw=price_raw,
                price_czk=price_czk,
                previous_price_czk=previous_price_czk,
                reeval_reason=reeval_reason,
                location=location,
                url=url,
                date_posted=date_posted,
                ending_time=ending_time,
                is_auction_only=is_auction_only,
                bids_count=bids_count,
            )

            # Fast pre-checks before spending an HTTP request on offerDetail
            if is_long_running_auction(listing, max_hours=15):
                continue
            if get_junk_reason(listing, check_description=False):
                continue

            discovered[listing_id] = listing

        if delay_seconds > 0:
            time.sleep(delay_seconds)


def scrape_aukro_listings(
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
    errors_out: list[str] | None = None,
) -> list[Listing]:
    """
    Search aukro.cz across `stolni-pocitace` and PC component categories without
    any price filters, deduplicate by itemId, re-include seen listings with a
    significant price drop or market shift, skip >24h auction-only offers, and optionally fetch details.
    """
    pc_keywords = pc_keywords if pc_keywords is not None else PC_KEYWORDS
    component_keywords = component_keywords if component_keywords is not None else COMPONENT_KEYWORDS
    seen_map = seen_map or {}
    force_reeval = force_reeval_ids or set()

    discovered: dict[str, Listing] = {}

    with AukroClient() as client:
        try:
            if include_pcs:
                _collect_aukro_category(
                    client=client,
                    category_seo_url=AUKRO_PC_CATEGORY,
                    keywords=pc_keywords,
                    kind="pc",
                    component_type="",
                    seen_map=seen_map,
                    force_reeval_ids=force_reeval,
                    discovered=discovered,
                    delay_seconds=delay_seconds,
                )

            if include_components:
                for comp_type, cat_slug in AUKRO_COMPONENT_CATEGORIES.items():
                    kws = component_keywords.get(comp_type, [])
                    if not kws:
                        continue
                    _collect_aukro_category(
                        client=client,
                        category_seo_url=cat_slug,
                        keywords=kws,
                        kind="component",
                        component_type=comp_type,
                        seen_map=seen_map,
                        force_reeval_ids=force_reeval,
                        discovered=discovered,
                        delay_seconds=delay_seconds,
                        observed_components_out=observed_components_out,
                    )
        except AukroBlockedError as exc:
            msg = (
                f"Aukro se nepodařilo připojit (proxy/IP blokováno): {exc}. "
                "Zkontroluj nebo aktualizuj AUKRO_PROXY_URL v GitHub Secrets."
            )
            logger.warning(msg)
            if errors_out is not None:
                errors_out.append(msg)

        new_listings = list(discovered.values())
        if max_new_details is not None:
            new_listings = new_listings[:max_new_details]

        if fetch_details and new_listings:
            logger.info("Aukro: found %d candidate listings, fetching full details...", len(new_listings))
            enrich_aukro_details(new_listings, delay_seconds=delay_seconds, client=client)
        else:
            logger.info("Aukro: found %d candidate listings.", len(new_listings))

    return new_listings


def enrich_aukro_details(
    listings: list[Listing],
    delay_seconds: float = 0.3,
    client: AukroClient | None = None,
) -> None:
    """Fetch full details for a list of Aukro listings."""
    aukro_items = [item for item in listings if item.source == "Aukro"]
    if not aukro_items:
        return

    owns_client = client is None
    active_client = client or AukroClient()
    try:
        total = len(aukro_items)
        for idx, listing in enumerate(aukro_items, start=1):
            _enrich_aukro_detail(active_client, listing)
            if idx % 50 == 0 or idx == total:
                logger.info("Aukro details progress: %d/%d", idx, total)
            if delay_seconds > 0:
                time.sleep(delay_seconds)
    except AukroBlockedError as exc:
        logger.warning("Aukro blocked detail fetch (%s); stopping remaining details.", exc)
    finally:
        if owns_client:
            active_client.close()


def _enrich_aukro_detail(client: AukroClient, listing: Listing) -> None:
    """Fetch full stripped description, attributes, seller info, and location from Aukro detail API."""
    raw_id = listing.id.split(":", 1)[1]
    url = AUKRO_DETAIL_API.format(item_id=raw_id)
    params = {"pageType": "DETAIL", "requestedFor": "DETAIL"}

    try:
        data = client.request_json("GET", url, params=params)
    except AukroBlockedError:
        raise
    except Exception as exc:
        logger.warning("Aukro detail fetch failed for %s: %s", listing.id, exc)
        return

    if data.get("name"):
        listing.title = data["name"].strip()

    desc = (data.get("descriptionStripped") or "").strip()
    if not desc and data.get("descriptionInHtml"):
        desc = BeautifulSoup(data["descriptionInHtml"], "lxml").get_text("\n", strip=True)
    listing.description = desc

    if data.get("itemLocation"):
        listing.location = str(data["itemLocation"]).strip()

    if data.get("endingTime"):
        listing.ending_time = str(data["endingTime"]).strip()

    price_str = _build_price_string(data)
    if price_str and price_str != "Cena neuvedena":
        listing.price_raw = price_str

    numeric_price = _extract_numeric_price(data)
    if numeric_price is not None:
        listing.price_czk = numeric_price

    if "auction" in data or "buyNowActive" in data:
        buy_now_active = bool(data.get("buyNowActive")) and bool(_format_price_obj(data.get("buyNowPrice")))
        if "auction" in data:
            listing.is_auction_only = bool(data.get("auction")) and not buy_now_active
    bids_raw = data.get("buyersCountRelative") or data.get("biddersCount") or data.get("bidsCount")
    if bids_raw is not None:
        try:
            listing.bids_count = int(bids_raw)
        except (TypeError, ValueError):
            pass

    seller = data.get("seller")
    if isinstance(seller, dict):
        listing.seller = (seller.get("showName") or "").strip()
        if "companyAccount" in seller:
            listing.is_company = bool(seller["companyAccount"])
        if not listing.location and seller.get("location"):
            listing.location = str(seller["location"]).strip()

    attrs = data.get("attributes")
    if isinstance(attrs, list):
        parsed_attrs: dict[str, str] = {}
        for attr in attrs:
            if not isinstance(attr, dict):
                continue
            k = (attr.get("attributeName") or "").strip()
            v = (attr.get("attributeValue") or "").strip()
            if k and v:
                parsed_attrs[k] = v
        listing.attributes = parsed_attrs
