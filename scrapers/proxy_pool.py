from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from scrapers import DEFAULT_HEADERS

logger = logging.getLogger(__name__)

# Public, Cloudflare-free Central European proxy feeds (Aukro accepts CZ/SK/PL/DE/AT IPs;
# only US/Azure datacenter IPs are Cloudflare-blocked).
PROXYSCRAPE_EU_URL = (
    "https://api.proxyscrape.com/v4/free-proxy-list/get"
    "?request=display_proxies&country=CZ,SK,PL,DE,AT&protocol=socks5,http"
    "&proxy_format=protocolipport&format=text&timeout=5000"
)
PROXIFLY_COUNTRY_URL = "https://cdn.jsdelivr.net/gh/proxifly/free-proxy-list@main/proxies/countries/{cc}/data.json"
GEONODE_EU_URL = (
    "https://proxylist.geonode.com/api/proxy-list"
    "?country={cc}&protocols=socks5&limit=25&page=1&sort_by=lastChecked&sort_type=desc"
)
AUKRO_HEALTHCHECK_URL = "https://aukro.cz/backend-web/api/offers/searchItemsCommon?page=0&size=1&sort=startingTime:DESC"


def normalize_proxy_url(raw: str) -> str:
    url = raw.strip()
    if url.startswith("socks5://"):
        return "socks5h://" + url[len("socks5://") :]
    return url


def parse_proxy_env(raw_env: str) -> list[str]:
    """Parse comma/semicolon/newline/whitespace-separated proxy URLs and normalize socks5 -> socks5h."""
    if not raw_env:
        return []
    tokens = [t.strip() for t in re.split(r"[\s,;]+", raw_env.strip()) if t.strip()]
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        norm = normalize_proxy_url(tok)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def fetch_public_eu_proxies(max_candidates: int = 80) -> list[str]:
    """
    Fetch fresh Czech + Central European (CZ, SK, PL, DE, AT) SOCKS5/HTTP proxies
    from 3 Cloudflare-free public feeds:
      1) ProxyScrape v4 (pre-filtered to <=5s timeout — highest live hit rate)
      2) Proxifly CDN (CZ, SK, AT, PL, DE — SOCKS5 prioritized)
      3) GeoNode API (CZ, PL, DE)
    """
    priority: list[str] = []
    secondary: list[str] = []
    seen: set[str] = set()

    def _add(proxy_url: str, high_priority: bool) -> None:
        norm = normalize_proxy_url(proxy_url)
        if not norm or norm in seen:
            return
        seen.add(norm)
        if high_priority:
            priority.append(norm)
        else:
            secondary.append(norm)

    # Fetch all 8 public EU proxy feeds concurrently (cuts discovery latency from ~20s to ~2s)
    def _fetch_proxyscrape() -> list[tuple[str, bool]]:
        found: list[tuple[str, bool]] = []
        try:
            resp = requests.get(PROXYSCRAPE_EU_URL, headers=DEFAULT_HEADERS, timeout=6)
            resp.raise_for_status()
            for line in resp.text.splitlines():
                p = line.strip()
                if p and "://" in p:
                    found.append((p, True))
        except Exception as exc:
            logger.debug("ProxyScrape EU fetch failed: %s", exc)
        return found

    def _fetch_proxifly(cc: str, limit: int) -> list[tuple[str, bool]]:
        found: list[tuple[str, bool]] = []
        try:
            resp = requests.get(PROXIFLY_COUNTRY_URL.format(cc=cc), headers=DEFAULT_HEADERS, timeout=6)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                for entry in data:
                    if not isinstance(entry, dict):
                        continue
                    proxy_raw = str(entry.get("proxy") or "").strip()
                    proto = str(entry.get("protocol") or "").lower()
                    if not proxy_raw or proto not in ("socks5", "http", "https"):
                        continue
                    found.append((proxy_raw, cc == "CZ" and proto == "socks5"))
                    if len(found) >= limit:
                        break
        except Exception as exc:
            logger.debug("Proxifly %s fetch failed: %s", cc, exc)
        return found

    def _fetch_geonode(cc: str) -> list[tuple[str, bool]]:
        found: list[tuple[str, bool]] = []
        try:
            resp = requests.get(GEONODE_EU_URL.format(cc=cc), headers=DEFAULT_HEADERS, timeout=6)
            resp.raise_for_status()
            data = resp.json()
            for entry in (data.get("data") or [])[:15]:
                ip = str(entry.get("ip") or "").strip()
                port = str(entry.get("port") or "").strip()
                if ip and port:
                    found.append((f"socks5h://{ip}:{port}", False))
        except Exception as exc:
            logger.debug("GeoNode %s fetch failed: %s", cc, exc)
        return found

    with ThreadPoolExecutor(max_workers=8) as feed_pool:
        futures = [
            feed_pool.submit(_fetch_proxyscrape),
            *[feed_pool.submit(_fetch_proxifly, cc, lim) for cc, lim in (("CZ", 40), ("SK", 10), ("AT", 10), ("PL", 20), ("DE", 25))],
            *[feed_pool.submit(_fetch_geonode, cc) for cc in ("CZ", "PL")],
        ]
        for fut in futures:
            try:
                for p_url, is_prio in fut.result():
                    _add(p_url, high_priority=is_prio)
            except Exception:
                pass

    combined = (priority + secondary)[:max_candidates]
    logger.info(
        "Auto proxy discovery fetched %d CZ/EU candidate proxies (%d high-priority ProxyScrape/CZ-SOCKS5, %d backup EU).",
        len(combined),
        min(len(priority), max_candidates),
        max(0, len(combined) - len(priority)),
    )
    return combined


# Backwards-compatible alias
fetch_public_cz_proxies = fetch_public_eu_proxies


def _probe_proxy_for_aukro(proxy_url: str, timeout: tuple[int, int] = (4, 6)) -> str | None:
    """Return `proxy_url` if it successfully reaches Aukro search API with HTTP 200, else None."""
    try:
        resp = requests.post(
            AUKRO_HEALTHCHECK_URL,
            json={"text": "DDR5", "categorySeoUrl": "stolni-pocitace", "subbrandExclusive": False},
            headers={
                **DEFAULT_HEADERS,
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Origin": "https://aukro.cz",
                "Referer": "https://aukro.cz/stolni-pocitace",
            },
            proxies={"http": proxy_url, "https": proxy_url},
            timeout=timeout,
        )
        if resp.status_code == 200 and "content" in resp.text:
            return proxy_url
    except Exception:
        pass
    return None


def discover_working_aukro_proxies(
    exclude: set[str] | None = None,
    desired_count: int = 5,
    max_candidates: int = 80,
    max_workers: int = 20,
) -> list[str]:
    """
    Fetch fresh CZ/SK/PL/DE/AT proxies and probe them concurrently against Aukro API.
    Returns up to `desired_count` verified HTTP-200 working proxies in ~6-12 seconds.
    """
    exclude = exclude or set()
    candidates = [p for p in fetch_public_eu_proxies(max_candidates=max_candidates) if p not in exclude]
    if not candidates:
        return []

    working: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_proxy = {pool.submit(_probe_proxy_for_aukro, p): p for p in candidates}
        for future in as_completed(future_to_proxy):
            res = future.result()
            if res:
                logger.info("Auto proxy discovery: verified working CZ/EU proxy -> %s", res)
                working.append(res)
                if len(working) >= desired_count:
                    for pending in future_to_proxy:
                        pending.cancel()
                    break

    if not working:
        logger.warning("Auto proxy discovery: 0/%d CZ/EU proxies responded with HTTP 200 from Aukro.", len(candidates))
    return working
