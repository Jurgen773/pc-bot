from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from scrapers import DEFAULT_HEADERS

logger = logging.getLogger(__name__)

# Public, Cloudflare-free Czech proxy feeds updated every ~5-15 minutes
PROXIFLY_CZ_URL = "https://cdn.jsdelivr.net/gh/proxifly/free-proxy-list@main/proxies/countries/CZ/data.json"
GEONODE_CZ_URL = (
    "https://proxylist.geonode.com/api/proxy-list"
    "?country=CZ&protocols=socks5&limit=25&page=1&sort_by=lastChecked&sort_type=desc"
)
AUKRO_HEALTHCHECK_URL = "https://aukro.cz/backend-web/api/offers/searchItemsCommon?page=0&size=1&sort=startingTime:DESC"


def _normalize_proxy_url(raw: str) -> str:
    url = raw.strip()
    if url.startswith("socks5://"):
        return "socks5h://" + url[len("socks5://") :]
    return url


def fetch_public_cz_proxies(max_candidates: int = 35) -> list[str]:
    """
    Fetch fresh Czech SOCKS5/SOCKS4/HTTP proxies from Cloudflare-free public feeds
    (Proxifly CZ on jsDelivr CDN + GeoNode CZ API). Prioritizes SOCKS5.
    """
    socks5: list[str] = []
    others: list[str] = []
    seen: set[str] = set()

    def _add(proxy_url: str, is_socks5: bool) -> None:
        norm = _normalize_proxy_url(proxy_url)
        if not norm or norm in seen:
            return
        seen.add(norm)
        if is_socks5:
            socks5.append(norm)
        else:
            others.append(norm)

    # 1) Proxifly CZ (updated every 5 minutes on jsDelivr CDN, no Cloudflare)
    try:
        resp = requests.get(PROXIFLY_CZ_URL, headers=DEFAULT_HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                proxy_raw = str(entry.get("proxy") or "").strip()
                proto = str(entry.get("protocol") or "").lower()
                if not proxy_raw:
                    continue
                if proto == "socks5":
                    _add(proxy_raw, is_socks5=True)
                elif proto in ("socks4", "http", "https"):
                    _add(proxy_raw, is_socks5=False)
    except Exception as exc:
        logger.debug("Proxifly CZ fetch failed: %s", exc)

    # 2) GeoNode CZ SOCKS5 API (backup feed)
    try:
        resp = requests.get(GEONODE_CZ_URL, headers=DEFAULT_HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        for entry in data.get("data") or []:
            ip = str(entry.get("ip") or "").strip()
            port = str(entry.get("port") or "").strip()
            if ip and port:
                _add(f"socks5h://{ip}:{port}", is_socks5=True)
    except Exception as exc:
        logger.debug("GeoNode CZ fetch failed: %s", exc)

    combined = (socks5 + others)[:max_candidates]
    logger.info(
        "Auto proxy discovery fetched %d Czech candidate proxies (%d SOCKS5, %d other).",
        len(combined),
        min(len(socks5), max_candidates),
        max(0, len(combined) - len(socks5)),
    )
    return combined


def _probe_proxy_for_aukro(proxy_url: str, timeout: tuple[int, int] = (5, 7)) -> str | None:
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
    desired_count: int = 3,
    max_candidates: int = 35,
    max_workers: int = 10,
) -> list[str]:
    """
    Fetch fresh Czech proxies and probe them concurrently against Aukro API.
    Returns up to `desired_count` verified HTTP-200 working proxies in ~6-12 seconds.
    """
    exclude = exclude or set()
    candidates = [p for p in fetch_public_cz_proxies(max_candidates=max_candidates) if p not in exclude]
    if not candidates:
        return []

    working: list[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_proxy = {pool.submit(_probe_proxy_for_aukro, p): p for p in candidates}
        for future in as_completed(future_to_proxy):
            res = future.result()
            if res:
                logger.info("Auto proxy discovery: verified working Czech proxy -> %s", res)
                working.append(res)
                if len(working) >= desired_count:
                    for pending in future_to_proxy:
                        pending.cancel()
                    break

    if not working:
        logger.warning("Auto proxy discovery: 0/%d Czech proxies responded with HTTP 200 from Aukro.", len(candidates))
    return working
