from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from scrapers import DEFAULT_HEADERS

logger = logging.getLogger(__name__)

# Public, Cloudflare-free European proxy feeds (Aukro accepts EU/UK IPs;
# only US/Azure datacenter IPs are Cloudflare-blocked).
# Prefer SOCKS5/SOCKS4 because free HTTP proxies rarely allow HTTPS CONNECT to port 443.
PROXYSCRAPE_EU_URL = (
    "https://api.proxyscrape.com/v4/free-proxy-list/get"
    "?request=display_proxies&country=CZ,SK,PL,DE,AT,NL,FR,GB,SE,FI,CH&protocol=socks5,socks4"
    "&proxy_format=protocolipport&format=text&timeout=5000"
)
PROXIFLY_COUNTRY_URL = "https://cdn.jsdelivr.net/gh/proxifly/free-proxy-list@main/proxies/countries/{cc}/data.json"
GEONODE_EU_URL = (
    "https://proxylist.geonode.com/api/proxy-list"
    "?country={cc}&protocols=socks5,socks4&limit=30&page=1&sort_by=lastChecked&sort_type=desc"
)
AUKRO_HEALTHCHECK_URL = "https://aukro.cz/backend-web/api/offers/searchItemsCommon?page=0&size=1&sort=startingTime:DESC"

# Ordered EU/UK country list with per-country caps (keeps DE/NL/GB/PL diversity without one subnet dominating)
_PROXIFLY_EU_COUNTRIES: tuple[tuple[str, int], ...] = (
    ("CZ", 50),
    ("SK", 15),
    ("AT", 20),
    ("PL", 60),
    ("DE", 90),
    ("NL", 70),
    ("FR", 40),
    ("GB", 70),
)


def normalize_proxy_url(raw: str) -> str:
    url = raw.strip()
    if url.startswith("socks5://"):
        return "socks5h://" + url[len("socks5://") :]
    if url.startswith("socks4://"):
        return "socks4a://" + url[len("socks4://") :]
    return url


def parse_proxy_env(raw_env: str) -> list[str]:
    """Parse comma/semicolon/newline/whitespace-separated proxy URLs and normalize socks5/4 -> socks5h/4a."""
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


def fetch_public_eu_proxies(
    max_candidates: int = 220,
    exclude: set[str] | None = None,
) -> list[str]:
    """
    Fetch fresh European (CZ, SK, AT, PL, DE, NL, FR, GB, SE, FI, CH) SOCKS5/SOCKS4 proxies
    from 3 Cloudflare-free public feeds:
      1) ProxyScrape v4 (pre-filtered <=5s SOCKS5/SOCKS4)
      2) Proxifly CDN across 8 EU/UK countries (interleaved round-robin so one subnet never fills the pool)
      3) GeoNode API (CZ, PL, DE, NL)
    Applies `exclude` BEFORE slicing `[:max_candidates]` so wave 2/3 always test 100% fresh proxies.
    """
    excluded = {normalize_proxy_url(p) for p in (exclude or set())}
    tier1_socks: list[str] = []  # ProxyScrape <=5s SOCKS + CZ/SK/AT SOCKS5
    per_country_socks: list[list[str]] = []  # Round-robin EU SOCKS5/SOCKS4 buckets
    fallback_http: list[str] = []  # Last-resort HTTPS-capable HTTP proxies
    seen: set[str] = set(excluded)

    def _keep(proxy_url: str) -> str | None:
        norm = normalize_proxy_url(proxy_url)
        if not norm or norm in seen:
            return None
        seen.add(norm)
        return norm

    # Fetch all EU proxy feeds concurrently (~2s wall time)
    def _fetch_proxyscrape() -> list[str]:
        found: list[str] = []
        try:
            resp = requests.get(PROXYSCRAPE_EU_URL, headers=DEFAULT_HEADERS, timeout=6)
            resp.raise_for_status()
            for line in resp.text.splitlines():
                p = line.strip()
                if p and "://" in p:
                    found.append(p)
        except Exception as exc:
            logger.debug("ProxyScrape EU fetch failed: %s", exc)
        return found

    def _fetch_proxifly(cc: str, limit: int) -> tuple[str, list[str], list[str]]:
        socks_list: list[str] = []
        http_list: list[str] = []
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
                    if not proxy_raw:
                        continue
                    if proto in ("socks5", "socks4"):
                        if len(socks_list) < limit:
                            socks_list.append(proxy_raw)
                    elif proto in ("https", "http") and len(http_list) < 10:
                        http_list.append(proxy_raw)
        except Exception as exc:
            logger.debug("Proxifly %s fetch failed: %s", cc, exc)
        return cc, socks_list, http_list

    def _fetch_geonode(cc: str) -> list[str]:
        found: list[str] = []
        try:
            resp = requests.get(GEONODE_EU_URL.format(cc=cc), headers=DEFAULT_HEADERS, timeout=6)
            resp.raise_for_status()
            data = resp.json()
            for entry in (data.get("data") or [])[:25]:
                ip = str(entry.get("ip") or "").strip()
                port = str(entry.get("port") or "").strip()
                protos = entry.get("protocols") or []
                scheme = "socks4a" if (protos and "socks5" not in protos and "socks4" in protos) else "socks5h"
                if ip and port:
                    found.append(f"{scheme}://{ip}:{port}")
        except Exception as exc:
            logger.debug("GeoNode %s fetch failed: %s", cc, exc)
        return found

    with ThreadPoolExecutor(max_workers=12) as feed_pool:
        ps_fut = feed_pool.submit(_fetch_proxyscrape)
        pf_futs = [feed_pool.submit(_fetch_proxifly, cc, lim) for cc, lim in _PROXIFLY_EU_COUNTRIES]
        gn_futs = [feed_pool.submit(_fetch_geonode, cc) for cc in ("CZ", "PL", "DE", "NL")]

        try:
            for p_url in ps_fut.result():
                norm = _keep(p_url)
                if norm:
                    tier1_socks.append(norm)
        except Exception:
            pass

        for fut in pf_futs:
            try:
                cc, socks_list, http_list = fut.result()
                cleaned_socks = [n for p in socks_list if (n := _keep(p))]
                if cc in ("CZ", "SK", "AT"):
                    tier1_socks.extend(cleaned_socks)
                elif cleaned_socks:
                    per_country_socks.append(cleaned_socks)
                for p in http_list:
                    norm = _keep(p)
                    if norm:
                        fallback_http.append(norm)
            except Exception:
                pass

        gn_bucket: list[str] = []
        for fut in gn_futs:
            try:
                for p_url in fut.result():
                    norm = _keep(p_url)
                    if norm:
                        gn_bucket.append(norm)
            except Exception:
                pass
        if gn_bucket:
            per_country_socks.append(gn_bucket)

    # Interleave country SOCKS buckets round-robin (PL, DE, NL, FR, GB, GeoNode) so dead subnets never crowd out live ones
    interleaved_socks: list[str] = []
    if per_country_socks:
        max_len = max(len(b) for b in per_country_socks)
        for i in range(max_len):
            for bucket in per_country_socks:
                if i < len(bucket):
                    interleaved_socks.append(bucket[i])

    combined = (tier1_socks + interleaved_socks + fallback_http)[:max_candidates]
    logger.info(
        "Auto proxy discovery fetched %d fresh EU candidate proxies (%d tier-1 SOCKS, %d EU SOCKS, %d fallback HTTP; excluded %d).",
        len(combined),
        min(len(tier1_socks), max_candidates),
        min(len(interleaved_socks), max(0, max_candidates - len(tier1_socks))),
        max(0, len(combined) - len(tier1_socks) - len(interleaved_socks)),
        len(excluded),
    )
    return combined


# Backwards-compatible alias
fetch_public_cz_proxies = fetch_public_eu_proxies


def _probe_proxy_for_aukro(proxy_url: str, timeout: tuple[int, int] = (3, 5)) -> str | None:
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
    max_candidates: int = 220,
    max_workers: int = 40,
) -> list[str]:
    """
    Fetch fresh EU/UK SOCKS5/SOCKS4 proxies and probe them concurrently against Aukro API.
    Returns immediately once `desired_count` verified HTTP-200 proxies are found without
    waiting for slow dead probe threads to time out!
    """
    candidates = fetch_public_eu_proxies(max_candidates=max_candidates, exclude=exclude)
    if not candidates:
        return []

    working: list[str] = []
    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        future_to_proxy = {pool.submit(_probe_proxy_for_aukro, p): p for p in candidates}
        for future in as_completed(future_to_proxy):
            try:
                res = future.result()
            except Exception:
                res = None
            if res:
                logger.info("Auto proxy discovery: verified working EU proxy -> %s", res)
                working.append(res)
                if len(working) >= desired_count:
                    break
    finally:
        # Don't block waiting for remaining dead proxies to time out once we have enough working ones!
        pool.shutdown(wait=False, cancel_futures=True)

    if not working:
        logger.warning("Auto proxy discovery: 0/%d EU proxies responded with HTTP 200 from Aukro.", len(candidates))
    return working
