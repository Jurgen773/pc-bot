from __future__ import annotations

import logging
import time

import requests

from scrapers import DEFAULT_HEADERS
from scrapers.aukro import AUKRO_BASE_URL, AUKRO_SEARCH_API
from scrapers.filters import ACCESSORY_RE, BROKEN_RE

logger = logging.getLogger(__name__)

# Benchmark queries to pull realized Czech sold auction prices once per run
REFERENCE_QUERIES: list[tuple[str, str, str]] = [
    ("RTX 4070 Super", "4070 Super", "pc-graficke-karty"),
    ("RTX 4070 Ti / Ti Super", "4070 Ti", "pc-graficke-karty"),
    ("RTX 4080 / 4080 Super", "4080", "pc-graficke-karty"),
    ("RTX 4090", "4090", "pc-graficke-karty"),
    ("RTX 5070 / 5070 Ti", "5070", "pc-graficke-karty"),
    ("RTX 5080", "5080", "pc-graficke-karty"),
    ("RTX 5090", "5090", "pc-graficke-karty"),
    ("RX 7900 XT / XTX", "7900", "pc-graficke-karty"),
    ("RX 9070 / 9070 XT", "9070", "pc-graficke-karty"),
    ("Ryzen 7800X3D", "7800X3D", "procesory"),
    ("Ryzen 9800X3D", "9800X3D", "procesory"),
    ("Ryzen 7950X / 9950X", "7950X", "procesory"),
    ("Intel Core Ultra", "Core Ultra", "procesory"),
    ("DDR5 32GB/64GB", "DDR5", "pc-pameti"),
    ("NVMe 2TB/4TB", "NVMe", "pc-interni-disky"),
    ("AM5 desky", "AM5", "zakladni-desky"),
]


def fetch_aukro_sold_price_context(delay_seconds: float = 0.25) -> str:
    """
    Fetch recent ended auctions WITH actual bids (`finished: true`, `auction: true`,
    `buyersCountRelative > 0`) on Aukro across key PC hardware categories.
    Returns a compact formatted reference string to ground Gemini's valuations.
    Never raises — returns an empty string on network failure.
    """
    session = requests.Session()
    session.headers.update(
        {
            **DEFAULT_HEADERS,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Origin": AUKRO_BASE_URL,
            "Referer": AUKRO_BASE_URL,
        }
    )

    lines: list[str] = []
    params = {"page": 0, "size": 12, "sort": "endingTime:DESC"}

    for label, query_text, category_slug in REFERENCE_QUERIES:
        payload = {
            "text": query_text,
            "categorySeoUrl": category_slug,
            "subbrandExclusive": False,
            "finished": True,
        }
        try:
            resp = session.post(AUKRO_SEARCH_API, params=params, json=payload, timeout=15)
            if resp.status_code == 403:
                logger.info("Aukro sold-price context skipped: HTTP 403 Forbidden from runner IP.")
                return ""
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            logger.debug("Aukro reference fetch failed for '%s': %s", label, exc)
            continue

        content = data.get("content")
        if not isinstance(content, list):
            continue

        sold_samples: list[str] = []
        for item in content:
            if not item.get("auction"):
                continue
            bids = int(item.get("buyersCountRelative") or 0)
            if bids <= 0:
                continue

            name = (item.get("itemName") or "").strip()
            if not name or BROKEN_RE.search(name) or ACCESSORY_RE.search(name):
                continue

            price_obj = item.get("price") or {}
            amount = price_obj.get("amount")
            if not amount or float(amount) < 1500:
                continue

            end_date = (item.get("endingTime") or "")[:10]
            price_fmt = f"{int(round(float(amount))):,}".replace(",", " ")
            sold_samples.append(f"{name} -> {price_fmt} Kč ({bids} příhozů, {end_date})")
            if len(sold_samples) >= 4:
                break

        if sold_samples:
            lines.append(f"- {label}: " + " | ".join(sold_samples))

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    if not lines:
        logger.info("Aukro sold-price context: no reference samples fetched (continuing with Google Search grounding).")
        return ""

    logger.info("Aukro sold-price context: collected references for %d hardware groups.", len(lines))
    return "REFERENČNÍ UKONČENÉ AUKCE S PŘÍHOZY NA AUKRO.CZ (reálné dosažené ceny v ČR):\n" + "\n".join(lines)
