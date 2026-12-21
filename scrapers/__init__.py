from __future__ import annotations

import re
from dataclasses import dataclass, field

# Category-specific keyword maps (short, redirect-safe queries that cover all naming variants)
PC_KEYWORDS: list[str] = [
    "DDR5",
    "AM5",
    "7800X3D",
    "7900X3D",
    "7950X",
    "9800X3D",
    "Core Ultra",
    "4060",
    "4070",
    "4080",
    "4090",
    "5060",
    "5070",
    "5080",
    "5090",
    "7900",
    "9070",
]

COMPONENT_KEYWORDS: dict[str, list[str]] = {
    "gpu": [
        "4060",
        "4070",
        "4080",
        "4090",
        "5060",
        "5070",
        "5080",
        "5090",
        "7900",
        "9070",
    ],
    "cpu": [
        "AM5",
        "7500F",
        "7600",
        "7700",
        "7800X3D",
        "7900X",
        "7950X",
        "9600X",
        "9700X",
        "9800X3D",
        "9900X",
        "9950X",
        "Core Ultra",
        "265K",
        "285K",
    ],
    "ram": [
        "DDR5",
    ],
    "ssd": [
        "NVMe",
        "M.2 1TB",
        "M.2 2TB",
        "M.2 4TB",
        "2TB",
        "4TB",
        "8TB",
    ],
    "motherboard": [
        "AM5",
        "B650",
        "B850",
        "X670",
        "X870",
        "LGA 1851",
        "Z890",
        "B860",
    ],
}

SEARCH_KEYWORDS: list[str] = PC_KEYWORDS

COMPONENT_LABELS_CZ: dict[str, str] = {
    "gpu": "Grafická karta",
    "cpu": "Procesor",
    "ram": "Operační paměť DDR5",
    "ssd": "NVMe M.2 SSD",
    "motherboard": "Základní deska",
}

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "cs-CZ,cs;q=0.9,en;q=0.8",
}

_NON_NUMERIC_PRICE_RE = re.compile(
    r"(?:zdarma|dohodou|nab[íi]dn[ěe]te|v\s+textu|neuvedena)",
    re.IGNORECASE,
)
_PRICE_DIGITS_RE = re.compile(r"(\d[\d\s\u00a0]{1,10}\d|\d+)")


def parse_price_czk(price_raw: str | None) -> int | None:
    """
    Parse a Czech price string (e.g. '68 990 Kč') into an integer CZK value.
    Returns None for 'Zdarma', 'Dohodou', 'V textu', 'Nabídněte', or empty values.
    """
    if not price_raw:
        return None
    if _NON_NUMERIC_PRICE_RE.search(price_raw):
        return None
    match = _PRICE_DIGITS_RE.search(price_raw)
    if not match:
        return None
    digits = re.sub(r"[\s\u00a0]+", "", match.group(1))
    try:
        val = int(digits)
        return val if val > 0 else None
    except ValueError:
        return None


def is_significant_price_drop(
    kind: str,
    old_price: int | None,
    new_price: int | None,
    was_emailed: bool = False,
) -> bool:
    """
    Return True if `new_price` dropped below `old_price`:
      - Already-emailed profitable deals (`was_emailed=True`): ANY price drop triggers
        re-evaluation and email notification (`new_price < old_price`).
      - Previously non-profitable seen listings:
          * Whole PCs (`kind == 'pc'`): drop >= 1 500 Kč OR >= 5 %
          * Standalone components: drop >= 500 Kč OR >= 5 %
    Listings with `price: null` (Zdarma / Dohodou) are never re-triggered.
    """
    if old_price is None or new_price is None:
        return False
    if old_price <= 0 or new_price <= 0 or new_price >= old_price:
        return False

    if was_emailed:
        return True

    drop = old_price - new_price
    drop_pct = drop / old_price
    min_abs_drop = 1500 if kind == "pc" else 500
    return drop >= min_abs_drop or drop_pct >= 0.05


def is_newly_priced_listing(
    old_price: int | None,
    new_price: int | None,
    outcome: str = "",
    was_emailed: bool = False,
) -> bool:
    """
    Return True when a previously price-less listing (`price: null`, e.g. 'Dohodou')
    that was NOT dropped as junk and NOT already emailed now has a concrete numeric price.
    Allows one-time re-evaluation once the seller adds a real asking price.
    """
    return (
        old_price is None
        and new_price is not None
        and new_price > 0
        and str(outcome or "").lower() != "junk"
        and not was_emailed
    )


@dataclass
class Listing:
    id: str  # e.g. "bazos:227293048" or "aukro:7142423933"
    source: str  # "Bazoš" or "Aukro"
    kind: str  # "pc" or "component"
    title: str
    price_raw: str
    location: str
    url: str
    price_czk: int | None = None
    previous_price_czk: int | None = None
    reeval_reason: str = "new"  # "new", "price_drop", "market_update"
    component_type: str = ""  # "", "gpu", "cpu", "ram", "ssd", "motherboard"
    date_posted: str = ""
    ending_time: str = ""
    is_auction_only: bool = False
    bids_count: int = 0
    description: str = ""
    seller: str = ""
    is_company: bool | None = None
    attributes: dict[str, str] = field(default_factory=dict)
