from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

from scrapers import Listing
from scrapers.policy import (
    CUSTOM_LOOP_GPU_RE,
    DDR4_ONLY_RE,
    DDR5_RE,
    LAPTOP_RE,
    SERVER_RAM_RE,
    SOFT_ACCESSORY_RE,
    STRICT_ACCESSORY_RE,
    WANTED_TITLE_RE,
    has_real_broken_mention,
    is_external_or_non_nvme_ssd,
)

logger = logging.getLogger(__name__)

# Backwards-compatible alias for any external callers
ACCESSORY_RE = STRICT_ACCESSORY_RE

SMALL_RAM_RE = re.compile(r"(?<![x×])\b(?:4|8)\s*gb\b", re.IGNORECASE)
SODIMM_RE = re.compile(r"\b(?:so[\s-]?dimm|sodimm)\b", re.IGNORECASE)
BIG_RAM_RE = re.compile(
    r"\b(?:16\s*gb|24\s*gb|32\s*gb|48\s*gb|64\s*gb|96\s*gb|128\s*gb|"
    r"2\s*[x×]\s*8|2\s*[x×]\s*16|2\s*[x×]\s*24|2\s*[x×]\s*32|2\s*[x×]\s*48|"
    r"4\s*[x×]\s*8|4\s*[x×]\s*16|4\s*[x×]\s*24|4\s*[x×]\s*32)\b",
    re.IGNORECASE,
)
BIG_SSD_RE = re.compile(
    r"\b(?:1(?:[.,]0)?\s*tb|1[.,]92\s*tb|2(?:[.,]0)?\s*tb|3[.,]84\s*tb|4(?:[.,]0)?\s*tb|7[.,]68\s*tb|8(?:[.,]0)?\s*tb|"
    r"960\s*gb|1\s*000\s*gb|1024\s*gb|1920\s*gb|2\s*000\s*gb|2048\s*gb|3840\s*gb|4\s*000\s*gb|4096\s*gb|8\s*000\s*gb)\b",
    re.IGNORECASE,
)

# Strictly negative denylist for standalone CPU category ONLY — rejects 100% proven non-target items
# (auto parts matching "265KM" horsepower & ancient Intel LGA 775/1151/1200/Core 2 Duo CPUs)
# without EVER rejecting modern AMD/Intel shorthand or typos like "AMD 7600" or "Rizen 7800 X3D".
_CPU_AUTO_PART_RE = re.compile(
    r"(?:\b\d{2,3}\s*km\b.*(?:audi|bmw|mercedes|volkswagen|\bvw\b|[šs]koda|passat|golf|octavia|suv|kombi)|"
    r"(?:audi|bmw|mercedes|volkswagen|\bvw\b|[šs]koda).*\b\d{2,3}\s*km\b|"
    r"teleskopick[ýy]\s+v[áa]lec|t[ěe]hlice|n[áa]razn[íi]k|brzdov[ýé]\s+t[řr]men|"
    r"klimatiza[čc]n[íi]\s+kompresor|vst[řr]ikova[čc]|setrva[čc]n[íi]k|n[áa]dr[žz]ka\s+ost[řr]ikova|"
    r"sac[íi]\s+kolektor|z[áa]v[ěe]s\s+v[íi]ka|[řr]adic[íi]\s+p[áa]ka|n[áa]doba\s+scr|injektor\s+scr)",
    re.IGNORECASE,
)
_CPU_ANCIENT_PLATFORM_RE = re.compile(
    r"(?:core\s*2\s*(?:duo|quad)|"
    r"\b(?:lga|socket|sc\.?)\s*(?:775|1150|1151|1155|1156|1200|am3\+?|fm2\+?)\b|"
    r"\bfclga\s*(?:1150|1151|1155|1200)\b|"
    r"\b(?:kaby\s*lake|coffee\s*lake|skylake|haswell|ivy\s*bridge|sandy\s*bridge)\b|"
    r"\bi[3579][\s-]*(?:[2-9]\d{3}|1[01]\d{3})[a-z]{0,2}\b|"
    r"\b[etq][6789]\d{3}\b)",
    re.IGNORECASE,
)

# Relevancy patterns used for unfiltered fresh category browse feeds
_TARGET_RELEVANCY_RE: dict[str, re.Pattern[str]] = {
    "pc": re.compile(
        r"(?:ddr5|am5|4060|4070|4080|4090|5060|5070|5080|5090|7900\s*xt|9070|"
        r"7500\s*f|7600|7700|7800\s*x3d|7900\s*x|7950\s*x|9600\s*x|9700\s*x|9800\s*x3d|9900\s*x|9950\s*x|"
        r"core\s*ultra|ultra\s*[579]|245\s*k|265\s*k|285\s*k|"
        r"hern[íi]\s*(?:pc|po[čc][íi]ta[čc]|sestav\w*|set)|gaming\s*(?:pc|set|sestav\w*)|"
        r"pc\s+sestav\w*|polosestav\w*|workstation)",
        re.IGNORECASE,
    ),
    "gpu": re.compile(r"(?:4060|4070|4080|4090|5060|5070|5080|5090|7900\s*xt|7900\s*xtx|9070)", re.IGNORECASE),
    "cpu": re.compile(
        r"(?:am5|7500\s*f|7600|7700|7800\s*x3d|7900\s*x|7950\s*x|8400\s*f|8600\s*g|8700\s*[fg]|"
        r"9600|9700|9800\s*x3d|9900\s*x|9950\s*x|"
        r"core\s*ultra|ultra\s*[579]|245\s*k|265\s*k|285\s*k|lga\s*1851)",
        re.IGNORECASE,
    ),
    "ram": re.compile(r"\bddr5\b", re.IGNORECASE),
    "ssd": re.compile(r"(?:nvme|m\.2|990\s*pro|980\s*pro|sn850|kc3000|fury\s*renegade|t500|p41|lexar\s*nm)", re.IGNORECASE),
    "motherboard": re.compile(r"(?:am5|b650|b850|x670|x870|lga\s*1851|z890|b860)", re.IGNORECASE),
}

_ANY_HARDWARE_RE = re.compile(
    r"(?:4060|4070|4080|4090|5060|5070|5080|5090|7900\s*xt|9070|ryzen|core\s*ultra|ddr5|nvme|b650|b850|x670|x870|z890|hern[íi]\s*(?:pc|po[čc][íi]ta[čc]))",
    re.IGNORECASE,
)


def matches_target_hardware(kind: str, component_type: str, text: str) -> bool:
    """Return True if an unfiltered category-browse item looks relevant to our target hardware."""
    key = component_type if kind == "component" and component_type else "pc"
    pattern = _TARGET_RELEVANCY_RE.get(key)
    if pattern is None:
        return True
    return bool(pattern.search(text or ""))


def is_long_running_auction(listing: Listing, max_hours: int = 15) -> bool:
    """
    Return True if the listing is an auction-only offer (no Buy Now price)
    that ends more than `max_hours` from now.
    """
    if not listing.is_auction_only or not listing.ending_time:
        return False

    try:
        end_dt = datetime.fromisoformat(listing.ending_time.replace("Z", "+00:00"))
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        return (end_dt - now) > timedelta(hours=max_hours)
    except ValueError:
        return False


def get_junk_reason(listing: Listing, check_description: bool = False) -> str | None:
    """
    Return a short reason string if the listing is obvious junk/out-of-scope,
    using the unified rules in `scrapers/policy.py`, or None if it passes.
    """
    title = listing.title or ""
    text = f"{title}\n{listing.description}" if check_description and listing.description else title

    if WANTED_TITLE_RE.search(title):
        return "wanted/buying ad"

    # Only filter obvious broken/for-parts listings when explicitly stated in the TITLE;
    # leave nuanced description analysis to Phase 1/2 AI.
    if has_real_broken_mention(title):
        return "broken/for-parts"

    if STRICT_ACCESSORY_RE.search(title):
        return "accessory/box/cooler"

    if SOFT_ACCESSORY_RE.search(title) and not _ANY_HARDWARE_RE.search(title):
        return "cable/adapter accessory"

    if listing.kind == "pc":
        if LAPTOP_RE.search(title):
            return "laptop/notebook"
        if DDR4_ONLY_RE.search(title) and not DDR5_RE.search(title):
            return "DDR4 PC"

    elif listing.kind == "component":
        ctype = listing.component_type
        if ctype == "ram":
            # In descriptions, only hard-reject unambiguous SO-DIMM; leave nuanced prose
            # (e.g. "přecházím na notebook" or reseller footers) to Phase 1 AI!
            if LAPTOP_RE.search(title) or SODIMM_RE.search(text) or SERVER_RAM_RE.search(title):
                return "laptop/server RAM"
            if DDR4_ONLY_RE.search(title) and not DDR5_RE.search(title):
                return "DDR4 RAM"
            if SMALL_RAM_RE.search(title) and not BIG_RAM_RE.search(title):
                return "RAM < 16GB"
        elif ctype == "ssd":
            if is_external_or_non_nvme_ssd(title):
                return "HDD/SATA/external non-NVMe"
            if not BIG_SSD_RE.search(text) and check_description:
                return "SSD < 1TB"
        elif ctype == "gpu":
            if LAPTOP_RE.search(title):
                return "laptop GPU"
            if CUSTOM_LOOP_GPU_RE.search(title):
                return "custom-loop waterblock GPU"
        elif ctype == "cpu":
            if _CPU_AUTO_PART_RE.search(title):
                return "non-PC auto part"
            if _CPU_ANCIENT_PLATFORM_RE.search(title):
                return "legacy pre-AM5/LGA1700 CPU"
        elif ctype == "motherboard":
            if DDR4_ONLY_RE.search(title) and not DDR5_RE.search(title):
                return "DDR4 motherboard"

    return None


def filter_listings_locally(
    listings: list[Listing],
    max_auction_hours: int = 15,
) -> tuple[list[Listing], list[str], list[str]]:
    """
    Locally filter listings before calling Gemini API.
    Returns:
      - `kept`: listings worth sending to Gemini
      - `junk_ids`: IDs of obvious junk (can be safely marked as seen)
      - `deferred_ids`: IDs of >max_auction_hours auctions (must NOT be marked as seen yet)
    """
    kept: list[Listing] = []
    junk_ids: list[str] = []
    deferred_ids: list[str] = []

    for item in listings:
        if is_long_running_auction(item, max_hours=max_auction_hours):
            logger.debug("Deferred >%dh auction: %s (%s)", max_auction_hours, item.id, item.title)
            deferred_ids.append(item.id)
            continue

        reason = get_junk_reason(item, check_description=True)
        if reason:
            logger.debug("Filtered junk (%s): %s (%s)", reason, item.id, item.title)
            junk_ids.append(item.id)
            continue

        kept.append(item)

    logger.info(
        "Local pre-filter: kept=%d, junk_dropped=%d, deferred_auctions=%d",
        len(kept),
        len(junk_ids),
        len(deferred_ids),
    )
    return kept, junk_ids, deferred_ids
