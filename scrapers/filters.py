from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

from scrapers import Listing

logger = logging.getLogger(__name__)

# Broken / for-parts / defective listings
# Uses negative lookbehind / context check so Czech negations ("bez poškození",
# "žádné vadné", "bez artefaktů", "nepoškozený", "není poškozen") never trigger!
BROKEN_RE = re.compile(
    r"(?:"
    r"\bnefunkčn\w*|\bna\s+d[íi]ly\b|\bna\s+nd\b|\bpoškozen\w*|\brozbit\w*|\bvadn[ýáé]\w*|"
    r"\bartefakt\w*|\bnejde\s+obraz|\bbez\s+obrazu|\bnenab[ěe]hne|\bnezapne|"
    r"\bbez\s+j[áa]dra|\bbez\s+[čc]ipu|\bbez\s+vram|\bjen\s+pcb\b|\bdefektn\w*|"
    r"\bvyho[řr]el\w*|\bzkrat\w*|\bohnut[éý]\s+pin\w*|\bk\s+oprav[ěe]|\bna\s+opravu|"
    r"\bneotestovan\w*|\bnetestovan\w*"
    r")",
    re.IGNORECASE,
)

# Negation phrases right before a BROKEN_RE match (within ~25 chars before the match)
_NEGATION_PREFIX_RE = re.compile(
    r"(?:bez\s+(?:jak[ée]hokoliv\s+|jak[ýáé]\w*\s+)?|"
    r"[žz][áa]dn[ýáé]\w*\s+|"
    r"nen[íi]\s+|nebyl\w*\s+|nem[áa]\s+|"
    r"nejsou\s+|nula\s+|0\s+)$",
    re.IGNORECASE,
)

# Strict standalone-box / waterblock / cooler accessories (always junk in title)
STRICT_ACCESSORY_RE = re.compile(
    r"(?:"
    r"(?:pr[áa]zdn[áé]|samotn[áé]|orig\.?|origin[áa]ln[íi])\s+krabic\w*|"
    r"\bjen\s+krabic\w*|\bkrabice\s+od\b|\bbox\s+only\b|"
    r"\bvodn[íi]\s+blok\b|\bwaterblock\b|\bbackplate\b|"
    r"\bdr[žz][áa]k\s+(?:gpu|grafic\w*|karty)\b|"
    r"\bventil[áa]tor[yů]?\s+(?:pro|na|k)\b|\bchladi[čc]\s+(?:pro|na|k|na\s+cpu|na\s+gpu)\b|"
    r"\b(?:samotn[ýé]|n[áa]hradn[íi])\s+chladi[čc]\b|"
    r"\briser\b|\bshroud\b|\bheatsink\b|\bbracket\b|\bpolep\w*\b|\bsamolepk\w*\b|"
    r"\br[áa]me[čc]ek\b|\bextern[íi]\s+box\b|\bdokovac[íi]\s+stanic\w*\b"
    r")",
    re.IGNORECASE,
)
ACCESSORY_RE = STRICT_ACCESSORY_RE

# Soft accessories (cables, adapters, extensions) — only reject if title does NOT mention target hardware
# (so "RTX 4080 + 12VHPWR adaptér" or "Herní PC + kabely" is NOT wrongly dropped!)
SOFT_ACCESSORY_RE = re.compile(
    r"(?:\badapt[ée]r\b|\bredukc[ei]\b|\bkabel\w*\b|\bprodlu[žz]k\w*\b)",
    re.IGNORECASE,
)

# Buying / wanted ads instead of selling
WANTED_RE = re.compile(
    r"^\s*(?:koup[íi]m|sh[áa]n[íi]m|popt[áa]v[áa]m|vym[ěe]n[íi]m\s+za)\b",
    re.IGNORECASE,
)

# Category-specific obvious junk
DDR4_ONLY_RE = re.compile(r"\bddr[234]\b", re.IGNORECASE)
DDR5_RE = re.compile(r"\bddr5\b", re.IGNORECASE)
LAPTOP_RE = re.compile(r"\b(?:notebook\w*|laptop\w*|so-?dimm|sodimm)\b", re.IGNORECASE)
SERVER_RAM_RE = re.compile(r"\b(?:rdimm|lrdimm|registered\s+ecc|serverov[áé])\b", re.IGNORECASE)
SMALL_RAM_RE = re.compile(r"(?<!x)\b(?:4|8)\s*gb\b", re.IGNORECASE)
BIG_RAM_RE = re.compile(
    r"\b(?:16\s*gb|24\s*gb|32\s*gb|48\s*gb|64\s*gb|96\s*gb|128\s*gb|"
    r"2\s*x\s*8|2\s*x\s*16|2\s*x\s*24|2\s*x\s*32|2\s*x\s*48|"
    r"4\s*x\s*8|4\s*x\s*16|4\s*x\s*24|4\s*x\s*32)\b",
    re.IGNORECASE,
)
NVME_RE = re.compile(r"\b(?:nvme|m\.2|pcie|gen\s*[345])\b", re.IGNORECASE)
BIG_SSD_RE = re.compile(
    r"\b(?:1\s*tb|1[.,]92\s*tb|2\s*tb|3[.,]84\s*tb|4\s*tb|7[.,]68\s*tb|8\s*tb|"
    r"960\s*gb|1000\s*gb|1024\s*gb|1920\s*gb|2000\s*gb|2048\s*gb|3840\s*gb|4000\s*gb|4096\s*gb|8000\s*gb)\b",
    re.IGNORECASE,
)
HDD_SATA_RE = re.compile(
    r"(?:\bhdd\b|\bplotnov[ýé]\w*|\b3[.,]5(?:\"|''|\s*palc)|\b2[.,]5(?:\"|''|\s*palc)|"
    r"\bsata\s*iii\b|\bsata\s*3\b|\bnas\s+disk\w*|\bsas\b)",
    re.IGNORECASE,
)

# Relevancy patterns used for unfiltered fresh category browse feeds
_TARGET_RELEVANCY_RE: dict[str, re.Pattern[str]] = {
    "pc": re.compile(
        r"(?:ddr5|am5|4070|4080|4090|5070|5080|5090|7900\s*xt|9070|"
        r"7500f|7600|7700|7800x3d|7900x|7950x|9600x|9700x|9800x3d|9900x|9950x|"
        r"core\s*ultra|245k|265k|285k|hern[íi]\s*pc)",
        re.IGNORECASE,
    ),
    "gpu": re.compile(r"(?:4070|4080|4090|5070|5080|5090|7900\s*xt|7900\s*xtx|9070)", re.IGNORECASE),
    "cpu": re.compile(
        r"(?:am5|7500f|7600|7700|7800x3d|7900x|7950x|9600|9700|9800x3d|9900x|9950x|"
        r"core\s*ultra|245k|265k|285k|lga\s*1851)",
        re.IGNORECASE,
    ),
    "ram": re.compile(r"\bddr5\b", re.IGNORECASE),
    "ssd": re.compile(r"(?:nvme|m\.2|990\s*pro|980\s*pro|sn850|kc3000|fury\s*renegade|t500|p41|lexar\s*nm)", re.IGNORECASE),
    "motherboard": re.compile(r"(?:am5|b650|b850|x670|x870|lga\s*1851|z890|b860)", re.IGNORECASE),
}

_ANY_HARDWARE_RE = re.compile(
    r"(?:4070|4080|4090|5070|5080|5090|7900\s*xt|9070|ryzen|core\s*ultra|ddr5|nvme|b650|b850|x670|x870|z890|hern[íi]\s*pc)",
    re.IGNORECASE,
)


def _has_real_broken_mention(text: str) -> bool:
    """
    Return True if `text` contains a genuine broken/damaged/for-parts keyword
    that is NOT preceded by a Czech negation like 'bez poškození', 'žádné vadné',
    'bez artefaktů', 'není poškozen'.
    """
    for m in BROKEN_RE.finditer(text):
        start = m.start()
        prefix = text[max(0, start - 28) : start]
        if _NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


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
    Return a short reason string if the listing is obvious junk/irrelevant,
    or None if it passes local pre-filtering.
    """
    title = listing.title or ""
    text = f"{title}\n{listing.description}" if check_description and listing.description else title

    if WANTED_RE.search(title):
        return "wanted/buying ad"

    # Only filter obvious broken/for-parts listings when explicitly stated in the TITLE;
    # leave nuanced description analysis (e.g. "krabice lehce poškozená, karta 100% funkční") to Phase 1 AI.
    if _has_real_broken_mention(title):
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
            if LAPTOP_RE.search(text) or SERVER_RAM_RE.search(title):
                return "laptop/server RAM"
            if DDR4_ONLY_RE.search(title) and not DDR5_RE.search(title):
                return "DDR4 RAM"
            if SMALL_RAM_RE.search(title) and not BIG_RAM_RE.search(title):
                return "RAM < 16GB"
        elif ctype == "ssd":
            if HDD_SATA_RE.search(title) and not NVME_RE.search(title):
                return "HDD/SATA non-NVMe"
            if not BIG_SSD_RE.search(text) and check_description:
                return "SSD < 1TB"
        elif ctype == "gpu":
            if LAPTOP_RE.search(title):
                return "laptop GPU"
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
      - `deferred_ids`: IDs of >24h auctions (must NOT be marked as seen yet)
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
