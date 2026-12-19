from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

from scrapers import Listing

logger = logging.getLogger(__name__)

# Broken / for-parts / defective listings
BROKEN_RE = re.compile(
    r"(?:"
    r"nefunkčn\w*|na\s+d[íi]ly|na\s+nd\b|poškozen\w*|rozbit\w*|vadn[ýáé]\w*|"
    r"artefakt\w*|nejde\s+obraz|bez\s+obrazu|nenab[ěe]hne|nezapne|"
    r"bez\s+j[áa]dra|bez\s+[čc]ipu|bez\s+vram|jen\s+pcb|defektn\w*|"
    r"vyho[řr]el\w*|zkrat\w*|ohnut[éý]\s+pin\w*|k\s+oprav[ěe]|na\s+opravu|"
    r"neotestovan\w*|netestovan\w*"
    r")",
    re.IGNORECASE,
)

# Empty boxes, standalone coolers, waterblocks, cables, brackets, accessories
ACCESSORY_RE = re.compile(
    r"(?:"
    r"(?:pr[áa]zdn[áé]|samotn[áé]|orig\.?|origin[áa]ln[íi])\s+krabic\w*|"
    r"\bjen\s+krabic\w*|\bkrabice\s+od\b|\bbox\s+only\b|"
    r"\bvodn[íi]\s+blok\b|\bwaterblock\b|\bbackplate\b|"
    r"\bdr[žz][áa]k\s+(?:gpu|grafic\w*|karty)\b|"
    r"\bventil[áa]tor[yů]?\s+(?:pro|na|k)\b|\bchladi[čc]\s+(?:pro|na|k|na\s+cpu|na\s+gpu)\b|"
    r"\b(?:samotn[ýé]|n[áa]hradn[íi])\s+chladi[čc]\b|"
    r"\briser\b|\badapt[ée]r\b|\bredukc[ei]\b|\bkabel\w*\b|\bprodlu[žz]k\w*\b|"
    r"\bshroud\b|\bheatsink\b|\bbracket\b|\bpolep\w*\b|\bsamolepk\w*\b|"
    r"\br[áa]me[čc]ek\b|\bextern[íi]\s+box\b|\bdokovac[íi]\s+stanic\w*\b"
    r")",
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
SMALL_RAM_RE = re.compile(r"\b(?:8\s*gb|16\s*gb)\b", re.IGNORECASE)
BIG_RAM_RE = re.compile(r"\b(?:32\s*gb|48\s*gb|64\s*gb|96\s*gb|128\s*gb|2\s*x\s*16|2\s*x\s*32|2\s*x\s*48)\b", re.IGNORECASE)
NVME_RE = re.compile(r"\b(?:nvme|m\.2|pcie|gen\s*[345])\b", re.IGNORECASE)
BIG_SSD_RE = re.compile(r"\b(?:2\s*tb|4\s*tb|8\s*tb|2000\s*gb|4000\s*gb|8000\s*gb)\b", re.IGNORECASE)
HDD_SATA_RE = re.compile(r"\b(?:hdd|plotnov[ýé]|3\.5\"|2\.5\"|sata\s*iii|sata\s*3|nas\s+disk|sas\b)\b", re.IGNORECASE)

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


def matches_target_hardware(kind: str, component_type: str, text: str) -> bool:
    """Return True if an unfiltered category-browse item looks relevant to our target hardware."""
    key = component_type if kind == "component" and component_type else "pc"
    pattern = _TARGET_RELEVANCY_RE.get(key)
    if pattern is None:
        return True
    return bool(pattern.search(text or ""))


def is_long_running_auction(listing: Listing, max_hours: int = 24) -> bool:
    """
    Return True if the listing is an auction-only offer (no Buy Now price)
    that ends more than `max_hours` from now.
    Note: These should be deferred (NOT marked as seen), so they get evaluated
    once they enter the final 24 hours.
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

    if BROKEN_RE.search(text):
        return "broken/for-parts"

    if ACCESSORY_RE.search(title):
        return "accessory/box/cooler"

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
                return "RAM < 32GB"
        elif ctype == "ssd":
            if HDD_SATA_RE.search(title) and not NVME_RE.search(title):
                return "HDD/SATA non-NVMe"
            if not BIG_SSD_RE.search(text) and check_description:
                return "SSD < 2TB"
        elif ctype == "gpu":
            if LAPTOP_RE.search(title):
                return "laptop GPU"
        elif ctype == "motherboard":
            if DDR4_ONLY_RE.search(title) and not DDR5_RE.search(title):
                return "DDR4 motherboard"

    return None


def filter_listings_locally(
    listings: list[Listing],
    max_auction_hours: int = 24,
) -> tuple[list[Listing], list[str], list[str]]:
    """
    Locally filter listings before calling Gemini API.
    Returns:
      - `kept`: listings worth sending to Gemini
      - `junk_ids`: IDs of obvious junk (can be safely marked as seen so we don't re-fetch them)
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
