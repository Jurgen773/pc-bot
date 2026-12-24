"""
Single source of truth for PC-bot hardware scope & rejection patterns.

Imported by:
  - `scrapers/filters.py`    (local pre-filter before Gemini API)
  - `scrapers/classifier.py` (precision-first standalone component statistics)
  - `price_guide.py`         (auto-learning catalog scope gate)

Keeping all out-of-scope patterns here prevents drift between layers
(e.g. external USB SSDs, SATA drives, laptop SO-DIMM, server ECC/EPYC,
or water-cooled custom-loop GPUs slipping past one layer into another).
"""
from __future__ import annotations

import re

# Broken / for-parts / defective listings (always paired with negation guard)
BROKEN_RE = re.compile(
    r"(?:"
    r"\bnefunkčn\w*|\bna\s+d[íi]ly\b|\bna\s+nd\b|\bpoškozen\w*|\brozbit\w*|\bvadn[ýáé]\w*|"
    r"\bartefakt\w*|\bnejde\s+obraz|\bbez\s+obrazu|\bneh[áa]z[íi]\s+obraz|\bnefunguje\w*|"
    r"\bnenab[ěe]hne|\bnezapne|\bpraskl\w*|"
    r"\bbez\s+j[áa]dra|\bbez\s+[čc]ipu|\bbez\s+vram|\bjen\s+pcb\b|\bdefektn\w*|"
    r"\bvyho[řr]el\w*|\bzkrat\w*|\bohnut[éý]\s+pin\w*|\bk\s+oprav[ěe]|\bna\s+opravu|"
    r"\bneotestovan\w*|\bnetestovan\w*|"
    r"\bvyp[áa]len\w*|\bburn[\s-]?in\b|\bmrtv[ýé]\w*\s+pixel\w*|\bpruh\w*\s+(?:na|přes)\s+(?:displej|obrazov|panel)"
    r")",
    re.IGNORECASE,
)

# Czech negation phrases right before a BROKEN_RE match (within ~28 chars)
NEGATION_PREFIX_RE = re.compile(
    r"(?:bez\s+(?:jak[ée]hokoliv\s+|jak[ýáé]\w*\s+)?|"
    r"[žz][áa]dn[ýáé]\w*\s+|"
    r"nen[íi]\s+|nebyl\w*\s+|nem[áa]\s+|"
    r"nejsou\s+|nula\s+|0\s+)$",
    re.IGNORECASE,
)

# Buying / wanted / swap ads
WANTED_TITLE_RE = re.compile(
    r"^\s*(?:koup[íi]m|sh[áa]n[íi]m|popt[áa]v[áa]m|vym[ěe]n[íi]m\s+za)\b",
    re.IGNORECASE,
)
WANTED_ANY_RE = re.compile(
    r"\b(?:koup[íi]m|sh[áa]n[íi]m|popt[áa]v\w*|vym[ěe]n[íi]m|v[ýy]m[ěe]na)\b",
    re.IGNORECASE,
)

# Standalone boxes, coolers, brackets, waterblocks (including Czech inflections like "vodním blokem")
STRICT_ACCESSORY_RE = re.compile(
    r"(?:"
    r"(?:pr[áa]zdn[áé]|samotn[áé]|pouze|orig\.?|origin[áa]ln[íi])\s+krabic\w*|"
    r"\bjen\s+krabic\w*|\bkrabice\s+od\b|\bbox\s+only\b|"
    r"\bvodn\w*\s+blok\w*|\bwater\s*block\w*|\bbackplate\b|"
    r"\bdr[žz][áa]k\s+(?:gpu|grafic\w*|karty)\b|"
    r"\bventil[áa]tor[yů]?\s+(?:pro|na|k)\b|\bchladi[čc]\s+(?:pro|na|k|na\s+cpu|na\s+gpu)\b|"
    r"\b(?:samotn[ýé]|n[áa]hradn[íi])\s+chladi[čc]\b|"
    r"\briser\b|\bshroud\b|\bheatsink\b|\bbracket\b|\bpolep\w*\b|\bsamolepk\w*\b|"
    r"\br[áa]me[čc]ek\b|\bextern[íi]\s+box\b|\bdokovac[íi]\s+stanic\w*\b"
    r")",
    re.IGNORECASE,
)

# Soft cable/adapter accessories — only reject when no target HW is present in title
SOFT_ACCESSORY_RE = re.compile(
    r"(?:\badapt[ée]r\b|\bredukc[ei]\b|\bkabel\w*\b|\bprodlu[žz]k\w*\b)",
    re.IGNORECASE,
)

# Custom-loop water-cooled GPU editions (no air cooler — distort normal GPU resale stats)
CUSTOM_LOOP_GPU_RE = re.compile(
    r"(?:\bvodn\w*\s+blok\w*|\bwater\s*block\w*|\bfrostbite\b|\bhydro\s*copper\b|"
    r"\bliquid\s*devil\b|\bwaterforce\s*wb\b|\baqua\s*oc\b)",
    re.IGNORECASE,
)

# Monitor accessories, mounts, stands, TVs, projectors (must NEVER pollute monitor price stats)
MONITOR_NON_DISPLAY_RE = re.compile(
    r"(?:"
    r"\bdr[žz][áa]k\b|\brameno\b|\bstojan\w*\b|\bpodstav(?:ec|c\w*)\b|\bnoha\s+(?:k|pro|od)\b|"
    r"\bvesa\s+(?:adapt[ée]r|dr[žz][áa]k|rameno)\b|\bzdroj\s+(?:k|pro|na)\s+monitor|"
    r"\bfiltr\s+soukrom|\bochrann[áé]\s+(?:skl|f[óo]li)|"
    r"\bteleviz\w*\b|\bsmart\s*tv\b|\bprojektor\w*\b|\btablet\w*\b|\bipad\b|"
    r"\bkalibr[áa]tor\b|\blampi[čc]k\w*\s+na\s+monitor|\blightbar\b|\bscreenbar\b"
    r")",
    re.IGNORECASE,
)

# Out-of-scope form factors / platforms
DDR4_ONLY_RE = re.compile(r"\bddr[234]\b", re.IGNORECASE)
DDR5_RE = re.compile(r"\bddr5\b", re.IGNORECASE)
LAPTOP_RE = re.compile(r"\b(?:notebook\w*|laptop\w*|so[\s-]?dimm|sodimm)\b", re.IGNORECASE)
SERVER_HW_RE = re.compile(
    r"\b(?:rdimm|lrdimm|registered\s+ecc|serverov[áéý]\w*|\becc\b|\bepyc\b|\bxeon\b|\bthreadripper\b|"
    r"ryzen\s*\d?\s*pro\b|quadro\b|rtx\s*[a23456]000\s*ada\b|radeon\s*(?:ai\s*)?pro\b|workstation\b)\b",
    re.IGNORECASE,
)
SERVER_RAM_RE = re.compile(r"\b(?:rdimm|lrdimm|registered\s+ecc|serverov[áéý]\w*|\becc\b)\b", re.IGNORECASE)

# Non-NVMe storage: HDD, 2.5"/3.5" SATA, SAS, AND external/portable USB SSDs
NVME_RE = re.compile(r"\b(?:nvme|m\.?2|pcie|gen\s*[345])\b", re.IGNORECASE)
EXTERNAL_USB_SSD_RE = re.compile(
    r"(?:\bextern[íi]\w*|\bportable\b|\bp[řr]enosn[ýáé]\w*|\busb[\s-]?[c3]\b|"
    r"\bsamsung\s+t[579]\b|\bcrucial\s+x(?:6|8|9|10)\b|\bsandisk\s+extreme\s+portable\b|"
    r"\bwd\s+my\s+passport\b|\bkingston\s+xs\d{3,4}\b|\blacie\b)",
    re.IGNORECASE,
)
NON_NVME_STORAGE_RE = re.compile(
    r"(?:\bhdd\b|\bplotnov[ýé]\w*|\b3[.,]5(?:\"|''|\s*palc)|\b2[.,]5(?:\"|''|\s*palc)|"
    r"\bsata(?:\s*(?:iii|3|ii|2|ssd))?\b|\bnas\s+disk\w*|\bsas\b|\bqvo\b)",
    re.IGNORECASE,
)

# Structural multi-item '+' bundle guard for standalone component statistics:
# Any "Item A + Item B" is a multi-item bundle UNLESS the right side starts with
# benign packaging/warranty/attribute words (e.g. "+ krabice", "+ záruka", "+ WiFi").
_BENIGN_PLUS_RHS_RE = re.compile(
    r"^\s*(?:krabic\w*|orig\w*\s+krabic\w*|balen[íi]|kompletn[íi]\s+balen[íi]|"
    r"z[áa]ruk\w*|faktur\w*|doklad\w*|u[čc]tenk\w*|paragon\w*|"
    r"wifi|wi-?fi|bt\b|bluetooth|ant[ée]n\w*|podp[ěe]r\w*|dr[žz][áa]k\w*|"
    r"kabel\w*|adapt[ée]r\w*|redukc\w*|past\w*|rgb\b|argb\b|"
    r"doprav\w*|po[šs]tovn\w*|zdarma|bonus\w*|hra\b|hry\b|k[óo]d\b|voucher\w*)",
    re.IGNORECASE,
)
_PLUS_CONNECTOR_RE = re.compile(r"\s+\+\s+")


def has_real_broken_mention(text: str) -> bool:
    """
    Return True if `text` contains a genuine broken/damaged/for-parts keyword
    that is NOT preceded by a Czech negation ('bez poškození', 'žádné vadné', etc.).
    """
    for m in BROKEN_RE.finditer(text or ""):
        start = m.start()
        prefix = text[max(0, start - 28) : start]
        if NEGATION_PREFIX_RE.search(prefix):
            continue
        return True
    return False


def is_external_or_non_nvme_ssd(text: str) -> bool:
    """Return True if a storage title describes an external USB SSD, 2.5\" SATA SSD, or HDD."""
    if not text:
        return False
    if EXTERNAL_USB_SSD_RE.search(text):
        return True
    if NON_NVME_STORAGE_RE.search(text) and not NVME_RE.search(text):
        return True
    return False


def has_structural_bundle_plus(title: str) -> bool:
    """
    Detect standalone titles like 'Ryzen 7 9800X3D + NZXT Kraken' or
    'ASRock B850 + Arctic Freezer + skříň' without chasing brand names,
    while allowing benign '+ krabice', '+ záruka', '+ WiFi', 'Nitro+', '80+'.
    """
    if not title or " + " not in title:
        return False
    for m in _PLUS_CONNECTOR_RE.finditer(title):
        rhs = title[m.end() :]
        if not _BENIGN_PLUS_RHS_RE.search(rhs):
            return True
    return False


def is_in_price_guide_scope(name: str, category: str) -> bool:
    """
    Scope gate for `price_guide.py` auto-discovery (`merge_discovered_prices`):
    rejects out-of-scope hardware (SO-DIMM, SATA, external USB SSDs, server ECC/EPYC/Xeon)
    so `market_prices.json` stays clean and focused on desktop target hardware.
    """
    if not name or not name.strip():
        return False
    cat = (category or "").strip().lower()
    if LAPTOP_RE.search(name):
        return False
    if SERVER_HW_RE.search(name):
        return False
    if cat == "ssd" and is_external_or_non_nvme_ssd(name):
        return False
    if cat == "ram" and (DDR4_ONLY_RE.search(name) and not DDR5_RE.search(name)):
        return False
    if CUSTOM_LOOP_GPU_RE.search(name):
        return False
    if cat == "monitor" and MONITOR_NON_DISPLAY_RE.search(name):
        return False
    return True
