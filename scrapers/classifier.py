from __future__ import annotations

import math
import re
from dataclasses import dataclass

from scrapers.policy import (
    CUSTOM_LOOP_GPU_RE,
    DDR4_ONLY_RE,
    LAPTOP_RE,
    MONITOR_NON_DISPLAY_RE,
    SERVER_RAM_RE,
    STRICT_ACCESSORY_RE,
    WANTED_ANY_RE,
    has_real_broken_mention,
    has_structural_bundle_plus,
    is_external_or_non_nvme_ssd,
)

# Extra precision-first rejection patterns specific to standalone price statistics
# (refurbished, multi-component PC/combo titles, coolers/fans, etc.)
_STATS_EXTRA_REJECT_RE = re.compile(
    r"(?:"
    r"\brepas\w*|chladi[čc]|ventil[áa]tor|v[ěe]tr[áa]k|"
    r"redukce|adapt[ée]r|dr[žz][áa]k|stoj[áa]nek|"
    r"\bkombo\b|\bbundle\b|\bset\b|sestav[auy]|hern[íi]\s+pc|stoln[íi]\s+pc|po[čc][íi]ta[čc]|"
    r"s\s+deskou|v[čc]etn[ěe]\s+desky|\+\s*(?:deska|cpu|ram|ssd|procesor|pam[ěe][ťt]|gpu|grafik|chladi[čc]|sk[řr][íi][ňn]|zdroj|aio|kraken|freezer)"
    r")",
    re.IGNORECASE,
)

# Ordered from most specific to least specific; all patterns checked to enforce
# single-model guard (if >= 2 distinct models appear in one title, reject).
_GPU_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("RTX 4060 Ti 16GB", re.compile(r"(?=.*\b4060\s*ti\b)(?=.*\b16\s*g(?:b)?\b)(?!.*\b8\s*g(?:b)?\b)", re.IGNORECASE)),
    ("RTX 4060 Ti 8GB", re.compile(r"(?=.*\b4060\s*ti\b)(?=.*\b8\s*g(?:b)?\b)(?!.*\b16\s*g(?:b)?\b)", re.IGNORECASE)),
    ("RTX 4060 8GB", re.compile(r"\b4060(?!\s*(?:ti\b|super|s\b))\b", re.IGNORECASE)),
    ("RTX 4070 Ti Super 16GB", re.compile(r"\b4070\s*ti\s*super\b", re.IGNORECASE)),
    ("RTX 4070 Ti 12GB", re.compile(r"\b4070\s*ti(?!\s*super)\b", re.IGNORECASE)),
    ("RTX 4070 Super 12GB", re.compile(r"\b4070\s*(?:super|s)(?!\s*ti)\b", re.IGNORECASE)),
    ("RTX 4070 12GB", re.compile(r"\b4070(?!\s*(?:ti\b|super|s\b))\b", re.IGNORECASE)),
    ("RTX 4080 Super 16GB", re.compile(r"\b4080\s*(?:super|s)\b", re.IGNORECASE)),
    ("RTX 4080 16GB", re.compile(r"\b4080(?!\s*(?:super|s\b|ti\b))\b", re.IGNORECASE)),
    ("RTX 4090 24GB", re.compile(r"\b4090\b", re.IGNORECASE)),
    ("RTX 5060 Ti 16GB", re.compile(r"(?=.*\b5060\s*ti\b)(?=.*\b16\s*g(?:b)?\b)(?!.*\b8\s*g(?:b)?\b)", re.IGNORECASE)),
    ("RTX 5060 Ti 8GB", re.compile(r"(?=.*\b5060\s*ti\b)(?=.*\b8\s*g(?:b)?\b)(?!.*\b16\s*g(?:b)?\b)", re.IGNORECASE)),
    ("RTX 5060 8GB", re.compile(r"\b5060(?!\s*(?:ti\b|super|s\b))\b", re.IGNORECASE)),
    ("RTX 5070 Ti 16GB", re.compile(r"\b5070\s*ti\b", re.IGNORECASE)),
    ("RTX 5070 12GB", re.compile(r"\b5070(?!\s*(?:ti\b|super|s\b))\b", re.IGNORECASE)),
    ("RTX 5080 16GB", re.compile(r"\b5080(?!\s*(?:ti\b|super))\b", re.IGNORECASE)),
    ("RTX 5090 32GB", re.compile(r"\b5090\b", re.IGNORECASE)),
    ("RX 7900 XTX 24GB", re.compile(r"\b7900\s*xtx\b", re.IGNORECASE)),
    ("RX 7900 XT 20GB", re.compile(r"\b7900\s*xt(?!x)\b", re.IGNORECASE)),
    ("RX 9070 XT 16GB", re.compile(r"\b9070\s*xt\b", re.IGNORECASE)),
    ("RX 9070 16GB", re.compile(r"\b9070(?!\s*xt)\b", re.IGNORECASE)),
]

# Also detect non-target RTX/RX GPUs mentioned alongside a target GPU (e.g. "vyměním 4080 za 3090")
_ANY_OTHER_GPU_RE = re.compile(
    r"\b(?:rtx|gtx|rx)\s*(?:3060|3070|3080|3090|6700|6800|6900|6950|7600|7700|7800|9060)\b",
    re.IGNORECASE,
)

_CPU_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("Ryzen 9 9950X3D", re.compile(r"\b9950\s*x3d\b", re.IGNORECASE)),
    ("Ryzen 9 9950X", re.compile(r"\b9950\s*x(?!3d)\b", re.IGNORECASE)),
    ("Ryzen 9 9900X", re.compile(r"\b9900\s*x(?!3d)\b", re.IGNORECASE)),
    ("Ryzen 7 9800X3D", re.compile(r"\b9800\s*x3d\b", re.IGNORECASE)),
    ("Ryzen 7 9700X", re.compile(r"\b9700\s*x\b", re.IGNORECASE)),
    ("Ryzen 5 9600X", re.compile(r"\b9600\s*x\b", re.IGNORECASE)),
    ("Ryzen 9 7950X3D", re.compile(r"\b7950\s*x3d\b", re.IGNORECASE)),
    ("Ryzen 9 7950X", re.compile(r"\b7950\s*x(?!3d)\b", re.IGNORECASE)),
    ("Ryzen 9 7900X3D", re.compile(r"\b7900\s*x3d\b", re.IGNORECASE)),
    ("Ryzen 9 7900 / 7900X", re.compile(r"\b7900\s*x?(?!\s*(?:3d|xt|xtx))\b", re.IGNORECASE)),
    ("Ryzen 7 7800X3D", re.compile(r"\b7800\s*x3d\b", re.IGNORECASE)),
    ("Ryzen 7 7700 / 7700X", re.compile(r"\b7700\s*x?(?!\s*xt)\b", re.IGNORECASE)),
    ("Ryzen 5 7500F / 7600 / 7600X", re.compile(r"\b(?:7500\s*f|7600\s*x?(?!\s*xt))\b", re.IGNORECASE)),
    ("Intel Core Ultra 9 285K", re.compile(r"\b(?:ultra\s*9\s*)?285\s*k(?:f)?\b", re.IGNORECASE)),
    ("Intel Core Ultra 7 265K / 265KF", re.compile(r"\b(?:ultra\s*7\s*)?265\s*k(?:f)?\b", re.IGNORECASE)),
    ("Intel Core Ultra 5 245K / 245KF", re.compile(r"\b(?:ultra\s*5\s*)?245\s*k(?:f)?\b", re.IGNORECASE)),
]

_CPU_CONTEXT_RE = re.compile(r"\b(?:ryzen|amd|am5|procesor|cpu|core\s+ultra|intel|lga\s*1851)\b", re.IGNORECASE)
_GPU_CONTEXT_RE = re.compile(r"\b(?:rtx|geforce|radeon|rx\s*\d{4}|gpu|grafick[áa])\b", re.IGNORECASE)

# Explicit SSD model whitelists (so unknown SSD titles NEVER pollute QLC or 3D TLC buckets)
_SSD_TLC_MODELS_RE = re.compile(
    r"(?:990\s*pro|990\s*evo|980\s*pro|9100\s*pro|sn850x|sn850\b|sn770|kc3000|"
    r"fury\s*renegade|nm790|crucial\s*t500|crucial\s*t705|\bt500\b|\bt705\b|"
    r"p44\s*pro|p41\s*platinum|firecuda\s*530|legend\s*960|vp4300|exceria\s*pro)",
    re.IGNORECASE,
)
_SSD_QLC_MODELS_RE = re.compile(
    r"(?:\bnv2\b|\bnv3\b|legend\s*800|legend\s*860|legend\s*710|crucial\s*p3|"
    r"\bp3\s*plus\b|wd\s*green|sn350|sn3000|\bud90\b|\bmp600\s*core\b)",
    re.IGNORECASE,
)

# DDR5 speed tier (6000+ MHz sweet-spot/high-speed vs <=5600 MHz / unspecified)
_DDR5_FAST_SPEED_RE = re.compile(
    r"\b(?:6000|6200|6400|6600|6800|7000|7200|7400|7600|7800|8000|8200|8400)\s*(?:mhz|mt/s)?\b",
    re.IGNORECASE,
)

# Chipset & tier patterns for motherboards (matches price_guide.py 4 AM5 tiers 1:1)
_MB_AM5_ENTRY_RE = re.compile(r"\b(?:a620m?|b650m|b840m?|hdv/m\.?2|ds3h|s2h)\b", re.IGNORECASE)
_MB_AM5_MID_RE = re.compile(r"\b(?:b650e?|b850m?)\b", re.IGNORECASE)
_MB_AM5_HIGH_RE = re.compile(r"\b(?:x670e?|x870e?)\b", re.IGNORECASE)
_MB_FLAGSHIP_RE = re.compile(
    r"\b(?:crosshair|hero|taichi|aorus\s*master|godlike|carbon|apex|gene|extreme|ace|nova|creator|proart)\b",
    re.IGNORECASE,
)
_MB_LGA1851_RE = re.compile(r"\b(?:b860m?|z890m?)\b", re.IGNORECASE)

# Monitor classifier patterns (diagonal size x resolution x panel x refresh rate)
_MONITOR_CONTEXT_RE = re.compile(
    r"(?:\bmonitor\w*\b|\boled\b|\bqd[\s-]?oled\b|\bwoled\b|\bultrawide\b|\bodyssey\b|"
    r"\bultragear\b|\bultrasharp\b|\balienware\b|\bqhd\b|\buwqhd\b|\bdqhd\b|\b\d{2,3}\s*hz\b)",
    re.IGNORECASE,
)
_MONITOR_SIZE_RE = re.compile(
    r"(?:^|[\s,(/\-])(23[.,]8|24|26[.,]5|27|31[.,]5|32|34|48[.,]8|49)"
    r"(?:\s*(?:\"|''|″|“|”|palc\w*|inch)|\s+(?:oled|qd[\s-]?oled|woled|ips|va|qhd|wqhd|uwqhd|dqhd|4k|uhd|fhd|full\s*hd|hern[íi]|lcd|led|monitor|prohnut|curved|\d{2,3}\s*hz))",
    re.IGNORECASE,
)
_MONITOR_OLED_RE = re.compile(r"\b(?:qd[\s-]?oled|w[\s-]?oled|oled)\b", re.IGNORECASE)
_MONITOR_4K_RE = re.compile(r"\b(?:4k|uhd|2160p?|3840\s*[x×]\s*2160)\b", re.IGNORECASE)
_MONITOR_UWQHD_RE = re.compile(r"\b(?:uwqhd|3440\s*[x×]\s*1440|ultrawide|ultra[\s-]?wide)\b", re.IGNORECASE)
_MONITOR_QHD_RE = re.compile(r"\b(?:w?qhd|1440p?|2560\s*[x×]\s*1440|2k)\b", re.IGNORECASE)
_MONITOR_FHD_RE = re.compile(r"\b(?:fhd|full\s*hd|1080p?|1920\s*[x×]\s*1080)\b", re.IGNORECASE)
_MONITOR_HZ_RE = re.compile(
    r"\b(60|75|100|120|144|160|165|170|175|180|200|240|260|270|280|300|360|480|500|540)\s*hz\b",
    re.IGNORECASE,
)
_MONITOR_OFFICE_4K_RE = re.compile(r"\b(?:usb[\s-]?c|ips\s*black|ultrasharp|proart|u27\d{2}|s27\d{2}|p27\d{2}|pd27\d{2}|4k|uhd)\b", re.IGNORECASE)

# Conservative sanity bounds (min_czk, max_czk) to block obvious typos/scams/broken items
SANITY_BOUNDS: dict[str, tuple[int, int]] = {
    "RTX 4060 8GB": (3200, 12000),
    "RTX 4060 Ti 8GB": (4500, 15000),
    "RTX 4060 Ti 16GB": (6500, 22000),
    "RTX 4070 12GB": (6500, 22000),
    "RTX 4070 Super 12GB": (7500, 28000),
    "RTX 4070 Ti 12GB": (8500, 32000),
    "RTX 4070 Ti Super 16GB": (11000, 38000),
    "RTX 4080 16GB": (12000, 42000),
    "RTX 4080 Super 16GB": (14000, 48000),
    "RTX 4090 24GB": (32000, 110000),
    "RTX 5060 8GB": (5000, 18000),
    "RTX 5060 Ti 8GB": (6500, 22000),
    "RTX 5060 Ti 16GB": (9000, 28000),
    "RTX 5070 12GB": (10000, 32000),
    "RTX 5070 Ti 16GB": (16000, 52000),
    "RTX 5080 16GB": (22000, 68000),
    "RTX 5090 32GB": (75000, 260000),
    "RX 7900 XT 20GB": (9000, 30000),
    "RX 7900 XTX 24GB": (12000, 38000),
    "RX 9070 16GB": (9000, 28000),
    "RX 9070 XT 16GB": (10500, 34000),
    "Ryzen 5 7500F / 7600 / 7600X": (1500, 6500),
    "Ryzen 5 9600X": (2200, 7500),
    "Ryzen 7 7700 / 7700X": (2200, 8500),
    "Ryzen 7 9700X": (3000, 9500),
    "Ryzen 7 7800X3D": (3500, 12500),
    "Ryzen 7 9800X3D": (4500, 14500),
    "Ryzen 9 7900 / 7900X": (3000, 11000),
    "Ryzen 9 7900X3D": (4000, 14000),
    "Ryzen 9 7950X": (4500, 15000),
    "Ryzen 9 7950X3D": (5500, 18000),
    "Ryzen 9 9900X": (4500, 14000),
    "Ryzen 9 9950X": (6500, 19000),
    "Ryzen 9 9950X3D": (7500, 22000),
    "Intel Core Ultra 5 245K / 245KF": (2000, 7500),
    "Intel Core Ultra 7 265K / 265KF": (3200, 12000),
    "Intel Core Ultra 9 285K": (4500, 18000),
    "DDR5 16GB (desktop)": (1500, 11000),
    "DDR5 32GB (desktop)": (3500, 22000),
    "DDR5 32GB (6000+ MHz)": (3500, 22000),
    "DDR5 32GB (≤5600 MHz / běžné)": (3000, 20000),
    "DDR5 64GB (desktop)": (8000, 48000),
    "DDR5 64GB (6000+ MHz)": (8000, 48000),
    "DDR5 64GB (≤5600 MHz / běžné)": (6500, 42000),
    "DDR5 96GB (desktop)": (12000, 75000),
    "NVMe M.2 1TB (entry / QLC)": (900, 5000),
    "NVMe M.2 1TB (kvalitní 3D TLC)": (1200, 6500),
    "NVMe M.2 1TB (směs)": (900, 6500),
    "NVMe M.2 2TB (entry / QLC)": (2000, 9000),
    "NVMe M.2 2TB (kvalitní 3D TLC)": (3000, 13000),
    "NVMe M.2 2TB (směs)": (2000, 13000),
    "NVMe M.2 4TB (entry / QLC)": (4500, 16000),
    "NVMe M.2 4TB (kvalitní 3D TLC)": (6000, 24000),
    "NVMe M.2 4TB (směs)": (4500, 24000),
    "NVMe M.2 8TB (kvalitní 3D TLC)": (12000, 55000),
    "AM5 B650/B850 deska": (1000, 8000),
    "AM5 X670/X870 deska": (2000, 18000),
    "AM5 entry deska (A620/B650M)": (900, 4500),
    "AM5 střední deska (B650/B650E/B850)": (1400, 8000),
    "AM5 vyšší deska (X670/X870)": (2000, 10000),
    "AM5 vlajková deska (X670E/X870E)": (4000, 20000),
    "LGA 1851 B860/Z890 deska": (1200, 16000),
    'Monitor 24" Full HD herní (144–240 Hz, IPS/VA)': (1000, 6500),
    'Monitor 27" Full HD herní (144–280 Hz, IPS/VA)': (1200, 7500),
    'Monitor 27" QHD herní (144–180 Hz, IPS/VA)': (1800, 10000),
    'Monitor 27" QHD rychlý herní (240–360 Hz, IPS/VA)': (3000, 14000),
    'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)': (6000, 26000),
    'Monitor 27" 4K pracovní IPS (60 Hz, USB-C)': (2500, 16000),
    'Monitor 27" 4K herní IPS/VA (144–160 Hz)': (3500, 18000),
    'Monitor 32" 4K herní IPS/VA (144–160 Hz)': (4500, 22000),
    'Monitor 32" 4K OLED / QD-OLED (240 Hz)': (10000, 38000),
    'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)': (2800, 14000),
    'Monitor 34" Ultrawide UWQHD OLED (165–240 Hz)': (8000, 32000),
    'Monitor 49" Super-Ultrawide VA (DQHD 144–240 Hz)': (6000, 26000),
    'Monitor 49" Super-Ultrawide OLED (DQHD 240 Hz)': (12000, 42000),
}


@dataclass
class Classification:
    canonical_key: str
    category: str  # gpu, cpu, ram, ssd, motherboard
    max_age_days: int  # 45 for RAM/SSD, 60 for GPU/CPU/MB


@dataclass
class PriceStats:
    count_raw: int
    count_clean: int
    q1: int
    median: int
    q3: int
    weighted_median: int


def is_sane_price(canonical_key: str, price_czk: int | float | None) -> bool:
    if price_czk is None:
        return False
    val = float(price_czk)
    bounds = SANITY_BOUNDS.get(canonical_key)
    if bounds:
        return bounds[0] <= val <= bounds[1]
    return 1000 <= val <= 300000


def _classify_gpu(title: str) -> str | None:
    if _ANY_OTHER_GPU_RE.search(title):
        return None
    matches = [key for key, rx in _GPU_RULES if rx.search(title)]
    if len(matches) != 1:
        return None
    return matches[0]


def _classify_cpu(title: str, category_hint: str) -> str | None:
    # Avoid matching Radeon RX 7900 XT/XTX or RX 7600/7700/7800 XT when hint is missing
    if category_hint != "cpu" and _GPU_CONTEXT_RE.search(title):
        return None
    matches = [key for key, rx in _CPU_RULES if rx.search(title)]
    if len(matches) != 1:
        return None
    key = matches[0]
    # Bare 4-digit numbers like "7900" / "7700" / "7600" need CPU context if hint != "cpu"
    if category_hint != "cpu" and not _CPU_CONTEXT_RE.search(title):
        return None
    return key


def _classify_ram(title: str) -> str | None:
    low = title.lower()
    if "ddr5" not in low:
        return None
    if LAPTOP_RE.search(title) or SERVER_RAM_RE.search(title) or DDR4_ONLY_RE.search(title):
        return None

    caps: set[int] = set()
    # Explicit total capacity (e.g. "32GB", "64 GB", "96GB")
    for m in re.finditer(r"\b(16|32|48|64|96|128)\s*gb\b", low):
        caps.add(int(m.group(1)))
    # Kit notation (e.g. "2x16", "2x32", "4x16", "2x48")
    for m in re.finditer(r"\b([24])\s*[x×]\s*(8|16|24|32|48)\s*(?:gb)?\b", low):
        total = int(m.group(1)) * int(m.group(2))
        if total in (16, 32, 48, 64, 96, 128):
            caps.add(total)

    # Remove per-module sub-capacity when kit notation is also present (e.g. "64GB (2x32GB)")
    if len(caps) > 1:
        for m in re.finditer(r"\b([24])\s*[x×]\s*(8|16|24|32|48)\s*(?:gb)?\b", low):
            per_mod = int(m.group(2))
            total = int(m.group(1)) * per_mod
            if total in caps and per_mod in caps and per_mod != total:
                caps.discard(per_mod)

    if len(caps) != 1:
        return None
    cap = next(iter(caps))
    is_fast = bool(_DDR5_FAST_SPEED_RE.search(title))
    if cap == 16:
        return "DDR5 16GB (desktop)"
    if cap == 32:
        return "DDR5 32GB (6000+ MHz)" if is_fast else "DDR5 32GB (≤5600 MHz / běžné)"
    if cap == 64:
        return "DDR5 64GB (6000+ MHz)" if is_fast else "DDR5 64GB (≤5600 MHz / běžné)"
    if cap == 96:
        return "DDR5 96GB (desktop)"
    return None


def _classify_ssd(title: str, category_hint: str) -> str | None:
    if is_external_or_non_nvme_ssd(title):
        return None
    low = title.lower()
    has_nvme_hint = bool(
        re.search(r"\b(?:nvme|m\.?2|pcie)\b", low)
        or _SSD_TLC_MODELS_RE.search(title)
        or _SSD_QLC_MODELS_RE.search(title)
    )
    if not has_nvme_hint:
        return None

    caps: set[int] = set()
    for m in re.finditer(r"\b([1248])\s*tb\b", low):
        caps.add(int(m.group(1)))
    if len(caps) != 1:
        return None
    cap = next(iter(caps))

    is_tlc = bool(_SSD_TLC_MODELS_RE.search(title))
    is_qlc = bool(_SSD_QLC_MODELS_RE.search(title))
    if is_tlc and is_qlc:
        return None

    if cap == 1:
        if is_tlc:
            return "NVMe M.2 1TB (kvalitní 3D TLC)"
        if is_qlc:
            return "NVMe M.2 1TB (entry / QLC)"
        return "NVMe M.2 1TB (směs)"
    if cap == 2:
        if is_tlc:
            return "NVMe M.2 2TB (kvalitní 3D TLC)"
        if is_qlc:
            return "NVMe M.2 2TB (entry / QLC)"
        return "NVMe M.2 2TB (směs)"
    if cap == 4:
        if is_tlc:
            return "NVMe M.2 4TB (kvalitní 3D TLC)"
        if is_qlc:
            return "NVMe M.2 4TB (entry / QLC)"
        return "NVMe M.2 4TB (směs)"
    if cap == 8:
        return "NVMe M.2 8TB (kvalitní 3D TLC)" if not is_qlc else None
    return None


def _classify_motherboard(title: str) -> str | None:
    is_am5_high = bool(_MB_AM5_HIGH_RE.search(title))
    is_am5_entry = bool(_MB_AM5_ENTRY_RE.search(title))
    is_am5_mid = bool(_MB_AM5_MID_RE.search(title))
    is_lga1851 = bool(_MB_LGA1851_RE.search(title))

    families = sum(
        [
            1 if is_am5_high else 0,
            1 if (is_am5_entry or is_am5_mid) else 0,
            1 if is_lga1851 else 0,
        ]
    )
    if families != 1:
        return None
    if is_lga1851:
        return "LGA 1851 B860/Z890 deska"
    if is_am5_high:
        return "AM5 vlajková deska (X670E/X870E)" if _MB_FLAGSHIP_RE.search(title) else "AM5 vyšší deska (X670/X870)"
    # B650M / A620 / HDV/M.2 / DS3H -> entry tier; B650 ATX / B650E / B850 -> mid tier
    if is_am5_entry and not re.search(r"\b(?:b650e|b850)\b", title, re.IGNORECASE):
        return "AM5 entry deska (A620/B650M)"
    return "AM5 střední deska (B650/B650E/B850)"


def _classify_monitor(title: str, category_hint: str) -> str | None:
    """
    Precision-first monitor classifier by diagonal size x resolution x panel x refresh rate.
    Rejects mounts/arms/TVs/laptops/multi-size ads and titles without unambiguous parameters.
    """
    if LAPTOP_RE.search(title) or MONITOR_NON_DISPLAY_RE.search(title):
        return None
    if category_hint != "monitor" and not _MONITOR_CONTEXT_RE.search(title):
        return None

    # Extract normalized diagonal size (require single unambiguous size)
    sizes: set[int] = set()
    for m in _MONITOR_SIZE_RE.finditer(title):
        raw_sz = m.group(1).replace(",", ".")
        val = float(raw_sz)
        if val < 25:
            sizes.add(24)
        elif val < 29:
            sizes.add(27)
        elif val < 33:
            sizes.add(32)
        elif val < 40:
            sizes.add(34)
        else:
            sizes.add(49)
    if len(sizes) != 1:
        return None
    size = next(iter(sizes))

    is_oled = bool(_MONITOR_OLED_RE.search(title))
    is_4k = bool(_MONITOR_4K_RE.search(title))
    is_uwqhd = bool(_MONITOR_UWQHD_RE.search(title))
    is_qhd = bool(_MONITOR_QHD_RE.search(title))
    is_fhd = bool(_MONITOR_FHD_RE.search(title))

    hz_vals = [int(m.group(1)) for m in _MONITOR_HZ_RE.finditer(title)]
    hz = max(hz_vals) if hz_vals else None

    if size == 49:
        if is_oled:
            return 'Monitor 49" Super-Ultrawide OLED (DQHD 240 Hz)'
        if hz is None or hz >= 120:
            return 'Monitor 49" Super-Ultrawide VA (DQHD 144–240 Hz)'
        return None

    if size == 34:
        if is_oled:
            return 'Monitor 34" Ultrawide UWQHD OLED (165–240 Hz)'
        if (is_uwqhd or is_qhd) and (hz is None or hz >= 120):
            return 'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)'
        if hz is not None and hz >= 144 and not is_fhd:
            return 'Monitor 34" Ultrawide UWQHD (144–180 Hz, VA/IPS)'
        return None

    if size == 32:
        if is_oled:
            return 'Monitor 32" 4K OLED / QD-OLED (240 Hz)'
        if is_4k and hz is not None and hz >= 120:
            return 'Monitor 32" 4K herní IPS/VA (144–160 Hz)'
        return None

    if size == 27:
        if is_oled:
            return 'Monitor 27" QHD OLED / QD-OLED (240–360 Hz)'
        if is_4k:
            if hz is not None and hz >= 120:
                return 'Monitor 27" 4K herní IPS/VA (144–160 Hz)'
            if _MONITOR_OFFICE_4K_RE.search(title):
                return 'Monitor 27" 4K pracovní IPS (60 Hz, USB-C)'
            return None
        if is_qhd:
            if hz is not None and hz >= 240:
                return 'Monitor 27" QHD rychlý herní (240–360 Hz, IPS/VA)'
            if hz is not None and hz >= 120:
                return 'Monitor 27" QHD herní (144–180 Hz, IPS/VA)'
            return None
        if is_fhd and hz is not None and hz >= 120:
            return 'Monitor 27" Full HD herní (144–280 Hz, IPS/VA)'
        return None

    if size == 24:
        if not is_4k and not is_qhd and hz is not None and hz >= 120:
            return 'Monitor 24" Full HD herní (144–240 Hz, IPS/VA)'
        return None

    return None


def classify_component_title(title: str, category_hint: str = "") -> Classification | None:
    """
    Precision-first canonical classifier for standalone PC hardware titles.
    Returns `Classification(canonical_key, category, max_age_days)` or `None`
    whenever a title is ambiguous, multi-item, broken, wanted, or out-of-scope.
    """
    if not title or not title.strip():
        return None
    if (
        has_real_broken_mention(title)
        or WANTED_ANY_RE.search(title)
        or STRICT_ACCESSORY_RE.search(title)
        or CUSTOM_LOOP_GPU_RE.search(title)
        or has_structural_bundle_plus(title)
        or _STATS_EXTRA_REJECT_RE.search(title)
    ):
        return None

    hint = (category_hint or "").strip().lower()

    if hint == "gpu":
        key = _classify_gpu(title)
        return Classification(key, "gpu", 60) if key else None
    if hint == "cpu":
        key = _classify_cpu(title, "cpu")
        return Classification(key, "cpu", 60) if key else None
    if hint == "ram":
        key = _classify_ram(title)
        return Classification(key, "ram", 45) if key else None
    if hint == "ssd":
        key = _classify_ssd(title, "ssd")
        return Classification(key, "ssd", 45) if key else None
    if hint == "motherboard":
        key = _classify_motherboard(title)
        return Classification(key, "motherboard", 60) if key else None
    if hint == "monitor":
        key = _classify_monitor(title, "monitor")
        return Classification(key, "monitor", 60) if key else None

    # No category hint: try each category and require unambiguous single hit
    hits: list[Classification] = []
    g = _classify_gpu(title)
    if g:
        hits.append(Classification(g, "gpu", 60))
    c = _classify_cpu(title, "")
    if c:
        hits.append(Classification(c, "cpu", 60))
    r = _classify_ram(title)
    if r:
        hits.append(Classification(r, "ram", 45))
    s = _classify_ssd(title, "")
    if s:
        hits.append(Classification(s, "ssd", 45))
    m = _classify_motherboard(title)
    if m:
        hits.append(Classification(m, "motherboard", 60))
    mon = _classify_monitor(title, "")
    if mon:
        hits.append(Classification(mon, "monitor", 60))

    if len(hits) != 1:
        return None
    return hits[0]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _weighted_quantile(weighted_items: list[tuple[float, float]], p: float) -> float:
    """
    Linearly interpolated weighted quantile on `[0, 1]`.
    Uses midpoint cumulative weights `(cum - 0.5 * w) / total_w`, which guarantees
    strict monotonicity `q(0.25) <= q(0.50) <= q(0.75)` for every sample size N >= 1
    and smoothly honors recency weights even when N = 2.
    """
    if not weighted_items:
        return 0.0
    ordered = sorted(weighted_items, key=lambda pair: pair[0])
    if len(ordered) == 1:
        return ordered[0][0]
    total_w = sum(w for _, w in ordered)
    if total_w <= 0:
        return _percentile([v for v, _ in ordered], p)

    cdf_points: list[tuple[float, float]] = []
    acc = 0.0
    for val, w in ordered:
        mid = (acc + 0.5 * w) / total_w
        cdf_points.append((mid, val))
        acc += w

    if p <= cdf_points[0][0]:
        return cdf_points[0][1]
    if p >= cdf_points[-1][0]:
        return cdf_points[-1][1]

    for idx in range(len(cdf_points) - 1):
        p0, v0 = cdf_points[idx]
        p1, v1 = cdf_points[idx + 1]
        if p0 <= p <= p1:
            if p1 == p0:
                return v0
            t = (p - p0) / (p1 - p0)
            return v0 + t * (v1 - v0)
    return cdf_points[-1][1]


def compute_price_stats(samples: list[tuple[int, float]]) -> PriceStats | None:
    """
    Compute robust, mathematically monotone resale statistics from `(price_czk, age_days)` pairs:
      - Removes extreme outliers via IQR (or 0.5x..1.8x median guard for N=3)
      - Applies recency weights (<=14d: 2.0, 15-30d: 1.5, 31-60d: 1.0) consistently
        across Q1, weighted_median, and Q3 so `Q1 <= weighted_median <= Q3` ALWAYS holds.
    """
    valid = [(int(p), max(0.0, float(age))) for p, age in samples if p and p > 0]
    if not valid:
        return None

    count_raw = len(valid)
    prices_sorted = sorted(float(p) for p, _ in valid)

    if count_raw >= 4:
        q1_raw = _percentile(prices_sorted, 0.25)
        q3_raw = _percentile(prices_sorted, 0.75)
        iqr = q3_raw - q1_raw
        lo = q1_raw - 1.5 * iqr
        hi = q3_raw + 1.5 * iqr
        cleaned = [(p, age) for p, age in valid if lo <= p <= hi]
        if not cleaned:
            cleaned = valid
    elif count_raw == 3:
        med_raw = _percentile(prices_sorted, 0.5)
        cleaned = [(p, age) for p, age in valid if 0.5 * med_raw <= p <= 1.8 * med_raw]
        if not cleaned:
            cleaned = valid
    else:
        cleaned = valid

    clean_prices = sorted(float(p) for p, _ in cleaned)
    med = int(round(_percentile(clean_prices, 0.5)))

    weighted: list[tuple[float, float]] = []
    for p, age in cleaned:
        w = 2.0 if age <= 14.0 else (1.5 if age <= 30.0 else 1.0)
        weighted.append((float(p), w))

    q1 = int(round(_weighted_quantile(weighted, 0.25)))
    w_med = int(round(_weighted_quantile(weighted, 0.50)))
    q3 = int(round(_weighted_quantile(weighted, 0.75)))

    return PriceStats(
        count_raw=count_raw,
        count_clean=len(cleaned),
        q1=q1,
        median=med,
        q3=q3,
        weighted_median=w_med,
    )
