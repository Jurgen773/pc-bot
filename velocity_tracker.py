"""
Passive 2-portal (Bazoš + Sbazar) Velocity & Sold-Price Tracker (`price_history.json`).

Clean separation of duties:
  - Aukro sold/unsold comps are handled exclusively by `scrapers/market_prices.py`
    (Aukro Comps Engine via official finished-offers API — exact buyers & final prices).
  - `velocity_tracker.py` tracks live standalone components on Bazoš and Sbazar (which
    have no finished-sales API), measuring how fast listings disappear (`fast_sale` <=4d,
    `normal_sale` 5-14d, `slow_removed` >14d) vs. stale unsold ceilings (`>=14d` alive
    without a price drop). Zero Aukro proxy calls and zero double-counting!
"""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from scrapers import DEFAULT_HEADERS
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price
from scrapers.sbazar import is_sbazar_listing_alive

logger = logging.getLogger(__name__)

PRICE_HISTORY_FILE = Path(__file__).resolve().parent / "price_history.json"
LEGACY_BAZOS_HISTORY_FILE = Path(__file__).resolve().parent / "bazos_history.json"

FAST_SALE_MAX_DAYS = 4.0
NORMAL_SALE_MAX_DAYS = 14.0
STALE_UNSOLD_MIN_DAYS = 14.0
MISSING_CHECK_GRACE_HOURS = 6.0
REPOST_BEFORE_HOURS = 24.0
REPOST_AFTER_HOURS = 72.0
OVERPRICED_REMOVAL_MULT = 1.15

_BAZOS_DELETED_RE = re.compile(
    r"(?:inzer[áa]t\s+byl\s+vymaz[áa]n|inzer[áa]t\s+ji[žz]\s+neexistuje|str[áa]nka\s+nenalezena)",
    re.IGNORECASE,
)

_CZECH_STOP_TOKENS = frozenset({
    "prodam", "nabizim", "cena", "plne", "funkcni", "stav", "nova", "novy", "nove",
    "zaruka", "zaruce", "dobry", "osobni", "predani", "mozno", "jako", "bez", "pro",
    "nebo", "sleva", "dohoda", "dohodou", "kusu", "kusy", "karta", "procesor", "pamet",
    "pameti", "deska", "disk", "monitor", "herni", "graficka", "zakladni", "operacni",
    "original", "krabice", "krabici", "faktura", "fakturou", "alza", "pouze", "velmi",
})


def _strip_accents_lower(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def _extract_text_tokens(text: str, limit: int = 25) -> list[str]:
    clean = _strip_accents_lower(text)
    raw = re.findall(r"[a-z0-9]{3,}", clean)
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        if tok in _CZECH_STOP_TOKENS or tok.isdigit() and len(tok) <= 2:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
            if len(out) >= limit:
                break
    return out


def _normalize_location_key(location: str) -> tuple[str, str]:
    """Return `(psc_5digit, city_token)` for Czech location matching."""
    low = _strip_accents_lower(location)
    psc_m = re.search(r"\b(\d{3})\s?(\d{2})\b", low)
    psc = f"{psc_m.group(1)}{psc_m.group(2)}" if psc_m else ""
    # Strip digits and take first meaningful city word
    city_part = re.sub(r"\d+", " ", low.split(",")[0]).strip()
    city_words = re.findall(r"[a-z]{3,}", city_part)
    city = city_words[0] if city_words else ""
    return psc, city


def _locations_match(loc_a: str, loc_b: str) -> tuple[bool, bool]:
    """
    Compare two Czech locations for repost detection.
    Returns `(is_match, is_broad_city_only)`.
    """
    psc_a, city_a = _normalize_location_key(loc_a)
    psc_b, city_b = _normalize_location_key(loc_b)
    if psc_a and psc_b:
        return (psc_a == psc_b), False
    if city_a and city_b:
        return (city_a == city_b), (city_a in ("praha", "brno", "ostrava"))
    # Neither has location (legacy entries) -> handled by strict title-only fallback
    return False, False


def _jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / union if union else 0.0


def _detect_reposts(listings: dict[str, dict], now: datetime) -> int:
    """
    Detect Bazoš/Sbazar seller re-posts (delete & re-list to bump to top of search):
      - Matches disappeared `fast_sale`/`normal_sale` entry A against another entry B
        with the same source + canonical_key whose `first_seen` falls in [-24h, +72h]
        of A's disappearance, same location, similar title+description tokens, and
        price within ±20%.
      - Marks A as `status = "repost"` (excluded from sales stats!) and transfers A's
        original listing age (`original_first_seen`) onto B so serial re-posters get
        caught as `stale_unsold` after 14 days.
    """
    repost_count = 0
    by_group: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    for item_id, entry in listings.items():
        if item_id.startswith("aukro:"):
            continue
        key = str(entry.get("canonical_key") or "")
        if not key:
            continue
        src = _source_from_id(item_id, str(entry.get("source") or ""))
        by_group.setdefault((src, key), []).append((item_id, entry))

    for _, group in by_group.items():
        if len(group) < 2:
            continue
        for a_id, a in group:
            if a.get("status") not in ("fast_sale", "normal_sale"):
                continue
            a_closed = _parse_dt(a.get("closed_at") or a.get("last_seen"))
            a_price = int(a.get("last_price") or 0)
            if not a_closed or a_price <= 0:
                continue

            a_loc = str(a.get("location") or "")
            a_desc_toks = list(a.get("desc_tokens") or [])
            a_toks = set(_extract_text_tokens(str(a.get("title") or ""))) | set(a_desc_toks)
            if not a_toks:
                continue

            best_b_id: str | None = None
            best_b: dict | None = None
            best_sim = 0.0

            for b_id, b in group:
                if b_id == a_id or b.get("status") == "repost":
                    continue
                b_first = _parse_dt(b.get("first_seen"))
                b_price = int(b.get("last_price") or 0)
                if not b_first or b_price <= 0:
                    continue

                delta_h = (b_first - a_closed).total_seconds() / 3600.0
                if delta_h < -REPOST_BEFORE_HOURS or delta_h > REPOST_AFTER_HOURS:
                    continue

                price_diff = abs(b_price - a_price) / max(a_price, 1)
                if price_diff > 0.20:
                    continue

                b_loc = str(b.get("location") or "")
                b_desc_toks = list(b.get("desc_tokens") or [])
                b_toks = set(_extract_text_tokens(str(b.get("title") or ""))) | set(b_desc_toks)
                if not b_toks:
                    continue

                sim = _jaccard_similarity(a_toks, b_toks)
                has_both_loc = bool(a_loc.strip() and b_loc.strip())
                if has_both_loc:
                    loc_ok, is_broad_city = _locations_match(a_loc, b_loc)
                    if not loc_ok:
                        continue
                    has_both_desc = bool(a_desc_toks and b_desc_toks)
                    min_sim = 0.50 if has_both_desc else (0.72 if is_broad_city else 0.62)
                else:
                    # Legacy entries missing location: require strict text match + closer price
                    if price_diff > 0.15:
                        continue
                    min_sim = 0.75

                if sim >= min_sim and sim > best_sim:
                    best_sim = sim
                    best_b_id = b_id
                    best_b = b

            if best_b is not None and best_b_id is not None:
                a["status"] = "repost"
                a["repost_of_id"] = best_b_id
                repost_count += 1

                # Propagate original_first_seen so serial re-posters cannot reset the 14-day stale clock
                orig_first_str = str(a.get("original_first_seen") or a.get("first_seen") or "")
                b_orig_str = str(best_b.get("original_first_seen") or best_b.get("first_seen") or "")
                orig_dt = _parse_dt(orig_first_str)
                b_orig_dt = _parse_dt(b_orig_str)
                if orig_dt and (b_orig_dt is None or orig_dt < b_orig_dt):
                    best_b["original_first_seen"] = orig_first_str
                    if best_b.get("status") == "active":
                        stale_ref = _parse_dt(best_b.get("price_changed_at") or orig_first_str) or orig_dt
                        if (now - stale_ref).total_seconds() / 86400.0 >= STALE_UNSOLD_MIN_DAYS:
                            best_b["is_stale_unsold"] = True

    return repost_count


def _flag_overpriced_removals(
    listings: dict[str, dict],
    reference_prices: dict[str, int] | None,
) -> int:
    """
    Flag disappeared Bazoš/Sbazar listings priced > 115% of known market reference
    as `removed_overpriced` (almost certainly seller withdrawal/re-pricing, not a sale).
    """
    if not reference_prices:
        return 0
    flagged = 0
    for item_id, entry in listings.items():
        if item_id.startswith("aukro:"):
            continue
        if entry.get("status") not in ("fast_sale", "normal_sale"):
            continue
        key = str(entry.get("canonical_key") or "")
        ref_price = reference_prices.get(key)
        last_price = int(entry.get("last_price") or 0)
        if ref_price and ref_price > 0 and last_price > int(ref_price * OVERPRICED_REMOVAL_MULT):
            entry["status"] = "removed_overpriced"
            flagged += 1
    return flagged


def _fmt_czk(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ")


def _parse_dt(iso_str: str | None) -> datetime | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _source_from_id(item_id: str, fallback: str = "") -> str:
    if fallback:
        return fallback
    if item_id.startswith("sbazar:"):
        return "Sbazar"
    return "Bazoš"


def _check_bazos_status(session: requests.Session, url: str) -> str | None:
    """Return 'alive', 'gone' (deleted/sold), or None on transient network error."""
    try:
        resp = session.get(url, timeout=15, allow_redirects=True)
    except requests.RequestException:
        return None
    if resp.status_code in (404, 410):
        return "gone"
    if resp.status_code != 200:
        return None
    if "/inzerat/" not in resp.url:
        return "gone"
    resp.encoding = "utf-8"
    if _BAZOS_DELETED_RE.search(resp.text):
        return "gone"
    if "popisdetail" not in resp.text:
        return None
    return "alive"


def migrate_velocity_canonical_keys(history: dict) -> int:
    """
    Re-classify stored `price_history.json` entries against the latest `classifier.py`
    canonical buckets (e.g., splitting AM5 motherboards into 4 tiers and DDR5 32/64GB
    into 6000+ MHz vs <=5600 MHz) without losing any historical records.
    """
    listings = history.get("listings")
    if not isinstance(listings, dict):
        return 0
    migrated = 0
    for entry in listings.values():
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        cat_hint = str(entry.get("category") or "")
        cls = classify_component_title(title, category_hint=cat_hint)
        if cls is None:
            continue
        if (
            entry.get("canonical_key") != cls.canonical_key
            or entry.get("category") != cls.category
            or entry.get("max_age_days") != cls.max_age_days
        ):
            entry["canonical_key"] = cls.canonical_key
            entry["category"] = cls.category
            entry["max_age_days"] = cls.max_age_days
            migrated += 1
    if migrated:
        logger.info("Migrated %d historical velocity entry/entries to updated canonical categories.", migrated)
    return migrated


def load_velocity_history(path: Path = PRICE_HISTORY_FILE) -> dict:
    source_path = path
    if not source_path.exists() and path == PRICE_HISTORY_FILE and LEGACY_BAZOS_HISTORY_FILE.exists():
        source_path = LEGACY_BAZOS_HISTORY_FILE
    if not source_path.exists():
        return {"updated_at": None, "listings": {}}
    try:
        data = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("listings"), dict):
            migrate_velocity_canonical_keys(data)
            return data
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", source_path, exc)
    return {"updated_at": None, "listings": {}}


def save_velocity_history(history: dict, path: Path = PRICE_HISTORY_FILE) -> None:
    history["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_velocity_history(
    history: dict,
    observed_components: dict[str, dict],
    now_utc: datetime | None = None,
    max_liveness_checks: int = 30,
    delay_seconds: float = 0.15,
    status_checker: Callable[[str, str], str | None] | None = None,
    reference_prices: dict[str, int] | None = None,
) -> dict[str, int]:
    """
    Passive Bazoš + Sbazar Velocity & Sold-Price Tracker:
      1. Strips any legacy `aukro:` records (Aukro is handled exclusively by Aukro Comps Engine).
      2. Records every canonically classified live standalone component from Bazoš & Sbazar.
         Resets the 14-day stale clock whenever a seller cuts price by >= 3%.
      3. For previously active listings missing from today's scrape (>= 6h grace), verifies up to
         `max_liveness_checks` entries directly on Bazoš / Sbazar:
           - deleted <= 4d         -> `fast_sale`
           - deleted 5–14d         -> `normal_sale`
           - deleted > 14d         -> `slow_removed`
           - still alive >= 14d    -> `is_stale_unsold = True` (market ceiling!)
      4. Prunes expired closed records (>45d RAM/SSD, >60d GPU/CPU/MB).
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    listings: dict[str, dict] = history.setdefault("listings", {})

    # Clean out any legacy Aukro entries so Aukro is never double-counted with Aukro Comps
    for legacy_id in [k for k in listings if k.startswith("aukro:")]:
        del listings[legacy_id]

    # Ensure previously stored entries reflect any newly split canonical buckets
    migrate_velocity_canonical_keys(history)

    added = 0
    updated = 0
    closed_fast = 0
    closed_normal = 0
    pruned = 0

    seen_now_ids: set[str] = set()
    for item_id, obs in observed_components.items():
        if item_id.startswith("aukro:"):
            continue
        title = str(obs.get("title") or "").strip()
        price_czk = obs.get("price_czk")
        cat_hint = str(obs.get("component_type") or "")
        cls = classify_component_title(title, category_hint=cat_hint)
        if cls is None or not is_sane_price(cls.canonical_key, price_czk):
            continue

        seen_now_ids.add(item_id)
        price_int = int(price_czk)
        source_name = _source_from_id(item_id, str(obs.get("source") or ""))
        loc_str = str(obs.get("location") or "").strip()[:80]
        desc_toks = _extract_text_tokens(str(obs.get("description") or ""), limit=25)
        existing = listings.get(item_id)
        if existing is None:
            listings[item_id] = {
                "source": source_name,
                "canonical_key": cls.canonical_key,
                "category": cls.category,
                "max_age_days": cls.max_age_days,
                "title": title[:110],
                "location": loc_str,
                "desc_tokens": desc_toks,
                "url": str(obs.get("url") or ""),
                "first_seen": now_iso,
                "last_seen": now_iso,
                "initial_price": price_int,
                "last_price": price_int,
                "status": "active",
                "is_stale_unsold": False,
                "closed_at": None,
            }
            added += 1
        else:
            prev_price = int(existing.get("last_price") or price_int)
            existing["source"] = source_name
            existing["canonical_key"] = cls.canonical_key
            existing["category"] = cls.category
            existing["max_age_days"] = cls.max_age_days
            existing["last_seen"] = now_iso
            existing["last_price"] = price_int
            existing["status"] = "active"
            existing["closed_at"] = None
            if loc_str and not existing.get("location"):
                existing["location"] = loc_str
            if desc_toks and not existing.get("desc_tokens"):
                existing["desc_tokens"] = desc_toks
            if prev_price > 0 and price_int < prev_price and (prev_price - price_int) / prev_price >= 0.03:
                existing["price_changed_at"] = now_iso
                existing["is_stale_unsold"] = False
            else:
                stale_ref_dt = _parse_dt(
                    existing.get("price_changed_at") or existing.get("original_first_seen") or existing.get("first_seen")
                )
                if stale_ref_dt and (now - stale_ref_dt).total_seconds() / 86400.0 >= STALE_UNSOLD_MIN_DAYS:
                    existing["is_stale_unsold"] = True
            updated += 1

    # Verify disappeared active listings (oldest unchecked first)
    missing_candidates: list[tuple[datetime, str, dict]] = []
    for item_id, entry in listings.items():
        if entry.get("status") != "active" or item_id in seen_now_ids:
            continue
        last_dt = _parse_dt(entry.get("last_checked") or entry.get("last_seen"))
        if last_dt is None:
            continue
        hours_since = (now - last_dt).total_seconds() / 3600.0
        if hours_since >= MISSING_CHECK_GRACE_HOURS:
            missing_candidates.append((last_dt, item_id, entry))

    missing_candidates.sort(key=lambda t: t[0])
    to_check = missing_candidates[:max_liveness_checks]

    bazos_sess: requests.Session | None = None
    sbazar_sess: requests.Session | None = None

    if to_check and status_checker is None:
        if any(i.startswith("bazos:") for _, i, _ in to_check):
            bazos_sess = requests.Session()
            bazos_sess.headers.update(DEFAULT_HEADERS)
        if any(i.startswith("sbazar:") for _, i, _ in to_check):
            sbazar_sess = requests.Session()
            sbazar_sess.headers.update(DEFAULT_HEADERS)
            sbazar_sess.headers["Accept"] = "application/json, text/plain, */*"

    try:
        for _, item_id, entry in to_check:
            url = str(entry.get("url") or "")
            outcome: str | None = None

            if status_checker is not None:
                outcome = status_checker(item_id, url)
            elif item_id.startswith("bazos:") and bazos_sess is not None and url:
                outcome = _check_bazos_status(bazos_sess, url)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
            elif item_id.startswith("sbazar:") and sbazar_sess is not None:
                alive = is_sbazar_listing_alive(sbazar_sess, item_id)
                outcome = "alive" if alive is True else ("gone" if alive is False else None)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            entry["last_checked"] = now_iso
            first_dt = _parse_dt(entry.get("original_first_seen") or entry.get("first_seen")) or now
            days_listed = max(0.0, (now - first_dt).total_seconds() / 86400.0)

            if outcome == "gone":
                entry["closed_at"] = now_iso
                entry["days_to_close"] = round(days_listed, 1)
                if days_listed <= FAST_SALE_MAX_DAYS:
                    entry["status"] = "fast_sale"
                    closed_fast += 1
                elif days_listed <= NORMAL_SALE_MAX_DAYS:
                    entry["status"] = "normal_sale"
                    closed_normal += 1
                else:
                    entry["status"] = "slow_removed"
            elif outcome == "alive":
                stale_ref_dt = _parse_dt(entry.get("price_changed_at") or entry.get("first_seen")) or first_dt
                days_at_price = max(0.0, (now - stale_ref_dt).total_seconds() / 86400.0)
                if days_at_price >= STALE_UNSOLD_MIN_DAYS:
                    entry["is_stale_unsold"] = True
    finally:
        if bazos_sess is not None:
            bazos_sess.close()
        if sbazar_sess is not None:
            sbazar_sess.close()

    # Detect seller re-posts (delete + re-list) and overpriced withdrawals before stats compilation
    reposts_detected = _detect_reposts(listings, now)
    overpriced_removed = _flag_overpriced_removals(listings, reference_prices)

    # Prune expired closed entries (>45d RAM/SSD, >60d GPU/CPU/MB) & ancient untouched actives
    for item_id in list(listings.keys()):
        entry = listings[item_id]
        max_age = int(entry.get("max_age_days") or 60)
        status = entry.get("status")
        if status in ("fast_sale", "normal_sale", "slow_removed", "repost", "removed_overpriced"):
            closed_dt = _parse_dt(entry.get("closed_at") or entry.get("last_seen"))
            if closed_dt and (now - closed_dt).total_seconds() / 86400.0 > max_age:
                del listings[item_id]
                pruned += 1
        elif status == "active":
            last_dt = _parse_dt(entry.get("last_seen"))
            if last_dt and (now - last_dt).total_seconds() / 86400.0 > 35.0:
                del listings[item_id]
                pruned += 1

    stats = {
        "added": added,
        "updated": updated,
        "checked_missing": len(to_check),
        "closed_fast": closed_fast,
        "closed_normal": closed_normal,
        "reposts_detected": reposts_detected,
        "overpriced_removed": overpriced_removed,
        "pruned": pruned,
        "total": len(listings),
    }
    logger.info(
        "Bazoš+Sbazar velocity DB: total=%d (+%d new, %d updated, %d checked -> %d fast_sale, %d normal_sale, %d repost, %d overpriced_removed, -%d expired).",
        stats["total"],
        added,
        updated,
        len(to_check),
        closed_fast,
        closed_normal,
        reposts_detected,
        overpriced_removed,
        pruned,
    )
    return stats


def format_velocity_history_for_prompt(
    history: dict,
    now_utc: datetime | None = None,
    min_sales_to_report: int = 2,
    categories: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """
    Build a concise statistical summary from Bazoš + Sbazar `price_history.json`
    (fast/normal disappearances + genuine >=14d stale ceilings) for Gemini prompts.
    When `categories` is provided, includes ONLY entries from those categories.
    Returns `(formatted_text, sale_counts_by_canonical_key)`.
    """
    now = now_utc or datetime.now(timezone.utc)
    listings: dict[str, dict] = history.get("listings") or {}
    if not listings:
        return "", {}

    allowed = {c.strip().lower() for c in categories} if categories is not None else None
    sales_by_key: dict[str, list[tuple[int, float, str, str, str]]] = {}
    stale_by_key: dict[str, list[int]] = {}

    for item_id, entry in listings.items():
        if item_id.startswith("aukro:"):
            continue
        if allowed is not None:
            cat = str(entry.get("category") or "").strip().lower()
            if cat not in allowed:
                continue
        key = str(entry.get("canonical_key") or "")
        price = entry.get("last_price")
        if not key or not price or not is_sane_price(key, price):
            continue
        price_int = int(price)
        max_age = int(entry.get("max_age_days") or 60)
        status = entry.get("status")
        source = _source_from_id(item_id, str(entry.get("source") or ""))

        if status in ("fast_sale", "normal_sale"):
            closed_dt = _parse_dt(entry.get("closed_at") or entry.get("last_seen"))
            if not closed_dt:
                continue
            age_days = max(0.0, (now - closed_dt).total_seconds() / 86400.0)
            if age_days > max_age:
                continue
            tag = "rychle ≤4d" if status == "fast_sale" else "≤14d"
            sales_by_key.setdefault(key, []).append(
                (price_int, age_days, str(entry.get("title") or "")[:70], tag, source)
            )
        elif status == "active" and entry.get("is_stale_unsold"):
            stale_by_key.setdefault(key, []).append(price_int)

    lines: list[str] = []
    sale_counts: dict[str, int] = {}

    for key in sorted(set(sales_by_key.keys()) | set(stale_by_key.keys())):
        sold = sales_by_key.get(key, [])
        stale = stale_by_key.get(key, [])
        min_stale = min(stale) if stale else None

        if len(sold) >= min_sales_to_report:
            stats = compute_price_stats([(p, age) for p, age, _, _, _ in sold])
            if stats is None:
                continue
            sale_counts[key] = stats.count_clean
            fast_cnt = sum(1 for _, _, _, tag, _ in sold if "≤4d" in tag)
            recent = sorted(sold, key=lambda x: x[1])[:4]
            sample_txt = " ; ".join(
                f"[{src}] {t} -> {_fmt_czk(p)} Kč ({tag})" for p, _, t, tag, src in recent
            )
            stale_txt = f" | neprodáno ≥14d od {_fmt_czk(min_stale)} Kč" if min_stale else ""
            lines.append(
                f"- {key} [zmizelo {stats.count_clean} ks ({fast_cnt}× rychle ≤4d)]: "
                f"Q1 {_fmt_czk(stats.q1)} | Medián {_fmt_czk(stats.weighted_median)} | Q3 {_fmt_czk(stats.q3)} Kč"
                f"{stale_txt}\n"
                f"  Vzorky: {sample_txt}"
            )
        else:
            if sold:
                sale_counts[key] = len(sold)
            if min_stale:
                lines.append(
                    f"- {key} [strop ČR]: neprodáno ≥14 dní od {_fmt_czk(min_stale)} Kč (přestřelená nabídková cena)"
                )

    if not lines:
        return "", sale_counts

    header = (
        "VLASTNÍ BAZOŠ + SBAZAR DATABÁZE (Úroveň 2 — pasivně měřeno, očištěno od re-postů a přestřelených stažení, ≤45–60 dní):\n"
        "(Primární tvrdá cena = vždy Aukro Comps [Úroveň 1]. U zmizelých Bazoš/Sbazar inzerátů počítej s běžnou ~5–8 % smlouvací rezervou pod inzerovanou cenou; 'neprodáno ≥14d' = ověřený strop trhu.)\n"
    )
    return header + "\n".join(lines), sale_counts


def export_velocity_stats_summary(history: dict, now_utc: datetime | None = None) -> dict:
    """
    Produce a structured summary of Bazoš + Sbazar `price_history.json` for `docs/market_stats.json`:
      - KPI counts by source & status
      - Aggregated per-category rows (`rows`)
      - Full list of individual tracked listings (`items`) so the web Data Explorer
        can inspect every stored record transparently.
    """
    now = now_utc or datetime.now(timezone.utc)
    listings: dict[str, dict] = history.get("listings") or {}

    counts_by_source = {"Bazoš": 0, "Sbazar": 0}
    counts_by_status = {
        "active": 0,
        "fast_sale": 0,
        "normal_sale": 0,
        "slow_removed": 0,
        "stale_unsold": 0,
        "repost": 0,
        "removed_overpriced": 0,
    }
    by_key: dict[str, dict] = {}
    raw_items: list[dict] = []

    for item_id, entry in listings.items():
        if item_id.startswith("aukro:"):
            continue
        key = str(entry.get("canonical_key") or "")
        price = entry.get("last_price")
        if not key or not price or not is_sane_price(key, price):
            continue
        price_int = int(price)
        init_price = int(entry.get("initial_price") or price_int)
        max_age = int(entry.get("max_age_days") or 60)
        status = str(entry.get("status") or "active")
        source = _source_from_id(item_id, str(entry.get("source") or ""))
        if source in counts_by_source:
            counts_by_source[source] += 1

        first_dt = _parse_dt(entry.get("first_seen")) or now
        days_listed = round(max(0.0, (now - first_dt).total_seconds() / 86400.0), 1)
        is_stale = bool(entry.get("is_stale_unsold")) and status == "active"

        bucket = by_key.setdefault(
            key,
            {
                "name": key,
                "category": str(entry.get("category") or ""),
                "active_prices": [],
                "sales": [],
                "stale_prices": [],
            },
        )

        if status == "active":
            counts_by_status["active"] += 1
            bucket["active_prices"].append(price_int)
            if is_stale:
                counts_by_status["stale_unsold"] += 1
                bucket["stale_prices"].append(price_int)
        elif status in ("fast_sale", "normal_sale"):
            closed_dt = _parse_dt(entry.get("closed_at") or entry.get("last_seen"))
            if not closed_dt:
                continue
            age_days = max(0.0, (now - closed_dt).total_seconds() / 86400.0)
            if age_days > max_age:
                continue
            counts_by_status[status] += 1
            bucket["sales"].append(
                {
                    "price_czk": price_int,
                    "age_days": age_days,
                    "source": source,
                    "title": str(entry.get("title") or "")[:80],
                    "status": status,
                    "days_to_close": entry.get("days_to_close"),
                }
            )
        elif status == "slow_removed":
            counts_by_status["slow_removed"] += 1
        elif status == "repost":
            counts_by_status["repost"] += 1
        elif status == "removed_overpriced":
            counts_by_status["removed_overpriced"] += 1

        raw_items.append(
            {
                "id": item_id,
                "source": source,
                "canonical_key": key,
                "category": str(entry.get("category") or ""),
                "title": str(entry.get("title") or "")[:100],
                "location": str(entry.get("location") or ""),
                "url": str(entry.get("url") or ""),
                "initial_price": init_price,
                "last_price": price_int,
                "status": "stale_unsold" if is_stale else status,
                "days_listed": entry.get("days_to_close") if entry.get("days_to_close") is not None else days_listed,
                "first_seen": str(entry.get("original_first_seen") or entry.get("first_seen") or "")[:10],
                "last_seen": str(entry.get("last_seen") or "")[:10],
            }
        )

    rows: list[dict] = []
    for key in sorted(by_key.keys()):
        b = by_key[key]
        sales = b["sales"]
        stats = compute_price_stats([(s["price_czk"], s["age_days"]) for s in sales]) if sales else None
        recent_sales = sorted(sales, key=lambda s: s["age_days"])[:4]
        rows.append(
            {
                "name": key,
                "category": b["category"],
                "active_count": len(b["active_prices"]),
                "min_active_czk": min(b["active_prices"]) if b["active_prices"] else None,
                "sold_count": stats.count_clean if stats else 0,
                "fast_sale_count": sum(1 for s in sales if s["status"] == "fast_sale"),
                "q1": stats.q1 if stats else None,
                "median": stats.weighted_median if stats else None,
                "q3": stats.q3 if stats else None,
                "min_stale_czk": min(b["stale_prices"]) if b["stale_prices"] else None,
                "samples": [
                    {
                        "source": s["source"],
                        "title": s["title"],
                        "price_czk": s["price_czk"],
                        "status": s["status"],
                        "days_to_close": s["days_to_close"],
                    }
                    for s in recent_sales
                ],
            }
        )

    raw_items.sort(key=lambda it: (it["status"] != "fast_sale", it["status"] != "normal_sale", it["canonical_key"], it["last_price"]))

    return {
        "counts_by_source": counts_by_source,
        "counts_by_status": counts_by_status,
        "total_tracked": len(raw_items),
        "rows": rows,
        "items": raw_items,
    }
