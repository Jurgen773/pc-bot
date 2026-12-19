from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from scrapers import DEFAULT_HEADERS
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price

logger = logging.getLogger(__name__)

BAZOS_HISTORY_FILE = Path(__file__).resolve().parent / "bazos_history.json"
FAST_SALE_MAX_DAYS = 4.0
NORMAL_SALE_MAX_DAYS = 14.0
STALE_UNSOLD_MIN_DAYS = 14.0
MISSING_CHECK_GRACE_HOURS = 6.0

_BAZOS_DELETED_RE = re.compile(
    r"(?:inzer[áa]t\s+byl\s+vymaz[áa]n|inzer[áa]t\s+ji[žz]\s+neexistuje|str[áa]nka\s+nenalezena)",
    re.IGNORECASE,
)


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


def _is_bazos_alive(session: requests.Session, url: str) -> bool | None:
    try:
        resp = session.get(url, timeout=15, allow_redirects=True)
    except requests.RequestException:
        return None
    if resp.status_code in (404, 410):
        return False
    if resp.status_code != 200:
        return None
    if "/inzerat/" not in resp.url:
        return False
    resp.encoding = "utf-8"
    if _BAZOS_DELETED_RE.search(resp.text) or "popisdetail" not in resp.text:
        return False
    return True


def load_bazos_history(path: Path = BAZOS_HISTORY_FILE) -> dict:
    if not path.exists():
        return {"updated_at": None, "listings": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("listings"), dict):
            return data
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", path, exc)
    return {"updated_at": None, "listings": {}}


def save_bazos_history(history: dict, path: Path = BAZOS_HISTORY_FILE) -> None:
    history["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_bazos_history(
    history: dict,
    observed_components: dict[str, dict],
    now_utc: datetime | None = None,
    max_liveness_checks: int = 20,
    delay_seconds: float = 0.2,
    liveness_checker: Callable[[str], bool | None] | None = None,
) -> dict[str, int]:
    """
    Passive Bazoš Velocity & Sold-Price Tracker:
      1. Records every canonically classified live component listing (id, first_seen, last_seen, price).
      2. For previously active listings missing from today's scrape (>= 6h grace), verifies up to
         `max_liveness_checks` URLs via HTTP to distinguish real deletion (sale) from pagination drift:
           - deleted within <= 4 days  -> `fast_sale` (high-confidence realized sale price)
           - deleted within 5–14 days  -> `normal_sale`
           - deleted after > 14 days   -> `slow_removed`
           - still alive after >= 14d  -> `is_stale_unsold = True` (hard market ceiling!)
      3. Prunes closed entries older than max_age_days (45d RAM/SSD, 60d GPU/CPU/MB) so the
         database never accumulates stale prices.
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    listings: dict[str, dict] = history.setdefault("listings", {})

    added = 0
    updated = 0
    closed_fast = 0
    closed_normal = 0
    pruned = 0

    # 1) Upsert currently observed live components
    seen_now_ids: set[str] = set()
    for item_id, obs in observed_components.items():
        title = str(obs.get("title") or "").strip()
        price_czk = obs.get("price_czk")
        cat_hint = str(obs.get("component_type") or "")
        cls = classify_component_title(title, category_hint=cat_hint)
        if cls is None or not is_sane_price(cls.canonical_key, price_czk):
            continue

        seen_now_ids.add(item_id)
        price_int = int(price_czk)
        existing = listings.get(item_id)
        if existing is None:
            listings[item_id] = {
                "canonical_key": cls.canonical_key,
                "category": cls.category,
                "max_age_days": cls.max_age_days,
                "title": title[:110],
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
            existing["last_seen"] = now_iso
            existing["last_price"] = price_int
            existing["status"] = "active"
            existing["closed_at"] = None
            first_dt = _parse_dt(existing.get("first_seen"))
            if first_dt and (now - first_dt).total_seconds() / 86400.0 >= STALE_UNSOLD_MIN_DAYS:
                existing["is_stale_unsold"] = True
            updated += 1

    # 2) Verify disappeared active listings (oldest unchecked first, capped at max_liveness_checks)
    missing_candidates: list[tuple[datetime, str, dict]] = []
    for item_id, entry in listings.items():
        if entry.get("status") != "active" or item_id in seen_now_ids:
            continue
        last_dt = _parse_dt(entry.get("last_checked") or entry.get("last_seen"))
        if last_dt is None:
            continue
        hours_since = (now - last_dt).total_seconds() / 3600.0
        if hours_since >= MISSING_CHECK_GRACE_HOURS and entry.get("url"):
            missing_candidates.append((last_dt, item_id, entry))

    missing_candidates.sort(key=lambda t: t[0])
    to_check = missing_candidates[:max_liveness_checks]

    session: requests.Session | None = None
    if to_check and liveness_checker is None:
        session = requests.Session()
        session.headers.update(DEFAULT_HEADERS)

    try:
        for _, item_id, entry in to_check:
            url = str(entry.get("url") or "")
            if liveness_checker is not None:
                alive = liveness_checker(url)
            else:
                assert session is not None
                alive = _is_bazos_alive(session, url)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            entry["last_checked"] = now_iso
            first_dt = _parse_dt(entry.get("first_seen")) or now
            days_listed = max(0.0, (now - first_dt).total_seconds() / 86400.0)

            if alive is False:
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
            elif alive is True:
                if days_listed >= STALE_UNSOLD_MIN_DAYS:
                    entry["is_stale_unsold"] = True
    finally:
        if session is not None:
            session.close()

    # 3) Prune expired closed records (>45d RAM/SSD, >60d GPU/CPU/MB) & ancient untouched actives
    for item_id in list(listings.keys()):
        entry = listings[item_id]
        max_age = int(entry.get("max_age_days") or 60)
        status = entry.get("status")
        if status in ("fast_sale", "normal_sale", "slow_removed"):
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
        "pruned": pruned,
        "total": len(listings),
    }
    logger.info(
        "Bazoš velocity DB: total=%d (+%d new, %d updated, %d checked -> %d fast_sale, %d normal_sale, -%d expired).",
        stats["total"],
        added,
        updated,
        len(to_check),
        closed_fast,
        closed_normal,
        pruned,
    )
    return stats


def format_bazos_history_for_prompt(
    history: dict,
    now_utc: datetime | None = None,
    min_sales_to_report: int = 2,
) -> tuple[str, dict[str, int]]:
    """
    Build a concise statistical summary from `bazos_history.json` (recent fast_sale +
    normal_sale median/Q1/Q3 + lowest stale_unsold ceiling) for Gemini prompts.
    Returns `(formatted_text, sale_counts_by_canonical_key)`.
    """
    now = now_utc or datetime.now(timezone.utc)
    listings: dict[str, dict] = history.get("listings") or {}
    if not listings:
        return "", {}

    sales_by_key: dict[str, list[tuple[int, float, str, str]]] = {}
    stale_by_key: dict[str, list[int]] = {}

    for entry in listings.values():
        key = str(entry.get("canonical_key") or "")
        price = entry.get("last_price")
        if not key or not price or not is_sane_price(key, price):
            continue
        price_int = int(price)
        max_age = int(entry.get("max_age_days") or 60)
        status = entry.get("status")

        if status in ("fast_sale", "normal_sale"):
            closed_dt = _parse_dt(entry.get("closed_at") or entry.get("last_seen"))
            if not closed_dt:
                continue
            age_days = max(0.0, (now - closed_dt).total_seconds() / 86400.0)
            if age_days > max_age:
                continue
            tag = "rychle ≤4d" if status == "fast_sale" else "≤14d"
            sales_by_key.setdefault(key, []).append(
                (price_int, age_days, str(entry.get("title") or "")[:75], tag)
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
            stats = compute_price_stats([(p, age) for p, age, _, _ in sold])
            if stats is None:
                continue
            sale_counts[key] = stats.count_clean
            fast_cnt = sum(1 for _, _, _, tag in sold if "≤4d" in tag)
            recent = sorted(sold, key=lambda x: x[1])[:3]
            sample_txt = " ; ".join(f"{t} -> {_fmt_czk(p)} Kč ({tag})" for p, _, t, tag in recent)
            stale_txt = f" | leží neprodáno ≥14d od {_fmt_czk(min_stale)} Kč" if min_stale else ""
            lines.append(
                f"- {key} [zmizelo/prodáno {stats.count_clean} ks ({fast_cnt}× rychle ≤4d)]: "
                f"Q1 {_fmt_czk(stats.q1)} | Medián {_fmt_czk(stats.weighted_median)} | Q3 {_fmt_czk(stats.q3)} Kč"
                f"{stale_txt}\n"
                f"  Vzorky: {sample_txt}"
            )
        else:
            if sold:
                sale_counts[key] = len(sold)
            if min_stale:
                lines.append(
                    f"- {key} [strop Bazoš]: leží neprodáno ≥14 dní od {_fmt_czk(min_stale)} Kč (přestřelená nabídková cena)"
                )

    if not lines:
        return "", sale_counts

    header = (
        "VLASTNÍ BAZOŠ DATABÁZE RYCHLOSTÍ PRODEJŮ (pasivně měřeno na pc.bazos.cz, ≤45–60 dní):\n"
        "(U smazaných inzerátů do 4–14 dnů jde o horní hranici reálné prodejní ceny před případným drobným smlouváním; 'leží ≥14d' = neprodejný strop)\n"
    )
    return header + "\n".join(lines), sale_counts
