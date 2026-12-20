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
from scrapers.aukro import AUKRO_DETAIL_API, AukroBlockedError, AukroClient
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price
from scrapers.sbazar import is_sbazar_listing_alive

logger = logging.getLogger(__name__)

PRICE_HISTORY_FILE = Path(__file__).resolve().parent / "price_history.json"
LEGACY_BAZOS_HISTORY_FILE = Path(__file__).resolve().parent / "bazos_history.json"

FAST_SALE_MAX_DAYS = 4.0
NORMAL_SALE_MAX_DAYS = 14.0
STALE_UNSOLD_MIN_DAYS = 14.0
MISSING_CHECK_GRACE_HOURS = 6.0

_BAZOS_DELETED_RE = re.compile(
    r"(?:inzer[áa]t\s+byl\s+vymaz[áa]n|inzer[áa]t\s+ji[žz]\s+neexistuje|str[áa]nka\s+nenalezena)",
    re.IGNORECASE,
)
_AUKRO_INACTIVE_STATES = {"ENDED", "CANCELLED", "CLOSED", "SOLD", "ARCHIVED", "DELETED"}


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
    if item_id.startswith("aukro:"):
        return "Aukro"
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
    if _BAZOS_DELETED_RE.search(resp.text) or "popisdetail" not in resp.text:
        return "gone"
    return "alive"


def _check_aukro_status(client: AukroClient, listing_id: str) -> str | None:
    """Return 'alive', 'sold' (confirmed buyer), 'unsold_ended', or None on block/error."""
    raw_id = listing_id.split(":", 1)[1] if ":" in listing_id else listing_id
    url = AUKRO_DETAIL_API.format(item_id=raw_id)
    params = {"pageType": "DETAIL", "requestedFor": "DETAIL"}
    try:
        data = client.request_json("GET", url, params=params, timeout=15)
    except AukroBlockedError:
        raise
    except requests.HTTPError as exc:
        if "404" in str(exc) or "410" in str(exc):
            return "gone"
        return None
    except Exception:
        return None

    buyers = int(data.get("buyersCountRelative") or 0)
    archived = data.get("itemArchived") is True
    state = str(data.get("itemState") or "").upper()
    qty_zero = data.get("quantity") == 0
    ended = False
    ending_str = data.get("endingTime")
    if ending_str:
        end_dt = _parse_dt(str(ending_str))
        if end_dt and end_dt <= datetime.now(timezone.utc):
            ended = True

    if archived or state in _AUKRO_INACTIVE_STATES or qty_zero or ended:
        return "sold" if buyers > 0 or state == "SOLD" or qty_zero else "unsold_ended"
    return "alive"


def load_velocity_history(path: Path = PRICE_HISTORY_FILE) -> dict:
    source_path = path
    if not source_path.exists() and path == PRICE_HISTORY_FILE and LEGACY_BAZOS_HISTORY_FILE.exists():
        source_path = LEGACY_BAZOS_HISTORY_FILE
    if not source_path.exists():
        return {"updated_at": None, "listings": {}}
    try:
        data = json.loads(source_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("listings"), dict):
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
) -> dict[str, int]:
    """
    Unified 3-portal (Bazoš + Sbazar + Aukro Buy-It-Now) Velocity & Sold-Price Tracker:
      1. Records every canonically classified live standalone component across all 3 portals.
      2. For previously active listings missing from today's scrape (>= 6h grace), verifies up to
         `max_liveness_checks` entries across Bazoš / Sbazar / Aukro:
           - confirmed sold (Aukro buyer) or deleted <= 4d -> `fast_sale`
           - deleted within 5–14 days                      -> `normal_sale`
           - ended with 0 buyers (Aukro)                   -> `unsold_ended` (market ceiling!)
           - deleted after > 14 days                       -> `slow_removed`
           - still alive after >= 14 days                  -> `is_stale_unsold = True` (market ceiling!)
      3. Prunes closed records older than 45d (RAM/SSD) / 60d (GPU/CPU/MB).
    """
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    listings: dict[str, dict] = history.setdefault("listings", {})

    added = 0
    updated = 0
    closed_fast = 0
    closed_normal = 0
    pruned = 0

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
        source_name = _source_from_id(item_id, str(obs.get("source") or ""))
        existing = listings.get(item_id)
        if existing is None:
            listings[item_id] = {
                "source": source_name,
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
            prev_price = int(existing.get("last_price") or price_int)
            existing["source"] = source_name
            existing["last_seen"] = now_iso
            existing["last_price"] = price_int
            existing["status"] = "active"
            existing["closed_at"] = None
            # If the seller dropped price by >= 3%, reset the 14-day stale clock so a freshly
            # discounted listing is NOT falsely treated as an unsold ceiling at its new lower price.
            if prev_price > 0 and price_int < prev_price and (prev_price - price_int) / prev_price >= 0.03:
                existing["price_changed_at"] = now_iso
                existing["is_stale_unsold"] = False
            else:
                stale_ref_dt = _parse_dt(existing.get("price_changed_at") or existing.get("first_seen"))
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
    aukro_client: AukroClient | None = None
    aukro_blocked = False

    if to_check and status_checker is None:
        if any(i.startswith("bazos:") for _, i, _ in to_check):
            bazos_sess = requests.Session()
            bazos_sess.headers.update(DEFAULT_HEADERS)
        if any(i.startswith("sbazar:") for _, i, _ in to_check):
            sbazar_sess = requests.Session()
            sbazar_sess.headers.update(DEFAULT_HEADERS)
            sbazar_sess.headers["Accept"] = "application/json, text/plain, */*"
        if any(i.startswith("aukro:") for _, i, _ in to_check):
            aukro_client = AukroClient()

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
            elif item_id.startswith("aukro:") and aukro_client is not None and not aukro_blocked:
                try:
                    outcome = _check_aukro_status(aukro_client, item_id)
                except AukroBlockedError:
                    aukro_blocked = True
                    outcome = None
                if delay_seconds > 0:
                    time.sleep(delay_seconds)

            entry["last_checked"] = now_iso
            first_dt = _parse_dt(entry.get("first_seen")) or now
            days_listed = max(0.0, (now - first_dt).total_seconds() / 86400.0)

            if outcome == "sold":
                entry["closed_at"] = now_iso
                entry["days_to_close"] = round(days_listed, 1)
                entry["status"] = "fast_sale" if days_listed <= FAST_SALE_MAX_DAYS else "normal_sale"
                if entry["status"] == "fast_sale":
                    closed_fast += 1
                else:
                    closed_normal += 1
            elif outcome == "unsold_ended":
                entry["closed_at"] = now_iso
                entry["days_to_close"] = round(days_listed, 1)
                entry["status"] = "unsold_ended"
            elif outcome == "gone":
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
        if aukro_client is not None:
            aukro_client.close()

    # Prune expired closed entries (>45d RAM/SSD, >60d GPU/CPU/MB) & ancient untouched actives
    for item_id in list(listings.keys()):
        entry = listings[item_id]
        max_age = int(entry.get("max_age_days") or 60)
        status = entry.get("status")
        if status in ("fast_sale", "normal_sale", "slow_removed", "unsold_ended"):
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
        "3-portal velocity DB (Bazoš+Sbazar+Aukro): total=%d (+%d new, %d updated, %d checked -> %d fast_sale, %d normal_sale, -%d expired).",
        stats["total"],
        added,
        updated,
        len(to_check),
        closed_fast,
        closed_normal,
        pruned,
    )
    return stats


def format_velocity_history_for_prompt(
    history: dict,
    now_utc: datetime | None = None,
    min_sales_to_report: int = 2,
) -> tuple[str, dict[str, int]]:
    """
    Build a concise multi-portal statistical summary from `price_history.json`
    (Bazoš + Sbazar + Aukro Buy-It-Now fast/normal sales + stale/unsold ceilings)
    for Gemini prompts. Returns `(formatted_text, sale_counts_by_canonical_key)`.
    """
    now = now_utc or datetime.now(timezone.utc)
    listings: dict[str, dict] = history.get("listings") or {}
    if not listings:
        return "", {}

    sales_by_key: dict[str, list[tuple[int, float, str, str, str]]] = {}
    stale_by_key: dict[str, list[int]] = {}

    for item_id, entry in listings.items():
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
        elif status == "unsold_ended" or (status == "active" and entry.get("is_stale_unsold")):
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
                f"- {key} [prodáno/zmizelo {stats.count_clean} ks ({fast_cnt}× rychle ≤4d)]: "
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
        "VLASTNÍ 3-PORTÁLOVÁ DATABÁZE PRODEJŮ (Bazoš + Sbazar + Aukro Kup teď, pasivně měřeno, ≤45–60 dní):\n"
        "(U smazaných inzerátů do 4–14 dnů jde o reálnou tržní hladinu před drobným smlouváním; 'neprodáno ≥14d' = tvrdý strop trhu)\n"
    )
    return header + "\n".join(lines), sale_counts


def export_velocity_stats_summary(history: dict, now_utc: datetime | None = None) -> dict:
    """
    Produce a compact structured summary of `price_history.json` for `docs/market_stats.json`
    so the GitHub Pages dashboard can visualize tracked items, fast/normal sales, and ceilings.
    """
    now = now_utc or datetime.now(timezone.utc)
    listings: dict[str, dict] = history.get("listings") or {}

    counts_by_source = {"Bazoš": 0, "Sbazar": 0, "Aukro": 0}
    counts_by_status = {"active": 0, "fast_sale": 0, "normal_sale": 0, "stale_unsold": 0}
    by_key: dict[str, dict] = {}

    for item_id, entry in listings.items():
        key = str(entry.get("canonical_key") or "")
        price = entry.get("last_price")
        if not key or not price or not is_sane_price(key, price):
            continue
        price_int = int(price)
        max_age = int(entry.get("max_age_days") or 60)
        status = str(entry.get("status") or "active")
        source = _source_from_id(item_id, str(entry.get("source") or ""))
        if source in counts_by_source:
            counts_by_source[source] += 1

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
            if entry.get("is_stale_unsold"):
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
        elif status == "unsold_ended":
            counts_by_status["stale_unsold"] += 1
            bucket["stale_prices"].append(price_int)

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

    return {
        "counts_by_source": counts_by_source,
        "counts_by_status": counts_by_status,
        "total_tracked": len(listings),
        "rows": rows,
    }
