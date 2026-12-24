from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from evaluator import EvaluationResult
from geo_cz import estimate_travel_from_prague
from price_guide import extract_hardware_tags, listing_matches_moved_components
from scrapers import DEFAULT_HEADERS, parse_price_czk
from scrapers.aukro import (
    AUKRO_DETAIL_API,
    AukroBlockedError,
    AukroClient,
    _build_price_string,
    _extract_numeric_price,
)
from scrapers.sbazar import is_sbazar_listing_alive

logger = logging.getLogger(__name__)

PRAGUE_TZ = ZoneInfo("Europe/Prague")
DEALS_FILE = Path(__file__).resolve().parent / "docs" / "deals.json"
ACTIVE_DEAL_RECHECK_DAYS = 14

_BAZOS_DELETED_RE = re.compile(
    r"(?:inzer[áa]t\s+byl\s+vymaz[áa]n|inzer[áa]t\s+ji[žz]\s+neexistuje|str[áa]nka\s+nenalezena)",
    re.IGNORECASE,
)
_AUKRO_INACTIVE_STATES = {"ENDED", "CANCELLED", "CLOSED", "SOLD", "ARCHIVED", "DELETED"}


def load_deals(path: Path = DEALS_FILE) -> dict:
    empty = {
        "updated_at": None,
        "updated_at_cz": "",
        "price_guide_updated_cz": "",
        "executive_summary": None,
        "pc_deals": [],
        "component_deals": [],
    }
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "updated_at": data.get("updated_at"),
                "updated_at_cz": data.get("updated_at_cz") or "",
                "price_guide_updated_cz": data.get("price_guide_updated_cz") or "",
                "executive_summary": data.get("executive_summary") if isinstance(data.get("executive_summary"), dict) else None,
                "pc_deals": data.get("pc_deals") if isinstance(data.get("pc_deals"), list) else [],
                "component_deals": data.get("component_deals") if isinstance(data.get("component_deals"), list) else [],
            }
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting with empty deals.", path, exc)
    return empty


def compute_deals_fingerprint(deals_data: dict) -> str:
    """Deterministic fingerprint of current active deals (IDs + listed prices + valuation bounds)."""
    sig_items: list[str] = []
    for d in sorted(deals_data.get("pc_deals", []), key=lambda x: str(x.get("id") or "")):
        sig_items.append(
            f"pc|{d.get('id')}|{d.get('listed_price')}|{d.get('total_min_czk', d.get('total_estimated_value_czk'))}|{d.get('total_max_czk', d.get('total_estimated_value_czk'))}"
        )
    for d in sorted(deals_data.get("component_deals", []), key=lambda x: str(x.get("id") or "")):
        sig_items.append(
            f"comp|{d.get('id')}|{d.get('listed_price')}|{d.get('estimated_market_min_czk', d.get('estimated_market_price_czk'))}|{d.get('estimated_market_max_czk', d.get('estimated_market_price_czk'))}"
        )
    raw = "\n".join(sig_items).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def ensure_deals_metadata(deals_data: dict) -> None:
    """
    Deterministically fill missing Prague travel metadata (`travel_km`, `travel_time`,
    `travel_fuel_czk`) and numeric `current_price_czk` onto active deals without touching
    hardware valuations or prices.
    """
    for bucket_key in ("pc_deals", "component_deals"):
        for d in deals_data.get(bucket_key, []):
            if d.get("current_price_czk") is None and d.get("listed_price"):
                parsed = parse_price_czk(str(d.get("listed_price")))
                if parsed is not None:
                    d["current_price_czk"] = parsed
            if d.get("travel_km") is None and d.get("location"):
                travel = estimate_travel_from_prague(str(d.get("location")))
                if travel is not None:
                    d["travel_km"] = travel.distance_km
                    d["travel_time"] = travel.drive_time
                    d["travel_fuel_czk"] = travel.fuel_roundtrip_czk


def apply_curator_summary(deals_data: dict, summary_obj, fingerprint: str) -> None:
    """
    Persist `executive_summary` into `deals_data`, stamp `is_top_pick` / `top_pick_reason`
    on cards, and backfill `liquidity`, `liquidity_note`, and `verification_risk` onto
    any legacy cards missing them.
    """
    now_cz = datetime.now(PRAGUE_TZ).strftime("%d.%m.%Y %H:%M")
    pc_pick_map = {p.id: p.reason for p in (summary_obj.pc_top_picks or [])}
    comp_pick_map = {p.id: p.reason for p in (summary_obj.component_top_picks or [])}
    liq_map = {
        tag.id: (tag.liquidity, tag.liquidity_note, getattr(tag, "verification_risk", "low"))
        for tag in (getattr(summary_obj, "liquidity_backfill", None) or [])
        if tag.id and tag.liquidity in ("high", "medium", "low")
    }

    for d in deals_data.get("pc_deals", []):
        did = str(d.get("id") or "")
        d["is_top_pick"] = did in pc_pick_map
        d["top_pick_reason"] = pc_pick_map.get(did, "")
        if did in liq_map:
            liq, note, vrisk = liq_map[did]
            if not d.get("liquidity"):
                d["liquidity"], d["liquidity_note"] = liq, note
            if not d.get("verification_risk") and vrisk in ("low", "medium", "high"):
                d["verification_risk"] = vrisk

    for d in deals_data.get("component_deals", []):
        did = str(d.get("id") or "")
        d["is_top_pick"] = did in comp_pick_map
        d["top_pick_reason"] = comp_pick_map.get(did, "")
        if did in liq_map:
            liq, note, vrisk = liq_map[did]
            if not d.get("liquidity"):
                d["liquidity"], d["liquidity_note"] = liq, note
            if not d.get("verification_risk") and vrisk in ("low", "medium", "high"):
                d["verification_risk"] = vrisk

    deals_data["executive_summary"] = {
        "updated_at_cz": now_cz,
        "deals_fingerprint": fingerprint,
        "pc_summary": summary_obj.pc_summary or "",
        "pc_top_picks": [p.model_dump() for p in (summary_obj.pc_top_picks or [])],
        "component_summary": summary_obj.component_summary or "",
        "component_top_picks": [p.model_dump() for p in (summary_obj.component_top_picks or [])],
    }


def save_deals(data: dict, price_guide_updated_cz: str = "", path: Path = DEALS_FILE) -> None:
    now_prague = datetime.now(PRAGUE_TZ)
    payload = {
        "updated_at": now_prague.isoformat(),
        "updated_at_cz": now_prague.strftime("%d.%m.%Y %H:%M"),
        "price_guide_updated_cz": price_guide_updated_cz or data.get("price_guide_updated_cz") or "",
        "executive_summary": data.get("executive_summary"),
        "pc_deals": data.get("pc_deals", []),
        "component_deals": data.get("component_deals", []),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _is_bazos_listing_alive(session: requests.Session, url: str) -> bool | None:
    try:
        resp = session.get(url, timeout=15, allow_redirects=True)
    except requests.RequestException as exc:
        logger.debug("Bazoš liveness check error for %s: %s", url, exc)
        return None

    if resp.status_code in (404, 410):
        return False
    if resp.status_code >= 500 or resp.status_code != 200:
        return None
    if "/inzerat/" not in resp.url:
        return False

    resp.encoding = "utf-8"
    html_text = resp.text
    if _BAZOS_DELETED_RE.search(html_text):
        return False
    if "popisdetail" not in html_text:
        # HTTP 200 on the same /inzerat/ URL without either deletion banner or detail block
        # indicates a transient error/maintenance page — return None so we never falsely prune!
        return None
    return True


def _is_aukro_listing_alive(
    client: AukroClient,
    listing_id: str,
    deal: dict | None = None,
) -> bool | None:
    raw_id = listing_id.split(":", 1)[1] if ":" in listing_id else listing_id
    url = AUKRO_DETAIL_API.format(item_id=raw_id)
    params = {"pageType": "DETAIL", "requestedFor": "DETAIL"}

    try:
        data = client.request_json("GET", url, params=params, timeout=15)
    except AukroBlockedError:
        raise
    except requests.HTTPError as exc:
        msg = str(exc)
        if "404" in msg or "410" in msg:
            return False
        return None
    except Exception as exc:
        logger.debug("Aukro liveness check error for %s: %s", listing_id, exc)
        return None

    if data.get("itemArchived") is True:
        return False
    state = str(data.get("itemState") or "").upper()
    if state in _AUKRO_INACTIVE_STATES:
        return False
    if data.get("quantity") == 0:
        return False

    ending_str = data.get("endingTime")
    if ending_str:
        try:
            end_dt = datetime.fromisoformat(str(ending_str).replace("Z", "+00:00"))
            if end_dt.tzinfo is None:
                end_dt = end_dt.replace(tzinfo=timezone.utc)
            if end_dt <= datetime.now(timezone.utc):
                return False
        except ValueError:
            pass

    # For live Aukro auctions, sync latest bid price & bid count for free and auto-prune if outbid!
    if isinstance(deal, dict) and deal.get("is_auction"):
        live_price = _extract_numeric_price(data)
        live_str = _build_price_string(data)
        bids_raw = data.get("buyersCountRelative") or data.get("biddersCount") or data.get("bidsCount")
        if live_price is not None:
            deal["current_price_czk"] = live_price
        if live_str and live_str != "Cena neuvedena":
            deal["listed_price"] = live_str
        if bids_raw is not None:
            try:
                deal["auction_bids"] = int(bids_raw)
            except (TypeError, ValueError):
                pass
        max_bid = deal.get("max_bid_czk")
        if live_price is not None and max_bid and live_price > int(max_bid):
            logger.info(
                "Aukro auction %s current bid (%d Kč) exceeded max_bid_czk (%d Kč) — pruning.",
                listing_id,
                live_price,
                int(max_bid),
            )
            return False

    return True


def prune_inactive_deals(
    deals_data: dict,
    delay_seconds: float = 0.25,
    local_only: bool = False,
) -> int:
    """
    Verify all currently stored deals on Bazoš, Sbazar, and Aukro and remove any that
    were deleted, sold, ended, or outbid. When `local_only=True` (used in `fast_mode`),
    skips all external HTTP requests and prunes ONLY locally expired Aukro auctions.
    """
    all_existing = list(deals_data.get("pc_deals", [])) + list(deals_data.get("component_deals", []))
    if not all_existing:
        return 0

    has_bazos = (not local_only) and any(str(d.get("id", "")).startswith("bazos:") for d in all_existing)
    has_sbazar = (not local_only) and any(str(d.get("id", "")).startswith("sbazar:") for d in all_existing)
    has_aukro = (not local_only) and any(str(d.get("id", "")).startswith("aukro:") for d in all_existing)

    bazos_session = requests.Session() if has_bazos else None
    if bazos_session is not None:
        bazos_session.headers.update(DEFAULT_HEADERS)

    sbazar_session = requests.Session() if has_sbazar else None
    if sbazar_session is not None:
        sbazar_session.headers.update(DEFAULT_HEADERS)
        sbazar_session.headers["Accept"] = "application/json, text/plain, */*"

    aukro_client = AukroClient() if has_aukro else None
    aukro_blocked = False
    removed = 0

    try:
        for bucket_key in ("pc_deals", "component_deals"):
            kept: list[dict] = []
            for deal in deals_data.get(bucket_key, []):
                deal_id = str(deal.get("id") or "")
                url = str(deal.get("url") or "")
                alive: bool | None = True

                if deal_id.startswith("bazos:") and bazos_session is not None and url:
                    alive = _is_bazos_listing_alive(bazos_session, url)
                    if delay_seconds > 0:
                        time.sleep(delay_seconds)
                elif deal_id.startswith("sbazar:") and sbazar_session is not None:
                    alive = is_sbazar_listing_alive(sbazar_session, deal_id)
                    if delay_seconds > 0:
                        time.sleep(delay_seconds)
                elif deal_id.startswith("aukro:"):
                    # Fast 0-HTTP local check: if auction end timestamp already passed, prune immediately!
                    end_iso = str(deal.get("auction_end_iso") or "").strip()
                    locally_expired = False
                    if deal.get("is_auction") and end_iso:
                        try:
                            end_dt = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
                            if end_dt.tzinfo is None:
                                end_dt = end_dt.replace(tzinfo=timezone.utc)
                            if end_dt <= datetime.now(timezone.utc):
                                locally_expired = True
                        except ValueError:
                            pass
                    if locally_expired:
                        alive = False
                    elif local_only or aukro_client is None or aukro_blocked:
                        alive = None
                    else:
                        try:
                            alive = _is_aukro_listing_alive(aukro_client, deal_id, deal=deal)
                        except AukroBlockedError:
                            aukro_blocked = True
                            alive = None
                        if delay_seconds > 0:
                            time.sleep(delay_seconds)

                if alive is False:
                    logger.info("Removing ended/deleted deal from dashboard: %s (%s)", deal_id, deal.get("title"))
                    removed += 1
                else:
                    kept.append(deal)

            deals_data[bucket_key] = kept
    finally:
        if bazos_session is not None:
            bazos_session.close()
        if sbazar_session is not None:
            sbazar_session.close()
        if aukro_client is not None:
            aukro_client.close()

    if removed:
        logger.info("Pruned %d inactive/ended deal(s) from active dashboard.", removed)
    return removed


def find_deals_needing_recheck(
    deals_data: dict,
    moved_entries: list[dict],
    max_age_days: int = ACTIVE_DEAL_RECHECK_DAYS,
) -> set[str]:
    """
    Return IDs of active deals on the dashboard that should be re-evaluated because:
      - they match a component whose market price cumulatively shifted >= 10%, OR
      - they haven't been re-checked in >= `max_age_days` (14 days).
    """
    now_prague = datetime.now(PRAGUE_TZ)
    recheck_ids: set[str] = set()

    for bucket_key in ("pc_deals", "component_deals"):
        for deal in deals_data.get(bucket_key, []):
            deal_id = str(deal.get("id") or "")
            if not deal_id:
                continue

            # Check if title or components match any moved component (monitors only match pc_deals)
            blob = str(deal.get("title") or "")
            if bucket_key == "pc_deals":
                for p in deal.get("component_breakdown") or []:
                    part_label = str(p.get("part") or "").strip()
                    spec_label = str(p.get("spec") or "").strip()
                    if part_label or spec_label:
                        blob += f"\n{part_label}: {spec_label}"
                applicable_moved = moved_entries
                deal_tags = extract_hardware_tags(blob) if moved_entries else None
            else:
                applicable_moved = [e for e in (moved_entries or []) if str(e.get("category") or "").lower() != "monitor"]
                deal_tags = extract_hardware_tags(blob) if applicable_moved else None
            if applicable_moved and listing_matches_moved_components(blob, applicable_moved, hw_tags=deal_tags):
                recheck_ids.add(deal_id)
                continue

            # Check 14-day TTL
            ts = deal.get("rechecked_at") or deal.get("found_at")
            if ts:
                try:
                    dt = datetime.fromisoformat(str(ts))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=PRAGUE_TZ)
                    if (now_prague - dt) >= timedelta(days=max_age_days):
                        recheck_ids.add(deal_id)
                except ValueError:
                    pass

    return recheck_ids


def apply_recheck_removals(
    deals_data: dict,
    rechecked_ids: set[str],
    surviving_ids: set[str],
) -> int:
    """
    Remove active deals that were re-evaluated against updated market prices
    and no longer meet the profitability threshold.
    """
    dropped_ids = rechecked_ids - surviving_ids
    if not dropped_ids:
        return 0

    removed = 0
    for bucket_key in ("pc_deals", "component_deals"):
        before = deals_data.get(bucket_key, [])
        after = [d for d in before if str(d.get("id") or "") not in dropped_ids]
        removed += len(before) - len(after)
        deals_data[bucket_key] = after

    if removed:
        logger.info("Removed %d active deal(s) that are no longer profitable after market price update.", removed)
    return removed


def merge_new_deals(deals_data: dict, result: EvaluationResult) -> None:
    """Insert or update newly found/rechecked deals into `deals_data`."""
    now_prague = datetime.now(PRAGUE_TZ)
    now_iso = now_prague.isoformat()
    now_cz = now_prague.strftime("%d.%m.%Y %H:%M")

    # Merge PC deals
    pc_by_id: dict[str, dict] = {str(d["id"]): d for d in deals_data.get("pc_deals", []) if d.get("id")}
    for pc in result.pc_deals:
        existing = pc_by_id.get(pc.id)
        dumped = pc.model_dump()
        if existing and existing.get("found_at"):
            dumped["found_at"] = existing["found_at"]
            dumped["found_at_cz"] = existing.get("found_at_cz") or now_cz
            dumped["rechecked_at"] = now_iso
            dumped["rechecked_at_cz"] = now_cz
        else:
            dumped["found_at"] = now_iso
            dumped["found_at_cz"] = now_cz
            dumped["rechecked_at"] = now_iso
            dumped["rechecked_at_cz"] = ""
        pc_by_id[pc.id] = dumped

    deals_data["pc_deals"] = sorted(
        pc_by_id.values(),
        key=lambda d: (d.get("found_at") or "", int(d.get("estimated_profit_or_savings_czk") or 0)),
        reverse=True,
    )

    # Merge component deals
    comp_by_id: dict[str, dict] = {str(d["id"]): d for d in deals_data.get("component_deals", []) if d.get("id")}
    for comp in result.component_deals:
        existing = comp_by_id.get(comp.id)
        dumped = comp.model_dump()
        if existing and existing.get("found_at"):
            dumped["found_at"] = existing["found_at"]
            dumped["found_at_cz"] = existing.get("found_at_cz") or now_cz
            dumped["rechecked_at"] = now_iso
            dumped["rechecked_at_cz"] = now_cz
        else:
            dumped["found_at"] = now_iso
            dumped["found_at_cz"] = now_cz
            dumped["rechecked_at"] = now_iso
            dumped["rechecked_at_cz"] = ""
        comp_by_id[comp.id] = dumped

    deals_data["component_deals"] = sorted(
        comp_by_id.values(),
        key=lambda d: (d.get("found_at") or "", int(d.get("estimated_discount_pct") or 0)),
        reverse=True,
    )
