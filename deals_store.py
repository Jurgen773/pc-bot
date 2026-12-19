from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from evaluator import EvaluationResult
from scrapers import DEFAULT_HEADERS
from scrapers.aukro import AUKRO_DETAIL_API, AukroBlockedError, AukroClient

logger = logging.getLogger(__name__)

PRAGUE_TZ = ZoneInfo("Europe/Prague")
DEALS_FILE = Path(__file__).resolve().parent / "docs" / "deals.json"

_BAZOS_DELETED_RE = re.compile(
    r"(?:inzer[áa]t\s+byl\s+vymaz[áa]n|inzer[áa]t\s+ji[žz]\s+neexistuje|str[áa]nka\s+nenalezena)",
    re.IGNORECASE,
)
_AUKRO_INACTIVE_STATES = {"ENDED", "CANCELLED", "CLOSED", "SOLD", "ARCHIVED", "DELETED"}


def load_deals(path: Path = DEALS_FILE) -> dict:
    if not path.exists():
        return {"updated_at": None, "updated_at_cz": "", "pc_deals": [], "component_deals": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "updated_at": data.get("updated_at"),
                "updated_at_cz": data.get("updated_at_cz") or "",
                "pc_deals": data.get("pc_deals") if isinstance(data.get("pc_deals"), list) else [],
                "component_deals": data.get("component_deals") if isinstance(data.get("component_deals"), list) else [],
            }
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting with empty deals.", path, exc)
    return {"updated_at": None, "updated_at_cz": "", "pc_deals": [], "component_deals": []}


def save_deals(data: dict, path: Path = DEALS_FILE) -> None:
    now_prague = datetime.now(PRAGUE_TZ)
    payload = {
        "updated_at": now_prague.isoformat(),
        "updated_at_cz": now_prague.strftime("%d.%m.%Y %H:%M"),
        "pc_deals": data.get("pc_deals", []),
        "component_deals": data.get("component_deals", []),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _is_bazos_listing_alive(session: requests.Session, url: str) -> bool | None:
    """
    Return True if Bazoš listing is still active, False if deleted/expired,
    or None if uncertain (network error / 5xx — caller should keep it).
    """
    try:
        resp = session.get(url, timeout=15, allow_redirects=True)
    except requests.RequestException as exc:
        logger.debug("Bazoš liveness check error for %s: %s", url, exc)
        return None

    if resp.status_code in (404, 410):
        return False
    if resp.status_code >= 500:
        return None
    if resp.status_code != 200:
        return None

    # Bazoš redirects deleted ads back to the category listing (URL no longer contains /inzerat/)
    if "/inzerat/" not in resp.url:
        return False

    resp.encoding = "utf-8"
    html_text = resp.text
    if _BAZOS_DELETED_RE.search(html_text):
        return False
    if "popisdetail" not in html_text:
        return False
    return True


def _is_aukro_listing_alive(client: AukroClient, listing_id: str) -> bool | None:
    """
    Return True if Aukro listing is still active, False if ended/sold/archived/404,
    or None if uncertain (proxy blocked / network error — caller should keep it).
    """
    raw_id = listing_id.split(":", 1)[1] if ":" in listing_id else listing_id
    url = AUKRO_DETAIL_API.format(item_id=raw_id)
    params = {"pageType": "DETAIL", "requestedFor": "DETAIL"}

    try:
        data = client.request_json("GET", url, params=params, timeout=15)
    except AukroBlockedError:
        return None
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

    return True


def prune_inactive_deals(deals_data: dict, delay_seconds: float = 0.25) -> int:
    """
    Verify all currently stored deals on Bazoš and Aukro and remove any that
    were deleted, sold, or ended. Returns number of removed deals.
    """
    all_existing = list(deals_data.get("pc_deals", [])) + list(deals_data.get("component_deals", []))
    if not all_existing:
        return 0

    has_bazos = any(str(d.get("id", "")).startswith("bazos:") for d in all_existing)
    has_aukro = any(str(d.get("id", "")).startswith("aukro:") for d in all_existing)

    bazos_session = requests.Session() if has_bazos else None
    if bazos_session is not None:
        bazos_session.headers.update(DEFAULT_HEADERS)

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
                elif deal_id.startswith("aukro:") and aukro_client is not None:
                    if aukro_blocked:
                        alive = None
                    else:
                        try:
                            alive = _is_aukro_listing_alive(aukro_client, deal_id)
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
        if aukro_client is not None:
            aukro_client.close()

    if removed:
        logger.info("Pruned %d inactive/ended deal(s) from active dashboard.", removed)
    return removed


def merge_new_deals(deals_data: dict, result: EvaluationResult) -> None:
    """Insert or update newly found deals into `deals_data` (preserving original order/timestamps)."""
    now_prague = datetime.now(PRAGUE_TZ)
    found_at_iso = now_prague.isoformat()
    found_at_cz = now_prague.strftime("%d.%m.%Y %H:%M")

    # Merge PC deals
    pc_by_id: dict[str, dict] = {str(d["id"]): d for d in deals_data.get("pc_deals", []) if d.get("id")}
    for pc in result.pc_deals:
        dumped = pc.model_dump()
        dumped["found_at"] = found_at_iso
        dumped["found_at_cz"] = found_at_cz
        pc_by_id[pc.id] = dumped

    deals_data["pc_deals"] = sorted(
        pc_by_id.values(),
        key=lambda d: (d.get("found_at") or "", int(d.get("estimated_profit_or_savings_czk") or 0)),
        reverse=True,
    )

    # Merge component deals
    comp_by_id: dict[str, dict] = {str(d["id"]): d for d in deals_data.get("component_deals", []) if d.get("id")}
    for comp in result.component_deals:
        dumped = comp.model_dump()
        dumped["found_at"] = found_at_iso
        dumped["found_at_cz"] = found_at_cz
        comp_by_id[comp.id] = dumped

    deals_data["component_deals"] = sorted(
        comp_by_id.values(),
        key=lambda d: (d.get("found_at") or "", int(d.get("estimated_discount_pct") or 0)),
        reverse=True,
    )
