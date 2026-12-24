from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from deals_store import (
    apply_curator_summary,
    apply_recheck_removals,
    compute_deals_fingerprint,
    ensure_deals_metadata,
    find_deals_needing_recheck,
    load_deals,
    merge_new_deals,
    prune_inactive_deals,
    save_deals,
)
from evaluator import EvaluationResult, curate_top_deals, evaluate_listings, resolve_phase2_categories
from notifier import send_deals_email, send_error_alert_email
from price_guide import (
    extract_hardware_tags,
    format_price_guide_for_prompt,
    get_missing_seed_entries,
    is_price_guide_stale,
    listing_matches_moved_components,
    load_price_guide,
    lookup_guide_price_for_canonical,
    merge_discovered_prices,
    refresh_price_guide,
)
from scrapers import COMPONENT_LABELS_CZ, Listing, parse_price_czk
from scrapers.aukro import enrich_aukro_details, scrape_aukro_listings
from scrapers.bazos import enrich_bazos_details, observe_bazos_monitors, scrape_bazos_listings
from scrapers.filters import filter_listings_locally
from scrapers.market_prices import (
    annotate_aukro_rows_with_price_context,
    fetch_aukro_market_stats_detailed,
    format_aukro_rows_for_prompt,
)
from scrapers.sbazar import enrich_sbazar_details, scrape_sbazar_listings
from velocity_tracker import (
    export_velocity_stats_summary,
    format_velocity_history_for_prompt,
    load_velocity_history,
    save_velocity_history,
    update_velocity_history,
)

SEEN_FILE = Path(__file__).resolve().parent / "seen.json"
DOCS_MARKET_STATS_FILE = Path(__file__).resolve().parent / "docs" / "market_stats.json"
DOCS_SEEN_SUMMARY_FILE = Path(__file__).resolve().parent / "docs" / "seen_summary.json"
PRAGUE_TZ = ZoneInfo("Europe/Prague")
MAX_SEEN_ENTRIES = 8000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pc_monitor")


def load_seen(path: Path = SEEN_FILE) -> dict[str, dict]:
    """
    Load smart seen.json in format:
      { "<id>": { "price": <int|null>, "last_seen": "<iso>", "title": "...", "emailed": <bool>, "emailed_price": <int|null> } }
    """
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", path, exc)
        return {}

    if not isinstance(data, dict):
        return {}

    raw_entries = data["seen"] if "seen" in data and isinstance(data["seen"], dict) else data

    normalized: dict[str, dict] = {}
    for key, val in raw_entries.items():
        if key == "updated_at":
            continue
        if isinstance(val, dict):
            price = val.get("price")
            if price is not None:
                try:
                    price = int(price)
                except (ValueError, TypeError):
                    price = None
            emailed_price = val.get("emailed_price")
            if emailed_price is not None:
                try:
                    emailed_price = int(emailed_price)
                except (ValueError, TypeError):
                    emailed_price = None
            raw_tags = val.get("hw_tags")
            hw_tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else []
            outcome = str(val.get("outcome") or "").strip().lower()
            if outcome not in ("junk", "evaluated", "deal"):
                outcome = "deal" if bool(val.get("emailed", False)) else "evaluated"
            normalized[str(key)] = {
                "price": price,
                "last_seen": str(val.get("last_seen") or ""),
                "title": str(val.get("title") or ""),
                "kind": str(val.get("kind") or ""),
                "component_type": str(val.get("component_type") or ""),
                "location": str(val.get("location") or ""),
                "hw_tags": hw_tags,
                "outcome": outcome,
                "emailed": bool(val.get("emailed", False)),
                "emailed_price": emailed_price,
            }
        else:
            normalized[str(key)] = {
                "price": None,
                "last_seen": str(val or ""),
                "title": "",
                "kind": "",
                "component_type": "",
                "location": "",
                "hw_tags": [],
                "outcome": "evaluated",
                "emailed": False,
                "emailed_price": None,
            }
    return normalized


def save_market_stats_for_dashboard(
    aukro_rows: list[dict] | None,
    velocity_history: dict,
    price_guide: dict | None = None,
    path: Path = DOCS_MARKET_STATS_FILE,
) -> None:
    """Export live Aukro Comps (price-annotated) + Bazoš/Sbazar velocity DB to `docs/market_stats.json`."""
    prev_aukro: list[dict] = []
    prev_aukro_updated = ""
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(old, dict):
                prev_aukro = old.get("aukro_comps") if isinstance(old.get("aukro_comps"), list) else []
                prev_aukro_updated = str(old.get("aukro_updated_at_cz") or "")
        except (OSError, ValueError):
            pass

    now_prague = datetime.now(PRAGUE_TZ)
    now_cz = now_prague.strftime("%d.%m.%Y %H:%M")

    raw_aukro = aukro_rows if aukro_rows else prev_aukro
    final_aukro = annotate_aukro_rows_with_price_context(
        raw_aukro,
        lambda k: lookup_guide_price_for_canonical(k, price_guide),
    )
    final_aukro_updated = now_cz if aukro_rows else prev_aukro_updated

    payload = {
        "updated_at": now_prague.isoformat(),
        "updated_at_cz": now_cz,
        "aukro_updated_at_cz": final_aukro_updated,
        "aukro_comps": final_aukro,
        "velocity": export_velocity_stats_summary(velocity_history),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_seen_summary_for_dashboard(
    seen_map: dict[str, dict],
    path: Path = DOCS_SEEN_SUMMARY_FILE,
) -> None:
    """Export a clean dashboard-ready snapshot of `seen.json` for the web Data Explorer."""
    now_prague = datetime.now(PRAGUE_TZ)
    by_source = {"Bazoš": 0, "Sbazar": 0, "Aukro": 0}
    emailed_count = 0
    null_price_count = 0
    junk_count = 0
    deal_count = 0
    entries: list[dict] = []

    for item_id, val in (seen_map or {}).items():
        if not isinstance(val, dict):
            continue
        if item_id.startswith("bazos:"):
            src = "Bazoš"
        elif item_id.startswith("sbazar:"):
            src = "Sbazar"
        else:
            src = "Aukro"
        by_source[src] += 1
        price = val.get("price")
        if price is None:
            null_price_count += 1
        was_emailed = bool(val.get("emailed", False))
        if was_emailed:
            emailed_count += 1
        outcome = str(val.get("outcome") or ("deal" if was_emailed else "evaluated"))
        if outcome == "junk":
            junk_count += 1
        elif outcome == "deal":
            deal_count += 1
        raw_tags = val.get("hw_tags")
        hw_tags = [str(t) for t in raw_tags[:12]] if isinstance(raw_tags, list) else []
        entries.append(
            {
                "id": item_id,
                "source": src,
                "kind": str(val.get("kind") or ""),
                "title": str(val.get("title") or "")[:110],
                "location": str(val.get("location") or "")[:60],
                "hw_tags": hw_tags,
                "outcome": outcome,
                "price": price,
                "emailed": was_emailed,
                "emailed_price": val.get("emailed_price"),
                "last_seen": str(val.get("last_seen") or "")[:16].replace("T", " "),
            }
        )

    entries.sort(key=lambda e: e["last_seen"], reverse=True)

    payload = {
        "updated_at_cz": now_prague.strftime("%d.%m.%Y %H:%M"),
        "total": len(entries),
        "counts_by_source": by_source,
        "emailed_count": emailed_count,
        "deal_count": deal_count,
        "junk_count": junk_count,
        "null_price_count": null_price_count,
        "items": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def format_liquidity_context_for_curator(
    aukro_rows: list[dict] | None,
    velocity_history: dict | None,
    price_guide: dict | None = None,
    stats_path: Path = DOCS_MARKET_STATS_FILE,
) -> str:
    """
    Build a price-aware hard-data liquidity reference table (Aukro STR % + min_unsold vs
    catalog reference price + Bazoš/Sbazar velocity DB) for the final AI curator pass.
    Explicitly flags 0% STR caused purely by overpriced asking prices so the Curator
    never calls a liquid component a 'ležák'.
    """
    resolved_aukro: list[dict] = list(aukro_rows or [])
    if not resolved_aukro and stats_path.exists():
        try:
            cached = json.loads(stats_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("aukro_comps"), list):
                resolved_aukro = cached["aukro_comps"]
        except (OSError, ValueError):
            pass

    annotated_aukro = annotate_aukro_rows_with_price_context(
        resolved_aukro,
        lambda k: lookup_guide_price_for_canonical(k, price_guide),
    )

    vel_summary = export_velocity_stats_summary(velocity_history) if velocity_history else {}
    vel_rows = vel_summary.get("rows") if isinstance(vel_summary, dict) else []

    by_name: dict[str, dict] = {}
    for row in annotated_aukro:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        by_name.setdefault(name, {})["aukro"] = row

    for row in vel_rows or []:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        by_name.setdefault(name, {})["vel"] = row

    if not by_name:
        return ""

    lines = [
        "TVRDÁ CENOVĚ UKOTVENÁ DATA LIKVIDITY V ČR (Aukro Comps + vlastní Bazoš/Sbazar DB):"
    ]
    for name in sorted(by_name.keys()):
        parts: list[str] = []
        a = by_name[name].get("aukro")
        if a:
            str_pct = a.get("str_pct")
            sold = a.get("sold_count", 0)
            unsold = a.get("unsold_count", 0)
            win = a.get("window") or ""
            min_un = a.get("min_unsold_czk")
            ref_p = a.get("ref_price_czk")
            if a.get("str_overpriced_only") and min_un and ref_p:
                parts.append(
                    f"Aukro: {sold} prod. / {unsold} neprod. ({win}, neprodáno od {min_un} Kč vs. ceník {ref_p} Kč — "
                    f"PŘESTŘELENÉ NABÍDKY, STR {str_pct}% nad trhem NEZNAMENÁ neprodejný ležák!)"
                )
            else:
                un_txt = f", neprodáno od {min_un} Kč" if min_un else ""
                parts.append(f"Aukro STR {str_pct}% ({sold} prod. / {unsold} neprod., {win}{un_txt})")
        v = by_name[name].get("vel")
        if v:
            act = v.get("active_count", 0)
            sold_v = v.get("sold_count", 0)
            fast_v = v.get("fast_sale_count", 0)
            stale_txt = f", leží ≥14d od {v['min_stale_czk']} Kč" if v.get("min_stale_czk") else ""
            parts.append(f"Bazoš/Sbazar DB: {act} aktiv., {sold_v} zmizelo ({fast_v}× ≤4d){stale_txt}")
        if parts:
            lines.append(f"- {name}: " + " | ".join(parts))

    return "\n".join(lines) if len(lines) > 1 else ""


def _maybe_refresh_executive_summary(
    deals_data: dict,
    aukro_rows: list[dict] | None = None,
    velocity_history: dict | None = None,
    price_guide: dict | None = None,
) -> None:
    """
    Run the final Gemini Neon editorial curator ONLY when the active deals list
    actually changed, when no executive summary exists yet, OR once to backfill
    missing `liquidity` / `verification_risk` metadata on legacy active cards.
    """
    ensure_deals_metadata(deals_data)
    pcs = deals_data.get("pc_deals") or []
    comps = deals_data.get("component_deals") or []
    if not pcs and not comps:
        deals_data["executive_summary"] = None
        return

    fp = compute_deals_fingerprint(deals_data)
    existing = deals_data.get("executive_summary")
    needs_backfill = any(
        (not d.get("liquidity")) or (not d.get("verification_risk"))
        for d in [*pcs, *comps]
    )
    if (
        not needs_backfill
        and isinstance(existing, dict)
        and existing.get("deals_fingerprint") == fp
    ):
        logger.info("Active deals unchanged (fp=%s) — keeping existing AI executive summary (0 API calls).", fp)
        return

    liq_ctx = format_liquidity_context_for_curator(aukro_rows, velocity_history, price_guide=price_guide)
    summary = curate_top_deals(pcs, comps, liquidity_context=liq_ctx)
    if summary is not None:
        apply_curator_summary(deals_data, summary, fp)


def save_seen(seen_map: dict[str, dict], path: Path = SEEN_FILE) -> None:
    if len(seen_map) > MAX_SEEN_ENTRIES:
        sorted_items = sorted(
            seen_map.items(),
            key=lambda kv: kv[1].get("last_seen", ""),
            reverse=True,
        )
        seen_map = dict(sorted_items[:MAX_SEEN_ENTRIES])

    ordered = dict(sorted(seen_map.items()))
    path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _filter_deals_for_email(result: EvaluationResult, seen_map: dict[str, dict]) -> EvaluationResult:
    """
    Prevent duplicate email notifications:
      - Send if listing was NEVER emailed before (new deal OR newly profitable after market shift), OR
      - Send if listing had a price drop (`deal_status == 'price_drop'`).
      - Do NOT re-email an already-emailed deal that was only recalculated at the same price.
    """
    pc_to_email = []
    for deal in result.pc_deals:
        prev_entry = seen_map.get(deal.id) or {}
        if deal.deal_status == "price_drop" or not prev_entry.get("emailed"):
            pc_to_email.append(deal)

    comp_to_email = []
    for deal in result.component_deals:
        prev_entry = seen_map.get(deal.id) or {}
        if deal.deal_status == "price_drop" or not prev_entry.get("emailed"):
            comp_to_email.append(deal)

    return EvaluationResult(pc_deals=pc_to_email, component_deals=comp_to_email)


def _fetch_missing_active_rechecks(
    deals_data: dict,
    missing_ids: set[str],
) -> list[Listing]:
    """
    Directly fetch current details for active dashboard deals that need re-evaluation
    (14-day TTL or >=10% market shift) even if they fell off page 1 of search results.
    """
    if not missing_ids:
        return []

    label_to_key = {v.lower(): k for k, v in COMPONENT_LABELS_CZ.items()}
    direct_listings: list[Listing] = []
    for bucket_key, kind in (("pc_deals", "pc"), ("component_deals", "component")):
        for deal in deals_data.get(bucket_key, []):
            deal_id = str(deal.get("id") or "")
            if deal_id not in missing_ids:
                continue
            url = str(deal.get("url") or "")
            if not url:
                continue
            if deal_id.startswith("bazos:"):
                source = "Bazoš"
            elif deal_id.startswith("sbazar:"):
                source = "Sbazar"
            else:
                source = "Aukro"
            listed_price = str(deal.get("listed_price") or "")
            price_czk = deal.get("current_price_czk")
            if price_czk is None:
                price_czk = parse_price_czk(listed_price)
            raw_ctype = str(deal.get("component_type") or "").strip()
            comp_key = label_to_key.get(raw_ctype.lower(), raw_ctype.lower()) if kind == "component" else ""
            direct_listings.append(
                Listing(
                    id=deal_id,
                    source=source,
                    kind=kind,
                    component_type=comp_key,
                    title=str(deal.get("title") or ""),
                    price_raw=listed_price,
                    price_czk=price_czk,
                    reeval_reason="market_update",
                    location=str(deal.get("location") or ""),
                    url=url,
                    ending_time=str(deal.get("auction_end_iso") or ""),
                    is_auction_only=bool(deal.get("is_auction", False)),
                    bids_count=int(deal.get("auction_bids") or 0),
                )
            )

    if direct_listings:
        logger.info("Directly fetching %d older active deal(s) for market-price re-check...", len(direct_listings))
        enrich_bazos_details(direct_listings)
        enrich_sbazar_details(direct_listings)
        enrich_aukro_details(direct_listings)
        # Guard: if detail fetch failed transiently (empty description), skip re-check this run
        # so Phase 2 never drops a valid active deal due to missing description text.
        fetched = [item for item in direct_listings if item.description.strip()]
        if len(fetched) < len(direct_listings):
            logger.warning(
                "Skipped %d active re-check(s) whose detail page could not be fetched transiently.",
                len(direct_listings) - len(fetched),
            )
        return fetched

    return direct_listings


def _load_cached_aukro_rows(stats_path: Path = DOCS_MARKET_STATS_FILE) -> list[dict]:
    """Load previously saved Aukro Comps rows from `docs/market_stats.json` (0 HTTP calls in fast_mode)."""
    if not stats_path.exists():
        return []
    try:
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and isinstance(cached.get("aukro_comps"), list):
            return list(cached["aukro_comps"])
    except (OSError, ValueError):
        pass
    return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor pc.bazos.cz and aukro.cz for top value-for-money PC builds and components."
    )
    parser.add_argument("--scrape-only", action="store_true", help="Only scrape and print listings.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without sending email or writing files.")
    parser.add_argument("--reset-seen", action="store_true", help="Clear seen.json & deals.json and evaluate ALL listings.")
    parser.add_argument("--refresh-prices", action="store_true", help="Force refresh of weekly market_prices.json.")
    parser.add_argument("--fast-mode", action="store_true", help="Fast sniper mode: new listings/drops only, cached Aukro Comps, no DB maintenance.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-source limit for quick local tests.")
    parser.add_argument("--pcs-only", action="store_true", help="Scrape only whole PC builds.")
    parser.add_argument("--components-only", action="store_true", help="Scrape only standalone PC components.")
    parser.add_argument("--no-market-context", action="store_true", help="Skip Aukro ended-auction fetch.")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    include_pcs = not args.components_only
    include_components = not args.pcs_only

    reset_env = (os.environ.get("RESET_SEEN") or "").strip().lower() in ("1", "true", "yes")
    refresh_env = (os.environ.get("REFRESH_PRICES") or "").strip().lower() in ("1", "true", "yes")
    fast_env = (os.environ.get("FAST_MODE") or "").strip().lower() in ("1", "true", "yes")
    reset_requested = args.reset_seen or reset_env
    refresh_requested = args.refresh_prices or refresh_env
    # Safety: reset_seen and refresh_prices ALWAYS run in full mode
    fast_mode = (args.fast_mode or fast_env) and not reset_requested and not refresh_requested

    # 1) Load or clear active dashboard deals, and prune ended/deleted listings
    pruned_deals_count = 0
    if reset_requested:
        deals_data = {
            "updated_at": None,
            "updated_at_cz": "",
            "price_guide_updated_cz": "",
            "executive_summary": None,
            "pc_deals": [],
            "component_deals": [],
        }
        logger.info("Reset requested: clearing previous active deals from docs/deals.json.")
    else:
        deals_data = load_deals()
        if not args.scrape_only and not args.dry_run:
            pruned_deals_count = prune_inactive_deals(deals_data, local_only=fast_mode)

    # 2) Load unified 2-portal velocity DB (`price_history.json`) & weekly price guide (`market_prices.json`)
    run_errors: list[str] = []
    velocity_history = load_velocity_history()
    velocity_context, velocity_sale_counts = format_velocity_history_for_prompt(velocity_history)

    price_guide = load_price_guide()
    aukro_context = ""
    aukro_sale_counts: dict[str, int] = {}
    aukro_rows: list[dict] = []
    moved_entries: list[dict] = []
    velocity_updated_this_run = False

    if fast_mode and not args.no_market_context:
        aukro_rows = _load_cached_aukro_rows()
        aukro_context = format_aukro_rows_for_prompt(aukro_rows)
        logger.info(
            "Fast sniper mode enabled: loaded %d cached Aukro Comps group(s) locally (0 proxy calls).",
            len(aukro_rows),
        )

    def _build_velocity_ref_prices(observed_map: dict[str, dict]) -> dict[str, int]:
        from scrapers.classifier import classify_component_title

        refs: dict[str, int] = {}
        for row in (aukro_rows or []):
            rname = str(row.get("name") or "")
            rmed = row.get("median")
            if rname and rmed:
                refs[rname] = int(rmed)
        for entry in (velocity_history.get("listings") or {}).values():
            ck = str(entry.get("canonical_key") or "")
            if ck and ck not in refs:
                gp = lookup_guide_price_for_canonical(ck, price_guide)
                if gp:
                    refs[ck] = int(gp)
        for obs in observed_map.values():
            obs_cls = classify_component_title(
                str(obs.get("title") or ""),
                category_hint=str(obs.get("component_type") or ""),
            )
            if obs_cls and obs_cls.canonical_key not in refs:
                gp = lookup_guide_price_for_canonical(obs_cls.canonical_key, price_guide)
                if gp:
                    refs[obs_cls.canonical_key] = int(gp)
        return refs

    missing_seeds = get_missing_seed_entries(price_guide)
    needs_full_refresh = (not args.scrape_only) and (not fast_mode) and (refresh_requested or is_price_guide_stale(price_guide))
    needs_seed_backfill = (not args.scrape_only) and (not fast_mode) and (not needs_full_refresh) and bool(missing_seeds)

    if needs_full_refresh or needs_seed_backfill:
        # 2a) Always pull fresh Tier 1 Aukro Comps FIRST
        if not args.no_market_context:
            aukro_context, aukro_sale_counts, aukro_rows = fetch_aukro_market_stats_detailed()
        # 2b) Refresh Bazoš + Sbazar live component/monitor DB BEFORE calling refresh_price_guide
        #     so AI sees up-to-the-minute sales, repost filtering, and migrated canonical buckets!
        if not args.dry_run:
            pre_observed: dict[str, dict] = {}
            try:
                scrape_bazos_listings(
                    include_pcs=False,
                    include_components=True,
                    seen_map={},
                    fetch_details=False,
                    delay_seconds=0.15,
                    observed_components_out=pre_observed,
                )
                observe_bazos_monitors(pre_observed, delay_seconds=0.15)
                scrape_sbazar_listings(
                    include_pcs=False,
                    include_components=True,
                    seen_map={},
                    fetch_details=False,
                    delay_seconds=0.35,
                    observed_components_out=pre_observed,
                )
            except Exception as exc:
                logger.warning("Pre-refresh Bazoš/Sbazar DB update partially failed (%s); continuing with available data.", exc)
            if pre_observed:
                update_velocity_history(
                    velocity_history,
                    pre_observed,
                    max_liveness_checks=30,
                    reference_prices=_build_velocity_ref_prices(pre_observed),
                )
                save_velocity_history(velocity_history)
                velocity_context, velocity_sale_counts = format_velocity_history_for_prompt(velocity_history)
                velocity_updated_this_run = True

        combined_cz_counts = dict(aukro_sale_counts)
        for k, v in velocity_sale_counts.items():
            combined_cz_counts[k] = combined_cz_counts.get(k, 0) + v

        if needs_full_refresh:
            price_guide, moved_entries = refresh_price_guide(
                price_guide,
                aukro_context=aukro_context,
                bazos_context=velocity_context,
                czech_sale_counts=combined_cz_counts,
                errors_out=run_errors,
            )
        else:
            logger.info(
                "Found %d new seed item(s) missing from market_prices.json — pricing ONLY the missing entries (incremental backfill).",
                len(missing_seeds),
            )
            price_guide, moved_entries = refresh_price_guide(
                price_guide,
                aukro_context=aukro_context,
                bazos_context=velocity_context,
                czech_sale_counts=combined_cz_counts,
                errors_out=run_errors,
                only_names=missing_seeds,
            )

    # 3) Load seen.json (or reset) and collect IDs needing re-evaluation due to >=10% market shift or 14d TTL
    seen_map = {} if reset_requested else load_seen()
    is_full_run = reset_requested or (not SEEN_FILE.exists()) or (len(seen_map) == 0)
    if is_full_run and fast_mode:
        fast_mode = False
        logger.info("Empty/reset seen.json detected — disabling fast_mode for full initial run.")

    active_recheck_ids: set[str] = set()
    force_reeval_ids: set[str] = set()
    if not is_full_run:
        active_recheck_ids = find_deals_needing_recheck(deals_data, moved_entries)
        force_reeval_ids.update(active_recheck_ids)
        # Directional zero-AI wake-up:
        #   - Upward price shifts (+10%+) wake up non-junk listings in `seen.json` matching by title OR Python `hw_tags`
        #     (catches even generic-title PCs whose components OR bundled monitor rose in value!).
        #   - Monitor upward shifts wake up ONLY `kind == "pc"` bundles (never standalone components).
        #   - Downward price shifts (-10%-) ONLY recheck active dashboard deals (`active_recheck_ids`),
        #     never wasting API calls re-rejecting already-overpriced listings in `seen.json`!
        upward_moved_core = [
            e
            for e in moved_entries
            if e.get("shift_direction", "up") == "up" and e.get("category") != "monitor"
        ]
        upward_moved_monitors = [
            e
            for e in moved_entries
            if e.get("shift_direction", "up") == "up" and e.get("category") == "monitor"
        ]
        upward_moved = upward_moved_core + upward_moved_monitors
        if upward_moved:
            for item_id, entry in seen_map.items():
                if entry.get("outcome") == "junk":
                    continue
                is_pc = str(entry.get("kind") or "").lower() == "pc"
                applicable_moved = upward_moved if is_pc else upward_moved_core
                if applicable_moved and listing_matches_moved_components(
                    entry.get("title") or "",
                    applicable_moved,
                    hw_tags=entry.get("hw_tags"),
                ):
                    force_reeval_ids.add(item_id)
        if force_reeval_ids:
            logger.info(
                "Market shift / 14d TTL triggered re-evaluation for %d previously seen listing(s) "
                "(%d active deals, %d upward-shifted components).",
                len(force_reeval_ids),
                len(active_recheck_ids),
                len(upward_moved),
            )

    logger.info(
        "Loaded %d previously seen listings from %s (full_run=%s, reset=%s).",
        len(seen_map),
        SEEN_FILE.name,
        is_full_run,
        reset_requested,
    )

    # 4) Scrape Bazoš + Sbazar + Aukro IN PARALLEL across 3 independent domains
    #    (cuts wall-clock latency ~2-3x; in fast_mode all 3 portals use newest-first feeds!)
    observed_all_components: dict[str, dict] = {}
    bazos_obs: dict[str, dict] | None = None if fast_mode else {}
    sbazar_obs: dict[str, dict] | None = None if fast_mode else {}
    sbazar_errs: list[str] = []
    aukro_errs: list[str] = []

    def _run_bazos() -> list[Listing]:
        res = scrape_bazos_listings(
            include_pcs=include_pcs,
            include_components=include_components,
            seen_map=seen_map,
            force_reeval_ids=force_reeval_ids,
            max_new_details=args.limit,
            fetch_details=True,
            observed_components_out=bazos_obs,
            fast_mode=fast_mode,
        )
        if bazos_obs is not None and not args.scrape_only and not args.dry_run and not velocity_updated_this_run:
            observe_bazos_monitors(bazos_obs)
        return res

    def _run_sbazar() -> list[Listing]:
        return scrape_sbazar_listings(
            include_pcs=include_pcs,
            include_components=include_components,
            seen_map=seen_map,
            force_reeval_ids=force_reeval_ids,
            max_new_details=args.limit,
            fetch_details=True,
            observed_components_out=sbazar_obs,
            errors_out=sbazar_errs,
            fast_mode=fast_mode,
        )

    def _run_aukro() -> list[Listing]:
        return scrape_aukro_listings(
            include_pcs=include_pcs,
            include_components=include_components,
            seen_map=seen_map,
            force_reeval_ids=force_reeval_ids,
            max_new_details=args.limit,
            fetch_details=True,
            errors_out=aukro_errs,
            fast_mode=fast_mode,
        )

    with ThreadPoolExecutor(max_workers=3) as scrape_pool:
        fut_bazos = scrape_pool.submit(_run_bazos)
        fut_sbazar = scrape_pool.submit(_run_sbazar)
        fut_aukro = scrape_pool.submit(_run_aukro)
        bazos_listings = fut_bazos.result()
        sbazar_listings = fut_sbazar.result()
        aukro_listings = fut_aukro.result()

    if bazos_obs:
        observed_all_components.update(bazos_obs)
    if sbazar_obs:
        observed_all_components.update(sbazar_obs)
    run_errors.extend(sbazar_errs)
    run_errors.extend(aukro_errs)

    if observed_all_components and not args.scrape_only and not args.dry_run and not velocity_updated_this_run and not fast_mode:
        # Ensure fresh Aukro Comps are fetched BEFORE velocity update so `vel_ref_prices`
        # has live Aukro medians (Tier 1) + price_guide for overpriced-withdrawal capping!
        if not aukro_context and not args.no_market_context:
            aukro_context, aukro_sale_counts, aukro_rows = fetch_aukro_market_stats_detailed()
        update_velocity_history(
            velocity_history,
            observed_all_components,
            max_liveness_checks=30,
            reference_prices=_build_velocity_ref_prices(observed_all_components),
        )
        save_velocity_history(velocity_history)
        velocity_context, velocity_sale_counts = format_velocity_history_for_prompt(velocity_history)

    raw_new: list[Listing] = bazos_listings + sbazar_listings + aukro_listings

    # Directly fetch any active dashboard deals needing re-check that fell off page 1 of search
    if active_recheck_ids:
        found_ids = {item.id for item in raw_new}
        missing_rechecks = active_recheck_ids - found_ids
        if missing_rechecks:
            raw_new.extend(_fetch_missing_active_rechecks(deals_data, missing_rechecks))

    logger.info(
        "Discovered %d candidate listings to process (Bazoš: %d, Sbazar: %d, Aukro: %d).",
        len(raw_new),
        len(bazos_listings),
        len(sbazar_listings),
        len(aukro_listings),
    )

    if not raw_new:
        logger.info("No new, discounted, or re-evaluated listings found.")
        if not args.scrape_only and not args.dry_run:
            if fast_mode:
                if pruned_deals_count > 0:
                    _maybe_refresh_executive_summary(
                        deals_data,
                        aukro_rows=aukro_rows,
                        velocity_history=velocity_history,
                        price_guide=price_guide,
                    )
                    save_deals(deals_data, price_guide_updated_cz=price_guide.get("updated_at_cz") or "")
                    logger.info("Fast mode: pruned %d locally expired Aukro auction(s) from docs/deals.json.", pruned_deals_count)
                else:
                    logger.info("Fast mode: 0 new listings & 0 expired deals — skipping file writes (0 AI calls, 0 git commits).")
            else:
                # Always keep fresh Aukro Comps up to date on full runs
                if not aukro_context and not args.no_market_context:
                    aukro_context, _, aukro_rows = fetch_aukro_market_stats_detailed()
                _maybe_refresh_executive_summary(
                    deals_data,
                    aukro_rows=aukro_rows,
                    velocity_history=velocity_history,
                    price_guide=price_guide,
                )
                save_deals(deals_data, price_guide_updated_cz=price_guide.get("updated_at_cz") or "")
                save_market_stats_for_dashboard(aukro_rows, velocity_history, price_guide=price_guide)
                save_seen_summary_for_dashboard(seen_map)
            if run_errors:
                send_error_alert_email(list(dict.fromkeys(run_errors)))
        return 0

    listings_by_id = {item.id: item for item in raw_new}
    kept_listings, junk_ids, deferred_ids = filter_listings_locally(raw_new, max_auction_hours=15)

    if args.scrape_only:
        for item in kept_listings:
            tag = f"{item.kind}:{item.component_type}" if item.component_type else item.kind
            print(f"[{item.source} | {tag} | {item.reeval_reason}] {item.id} | {item.price_raw} | {item.title}")
        return 0

    # Build market contexts:
    # - Phase 1 (`gemini-helium`): slim compact price guide only (~80% fewer input tokens!)
    # - Phase 2 (`gemini-4-neon`): strict fail-open category slicing (whole PCs, combos, and any
    #   unclassified/typo names ALWAYS receive 100% full context; clean single-category component
    #   batches receive the ENTIRE relevant category from ceník + Aukro Comps + Bazoš/Sbazar DB).
    if not aukro_context and not args.no_market_context and not fast_mode:
        aukro_context, _, aukro_rows = fetch_aukro_market_stats_detailed()
    guide_text = format_price_guide_for_prompt(price_guide)
    phase1_compact_guide = format_price_guide_for_prompt(price_guide, compact=True) or guide_text
    combined_context = "\n\n".join(part for part in (guide_text, aukro_context, velocity_context) if part)

    def _build_phase2_context_for_batch(p2_batch: list[Listing]) -> str:
        cats = resolve_phase2_categories(p2_batch)
        if cats is None:
            logger.info(
                "Phase 2 batch (%d item(s)): sending 100%% FULL market context (%d chars).",
                len(p2_batch),
                len(combined_context),
            )
            return combined_context
        scoped_guide = format_price_guide_for_prompt(price_guide, categories=cats)
        if not scoped_guide:
            return combined_context
        scoped_aukro = format_aukro_rows_for_prompt(aukro_rows, categories=cats) if aukro_rows else aukro_context
        scoped_vel, _ = format_velocity_history_for_prompt(velocity_history, categories=cats)
        scoped_ctx = "\n\n".join(part for part in (scoped_guide, scoped_aukro, scoped_vel) if part)
        logger.info(
            "Phase 2 batch (%d item(s)): scoped to category %s (%d chars vs %d full).",
            len(p2_batch),
            sorted(cats),
            len(scoped_ctx),
            len(combined_context),
        )
        return scoped_ctx

    # Full/reset run evaluates ALL finalists from Phase 1 without cap; regular runs allow up to 40
    max_finalists = None if is_full_run else 40
    rechecked_present_ids = {item.id for item in kept_listings if item.id in active_recheck_ids}
    emailed_price_drop_ids = {
        item.id
        for item in kept_listings
        if item.reeval_reason == "price_drop" and bool((seen_map.get(item.id) or {}).get("emailed", False))
    }

    result, evaluated_ids = evaluate_listings(
        kept_listings,
        market_context=combined_context,
        phase1_market_context=phase1_compact_guide,
        phase2_context_builder=_build_phase2_context_for_batch,
        phase1_batch_size=25,
        phase2_batch_size=10,
        max_finalists=max_finalists,
        skip_phase1_ids=rechecked_present_ids | emailed_price_drop_ids,
        errors_out=run_errors,
    )
    logger.info(
        "Two-phase Gemini evaluated %d/%d listings -> selected %d PC deal(s), %d component deal(s), %d new prices learned.",
        len(evaluated_ids),
        len(kept_listings),
        len(result.pc_deals),
        len(result.component_deals),
        len(result.discovered_prices),
    )

    for deal in result.pc_deals:
        logger.info(
            "TOP PC [%s | %s] %s | %s (hodnota %d–%d Kč, rozdíl %+d až %+d Kč) -> %s",
            deal.source,
            deal.deal_status,
            deal.title,
            deal.listed_price,
            deal.total_min_czk,
            deal.total_max_czk,
            deal.profit_min_czk,
            deal.profit_max_czk,
            deal.url,
        )

    for deal in result.component_deals:
        logger.info(
            "TOP COMP [%s | %s | %s] %s | %s (tržní %d–%d Kč, -%d až -%d %%) -> %s",
            deal.source,
            deal.component_type,
            deal.deal_status,
            deal.title,
            deal.listed_price,
            deal.estimated_market_min_czk,
            deal.estimated_market_max_czk,
            deal.estimated_discount_min_pct,
            deal.estimated_discount_max_pct,
            deal.url,
        )

    if args.dry_run:
        logger.info("Dry-run mode enabled: skipping email notification and state updates.")
        return 0

    # 5) Auto-learn any newly discovered component prices into market_prices.json
    if result.discovered_prices:
        merge_discovered_prices(price_guide, [d.model_dump() for d in result.discovered_prices])

    # 6) Update GitHub Pages dashboard + run final Gemini Neon curator (only if active deals changed)
    surviving_ids = {d.id for d in result.pc_deals} | {d.id for d in result.component_deals}
    evaluated_set = set(evaluated_ids)
    apply_recheck_removals(deals_data, rechecked_present_ids & evaluated_set, surviving_ids)
    merge_new_deals(deals_data, result)
    _maybe_refresh_executive_summary(
        deals_data,
        aukro_rows=aukro_rows,
        velocity_history=velocity_history,
        price_guide=price_guide,
    )

    # Propagate TOP PICK tags onto deals going out in email
    top_pick_map = {
        str(d.get("id")): str(d.get("top_pick_reason") or "")
        for d in [*(deals_data.get("pc_deals") or []), *(deals_data.get("component_deals") or [])]
        if d.get("is_top_pick")
    }
    for d in [*result.pc_deals, *result.component_deals]:
        if d.id in top_pick_map:
            d.is_top_pick = True
            d.top_pick_reason = top_pick_map[d.id]

    # 7) Send email ONLY for newly profitable deals or price drops (no duplicate recheck spam)
    email_result = _filter_deals_for_email(result, seen_map)
    emailed_ids: set[str] = set()
    if email_result.pc_deals or email_result.component_deals:
        if send_deals_email(email_result):
            emailed_ids = {d.id for d in email_result.pc_deals} | {d.id for d in email_result.component_deals}
    else:
        logger.info("No new or price-dropped deals to email.")

    deals_changed = bool(result.pc_deals or result.component_deals or pruned_deals_count or (rechecked_present_ids & evaluated_set))
    if not fast_mode or deals_changed:
        save_deals(deals_data, price_guide_updated_cz=price_guide.get("updated_at_cz") or "")
        logger.info(
            "Updated docs/deals.json (%d active PC deals, %d active component deals).",
            len(deals_data["pc_deals"]),
            len(deals_data["component_deals"]),
        )
    if not fast_mode:
        save_market_stats_for_dashboard(aukro_rows, velocity_history, price_guide=price_guide)

    # 8) Update seen.json (keep deferred >15h auctions unseen; also persist AI-extracted price for 'Dohodou' deals!)
    now_iso = datetime.now(timezone.utc).isoformat()
    ai_extracted_prices: dict[str, int] = {}
    for d in [*result.pc_deals, *result.component_deals]:
        parsed_ai_price = parse_price_czk(d.listed_price)
        if parsed_ai_price is not None:
            ai_extracted_prices[d.id] = parsed_ai_price

    updated_count = 0
    junk_set = set(junk_ids)

    for item_id in evaluated_ids + junk_ids:
        item = listings_by_id.get(item_id)
        if item is None:
            continue
        prev = seen_map.get(item_id) or {}
        effective_price = item.price_czk if item.price_czk is not None else ai_extracted_prices.get(item_id)
        was_emailed = bool(prev.get("emailed", False)) or (item_id in emailed_ids)
        emailed_price = effective_price if item_id in emailed_ids else prev.get("emailed_price")
        if item_id in junk_set:
            outcome = "junk"
            hw_tags: list[str] = []
        else:
            outcome = "deal" if item_id in surviving_ids else "evaluated"
            hw_tags = extract_hardware_tags(item.title, item.description, item.attributes)
        seen_map[item_id] = {
            "price": effective_price,
            "last_seen": now_iso,
            "title": item.title[:140],
            "kind": item.kind,
            "component_type": item.component_type,
            "location": (item.location or "")[:60],
            "hw_tags": hw_tags,
            "outcome": outcome,
            "emailed": was_emailed,
            "emailed_price": emailed_price,
        }
        updated_count += 1

    if updated_count > 0 or reset_requested:
        save_seen(seen_map)
        logger.info(
            "Saved %d total entries to %s (+%d evaluated, +%d junk, %d deferred auctions kept unseen).",
            len(seen_map),
            SEEN_FILE.name,
            len(evaluated_ids),
            len(junk_ids),
            len(deferred_ids),
        )
    if not fast_mode or updated_count > 0 or reset_requested:
        save_seen_summary_for_dashboard(seen_map)

    # 9) Send alert email if Aukro proxy or Gemini API encountered errors
    if run_errors:
        deduped_errors = list(dict.fromkeys(run_errors))
        send_error_alert_email(deduped_errors)

    return 0


if __name__ == "__main__":
    sys.exit(main())
