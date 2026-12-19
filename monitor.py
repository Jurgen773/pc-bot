from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from deals_store import load_deals, merge_new_deals, prune_inactive_deals, save_deals
from evaluator import evaluate_listings
from notifier import send_deals_email
from scrapers import Listing
from scrapers.aukro import enrich_aukro_details, scrape_aukro_listings
from scrapers.bazos import enrich_bazos_details, scrape_bazos_listings
from scrapers.filters import filter_listings_locally
from scrapers.market_prices import fetch_aukro_sold_price_context

SEEN_FILE = Path(__file__).resolve().parent / "seen.json"
MAX_SEEN_ENTRIES = 15000
FIRST_RUN_EVAL_LIMIT = 150

_BAZOS_DATE_RE = re.compile(r"(\d{1,2})\.\s*(\d{1,2})\.\s*(\d{4})")
_ISO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pc_monitor")


def load_seen(path: Path = SEEN_FILE) -> dict[str, dict]:
    """
    Load smart seen.json in format:
      { "<listing_id>": { "price": <int_or_null>, "last_seen": "<iso_date>" } }
    Also safely migrates legacy formats if encountered.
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
            normalized[str(key)] = {
                "price": price,
                "last_seen": str(val.get("last_seen") or ""),
            }
        else:
            normalized[str(key)] = {
                "price": None,
                "last_seen": str(val or ""),
            }
    return normalized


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


def _date_sort_key(listing: Listing) -> tuple[int, int, int, int]:
    """Sort newest listings first across Bazoš ('19.12. 2026') and Aukro ('2026-12-19')."""
    d = listing.date_posted or ""
    m_iso = _ISO_DATE_RE.search(d)
    if m_iso:
        return (int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)), 1)
    m_cz = _BAZOS_DATE_RE.search(d)
    if m_cz:
        return (int(m_cz.group(3)), int(m_cz.group(2)), int(m_cz.group(1)), 1)
    return (0, 0, 0, 0)


def _select_balanced_newest(
    bazos_list: list[Listing],
    aukro_list: list[Listing],
    total_limit: int,
) -> tuple[list[Listing], list[Listing]]:
    """
    Pick up to `total_limit` newest listings balanced across Bazoš and Aukro
    so both sources get equal coverage during initial/re-evaluation runs.
    """
    b_sorted = sorted(bazos_list, key=_date_sort_key, reverse=True)
    a_sorted = sorted(aukro_list, key=_date_sort_key, reverse=True)

    half = total_limit // 2
    b_take = min(len(b_sorted), half)
    a_take = min(len(a_sorted), total_limit - b_take)

    # Top up from the other source if one had fewer than half
    remaining = total_limit - (b_take + a_take)
    if remaining > 0 and b_take < len(b_sorted):
        extra = min(remaining, len(b_sorted) - b_take)
        b_take += extra
        remaining -= extra
    if remaining > 0 and a_take < len(a_sorted):
        extra = min(remaining, len(a_sorted) - a_take)
        a_take += extra

    selected = b_sorted[:b_take] + a_sorted[:a_take]
    baseline = b_sorted[b_take:] + a_sorted[a_take:]
    return selected, baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor pc.bazos.cz and aukro.cz for top value-for-money PC builds and components."
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only run scrapers + local filter and print listings without calling Gemini or sending email.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run scrapers, local filter, and two-phase Gemini evaluation without sending email or updating files.",
    )
    parser.add_argument(
        "--reset-seen",
        action="store_true",
        help="Ignore existing seen.json and re-evaluate the newest listings across both sources.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of new listings fetched per source (useful for quick local tests).",
    )
    parser.add_argument(
        "--pcs-only",
        action="store_true",
        help="Scrape only whole PC builds.",
    )
    parser.add_argument(
        "--components-only",
        action="store_true",
        help="Scrape only standalone PC components.",
    )
    parser.add_argument(
        "--no-market-context",
        action="store_true",
        help="Skip fetching Aukro ended-auction reference prices.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()

    include_pcs = not args.components_only
    include_components = not args.pcs_only

    reset_env = (os.environ.get("RESET_SEEN") or "").strip().lower() in ("1", "true", "yes")
    reset_requested = args.reset_seen or reset_env

    # 1) Load active dashboard deals (clear completely on reset_seen, otherwise prune ended/deleted)
    if reset_requested:
        deals_data = {"updated_at": None, "updated_at_cz": "", "pc_deals": [], "component_deals": []}
        logger.info("Reset requested: clearing previous active deals from docs/deals.json.")
    else:
        deals_data = load_deals()
        if not args.scrape_only and not args.dry_run:
            prune_inactive_deals(deals_data)

    # 2) Load seen.json (or reset if requested)
    seen_map = {} if reset_requested else load_seen()
    is_first_run = reset_requested or (not SEEN_FILE.exists()) or (len(seen_map) == 0)
    logger.info(
        "Loaded %d previously seen listings from %s (first_run=%s, reset=%s).",
        len(seen_map),
        SEEN_FILE.name,
        is_first_run,
        reset_requested,
    )

    # On first/reset run, defer detail fetching until we pick the balanced newest subset
    fetch_details_now = not is_first_run

    bazos_listings = scrape_bazos_listings(
        include_pcs=include_pcs,
        include_components=include_components,
        seen_map=seen_map,
        max_new_details=args.limit,
        fetch_details=fetch_details_now,
    )
    aukro_listings = scrape_aukro_listings(
        include_pcs=include_pcs,
        include_components=include_components,
        seen_map=seen_map,
        max_new_details=args.limit,
        fetch_details=fetch_details_now,
    )

    raw_new: list[Listing] = bazos_listings + aukro_listings
    logger.info(
        "Discovered %d new/discounted candidate listings (Bazoš: %d, Aukro: %d).",
        len(raw_new),
        len(bazos_listings),
        len(aukro_listings),
    )

    if not raw_new:
        logger.info("No new or discounted listings found.")
        if not args.scrape_only and not args.dry_run:
            save_deals(deals_data)
        return 0

    baseline_only: list[Listing] = []
    if is_first_run:
        to_enrich, baseline_only = _select_balanced_newest(
            bazos_listings,
            aukro_listings,
            total_limit=FIRST_RUN_EVAL_LIMIT,
        )
        logger.info(
            "First/reset run active: evaluating newest %d balanced listings (Bazoš+Aukro), "
            "saving %d older listings as baseline in seen.json.",
            len(to_enrich),
            len(baseline_only),
        )
        enrich_bazos_details(to_enrich)
        enrich_aukro_details(to_enrich)
        raw_new = to_enrich

    listings_by_id = {item.id: item for item in raw_new}
    kept_listings, junk_ids, deferred_ids = filter_listings_locally(raw_new, max_auction_hours=24)

    if args.scrape_only:
        for item in kept_listings:
            tag = f"{item.kind}:{item.component_type}" if item.component_type else item.kind
            drop = (
                f" [SLEVA {item.previous_price_czk} -> {item.price_czk} Kč]"
                if item.previous_price_czk is not None
                else ""
            )
            print(f"[{item.source} | {tag}]{drop} {item.id} | {item.price_raw} | {item.location} | {item.title}")
            print(f"  URL: {item.url}")
            preview = item.description.replace("\n", " ")[:180]
            print(f"  Desc ({len(item.description)} chars): {preview}")
        return 0

    market_context_provider = None if args.no_market_context else fetch_aukro_sold_price_context
    max_finalists = 15 if is_first_run else 10

    result, evaluated_ids = evaluate_listings(
        kept_listings,
        market_context_provider=market_context_provider,
        phase1_batch_size=25,
        max_finalists=max_finalists,
    )
    logger.info(
        "Two-phase Gemini evaluated %d/%d listings -> selected %d PC deal(s) and %d component deal(s).",
        len(evaluated_ids),
        len(kept_listings),
        len(result.pc_deals),
        len(result.component_deals),
    )

    for deal in result.pc_deals:
        logger.info(
            "TOP PC [%s] %s | %s (hodnota %d Kč, rozdíl +%d Kč) -> %s",
            deal.source,
            deal.title,
            deal.listed_price,
            deal.total_estimated_value_czk,
            deal.estimated_profit_or_savings_czk,
            deal.url,
        )

    for deal in result.component_deals:
        logger.info(
            "TOP COMP [%s | %s] %s | %s (tržní %d Kč, -%d %%) -> %s",
            deal.source,
            deal.component_type,
            deal.title,
            deal.listed_price,
            deal.estimated_market_price_czk,
            deal.estimated_discount_pct,
            deal.url,
        )

    if args.dry_run:
        logger.info("Dry-run mode enabled: skipping email notification and state updates.")
        return 0

    if result.pc_deals or result.component_deals:
        send_deals_email(result)
    else:
        logger.info("No top deals found — no email sent.")

    # 3) Update GitHub Pages dashboard (docs/deals.json)
    merge_new_deals(deals_data, result)
    save_deals(deals_data)
    logger.info(
        "Updated docs/deals.json (%d active PC deals, %d active component deals).",
        len(deals_data["pc_deals"]),
        len(deals_data["component_deals"]),
    )

    # 4) Update seen.json (keep deferred >24h auctions unseen)
    now_iso = datetime.now(timezone.utc).isoformat()
    updated_count = 0

    for item_id in evaluated_ids + junk_ids:
        item = listings_by_id.get(item_id)
        if item is not None:
            seen_map[item_id] = {
                "price": item.price_czk,
                "last_seen": now_iso,
            }
            updated_count += 1

    for item in baseline_only:
        seen_map[item.id] = {
            "price": item.price_czk,
            "last_seen": now_iso,
        }
        updated_count += 1

    if updated_count > 0 or reset_requested:
        save_seen(seen_map)
        logger.info(
            "Saved %d total entries to %s (+%d evaluated, +%d junk, +%d baseline, %d deferred auctions kept unseen).",
            len(seen_map),
            SEEN_FILE.name,
            len(evaluated_ids),
            len(junk_ids),
            len(baseline_only),
            len(deferred_ids),
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
