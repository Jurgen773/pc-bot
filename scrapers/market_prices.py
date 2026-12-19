from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from scrapers.aukro import AUKRO_SEARCH_API, AukroBlockedError, AukroClient
from scrapers.classifier import classify_component_title, compute_price_stats, is_sane_price

logger = logging.getLogger(__name__)

# Targeted finished-offer queries across Aukro PC hardware categories.
# Each tuple: (query_text, aukro_category_slug, classifier_hint)
REFERENCE_QUERIES: list[tuple[str, str, str]] = [
    ("4070", "pc-graficke-karty", "gpu"),
    ("4080", "pc-graficke-karty", "gpu"),
    ("4090", "pc-graficke-karty", "gpu"),
    ("5070", "pc-graficke-karty", "gpu"),
    ("5080", "pc-graficke-karty", "gpu"),
    ("5090", "pc-graficke-karty", "gpu"),
    ("7900", "pc-graficke-karty", "gpu"),
    ("9070", "pc-graficke-karty", "gpu"),
    ("7800X3D", "procesory", "cpu"),
    ("9800X3D", "procesory", "cpu"),
    ("7900", "procesory", "cpu"),
    ("7950", "procesory", "cpu"),
    ("9900X", "procesory", "cpu"),
    ("9950", "procesory", "cpu"),
    ("9700X", "procesory", "cpu"),
    ("9600X", "procesory", "cpu"),
    ("Core Ultra", "procesory", "cpu"),
    ("DDR5", "pc-pameti", "ram"),
    ("NVMe", "pc-interni-disky", "ssd"),
    ("AM5", "zakladni-desky", "motherboard"),
    ("Z890", "zakladni-desky", "motherboard"),
]


@dataclass
class _SoldSample:
    offer_id: str
    title: str
    price_czk: int
    age_days: float
    end_date: str
    sale_type: str  # "aukce" or "Kup teď"
    bids: int


@dataclass
class _BucketData:
    canonical_key: str
    category: str
    max_age_days: int
    sold: list[_SoldSample] = field(default_factory=list)
    unsold_prices: list[int] = field(default_factory=list)


def _fmt_czk(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ")


def _parse_age_days(ending_time: str, now_utc: datetime) -> float | None:
    if not ending_time:
        return None
    try:
        dt = datetime.fromisoformat(str(ending_time).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (now_utc - dt).total_seconds() / 86400.0
        return max(0.0, age)
    except ValueError:
        return None


def fetch_aukro_market_stats_detailed(delay_seconds: float = 0.25) -> tuple[str, dict[str, int], list[dict]]:
    """
    Statistical Aukro Comps Engine:
      - Pulls up to 40 recent finished offers per query (BOTH auctions AND sold Buy-It-Now)
      - Enforces strict recency windows (<= 45 days for RAM/SSD, <= 60 days for GPU/CPU/MB;
        prefers <= 30 days whenever >= 3 clean sales exist)
      - Classifies titles via precision-first `classify_component_title` (rejecting broken,
        multi-item, SO-DIMM, and ambiguous titles)
      - Computes IQR-filtered Q1 / Median / Q3, recency-weighted median, Sell-Through Rate (STR %),
        lowest unsold ceiling price, and passes top recent sample titles for AI verification.

    Returns `(formatted_prompt_text, sold_counts_by_canonical_key, structured_rows)`.
    Never raises — returns `("", {}, [])` on network failure or block.
    """
    now_utc = datetime.now(timezone.utc)
    params = {"page": 0, "size": 40, "sort": "endingTime:DESC"}

    buckets: dict[str, _BucketData] = {}
    seen_offer_ids: set[str] = set()

    with AukroClient() as client:
        for query_text, category_slug, cat_hint in REFERENCE_QUERIES:
            payload = {
                "text": query_text,
                "categorySeoUrl": category_slug,
                "subbrandExclusive": False,
                "finished": True,
            }
            try:
                data = client.request_json("POST", AUKRO_SEARCH_API, params=params, json_body=payload, timeout=15)
            except AukroBlockedError as exc:
                logger.info("Aukro market comps skipped: %s", exc)
                return "", {}, []
            except Exception as exc:
                logger.debug("Aukro comps query failed for '%s': %s", query_text, exc)
                continue

            content = data.get("content")
            if not isinstance(content, list):
                continue

            for item in content:
                offer_id = str(item.get("itemId") or "")
                if not offer_id or offer_id in seen_offer_ids:
                    continue

                title = (item.get("itemName") or "").strip()
                cls = classify_component_title(title, category_hint=cat_hint)
                if cls is None:
                    continue

                age_days = _parse_age_days(str(item.get("endingTime") or ""), now_utc)
                if age_days is None or age_days > cls.max_age_days:
                    continue

                price_obj = item.get("price") or {}
                amount = price_obj.get("amount")
                if not amount:
                    continue
                price_czk = int(round(float(amount)))
                if not is_sane_price(cls.canonical_key, price_czk):
                    continue

                seen_offer_ids.add(offer_id)
                bucket = buckets.setdefault(
                    cls.canonical_key,
                    _BucketData(
                        canonical_key=cls.canonical_key,
                        category=cls.category,
                        max_age_days=cls.max_age_days,
                    ),
                )

                buyers = int(item.get("buyersCountRelative") or 0)
                if buyers > 0:
                    sale_type = "aukce" if item.get("auction") else "Kup teď"
                    bucket.sold.append(
                        _SoldSample(
                            offer_id=offer_id,
                            title=title[:85],
                            price_czk=price_czk,
                            age_days=age_days,
                            end_date=str(item.get("endingTime") or "")[:10],
                            sale_type=sale_type,
                            bids=buyers,
                        )
                    )
                else:
                    bucket.unsold_prices.append(price_czk)

            if delay_seconds > 0:
                time.sleep(delay_seconds)

    if not buckets:
        logger.info("Aukro market comps: no clean recent samples collected.")
        return "", {}, []

    lines: list[str] = []
    sold_counts: dict[str, int] = {}
    structured_rows: list[dict] = []

    for key in sorted(buckets.keys()):
        b = buckets[key]
        # Prefer last 30 days when we already have >= 3 sales; otherwise use full 45/60d window
        recent_30 = [s for s in b.sold if s.age_days <= 30.0]
        if len(recent_30) >= 3:
            active_sold = recent_30
            window_label = "≤30 dní"
        else:
            active_sold = b.sold
            window_label = f"≤{b.max_age_days} dní"

        total_finished = len(b.sold) + len(b.unsold_prices)
        if total_finished == 0:
            continue

        str_pct = round((len(b.sold) / total_finished) * 100) if total_finished else 0
        min_unsold = min(b.unsold_prices) if b.unsold_prices else None

        if active_sold:
            stats = compute_price_stats([(s.price_czk, s.age_days) for s in active_sold])
            if stats is None:
                continue
            sold_counts[key] = stats.count_clean
            ordered_samples = sorted(active_sold, key=lambda s: s.age_days)
            sample_strs = [
                f"{s.title} -> {_fmt_czk(s.price_czk)} Kč ({s.sale_type}, {s.end_date})"
                for s in ordered_samples[:4]
            ]
            unsold_part = f" | neprodáno od {_fmt_czk(min_unsold)} Kč" if min_unsold else ""
            lines.append(
                f"- {key} [{window_label}, prodáno {stats.count_clean} ks, STR {str_pct}%]: "
                f"Q1 {_fmt_czk(stats.q1)} | Medián {_fmt_czk(stats.weighted_median)} | Q3 {_fmt_czk(stats.q3)} Kč"
                f"{unsold_part}\n"
                f"  Vzorky: " + " ; ".join(sample_strs)
            )
            structured_rows.append(
                {
                    "name": key,
                    "category": b.category,
                    "window": window_label,
                    "sold_count": stats.count_clean,
                    "unsold_count": len(b.unsold_prices),
                    "str_pct": str_pct,
                    "q1": stats.q1,
                    "median": stats.weighted_median,
                    "q3": stats.q3,
                    "min_unsold_czk": min_unsold,
                    "samples": [
                        {
                            "title": s.title,
                            "price_czk": s.price_czk,
                            "sale_type": s.sale_type,
                            "date": s.end_date,
                        }
                        for s in ordered_samples[:5]
                    ],
                }
            )
        elif min_unsold:
            sold_counts[key] = 0
            lines.append(
                f"- {key} [≤{b.max_age_days} dní, 0 prodejů, STR 0%]: "
                f"NEPRODÁNO od {_fmt_czk(min_unsold)} Kč (strop trhu — nikdo nekoupil)"
            )
            structured_rows.append(
                {
                    "name": key,
                    "category": b.category,
                    "window": f"≤{b.max_age_days} dní",
                    "sold_count": 0,
                    "unsold_count": len(b.unsold_prices),
                    "str_pct": 0,
                    "q1": None,
                    "median": None,
                    "q3": None,
                    "min_unsold_czk": min_unsold,
                    "samples": [],
                }
            )

    if not lines:
        return "", {}, []

    logger.info(
        "Aukro market comps: compiled IQR statistics for %d canonical groups (%d with clean sales).",
        len(lines),
        sum(1 for c in sold_counts.values() if c > 0),
    )
    header = (
        "STATISTIKA UKONČENÝCH PRODEJŮ NA AUKRO.CZ (aukce i prodané Kup teď, očištěno IQR od anomálií, přísně ≤30–60 dní):\n"
        "(Q1 = rychlý prodej / slabší edice, Medián = vážený střed, Q3 = top edice / záruka, STR % = likvidita, 'neprodáno od' = tvrdý strop trhu)\n"
    )
    return header + "\n".join(lines), sold_counts, structured_rows


def fetch_aukro_market_stats(delay_seconds: float = 0.25) -> tuple[str, dict[str, int]]:
    text, counts, _ = fetch_aukro_market_stats_detailed(delay_seconds=delay_seconds)
    return text, counts


def fetch_aukro_sold_price_context(delay_seconds: float = 0.25) -> str:
    """Backwards-compatible wrapper returning only the formatted prompt text."""
    text, _, _ = fetch_aukro_market_stats_detailed(delay_seconds=delay_seconds)
    return text
