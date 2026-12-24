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
    ("4060", "pc-graficke-karty", "gpu"),
    ("4070", "pc-graficke-karty", "gpu"),
    ("4080", "pc-graficke-karty", "gpu"),
    ("4090", "pc-graficke-karty", "gpu"),
    ("5060", "pc-graficke-karty", "gpu"),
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
    # Reference-only monitor comps (used purely to value monitors bundled inside PC sets)
    ("OLED", "monitory-k-pc", "monitor"),
    ("QHD", "monitory-k-pc", "monitor"),
    ("240Hz", "monitory-k-pc", "monitor"),
    ("144Hz", "monitory-k-pc", "monitor"),
    ("4K", "monitory-k-pc", "monitor"),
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
class _UnsoldSample:
    price_czk: int
    age_days: float
    title: str = ""
    end_date: str = ""
    sale_type: str = ""


@dataclass
class _BucketData:
    canonical_key: str
    category: str
    max_age_days: int
    sold: list[_SoldSample] = field(default_factory=list)
    unsold: list[_UnsoldSample] = field(default_factory=list)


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
                    sale_type = "aukce" if item.get("auction") else "Kup teď"
                    bucket.unsold.append(
                        _UnsoldSample(
                            price_czk=price_czk,
                            age_days=age_days,
                            title=title[:85],
                            end_date=str(item.get("endingTime") or "")[:10],
                            sale_type=sale_type,
                        )
                    )

            if delay_seconds > 0:
                time.sleep(delay_seconds)

    if not buckets:
        logger.info("Aukro market comps: no clean recent samples collected.")
        return "", {}, []
    return compile_aukro_bucket_stats(buckets)


def compile_aukro_bucket_stats(
    buckets: dict[str, _BucketData],
) -> tuple[str, dict[str, int], list[dict]]:
    """
    Compile single-window consistent statistics from raw `_BucketData` buckets.
    Both `sold` and `unsold` offers are sliced to the EXACT same recency window
    (`<= 30 days` whenever >= 3 clean sales exist, else `<= max_age_days`), so
    `sold_count`, `unsold_count`, `min_unsold_czk`, and `str_pct` ALWAYS match.
    """
    lines: list[str] = []
    sold_counts: dict[str, int] = {}
    structured_rows: list[dict] = []

    for key in sorted(buckets.keys()):
        b = buckets[key]
        recent_30_sold = [s for s in b.sold if s.age_days <= 30.0]
        if len(recent_30_sold) >= 3:
            active_sold = recent_30_sold
            active_unsold = [u for u in b.unsold if u.age_days <= 30.0]
            window_label = "≤30 dní"
        else:
            active_sold = list(b.sold)
            active_unsold = list(b.unsold)
            window_label = f"≤{b.max_age_days} dní"

        unsold_prices = [u.price_czk for u in active_unsold]
        unsold_count = len(unsold_prices)
        ordered_unsold = sorted(active_unsold, key=lambda u: u.price_czk)
        unsold_samples = [
            {
                "title": u.title,
                "price_czk": u.price_czk,
                "sale_type": u.sale_type,
                "date": u.end_date,
            }
            for u in ordered_unsold[:3]
            if u.title
        ]

        # Clean unsold floor against single lowball/OEM/0-feedback outliers:
        # - For >= 4 unsold items, use IQR-cleaned lower quartile (Q1) instead of raw min()
        # - For 2–3 unsold items, ignore a single extreme low outlier (< 72% of sold median)
        min_unsold: int | None = None
        if active_unsold:
            if len(active_unsold) >= 4:
                un_stats = compute_price_stats([(u.price_czk, u.age_days) for u in active_unsold])
                min_unsold = un_stats.q1 if un_stats is not None else min(unsold_prices)
            else:
                min_unsold = min(unsold_prices)

        if active_sold:
            stats = compute_price_stats([(s.price_czk, s.age_days) for s in active_sold])
            if stats is None:
                continue
            if active_unsold and 2 <= len(active_unsold) < 4 and stats.weighted_median > 0:
                non_extreme = [p for p in sorted(unsold_prices) if p >= int(stats.weighted_median * 0.72)]
                if non_extreme:
                    min_unsold = non_extreme[0]
            sold_clean = stats.count_clean
            total_in_window = sold_clean + unsold_count
            str_pct = round((sold_clean / total_in_window) * 100) if total_in_window else 0
            sold_counts[key] = sold_clean
            ordered_samples = sorted(active_sold, key=lambda s: s.age_days)
            sample_strs = [
                f"{s.title} -> {_fmt_czk(s.price_czk)} Kč ({s.sale_type}, {s.end_date})"
                for s in ordered_samples[:4]
            ]
            unsold_part = f" | neprodáno ({unsold_count} ks) od {_fmt_czk(min_unsold)} Kč" if min_unsold else ""
            lines.append(
                f"- {key} [{window_label}, prodáno {sold_clean} ks / neprodáno {unsold_count} ks, STR {str_pct}%]: "
                f"Q1 {_fmt_czk(stats.q1)} | Medián {_fmt_czk(stats.weighted_median)} | Q3 {_fmt_czk(stats.q3)} Kč"
                f"{unsold_part}\n"
                f"  Vzorky: " + " ; ".join(sample_strs)
            )
            structured_rows.append(
                {
                    "name": key,
                    "category": b.category,
                    "window": window_label,
                    "sold_count": sold_clean,
                    "unsold_count": unsold_count,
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
                    "unsold_samples": unsold_samples,
                }
            )
        elif min_unsold is not None:
            sold_counts[key] = 0
            lines.append(
                f"- {key} [{window_label}, 0 prodejů / {unsold_count} neprodáno, STR 0%]: "
                f"NEPRODÁNO od {_fmt_czk(min_unsold)} Kč (strop trhu — ověř, zda nejde jen o přestřelené nabídky nad reálnou cenou)"
            )
            structured_rows.append(
                {
                    "name": key,
                    "category": b.category,
                    "window": window_label,
                    "sold_count": 0,
                    "unsold_count": unsold_count,
                    "str_pct": 0,
                    "q1": None,
                    "median": None,
                    "q3": None,
                    "min_unsold_czk": min_unsold,
                    "samples": [],
                    "unsold_samples": unsold_samples,
                }
            )

    if not lines:
        return "", {}, []

    logger.info(
        "Aukro market comps: compiled single-window IQR statistics for %d canonical groups (%d with clean sales).",
        len(lines),
        sum(1 for c in sold_counts.values() if c > 0),
    )
    header = (
        "STATISTIKA UKONČENÝCH PRODEJŮ NA AUKRO.CZ (aukce i prodané Kup teď, očištěno IQR od anomálií, jednotné okno ≤30–60 dní):\n"
        "(Q1 = rychlý prodej / slabší edice, Medián = vážený střed, Q3 = top edice / záruka, STR % = likvidita v daném okně; "
        "POZOR: 0 % STR při vysokém 'neprodáno od' nad tržní cenou znamená přestřelené inzeráty, nikoli neprodejnost za férovou cenu!)\n"
    )
    return header + "\n".join(lines), sold_counts, structured_rows


def format_aukro_rows_for_prompt(
    rows: list[dict],
    categories: set[str] | None = None,
) -> str:
    """
    Format structured Aukro Comps rows (either live or loaded from `docs/market_stats.json`
    cache in `fast_mode`) into the exact prompt text consumed by Phase 2 / price_guide.
    When `categories` is provided, keeps ONLY rows belonging to those categories.
    """
    if not rows:
        return ""
    allowed = {c.strip().lower() for c in categories} if categories is not None else None
    lines: list[str] = []
    for row in rows:
        cat = str(row.get("category") or "").strip().lower()
        if allowed is not None and cat not in allowed:
            continue
        key = str(row.get("name") or "").strip()
        if not key:
            continue
        window_label = str(row.get("window") or "≤60 dní")
        sold_clean = int(row.get("sold_count") or 0)
        unsold_count = int(row.get("unsold_count") or 0)
        str_pct = int(row.get("str_pct") or 0)
        min_unsold = row.get("min_unsold_czk")
        if sold_clean > 0 and row.get("median") is not None:
            q1 = int(row.get("q1") or row["median"])
            med = int(row["median"])
            q3 = int(row.get("q3") or row["median"])
            unsold_part = f" | neprodáno ({unsold_count} ks) od {_fmt_czk(int(min_unsold))} Kč" if min_unsold else ""
            samples = row.get("samples") or []
            sample_strs = [
                f"{s.get('title', '')} -> {_fmt_czk(int(s['price_czk']))} Kč ({s.get('sale_type', '')}, {s.get('date', '')})"
                for s in samples[:4]
                if s.get("price_czk") is not None
            ]
            line = (
                f"- {key} [{window_label}, prodáno {sold_clean} ks / neprodáno {unsold_count} ks, STR {str_pct}%]: "
                f"Q1 {_fmt_czk(q1)} | Medián {_fmt_czk(med)} | Q3 {_fmt_czk(q3)} Kč"
                f"{unsold_part}"
            )
            if sample_strs:
                line += "\n  Vzorky: " + " ; ".join(sample_strs)
            lines.append(line)
        elif min_unsold is not None:
            lines.append(
                f"- {key} [{window_label}, 0 prodejů / {unsold_count} neprodáno, STR 0%]: "
                f"NEPRODÁNO od {_fmt_czk(int(min_unsold))} Kč (strop trhu — ověř, zda nejde jen o přestřelené nabídky nad reálnou cenou)"
            )

    if not lines:
        return ""
    header = (
        "STATISTIKA UKONČENÝCH PRODEJŮ NA AUKRO.CZ (aukce i prodané Kup teď, očištěno IQR od anomálií, jednotné okno ≤30–60 dní):\n"
        "(Q1 = rychlý prodej / slabší edice, Medián = vážený střed, Q3 = top edice / záruka, STR % = likvidita v daném okně; "
        "POZOR: 0 % STR při vysokém 'neprodáno od' nad tržní cenou znamená přestřelené inzeráty, nikoli neprodejnost za férovou cenu!)\n"
    )
    return header + "\n".join(lines)


def annotate_aukro_rows_with_price_context(
    rows: list[dict],
    ref_price_lookup,
) -> list[dict]:
    """
    Annotate Aukro Comps rows with `ref_price_czk` and `str_overpriced_only` so neither
    AI nor the dashboard ever misinterprets `STR 0%` caused solely by overpriced listings
    (e.g. 11 unsold RTX 4070 Super starting from 19 490 Kč vs. 14 000 Kč market price).
    """
    annotated: list[dict] = []
    for row in rows or []:
        r = dict(row)
        ref = ref_price_lookup(str(r.get("name") or "")) if callable(ref_price_lookup) else None
        min_un = r.get("min_unsold_czk")
        sold_cnt = int(r.get("sold_count") or 0)
        str_pct = int(r.get("str_pct") or 0)
        overpriced_only = False
        if ref and min_un:
            if sold_cnt == 0 and min_un >= ref * 1.15:
                overpriced_only = True
            elif str_pct < 20 and min_un >= ref * 1.20:
                overpriced_only = True
        r["ref_price_czk"] = ref
        r["str_overpriced_only"] = overpriced_only
        annotated.append(r)
    return annotated


def fetch_aukro_market_stats(delay_seconds: float = 0.25) -> tuple[str, dict[str, int]]:
    text, counts, _ = fetch_aukro_market_stats_detailed(delay_seconds=delay_seconds)
    return text, counts


def fetch_aukro_sold_price_context(delay_seconds: float = 0.25) -> str:
    """Backwards-compatible wrapper returning only the formatted prompt text."""
    text, _, _ = fetch_aukro_market_stats_detailed(delay_seconds=delay_seconds)
    return text
