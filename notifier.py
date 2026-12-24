from __future__ import annotations

import html
import logging
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from zoneinfo import ZoneInfo

from evaluator import ComponentDeal, EvaluationResult, PCDeal

logger = logging.getLogger(__name__)

GMAIL_SMTP_HOST = "smtp.gmail.com"
GMAIL_SMTP_PORT = 465
PRAGUE_TZ = ZoneInfo("Europe/Prague")
DASHBOARD_URL = os.environ.get("DASHBOARD_URL", "https://jurgen773.github.io/pc-bot/")
ACTIONS_URL = os.environ.get("ACTIONS_URL", "https://github.com/Jurgen773/pc-bot/actions")
BUNDLE_DISCOUNT_MULT = 0.88  # -12% for selling a whole PC together instead of parting out
AUKRO_NET_MULT = 0.93  # -7% approximate Aukro selling fee


def _round10(amount: float) -> int:
    return int(round(amount / 10.0) * 10)


def _scale_range_czk(lo: int | None, hi: int | None, fallback: int, mult: float) -> str:
    if lo is not None and hi is not None and lo != hi:
        return f"{_fmt_num(_round10(lo * mult))} – {_fmt_num(_round10(hi * mult))} Kč"
    val = lo if lo is not None else fallback
    return _fmt_czk(_round10(val * mult))


def _fmt_czk(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ") + " Kč"


def _fmt_num(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ")


def _fmt_range_czk(lo: int | None, hi: int | None, fallback: int) -> str:
    if lo is not None and hi is not None and lo != hi:
        return f"{_fmt_num(lo)} – {_fmt_num(hi)} Kč"
    val = lo if lo is not None else fallback
    return _fmt_czk(val)


def _fmt_signed_range_czk(lo: int | None, hi: int | None, fallback: int) -> str:
    if lo is not None and hi is not None and lo != hi:
        s_lo = "+" if lo >= 0 else ""
        s_hi = "+" if hi >= 0 else ""
        return f"{s_lo}{_fmt_num(lo)} až {s_hi}{_fmt_num(hi)} Kč"
    val = lo if lo is not None else fallback
    sign = "+" if val >= 0 else ""
    return f"{sign}{_fmt_czk(val)}"


def _fmt_pct_range(lo: int | None, hi: int | None, fallback: int) -> str:
    if lo is not None and hi is not None and lo != hi:
        return f"{int(lo)}–{int(hi)} %"
    return f"{int(lo if lo is not None else fallback)} %"


def _render_status_badge_html(status: str, prev_price: int | None, curr_price: int | None) -> str:
    if prev_price is not None and curr_price is not None and curr_price < prev_price:
        return (
            f'<span style="display:inline-block;background:#dc2626;color:#ffffff;font-size:11px;'
            f'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            f'SLEVA: {_fmt_czk(prev_price)} &rarr; {_fmt_czk(curr_price)}'
            f"</span>"
        )
    if status == "market_update":
        return (
            '<span style="display:inline-block;background:#7c3aed;color:#ffffff;font-size:11px;'
            'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            'NOVĚ VÝHODNÉ (ZMĚNA TRHU)'
            "</span>"
        )
    return (
        '<span style="display:inline-block;background:#059669;color:#ffffff;font-size:11px;'
        'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
        'NOVÉ'
        "</span>"
    )


def _render_status_text(status: str, prev_price: int | None, curr_price: int | None) -> str:
    if prev_price is not None and curr_price is not None and curr_price < prev_price:
        return f" [SLEVA: {_fmt_czk(prev_price)} -> {_fmt_czk(curr_price)}]"
    if status == "market_update":
        return " [NOVĚ VÝHODNÉ PO ZMĚNĚ TRHU]"
    return " [NOVÉ]"


def _fmt_auction_end_cz(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=PRAGUE_TZ)
        return dt.astimezone(PRAGUE_TZ).strftime("%d.%m. %H:%M")
    except ValueError:
        return iso_str


def _render_auction_badge_html(is_auction: bool, end_iso: str, bids: int) -> str:
    if not is_auction:
        return ""
    end_cz = _fmt_auction_end_cz(end_iso)
    end_part = f" &bull; končí {html.escape(end_cz)}" if end_cz else ""
    return (
        f'<span style="display:inline-block;background:#d97706;color:#ffffff;font-size:11px;'
        f'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
        f'🔨 AUKCE ({bids} příhozů){end_part}'
        f"</span>"
    )


def _source_badge_color(source: str) -> str:
    if source == "Bazoš":
        return "#ff6b00"
    if source == "Sbazar":
        return "#0891b2"
    return "#e11d48"


def _render_top_pick_badge_html(is_top_pick: bool) -> str:
    if not is_top_pick:
        return ""
    return (
        '<span style="display:inline-block;background:#eab308;color:#111827;font-size:11px;'
        'font-weight:800;padding:2px 8px;border-radius:999px;margin-right:6px;">'
        '⭐ TOP VÝBĚR'
        "</span>"
    )


def _render_liquidity_badge_html(liquidity: str | None) -> str:
    lvl = str(liquidity or "").strip().lower()
    if lvl == "high":
        return (
            '<span style="display:inline-block;background:#d1fae5;color:#065f46;font-size:11px;'
            'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            '⚡ Rychlý prodej'
            "</span>"
        )
    if lvl == "low":
        return (
            '<span style="display:inline-block;background:#fee2e2;color:#991b1b;font-size:11px;'
            'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            '🐢 Pomalý prodej'
            "</span>"
        )
    if lvl == "medium":
        return (
            '<span style="display:inline-block;background:#fef3c7;color:#92400e;font-size:11px;'
            'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            '⏱️ Běžný prodej'
            "</span>"
        )
    return ""


def _render_risk_badge_html(risk: str | None) -> str:
    lvl = str(risk or "").strip().lower()
    if lvl == "high":
        return (
            '<span style="display:inline-block;background:#ffedd5;color:#9a3412;font-size:11px;'
            'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">'
            '⚠️ Nutno ověřit'
            "</span>"
        )
    return ""


def _render_travel_inline(deal) -> str:
    km = getattr(deal, "travel_km", None)
    if km is None:
        return ""
    if km <= 15:
        return ' <span style="color:#059669;font-weight:600;">(&bull; v Praze)</span>'
    t_str = getattr(deal, "travel_time", "") or ""
    fuel = getattr(deal, "travel_fuel_czk", None)
    parts = [f"~{km} km"]
    if t_str:
        parts.append(t_str)
    if fuel:
        parts.append(f"palivo ~{_fmt_czk(fuel)}")
    return f' <span style="color:#6b7280;">(&bull; {" &bull; ".join(parts)})</span>'


def _render_liquidity_text(liquidity: str | None, note: str = "") -> str:
    lvl = str(liquidity or "").strip().lower()
    labels = {"high": "Vysoká", "medium": "Střední", "low": "Nízká"}
    if lvl not in labels:
        return ""
    return f"{labels[lvl]} ({note})" if note else labels[lvl]


def _render_pc_card(deal: PCDeal) -> str:
    badge_color = _source_badge_color(deal.source)
    drop_badge = _render_status_badge_html(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
    auction_badge = _render_auction_badge_html(deal.is_auction, deal.auction_end_iso, deal.auction_bids)
    top_badge = _render_top_pick_badge_html(getattr(deal, "is_top_pick", False))
    liq_badge = _render_liquidity_badge_html(getattr(deal, "liquidity", ""))
    risk_badge = _render_risk_badge_html(getattr(deal, "verification_risk", ""))
    travel_html = _render_travel_inline(deal)
    is_whole_unit = bool(getattr(deal, "is_whole_unit_only", False))
    type_label = (
        "Mini PC (jen vcelku)"
        if is_whole_unit
        else ("Polosestava / bez GPU" if deal.is_without_gpu else "Celé PC")
    )
    type_badge = (
        '<span style="display:inline-block;background:#eef2ff;color:#3730a3;font-size:11px;'
        f'font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">{type_label}</span>'
    )

    rows_html: list[str] = []
    for item in deal.component_breakdown:
        note_html = (
            f'<div style="font-size:11px;color:#6b7280;margin-top:2px;">{html.escape(item.price_note)}</div>'
            if getattr(item, "price_note", "")
            else ""
        )
        val_range = _fmt_range_czk(
            getattr(item, "estimated_min_czk", None),
            getattr(item, "estimated_max_czk", None),
            item.estimated_resale_czk,
        )
        rows_html.append(
            f"""
            <tr>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;font-weight:600;color:#374151;white-space:nowrap;vertical-align:top;">{html.escape(item.part)}</td>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;color:#4b5563;vertical-align:top;">{html.escape(item.spec)}{note_html}</td>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;text-align:right;font-weight:600;color:#111827;white-space:nowrap;vertical-align:top;">{val_range}</td>
            </tr>
            """
        )

    total_lo = getattr(deal, "total_min_czk", None)
    total_hi = getattr(deal, "total_max_czk", None)
    total_range_str = _fmt_range_czk(total_lo, total_hi, deal.total_estimated_value_czk)
    total_aukro_str = _scale_range_czk(total_lo, total_hi, deal.total_estimated_value_czk, AUKRO_NET_MULT)
    bundle_range_str = _scale_range_czk(total_lo, total_hi, deal.total_estimated_value_czk, BUNDLE_DISCOUNT_MULT)
    bundle_aukro_str = _scale_range_czk(
        total_lo, total_hi, deal.total_estimated_value_czk, BUNDLE_DISCOUNT_MULT * AUKRO_NET_MULT
    )

    if deal.is_auction and deal.max_bid_czk:
        price_summary_html = (
            f'<span style="font-size:18px;font-weight:700;color:#111827;margin-right:12px;">Aktuálně: {html.escape(deal.listed_price)}</span>'
            f'<span style="display:inline-block;background:#fef3c7;color:#92400e;font-size:13px;font-weight:700;padding:3px 9px;border-radius:6px;">'
            f'Přihodit max. do: {_fmt_czk(deal.max_bid_czk)}'
            f"</span>"
        )
    else:
        profit_str = _fmt_signed_range_czk(
            getattr(deal, "profit_min_czk", None),
            getattr(deal, "profit_max_czk", None),
            deal.estimated_profit_or_savings_czk,
        )
        price_summary_html = (
            f'<span style="font-size:18px;font-weight:700;color:#111827;margin-right:12px;">Cena: {html.escape(deal.listed_price)}</span>'
            f'<span style="display:inline-block;background:#ecfdf5;color:#047857;font-size:13px;font-weight:700;padding:3px 9px;border-radius:6px;">'
            f'Odhadovaný rozdíl/zisk: {profit_str}'
            f"</span>"
        )

    range_summary_html = (
        f'<div style="font-size:12px;color:#6b7280;margin-bottom:8px;">'
        f'<strong>Rozsah ocenění:</strong> {html.escape(deal.range_summary)}'
        f"</div>"
        if getattr(deal, "range_summary", "")
        else ""
    )
    liq_note_html = (
        f'<div style="font-size:12px;color:#6b7280;margin-bottom:10px;">'
        f'<strong>Likvidita:</strong> {html.escape(deal.liquidity_note)}'
        f"</div>"
        if getattr(deal, "liquidity_note", "")
        else ""
    )

    return f"""
    <div style="border:1px solid #e5e7eb;border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;">
      <div style="margin-bottom:6px;">
        <span style="display:inline-block;background:{badge_color};color:#ffffff;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;text-transform:uppercase;letter-spacing:0.4px;margin-right:6px;">
          {html.escape(deal.source)}
        </span>
        {type_badge}
        <span style="font-size:13px;color:#4b5563;">📍 {html.escape(deal.location)}{travel_html}</span>
      </div>
      <div style="margin-bottom:8px;">
        {top_badge}{drop_badge}{auction_badge}{liq_badge}{risk_badge}
      </div>
      <h3 style="margin:0 0 8px 0;font-size:17px;line-height:1.35;color:#111827;">
        <a href="{html.escape(deal.url, quote=True)}" style="color:#111827;text-decoration:none;">
          {html.escape(deal.title)}
        </a>
      </h3>
      <div style="margin-bottom:12px;">
        {price_summary_html}
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:10px;">
        <thead>
          <tr style="background:#f9fafb;border-bottom:1px solid #e5e7eb;">
            <th style="padding:6px 8px;text-align:left;color:#6b7280;font-weight:600;">Komponenta</th>
            <th style="padding:6px 8px;text-align:left;color:#6b7280;font-weight:600;">Specifikace &amp; korekce</th>
            <th style="padding:6px 8px;text-align:right;color:#6b7280;font-weight:600;">Odhad prodeje</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
          {(
              f'''<tr style="background:#f9fafb;">
                <td colspan="2" style="padding:8px;font-weight:700;color:#111827;">Prodej vcelku (nerozebíratelné Mini PC)</td>
                <td style="padding:8px;text-align:right;font-weight:700;color:#059669;white-space:nowrap;">
                  {total_range_str}
                  <div style="font-size:11px;font-weight:500;color:#6b7280;">(po &minus;7&nbsp;% Aukro: {total_aukro_str})</div>
                </td>
              </tr>'''
              if is_whole_unit
              else f'''<tr style="background:#f9fafb;">
                <td colspan="2" style="padding:8px;font-weight:700;color:#111827;">Individuální rozprodej (součet dílů)</td>
                <td style="padding:8px;text-align:right;font-weight:700;color:#059669;white-space:nowrap;">
                  {total_range_str}
                  <div style="font-size:11px;font-weight:500;color:#6b7280;">(po &minus;7&nbsp;% Aukro: {total_aukro_str})</div>
                </td>
              </tr>
              <tr style="background:#f9fafb;border-top:1px solid #e5e7eb;">
                <td colspan="2" style="padding:7px 8px;font-weight:600;color:#4b5563;">Prodej vcelku (bundle &minus;12&nbsp;%)</td>
                <td style="padding:7px 8px;text-align:right;font-weight:600;color:#374151;white-space:nowrap;">
                  {bundle_range_str}
                  <div style="font-size:11px;font-weight:500;color:#6b7280;">(po &minus;7&nbsp;% Aukro: {bundle_aukro_str})</div>
                </td>
              </tr>'''
          )}
        </tbody>
      </table>
      {range_summary_html}
      {liq_note_html}
      <div style="font-size:14px;color:#1f2937;background:#f3f4f6;border-left:3px solid #059669;padding:10px 12px;border-radius:4px;margin-bottom:12px;line-height:1.5;">
        <strong>Verdikt:</strong> {html.escape(deal.verdict)}
      </div>
      <a href="{html.escape(deal.url, quote=True)}" style="display:inline-block;background:#111827;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:8px 14px;border-radius:6px;">
        Otevřít inzerát &rarr;
      </a>
    </div>
    """


def _render_component_card(deal: ComponentDeal) -> str:
    badge_color = _source_badge_color(deal.source)
    drop_badge = _render_status_badge_html(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
    auction_badge = _render_auction_badge_html(deal.is_auction, deal.auction_end_iso, deal.auction_bids)
    top_badge = _render_top_pick_badge_html(getattr(deal, "is_top_pick", False))
    liq_badge = _render_liquidity_badge_html(getattr(deal, "liquidity", ""))
    risk_badge = _render_risk_badge_html(getattr(deal, "verification_risk", ""))
    travel_html = _render_travel_inline(deal)
    liq_note_html = (
        f'<div style="font-size:12px;color:#6b7280;margin-bottom:10px;">'
        f'<strong>Likvidita:</strong> {html.escape(deal.liquidity_note)}'
        f"</div>"
        if getattr(deal, "liquidity_note", "")
        else ""
    )

    m_lo = getattr(deal, "estimated_market_min_czk", None)
    m_hi = getattr(deal, "estimated_market_max_czk", None)
    market_range_str = _fmt_range_czk(m_lo, m_hi, deal.estimated_market_price_czk)
    market_aukro_str = _scale_range_czk(m_lo, m_hi, deal.estimated_market_price_czk, AUKRO_NET_MULT)

    if deal.is_auction and deal.max_bid_czk:
        price_block = (
            f'<span style="font-size:18px;font-weight:700;color:#111827;margin-right:10px;">Aktuálně: {html.escape(deal.listed_price)}</span>'
            f'<span style="font-size:14px;color:#4b5563;margin-right:10px;">Reálná cena v ČR: <strong>{market_range_str}</strong> <span style="font-size:12px;color:#6b7280;">(po &minus;7&nbsp;% Aukro: {market_aukro_str})</span></span>'
            f'<span style="display:inline-block;background:#fef3c7;color:#92400e;font-size:13px;font-weight:700;padding:2px 8px;border-radius:6px;">'
            f'Přihodit max. do: {_fmt_czk(deal.max_bid_czk)}'
            f"</span>"
        )
    else:
        disc_range_str = _fmt_range_czk(
            getattr(deal, "estimated_discount_min_czk", None),
            getattr(deal, "estimated_discount_max_czk", None),
            deal.estimated_discount_czk,
        )
        pct_range_str = _fmt_pct_range(
            getattr(deal, "estimated_discount_min_pct", None),
            getattr(deal, "estimated_discount_max_pct", None),
            deal.estimated_discount_pct,
        )
        price_block = (
            f'<span style="font-size:18px;font-weight:700;color:#111827;margin-right:10px;">Cena: {html.escape(deal.listed_price)}</span>'
            f'<span style="font-size:14px;color:#4b5563;margin-right:10px;">Reálná cena v ČR: <strong>{market_range_str}</strong> <span style="font-size:12px;color:#6b7280;">(po &minus;7&nbsp;% Aukro: {market_aukro_str})</span></span>'
            f'<span style="display:inline-block;background:#ecfdf5;color:#047857;font-size:13px;font-weight:700;padding:2px 8px;border-radius:6px;">'
            f'Sleva / zisk: {disc_range_str} ({pct_range_str})'
            f"</span>"
        )

    return f"""
    <div style="border:1px solid #e5e7eb;border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;">
      <div style="margin-bottom:6px;">
        <span style="display:inline-block;background:{badge_color};color:#ffffff;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;text-transform:uppercase;letter-spacing:0.4px;margin-right:6px;">
          {html.escape(deal.source)}
        </span>
        <span style="display:inline-block;background:#eef2ff;color:#3730a3;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">
          {html.escape(deal.component_type)}
        </span>
        <span style="font-size:13px;color:#4b5563;">📍 {html.escape(deal.location)}{travel_html}</span>
      </div>
      <div style="margin-bottom:8px;">
        {top_badge}{drop_badge}{auction_badge}{liq_badge}{risk_badge}
      </div>
      <h3 style="margin:0 0 8px 0;font-size:17px;line-height:1.35;color:#111827;">
        <a href="{html.escape(deal.url, quote=True)}" style="color:#111827;text-decoration:none;">
          {html.escape(deal.title)}
        </a>
      </h3>
      <div style="margin-bottom:10px;line-height:1.6;">
        {price_block}
      </div>
      <div style="font-size:13px;color:#6b7280;margin-bottom:8px;">
        <strong>Podklad &amp; obhajoba rozsahu:</strong> {html.escape(deal.price_basis)}
      </div>
      {liq_note_html}
      <div style="font-size:14px;color:#1f2937;background:#f3f4f6;border-left:3px solid #2563eb;padding:10px 12px;border-radius:4px;margin-bottom:12px;line-height:1.5;">
        <strong>Verdikt &amp; rizika:</strong> {html.escape(deal.verdict)}
      </div>
      <a href="{html.escape(deal.url, quote=True)}" style="display:inline-block;background:#111827;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:8px 14px;border-radius:6px;">
        Otevřít inzerát &rarr;
      </a>
    </div>
    """


def build_html_email(result: EvaluationResult) -> str:
    now_str = datetime.now(PRAGUE_TZ).strftime("%d.%m.%Y %H:%M")
    pc_count = len(result.pc_deals)
    comp_count = len(result.component_deals)

    sections: list[str] = []

    if result.pc_deals:
        pc_cards = "".join(_render_pc_card(d) for d in result.pc_deals)
        sections.append(
            f"""
            <h2 style="margin:22px 0 12px 0;font-size:18px;color:#111827;border-bottom:2px solid #059669;padding-bottom:6px;">
              1) Výhodné PC sestavy ({pc_count})
            </h2>
            {pc_cards}
            """
        )

    if result.component_deals:
        comp_cards = "".join(_render_component_card(d) for d in result.component_deals)
        sections.append(
            f"""
            <h2 style="margin:22px 0 12px 0;font-size:18px;color:#111827;border-bottom:2px solid #2563eb;padding-bottom:6px;">
              2) Výhodné dílčí komponenty ({comp_count})
            </h2>
            {comp_cards}
            """
        )

    return f"""<!DOCTYPE html>
<html lang="cs">
<head><meta charset="utf-8"></head>
<body style="margin:0;padding:20px;background:#f9fafb;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#111827;">
  <div style="max-width:720px;margin:0 auto;">
    <div style="margin-bottom:16px;">
      <h1 style="margin:0 0 4px 0;font-size:21px;color:#111827;">
        PC Deal Monitor &mdash; {pc_count} PC + {comp_count} komponent
      </h1>
      <div style="font-size:13px;color:#6b7280;">Nalezeno {now_str} na pc.bazos.cz, sbazar.cz a aukro.cz (oceněno vůči reálným českým prodejním cenám)</div>
    </div>
    {"".join(sections)}
    <div style="text-align:center;margin-top:22px;">
      <a href="{html.escape(DASHBOARD_URL, quote=True)}" style="display:inline-block;background:#2563eb;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:9px 16px;border-radius:8px;margin-bottom:10px;">
        Zobrazit všechny aktivní nabídky na webu &rarr;
      </a>
      <div style="font-size:12px;color:#9ca3af;">
        Automaticky vyhodnoceno pomocí dvoufázového Gemini API + Google Search grounding + statistiky Aukro/Bazoš/Sbazar.
      </div>
    </div>
  </div>
</body>
</html>"""


def build_plain_text(result: EvaluationResult) -> str:
    lines: list[str] = [
        f"PC Deal Monitor — {len(result.pc_deals)} PC sestav, {len(result.component_deals)} dílčích komponent\n"
    ]

    if result.pc_deals:
        lines.append("=== 1) VÝHODNÉ PC SESTAVY ===")
        for idx, deal in enumerate(result.pc_deals, start=1):
            drop_txt = _render_status_text(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
            is_whole = bool(getattr(deal, "is_whole_unit_only", False))
            nogpu_txt = " [MINI PC JEN VCELKU]" if is_whole else (" [BEZ GPU / SET]" if deal.is_without_gpu else "")
            auct_txt = (
                f" [AUKCE {deal.auction_bids} příhozů, končí {_fmt_auction_end_cz(deal.auction_end_iso)}]"
                if deal.is_auction
                else ""
            )
            lines.append(f"\n{idx}. [{deal.source}]{drop_txt}{nogpu_txt}{auct_txt} {deal.title}")
            lines.append(f"   Cena: {deal.listed_price} | Lokalita: {deal.location}")
            lines.append("   Rozpis odhadované prodejní ceny:")
            for part in deal.component_breakdown:
                prange = _fmt_range_czk(
                    getattr(part, "estimated_min_czk", None),
                    getattr(part, "estimated_max_czk", None),
                    part.estimated_resale_czk,
                )
                pnote = f" — {part.price_note}" if getattr(part, "price_note", "") else ""
                lines.append(f"     - {part.part} ({part.spec}): {prange}{pnote}")
            tot_lo = getattr(deal, "total_min_czk", None)
            tot_hi = getattr(deal, "total_max_czk", None)
            tot_range = _fmt_range_czk(tot_lo, tot_hi, deal.total_estimated_value_czk)
            tot_aukro = _scale_range_czk(tot_lo, tot_hi, deal.total_estimated_value_czk, AUKRO_NET_MULT)
            bnd_range = _scale_range_czk(tot_lo, tot_hi, deal.total_estimated_value_czk, BUNDLE_DISCOUNT_MULT)
            bnd_aukro = _scale_range_czk(
                tot_lo, tot_hi, deal.total_estimated_value_czk, BUNDLE_DISCOUNT_MULT * AUKRO_NET_MULT
            )
            if is_whole:
                lines.append(f"   Prodej vcelku (Mini PC): {tot_range} (po -7 % Aukro: {tot_aukro})")
            else:
                lines.append(f"   Individuální rozprodej: {tot_range} (po -7 % Aukro: {tot_aukro})")
                lines.append(f"   Prodej vcelku (bundle -12 %): {bnd_range} (po -7 % Aukro: {bnd_aukro})")
            if deal.is_auction and deal.max_bid_czk:
                lines.append(f"   Přihodit max. do: {_fmt_czk(deal.max_bid_czk)}")
            else:
                prof_range = _fmt_signed_range_czk(
                    getattr(deal, "profit_min_czk", None),
                    getattr(deal, "profit_max_czk", None),
                    deal.estimated_profit_or_savings_czk,
                )
                profit_mode = "prodej vcelku" if is_whole else "rozprodej"
                lines.append(f"   Odhadovaný rozdíl/zisk ({profit_mode}): {prof_range}")
            if getattr(deal, "range_summary", ""):
                lines.append(f"   Rozsah ocenění: {deal.range_summary}")
            liq_txt = _render_liquidity_text(getattr(deal, "liquidity", ""), getattr(deal, "liquidity_note", ""))
            if liq_txt:
                lines.append(f"   Likvidita: {liq_txt}")
            lines.append(f"   Verdikt: {deal.verdict}")
            lines.append(f"   Odkaz: {deal.url}")

    if result.component_deals:
        lines.append("\n=== 2) VÝHODNÉ DÍLČÍ KOMPONENTY ===")
        for idx, deal in enumerate(result.component_deals, start=1):
            drop_txt = _render_status_text(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
            auct_txt = (
                f" [AUKCE {deal.auction_bids} příhozů, končí {_fmt_auction_end_cz(deal.auction_end_iso)}]"
                if deal.is_auction
                else ""
            )
            m_lo = getattr(deal, "estimated_market_min_czk", None)
            m_hi = getattr(deal, "estimated_market_max_czk", None)
            mrange = _fmt_range_czk(m_lo, m_hi, deal.estimated_market_price_czk)
            maukro = _scale_range_czk(m_lo, m_hi, deal.estimated_market_price_czk, AUKRO_NET_MULT)
            lines.append(f"\n{idx}. [{deal.source} | {deal.component_type}]{drop_txt}{auct_txt} {deal.title}")
            lines.append(f"   Cena: {deal.listed_price} | Lokalita: {deal.location}")
            if deal.is_auction and deal.max_bid_czk:
                lines.append(
                    f"   Odhad reálné prodejní ceny v ČR: {mrange} (po -7 % Aukro: {maukro}) "
                    f"| Přihodit max. do: {_fmt_czk(deal.max_bid_czk)}"
                )
            else:
                drange = _fmt_range_czk(
                    getattr(deal, "estimated_discount_min_czk", None),
                    getattr(deal, "estimated_discount_max_czk", None),
                    deal.estimated_discount_czk,
                )
                prange = _fmt_pct_range(
                    getattr(deal, "estimated_discount_min_pct", None),
                    getattr(deal, "estimated_discount_max_pct", None),
                    deal.estimated_discount_pct,
                )
                lines.append(
                    f"   Odhad reálné prodejní ceny v ČR: {mrange} (po -7 % Aukro: {maukro}) "
                    f"| sleva {drange} ({prange})"
                )
            lines.append(f"   Podklad & rozsah: {deal.price_basis}")
            liq_txt = _render_liquidity_text(getattr(deal, "liquidity", ""), getattr(deal, "liquidity_note", ""))
            if liq_txt:
                lines.append(f"   Likvidita: {liq_txt}")
            lines.append(f"   Verdikt & rizika: {deal.verdict}")
            lines.append(f"   Odkaz: {deal.url}")

    lines.append(f"\nVšechny aktivní nabídky na webu: {DASHBOARD_URL}")
    return "\n".join(lines)


def send_deals_email(
    result: EvaluationResult,
    gmail_user: str | None = None,
    gmail_app_password: str | None = None,
) -> bool:
    """
    Send a two-section HTML email with top PC builds and standalone components
    via Gmail SMTP SSL (port 465). Does nothing if both lists are empty.
    """
    pc_count = len(result.pc_deals)
    comp_count = len(result.component_deals)
    if pc_count == 0 and comp_count == 0:
        logger.info("No top PC or component deals found — skipping email notification.")
        return False

    user = gmail_user or os.environ.get("GMAIL_USER")
    password = gmail_app_password or os.environ.get("GMAIL_APP_PASSWORD")

    if not user or not password:
        raise ValueError("Missing GMAIL_USER or GMAIL_APP_PASSWORD environment variables.")

    has_drop = any(
        d.previous_price_czk is not None
        for d in [*result.pc_deals, *result.component_deals]
    )
    parts: list[str] = []
    if pc_count:
        parts.append(f"{pc_count} PC")
    if comp_count:
        parts.append(f"{comp_count} komp.")
    drop_prefix = "SLEVA! " if has_drop else ""
    subject = f"PC Bot: {drop_prefix}{' + '.join(parts)} za super cenu!"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = user

    msg.attach(MIMEText(build_plain_text(result), "plain", "utf-8"))
    msg.attach(MIMEText(build_html_email(result), "html", "utf-8"))

    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=30) as server:
        server.login(user, password)
        server.sendmail(user, [user], msg.as_string())

    logger.info("Sent email notification (%d PC, %d components) to %s.", pc_count, comp_count, user)
    return True


def send_error_alert_email(
    errors: list[str],
    gmail_user: str | None = None,
    gmail_app_password: str | None = None,
) -> bool:
    """
    Send a concise HTML alert email when Aukro proxy/connection or Gemini API fails,
    so the user can inspect GitHub Actions logs and fix the issue promptly.
    """
    if not errors:
        return False

    user = gmail_user or os.environ.get("GMAIL_USER")
    password = gmail_app_password or os.environ.get("GMAIL_APP_PASSWORD")
    if not user or not password:
        logger.warning("Cannot send error alert email: missing GMAIL_USER or GMAIL_APP_PASSWORD.")
        return False

    now_str = datetime.now(PRAGUE_TZ).strftime("%d.%m.%Y %H:%M")
    subject = f"⚠️ PC Bot ALERT: chyba běhu ({now_str})"

    items_html = "".join(
        f'<li style="margin-bottom:8px;color:#991b1b;">{html.escape(err)}</li>'
        for err in errors
    )
    html_body = f"""<!DOCTYPE html>
<html lang="cs">
<head><meta charset="utf-8"></head>
<body style="margin:0;padding:20px;background:#fef2f2;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#111827;">
  <div style="max-width:640px;margin:0 auto;background:#ffffff;border:1px solid #fecaca;border-radius:10px;padding:20px;">
    <h2 style="margin:0 0 8px 0;font-size:19px;color:#b91c1c;">⚠️ PC Deal Monitor narazil na chybu</h2>
    <div style="font-size:13px;color:#6b7280;margin-bottom:14px;">Čas běhu: {now_str} (CET/CEST)</div>
    <ul style="padding-left:20px;margin:0 0 18px 0;font-size:14px;line-height:1.5;">
      {items_html}
    </ul>
    <a href="{html.escape(ACTIONS_URL, quote=True)}" style="display:inline-block;background:#b91c1c;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:9px 14px;border-radius:6px;margin-right:8px;">
      Otevřít GitHub Actions logy &rarr;
    </a>
    <a href="{html.escape(DASHBOARD_URL, quote=True)}" style="display:inline-block;background:#111827;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:9px 14px;border-radius:6px;">
      Otevřít web &rarr;
    </a>
  </div>
</body>
</html>"""

    plain_body = (
        f"PC Deal Monitor narazil na chybu ({now_str}):\n\n"
        + "\n".join(f"- {err}" for err in errors)
        + f"\n\nGitHub Actions logy: {ACTIONS_URL}\nWeb: {DASHBOARD_URL}\n"
    )

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = user
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL(GMAIL_SMTP_HOST, GMAIL_SMTP_PORT, timeout=30) as server:
        server.login(user, password)
        server.sendmail(user, [user], msg.as_string())

    logger.info("Sent error alert email (%d issue(s)) to %s.", len(errors), user)
    return True
