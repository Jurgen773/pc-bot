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


def _fmt_czk(amount: int) -> str:
    return f"{int(amount):,}".replace(",", " ") + " Kč"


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


def _render_pc_card(deal: PCDeal) -> str:
    badge_color = "#ff6b00" if deal.source == "Bazoš" else "#e11d48"
    drop_badge = _render_status_badge_html(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)

    rows_html: list[str] = []
    for item in deal.component_breakdown:
        rows_html.append(
            f"""
            <tr>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;font-weight:600;color:#374151;white-space:nowrap;">{html.escape(item.part)}</td>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;color:#4b5563;">{html.escape(item.spec)}</td>
              <td style="padding:6px 8px;border-bottom:1px solid #f3f4f6;text-align:right;font-weight:600;color:#111827;white-space:nowrap;">{_fmt_czk(item.estimated_resale_czk)}</td>
            </tr>
            """
        )

    profit_sign = "+" if deal.estimated_profit_or_savings_czk >= 0 else ""
    profit_str = f"{profit_sign}{_fmt_czk(deal.estimated_profit_or_savings_czk)}"

    return f"""
    <div style="border:1px solid #e5e7eb;border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;">
      <div style="margin-bottom:8px;">
        <span style="display:inline-block;background:{badge_color};color:#ffffff;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;text-transform:uppercase;letter-spacing:0.4px;margin-right:6px;">
          {html.escape(deal.source)}
        </span>
        {drop_badge}
        <span style="font-size:13px;color:#6b7280;">{html.escape(deal.location)}</span>
      </div>
      <h3 style="margin:0 0 8px 0;font-size:17px;line-height:1.35;color:#111827;">
        <a href="{html.escape(deal.url, quote=True)}" style="color:#111827;text-decoration:none;">
          {html.escape(deal.title)}
        </a>
      </h3>
      <div style="margin-bottom:12px;">
        <span style="font-size:18px;font-weight:700;color:#111827;margin-right:12px;">Cena: {html.escape(deal.listed_price)}</span>
        <span style="display:inline-block;background:#ecfdf5;color:#047857;font-size:13px;font-weight:700;padding:3px 9px;border-radius:6px;">
          Odhadovaný rozdíl/zisk: {profit_str}
        </span>
      </div>
      <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:12px;">
        <thead>
          <tr style="background:#f9fafb;border-bottom:1px solid #e5e7eb;">
            <th style="padding:6px 8px;text-align:left;color:#6b7280;font-weight:600;">Komponenta</th>
            <th style="padding:6px 8px;text-align:left;color:#6b7280;font-weight:600;">Specifikace</th>
            <th style="padding:6px 8px;text-align:right;color:#6b7280;font-weight:600;">Odhad prodeje</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
          <tr style="background:#f9fafb;">
            <td colspan="2" style="padding:8px;font-weight:700;color:#111827;">Celková reálná prodejní hodnota komponent</td>
            <td style="padding:8px;text-align:right;font-weight:700;color:#059669;white-space:nowrap;">{_fmt_czk(deal.total_estimated_value_czk)}</td>
          </tr>
        </tbody>
      </table>
      <div style="font-size:14px;color:#1f2937;background:#f3f4f6;border-left:3px solid #059669;padding:10px 12px;border-radius:4px;margin-bottom:12px;line-height:1.5;">
        <strong>Verdikt:</strong> {html.escape(deal.verdict)}
      </div>
      <a href="{html.escape(deal.url, quote=True)}" style="display:inline-block;background:#111827;color:#ffffff;text-decoration:none;font-size:13px;font-weight:600;padding:8px 14px;border-radius:6px;">
        Otevřít inzerát &rarr;
      </a>
    </div>
    """


def _render_component_card(deal: ComponentDeal) -> str:
    badge_color = "#ff6b00" if deal.source == "Bazoš" else "#e11d48"
    drop_badge = _render_status_badge_html(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
    return f"""
    <div style="border:1px solid #e5e7eb;border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;">
      <div style="margin-bottom:8px;">
        <span style="display:inline-block;background:{badge_color};color:#ffffff;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;text-transform:uppercase;letter-spacing:0.4px;margin-right:6px;">
          {html.escape(deal.source)}
        </span>
        <span style="display:inline-block;background:#eef2ff;color:#3730a3;font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;margin-right:6px;">
          {html.escape(deal.component_type)}
        </span>
        {drop_badge}
        <span style="font-size:13px;color:#6b7280;">{html.escape(deal.location)}</span>
      </div>
      <h3 style="margin:0 0 8px 0;font-size:17px;line-height:1.35;color:#111827;">
        <a href="{html.escape(deal.url, quote=True)}" style="color:#111827;text-decoration:none;">
          {html.escape(deal.title)}
        </a>
      </h3>
      <div style="margin-bottom:10px;line-height:1.6;">
        <span style="font-size:18px;font-weight:700;color:#111827;margin-right:10px;">Cena: {html.escape(deal.listed_price)}</span>
        <span style="font-size:14px;color:#4b5563;margin-right:10px;">Reálná cena v ČR: <strong>{_fmt_czk(deal.estimated_market_price_czk)}</strong></span>
        <span style="display:inline-block;background:#ecfdf5;color:#047857;font-size:13px;font-weight:700;padding:2px 8px;border-radius:6px;">
          Sleva / zisk: ~{_fmt_czk(deal.estimated_discount_czk)} (&minus;{deal.estimated_discount_pct}&nbsp;%)
        </span>
      </div>
      <div style="font-size:13px;color:#6b7280;margin-bottom:10px;">
        <strong>Podklad ocenění:</strong> {html.escape(deal.price_basis)}
      </div>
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
      <div style="font-size:13px;color:#6b7280;">Nalezeno {now_str} na pc.bazos.cz a aukro.cz (oceněno vůči reálným českým prodejním cenám)</div>
    </div>
    {"".join(sections)}
    <div style="font-size:12px;color:#9ca3af;text-align:center;margin-top:20px;">
      Automaticky vyhodnoceno pomocí dvoufázového Gemini API + Google Search grounding + ukončené aukce Aukro.cz.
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
            lines.append(f"\n{idx}. [{deal.source}]{drop_txt} {deal.title}")
            lines.append(f"   Cena: {deal.listed_price} | Lokalita: {deal.location}")
            lines.append("   Rozpis odhadované prodejní ceny:")
            for part in deal.component_breakdown:
                lines.append(f"     - {part.part} ({part.spec}): {_fmt_czk(part.estimated_resale_czk)}")
            lines.append(
                f"   Celková reálná hodnota: {_fmt_czk(deal.total_estimated_value_czk)} "
                f"| Odhadovaný rozdíl/zisk: +{_fmt_czk(deal.estimated_profit_or_savings_czk)}"
            )
            lines.append(f"   Verdikt: {deal.verdict}")
            lines.append(f"   Odkaz: {deal.url}")

    if result.component_deals:
        lines.append("\n=== 2) VÝHODNÉ DÍLČÍ KOMPONENTY ===")
        for idx, deal in enumerate(result.component_deals, start=1):
            drop_txt = _render_status_text(deal.deal_status, deal.previous_price_czk, deal.current_price_czk)
            lines.append(f"\n{idx}. [{deal.source} | {deal.component_type}]{drop_txt} {deal.title}")
            lines.append(f"   Cena: {deal.listed_price} | Lokalita: {deal.location}")
            lines.append(
                f"   Odhad reálné prodejní ceny v ČR: {_fmt_czk(deal.estimated_market_price_czk)} "
                f"(sleva ~{_fmt_czk(deal.estimated_discount_czk)} / -{deal.estimated_discount_pct} %)"
            )
            lines.append(f"   Podklad: {deal.price_basis}")
            lines.append(f"   Verdikt & rizika: {deal.verdict}")
            lines.append(f"   Odkaz: {deal.url}")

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
