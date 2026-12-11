"""Telegram Bot Bildirim Gönderici (Plan 08).

Token ve Chat ID yalnızca ortam değişkenlerinden (`TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID`) veya `st.secrets` üzerinden okunur; asla Git deposuna yazılmaz.
"""

from __future__ import annotations

import html
import logging
import os
from typing import Any, Dict, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

APP_PUBLIC_URL = "https://financial-analyst-chatbot-project.streamlit.app/"


def get_telegram_credentials() -> Tuple[str, str]:
    """Ortam değişkeni veya Streamlit Secrets üzerinden `(bot_token, chat_id)` okur."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not (token and chat_id):
        try:
            import streamlit as st
            token = token or str(st.secrets.get("TELEGRAM_BOT_TOKEN", "")).strip()
            chat_id = chat_id or str(st.secrets.get("TELEGRAM_CHAT_ID", "")).strip()
        except Exception:
            pass
    return token, chat_id


def format_alert_telegram_html(alert: Dict[str, Any]) -> str:
    """Alarm sözlüğünü temiz, okunaklı Telegram HTML mesaj kartına dönüştürür."""
    ticker = html.escape(str(alert.get("ticker", "BIST")).upper())
    kind = str(alert.get("kind", "KAP")).upper()
    severity = html.escape(str(alert.get("severity_badge", "🔔 BİLDİRİM")))
    title = html.escape(str(alert.get("title", "")))
    bullets = alert.get("summary_bullets") or []
    kap_url = str(alert.get("url", "")).strip()

    lines = [
        f"{severity} | <b>#{ticker}</b> ({kind})",
        f"<b>{title}</b>",
        "",
    ]
    for b in bullets[:3]:
        lines.append(f"• {html.escape(str(b))}")

    links = []
    if kap_url:
        link_label = "Resmi KAP Bildirimi ↗" if "kap.org.tr" in kap_url.lower() else "Canlı Piyasa Sayfası ↗"
        links.append(f'<a href="{html.escape(kap_url)}">{link_label}</a>')
    links.append(f'<a href="{APP_PUBLIC_URL}">BIST Analist Terminali ↗</a>')
    lines.append("")
    lines.append(" · ".join(links))
    return "\n".join(lines)


def send_telegram_message(
    html_text: str,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: float = 8.0,
) -> Tuple[bool, str]:
    """Telegram Bot API (`sendMessage`) üzerinden HTML bildirim gönderir."""
    env_token, env_chat = get_telegram_credentials()
    tok = (bot_token or env_token).strip()
    cid = (chat_id or env_chat).strip()
    if not tok or not cid:
        return False, "TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID tanımlı değil."

    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code == 200:
            return True, "Telegram bildirimi başarıyla iletildi."
        return False, f"Telegram API HTTP {resp.status_code}: {resp.text[:160]}"
    except Exception as exc:
        logger.debug("Telegram gönderim hatası: %s", exc)
        return False, f"Telegram bağlantı hatası: {type(exc).__name__}"
