r"""7/24 Kişisel KAP & Fiyat Alarm Monitörü CLI (Plan 08 — Telegram + GitHub Actions).

Kullanım:
    .\venv\Scripts\python.exe scripts/run_alert_monitor.py --dry-run --tickers ASELS,THYAO
    .\venv\Scripts\python.exe scripts/run_alert_monitor.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.services.alerts.alert_engine import (
    AlertRule,
    evaluate_alerts,
    load_alert_rules,
    load_alert_state,
    save_alert_state,
)
from src.services.alerts.telegram_notifier import format_alert_telegram_html, send_telegram_message
from src.data_providers.kap_feed import get_recent_kap_disclosures
from src.data_providers.market_data import fetch_ticker_market_data


def main() -> int:
    parser = argparse.ArgumentParser(description="7/24 BIST KAP & Fiyat Telegram Alarm Monitörü")
    parser.add_argument("--tickers", default="", help="Virgülle ayrılmış hisse listesi (boşsa alert_rules.json okunur)")
    parser.add_argument("--dry-run", action="store_true", help="Telegram göndermeden tetiklenen alarmları konsola bas")
    args = parser.parse_args()

    if args.tickers.strip():
        rules = [AlertRule(ticker=t.strip().upper()) for t in args.tickers.split(",") if t.strip()]
    else:
        rules = load_alert_rules()

    active_rules = [r for r in rules if r.enabled]
    if not active_rules:
        print("ℹ️ Aktif alarm kuralı bulunamadı.")
        return 0

    state = load_alert_state()
    kap_by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    market_by_ticker: Dict[str, Dict[str, Any]] = {}

    for rule in active_rules:
        sym = rule.ticker
        try:
            kap_by_ticker[sym] = get_recent_kap_disclosures(ticker_filter=sym, limit=6) or []
        except Exception as exc:
            print(f"⚠️ {sym} KAP verisi alınamadı: {exc}")
            kap_by_ticker[sym] = []

        try:
            _df, m_info = fetch_ticker_market_data(sym, period="3mo")
            market_by_ticker[sym] = m_info or {}
        except Exception as exc:
            print(f"⚠️ {sym} piyasa verisi alınamadı: {exc}")
            market_by_ticker[sym] = {}

    triggered = evaluate_alerts(active_rules, kap_by_ticker, market_by_ticker, state)
    print(f"🔔 Taranan hisse: {len(active_rules)} | Yeni tetiklenen alarm: {len(triggered)}")

    sent_ok = 0
    for alert in triggered:
        msg_html = format_alert_telegram_html(alert)
        if args.dry_run:
            print("\n--- [DRY-RUN TELEGRAM MESAJI] ---")
            print(msg_html)
            sent_ok += 1
        else:
            ok, msg = send_telegram_message(msg_html)
            print(f"  -> {alert['ticker']} ({alert['kind']}): {'✅' if ok else '❌'} {msg}")
            if ok:
                sent_ok += 1

    if not args.dry_run:
        save_alert_state(state)

    print(f"✅ Alarm turu tamamlandı (iletildi/önizlendi: {sent_ok}/{len(triggered)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
