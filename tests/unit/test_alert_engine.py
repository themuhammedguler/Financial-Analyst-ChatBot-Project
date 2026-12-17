"""Plan 08 — 7/24 Kişisel KAP & Fiyat Alarm Botu + Telegram Bildirim Testleri."""

from __future__ import annotations

from src.services.alerts.alert_engine import (
    AlertRule,
    classify_kap_materiality,
    evaluate_alerts,
    summarize_alert_impact,
)
from src.services.alerts.telegram_notifier import format_alert_telegram_html


def test_classify_kap_materiality_filters_noise():
    lvl_hi, _ = classify_kap_materiality("Yeni İş İlişkisi Hakkında 120 Milyon USD Sözleşme")
    lvl_div, _ = classify_kap_materiality("Kar Payı Dağıtım İşlemlerine İlişkin Bildirim")
    lvl_low, _ = classify_kap_materiality("Sorumluluk Beyanı (Konsolide)")
    assert lvl_hi == "HIGH"
    assert lvl_div == "HIGH"
    assert lvl_low == "LOW"


def test_evaluate_alerts_dedup_and_cooldown():
    rules = [
        AlertRule(
            ticker="ASELS",
            price_above=340.0,
            rsi_oversold=30.0,
            daily_change_abs_pct=4.0,
            cooldown_minutes=240,
        )
    ]
    kap = {
        "ASELS": [
            {"disclosure_index": "1699999", "title": "Yeni İş İlişkisi — Savunma İhalesi", "url": "https://www.kap.org.tr/tr/Bildirim/1699999"},
            {"disclosure_index": "1699998", "title": "Sorumluluk Beyanı", "url": "https://www.kap.org.tr/tr/Bildirim/1699998"},
        ]
    }
    mkt = {"ASELS": {"current_price": 350.0, "change_pct": 5.5, "rsi_14": 28.5}}
    state = {"sent_kap_ids": [], "cooldown_map": {}, "history": []}

    # 1. Tur: 1 HIGH KAP + 3 teknik (price_above, daily_move, rsi_oversold) -> toplam 4 alarm
    fired1 = evaluate_alerts(rules, kap, mkt, state, now_epoch=10_000.0)
    assert len(fired1) == 4
    assert any(a["kind"] == "KAP" for a in fired1)

    # 2. Tur (10 dk sonra): Aynı KAP dedup + teknik cooldown aktif -> 0 alarm!
    fired2 = evaluate_alerts(rules, kap, mkt, state, now_epoch=10_600.0)
    assert len(fired2) == 0

    # 3. Tur (5 saat sonra): KAP hâlâ dedup (0), teknik cooldown doldu (3 alarm)
    fired3 = evaluate_alerts(rules, kap, mkt, state, now_epoch=10_000.0 + 5 * 3600)
    assert len(fired3) == 3
    assert all(a["kind"] != "KAP" for a in fired3)


def test_telegram_html_formatting_escapes_and_includes_links():
    bullets = summarize_alert_impact("THYAO", "KAP", "Kar Payı Dağıtımı", "Nakit temettü")
    assert len(bullets) == 3
    html_msg = format_alert_telegram_html(
        {
            "ticker": "THYAO",
            "kind": "KAP",
            "severity_badge": "🔴 YÜKSEK ETKİ KAP",
            "title": "Kar Payı & Temettü <2026>",
            "summary_bullets": bullets,
            "url": "https://www.kap.org.tr/tr/Bildirim/12345",
        }
    )
    assert "&amp;" in html_msg and "&lt;2026&gt;" in html_msg
    assert "Resmi KAP Bildirimi" in html_msg
    assert "#THYAO" in html_msg
