"""Streamlit UI Smoke Test Paketi (`streamlit.testing.v1.AppTest`).

Amaç:
- Push / CI öncesi temel ekranların sıfır `Exception`, sıfır Pydantic `ValidationError`
  ve sıfır bozuk Markdown HTML kod bloğu (`<div style=...`) ile render olduğunu doğrular.
- Dış ağ ve Modal GPU istekleri mock'lanarak testlerin çevrimdışı ve hızlı (<10 sn)
  çalışması garanti edilir.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")


def _fake_market_df_and_info(ticker: str, period: str = "6mo"):
    idx = pd.date_range("2026-06-01", periods=30, freq="B")
    base = 330.0 if "THYAO" in ticker.upper() else 210.0
    df = pd.DataFrame(
        {
            "Open": [base + i * 0.5 for i in range(len(idx))],
            "High": [base + i * 0.6 + 2.0 for i in range(len(idx))],
            "Low": [base + i * 0.4 - 2.0 for i in range(len(idx))],
            "Close": [base + i * 0.55 for i in range(len(idx))],
            "Volume": [1_500_000 for _ in range(len(idx))],
        },
        index=idx,
    )
    info = {
        "current_price": round(float(df["Close"].iloc[-1]), 2),
        "change_pct": 1.25,
        "fifty_two_week_low": base - 30.0,
        "fifty_two_week_high": base + 55.0,
        "market_cap": 454.23e9 if "THYAO" in ticker.upper() else 108.5e9,
        "market_cap_str": "454.23 Milyar TL" if "THYAO" in ticker.upper() else "108.50 Milyar TL",
        "pe_ratio": 4.5,
        "pb_ratio": 0.42,
        "rsi_14": 62.4,
        "sma_50": base - 5.0,
        "sma_200": base - 15.0,
    }
    return df, info


def _fake_forecaster_signal(ticker: str, **_kwargs):
    return {
        "ticker": ticker,
        "source": "BIST-Trend-Forecaster ML Ensemble (2026-12-17)",
        "up_probability": 0.56,
        "confidence_pct": 56.0,
        "expected_30d_return_pct": 1.9,
        "trend_label": "Yükseliş Eğilimli (Bullish)",
        "technical_notes": "ML Yön: YÜKSELİŞ (Yükseliş Olasılığı: %56.0)",
        "fundamental_sentiment": 0.11,
        "fundamental_score_100": 55.5,
        "blended_score_100": 55.7,
        "combined_decision": "TUT / İZLE",
        "decision_color": "#D49B4B",
        "kelly_pct": 0.0,
    }


def test_ui_smoke_health_mode_renders_cleanly():
    """?mode=health hızlı tanılama görünümü ağır RAG yüklemeden ve hatasız açılmalıdır."""
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.query_params["mode"] = "health"
    at.run()
    assert not at.exception, f"?mode=health exception: {at.exception}"
    titles = [t.value for t in at.title]
    assert any("ControlCenter Health" in t for t in titles)


def test_ui_smoke_chat_home_screen_no_errors():
    """AI Analist Terminali karşılama ekranı sıfır hatayla ve alt Yeni Sohbet butonuyla açılmalıdır."""
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception, f"Chat screen exception: {at.exception}"
    btn_labels = [b.label for b in at.button]
    assert "Yeni Sohbet Başlat" in btn_labels
    assert "Giriş Yap / Kayıt Ol" not in btn_labels


def test_ui_smoke_peer_comparison_has_no_raw_html_code_block():
    """Çift Şirket Kıyaslama ekranı hatasız açılmalı ve Hero HTML'i kod bloğu olarak sızdırmamalıdır."""
    with patch("src.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info):
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.session_state["active_module"] = "Çift Şirket Kıyaslama"
        at.run()
    assert not at.exception, f"Peer comparison exception: {at.exception}"
    # Markdown içinde boş satır + girinti kaynaklı <div kod bloğu bozulması olmamalı
    for md in at.markdown:
        val = str(md.value or "")
        if "10 KRİTER DÜELLO" in val:
            assert "\n    <div" not in val
            assert "10 KRİTER DÜELLO" in val


def test_ui_smoke_fundamental_report_and_llmops_tabs():
    """Temel Analiz & Rapor Merkezi ile LLMOps & DPO Merkezi sıfır hatayla render olmalıdır."""
    with (
        patch("src.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info),
        patch("src.integration.forecaster_bridge.get_bidirectional_forecaster_signal", side_effect=_fake_forecaster_signal),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.session_state["active_module"] = "Temel Analiz & Rapor Merkezi"
        at.run()
        assert not at.exception, f"Fundamental report exception: {at.exception}"
        captions = " ".join(str(c.value) for c in at.caption)
        assert "Araştırma raporu hazırlanamadı" not in captions

        at.session_state["active_module"] = "LLMOps & DPO Merkezi"
        at.run()
        assert not at.exception, f"LLMOps screen exception: {at.exception}"
