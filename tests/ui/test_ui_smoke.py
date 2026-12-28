"""Streamlit UI Smoke Test Paketi (`streamlit.testing.v1.AppTest` — 11/11 Ekran).

Amaç:
- Push / CI öncesi TÜM 11 ekranın (+ `?mode=health`) sıfır `Exception`, sıfır Pydantic
  `ValidationError`, sıfır `%nan` format hatası ve sıfır bozuk Markdown HTML kod bloğu
  ile render olduğunu doğrular.
- Dış ağ ve Modal GPU istekleri mock'lanarak testlerin çevrimdışı ve hızlı çalışması
  garanti edilir.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[2] / "src" / "app.py")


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


def _fake_macro_snapshot(*_args, **_kwargs):
    return {
        "usd_try": 38.5,
        "eur_try": 41.2,
        "usd_try_1y_change_pct": 22.5,
        "cpi_annual_pct": 28.0,
        "policy_rate_pct": 42.5,
        "ppf_annual_yield_pct": 46.1,
        "bist100_1y_return_pct": 24.0,
        "source": "Mock Makro",
        "as_of_utc": "2026-12-17T12:00:00Z",
    }


def _fake_heatmap_df():
    return pd.DataFrame([
        {
            "ticker": "THYAO",
            "company_name": "Türk Hava Yolları",
            "sector": "Ulaştırma / Havacılık",
            "market_cap_billion": 454.2,
            "change_pct": 1.4,
            "price": 331.0,
            "display_label": "<b>THYAO</b><br>+1.40%<br>454 Mr TL",
        },
        {
            "ticker": "ASELS",
            "company_name": "Aselsan",
            "sector": "Savunma",
            "market_cap_billion": 350.0,
            "change_pct": -0.3,
            "price": 75.0,
            "display_label": "<b>ASELS</b><br>-0.30%<br>350 Mr TL",
        },
    ])


def _fake_screener_df():
    return pd.DataFrame([
        {
            "ticker": "THYAO",
            "company_name": "Türk Hava Yolları",
            "sector": "Ulaştırma / Havacılık",
            "kap_period": "2026-9A",
            "accounting_standard": "TMS29",
            "roe_pct": 14.5,
            "net_margin_pct": 8.2,
            "dividend_yield_pct": None,
            "z_score": 1.85,
            "zone": "Gri Bölge (Grey Zone)",
            "pe_ratio": 4.5,
            "pb_ratio": 0.42,
            "composite_score": 68.4,
            "decision": "AL",
        },
        {
            "ticker": "ASELS",
            "company_name": "Aselsan",
            "sector": "Savunma",
            "kap_period": "2026-9A",
            "accounting_standard": "TMS29",
            "roe_pct": 12.3,
            "net_margin_pct": 19.2,
            "dividend_yield_pct": None,
            "z_score": 1.88,
            "zone": "Gri Bölge (Grey Zone)",
            "pe_ratio": None,
            "pb_ratio": None,
            "composite_score": 61.0,
            "decision": "TUT",
        },
    ])


def _fake_kap_disclosures(**_kwargs):
    return [
        {
            "id": "1234567",
            "ticker": "THYAO",
            "company_name": "Türk Hava Yolları A.O.",
            "category": "Yeni İş İlişkisi",
            "title": "Yeni Uçak Filosu Sipariş Bildirimi",
            "summary": "Ortaklığımız uzun menzilli filo genişleme anlaşmasını duyurmuştur.",
            "time_str": "17.12.2026 17:45",
            "kap_url": "https://www.kap.org.tr/tr/Bildirim/1234567",
            "badge_html": "<span style='color:#7FA665;'>Pozitif</span>",
            "source": "kap_live",
        }
    ]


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
    with patch("src.data_providers.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info):
        at = AppTest.from_file(APP_PATH, default_timeout=25)
        at.session_state["active_module"] = "Çift Şirket Kıyaslama"
        at.run()
    assert not at.exception, f"Peer comparison exception: {at.exception}"
    for md in at.markdown:
        val = str(md.value or "")
        if "10 KRİTER DÜELLO" in val:
            assert "\n    <div" not in val
            assert "10 KRİTER DÜELLO" in val


def test_ui_smoke_fundamental_report_and_llmops_tabs():
    """Temel Analiz & Rapor Merkezi ile LLMOps & DPO Merkezi sıfır hatayla render olmalıdır."""
    with (
        patch("src.data_providers.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info),
        patch("src.services.api.forecaster_bridge.get_bidirectional_forecaster_signal", side_effect=_fake_forecaster_signal),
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


def test_ui_smoke_market_chart_and_macro_simulator():
    """Fiyat & Mum Grafiği ile Makro What-If Simülatörü sıfır hatayla render olmalıdır."""
    with (
        patch("src.data_providers.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info),
        patch("src.data_providers.macro_data.get_live_macro_snapshot", side_effect=_fake_macro_snapshot),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.session_state["active_module"] = "Fiyat & Mum Grafiği"
        at.run()
        assert not at.exception, f"Fiyat & Mum Grafiği exception: {at.exception}"

        at.session_state["active_module"] = "Makro What-If Simülatörü"
        at.run()
        assert not at.exception, f"Makro What-If Simülatörü exception: {at.exception}"


def test_ui_smoke_screener_kap_feed_and_watchlist():
    """Screener (%nan olmadan), Canlı KAP Akışı (#182236 olmadan) ve İzleme Listesi hatasız açılmalıdır."""
    with (
        patch("src.domain.market.heatmap.get_heatmap_dataset", side_effect=_fake_heatmap_df),
        patch("src.domain.market.screener.build_screener_universe", side_effect=_fake_screener_df),
        patch("src.data_providers.kap_feed.get_recent_kap_disclosures", side_effect=_fake_kap_disclosures),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.session_state["active_module"] = "Piyasa Haritası & Screener"
        at.run()
        assert not at.exception, f"Screener exception: {at.exception}"
        assert len(at.dataframe) >= 1
        df_rendered = at.dataframe[0].value
        rendered_text = df_rendered.to_string()
        assert "%nan" not in rendered_text.lower()
        assert " nan" not in rendered_text.lower()
        assert "—" in rendered_text

        at.session_state["active_module"] = "Canlı KAP Akışı & Radar"
        at.run()
        assert not at.exception, f"KAP Feed exception: {at.exception}"
        kap_html = "\n".join(str(m.value or "") for m in at.markdown)
        assert "#182236" not in kap_html

        at.session_state["active_module"] = "İzleme Listesi & Not Defteri"
        at.run()
        assert not at.exception, f"Watchlist exception: {at.exception}"
        wl_html = "\n".join(str(m.value or "") for m in at.markdown)
        assert "#0B1220" not in wl_html
        assert "`TELEGRAM_BOT_TOKEN`" not in wl_html


def test_ui_smoke_tefas_and_portfolio_risk_desk():
    """TEFAS Fon Terminali ve Portföy Risk Simülatörü sıfır hatayla render olmalıdır."""
    with (
        patch("src.data_providers.market_data.fetch_ticker_market_data", side_effect=_fake_market_df_and_info),
        patch("src.data_providers.macro_data.get_live_macro_snapshot", side_effect=_fake_macro_snapshot),
        patch("src.data_providers.fund_data._fetch_live_tefas_payload", return_value={}),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=35)
        at.session_state["active_module"] = "TEFAS Fon Terminali"
        at.run()
        assert not at.exception, f"TEFAS screen exception: {at.exception}"

        at.session_state["active_module"] = "Portföy Risk Simülatörü"
        at.run()
        assert not at.exception, f"Portfolio Risk screen exception: {at.exception}"

        at.session_state["active_module"] = "Hızlı Karar & Fırsat Özeti"
        at.run()
        assert not at.exception, f"Quick Decision screen exception: {at.exception}"
