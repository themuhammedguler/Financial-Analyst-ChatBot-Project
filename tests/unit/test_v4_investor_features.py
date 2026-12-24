"""v4.0 Yatırımcı Özellikleri Birim Testleri: Sıfır-Taşmalı KAP Pinli Mum Grafiği & Akıllı Telegram Özeti."""

from __future__ import annotations

import pandas as pd

from src.data_providers.market_data import BIST_YAHOO_ALIASES, create_candlestick_chart
from src.services.alerts.alert_engine import summarize_alert_impact


def test_candlestick_kap_pins_are_marker_only_and_zero_overflow():
    """KAP pinleri metin etiketi olmadan (mode='markers') ve Y-ekseni üst boşluğuyla çizilmelidir."""
    idx = pd.date_range("2026-12-10", periods=10, freq="B")
    df = pd.DataFrame(
        {
            "Open": [100 + i for i in range(10)],
            "High": [103 + i for i in range(10)],
            "Low": [98 + i for i in range(10)],
            "Close": [101 + i for i in range(10)],
            "Volume": [1_000_000] * 10,
            "SMA20": [100 + i * 0.5 for i in range(10)],
        },
        index=idx,
    )
    kap_events = [
        {
            "time_str": "16.12.2026 19:30:00",
            "category": "Özel Durum Açıklaması",
            "summary": "Şirketimizin TURQUALITY Marka Destek Programı Kapsamına Alınması",
            "sentiment": "Pozitif",
        }
    ]
    fig = create_candlestick_chart(df, "HEKTS", "Hektaş", kap_events=kap_events)
    kap_traces = [tr for tr in fig.data if getattr(tr, "name", "") == "KAP Olayları"]
    assert len(kap_traces) == 1
    assert kap_traces[0].mode == "markers"
    assert kap_traces[0].marker.symbol == "diamond"
    assert len(kap_traces[0].x) == 1
    assert "TURQUALITY" in kap_traces[0].text[0]
    assert fig.layout.annotations == () or len(fig.layout.annotations) == 0


def test_bist_yahoo_aliases_include_renamed_koza_group():
    assert BIST_YAHOO_ALIASES["KOZAL"] == "TRALT"
    assert BIST_YAHOO_ALIASES["KOZAA"] == "TRMET"
    assert BIST_YAHOO_ALIASES["IPEKE"] == "TRENJ"


def test_smart_telegram_kap_summary_includes_turquality_detail():
    bullets = summarize_alert_impact(
        ticker="HEKTS",
        kind="KAP",
        title="Özel Durum Açıklaması",
        detail="Şirketimizin HEKTAŞ Markasının TURQUALITY/Marka Destek Programı Kapsamına Alınması",
        market_info={"current_price": 1.47, "change_pct": 1.38, "rsi_14": 52.9},
    )
    assert len(bullets) == 3
    assert "TURQUALITY" in bullets[0]
    assert "ihracat" in bullets[1].lower() or "marka" in bullets[1].lower()
    assert "1.47 TL" in bullets[2]


def test_eval_allows_standard_cfa_thresholds_but_still_catches_fabricated_math():
    """Standart CFA eşikleri (1.00, 1.81, 2.99) geçerli sayılmalı; uydurma/hatalı ara çarpımlar (6.68, 39.2) yakalanmalıdır."""
    from scripts.eval.eval_mg_llm_blue_green import get_golden_blue_green_cases, score_single_response

    cases = {c["id"]: c for c in get_golden_blue_green_cases(suite="full")}

    vestl_ok = score_single_response(
        cases["edge_vestl_high_leverage"],
        "VESTL cari oranı 0.84x ile 1.00 kritik eşiğinin altındadır; 5.80x kaldıraç ve 1.15 Altman Z (1.81 altı stres) yüksek likidite riski gösterir.",
    )
    assert vestl_ok["passed"] is True
    assert vestl_ok["unverified_decimals"] == []

    mgros_bad = score_single_response(
        cases["cfa_mgros_turnover"],
        "MGROS net marjı %2.8 ve aktif devir hızı 2.35x ile %6.68 ROA ve %19.4 ROE üretmektedir.",
    )
    assert mgros_bad["passed"] is False
    assert "6.68" in mgros_bad["unverified_decimals"]

    tefas_bad = score_single_response(
        cases["tefas_portfolio_mix"],
        "PPN 1Y net %46.1 getirisi stopaj sonrası %39.2 olur; THYAO ve IIH ile dengelenir.",
    )
    assert tefas_bad["passed"] is False
    assert "39.2" in tefas_bad["unverified_decimals"]
