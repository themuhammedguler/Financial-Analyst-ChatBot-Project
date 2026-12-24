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


def test_triple_peer_duel_scoreboard_chart_and_llm_prompt():
    """3'lü Hisse Düellosu: normalize getiri grafiği, 3'lü skor tablosu ve sıfır-halüsinasyon MG LLM promptu."""
    from src.domain.equity.comparison import (
        build_head_to_head_scoreboard,
        build_peer_duel_llm_prompt,
        create_dupont_comparison_bar_chart,
        create_multi_relative_performance_chart,
    )

    idx = pd.date_range("2026-10-01", periods=5, freq="B")
    df_a = pd.DataFrame({"Close": [100.0, 105.0, 110.0, 112.0, 120.0]}, index=idx)
    df_b = pd.DataFrame({"Close": [50.0, 51.0, 52.0, 53.0, 55.0]}, index=idx)
    df_c = pd.DataFrame({"Close": [20.0, 20.0, 19.0, 19.5, 19.0]}, index=idx)

    fig_rel, ret_map = create_multi_relative_performance_chart([("BIMAS", df_a), ("MGROS", df_b), ("SOKM", df_c)])
    assert len(fig_rel.data) == 3
    assert ret_map["BIMAS"] == 20.0
    assert ret_map["MGROS"] == 10.0
    assert ret_map["SOKM"] == -5.0

    snap_a = {
        "ticker": "BIMAS", "company_name": "BİM", "accounting_standard": "TMS29", "latest_period": "2026-9A",
        "pe_ratio": 13.5, "pb_ratio": 2.1, "roe_pct": 14.0, "net_margin_pct": 4.5, "ebitda_margin_pct": 7.2,
        "yoy_rev_pct": 12.0, "yoy_ni_pct": 15.0, "net_debt_to_ebitda": 0.4, "z_score": 3.4, "z_zone": "Güvenli Bölge",
        "asset_turnover": 2.4, "equity_multiplier": 1.3,
    }
    snap_b = {
        "ticker": "MGROS", "company_name": "Migros", "accounting_standard": "TMS29", "latest_period": "2026-9A",
        "pe_ratio": 14.2, "pb_ratio": 2.8, "roe_pct": 19.4, "net_margin_pct": 2.8, "ebitda_margin_pct": 6.1,
        "yoy_rev_pct": 10.0, "yoy_ni_pct": 11.0, "net_debt_to_ebitda": 0.9, "z_score": 3.0, "z_zone": "Güvenli Bölge",
        "asset_turnover": 2.35, "equity_multiplier": 2.95,
    }
    snap_c = {
        "ticker": "SOKM", "company_name": "Şok Marketler", "accounting_standard": "TMS29", "latest_period": "2026-9A",
        "pe_ratio": 18.0, "pb_ratio": 2.4, "roe_pct": 8.5, "net_margin_pct": 1.9, "ebitda_margin_pct": 4.8,
        "yoy_rev_pct": 6.0, "yoy_ni_pct": 2.0, "net_debt_to_ebitda": 1.2, "z_score": 2.2, "z_zone": "Gri Bölge",
        "asset_turnover": 2.1, "equity_multiplier": 2.1,
    }

    h2h = build_head_to_head_scoreboard(
        snap_a, snap_b, ret_6m_a=ret_map["BIMAS"], ret_6m_b=ret_map["MGROS"],
        snap_c=snap_c, ret_6m_c=ret_map["SOKM"],
    )
    assert h2h["overall_winner"] == "BIMAS"
    assert h2h["wins_a"] > h2h["wins_b"]
    assert "SOKM" in h2h["rows"][0]

    fig_dup = create_dupont_comparison_bar_chart(snap_a, snap_b, "BIMAS", "MGROS", snap_c=snap_c, ticker_c="SOKM")
    assert len(fig_dup.data) == 3

    prompt = build_peer_duel_llm_prompt([snap_a, snap_b, snap_c], ret_map, h2h)
    assert "BIMAS vs MGROS vs SOKM" in prompt
    assert "SPK YTD" in prompt
    assert "19.4" in prompt


def test_one_page_equity_research_pdf_is_valid_single_page():
    """1-Sayfalık Equity Research PDF geçerli %PDF-1.4, tek sayfa (/Count 1) ve okunabilir olmalıdır."""
    import io

    from pypdf import PdfReader

    from src.reporting.committee_pdf import generate_one_page_research_pdf_bytes

    pdf_bytes = generate_one_page_research_pdf_bytes(
        ticker="ASELS",
        company_name="Aselsan Elektronik Sanayi ve Ticaret A.Ş.",
        market_data={"current_price": 349.0, "change_pct": 1.85, "market_cap_str": "1.59 Trilyon TL", "pe_ratio": 18.5, "pb_ratio": 2.65, "rsi_14": 58.2},
        kap_events=[
            {
                "time_str": "20.12.2026 18:10",
                "category": "Özel Durum Açıklaması",
                "summary": "Yeni Savunma Elektronikleri Sözleşmesi İmzalanması",
            }
        ],
        analyst_summary="ASELS TMS 29 enflasyon muhasebesi altında güçlü ihracat ve marj genişlemesi sergilemektedir.",
    )
    assert pdf_bytes.startswith(b"%PDF-1.4")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    extracted = reader.pages[0].extract_text() or ""
    assert "ASELS" in extracted
    assert "DUPONT" in extracted.upper()
    assert "Savunma Elektronikleri" in extracted
    assert "SPK Uyarisi" in extracted
