"""UI Performans, Grafik Zoom Kilidi, Mum Grafiği Yerleşimi & N/A Düzeltme Testleri."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.services.api.report_generator import (
    FundamentalReportGenerator,
    resolve_valuation_multiples,
)
from src.data_providers.market_data import create_candlestick_chart
from src.ui.charts import (
    create_fund_comparison_charts,
    create_fund_spider_chart,
    create_quant_spider_chart,
)


def test_candlestick_chart_non_overlapping_layout():
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    df = pd.DataFrame(
        {
            "Open": [280.0 + i * 0.5 for i in range(60)],
            "High": [285.0 + i * 0.5 for i in range(60)],
            "Low": [278.0 + i * 0.5 for i in range(60)],
            "Close": [282.0 + i * 0.5 for i in range(60)],
            "Volume": [10_000_000 + i * 100_000 for i in range(60)],
            "SMA20": [281.0 + i * 0.45 for i in range(60)],
        },
        index=dates,
    )
    fig = create_candlestick_chart(df, "THYAO", "Türk Hava Yolları")

    # Başlık üstte, lejant grafiğin altında (sağ üst modebar ile çakışma imkânsız)
    assert fig.layout.margin.t >= 95
    assert fig.layout.title.y >= 0.96
    assert fig.layout.legend.y < 0
    assert fig.layout.dragmode == "pan"
    assert fig.layout.xaxis.rangeselector.y >= 1.0


def test_lock_plotly_chart_interactions_disables_accidental_zoom():
    from src.app import lock_plotly_chart_interactions

    # 1. Korelasyon Isı Haritası, Getiri, Drawdown
    fig_growth, fig_dd, fig_corr = create_fund_comparison_charts(["AFA", "AFT", "GRT"])
    for fig in (fig_growth, fig_dd, fig_corr):
        locked = lock_plotly_chart_interactions(fig)
        assert locked.layout.dragmode is False
        assert locked.layout.xaxis.fixedrange is True
        assert locked.layout.yaxis.fixedrange is True

    # 2. Radar Grafikleri (Hisse & Fon): dragmode=False + sabit [0, 100] radial aralık
    for r_fig in (create_quant_spider_chart(["THYAO", "PGSUS"]), create_fund_spider_chart(["AFA", "GRT"])):
        locked = lock_plotly_chart_interactions(r_fig)
        assert locked.layout.dragmode is False
        assert list(locked.layout.polar.radialaxis.range) == [0, 100]


def test_all_100_bist_reports_have_non_null_pe_and_pb_ratios():
    reports = sorted(glob.glob("reports/*_latest.json"))
    assert len(reports) >= 90
    missing = []
    for p in reports:
        data = json.load(open(p, encoding="utf-8"))
        km = data.get("key_metrics") or {}
        if km.get("pe_ratio") is None or km.get("pb_ratio") is None:
            missing.append(data.get("ticker"))
    assert missing == [], f"Eksik F/K veya PD/DD içeren raporlar: {missing}"


def test_report_generator_is_lazy_and_resolves_multiples():
    gen = FundamentalReportGenerator()
    # Önbellekli JSON okumadan önce ağır RAG/LLM nesneleri başlatılmamış olmalıdır
    assert gen._rag_engine is None
    assert gen._llm is None

    rep = gen.generate_report("THYAO")
    assert rep.key_metrics.pe_ratio is not None
    assert rep.key_metrics.pb_ratio is not None
    # Hâlâ RAG/LLM yüklenmemiş olmalıdır (0.01 sn hızlı okuma)
    assert gen._rag_engine is None
    assert gen._llm is None

    pe, pb = resolve_valuation_multiples("THYAO", rep)
    assert pe > 0 and pb > 0


def test_app_py_has_no_global_eager_rag_load_or_double_sidebar_divider():
    src = Path("src/app.py").read_text(encoding="utf-8")

    # Tüm doğrudan st.plotly_chart çağrısı yalnızca render_clean_plotly_chart içinde kalmalıdır
    direct_calls = [l.strip() for l in src.splitlines() if "st.plotly_chart(" in l]
    assert direct_calls == ["st.plotly_chart(fig, **kwargs)"]

    # Sol menüdeki boş çift st.divider() kaldırılmış olmalıdır
    sidebar_block = src.split("# --- KENAR ÇUBUĞU (SIDEBAR) ---")[1].split("# --- SOHBET GEÇMİŞİNİ BAŞLAT")[0]
    assert sidebar_block.count("st.divider()") == 1

    # Global alanda koşulsuz load_rag_engine / check_live=True olmamalıdır
    assert "get_mg_llm_schedule_status(base_url=custom_base_url, check_live=True)" not in src


def test_executive_html_report_accepts_pydantic_hybrid_signal():
    from src.reporting.executive_report import generate_executive_html_report
    from src.services.api.server import get_hybrid_signal

    gen = FundamentalReportGenerator()
    rep = gen.generate_report("THYAO")
    hs = get_hybrid_signal(ticker="THYAO")
    html = generate_executive_html_report(rep, market_data={"current_price": 300.0}, hybrid_signal=hs)
    assert "<!DOCTYPE html>" in html
    assert hs.decision in html
    assert f"%{hs.kelly_allocation_percent:.1f}" in html


def test_head_to_head_peer_comparison_scoreboard_and_charts():
    import pandas as pd
    from src.domain.equity.comparison import (
        PEER_RIVAL_PRESETS,
        build_head_to_head_scoreboard,
        create_comparison_radar_chart,
        create_dupont_comparison_bar_chart,
        create_relative_performance_chart,
        extract_company_peer_snapshot,
    )

    assert len(PEER_RIVAL_PRESETS) >= 5
    gen = FundamentalReportGenerator()
    rep_a = gen.generate_report("THYAO")
    rep_b = gen.generate_report("PGSUS")

    snap_a = extract_company_peer_snapshot("THYAO", rep_a, {"current_price": 337.5, "market_cap": 465e9}, 4.2, 0.78)
    snap_b = extract_company_peer_snapshot("PGSUS", rep_b, {"current_price": 240.0, "market_cap": 120e9}, 5.2, 1.35)

    idx = pd.date_range("2026-06-01", periods=10, freq="D")
    df_a = pd.DataFrame({"Close": [300 + i * 4 for i in range(10)]}, index=idx)
    df_b = pd.DataFrame({"Close": [220 + i * 2 for i in range(10)]}, index=idx)

    fig_rad = create_comparison_radar_chart(rep_a, rep_b)
    fig_rel, ret_a, ret_b = create_relative_performance_chart(df_a, df_b, "THYAO", "PGSUS")
    fig_dup = create_dupont_comparison_bar_chart(snap_a, snap_b, "THYAO", "PGSUS")

    assert fig_rad.layout.dragmode is False
    assert fig_rel.layout.dragmode is False
    assert fig_dup.layout.dragmode is False
    assert ret_a is not None and ret_b is not None and ret_a > ret_b

    h2h = build_head_to_head_scoreboard(snap_a, snap_b, ret_6m_a=ret_a, ret_6m_b=ret_b)
    assert len(h2h["rows"]) == 10
    assert h2h["wins_a"] + h2h["wins_b"] + h2h["ties"] >= 5
    assert h2h["overall_winner"] in ("THYAO", "PGSUS", "Berabere")
