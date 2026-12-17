"""Unit Tests for Phase 2: 5-Axis Quant Spider Chart, DuPont Sankey Diagram, and Institutional PDF Export."""

import pytest
from src.ui.charts import (
    compute_5d_quant_scores,
    create_quant_spider_chart,
    create_dupont_sankey_chart,
    detect_visualizable_tickers_from_text,
)
from src.reporting.executive_report import generate_executive_pdf_report
from src.reporting.chat_export import export_chat_history_pdf
from src.ai.agents.quant_agent import QuantAgent


def test_compute_5d_quant_scores_and_spider_chart():
    """Verifies 5-axis quantitative scores and Spider Chart generation for 1, 2, and 3 companies."""
    prof = QuantAgent.get_company_quant_profile("THYAO")
    scores = compute_5d_quant_scores(prof)
    assert len(scores) == 5
    assert all(0.0 <= val <= 100.0 for val in scores.values())

    fig_single = create_quant_spider_chart(["THYAO"])
    assert fig_single is not None
    assert len(fig_single.data) == 1

    fig_duel = create_quant_spider_chart(["THYAO", "PGSUS"])
    assert fig_duel is not None
    assert len(fig_duel.data) == 2

    fig_triad = create_quant_spider_chart(["BIMAS", "MGROS", "SOKM"])
    assert fig_triad is not None
    assert len(fig_triad.data) == 3


def test_create_dupont_sankey_chart():
    """Verifies interactive DuPont 3-stage Sankey flow diagram."""
    fig_sankey = create_dupont_sankey_chart("TUPRS")
    assert fig_sankey is not None
    assert len(fig_sankey.data) == 1
    sankey_trace = fig_sankey.data[0]
    assert len(sankey_trace.node.label) == 7
    assert len(sankey_trace.link.source) == 6
    assert len(sankey_trace.link.target) == 6
    assert all(v > 0 for v in sankey_trace.link.value)


def test_detect_visualizable_tickers_from_text():
    """Verifies automatic ticker and comparison detection from assistant response text."""
    sample_duel = (
        "THYAO vs PGSUS Karşılaştırmalı Finansal & Kârlılık Karnesi:\n"
        "Özkaynak Kârlılığı (ROE): %50.1 vs %38.9 | Altman Z-Skoru: 2.31 vs 2.69"
    )
    tickers, should_vis = detect_visualizable_tickers_from_text(sample_duel)
    assert should_vis is True
    assert "THYAO" in tickers
    assert "PGSUS" in tickers

    sample_triad = (
        "BIMAS vs MGROS vs SOKM Üçlü Sektör Kıyaslama Matrisi:\n"
        "Özkaynak Kârlılığı (ROE), Net Kâr Marjı, Aktif Devir Hızı ve Altman Z-Skoru analizi."
    )
    t_triad, vis_triad = detect_visualizable_tickers_from_text(sample_triad)
    assert vis_triad is True
    assert set(t_triad[:3]) == {"BIMAS", "MGROS", "SOKM"}


def test_generate_executive_and_chat_pdf_reports():
    """Verifies that valid %PDF-1.4 binary reports are generated with Turkish characters and radar charts."""
    pdf_single = generate_executive_pdf_report(ticker="THYAO")
    assert isinstance(pdf_single, bytes)
    assert pdf_single.startswith(b"%PDF-")
    assert len(pdf_single) > 5000

    messages = [
        {"role": "user", "content": "THYAO ile PGSUS hisselerini DuPont ve Altman Z-skoru açısından karşılaştır."},
        {
            "role": "assistant",
            "content": "<think>\n1. THYAO vs PGSUS inceleniyor.\n</think>\n**THYAO vs PGSUS Karşılaştırmalı Karne:**\nÖzkaynak Kârlılığı (ROE): %50.1 vs %38.9. Altman Z-Skoru: 2.31 vs 2.69.",
        },
    ]
    pdf_chat = export_chat_history_pdf(messages, current_ticker="THYAO")
    assert isinstance(pdf_chat, bytes)
    assert pdf_chat.startswith(b"%PDF-")
    assert len(pdf_chat) > 5000
