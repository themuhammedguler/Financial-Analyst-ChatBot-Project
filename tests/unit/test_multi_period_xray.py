"""Plan 02 — Çok Yıllı Bilanço Röntgeni & TMS 29 / BDDK Ayrımı Testleri."""

from __future__ import annotations

import pytest

from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH
from src.domain.financials.multi_period_xray import (
    build_multi_period_xray,
    build_xray_summary_for_rag,
    create_balance_sheet_leverage_chart,
    create_multi_period_profitability_chart,
    get_standard_comparison_warning,
)


def test_multi_period_xray_industrial_tms29():
    if not MASTER_FINANCIALS_PATH.exists():
        pytest.skip("kap_financials_master.json yok")

    xray = build_multi_period_xray("ASELS")
    assert xray["available"] is True
    assert xray["accounting_standard"] == "TMS29"
    assert len(xray["periods"]) >= 2
    assert not xray["comparison_df"].empty

    fig_p = create_multi_period_profitability_chart(xray)
    fig_b = create_balance_sheet_leverage_chart(xray)
    assert fig_p.layout.dragmode is False
    assert fig_b.layout.dragmode is False
    assert fig_p.layout.xaxis.fixedrange is True
    assert fig_b.layout.xaxis.fixedrange is True

    rag_txt = build_xray_summary_for_rag("ASELS")
    assert "TMS29" in rag_txt
    assert "2026-9A" in rag_txt or "2025-12A" in rag_txt


def test_multi_period_xray_bank_bddk_and_comparison_warning():
    if not MASTER_FINANCIALS_PATH.exists():
        pytest.skip("kap_financials_master.json yok")

    xray_bank = build_multi_period_xray("GARAN")
    assert xray_bank["available"] is True
    assert xray_bank["accounting_standard"] == "BDDK"
    # Bankalarda FAVÖK satırı gizlenmiş olmalı
    kalemler = list(xray_bank["comparison_df"]["Finansal Kalem"])
    assert "FAVÖK (EBITDA)" not in kalemler

    warn = get_standard_comparison_warning("ASELS", "GARAN")
    assert warn is not None
    assert "TMS29" in warn and "BDDK" in warn

    no_warn = get_standard_comparison_warning("ASELS", "EREGL")
    assert no_warn is None


def test_multi_period_xray_unknown_ticker_graceful():
    xray = build_multi_period_xray("NONEXISTENT99")
    assert xray["available"] is False
    assert build_xray_summary_for_rag("NONEXISTENT99") == ""
