"""Plan 04 — Birleşik BIST + TEFAS Portföy Optimizasyon & Risk Masası Testleri."""

from __future__ import annotations

import pytest

from src.domain.portfolio.risk_desk import (
    analyze_unified_portfolio,
    compute_effective_exposure,
    create_effective_exposure_chart,
    create_efficient_frontier_chart,
    create_stress_test_bar_chart,
    normalize_unified_holdings,
)


def test_normalize_unified_holdings_sums_to_100():
    items = [
        {"symbol": "THYAO", "asset_type": "BIST", "weight": 30},
        {"symbol": "ASELS", "asset_type": "BIST", "weight": 30},
        {"symbol": "AFA", "asset_type": "TEFAS", "weight": 40},
        {"symbol": "PPN", "asset_type": "TEFAS", "weight": 20},
    ]
    norm = normalize_unified_holdings(items)
    assert len(norm) == 4
    assert sum(h["weight_pct"] for h in norm) == pytest.approx(100.0, abs=0.1)


def test_hidden_overlap_detection_stock_vs_tefas():
    # THYAO hem doğrudan hem MAC fonu top_holdings içinde
    items = [
        {"symbol": "THYAO", "asset_type": "BIST", "weight": 40},
        {"symbol": "MAC", "asset_type": "TEFAS", "weight": 40},
        {"symbol": "AFA", "asset_type": "TEFAS", "weight": 20},
    ]
    exp = compute_effective_exposure(items)
    assert sum(exp["exposures_pct"].values()) == pytest.approx(100.0, abs=0.2)
    assert any("THYAO" in w for w in exp["overlap_warnings"])


def test_unified_portfolio_optimization_var_cvar_and_charts():
    items = [
        {"symbol": "THYAO", "asset_type": "BIST", "weight": 25},
        {"symbol": "ASELS", "asset_type": "BIST", "weight": 25},
        {"symbol": "AFA", "asset_type": "TEFAS", "weight": 25},
        {"symbol": "PPN", "asset_type": "TEFAS", "weight": 25},
    ]
    res = analyze_unified_portfolio(items, portfolio_value_tl=250_000.0, max_single_weight=0.40, use_live_network=False)
    assert "error" not in res

    risk = res["risk"]
    assert risk["cvar_95_1d_pct"] >= risk["var_95_1d_pct"] >= 0
    assert risk["cvar_99_1d_pct"] >= risk["var_99_1d_pct"] >= risk["var_95_1d_pct"]
    assert len(risk["stress_scenarios"]) == 4
    assert "real_vs_cpi_pct" in risk["real_return_metrics"]

    opt = res["optimization"]
    ms_weights = opt["max_sharpe"]["weights_pct"]
    assert sum(ms_weights.values()) == pytest.approx(100.0, abs=0.5)
    # Tavan kısıtı korunmalı (<= 41%)
    assert all(w <= 41.0 for w in ms_weights.values())

    f1 = create_efficient_frontier_chart(res)
    f2 = create_effective_exposure_chart(res["exposure"])
    f3 = create_stress_test_bar_chart(risk)
    assert f1.layout.dragmode is False
    assert f3.layout.dragmode is False
    assert len(f2.data) == 1
