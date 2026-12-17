"""Unit Tests for Phase 3: What-If Macro Shock & Balance Sheet Stress-Test Simulator."""

import pytest
from src.domain.macro.simulator import (
    MACRO_REGIME_PRESETS,
    simulate_macro_shock,
    simulate_sector_leaderboard_under_shock,
    create_whatif_waterfall_chart,
    create_whatif_before_after_chart,
)


def test_macro_regime_presets_exist():
    """Verifies that all 5 macro regime presets are configured properly."""
    assert len(MACRO_REGIME_PRESETS) >= 5
    for name, cfg in MACRO_REGIME_PRESETS.items():
        assert "fx_shock_pct" in cfg
        assert "rate_shock_bps" in cfg
        assert "oil_shock_pct" in cfg
        assert "description" in cfg


def test_simulate_macro_shock_tuprs_and_thyao():
    """Verifies deterministic post-shock income statement, ROE, and Altman Z simulation."""
    tuprs_sim = simulate_macro_shock("TUPRS", fx_shock_pct=10.0, rate_shock_bps=250, oil_shock_pct=15.0)
    assert tuprs_sim["ticker"] == "TUPRS"
    assert tuprs_sim["deltas"]["net_profit_change_pct"] == 10.0
    assert tuprs_sim["simulated"]["net_profit_billion_tl"] > tuprs_sim["baseline"]["net_profit_billion_tl"]
    assert tuprs_sim["simulated"]["roe_pct"] > tuprs_sim["baseline"]["roe_pct"]
    assert "<think>" in tuprs_sim["think_reasoning"]

    # High oil shock should pressure THYAO while positive FX helps it
    thyao_oil_shock = simulate_macro_shock("THYAO", fx_shock_pct=0.0, rate_shock_bps=0, oil_shock_pct=30.0)
    assert thyao_oil_shock["deltas"]["net_profit_change_pct"] < 0
    assert thyao_oil_shock["simulated"]["net_profit_billion_tl"] < thyao_oil_shock["baseline"]["net_profit_billion_tl"]


def test_simulate_sector_leaderboard_and_charts():
    """Verifies sector stress leaderboard ordering and Plotly Waterfall / Before-After charts."""
    lb = simulate_sector_leaderboard_under_shock(
        tickers=["TUPRS", "THYAO", "AKBNK", "EREGL"],
        fx_shock_pct=15.0,
        rate_shock_bps=250,
        oil_shock_pct=15.0,
    )
    assert len(lb) == 4
    # Sorted descending by np_change_pct
    changes = [r["np_change_pct"] for r in lb]
    assert changes == sorted(changes, reverse=True)

    sim_res = simulate_macro_shock("THYAO", fx_shock_pct=10.0, rate_shock_bps=250, oil_shock_pct=15.0)
    fig_wf = create_whatif_waterfall_chart(sim_res)
    assert fig_wf is not None
    assert len(fig_wf.data) == 1

    fig_ba = create_whatif_before_after_chart(sim_res)
    assert fig_ba is not None
    assert len(fig_ba.data) == 2
