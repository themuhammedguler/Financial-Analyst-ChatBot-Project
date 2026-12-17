"""Plan 05 — TCMB EVDS / Canlı Makro & Enflasyon Üstü Reel Getiri (Alpha) Testleri."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_providers.macro_data import (
    DEFAULT_MACRO_SNAPSHOT,
    build_macro_context_for_rag,
    compute_real_return_metrics,
    convert_ohlcv_to_usd,
)


def test_fisher_equation_real_return_and_ppf_alpha():
    snap = {
        "cpi_annual_pct": 40.0,
        "ppf_annual_yield_pct": 45.0,
        "usd_try_1y_change_pct": 25.0,
        "source": "Test EVDS",
    }
    res = compute_real_return_metrics(50.0, horizon_days=365, macro_snapshot=snap)
    # Fisher: (1.50 / 1.40 - 1) * 100 = 7.14%
    assert res["real_vs_cpi_pct"] == pytest.approx(7.14, abs=0.05)
    # PPF Alpha: 50 - 45 = +5.0%
    assert res["alpha_vs_ppf_pct"] == pytest.approx(5.0, abs=0.05)
    # USD Return: (1.50 / 1.25 - 1) * 100 = +20.0%
    assert res["usd_return_pct"] == pytest.approx(20.0, abs=0.05)
    assert res["beats_inflation"] is True
    assert res["beats_ppf"] is True
    assert res["beats_usd"] is True


def test_real_return_losing_to_inflation():
    snap = {"cpi_annual_pct": 45.0, "ppf_annual_yield_pct": 48.0, "usd_try_1y_change_pct": 30.0}
    res = compute_real_return_metrics(30.0, horizon_days=365, macro_snapshot=snap)
    assert res["real_vs_cpi_pct"] < 0
    assert res["beats_inflation"] is False
    assert res["beats_ppf"] is False


def test_convert_ohlcv_to_usd_aligns_fx():
    idx = pd.date_range("2026-01-01", periods=3, freq="D")
    tl_df = pd.DataFrame(
        {"Open": [300.0, 320.0, 340.0], "High": [310.0, 330.0, 350.0], "Low": [290.0, 310.0, 330.0], "Close": [300.0, 320.0, 340.0]},
        index=idx,
    )
    fx = pd.Series([30.0, 32.0, 34.0], index=idx)
    usd_df = convert_ohlcv_to_usd(tl_df, usdtry_series=fx)
    assert list(usd_df["Close"]) == [10.0, 10.0, 10.0]


def test_build_macro_context_string():
    ctx = build_macro_context_for_rag()
    assert "USD/TRY=" in ctx
    assert "TÜFE=" in ctx
    assert "PPF" in ctx
    assert DEFAULT_MACRO_SNAPSHOT["cpi_annual_pct"] > 0
