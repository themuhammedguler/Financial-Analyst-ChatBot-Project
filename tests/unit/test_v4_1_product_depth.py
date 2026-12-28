"""v4.1 Ürün Hızı, Sektörel Altman Z/Z'', 4'lü Tuzak & CAPEX Radarı, Tam Boy SMA 200 ve 1/N Rehber Testleri."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def test_sectoral_altman_z_double_prime_vs_industrial_vs_bddk():
    """Havacılık/Hizmet Z'', Sanayi Z ve Banka BDDK modelleri doğru ayrışmalıdır."""
    from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model

    thyao_dup = calculate_dupont_model("THYAO", use_live_yfinance=False)
    thyao_alt = calculate_altman_z_score("THYAO", thyao_dup)
    assert "Altman Z''" in thyao_alt["model_variant"]
    assert thyao_alt["grey_threshold"] == 1.10

    asels_dup = calculate_dupont_model("ASELS", use_live_yfinance=False)
    asels_alt = calculate_altman_z_score("ASELS", asels_dup)
    assert "Sanayi" in asels_alt["model_variant"]
    assert asels_alt["safe_threshold"] == 2.90

    akbnk_dup = calculate_dupont_model("AKBNK", use_live_yfinance=False)
    akbnk_alt = calculate_altman_z_score("AKBNK", akbnk_dup)
    assert "BDDK" in akbnk_alt["model_variant"]


def test_dupont_tree_and_leverage_vs_operational_quality():
    """DuPont modeli operasyonel ROA payı ile borç şişirmesi payını ayrıştırmalı ve HTML çarpım ağacı üretmelidir."""
    from src.domain.equity.dupont import calculate_dupont_model
    from src.ui.charts import build_dupont_tree_html

    dup = calculate_dupont_model("BIMAS", use_live_yfinance=False)
    assert "operational_share_pct" in dup
    assert "leverage_share_pct" in dup
    assert "growth_quality_tag" in dup
    html_tree = build_dupont_tree_html(dup, "BIMAS")
    assert "Operasyonel ROA" in html_tree
    assert "BIMAS" in html_tree


def test_trap_detector_capex_and_quick_decision_universe():
    """4'lü Tuzak Radarı, THYAO yatırım/CAPEX tespiti ve BIST+TEFAS Hızlı Karar evreni çalışmalıdır."""
    from src.domain.financials.trap_detector import (
        build_quick_decision_universe,
        detect_financial_traps_and_capex,
    )

    thyao_res = detect_financial_traps_and_capex("THYAO")
    assert 5.0 <= thyao_res["decision_score"] <= 98.0
    assert thyao_res["capex_expansion"] is True
    assert "Özkaynak" in thyao_res["capex_note"]

    hekts_res = detect_financial_traps_and_capex("HEKTS")
    assert hekts_res["decision_score"] < thyao_res["decision_score"]

    uni = build_quick_decision_universe()
    assert len(uni["top_stocks"]) == 5
    assert len(uni["avoid_stocks"]) == 5
    assert len(uni["top_funds"]) == 5
    assert len(uni["avoid_funds"]) == 5


def test_sma200_full_window_has_no_nan_in_1y_view():
    """1 Yıl (1y) seçildiğinde arka planda 2y çekildiği için görünür 252 barın tamamında SMA200 dolu olmalıdır."""
    from src.data_providers.market_data import fetch_ticker_market_data

    idx = pd.date_range("2025-01-01", periods=504, freq="B")
    fake_hist = pd.DataFrame(
        {
            "Open": [100.0 + i * 0.2 for i in range(504)],
            "High": [102.0 + i * 0.2 for i in range(504)],
            "Low": [98.0 + i * 0.2 for i in range(504)],
            "Close": [101.0 + i * 0.2 for i in range(504)],
            "Volume": [1_000_000] * 504,
        },
        index=idx,
    )
    fake_ticker = MagicMock()
    fake_ticker.history.return_value = fake_hist
    fake_ticker.info = {}
    fake_ticker.fast_info = {}

    with patch("yfinance.Ticker", return_value=fake_ticker):
        df_1y, metrics = fetch_ticker_market_data("ASELS", period="1y")

    assert df_1y is not None
    assert len(df_1y) == 252
    assert int(df_1y["SMA200"].isna().sum()) == 0
    assert metrics["sma_200"] is not None


def test_page_guide_step_navigation_forward_and_backward():
    """1/N Sayfa Rehberi 3/N'den Önceki'ye basınca 2/N'ye, Sonraki'ye basınca ileri gitmelidir."""
    from src.ui.page_guide import PAGE_GUIDES, advance_guide_step

    assert len(PAGE_GUIDES) >= 12
    # 0-tabanlı indeks: 2 -> (3/5); -1 ile 1 -> (2/5)
    assert advance_guide_step(2, 5, -1) == 1
    assert advance_guide_step(1, 5, 1) == 2
    assert advance_guide_step(0, 5, -1) == 0
    assert advance_guide_step(4, 5, 1) == 4


def test_xray_ttm_status_note_and_cleanups():
    """TTM tablo açıklaması, yeni TEFAS/Portföy grafikleri ve kaldırılan eski bloklar doğrulanmalıdır."""
    from src.domain.financials.multi_period_xray import build_multi_period_xray
    from src.domain.portfolio.risk_desk import create_effective_exposure_chart
    from src.ui.charts import create_fund_net_yield_vs_macro_chart

    xr = build_multi_period_xray("THYAO")
    assert xr["available"] is True
    assert "henüz KAP'ta yayımlanmamıştır" in xr["ttm_status_note"]
    if "TTM (Son 12A)" in xr["comparison_df"].columns:
        ttm_col_vals = " ".join(xr["comparison_df"]["TTM (Son 12A)"].astype(str).tolist())
        assert "Dönem Sonu Stok" in ttm_col_vals

    fig_tefas = create_fund_net_yield_vs_macro_chart(["IIH", "PPN", "AFA"])
    assert len(fig_tefas.data) == 1

    fig_exp = create_effective_exposure_chart({"exposures_pct": {"Yerli BIST Hisse": 60.0, "TL Sabit Getiri / PPF": 40.0}, "fx_exposure_pct": 10, "tl_exposure_pct": 90})
    assert fig_exp.data[0].type == "bar"

    app_src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    macro_src = (ROOT / "src" / "ui" / "views" / "macro_view.py").read_text(encoding="utf-8")
    charts_src = (ROOT / "src" / "ui" / "charts.py").read_text(encoding="utf-8")
    risk_src = (ROOT / "src" / "domain" / "portfolio" / "risk_desk.py").read_text(encoding="utf-8")

    assert "Makroekonomik Duyarlılık & Senaryo Analizörü (Tornado)" not in app_src
    assert "rag_benchmark_report.json" not in app_src
    assert "Analistin Makro Şok Geçişkenlik Muhakemesi" not in macro_src
    assert "# F8FAFC" not in charts_src
    assert "# F59E0B" not in risk_src
