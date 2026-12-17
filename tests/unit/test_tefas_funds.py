"""TEFAS Yatırım Fonları Modülü Test Paketi (AFA, AFT, AFV, GRT & Tüm TEFAS Evreni).

Kapsam:
- Katalog kapsamı (40+ popüler fon, AFA/AFT/AFV/GRT dahil) & metinden fon kodu tespiti
- FundQuantAgent metrikleri (USD reel getiri, stopaj sonrası net getiri, Sharpe/Sortino/MDD/Calmar)
- Çoklu fon kıyaslama, korelasyon matrisi ve AFA + AFT örtüşme/konsantrasyon uyarısı
- Fon sepeti Makro What-If stres testi (USD/TRY, S&P 500, Ons Altın)
- Plotly 5 eksenli Fon Spider Chart, Baz 100 Getiri, Underwater Drawdown ve Korelasyon Isı Haritası
- FastAPI /api/v1/funds, /api/v1/funds/compare, /api/v1/funds/{code} uçları
- MG LLM v2 TEFAS Fon SFT & DPO veri üreticisi (mevcut 18.145 dosyalarına dokunmadan)
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from scripts.training.generate_tefas_finetune_dataset import generate_tefas_dataset
from src.ai.agents.fund_agent import FundQuantAgent
from src.data_providers.fund_data import (
    TEFAS_FUND_CATALOG,
    detect_fund_codes_from_text,
    get_fund_categories,
    list_catalog_funds,
)
from src.services.api.server import api_rate_limiter, app
from src.ui.charts import (
    create_fund_comparison_charts,
    create_fund_spider_chart,
    detect_visualizable_fund_codes_from_text,
)


def test_tefas_catalog_and_code_detection():
    assert len(TEFAS_FUND_CATALOG) >= 40
    for code in ("AFA", "AFT", "AFV", "GRT", "YAY", "MAC", "IIH", "PPN", "KZL"):
        assert code in TEFAS_FUND_CATALOG

    cats = get_fund_categories()
    assert "Tümü" in cats
    assert "Yabancı Hisse" in cats
    assert "Altın / Kıymetli Maden" in cats

    detected = detect_fund_codes_from_text("AFA, AFT, AFV ve GRT fonlarını karşılaştır, bir de THYAO nasıl?")
    assert detected == ["AFA", "AFT", "AFV", "GRT"]

    # Normal Türkçe kelimeler yanlışlıkla fon kodu sayılmamalı
    assert detect_fund_codes_from_text("THYAO hissesi ve BIST 100 hakkında bilgi ver") == []

    # Fon bağlamında katalog dışı 3 harfli büyük harf kod da yakalanabilmeli
    custom_det = detect_fund_codes_from_text("TEFAS fon listesindeki ZFB fonu nasıl?")
    assert "ZFB" in custom_det


def test_fund_quant_profile_stopaj_and_usd_real_return():
    prof_afa = FundQuantAgent.get_fund_quant_profile("AFA", allow_live_tefas=False)
    assert prof_afa["code"] == "AFA"
    assert prof_afa["stopaj_pct"] == 15.0
    # Stopaj sonrası net getiri brüt getiriden düşük olmalıdır
    assert prof_afa["net_after_stopaj_1y_pct"] < prof_afa["returns_tl"]["1y"]
    assert prof_afa["usd_1y_return_pct"] > 0.0
    assert prof_afa["max_drawdown_pct"] < 0.0
    assert len(prof_afa["radar_scores"]) == 5

    # Yerli hisse yoğun fon (%0 stopaj): net == brüt
    prof_mac = FundQuantAgent.get_fund_quant_profile("MAC", allow_live_tefas=False)
    assert prof_mac["stopaj_pct"] == 0.0
    assert prof_mac["net_after_stopaj_1y_pct"] == prof_mac["returns_tl"]["1y"]

    # Özel stopaj oranı geçersiz kılma (override)
    prof_afa_0 = FundQuantAgent.get_fund_quant_profile("AFA", custom_stopaj_pct=0.0, allow_live_tefas=False)
    assert prof_afa_0["net_after_stopaj_1y_pct"] == prof_afa_0["returns_tl"]["1y"]


def test_fund_comparison_detects_afa_aft_overlap_warning():
    comp = FundQuantAgent.compare_funds_quant(["AFA", "AFT", "AFV", "GRT"], allow_live_tefas=False)
    assert comp["codes"] == ["AFA", "AFT", "AFV", "GRT"]
    assert comp["correlation_matrix"]["AFA"]["AFT"] >= 0.80
    assert any("AFA" in w and "AFT" in w for w in comp["overlap_warnings"])
    assert comp["diversification_note"]

    think = FundQuantAgent.build_fund_think_reasoning(["AFA", "GRT"])
    assert "<think>" in think and "</think>" in think
    md_ctx = FundQuantAgent.build_fund_context_markdown(["AFA", "GRT"])
    assert "| **AFA**" in md_ctx and "| **GRT**" in md_ctx


def test_fund_portfolio_macro_shock_simulation():
    # Kur +%20, S&P 500 -%10, Ons Altın +%15 senaryosunda GRT güçlü pozitif, AFA/AFT kur destekli olmalı
    sim = FundQuantAgent.simulate_fund_portfolio_macro_shock(
        {"AFA": 25, "AFT": 25, "AFV": 25, "GRT": 25},
        usd_change_pct=20.0,
        sp500_change_pct=-10.0,
        eu_equity_change_pct=-5.0,
        gold_change_pct=15.0,
        initial_capital_tl=100_000.0,
    )
    assert len(sim["breakdown"]) == 4
    by_code = {b["code"]: b for b in sim["breakdown"]}
    assert by_code["GRT"]["total_impact_pct"] > by_code["AFT"]["total_impact_pct"]
    assert sim["final_capital_tl"] > 100_000.0


def test_fund_visualizations_generation():
    codes, ok = detect_visualizable_fund_codes_from_text(
        "AFA, AFT ve GRT fonları için Sharpe, Max Drawdown ve stopaj sonrası net getiri tablosu aşağıdadır."
    )
    assert ok is True
    assert codes == ["AFA", "AFT", "GRT"]

    fig_radar = create_fund_spider_chart(["AFA", "AFT", "AFV", "GRT"])
    assert len(fig_radar.data) == 4

    fig_growth, fig_dd, fig_corr = create_fund_comparison_charts(["AFA", "AFT", "GRT"])
    assert len(fig_growth.data) == 3
    assert len(fig_dd.data) == 3
    assert len(fig_corr.data) == 1


def test_fastapi_tefas_fund_endpoints():
    api_rate_limiter.reset()
    client = TestClient(app)

    r_list = client.get("/api/v1/funds?category=Alt%C4%B1n%20/%20K%C4%B1ymetli%20Maden")
    assert r_list.status_code == 200
    body_list = r_list.json()
    assert body_list["count"] >= 3
    assert any(f["code"] == "GRT" for f in body_list["funds"])

    r_single = client.get("/api/v1/funds/AFA?custom_stopaj_pct=15")
    assert r_single.status_code == 200
    assert r_single.json()["code"] == "AFA"
    assert "sharpe_ratio" in r_single.json()

    r_cmp = client.get("/api/v1/funds/compare?codes=AFA,AFT,AFV,GRT")
    assert r_cmp.status_code == 200
    cmp_json = r_cmp.json()
    assert cmp_json["codes"] == ["AFA", "AFT", "AFV", "GRT"]
    assert len(cmp_json["overlap_warnings"]) >= 1

    r_404 = client.get("/api/v1/funds/ZZZ")
    assert r_404.status_code == 404


def test_tefas_v2_dataset_generator_produces_valid_think_sft_and_dpo():
    sft_rows, dpo_rows = generate_tefas_dataset(target_count=120, seed=42)
    assert len(sft_rows) == 120
    assert len(dpo_rows) == 120
    assert all("<think>" in r["output"] and "</think>" in r["output"] for r in sft_rows)
    assert all(r["prompt"] and r["chosen"] and r["rejected"] for r in dpo_rows)
    assert len(list_catalog_funds()) >= 40
