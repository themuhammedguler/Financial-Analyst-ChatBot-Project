"""CFA TMS29 Muhasebe Matematiği, Canlı F/K-PD/DD, Anti-Halüsinasyon & HTML Export Testleri."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from src.reporting.chat_export import (
    export_chat_history_html,
    export_chat_history_markdown,
    resolve_export_ticker_scope,
)
from src.ai.rag.engine import FinancialRAGEngine


def _mock_engine() -> FinancialRAGEngine:
    eng = object.__new__(FinancialRAGEngine)
    eng.provider = "mg_llm"
    eng.model_name = "mg-llm-bist-analyst"
    eng.temperature = 0.2
    eng.base_url = None
    eng.api_key = None
    eng._vector_db = None
    eng._bm25_retriever = None
    eng.rewriter = MagicMock()
    return eng


def _asels_live_bundle_with_real_kap() -> dict:
    kap_master = json.loads(Path("data/kap_financials_master.json").read_text(encoding="utf-8"))["companies"]["ASELS"]
    rep = json.loads(Path("reports/ASELS_latest.json").read_text(encoding="utf-8"))
    return {
        "ticker": "ASELS",
        "company_name": "Aselsan",
        "accounting_standard": "TMS29",
        "sector": "Savunma & Teknoloji",
        "market": {
            "current_price": 349.0,
            "change_pct": -0.29,
            "fifty_two_week_low": 310.59,
            "fifty_two_week_high": 412.21,
            "market_cap": 1591.44e9,
            "market_cap_str": "1591.44 Milyar TL",
            "pe_ratio": None,  # Yahoo o an dönmedi — canlı Piyasa Değeri ÷ KAP TTM devreye girmeli!
            "pb_ratio": None,
            "rsi_14": 65.7,
            "sma_50": 340.85,
        },
        "dupont": {
            "roe_pct": 12.31,
            "net_profit_margin_pct": 19.26,
            "asset_turnover": 0.35,
            "equity_multiplier": 1.85,
            "accounting_standard": "TMS29",
        },
        "altman": {
            "z_score": 1.88,
            "zone": "Gri Bölge (Grey Zone)",
        },
        "kap_master": kap_master,
        "report": rep,
        "macro": {
            "cpi_annual_pct": 28.0,
            "ppf_annual_yield_pct": 46.15,
        },
        "kap_disclosures": [],
        "context_text": "ASELS 349.00 TL | ROE %12.31 | Net Marj %19.26 | Net Borç/FAVÖK 0.88x",
    }


def test_live_valuation_multiples_computed_from_market_cap_and_kap_not_stale_json():
    """Yahoo F/K ve PD/DD dönmezse bayat 18.5/2.65 yerine Canlı Piyasa Değeri ÷ KAP hesaplanmalıdır."""
    bundle = _asels_live_bundle_with_real_kap()
    val = FinancialRAGEngine._resolve_live_valuation_multiples(bundle)

    # 1591.44 Mlr / 41.23 Mlr ≈ 38.6x F/K; 1591.44 Mlr / 334.97 Mlr ≈ 4.75x PD/DD
    assert 35.0 <= val["pe_ratio"] <= 42.0
    assert 4.4 <= val["pb_ratio"] <= 5.1
    assert "KAP" in val["pe_source"]
    assert "KAP" in val["pb_source"]


def test_tms29_synthesis_does_not_double_discount_inflation_and_cites_real_kap():
    """TMS 29 reel %12.31 ROE kesinlikle 'TÜFE %28 altında kalıyor' diye yanlış yorumlanmamalıdır."""
    bundle = _asels_live_bundle_with_real_kap()
    header = FinancialRAGEngine._build_verified_bulletin_header(bundle)
    synth = FinancialRAGEngine._build_strategic_decision_synthesis(bundle)

    assert "TMS29 Reel" in header
    assert "38.5" in header or "38.6" in header
    assert "4.75" in header
    assert "151.5 Mlr TL" in header

    assert "enflasyondan arındırılmış reel" in synth.lower()
    assert "tüfe (%28.0) ve ppf (%46.1) getirisinin altında" not in synth.lower()
    assert "0.88x" in synth
    assert "1.45x" in synth
    assert "+75." in synth or "%+75." in synth


def test_qualitative_validator_blocks_hallucinated_roe_and_term_confusion():
    """MG LLM %18.8 ROE uydurursa veya F/K'yı kaldıraçla karıştırırsa anında engellenip senkronize özete düşmelidir."""
    eng = _mock_engine()
    bundle = _asels_live_bundle_with_real_kap()
    header = eng._build_verified_bulletin_header(bundle)

    bad_roe_llm = "ASELS Temel Yatırım Analizi: ROE %18.8 ile güçlüdür ve Net Karar: 'Tut' stratejisi önerilmektedir."
    intro1, _ = eng._validate_qualitative_llm_intro(bundle, bad_roe_llm, header)
    assert "18.8" not in intro1
    assert "151.5" in intro1

    bad_term_llm = "Aselsan, F/K 18.5x finansal kaldıraç ve %19.26 net kâr marjı ile yurtdışı pazarlarda kabul ediliyor."
    intro2, _ = eng._validate_qualitative_llm_intro(bundle, bad_term_llm, header)
    assert "finansal kaldıraç" not in intro2.lower()


def test_asels_report_synced_with_2026_kap_no_contradiction():
    """Net kârı %+75.3 artan ASELS raporu artık Negatif (-0.45) değil Pozitif olmalıdır."""
    rep = json.loads(Path("reports/ASELS_latest.json").read_text(encoding="utf-8"))
    assert rep["sentiment_label"] == "Pozitif"
    assert rep["sentiment_score"] >= 0.50
    assert rep["key_metrics"]["net_profit_margin_trend"] == "Artış"
    assert rep["key_metrics"]["debt_to_equity"] == "Düşük/Yönetilebilir"


def test_collect_live_ticker_bundle_loads_real_kap_master_and_computes_multiples(monkeypatch):
    """_collect_live_ticker_bundle() gerçek kap_financials_master.json dosyasını sessizce yutmadan yüklemelidir."""
    FinancialRAGEngine._LIVE_BUNDLE_CACHE.clear()
    monkeypatch.setattr(
        "src.data_providers.market_data.fetch_ticker_market_data",
        lambda _sym, period="6mo": (
            None,
            {
                "current_price": 349.0,
                "change_pct": -0.29,
                "fifty_two_week_low": 310.59,
                "fifty_two_week_high": 412.21,
                "market_cap": 1591.44e9,
                "market_cap_str": "1591.44 Milyar TL",
                "pe_ratio": None,
                "pb_ratio": None,
                "rsi_14": 65.7,
                "sma_50": 340.85,
            },
        ),
    )
    monkeypatch.setattr("src.data_providers.kap_feed.get_recent_kap_disclosures", lambda ticker_filter="", limit=3, **_kw: [])
    monkeypatch.setattr(
        "src.data_providers.macro_data.get_live_macro_snapshot",
        lambda: {"cpi_annual_pct": 28.0, "ppf_annual_yield_pct": 46.15},
    )
    monkeypatch.setattr("src.data_providers.macro_data.build_macro_context_for_rag", lambda: "TÜFE: %28.0 | PPF: %46.15")

    eng = _mock_engine()
    bundle = eng._collect_live_ticker_bundle("ASELS")

    assert bundle.get("kap_master"), "kap_master boş geldi — load_master_financials entegrasyonu kırık!"
    assert bundle["kap_master"]["latest_period"] == "2026-9A"
    assert 35.0 <= bundle["computed_valuation"]["pe_ratio"] <= 42.0
    assert 4.4 <= bundle["computed_valuation"]["pb_ratio"] <= 5.1

    header = eng._build_verified_bulletin_header(bundle)
    assert "Resmi KAP Bilanço (2026-9A · TMS29)" in header
    assert "151.5 Mlr TL" in header
    assert "38.5" in header or "38.6" in header
    assert "4.75" in header


def test_html_export_fixes_ticker_scope_markdown_rules_and_sources():
    """Aselsan sohbeti THYAO seçiliyken dışa aktarılınca ASELS başlığı, <hr>, <em>, <ul> ve KAP kaynakçası üretmelidir."""
    messages = [
        {"role": "user", "content": "Aselsan hissesi hakkında yorum yap"},
        {
            "role": "assistant",
            "content": (
                "### 📊 ASELS (Aselsan) — Göstergeler\n"
                "| Metrik | Değer |\n"
                "| :--- | :--- |\n"
                "| **Fiyat** | **349.00 TL** |\n\n"
                "---\n\n"
                "- **Madde 1:** Güçlü bilanço\n"
                "- **Madde 2:** Artan ihracat\n\n"
                "*Not: Yatırım tavsiyesi değildir.*"
            ),
            "sources": [
                {
                    "company": "Aselsan Elektronik Sanayi ve Ticaret A.Ş.",
                    "file_name": "ASELS_2026_9A_Finansal_Rapor_1688432.pdf",
                    "page": 8,
                    "period": "9A",
                    "standard": "TMS29",
                    "kap_url": "https://www.kap.org.tr/tr/Bildirim/1688432",
                }
            ],
        },
    ]

    primary, scope = resolve_export_ticker_scope(messages, fallback_ticker="THYAO")
    assert primary == "ASELS"
    assert scope == "ASELS"

    html_out = export_chat_history_html(messages, current_ticker="THYAO")
    assert "<title>BIST Finansal Analiz Raporu - ASELS</title>" in html_out
    assert "<hr " in html_out
    assert "<p style='margin: 6px 0; line-height: 1.6;'>---</p>" not in html_out
    assert "<em>Not: Yatırım tavsiyesi değildir.</em>" in html_out
    assert "<ul " in html_out and "</ul>" in html_out
    assert "ASELS_2026_9A_Finansal_Rapor_1688432.pdf" in html_out
    assert "https://www.kap.org.tr/tr/Bildirim/1688432" in html_out

    md_out = export_chat_history_markdown(messages, current_ticker="THYAO")
    assert "**Odak Şirket / Kapsam:** ASELS" in md_out
    assert "ASELS_2026_9A_Finansal_Rapor_1688432.pdf" in md_out
