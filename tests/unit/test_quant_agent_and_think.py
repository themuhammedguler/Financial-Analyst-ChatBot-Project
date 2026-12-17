"""Unit Tests for Phase 1: QuantAgent, Token/Number Sanitization, and <think> Reasoning Chain."""

import pytest
from src.ai.agents.quant_agent import QuantAgent
from src.app import parse_cot_response


def test_quant_agent_sanitize_number_and_subword_shifts():
    """Tests that tokenizer shifts like '2%228.08', '2%2.19', and subword typos are deterministically repaired."""
    raw_tuprs = (
        "TUPRS Hisse Analizi: Parasal Sıkılaşma ve Reel Değerlenen TL Reimi Altında\n"
        "ROE (Return on Equity)\t2%228.08\n"
        "Net Marj\t%9.98\n"
        "Aktif Devir Hızı\t1.28x\n"
        "Finansal Kaldıraç\t2%2.19\n"
        "Yüksek ROE ve net marj oranları, şirketin yüksek pazar payı ve fiyatlama gücüne işaret edir. "
        "Aktif devir hızının yüksek olması, işletmenin etkin operasyonel yönetiminein bir göstergeseldir. "
        "TUPRS, finansal dayısını koruyarak faaliyetlerini sürdürür.\n"
        "2. Kur, Faiz ve Petrol Ekilere Göre Makro Duyarlılık:\n"
        "Driver: Rafineri ürün satış fiyatları Akdeniz piyasası ve USD kuru ile endekslidirir. Stok kârı dövizlele paralel artar."
    )

    cleaned = QuantAgent.sanitize_financial_text(raw_tuprs)

    assert "2%228.08" not in cleaned
    assert "%28.08" in cleaned
    assert "2%2.19" not in cleaned
    assert "2.19x" in cleaned
    assert "Rejimi Altında" in cleaned
    assert "işaret eder" in cleaned
    assert "yönetiminin" in cleaned
    assert "göstergesidir" in cleaned
    assert "finansal dayanıklılığını koruyarak" in cleaned
    assert "Etkilerine Göre" in cleaned
    assert "endekslidir" in cleaned
    assert "dövizle paralel" in cleaned

    # Multi-turn spillover ("Finansal Markitten...") truncation check
    spillover_sample = (
        "THYAO ROE Kârlılık Kök Neden Analizi:\n\n"
        "Özkaynak kârlılığının (%50.1) arkasındaki ana belirleyici Uluslararası Yolcu Hacmi & Döviz Bazlı Ciro bileşenidir. "
        "Şirket her 100 TL satıştan %13.3 net kâr elde etmektedir.\n\n"
        "Finansal Markitten Uygunluk Karnesi:\nNet Kâr Marjı: %9.38\nFinansal Kaldıraç (Debüt / Borç): 9.08x"
    )
    cleaned_spill = QuantAgent.sanitize_financial_text(spillover_sample)
    assert "%50.1" in cleaned_spill
    assert "Finansal Markitten" not in cleaned_spill
    assert "%9.38" not in cleaned_spill


def test_quant_agent_single_company_profile():
    """Verifies deterministic company profile fields and DuPont metrics."""
    prof = QuantAgent.get_company_quant_profile("THYAO")
    assert prof["ticker"] == "THYAO"
    assert prof["roe_pct"] > 0
    assert prof["net_profit_margin_pct"] > 0
    assert prof["asset_turnover"] > 0
    assert prof["equity_multiplier"] >= 1.0
    assert prof["z_score"] > 0
    assert len(prof["zone"]) > 3


def test_quant_agent_compare_peers_duel_and_triad():
    """Verifies 2-way duel and 3-way triad peer comparison and inequality leaders."""
    duel = QuantAgent.compare_peers_quant(["THYAO", "PGSUS"])
    assert duel["tickers"] == ["THYAO", "PGSUS"]
    assert len(duel["profiles"]) == 2
    assert duel["leaders"]["overall_leader"] in ("THYAO", "PGSUS")

    triad = QuantAgent.compare_peers_quant(["BIMAS", "MGROS", "SOKM"])
    assert triad["tickers"] == ["BIMAS", "MGROS", "SOKM"]
    assert len(triad["profiles"]) == 3
    assert triad["leaders"]["overall_leader"] in ("BIMAS", "MGROS", "SOKM")


def test_quant_agent_build_and_ensure_think_block():
    """Verifies that <think> reasoning chains are built and properly parsed by parse_cot_response."""
    q_comp = "THYAO ile PGSUS hisselerini DuPont kârlılık marjları, kaldıraç ve Altman Z-skoru açısından karşılaştır."
    raw_ans = "**THYAO vs PGSUS Karşılaştırmalı Finansal & Kârlılık Karnesi:**\n| Gösterge | THYAO | PGSUS |"

    enriched = QuantAgent.ensure_think_block(raw_ans, q_comp, ["THYAO", "PGSUS"])
    assert "<think>" in enriched
    assert "</think>" in enriched

    thought, clean_body = parse_cot_response(enriched)
    assert thought is not None
    assert "1. Karşılaştırılan BIST Şirketleri:" in thought
    assert "THYAO" in thought and "PGSUS" in thought
    assert "3. Matematiksel Eşitsizlik & Sıralama Kontrolü:" in thought
    assert clean_body.startswith("**THYAO vs PGSUS")
