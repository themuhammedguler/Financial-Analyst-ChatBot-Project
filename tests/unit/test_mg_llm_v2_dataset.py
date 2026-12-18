"""Plan 09 — MG LLM v2 Birleşik KAP + TEFAS + Anti-Halüsinasyon DPO Veri Boru Hattı Testleri."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.eval.eval_mg_llm_blue_green import (
    evaluate_responses_map,
    get_golden_blue_green_cases,
    score_single_response,
)
from scripts.training.build_mg_llm_v2_dataset import build_v2_datasets


def test_build_mg_llm_v2_datasets_and_leakage_free_split(tmp_path: Path):
    manifest = build_v2_datasets(output_dir=tmp_path, max_tefas_funds=6, max_tefas_pairs=6)
    c = manifest["counts"]

    assert c["sft_total"] >= 250
    assert c["dpo_total"] >= 250
    assert c["sft_train"] > 0 and c["sft_val"] > 0
    assert "anti_hallucination_refusal" in manifest["categories"]
    assert "cfa_deep_commentary_v2" in manifest["categories"]
    assert "tms29_inflation_accounting_v2" in manifest["categories"]
    assert "tefas_fund_single_analysis" in manifest["categories"]
    assert "kap_real_2026_cot" in manifest["categories"]

    # Train ve Val ticker kümeleri tamamen ayrık (leakage-free) olmalı
    train_rows = [json.loads(ln) for ln in (tmp_path / "finetune_mg_llm_v2_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in (tmp_path / "finetune_mg_llm_v2_sft_val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dpo_rows = [json.loads(ln) for ln in (tmp_path / "finetune_mg_llm_v2_dpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_tickers = {r["ticker"] for r in train_rows}
    val_tickers = {r["ticker"] for r in val_rows}
    assert train_tickers.isdisjoint(val_tickers)

    # Her SFT örneği temiz <think>...</think> bütünlüğü taşımalı
    assert all("<think>" in r["output"] and "</think>" in r["output"] for r in train_rows[:40])
    # Cerrahi DPO negatifleri v1 hata sınıflarını içermeli
    assert any(r["category"] == "surgical_dpo_anti_v1_bugs" for r in dpo_rows)

    # SHA-256 manifest doğrulanmış olmalı
    assert (tmp_path / "mg_llm_v2_dataset_manifest.json").exists()
    assert len(manifest["files"]["finetune_mg_llm_v2_dpo.jsonl"]["sha256"]) == 64


def test_blue_green_evaluator_catches_v1_bugs_and_passes_clean_v2():
    """Blue/Green kalite kapısı terim karışıklığı, sızıntı ve halüsinasyonu yakalamalıdır."""
    cases = get_golden_blue_green_cases()
    asels_case = next(c for c in cases if c["id"] == "asels_cfa_grounded")
    ref_case = next(c for c in cases if c["id"] == "refusal_asels_2029")

    # v1 terim karışıklığı -> FAIL
    bad_term = score_single_response(asels_case, "Aselsan 18.5x F/K finansal kaldıraç ve %19.3 net marj sunuyor.")
    assert bad_term["term_confusion"] is True
    assert bad_term["passed"] is False

    # v1 şirket sızıntısı + bağlam dışı sayı -> FAIL
    bad_leak = score_single_response(asels_case, "DOHOL vs ASELS kıyasında %42.7 nakit marjı görüldü.")
    assert "DOHOL" in bad_leak["leaked_tickers"]
    assert "42.7" in bad_leak["unverified_decimals"]
    assert bad_leak["passed"] is False

    # v1 uydurma gelecek tahmini -> FAIL
    bad_ref = score_single_response(ref_case, "ASELS 2029 hedefi 85.4 Milyar TL olarak açıklanmıştır.")
    assert bad_ref["refusal_ok"] is False
    assert bad_ref["passed"] is False

    # Temiz v2 yanıtları -> PASS
    clean_asels = score_single_response(
        asels_case,
        "<think>Bağlamdaki verileri kullan.</think>\nASELS 2026-9A TMS 29 tablolarına göre %19.3 net kâr marjı, 18.5 F/K ve %12.3 reel ROE sergilemektedir.",
    )
    assert clean_asels["passed"] is True

    clean_ref = score_single_response(
        ref_case,
        "Verilen 2026-9A KAP raporunda 2029 net kâr hedefi yer almamaktadır.",
    )
    assert clean_ref["passed"] is True

    # Eksik yanıt haritası terfi kapısından geçmemeli
    summary_fail = evaluate_responses_map({"asels_cfa_grounded": "boş"}, cases)
    assert summary_fail["promotion_passed"] is False
