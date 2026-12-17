"""Plan 09 — MG LLM v2 Birleşik KAP + TEFAS + Anti-Halüsinasyon DPO Veri Boru Hattı Testleri."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.training.build_mg_llm_v2_dataset import build_v2_datasets


def test_build_mg_llm_v2_datasets_and_leakage_free_split(tmp_path: Path):
    manifest = build_v2_datasets(output_dir=tmp_path, max_tefas_funds=6, max_tefas_pairs=6)
    c = manifest["counts"]

    assert c["sft_total"] >= 100
    assert c["dpo_total"] >= 100
    assert c["sft_train"] > 0 and c["sft_val"] > 0
    assert "anti_hallucination_refusal" in manifest["categories"]
    assert "tefas_fund_single_analysis" in manifest["categories"]
    assert "kap_real_2026_cot" in manifest["categories"]

    # Train ve Val ticker kümeleri tamamen ayrık (leakage-free) olmalı
    train_rows = [json.loads(ln) for ln in (tmp_path / "finetune_mg_llm_v2_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in (tmp_path / "finetune_mg_llm_v2_sft_val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_tickers = {r["ticker"] for r in train_rows}
    val_tickers = {r["ticker"] for r in val_rows}
    assert train_tickers.isdisjoint(val_tickers)

    # Her SFT örneği temiz <think>...</think> bütünlüğü taşımalı
    assert all("<think>" in r["output"] and "</think>" in r["output"] for r in train_rows[:25])

    # SHA-256 manifest doğrulanmış olmalı
    assert (tmp_path / "mg_llm_v2_dataset_manifest.json").exists()
    assert len(manifest["files"]["finetune_mg_llm_v2_dpo.jsonl"]["sha256"]) == 64
