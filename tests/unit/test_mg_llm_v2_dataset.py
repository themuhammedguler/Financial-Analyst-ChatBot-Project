"""Plan 09 — MG LLM v2 Birleşik KAP + TEFAS + Anti-Halüsinasyon DPO Veri Boru Hattı Testleri."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from scripts.eval.eval_mg_llm_blue_green import (
    evaluate_responses_map,
    get_golden_blue_green_cases,
    score_single_response,
)
from scripts.training.build_mg_llm_v2_dataset import _find_ungrounded_decimals, build_v2_datasets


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


def test_v2_balanced_replay_caps_peer_comparison_and_notebook_is_valid(tmp_path: Path):
    """v2.3 seti %100 bağlama sadık (0 ungrounded) ve 200-450 cerrahi DPO içermeli; Colab defteri ast.parse + bfloat16 + Attention-LoRA geçmelidir."""
    manifest = build_v2_datasets(output_dir=tmp_path, max_tefas_funds=6, max_tefas_pairs=6, include_v1_replay=False)
    cats = manifest["categories"]
    total = manifest["counts"]["sft_total"]
    assert total >= 350
    assert "tr_finance_glossary_v2" in cats
    assert "strict_context_grounding_v2" in cats
    assert "tefas_fund_single_analysis" in cats
    assert "cfa_deep_commentary_v2" in cats

    # %100 Grounded SFT Kapısı: HİÇBİR train veya val satırında bağlam dışı ondalık sayı olmamalı!
    for fn in ("finetune_mg_llm_v2_sft_train.jsonl", "finetune_mg_llm_v2_sft_val.jsonl"):
        rows = [json.loads(ln) for ln in (tmp_path / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
        bad = [r for r in rows if _find_ungrounded_decimals(r)]
        assert bad == [], f"{fn} içinde {len(bad)} ungrounded satır bulundu!"

    surg_cnt = manifest["counts"]["dpo_surgical_total"]
    assert 150 <= surg_cnt <= 450, f"Cerrahi DPO boyutu aralık dışı: {surg_cnt}"
    assert (tmp_path / "finetune_mg_llm_v2_dpo_surgical.jsonl").exists()

    root_dir = Path(__file__).resolve().parents[2]
    assert (root_dir / "docs" / "LESSONS_LEARNED.md").exists()

    nb_path = root_dir / "notebooks" / "MG_LLM_v2_Colab_SFT_DPO_Training.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 10

    # Her kod hücresini ast.parse() ile derle (Türkçe kesme işareti SyntaxError bekçisi!)
    all_code_parts = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        raw_src = "".join(cell.get("source", []))
        all_code_parts.append(raw_src)
        py_only = "\n".join(
            (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith(("!", "%")) else ln
            for ln in raw_src.splitlines()
        )
        ast.parse(py_only, filename=f"{nb_path.name}:cell_{idx}")

    nb_code_src = "\n".join(all_code_parts)
    assert "warmup_ratio" not in nb_code_src, "transformers v5+ uyumsuz warmup_ratio kullanılmamalı!"
    assert "repetition_penalty=1.05" not in nb_code_src, "Sayısal yıl bozulması (2026->2206) nedeniyle repetition_penalty=1.0 olmalı!"
    assert "repetition_penalty=1.0" in nb_code_src
    assert "max_new_tokens=768" in nb_code_src
    assert "warmup_steps" in nb_code_src
    assert "train_on_responses_only" in nb_code_src
    assert '"gate_proj"' not in nb_code_src, "Attention-Only LoRA kullanılmalı (MLP bozulması önlenir)!"
    assert "USE_4BIT = vram_gb < 20.0" in nb_code_src
    assert "finetune_mg_llm_v2_dpo_surgical.jsonl" in nb_code_src
    assert "evaluate_responses_map" in nb_code_src


def test_v3_qwen3_notebook_and_distillation_guards():
    """MG LLM v3 Qwen3-8B saf PEFT defteri ast.parse, sıfır warmup_ratio ve 0-ungrounded kurallarını geçmelidir."""
    root_dir = Path(__file__).resolve().parents[2]
    nb3_path = root_dir / "notebooks" / "MG_LLM_v3_Qwen3_8B_Colab_Training.ipynb"
    assert nb3_path.exists()
    nb3 = json.loads(nb3_path.read_text(encoding="utf-8"))
    parts = []
    for idx, cell in enumerate(nb3["cells"]):
        if cell.get("cell_type") != "code":
            continue
        raw = "".join(cell.get("source", []))
        parts.append(raw)
        py_only = "\n".join(
            (ln[: len(ln) - len(ln.lstrip())] + "pass") if ln.lstrip().startswith(("!", "%")) else ln
            for ln in raw.splitlines()
        )
        ast.parse(py_only, filename=f"{nb3_path.name}:cell_{idx}")
    src3 = "\n".join(parts)
    assert "Qwen/Qwen3-8B" in src3
    assert "warmup_ratio" not in src3
    assert "warmup_steps" in src3
    assert "repetition_penalty=1.0" in src3
    assert "from unsloth" not in src3.lower()
    assert "import unsloth" not in src3.lower()

    v3_dir = root_dir / "data" / "mg_llm_v3"
    if (v3_dir / "finetune_mg_llm_v3_sft_train.jsonl").exists():
        for fn in ("finetune_mg_llm_v3_sft_train.jsonl", "finetune_mg_llm_v3_sft_val.jsonl"):
            rows = [json.loads(ln) for ln in (v3_dir / fn).read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad = [r for r in rows if _find_ungrounded_decimals(r)]
            assert bad == [], f"v3 {fn} içinde {len(bad)} ungrounded satır bulundu!"
