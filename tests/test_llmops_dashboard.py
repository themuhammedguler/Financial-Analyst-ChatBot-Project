"""Plan 06 — Canlı LLMOps Kontrol Merkezi & Kapalı Döngü DPO Flywheel Testleri."""

from __future__ import annotations

from pathlib import Path
import json

from src.observability.telemetry import record_inference_event, record_user_feedback
from src.observability.ops_analytics import (
    create_llmops_latency_chart,
    export_curated_dpo_jsonl,
    get_latency_timeseries,
    get_llmops_kpis,
    get_low_rated_or_flagged_traces,
    get_system_health_matrix,
    mask_sensitive_text,
    save_curated_dpo_pair,
)


def test_llmops_kpis_timeseries_and_dpo_flywheel(tmp_path: Path):
    db = tmp_path / "test_telemetry.db"

    t1 = record_inference_event(
        provider="mg_llm",
        model="mg-llm-bist-analyst",
        ticker="ASELS",
        ttft_ms=420.0,
        total_latency_ms=2100.0,
        cache_hit=False,
        status="ok",
        metadata={"guard_passed": True},
        db_path=db,
    )
    t2 = record_inference_event(
        provider="gemini",
        model="gemini-3.1-flash-lite",
        ticker="THYAO",
        ttft_ms=650.0,
        total_latency_ms=3400.0,
        cache_hit=True,
        status="ok",
        metadata={"guard_passed": False},
        db_path=db,
    )

    record_user_feedback(trace_id=t1, rating=1, provider="mg_llm", question="ASELS yorum", answer="İyi yanıt", db_path=db)
    record_user_feedback(trace_id=t2, rating=-1, provider="gemini", question="THYAO yorum", answer="Eksik yanıt", comment="F/K eski", db_path=db)

    kpis = get_llmops_kpis(window_days=30, db_path=db)
    assert kpis["total_requests"] == 2
    assert kpis["cache_hit_rate_pct"] == 50.0
    assert kpis["guard_pass_rate_pct"] == 50.0
    assert kpis["satisfaction_rate_pct"] == 50.0
    assert kpis["p95_latency_ms"] >= 2100.0

    ts = get_latency_timeseries(window_days=30, db_path=db)
    assert len(ts) == 1
    assert int(ts.iloc[0]["requests"]) == 2
    fig = create_llmops_latency_chart(ts)
    assert fig.layout.dragmode is False

    flagged = get_low_rated_or_flagged_traces(db_path=db)
    assert len(flagged) == 1
    assert flagged[0]["trace_id"] == t2

    ok = save_curated_dpo_pair(
        trace_id=t2,
        prompt="THYAO yorumla bana test@example.com",
        chosen="THYAO 2026-9A hasılatı 981 Mlr TL olup...",
        rejected="Eksik yanıt sk-secret1234567890",
        db_path=db,
    )
    assert ok is True

    jsonl_str, count = export_curated_dpo_jsonl(db_path=db)
    assert count == 1
    row = json.loads(jsonl_str.strip())
    assert "[EMAIL_MASKED]" in row["prompt"]
    assert "[SECRET_MASKED]" in row["rejected"]
    assert "chosen" in row


def test_mask_sensitive_and_system_health_matrix():
    masked = mask_sensitive_text("Bana 0532 123 45 67 veya user@domain.com ve mg-bist-demo-placeholder-00000 yaz")
    assert "[PHONE_MASKED]" in masked
    assert "[EMAIL_MASKED]" in masked
    assert "[SECRET_MASKED]" in masked

    matrix = get_system_health_matrix()
    assert len(matrix) >= 6
