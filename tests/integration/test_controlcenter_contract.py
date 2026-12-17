"""ControlCenter Gözlemlenebilirlik, Sağlık Sözleşmesi, Prometheus ve Kontrol Düzlemi Testleri."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.ops.notify_controlcenter import (
    build_webhook_payload,
    extract_numeric_metrics,
    sign_payload,
)
from src.services.api.server import app
from src.core.network import KAP_API_BREAKER, MARKET_DATA_BREAKER
from src.services.observability.health_contract import (
    build_health_payload,
    build_observability_summary,
    render_controlcenter_prometheus_metrics,
    reset_all_circuit_breakers,
)
from src.services.observability.telemetry import record_inference_event, record_user_feedback

client = TestClient(app)


def test_health_contract_schema_and_zero_gpu_wakeup():
    """GET /health ControlCenter sözleşmesine uymalı ve Modal GPU'ya istek atmamalı."""
    with patch("src.core.llm_provider.requests.get") as mock_http_get:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    # Zero-wakeup: sağlık kontrolü dış HTTP ping atmamalı
    mock_http_get.assert_not_called()

    assert data["status"] in {"ok", "degraded", "error"}
    assert data["service"] == "financial-analyst-chatbot"
    assert isinstance(data["version"], str) and len(data["version"]) >= 5
    assert data["created_at"].endswith("Z")
    assert "dependencies" in data and isinstance(data["dependencies"], dict)
    for required_dep in (
        "kap_xbrl_master",
        "fundamental_reports",
        "hot_faiss",
        "kap_fts5",
        "mg_llm",
        "yahoo_breaker",
        "tefas_breaker",
        "kap_breaker",
        "tcmb_breaker",
    ):
        assert required_dep in data["dependencies"]
    assert isinstance(data["metrics"], dict)
    assert "health_score_pct" in data["metrics"]
    assert "kap_xbrl_companies" in data["metrics"]


def test_health_reports_degraded_when_breaker_open():
    """Bir dış servis devre kesicisi OPEN olursa /health 'degraded' raporlamalı."""
    try:
        MARKET_DATA_BREAKER._opened_at = 10**12
        MARKET_DATA_BREAKER._failure_count = 5
        payload = build_health_payload(include_live_checks=False)
        assert payload["dependencies"]["yahoo_breaker"] == "error"
        assert payload["status"] in {"degraded", "error"}
        assert payload["metrics"]["open_circuit_breakers"] >= 1.0
    finally:
        MARKET_DATA_BREAKER.reset()


def test_observability_summary_zero_pii(tmp_path: Path):
    """Zero-PII kuralı: /api/v1/observability/summary ham soru/yanıt/e-posta içermemeli."""
    db_file = tmp_path / "telemetry_test.db"
    secret_question = "benim epostam gizli@ornek.com ASELS yorumu"
    secret_answer = "Gizli müşteri cevabı sk-1234567890abcdef"
    record_inference_event(
        provider="gemini",
        model="gemini-2.5-flash",
        ticker="ASELS",
        ttft_ms=120.0,
        total_latency_ms=450.0,
        cache_hit=True,
        status="ok",
        metadata={"guard_passed": True},
        db_path=db_file,
    )
    record_user_feedback(
        trace_id="tr-test123456",
        rating=1,
        question=secret_question,
        answer=secret_answer,
        db_path=db_file,
    )

    summary = build_observability_summary(window_days=7, db_path=db_file)
    serialized = json.dumps(summary, ensure_ascii=False)
    assert "gizli@ornek.com" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert summary["total_requests"] == 1
    assert summary["cache_hit_rate"] == 1.0
    assert summary["guard_pass_rate_pct"] == 100.0
    assert "dependencies" in summary


def test_prometheus_metrics_match_controlcenter_prefixes(tmp_path: Path):
    """GET /metrics ControlCenter'ın [http_, rag_, llm_, kap_] önekleriyle eşleşmeli."""
    db_file = tmp_path / "prom_test.db"
    record_inference_event(
        provider="mg_llm",
        model="mg-llm-bist",
        ticker="THYAO",
        total_latency_ms=620.0,
        status="ok",
        db_path=db_file,
    )
    text = render_controlcenter_prometheus_metrics(db_path=db_file)
    for expected_metric in (
        "http_service_health_status",
        "http_open_circuit_breakers",
        "llm_requests_total",
        "llm_latency_p95_ms",
        "rag_cache_hit_ratio",
        "rag_faiss_index_ready",
        "kap_xbrl_companies_total",
        "kap_fundamental_reports_total",
        "bist_llm_requests_total",
    ):
        assert expected_metric in text

    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "llm_requests_total" in resp.text
    assert "kap_xbrl_companies_total" in resp.text


def test_control_plane_endpoints_enforce_auth(monkeypatch):
    """Kontrol uçları anahtar yoksa 503, yanlış anahtarda 401, doğru anahtarda 200 dönmeli."""
    monkeypatch.delenv("FINANCIAL_API_KEY", raising=False)
    monkeypatch.delenv("BIST_API_KEY", raising=False)

    r_locked = client.post("/api/v1/control/reset-breakers")
    assert r_locked.status_code == 503

    monkeypatch.setenv("FINANCIAL_API_KEY", "cc-super-secret-test-key")

    r_unauth = client.post("/api/v1/control/reset-breakers")
    assert r_unauth.status_code == 401

    r_wrong = client.post(
        "/api/v1/control/reset-breakers",
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert r_wrong.status_code == 401

    KAP_API_BREAKER._opened_at = 10**12
    KAP_API_BREAKER._failure_count = 4
    r_ok = client.post(
        "/api/v1/control/reset-breakers",
        headers={"Authorization": "Bearer cc-super-secret-test-key"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["reset"] is True
    assert body["circuit_breakers"]["kap_breaker"] == "CLOSED"

    r_cache = client.post(
        "/api/v1/control/clear-cache",
        headers={"X-API-Key": "cc-super-secret-test-key"},
        json={"clear_qualitative": False},
    )
    assert r_cache.status_code == 200
    assert r_cache.json()["cleared"] is True

    r_caps = client.get("/api/v1/control/capabilities")
    assert r_caps.status_code == 200
    assert r_caps.json()["control_auth_configured"] is True


def test_webhook_hmac_signature_and_metrics_extraction(tmp_path: Path):
    """scripts/notify_controlcenter.py ControlCenter HMAC-SHA256 formatını birebir üretmeli."""
    snap_path = tmp_path / "health_snapshot.json"
    snap_path.write_text(
        json.dumps(
            {
                "status": "ok",
                "metrics": {
                    "health_score_pct": 92.3,
                    "kap_xbrl_companies": 97,
                    "ignored_text": "no-pii",
                },
            }
        ),
        encoding="utf-8",
    )
    metrics = extract_numeric_metrics(str(snap_path))
    assert metrics == {"health_score_pct": 92.3, "kap_xbrl_companies": 97.0}

    payload = build_webhook_payload(
        project_id="financial-analyst-chatbot",
        workflow="scheduled_data_refresh.yml",
        conclusion="success",
        heartbeat_id="financial-data-refresh-cron",
        metrics=metrics,
    )
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    secret = "test-webhook-hmac-secret"
    sig = sign_payload(raw, secret)
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
    assert sig == expected


def test_reset_all_circuit_breakers_clears_modal_state():
    """reset_all_circuit_breakers Modal 404 önbelleğini de temizlemeli."""
    from src.core.llm_provider import LLMProviderHub

    LLMProviderHub.mark_modal_endpoint_offline("https://example.modal.run/v1", reason="404 test")
    res = reset_all_circuit_breakers()
    assert res["reset"] is True
    assert res["modal_offline_entries_cleared"] >= 1
    assert LLMProviderHub.get_modal_offline_info("https://example.modal.run/v1") is None
