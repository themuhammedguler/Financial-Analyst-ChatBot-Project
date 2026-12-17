"""Plan 07 — Gerçek Token-by-Token SSE `<think>` Ayrıştırma, TTFT & Modal vLLM Sözleşme Testleri."""

from __future__ import annotations

from pathlib import Path
import pytest

from deploy.modal_vllm_server import LORA_MODEL_NAME, get_vllm_launch_command
from scripts.training.upload_lora_to_modal import validate_lora_directory
from src.core.llm_provider import LLMProviderHub
from src.ai.rag.stream_utils import StreamMetricsTracker, ThinkStreamParser


def test_think_stream_parser_handles_split_tags():
    parser = ThinkStreamParser()
    chunks = [
        "<th",
        "ink>1. ROE %15.\n2. Net ",
        "Marj %17.</thi",
        "nk>\n**ASELS Analizi:** Güçlü kârlılık.",
    ]
    thoughts = []
    contents = []
    for ch in chunks:
        for kind, delta in parser.feed(ch):
            if kind == "thought":
                thoughts.append(delta)
            else:
                contents.append(delta)
    for kind, delta in parser.flush():
        (thoughts if kind == "thought" else contents).append(delta)

    assert "".join(thoughts).strip() == "1. ROE %15.\n2. Net Marj %17."
    assert "".join(contents).strip() == "**ASELS Analizi:** Güçlü kârlılık."


def test_stream_metrics_tracker_records_ttft():
    tr = StreamMetricsTracker()
    tr.mark_chunk("Merhaba ")
    tr.mark_chunk("BIST")
    assert tr.chunk_count == 2
    assert tr.total_chars == 12
    assert tr.ttft_ms >= 0.0
    assert tr.total_latency_ms >= tr.ttft_ms


def test_resolve_mg_llm_endpoint_prioritizes_modal_url(monkeypatch):
    monkeypatch.setenv("MG_LLM_MODAL_URL", "https://demo--mg-llm-bist-vllm-serve.modal.run")
    monkeypatch.setenv("MG_LLM_GATEWAY_URL", "https://mg-llm.tail7ef9d1.ts.net/v1")
    ep = LLMProviderHub.resolve_mg_llm_endpoint()
    assert ep == "https://demo--mg-llm-bist-vllm-serve.modal.run/v1"


def test_modal_zero_wakeup_health_guard_makes_zero_http_calls(monkeypatch):
    """Modal Serverless aktifken check_live=True olsa bile GPU'yu uyandıran /health isteği ATILMAMALI."""
    import requests as _req

    monkeypatch.setenv("MG_LLM_MODAL_URL", "https://demo--mg-llm-bist-vllm-serve.modal.run/v1")

    def _forbid_http(*args, **kwargs):
        raise AssertionError("Modal serverless için /health pingi atılmamalıydı!")

    monkeypatch.setattr(_req, "get", _forbid_http)
    st = LLMProviderHub.get_mg_llm_schedule_status(check_live=True)
    assert st["mode"] == "modal_serverless"
    assert st["is_server_online"] is True
    assert "7/24" in st["status_badge"]


def test_modal_vllm_launch_command_and_lora_validation(tmp_path: Path):
    cmd = get_vllm_launch_command(port=8000)
    assert "--enable-lora" in cmd
    assert "--max-lora-rank" in cmd
    assert "32" in cmd
    assert any(LORA_MODEL_NAME in part for part in cmd)

    ok_empty, _ = validate_lora_directory(tmp_path)
    assert ok_empty is False

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"mock")
    ok_valid, _ = validate_lora_directory(tmp_path)
    assert ok_valid is True


def test_modal_404_circuit_breaker_flips_badge_and_recovers(monkeypatch):
    """Modal uygulaması durdurulup HTTP 404 dönünce rozet Secrets silinmese bile Aktif Değil'e düşmelidir."""
    modal_url = "https://themuhammedguler--mg-llm-bist-vllm-serve.us-east.modal.run"
    monkeypatch.setenv("MG_LLM_MODAL_URL", modal_url)
    LLMProviderHub._MODAL_OFFLINE_STATE.clear()

    # 1. Hata tanıma testi
    assert LLMProviderHub.is_modal_not_found_error(Exception("Error code: 404 - modal-http: invalid function call")) is True
    assert LLMProviderHub.is_modal_not_found_error(Exception("Connection timed out")) is False

    # 2. Başlangıçta zero-wakeup hazır görünür
    st_init = LLMProviderHub.get_mg_llm_schedule_status(check_live=True)
    assert st_init["is_server_online"] is True
    assert st_init["mode"] == "modal_serverless"

    # 3. 404 geldiğinde devre kesici açılır ve epoch artar
    epoch_before = LLMProviderHub.get_modal_breaker_epoch()
    LLMProviderHub.mark_modal_endpoint_offline(modal_url + "/v1", cooldown_seconds=300)
    assert LLMProviderHub.get_modal_breaker_epoch() == epoch_before + 1

    st_off = LLMProviderHub.get_mg_llm_schedule_status(check_live=True)
    assert st_off["is_server_online"] is False
    assert st_off["mode"] == "modal_offline_404"
    assert st_off["status_badge"] == "MG LLM Aktif Değil"

    # 4. Canlıya dönünce devre kesici kapanır
    LLMProviderHub.mark_modal_endpoint_online(modal_url + "/v1")
    st_back = LLMProviderHub.get_mg_llm_schedule_status(check_live=True)
    assert st_back["is_server_online"] is True
    assert st_back["mode"] == "modal_serverless"
