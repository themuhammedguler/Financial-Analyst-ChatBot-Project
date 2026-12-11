"""MG LLM — Modal Serverless L4 GPU + vLLM 7/24 Dağıtım Sunucusu (Boştayken $0 Maliyet · Plan 07).

Özellikler:
- NVIDIA L4 GPU (24 GB VRAM) + vLLM Continuous Batching + gerçek Token-by-Token SSE Streaming.
- `min_containers=0` & `scaledown_window=180`: İstek yokken 3 dk içinde sıfıra ölçeklenir ($0 maliyet).
- Rank-32 QLoRA / DPO adaptör desteği (`--enable-lora --max-lora-rank 32`).
- OpenAI uyumlu `/v1/chat/completions`, `/v1/models` ve `/health` uçları + `MG_LLM_API_KEY` koruması.

Tek Komutluk Kurulum & Dağıtım:
    1. pip install modal && modal setup
    2. python scripts/upload_lora_to_modal.py --lora-dir ./bist_finans_lora_weights
    3. modal secret create mg-llm-secrets MG_LLM_API_KEY="<gizli-anahtar>"
    4. modal deploy deploy/modal_vllm_server.py
    5. Dönen URL'yi Streamlit Secrets -> `MG_LLM_MODAL_URL` olarak ekle!
"""

from __future__ import annotations

import os
from typing import List

try:
    import modal
except ImportError:
    modal = None  # Yerel test ortamında modal kurulu olmayabilir


APP_NAME = "mg-llm-bist-vllm"
BASE_MODEL = os.environ.get("MG_LLM_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
LORA_MOUNT_PATH = "/weights/lora"
LORA_MODEL_NAME = "mg-llm-bist-analyst"
SCALEDOWN_SECONDS = int(os.environ.get("MODAL_SCALEDOWN_SECONDS", "180"))


def get_vllm_launch_command(port: int = 8000, lora_path: str = LORA_MOUNT_PATH) -> List[str]:
    """Modal veya herhangi bir GPU bulutunda kullanılacak standart vLLM komutunu üretir."""
    cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--model",
        BASE_MODEL,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.90",
        "--max-num-seqs",
        "32",
        "--enable-chunked-prefill",
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"{LORA_MODEL_NAME}={lora_path}",
    ]
    api_key = os.environ.get("MG_LLM_API_KEY", "").strip()
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("mg-llm-weights", create_if_missing=True)
    hf_cache_vol = modal.Volume.from_name("mg-llm-hf-cache", create_if_missing=True)
    vllm_image = (
        modal.Image.from_registry("vllm/vllm-openai:v0.6.6", add_python="3.11")
        .env({"HF_HOME": "/hf_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    )

    @app.function(
        image=vllm_image,
        gpu="L4",
        min_containers=0,
        scaledown_window=SCALEDOWN_SECONDS,
        timeout=600,
        volumes={"/weights": weights_vol, "/hf_cache": hf_cache_vol},
        secrets=[modal.Secret.from_name("mg-llm-secrets")],
    )
    @modal.web_server(port=8000, startup_timeout=300)
    def serve():
        import subprocess

        subprocess.Popen(get_vllm_launch_command(port=8000))
