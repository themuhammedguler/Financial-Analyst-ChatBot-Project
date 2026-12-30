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
BASE_MODEL = os.environ.get("MG_LLM_BASE_MODEL", "Qwen/Qwen3-8B")
LORA_MOUNT_PATH = "/weights/lora"
LORA_MODEL_NAME = "mg-llm-bist-analyst"
SCALEDOWN_SECONDS = int(os.environ.get("MODAL_SCALEDOWN_SECONDS", "120"))
QUANTIZATION_MODE = os.environ.get("MG_LLM_QUANTIZATION", "").strip().lower()


def get_vllm_launch_command(port: int = 8000, lora_path: str = LORA_MOUNT_PATH) -> List[str]:
    """Modal veya herhangi bir GPU bulutunda kullanılacak standart vLLM komutunu üretir (Qwen3-8B uyumlu)."""
    import sys

    cmd = [
        sys.executable,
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
        "3072",
        "--gpu-memory-utilization",
        "0.90",
        "--max-num-seqs",
        "16",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"{LORA_MODEL_NAME}={lora_path}",
    ]
    if os.environ.get("MG_LLM_ENFORCE_EAGER", "false").strip().lower() in ("1", "true", "yes"):
        cmd.append("--enforce-eager")
    if "qwen3" in BASE_MODEL.lower():
        cmd.extend(["--default-chat-template-kwargs", '{"enable_thinking": false}'])
    if QUANTIZATION_MODE in ("fp8", "awq", "gptq"):
        cmd.extend(["--quantization", QUANTIZATION_MODE])
    api_key = os.environ.get("MG_LLM_API_KEY", "").strip()
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("mg-llm-weights", create_if_missing=True)
    hf_cache_vol = modal.Volume.from_name("mg-llm-hf-cache", create_if_missing=True)
    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm>=0.8.5",
            "transformers>=4.51.0",
            "hf-transfer>=0.1.8",
            "huggingface-hub>=0.29.0",
        )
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
        from pathlib import Path

        # Volume içi LoRA dizinini doğrula (/weights/lora veya /weights/lora/bist_finans_lora_weights)
        lora_dir = Path(LORA_MOUNT_PATH)
        if not (lora_dir / "adapter_config.json").exists():
            nested = next(lora_dir.rglob("adapter_config.json"), None)
            if nested is not None:
                lora_dir = nested.parent

        subprocess.Popen(get_vllm_launch_command(port=8000, lora_path=str(lora_dir)))
