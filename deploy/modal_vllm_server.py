"""MG LLM — Modal Serverless L4 GPU + vLLM Dağıtım Şablonu (Boştayken $0 Maliyet).

Laptop veya Google Colab açık tutma zorunluluğunu tamamen kaldırarak:
- Yalnızca istek geldiğinde saniyeler içinde NVIDIA L4 GPU üzerinde vLLM (Continuous Batching) başlatır,
- Boştayken otomatik sıfıra ölçeklenir (scale-to-zero -> $0 GPU maliyeti),
- Doğrudan OpenAI uyumlu `https://<workspace>--mg-llm-vllm-serve.modal.run/v1` adresi verir.

Kurulum & Dağıtım:
    pip install modal
    modal setup
    modal volume create mg-llm-weights
    modal volume put mg-llm-weights ./bist_finans_lora_weights /lora
    modal secret create mg-llm-secrets MG_LLM_API_KEY="mg-bist-2026-..."
    modal deploy deploy/modal_vllm_server.py
"""

from __future__ import annotations

import os

try:
    import modal
except ImportError:
    modal = None  # Yerel test ortamında modal kurulu olmayabilir


APP_NAME = "mg-llm-bist-vllm"
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_MOUNT_PATH = "/weights/lora"
LORA_MODEL_NAME = "mg-llm-bist-analyst"


def get_vllm_launch_command(port: int = 8000) -> list[str]:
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
        "--enable-lora",
        "--max-lora-rank",
        "32",
        "--lora-modules",
        f"{LORA_MODEL_NAME}={LORA_MOUNT_PATH}",
    ]
    api_key = os.environ.get("MG_LLM_API_KEY", "").strip()
    if api_key:
        cmd.extend(["--api-key", api_key])
    return cmd


if modal is not None:
    app = modal.App(APP_NAME)
    weights_vol = modal.Volume.from_name("mg-llm-weights", create_if_missing=True)
    vllm_image = modal.Image.from_registry("vllm/vllm-openai:v0.6.6", add_python="3.11")

    @app.function(
        image=vllm_image,
        gpu="L4",
        scaledown_window=300,
        timeout=600,
        volumes={"/weights": weights_vol},
        secrets=[modal.Secret.from_name("mg-llm-secrets")],
    )
    @modal.web_server(port=8000, startup_timeout=300)
    def serve():
        import subprocess

        subprocess.Popen(get_vllm_launch_command(port=8000))
