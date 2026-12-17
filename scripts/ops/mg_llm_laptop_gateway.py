"""MG LLM Laptop -> Colab Pro Köprü Sunucusu (Relay Gateway).

Mimari Akış:
[Streamlit Uygulaması] ---> [Senin Laptopun (MG LLM Gateway :8088)] ---> [Google Colab Pro GPU]
[Streamlit Uygulaması] <--- [Senin Laptopun (MG LLM Gateway :8088)] <--- [Google Colab Pro GPU]

Özellikler:
1. Laptopun açık olduğu saatlerde (Örn: 12:00 - 20:00) gelen OpenAI uyumlu `/v1/chat/completions`
   ve `/v1/models` isteklerini karşılar, Colab Pro ngrok/vLLM sunucusuna iletir ve yanıtı geri döndürür.
2. Colab URL değiştiğinde Streamlit uygulamasını yeniden başlatmaya gerek kalmadan yalnızca
   laptopundaki `COLAB_UPSTREAM_URL` adresini güncellemen yeterli olur.
3. Çalıştırmak için:
   `python scripts/mg_llm_laptop_gateway.py --colab-url https://xxxx.ngrok-free.dev/v1 --port 8088`
"""

from __future__ import annotations

import argparse
import os
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any

import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [MG-LLM-Gateway] %(message)s")
logger = logging.getLogger("mg_llm_gateway")

app = FastAPI(title="MG LLM Laptop-to-Colab Relay Gateway", version="1.1.0")

# Varsayılan olarak Tailscale VPN üzerindeki sabit colab-gpu:8000 adresine bağlanır
COLAB_UPSTREAM_URL = os.getenv("COLAB_UPSTREAM_URL", "http://colab-gpu:8000/v1")
ACTIVE_START_HOUR = int(os.getenv("MG_LLM_START_HOUR", "12"))
ACTIVE_END_HOUR = int(os.getenv("MG_LLM_END_HOUR", "20"))


def _get_trt_now() -> datetime:
    return datetime.now(timezone(timedelta(hours=3)))


@app.get("/health")
def health_check() -> Dict[str, Any]:
    now_trt = _get_trt_now()
    in_window = ACTIVE_START_HOUR <= now_trt.hour < ACTIVE_END_HOUR
    return {
        "status": "ok",
        "service": "MG LLM Laptop Relay Gateway",
        "trt_time": now_trt.strftime("%Y-%m-%d %H:%M:%S"),
        "active_window": f"{ACTIVE_START_HOUR:02d}:00 - {ACTIVE_END_HOUR:02d}:00",
        "is_within_active_hours": in_window,
        "colab_upstream": COLAB_UPSTREAM_URL,
    }


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "mg-llm-bist-analyst",
                "object": "model",
                "owned_by": "muhammed-guler",
                "ActiveWindow": f"{ACTIVE_START_HOUR:02d}:00-{ACTIVE_END_HOUR:02d}:00",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def relay_chat_completions(request: Request):
    payload = await request.json()
    stream_flag = bool(payload.get("stream", False))
    now_trt = _get_trt_now()
    logger.info(f"İstek alındı ({now_trt.strftime('%H:%M:%S')}, stream={stream_flag}) -> Colab'e yönlendiriliyor: {COLAB_UPSTREAM_URL}")

    upstream_endpoint = f"{COLAB_UPSTREAM_URL.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    auth = request.headers.get("Authorization")
    if auth:
        headers["Authorization"] = auth

    try:
        if stream_flag:
            upstream_resp = requests.post(upstream_endpoint, json=payload, headers=headers, stream=True, timeout=120)
            return StreamingResponse(
                upstream_resp.iter_content(chunk_size=None),
                status_code=upstream_resp.status_code,
                media_type="text/event-stream",
            )
        resp = requests.post(upstream_endpoint, json=payload, headers=headers, timeout=90)
        return JSONResponse(status_code=resp.status_code, content=resp.json())
    except Exception as e:
        logger.error(f"Colab upstream bağlantı hatası: {e}")
        raise HTTPException(status_code=502, detail=f"MG LLM Laptop Gateway -> Colab (colab-gpu:8000) bağlantı hatası: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MG LLM Laptop -> Colab Relay Gateway")
    parser.add_argument("--colab-url", type=str, default=COLAB_UPSTREAM_URL, help="Colab ngrok /v1 URL")
    parser.add_argument("--port", type=int, default=8088, help="Laptop Gateway yerel portu")
    args = parser.parse_args()

    COLAB_UPSTREAM_URL = args.colab_url
    logger.info(f"🚀 MG LLM Laptop Gateway başlatılıyor (Port: {args.port} | Aktif Saatler: {ACTIVE_START_HOUR:02d}:00-{ACTIVE_END_HOUR:02d}:00)")
    logger.info(f"🔗 Hedef Colab GPU Sunucusu: {COLAB_UPSTREAM_URL}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
