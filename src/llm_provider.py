"""Çoklu LLM Sağlayıcı & Çıkarım Motoru (Universal LLM Provider Hub).

Bulut API bağımlılığını kırarak;
1. Google Gemini (Bulut / Cloud)
2. Ollama (Tamamen Yerel / On-Premises localhost:11434)
3. Google Colab Pro / vLLM / Özel GPU Sunucusu (OpenAI Uyumlu Endpoint)
4. LM Studio / LocalAI

arasında kesintisiz geçiş ve gerçek zamanlı token akışı (streaming) sağlar.
"""

from __future__ import annotations

import logging
from typing import Optional, Dict, Any, Tuple
import requests

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import (
    GOOGLE_API_KEY,
    DEFAULT_LLM_MODEL,
    ADVANCED_LLM_MODEL,
)

logger = logging.getLogger(__name__)


def _get_chat_openai_class():
    """ChatOpenAI sınıfını esnek ve uyumlu şekilde içe aktarır."""
    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI
    except ImportError:
        pass
    try:
        from langchain_community.chat_models.openai import ChatOpenAI
        return ChatOpenAI
    except ImportError:
        pass
    from langchain_community.chat_models import ChatOpenAI
    return ChatOpenAI

# Desteklenen Model Sağlayıcıları
PROVIDER_GEMINI = "gemini"
PROVIDER_OLLAMA = "ollama"
PROVIDER_COLAB = "colab"
PROVIDER_MG_LLM = "mg_llm"
PROVIDER_CUSTOM = "custom"

# Varsayılan Yerel, Laptop Gateway ve Uzak Colab Sunucu Adresleri
import os
from datetime import datetime, timezone, timedelta

DEFAULT_OLLAMA_URL = "http://localhost:11434/v1"
DEFAULT_LAPTOP_GATEWAY_URL = os.getenv("MG_LLM_GATEWAY_URL", "https://mg-llm.tail7ef9d1.ts.net/v1")
DEFAULT_COLAB_URL = os.getenv("COLAB_API_URL", DEFAULT_LAPTOP_GATEWAY_URL)
DEFAULT_LOCAL_MODEL = "qwen2.5:7b"
MG_LLM_MODEL_ID = "mg-llm-bist-analyst"
MG_LLM_OFFLINE_BADGE = "🔴 MG LLM Aktif Değil"

# MG LLM Laptop Sunucusu Aktif Çalışma Saatleri (Türkiye Saati UTC+3: Varsayılan 12:00 - 20:00)
MG_LLM_ACTIVE_START_HOUR = int(os.getenv("MG_LLM_START_HOUR", "12"))
MG_LLM_ACTIVE_END_HOUR = int(os.getenv("MG_LLM_END_HOUR", "20"))


class LLMProviderHub:
    """Farklı model sağlayıcılarını (MG LLM Cloudflare->WSL2 Nginx->Tailscale->Colab Gateway ve Gemini) tek çatı altında yöneten fabrika sınıfı."""

    @staticmethod
    def _get_secret_or_env(key: str, default: str = "") -> str:
        val = os.getenv(key, "").strip()
        if val:
            return val
        try:
            import streamlit as st
            val = str(st.secrets.get(key, "")).strip()
            if val:
                return val
        except Exception:
            pass
        return default

    @staticmethod
    def resolve_mg_llm_endpoint(base_url: Optional[str] = None) -> str:
        """
        MG LLM için öncelik sırasına göre:
        1. Streamlit Secrets / Env `MG_LLM_MODAL_URL` (7/24 Modal Serverless L4 + vLLM)
        2. Streamlit Secrets / Env `MG_LLM_GATEWAY_URL` (Tailscale Funnel -> Laptop -> Colab)
        3. Açıkça verilen `base_url` veya varsayılan kalıcı Tailscale Funnel adresi
        hedef sunucu adresini çözer ve sonunda `/v1` bulunmasını garanti eder.
        """
        modal_url = LLMProviderHub._get_secret_or_env("MG_LLM_MODAL_URL")
        secret_gateway = LLMProviderHub._get_secret_or_env("MG_LLM_GATEWAY_URL")
        clean_base = (base_url or "").strip()
        if "ngrok" in clean_base:
            clean_base = ""
        candidate = (modal_url or secret_gateway or clean_base or DEFAULT_LAPTOP_GATEWAY_URL or DEFAULT_COLAB_URL).strip().rstrip("/")
        if candidate and not candidate.endswith("/v1"):
            candidate = f"{candidate}/v1"
        return candidate

    @staticmethod
    def resolve_mg_llm_api_key(api_key: Optional[str] = None) -> str:
        """
        Cloudflare Tunnel / WSL2 Nginx / Colab FastAPI katmanındaki `X-API-Key` ve
        `Authorization: Bearer` koruması için `MG_LLM_API_KEY` anahtarını çözer.
        """
        if api_key and api_key.strip():
            return api_key.strip()
        return LLMProviderHub._get_secret_or_env("MG_LLM_API_KEY", "colab-secret-key")

    @staticmethod
    def get_mg_llm_schedule_status(
        base_url: Optional[str] = None,
        check_live: bool = False,
        current_hour_override: Optional[int] = None,
        timeout: float = 1.5,
    ) -> Dict[str, Any]:
        """
        MG LLM Laptop -> Colab köprü sunucusunun aktif çalışma saatleri (12:00 - 20:00 TRT)
        ve canlı bağlantı durumunu tek hızlı /health isteğiyle (UI kilitlenmeden) kontrol eder.
        """
        trt_tz = timezone(timedelta(hours=3))
        now_trt = datetime.now(trt_tz)
        hour_trt = current_hour_override if current_hour_override is not None else now_trt.hour

        is_within_schedule = MG_LLM_ACTIVE_START_HOUR <= hour_trt < MG_LLM_ACTIVE_END_HOUR
        window_str = f"{MG_LLM_ACTIVE_START_HOUR:02d}:00 – {MG_LLM_ACTIVE_END_HOUR:02d}:00"
        endpoint = LLMProviderHub.resolve_mg_llm_endpoint(base_url)
        is_modal_serverless = ".modal.run" in endpoint.lower() or bool(
            LLMProviderHub._get_secret_or_env("MG_LLM_MODAL_URL")
        )

        # Maliyet Koruması (Zero-Wakeup): Modal.com scale-to-zero uç noktasına sayfa açılışında
        # ASLA /health pingi atma; aksi halde keep_alive veya ziyaretler L4 GPU'yu boşa uyandırır!
        if is_modal_serverless:
            return {
                "is_within_schedule": True,
                "current_hour_trt": hour_trt,
                "active_window_str": "7/24 Serverless",
                "endpoint_url": endpoint,
                "is_server_online": True,
                "ping_message": "Modal Serverless L4 (İstek anında uyanır · Boşta $0)",
                "status_badge": "⚡ MG LLM Bulut (7/24 Hazır)",
                "mode": "modal_serverless",
            }

        is_online = False
        ping_msg = ""
        if check_live:
            # Yalnızca tek bir hızlı /health kontrolü yap (kapalıysa çift timeout ile arayüzü kilitleme)
            try:
                base_root = endpoint[:-3] if endpoint.endswith("/v1") else endpoint.rstrip("/")
                h_resp = requests.get(f"{base_root}/health", timeout=max(0.5, float(timeout)))
                if h_resp.status_code == 200:
                    is_online = True
                    ping_msg = "MG LLM Canlı Sunucu Aktif"
            except Exception as exc:
                ping_msg = f"Gateway yanıt vermedi ({type(exc).__name__})"

        if is_online:
            status_badge = "🟢 MG LLM Aktif"
            mode = "live_gateway"
        elif is_within_schedule:
            status_badge = MG_LLM_OFFLINE_BADGE
            mode = "scheduled_window"
        else:
            status_badge = MG_LLM_OFFLINE_BADGE
            mode = "off_hours_quant"

        return {
            "is_within_schedule": is_within_schedule,
            "current_hour_trt": hour_trt,
            "active_window_str": window_str,
            "endpoint_url": endpoint,
            "is_server_online": is_online,
            "ping_message": ping_msg,
            "status_badge": status_badge,
            "mode": mode,
        }

    @staticmethod
    def get_chat_model(
        provider: str = PROVIDER_GEMINI,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        streaming: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 2,
    ) -> BaseChatModel:
        """
        Seçilen sağlayıcıya (MG LLM / Colab / Ollama / Gemini) göre LangChain uyumlu
        sohbet modeli nesnesi üretir.
        """
        provider_clean = (provider or PROVIDER_GEMINI).lower().strip()

        # 1. YEREL OLLAMA (Local On-Premises)
        if provider_clean == PROVIDER_OLLAMA:
            url = base_url or DEFAULT_OLLAMA_URL
            model = model_name or DEFAULT_LOCAL_MODEL
            logger.info(f"[LLMProvider] Yerel Ollama modeli bağlanıyor: {model} ({url})")
            ChatOpenAI_cls = _get_chat_openai_class()
            return ChatOpenAI_cls(
                base_url=url,
                api_key=api_key or "ollama",
                model=model,
                temperature=temperature,
                streaming=streaming,
                max_retries=max_retries,
            )

        # 2. MG LLM (Modal Serverless L4 vLLM VEYA Tailscale Funnel -> WSL2 Nginx -> Colab L4 GPU:8000)
        elif provider_clean in (PROVIDER_COLAB, PROVIDER_MG_LLM, PROVIDER_CUSTOM):
            url = LLMProviderHub.resolve_mg_llm_endpoint(base_url)
            resolved_key = LLMProviderHub.resolve_mg_llm_api_key(api_key)
            model = model_name or MG_LLM_MODEL_ID
            logger.info(f"[LLMProvider] MG LLM bağlanıyor (streaming={streaming}): {model} ({url})")
            ChatOpenAI_cls = _get_chat_openai_class()
            return ChatOpenAI_cls(
                base_url=url,
                api_key=resolved_key,
                default_headers={"X-API-Key": resolved_key},
                model=model,
                temperature=0.12,
                streaming=bool(streaming),
                max_retries=max_retries,
                extra_body={"repetition_penalty": 1.0, "top_p": 0.85, "max_tokens": 1024},
            )

        # 3. GOOGLE GEMINI (Varsayılan Bulut)
        else:
            selected_model = model_name or DEFAULT_LLM_MODEL
            logger.info(f"[LLMProvider] Google Gemini modeli bağlanıyor: {selected_model}")
            return ChatGoogleGenerativeAI(
                model=selected_model,
                temperature=temperature,
                google_api_key=GOOGLE_API_KEY,
                streaming=streaming,
                max_retries=max_retries,
            )

    @staticmethod
    def test_connection(
        provider: str,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Seçilen sağlayıcı ile bağlantıyı doğrular ve durum mesajı döner.
        """
        provider_clean = (provider or PROVIDER_GEMINI).lower().strip()

        if provider_clean == PROVIDER_GEMINI:
            if not GOOGLE_API_KEY:
                return False, "Google API Key tanımlı değil."
            return True, "Google Gemini Bulut API hazır."

        url = base_url
        if provider_clean == PROVIDER_OLLAMA:
            url = url or DEFAULT_OLLAMA_URL
        elif provider_clean in (PROVIDER_COLAB, PROVIDER_MG_LLM, PROVIDER_CUSTOM):
            url = LLMProviderHub.resolve_mg_llm_endpoint(url)

        # OpenAI uyumlu /models endpoint kontrolü
        test_url = url.rstrip("/")
        if not test_url.endswith("/v1"):
            models_endpoint = f"{test_url}/v1/models"
        else:
            models_endpoint = f"{test_url}/models"

        try:
            headers = {}
            eff_key = api_key
            if not eff_key and provider_clean in (PROVIDER_COLAB, PROVIDER_MG_LLM, PROVIDER_CUSTOM):
                eff_key = LLMProviderHub.resolve_mg_llm_api_key()
            if eff_key:
                headers["Authorization"] = f"Bearer {eff_key}"
                headers["X-API-Key"] = eff_key
            resp = requests.get(models_endpoint, headers=headers, timeout=3.5)
            if resp.status_code == 200:
                data = resp.json()
                model_count = len(data.get("data", []))
                return True, f"Bağlantı başarılı! {model_count} adet model aktif ({url})."
            else:
                return False, f"Sunucu yanıt verdi ancak hata kodu döndü: {resp.status_code}"
        except Exception as e:
            return False, f"Sunucuya erişilemedi ({url}): {e}"
