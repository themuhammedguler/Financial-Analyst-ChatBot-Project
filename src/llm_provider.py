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
DEFAULT_LAPTOP_GATEWAY_URL = os.getenv("MG_LLM_GATEWAY_URL", "https://attentive-uncanny-usual.ngrok-free.dev/v1")
DEFAULT_COLAB_URL = os.getenv("COLAB_API_URL", DEFAULT_LAPTOP_GATEWAY_URL)
DEFAULT_LOCAL_MODEL = "qwen2.5:7b"
MG_LLM_MODEL_ID = "mg-llm-bist-analyst"

# MG LLM Laptop Sunucusu Aktif Çalışma Saatleri (Türkiye Saati UTC+3: Varsayılan 12:00 - 20:00)
MG_LLM_ACTIVE_START_HOUR = int(os.getenv("MG_LLM_START_HOUR", "12"))
MG_LLM_ACTIVE_END_HOUR = int(os.getenv("MG_LLM_END_HOUR", "20"))


class LLMProviderHub:
    """Farklı model sağlayıcılarını (MG LLM Laptop->Colab Gateway ve Gemini) tek çatı altında yöneten fabrika sınıfı."""

    @staticmethod
    def resolve_mg_llm_endpoint(base_url: Optional[str] = None) -> str:
        """
        MG LLM için öncelik sırasına göre (1. Özel URL, 2. MG_LLM_GATEWAY_URL, 3. COLAB_API_URL)
        hedef sunucu adresini çözer.
        """
        candidate = (base_url or "").strip()
        if candidate:
            return candidate
        return DEFAULT_LAPTOP_GATEWAY_URL or DEFAULT_COLAB_URL

    @staticmethod
    def get_mg_llm_schedule_status(
        base_url: Optional[str] = None,
        check_live: bool = False,
        current_hour_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        MG LLM Laptop -> Colab köprü sunucusunun aktif çalışma saatleri (12:00 - 20:00 TRT)
        ve canlı bağlantı durumunu kontrol eder.
        """
        trt_tz = timezone(timedelta(hours=3))
        now_trt = datetime.now(trt_tz)
        hour_trt = current_hour_override if current_hour_override is not None else now_trt.hour

        is_within_schedule = MG_LLM_ACTIVE_START_HOUR <= hour_trt < MG_LLM_ACTIVE_END_HOUR
        window_str = f"{MG_LLM_ACTIVE_START_HOUR:02d}:00 – {MG_LLM_ACTIVE_END_HOUR:02d}:00"
        endpoint = LLMProviderHub.resolve_mg_llm_endpoint(base_url)

        is_online = False
        ping_msg = ""
        if check_live:
            is_online, ping_msg = LLMProviderHub.test_connection(PROVIDER_MG_LLM, base_url=endpoint)

        if is_online:
            status_badge = f"🟢 MG LLM Canlı Sunucu Aktif ({window_str})"
            mode = "live_gateway"
        elif is_within_schedule:
            status_badge = f"⚡ MG LLM Aktif Saat Dilimi ({window_str})"
            mode = "scheduled_window"
        else:
            status_badge = f"🌙 MG LLM Mesai Dışı ({window_str} Arası Canlı GPU • Şu An Yerel Quant Motoru Aktif)"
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

        # 2. MG LLM (LAPTOP GATEWAY -> COLAB PRO ÖZEL GPU SUNUCUSU)
        elif provider_clean in (PROVIDER_COLAB, PROVIDER_MG_LLM, PROVIDER_CUSTOM):
            url = LLMProviderHub.resolve_mg_llm_endpoint(base_url)
            model = model_name or MG_LLM_MODEL_ID
            logger.info(f"[LLMProvider] MG LLM (Laptop/Colab Gateway) bağlanıyor: {model} ({url})")
            ChatOpenAI_cls = _get_chat_openai_class()
            return ChatOpenAI_cls(
                base_url=url,
                api_key=api_key or "colab-secret-key",
                model=model,
                temperature=0.22,
                streaming=False,
                max_retries=max_retries,
                extra_body={"repetition_penalty": 1.08, "top_p": 0.90, "max_tokens": 1024},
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
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            resp = requests.get(models_endpoint, headers=headers, timeout=3.5)
            if resp.status_code == 200:
                data = resp.json()
                model_count = len(data.get("data", []))
                return True, f"Bağlantı başarılı! {model_count} adet model aktif ({url})."
            else:
                return False, f"Sunucu yanıt verdi ancak hata kodu döndü: {resp.status_code}"
        except Exception as e:
            return False, f"Sunucuya erişilemedi ({url}): {e}"
