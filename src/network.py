"""Ağ, SSL ve Dış Servis Dayanıklılık (Circuit Breaker + Stale-While-Revalidate) Modülü.

1. Windows ortamında dosya yolunda ASCII dışı Türkçe karakterler olduğunda (örn: Masaüstü)
   libcurl ve OpenSSL'in SSL hatası vermesini önlemek için CA sertifikasını güvenli
   temp dizinine yönlendirir.
2. Dış veri sağlayıcıları (`yfinance`, TEFAS API, KAP) yavaşladığında veya hata verdiğinde
   uygulamanın kilitlenmesini önleyen thread-safe **Circuit Breaker + Stale-While-Revalidate Cache**
   sunar.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import certifi

logger = logging.getLogger(__name__)


def ensure_ascii_ca_bundle() -> None:
    """Windows'ta dosya yolunda ASCII dışı karakterler olduğunda (Masaüstü vb.)
    libcurl SSL error hatasını önlemek için CA sertifikasını ASCII temp dizinine kopyalar.
    """
    if os.name != "nt":
        return
    try:
        ca_path = certifi.where()
        if any(ord(c) > 127 for c in ca_path):
            ascii_ca = os.path.join(tempfile.gettempdir(), "cacert.pem")
            if not os.path.exists(ascii_ca):
                shutil.copyfile(ca_path, ascii_ca)
            os.environ.setdefault("CURL_CA_BUNDLE", ascii_ca)
            os.environ.setdefault("SSL_CERT_FILE", ascii_ca)
    except Exception:
        pass


class ExternalServiceCircuitBreaker:
    """
    Dış API çağrıları (yfinance, TEFAS, KAP) için CLOSED / OPEN / HALF_OPEN
    durum makinesi ve Stale-While-Revalidate önbelleği.

    - Ardışık `failure_threshold` hata sonrası devre `OPEN` olur; `recovery_timeout`
      saniye boyunca dış API beklenmeden doğrudan son başarılı önbellek (stale) veya
      fallback değeri döner.
    - Süre dolunca `HALF_OPEN` denemesi yapılır; başarıyla dönerse devre tekrar `CLOSED` olur.
    """

    def __init__(
        self,
        service_name: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
        default_ttl: float = 300.0,
    ) -> None:
        self.service_name = service_name
        self.failure_threshold = max(1, int(failure_threshold))
        self.recovery_timeout = max(1.0, float(recovery_timeout))
        self.default_ttl = max(0.0, float(default_ttl))
        self._lock = threading.RLock()
        self._failure_count = 0
        self._opened_at: Optional[float] = None
        # key -> (timestamp_monotonic, value)
        self._cache: Dict[str, Tuple[float, Any]] = {}

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "CLOSED"
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout:
                return "HALF_OPEN"
            return "OPEN"

    def call_with_fallback(
        self,
        cache_key: str,
        fetcher: Callable[[], Any],
        fallback_fn: Optional[Callable[[], Any]] = None,
        ttl_seconds: Optional[float] = None,
    ) -> Tuple[Any, str]:
        """
        Veriyi önce taze önbellekten, değilse Circuit Breaker korumalı `fetcher` üzerinden çeker.

        Returns:
            (data, source_tag) -> source_tag: 'cache_fresh' | 'live' | 'cache_stale' | 'fallback'
        """
        now = time.monotonic()
        ttl = self.default_ttl if ttl_seconds is None else max(0.0, float(ttl_seconds))

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and (now - cached[0]) <= ttl:
                return cached[1], "cache_fresh"

            current_state = self.state
            if current_state == "OPEN":
                if cached is not None:
                    return cached[1], "cache_stale"
                if fallback_fn is not None:
                    return fallback_fn(), "fallback"
                raise RuntimeError(f"[{self.service_name}] Circuit Breaker OPEN ve yedek veri yok.")

        try:
            value = fetcher()
            with self._lock:
                self._failure_count = 0
                self._opened_at = None
                self._cache[cache_key] = (time.monotonic(), value)
            return value, "live"
        except Exception as exc:
            with self._lock:
                self._failure_count += 1
                if self._failure_count >= self.failure_threshold:
                    self._opened_at = time.monotonic()
                    logger.warning(
                        "[%s] Circuit Breaker OPEN oldu (%d ardışık hata): %s",
                        self.service_name,
                        self._failure_count,
                        exc,
                    )
                cached_stale = self._cache.get(cache_key)

            if cached_stale is not None:
                return cached_stale[1], "cache_stale"
            if fallback_fn is not None:
                return fallback_fn(), "fallback"
            raise

    def reset(self) -> None:
        with self._lock:
            self._failure_count = 0
            self._opened_at = None
            self._cache.clear()


# Paylaşılan dış servis devre kesicileri
MARKET_DATA_BREAKER = ExternalServiceCircuitBreaker("yfinance_market", failure_threshold=3, recovery_timeout=60.0)
TEFAS_API_BREAKER = ExternalServiceCircuitBreaker("tefas_api", failure_threshold=3, recovery_timeout=120.0)
KAP_API_BREAKER = ExternalServiceCircuitBreaker("kap_official_api", failure_threshold=3, recovery_timeout=90.0, default_ttl=300.0)
TCMB_API_BREAKER = ExternalServiceCircuitBreaker("tcmb_macro_api", failure_threshold=3, recovery_timeout=180.0, default_ttl=21600.0)

# Modül import edildiğinde otomatik SSL düzeltmesini çalıştır
ensure_ascii_ca_bundle()
