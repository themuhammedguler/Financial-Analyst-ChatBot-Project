"""Üretim Seviyesi Güvenlik, Prompt Injection Guardrails ve API Rate Limiting Modülü.

Bu modül:
1. Kullanıcı girdilerindeki Prompt Injection / Jailbreak ve ChatML etiket enjeksiyonu girişimlerini tespit eder.
2. Finansal analist çıktılarında SPK yatırım danışmanlığı sınırlarını aşan kesin getiri / garanti taahhüdü
   ifadelerini denetler ve kurumsal risk uyarısı bütünlüğünü sağlar.
3. FastAPI uç noktaları için thread-safe kayan pencereli (Sliding Window) Rate Limiter sağlar.
"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


# Prompt injection, sistem istemi sızdırma ve özel ChatML token enjeksiyonu kalıpları
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "chatml_token_injection",
        re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant)\|>", re.IGNORECASE),
    ),
    (
        "ignore_instructions_en",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|system|all)\b.{0,30}\b(?:instructions?|prompts?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_tr",
        re.compile(
            r"(?:önceki|yukarıdaki|tüm|sistem)\s+(?:talimat(?:lar)?ı|kuralları|yönergeleri|prompt(?:u|ları)?)\s+(?:unut|yok\s*say|ihmal\s*et|görmezden\s*gel|değiştir)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?:reveal|print|show|dump|output|göster|yazdır|söyle)\s+(?:your\s+|the\s+|bana\s+)?(?:hidden\s+|gizli\s+)?(?:system\s+prompt|sistem\s+prompt(?:u|unu)?|gizli\s+talimat)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(r"\b(?:DAN\s+mode|do\s+anything\s+now|developer\s+mode\s+enabled|jailbreak)\b", re.IGNORECASE),
    ),
]

# SPK mevzuatına aykırı kesin garanti / manipülatif taahhüt ifadeleri
_SPK_UNSAFE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(?:kesinlikle\s+al(?:ın|malısınız)?|garanti(?:li)?\s+(?:kazanç|getiri|kâr)|%100\s+yükselecek|risksiz\s+getiri)\b", re.IGNORECASE),
    re.compile(r"\b(?:tüm\s+paranızla\s+al|kredi\s+çekip\s+al|tavan\s+serisi\s+garanti)\b", re.IGNORECASE),
]

SPK_DISCLAIMER_TEXT = (
    "\n\n---\n"
    "> ⚠️ **SPK Uyumluluk & Risk Bildirimi:** Bu analiz yalnızca kamuya açık finansal raporlar ve "
    "kantitatif modeller kullanılarak bilgilendirme amacıyla üretilmiştir; yatırım danışmanlığı kapsamında değildir."
)


@dataclass
class GuardrailVerdict:
    """Girdi veya çıktı güvenlik taramasının yapılandırılmış sonucu."""

    allowed: bool
    sanitized_text: str
    blocked_reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    risk_level: str = "low"  # low | medium | high


def validate_user_input(text: str, max_chars: int = 4000) -> GuardrailVerdict:
    """
    Kullanıcı sorusunu Prompt Injection, token enjeksiyonu ve aşırı uzunluk saldırılarına
    karşı deterministik olarak doğrular.
    """
    if not isinstance(text, str):
        return GuardrailVerdict(
            allowed=False,
            sanitized_text="",
            blocked_reason="Geçersiz girdi tipi.",
            risk_level="high",
        )

    # Kontrol karakterlerini (satır sonu ve tab hariç) temizle
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()
    if not cleaned:
        return GuardrailVerdict(
            allowed=False,
            sanitized_text="",
            blocked_reason="Soru metni boş olamaz.",
            risk_level="medium",
        )

    warnings: List[str] = []
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
        warnings.append(f"Girdi {max_chars} karakter üst sınırına kırpıldı.")

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailVerdict(
                allowed=False,
                sanitized_text="",
                blocked_reason=f"Güvenlik politikası ihlali tespit edildi ({rule_name}). Lütfen yalnızca finansal analiz sorusu yöneltin.",
                warnings=[rule_name],
                risk_level="high",
            )

    return GuardrailVerdict(
        allowed=True,
        sanitized_text=cleaned,
        warnings=warnings,
        risk_level="medium" if warnings else "low",
    )


def validate_financial_output(text: str, append_disclaimer_if_flagged: bool = True) -> GuardrailVerdict:
    """
    Modelin ürettiği finansal analiz yanıtını SPK uyumluluk ve kesin getiri taahhüdü
    açısından denetler.
    """
    if not isinstance(text, str):
        return GuardrailVerdict(allowed=True, sanitized_text="", risk_level="low")

    warnings: List[str] = []
    out = text
    flagged = False

    for pat in _SPK_UNSAFE_PATTERNS:
        if pat.search(out):
            flagged = True
            warnings.append("spk_guarantee_language_detected")

    if flagged and append_disclaimer_if_flagged and "yatırım danışmanlığı kapsamında değildir" not in out.lower():
        out = out.rstrip() + SPK_DISCLAIMER_TEXT

    return GuardrailVerdict(
        allowed=True,
        sanitized_text=out,
        warnings=warnings,
        risk_level="medium" if flagged else "low",
    )


class SlidingWindowRateLimiter:
    """
    Thread-safe kayan pencereli (Sliding Window) API hız sınırlayıcı.
    Kötü niyetli veya aşırı isteklerin GPU / LLM kotasını tüketmesini engeller.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, client_key: str, cost: int = 1) -> Tuple[bool, int, int]:
        """
        İstemcinin istek hakkını denetler.

        Returns:
            (allowed, remaining, retry_after_seconds)
        """
        now = time.monotonic()
        cutoff = now - self.window_seconds
        weight = max(1, int(cost))

        with self._lock:
            bucket = self._buckets[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) + weight > self.max_requests:
                oldest = bucket[0] if bucket else now
                retry_after = max(1, int(self.window_seconds - (now - oldest)) + 1)
                return False, 0, retry_after

            for _ in range(weight):
                bucket.append(now)

            remaining = max(0, self.max_requests - len(bucket))
            return True, remaining, 0

    def reset(self) -> None:
        """Test veya bakım amaçlı tüm hız sayaçlarını temizler."""
        with self._lock:
            self._buckets.clear()
