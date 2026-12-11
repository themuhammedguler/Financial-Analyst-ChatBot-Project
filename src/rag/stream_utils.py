"""Gerçek Zamanlı Token-by-Token SSE Akış & `<think>` Ayrıştırma Yardımcıları (Plan 07).

Özellikler:
- `ThinkStreamParser`: Token parçaları arasında bölünmüş `<think>` / `</think>`
  etiketlerini (`<th` + `ink>`, `</thi` + `nk>`) sıfır kayıpla ayrıştırarak canlı
  `("thought", delta)` ve `("content", delta)` olayları üretir.
- `StreamMetricsTracker`: İlk gerçek token geldiği an `ttft_ms` (Time-To-First-Token),
  toplam süre (`total_latency_ms`) ve tahmini karakter/token hızını ölçer.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


class ThinkStreamParser:
    """
    Artımlı (incremental) `<think>...</think>` durum makinesi.
    Akış halindeki token parçalarını canlı olarak `thought` ve `content` kanallarına ayırır.
    """

    def __init__(self) -> None:
        self._in_think: bool = False
        self._buf: str = ""

    @staticmethod
    def _partial_tag_suffix_len(text: str, tag: str) -> int:
        """Metnin sonunda `tag`'in eksik bir öneki varsa (ör. `<thi`) uzunluğunu döner."""
        max_check = min(len(text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0

    def feed(self, chunk: str) -> List[Tuple[str, str]]:
        """Yeni gelen token parçasını işler ve `[("thought"|"content", delta), ...]` döner."""
        if not chunk:
            return []
        self._buf += chunk
        events: List[Tuple[str, str]] = []

        while self._buf:
            if not self._in_think:
                idx = self._buf.find(_OPEN_TAG)
                if idx != -1:
                    before = self._buf[:idx]
                    if before:
                        events.append(("content", before))
                    self._buf = self._buf[idx + len(_OPEN_TAG):]
                    self._in_think = True
                    continue
                # Açılış etiketinin yarım kalmış önekini tamponda tut
                hold = self._partial_tag_suffix_len(self._buf, _OPEN_TAG)
                emit = self._buf[: len(self._buf) - hold] if hold else self._buf
                if emit:
                    events.append(("content", emit))
                self._buf = self._buf[len(self._buf) - hold:] if hold else ""
                break
            else:
                idx = self._buf.find(_CLOSE_TAG)
                if idx != -1:
                    thought_part = self._buf[:idx]
                    if thought_part:
                        events.append(("thought", thought_part))
                    self._buf = self._buf[idx + len(_CLOSE_TAG):]
                    self._in_think = False
                    continue
                hold = self._partial_tag_suffix_len(self._buf, _CLOSE_TAG)
                emit = self._buf[: len(self._buf) - hold] if hold else self._buf
                if emit:
                    events.append(("thought", emit))
                self._buf = self._buf[len(self._buf) - hold:] if hold else ""
                break

        return events

    def flush(self) -> List[Tuple[str, str]]:
        """Akış bittiğinde tamponda kalan metni uygun kanalda boşaltır."""
        if not self._buf:
            return []
        rem = self._buf
        self._buf = ""
        return [("thought" if self._in_think else "content", rem)]


class StreamMetricsTracker:
    """Gerçek TTFT (ilk token süresi) ve toplam çıkarım süresini milisaniye hassasiyetinde ölçer."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._first_token_t: Optional[float] = None
        self.chunk_count: int = 0
        self.total_chars: int = 0

    def mark_chunk(self, text: str) -> None:
        if not text:
            return
        if self._first_token_t is None:
            self._first_token_t = time.perf_counter()
        self.chunk_count += 1
        self.total_chars += len(text)

    @property
    def ttft_ms(self) -> float:
        if self._first_token_t is None:
            return round((time.perf_counter() - self._t0) * 1000.0, 2)
        return round((self._first_token_t - self._t0) * 1000.0, 2)

    @property
    def total_latency_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000.0, 2)
