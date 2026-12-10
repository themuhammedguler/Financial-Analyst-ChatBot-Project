"""Kurumsal LLMOps Gözlemlenebilirlik, Structured JSON Logging, Prometheus Metrikleri & DPO Data Flywheel.

Özellikler:
- Her LLM / RAG / Quant isteğine benzersiz `trace_id` atar.
- TTFT (İlk Token Süresi), toplam gecikme (ms), sağlayıcı, model, cache hit ve hata durumlarını
  SQLite WAL-mode telemetri deposuna atomik olarak kaydeder.
- `LANGFUSE_PUBLIC_KEY` ve `LANGFUSE_SECRET_KEY` ortam değişkenleri tanımlıysa (ve `langfuse` paketi
  kuruluysa) olayları otomatik olarak Langfuse izleme paneline de iletir.
- Kullanıcı 👍/👎 geri bildirimlerini `user_feedback` tablosunda saklar ve yeni DPO (Tercih Optimizasyonu)
  eğitim adaylarını JSONL formatında dışa aktarabilir.
- FastAPI `/metrics` ucu için standart Prometheus text formatında canlı metrik üretir.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import ROOT_DIR

logger = logging.getLogger("bist.telemetry")

TELEMETRY_DB_DIR = ROOT_DIR / "user_data"
TELEMETRY_DB_PATH = TELEMETRY_DB_DIR / "bist_telemetry.db"

_DB_LOCK = threading.RLock()
_LANGFUSE_CLIENT: Any = None
_LANGFUSE_INIT_TRIED = False


def generate_trace_id() -> str:
    """Her istek için benzersiz, izlenebilir 16 karakterli Trace ID üretir."""
    return f"tr-{uuid.uuid4().hex[:16]}"


def _get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else TELEMETRY_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS telemetry_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            event_type TEXT NOT NULL,
            provider TEXT,
            model TEXT,
            ticker TEXT,
            user_id TEXT,
            ttft_ms REAL,
            total_latency_ms REAL,
            input_chars INTEGER DEFAULT 0,
            output_chars INTEGER DEFAULT 0,
            cache_hit INTEGER DEFAULT 0,
            status TEXT DEFAULT 'ok',
            error_type TEXT,
            metadata_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            user_id TEXT,
            rating INTEGER NOT NULL,
            provider TEXT,
            model TEXT,
            question TEXT,
            answer TEXT,
            comment TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tel_trace ON telemetry_events(trace_id);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_fb_trace ON user_feedback(trace_id);")
    conn.commit()
    return conn


def _get_langfuse_client() -> Any:
    """Opsiyonel Langfuse istemcisini yalnızca anahtarlar tanımlıysa tembel (lazy) başlatır."""
    global _LANGFUSE_CLIENT, _LANGFUSE_INIT_TRIED
    if _LANGFUSE_INIT_TRIED:
        return _LANGFUSE_CLIENT
    _LANGFUSE_INIT_TRIED = True

    pub = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    if not (pub and sec):
        return None
    try:
        from langfuse import Langfuse  # type: ignore

        host = os.environ.get("LANGFUSE_HOST", "https://cloud.langfuse.com").strip()
        _LANGFUSE_CLIENT = Langfuse(public_key=pub, secret_key=sec, host=host)
    except Exception as exc:
        logger.debug("Langfuse istemcisi başlatılamadı (opsiyonel): %s", exc)
        _LANGFUSE_CLIENT = None
    return _LANGFUSE_CLIENT


def record_inference_event(
    *,
    trace_id: Optional[str] = None,
    event_type: str = "llm_inference",
    provider: str = "unknown",
    model: str = "unknown",
    ticker: Optional[str] = None,
    user_id: Optional[str] = None,
    ttft_ms: Optional[float] = None,
    total_latency_ms: Optional[float] = None,
    input_chars: int = 0,
    output_chars: int = 0,
    cache_hit: bool = False,
    status: str = "ok",
    error_type: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Tek bir çıkarım veya API olayını structured JSON + SQLite WAL + (varsa) Langfuse'a kaydeder."""
    tid = trace_id or generate_trace_id()
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_str = json.dumps(metadata or {}, ensure_ascii=False)

    log_payload = {
        "trace_id": tid,
        "ts": now_iso,
        "event": event_type,
        "provider": provider,
        "model": model,
        "ticker": ticker,
        "ttft_ms": round(float(ttft_ms), 2) if ttft_ms is not None else None,
        "latency_ms": round(float(total_latency_ms), 2) if total_latency_ms is not None else None,
        "cache_hit": bool(cache_hit),
        "status": status,
        "error_type": error_type,
    }
    logger.info(json.dumps(log_payload, ensure_ascii=False))

    try:
        with _DB_LOCK:
            conn = _get_conn(db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO telemetry_events (
                        trace_id, timestamp_utc, event_type, provider, model, ticker, user_id,
                        ttft_ms, total_latency_ms, input_chars, output_chars, cache_hit,
                        status, error_type, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        now_iso,
                        event_type,
                        provider,
                        model,
                        ticker,
                        user_id,
                        float(ttft_ms) if ttft_ms is not None else None,
                        float(total_latency_ms) if total_latency_ms is not None else None,
                        int(input_chars),
                        int(output_chars),
                        1 if cache_hit else 0,
                        status,
                        error_type,
                        meta_str,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as exc:
        logger.warning("Telemetri kaydı yazılamadı: %s", exc)

    lf = _get_langfuse_client()
    if lf is not None:
        try:
            lf.trace(
                id=tid,
                name=event_type,
                user_id=user_id,
                metadata=log_payload,
            )
        except Exception:
            pass

    return tid


def record_user_feedback(
    *,
    trace_id: str,
    rating: int,
    question: str = "",
    answer: str = "",
    comment: str = "",
    user_id: Optional[str] = None,
    provider: str = "mg-llm",
    model: str = "mg-llm-bist-analyst",
    db_path: Optional[Path] = None,
) -> bool:
    """
    Kullanıcının 👍 (+1) veya 👎 (-1) geri bildirimini DPO Data Flywheel deposuna kaydeder.
    """
    norm_rating = 1 if int(rating) > 0 else -1
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        with _DB_LOCK:
            conn = _get_conn(db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO user_feedback (
                        trace_id, timestamp_utc, user_id, rating, provider, model, question, answer, comment
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace_id,
                        now_iso,
                        user_id or "anonymous",
                        norm_rating,
                        provider,
                        model,
                        question[:4000],
                        answer[:8000],
                        comment[:1000],
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception as exc:
        logger.warning("Kullanıcı geri bildirimi kaydedilemedi: %s", exc)
        return False

    lf = _get_langfuse_client()
    if lf is not None:
        try:
            lf.score(trace_id=trace_id, name="user_rating", value=norm_rating, comment=comment)
        except Exception:
            pass

    return True


def export_feedback_for_dpo(output_path: Path, db_path: Optional[Path] = None) -> int:
    """
    Toplanan kullanıcı geri bildirimlerini sonraki DPO ince ayar turu için JSONL dosyasına aktarır.
    """
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            rows = conn.execute(
                "SELECT trace_id, timestamp_utc, rating, provider, model, question, answer, comment FROM user_feedback ORDER BY id ASC"
            ).fetchall()
        finally:
            conn.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for r in rows:
            item = {
                "trace_id": r["trace_id"],
                "timestamp_utc": r["timestamp_utc"],
                "label": "chosen_candidate" if r["rating"] > 0 else "rejected_candidate",
                "rating": int(r["rating"]),
                "provider": r["provider"],
                "model": r["model"],
                "prompt": r["question"] or "",
                "response": r["answer"] or "",
                "comment": r["comment"] or "",
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def get_telemetry_summary(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Toplam istek, hata oranı, ortalama/P95 gecikme, cache hit ve feedback istatistiklerini hesaplar."""
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            events = conn.execute(
                "SELECT status, cache_hit, total_latency_ms, ttft_ms, provider FROM telemetry_events"
            ).fetchall()
            fb = conn.execute("SELECT rating FROM user_feedback").fetchall()
        finally:
            conn.close()

    total = len(events)
    errors = sum(1 for e in events if e["status"] != "ok")
    cache_hits = sum(1 for e in events if e["cache_hit"])
    latencies = sorted(float(e["total_latency_ms"]) for e in events if e["total_latency_ms"] is not None)
    ttfts = [float(e["ttft_ms"]) for e in events if e["ttft_ms"] is not None]

    avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, int(len(latencies) * 0.95)) if latencies else 0
    p95_lat = round(latencies[p95_idx], 2) if latencies else 0.0
    avg_ttft = round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0

    pos_fb = sum(1 for r in fb if r["rating"] > 0)
    neg_fb = sum(1 for r in fb if r["rating"] < 0)

    providers: Dict[str, int] = {}
    for e in events:
        p = e["provider"] or "unknown"
        providers[p] = providers.get(p, 0) + 1

    return {
        "total_requests": total,
        "error_requests": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / total, 4) if total else 0.0,
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": p95_lat,
        "avg_ttft_ms": avg_ttft,
        "feedback_positive": pos_fb,
        "feedback_negative": neg_fb,
        "by_provider": providers,
    }


def render_prometheus_metrics(db_path: Optional[Path] = None) -> str:
    """Prometheus scrape uyumlu text/plain metrik çıktısı üretir (`/metrics` ucu için)."""
    s = get_telemetry_summary(db_path=db_path)
    lines: List[str] = [
        "# HELP bist_llm_requests_total Toplam işlenen LLM/API istek sayısı",
        "# TYPE bist_llm_requests_total counter",
        f"bist_llm_requests_total {s['total_requests']}",
        "# HELP bist_llm_errors_total Hata ile sonuçlanan istek sayısı",
        "# TYPE bist_llm_errors_total counter",
        f"bist_llm_errors_total {s['error_requests']}",
        "# HELP bist_llm_cache_hits_total Önbellekten yanıtlanan istek sayısı",
        "# TYPE bist_llm_cache_hits_total counter",
        f"bist_llm_cache_hits_total {s['cache_hits']}",
        "# HELP bist_llm_latency_ms_avg Ortalama yanıt gecikmesi (ms)",
        "# TYPE bist_llm_latency_ms_avg gauge",
        f"bist_llm_latency_ms_avg {s['avg_latency_ms']}",
        "# HELP bist_llm_latency_ms_p95 P95 yanıt gecikmesi (ms)",
        "# TYPE bist_llm_latency_ms_p95 gauge",
        f"bist_llm_latency_ms_p95 {s['p95_latency_ms']}",
        "# HELP bist_llm_ttft_ms_avg Ortalama ilk token süresi (ms)",
        "# TYPE bist_llm_ttft_ms_avg gauge",
        f"bist_llm_ttft_ms_avg {s['avg_ttft_ms']}",
        "# HELP bist_llm_feedback_positive_total Pozitif kullanıcı geri bildirimi sayısı",
        "# TYPE bist_llm_feedback_positive_total counter",
        f"bist_llm_feedback_positive_total {s['feedback_positive']}",
        "# HELP bist_llm_feedback_negative_total Negatif kullanıcı geri bildirimi sayısı",
        "# TYPE bist_llm_feedback_negative_total counter",
        f"bist_llm_feedback_negative_total {s['feedback_negative']}",
    ]
    for prov, cnt in sorted(s["by_provider"].items()):
        safe_prov = str(prov).replace('"', "")
        lines.append(f'bist_llm_requests_by_provider_total{{provider="{safe_prov}"}} {cnt}')
    return "\n".join(lines) + "\n"
