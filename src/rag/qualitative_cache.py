"""24 Saatlik Hisse-Bazlı Niteliksel Analist Özeti Önbelleği (Zero-Wakeup FinOps Cache).

Mimari Prensip:
- Canlı fiyat, RSI, F/K, PD/DD, 2026 KAP rakamları ve TMS 29 stratejik kararı
  HER ZAMAN anlık canlı hesaplanır (asla bayatlamaz).
- Yalnızca gün içinde değişmeyen "iş modeli / rekabet avantajı / sektörel niteliksel
  yönetici özeti" hisse kodu + resmi KAP dönemi (`ASELS:2026-9A`) anahtarıyla
  24 saatliğine önbelleklenir.
- Aynı gün gelen "ASELS yorumla", "Aselsan alınır mı?", "ASELS nasıl?" gibi tüm
  farklı ifadeler aynı hisse anahtarından isabet alır -> Modal GPU uyanmaz ($0 maliyet),
  yanıt ~0.3 sn içinde %100 canlı rakamlarla döner.
- İsteğe bağlı olarak `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN` tanımlıysa
  otomatik ortak bulut Redis (REST) katmanı da senkron kullanılır; yoksa sıfır
  bağımlılıkla SQLite WAL (`user_data/bist_platform.db`) üzerinde çalışır.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from src.user_storage import USER_DATA_DIR

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.RLock()
DEFAULT_QUAL_CACHE_TTL_SECONDS = int(os.getenv("MG_LLM_QUAL_CACHE_TTL", "86400"))  # 24 saat
DEFAULT_QUAL_DB_PATH = USER_DATA_DIR / "bist_platform.db"


def _get_secret_or_env(key: str) -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def _get_upstash_creds() -> tuple[str, str]:
    url = _get_secret_or_env("UPSTASH_REDIS_REST_URL").rstrip("/")
    tok = _get_secret_or_env("UPSTASH_REDIS_REST_TOKEN")
    return url, tok


def _build_cache_key(ticker: str, period_key: str = "") -> str:
    sym = (ticker or "").upper().replace(".IS", "").strip()
    per = (period_key or "latest").strip()
    return f"qual_intro:{sym}:{per}"


def _get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else DEFAULT_QUAL_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS qualitative_intro_cache (
            cache_key TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            period_key TEXT NOT NULL,
            intro_text TEXT NOT NULL,
            think_text TEXT DEFAULT '',
            provider TEXT DEFAULT 'mg_llm',
            model TEXT DEFAULT '',
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_qual_cache_exp ON qualitative_intro_cache(expires_at);")
    conn.commit()
    return conn


def _upstash_get(cache_key: str) -> Optional[Dict[str, Any]]:
    url, tok = _get_upstash_creds()
    if not (url and tok):
        return None
    try:
        resp = requests.get(
            f"{url}/get/{cache_key}",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=1.2,
        )
        if resp.status_code == 200:
            raw = resp.json().get("result")
            if raw:
                return json.loads(raw)
    except Exception as exc:
        logger.debug("[QualCache] Upstash Redis GET atlandı: %s", exc)
    return None


def _upstash_set(cache_key: str, payload: Dict[str, Any], ttl_seconds: int) -> None:
    url, tok = _get_upstash_creds()
    if not (url and tok):
        return
    try:
        requests.post(
            f"{url}/set/{cache_key}",
            params={"EX": max(60, int(ttl_seconds))},
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=1.5,
        )
    except Exception as exc:
        logger.debug("[QualCache] Upstash Redis SET atlandı: %s", exc)


def get_cached_qualitative_intro(
    ticker: str,
    period_key: str = "",
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """
    Belirtilen hisse + KAP dönemi için geçerli (süresi dolmamış) niteliksel özeti döner.
    İsabet varsa Modal GPU uyandırılmadan doğrudan canlı tablo + stratejik kararla birleştirilir.
    """
    sym = (ticker or "").upper().replace(".IS", "").strip()
    if not sym:
        return None
    cache_key = _build_cache_key(sym, period_key)
    now = time.time()

    # 1. Yerel SQLite WAL (0.3 ms)
    with _CACHE_LOCK:
        conn = _get_conn(db_path)
        try:
            row = conn.execute(
                """
                SELECT ticker, period_key, intro_text, think_text, provider, model, created_at, expires_at
                FROM qualitative_intro_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row and float(row["expires_at"]) > now and (row["intro_text"] or "").strip():
                return {
                    "ticker": row["ticker"],
                    "period_key": row["period_key"],
                    "intro_text": row["intro_text"],
                    "think_text": row["think_text"] or "",
                    "provider": row["provider"] or "mg_llm",
                    "model": row["model"] or "",
                    "created_at": float(row["created_at"]),
                    "expires_at": float(row["expires_at"]),
                    "backend": "sqlite",
                }
        finally:
            conn.close()

    # 2. Opsiyonel paylaşımlı Upstash Redis (yalnızca kimlik bilgileri tanımlıysa)
    remote = _upstash_get(cache_key)
    if isinstance(remote, dict) and (remote.get("intro_text") or "").strip():
        exp = float(remote.get("expires_at", now + 3600))
        if exp > now:
            set_cached_qualitative_intro(
                ticker=sym,
                intro_text=str(remote["intro_text"]),
                think_text=str(remote.get("think_text") or ""),
                period_key=period_key,
                provider=str(remote.get("provider") or "mg_llm"),
                model=str(remote.get("model") or ""),
                ttl_seconds=max(60, int(exp - now)),
                db_path=db_path,
                sync_remote=False,
            )
            remote["backend"] = "upstash_redis"
            return remote

    return None


def set_cached_qualitative_intro(
    ticker: str,
    intro_text: str,
    think_text: str = "",
    period_key: str = "",
    provider: str = "mg_llm",
    model: str = "",
    ttl_seconds: Optional[int] = None,
    db_path: Optional[Path] = None,
    sync_remote: bool = True,
) -> bool:
    """Doğrulanmış, halüsinasyonsuz niteliksel özeti 24 saatlik (varsayılan) TTL ile önbelleğe yazar."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    clean_intro = (intro_text or "").strip()
    if not sym or len(clean_intro) < 60:
        return False

    ttl = DEFAULT_QUAL_CACHE_TTL_SECONDS if ttl_seconds is None else max(60, int(ttl_seconds))
    now = time.time()
    exp = now + ttl
    cache_key = _build_cache_key(sym, period_key)
    clean_think = (think_text or "").strip()

    with _CACHE_LOCK:
        conn = _get_conn(db_path)
        try:
            conn.execute(
                """
                INSERT INTO qualitative_intro_cache
                    (cache_key, ticker, period_key, intro_text, think_text, provider, model, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    intro_text = excluded.intro_text,
                    think_text = excluded.think_text,
                    provider = excluded.provider,
                    model = excluded.model,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, sym, period_key or "latest", clean_intro, clean_think, provider, model, now, exp),
            )
            conn.commit()
        finally:
            conn.close()

    if sync_remote:
        _upstash_set(
            cache_key,
            {
                "ticker": sym,
                "period_key": period_key or "latest",
                "intro_text": clean_intro,
                "think_text": clean_think,
                "provider": provider,
                "model": model,
                "created_at": now,
                "expires_at": exp,
            },
            ttl_seconds=ttl,
        )
    return True


def get_qualitative_cache_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """LLMOps Sağlık Matrisi için aktif/süresi dolmuş kayıt sayısı ve aktif arka uç bilgisini döner."""
    now = time.time()
    with _CACHE_LOCK:
        conn = _get_conn(db_path)
        try:
            active_cnt = conn.execute(
                "SELECT COUNT(*) FROM qualitative_intro_cache WHERE expires_at > ?",
                (now,),
            ).fetchone()[0]
            expired_cnt = conn.execute(
                "SELECT COUNT(*) FROM qualitative_intro_cache WHERE expires_at <= ?",
                (now,),
            ).fetchone()[0]
        finally:
            conn.close()

    u_url, u_tok = _get_upstash_creds()
    backend = "SQLite WAL + Upstash Redis" if (u_url and u_tok) else "SQLite WAL (24s TTL)"
    return {
        "active_entries": int(active_cnt),
        "expired_entries": int(expired_cnt),
        "backend": backend,
        "ttl_hours": round(DEFAULT_QUAL_CACHE_TTL_SECONDS / 3600.0, 1),
    }


def clear_qualitative_cache(db_path: Optional[Path] = None) -> int:
    """Önbellekteki tüm niteliksel özetleri temizler (Admin aracı)."""
    with _CACHE_LOCK:
        conn = _get_conn(db_path)
        try:
            cur = conn.execute("DELETE FROM qualitative_intro_cache")
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()
