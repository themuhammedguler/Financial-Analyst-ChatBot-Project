"""Kullanıcı Kalıcı Veri Saklama Modülü (Multi-Tenant WAL SQLite / PostgreSQL).

Özellikler:
- Her kullanıcının İzleme Listesi (Watchlist), Analist Not Defteri (Notes) ve Model Tercihleri
  `user_id` (tarayıcı/oturum kimliği) bazında birbirinden tamamen izole olarak saklanır.
- Varsayılan olarak `user_data/bist_platform.db` üzerinde ACID uyumlu **SQLite WAL-mode** kullanır;
  eşzamanlı yazmalarda (`threading.RLock` + `busy_timeout=5000`) Race Condition ve JSON bozulması olmaz.
- Ortam değişkeninde `DATABASE_URL` (`postgresql://...` veya `postgres://...`) tanımlıysa ve
  `psycopg` / `psycopg2` sürücüsü kuruluysa otomatik olarak PostgreSQL / Supabase'e bağlanır.
- Eski JSON dosyaları (`watchlist.json`, `saved_notes.json`) ile geriye dönük tam uyumludur.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.config import ROOT_DIR

logger = logging.getLogger(__name__)

USER_DATA_DIR = ROOT_DIR / "user_data"
WATCHLIST_FILE = USER_DATA_DIR / "watchlist.json"
NOTES_FILE = USER_DATA_DIR / "saved_notes.json"
CLIENT_PREFS_FILE = USER_DATA_DIR / "client_model_prefs.json"

DEFAULT_WATCHLIST: List[str] = ["THYAO", "ASELS", "TUPRS", "EREGL", "BIMAS"]

BROWSER_MODEL_COOKIE = "bist_user_llm_prefs"

DEFAULT_MODEL_SETTINGS: Dict[str, str] = {
    "provider": "gemini",
    "gemini_model": "gemini-3.1-flash-lite",
    "ollama_url": "http://localhost:11434/v1",
    "ollama_model": "qwen2.5:7b",
    "colab_url": "",
    "colab_model": "bist-financial-llm",
    "wada_palette": "wada_294",
}

_STORAGE_LOCK = threading.RLock()


def _ensure_dir() -> None:
    """Veri dizininin varlığını doğrular, yoksa oluşturur."""
    try:
        USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        logger.error("User data dizini oluşturulamadı: %s", e)


def _get_sqlite_path() -> Path:
    """Aktif USER_DATA_DIR altında SQLite WAL veritabanı yolunu döner."""
    _ensure_dir()
    return USER_DATA_DIR / "bist_platform.db"


def _atomic_write_json(path: Path, payload: Any) -> None:
    """JSON dosyasını merkezi `atomic_write_json` ile güvenli yazar."""
    from src.core.utils import atomic_write_json

    try:
        atomic_write_json(path, payload)
    except Exception as e:
        logger.debug("Legacy JSON yansıması yazılamadı (%s): %s", path, e)


def _get_pg_connection() -> Any:
    """DATABASE_URL PostgreSQL tanımlıysa opsiyonel Postgres bağlantısı açar."""
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if not db_url or not db_url.startswith(("postgres://", "postgresql://")):
        return None
    for driver_name in ("psycopg", "psycopg2"):
        try:
            drv = __import__(driver_name)
            conn = drv.connect(db_url)
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_watchlists (
                    user_id TEXT PRIMARY KEY,
                    tickers_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_notes (
                    user_id TEXT NOT NULL,
                    note_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, note_id)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_model_prefs (
                    user_id TEXT PRIMARY KEY,
                    prefs_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
            cur.close()
            return conn
        except Exception:
            continue
    return None


def _get_sqlite_conn() -> sqlite3.Connection:
    """WAL-mode etkinleştirilmiş, ACID uyumlu SQLite bağlantısı açar."""
    db_path = _get_sqlite_path()
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_watchlists (
            user_id TEXT PRIMARY KEY,
            tickers_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_notes (
            user_id TEXT NOT NULL,
            note_id TEXT NOT NULL,
            ticker TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            sort_order INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, note_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_model_prefs (
            user_id TEXT PRIMARY KEY,
            prefs_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _get_client_fingerprint() -> str:
    """
    O anki kullanıcının tarayıcı ve ağ bilgilerine (IP + User-Agent + Dil)
    dayalı benzersiz bir SHA-256 parmak izi üretir.
    Böylece her kullanıcının verisi yalnızca kendi oturumunda izole saklanır.
    """
    try:
        import streamlit as st

        if "bist_tenant_id" in st.session_state and st.session_state.bist_tenant_id:
            return str(st.session_state.bist_tenant_id)
        ip = getattr(st.context, "ip_address", None)
        headers = getattr(st.context, "headers", {}) or {}
        if not ip and not headers:
            return "default_local_client"
        ip = ip or "local_ip"
        ua = headers.get("User-Agent", headers.get("user-agent", "unknown_ua"))
        lang = headers.get("Accept-Language", headers.get("accept-language", "tr"))
        sec_ch = headers.get("Sec-Ch-Ua", headers.get("sec-ch-ua", ""))
        raw = f"{ip}|{ua}|{lang}|{sec_ch}"
        fp = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        st.session_state.bist_tenant_id = fp
        return fp
    except Exception:
        return "default_local_client"


def _resolve_user_id(user_id: Optional[str]) -> str:
    if user_id and str(user_id).strip():
        return str(user_id).strip()[:64]
    return _get_client_fingerprint()


def _clean_tickers(watchlist: List[str]) -> List[str]:
    cleaned: List[str] = []
    for item in watchlist:
        sym = str(item).upper().replace(".IS", "").strip()
        if sym and sym not in cleaned:
            cleaned.append(sym)
    return cleaned


def load_watchlist(user_id: Optional[str] = None) -> List[str]:
    """
    Kullanıcıya özel kalıcı izleme listesini veritabanından okur.
    Kayıt yoksa (eski JSON varsa onu içeri aktararak) varsayılan listeyi oluşturur.
    """
    uid = _resolve_user_id(user_id)
    with _STORAGE_LOCK:
        pg = _get_pg_connection()
        if pg is not None:
            try:
                cur = pg.cursor()
                cur.execute("SELECT tickers_json FROM user_watchlists WHERE user_id = %s", (uid,))
                row = cur.fetchone()
                cur.close()
                if row:
                    parsed = json.loads(row[0])
                    cleaned = _clean_tickers(parsed) if isinstance(parsed, list) else []
                    if cleaned:
                        return cleaned
            except Exception as e:
                logger.warning("PostgreSQL watchlist okuma uyarısı: %s", e)
            finally:
                pg.close()

        conn = _get_sqlite_conn()
        try:
            row = conn.execute(
                "SELECT tickers_json FROM user_watchlists WHERE user_id = ?", (uid,)
            ).fetchone()
            if row is not None:
                parsed = json.loads(row["tickers_json"])
                cleaned = _clean_tickers(parsed) if isinstance(parsed, list) else []
                if cleaned:
                    return cleaned
        except Exception as e:
            logger.warning("SQLite watchlist okuma uyarısı: %s", e)
        finally:
            conn.close()

        # Tek seferlik legacy JSON migrasyonu (sadece default kullanıcı ve dosya varsa)
        if uid == "default_local_client" and WATCHLIST_FILE.exists():
            try:
                with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    cleaned = _clean_tickers(data)
                    if cleaned:
                        save_watchlist(cleaned, user_id=uid)
                        return cleaned
            except Exception:
                pass

        save_watchlist(list(DEFAULT_WATCHLIST), user_id=uid)
        return list(DEFAULT_WATCHLIST)


def save_watchlist(watchlist: List[str], user_id: Optional[str] = None) -> bool:
    """Kullanıcıya özel izleme listesini atomik olarak veritabanına yazar."""
    uid = _resolve_user_id(user_id)
    cleaned = _clean_tickers(watchlist)
    now_iso = datetime.now().isoformat()
    payload_str = json.dumps(cleaned, ensure_ascii=False)

    with _STORAGE_LOCK:
        try:
            pg = _get_pg_connection()
            if pg is not None:
                try:
                    cur = pg.cursor()
                    cur.execute(
                        """
                        INSERT INTO user_watchlists (user_id, tickers_json, updated_at)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (user_id) DO UPDATE
                        SET tickers_json = EXCLUDED.tickers_json, updated_at = EXCLUDED.updated_at
                        """,
                        (uid, payload_str, now_iso),
                    )
                    pg.commit()
                    cur.close()
                finally:
                    pg.close()

            conn = _get_sqlite_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO user_watchlists (user_id, tickers_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        tickers_json = excluded.tickers_json,
                        updated_at = excluded.updated_at
                    """,
                    (uid, payload_str, now_iso),
                )
                conn.commit()
            finally:
                conn.close()

            # Geriye dönük uyumluluk için default yerel kullanıcının atomik JSON yansımasını güncelle
            if uid == "default_local_client":
                _atomic_write_json(WATCHLIST_FILE, cleaned)
            return True
        except Exception as e:
            logger.error("Watchlist kaydedilemedi: %s", e)
            return False


def add_to_watchlist(ticker: str, user_id: Optional[str] = None) -> List[str]:
    """İzleme listesine yeni hisse ekler ve kalıcı depoya yazar."""
    sym = ticker.upper().replace(".IS", "").strip()
    if not sym:
        return load_watchlist(user_id=user_id)

    with _STORAGE_LOCK:
        current = load_watchlist(user_id=user_id)
        if sym not in current:
            current.append(sym)
            save_watchlist(current, user_id=user_id)
        return current


def remove_from_watchlist(ticker: str, user_id: Optional[str] = None) -> List[str]:
    """İzleme listesinden hisse çıkarır ve kalıcı depoyu günceller."""
    sym = ticker.upper().replace(".IS", "").strip()
    with _STORAGE_LOCK:
        current = load_watchlist(user_id=user_id)
        if sym in current:
            current.remove(sym)
            save_watchlist(current, user_id=user_id)
        return current


def load_saved_notes(user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Kullanıcıya özel kayıtlı analist notlarını veritabanından okur."""
    uid = _resolve_user_id(user_id)
    with _STORAGE_LOCK:
        pg = _get_pg_connection()
        if pg is not None:
            try:
                cur = pg.cursor()
                cur.execute(
                    """
                    SELECT note_id, ticker, title, content, created_at, tags_json
                    FROM user_notes WHERE user_id = %s ORDER BY sort_order ASC
                    """,
                    (uid,),
                )
                rows = cur.fetchall()
                cur.close()
                if rows:
                    return [
                        {
                            "id": r[0],
                            "ticker": r[1],
                            "title": r[2],
                            "content": r[3],
                            "created_at": r[4],
                            "tags": json.loads(r[5]) if r[5] else [],
                        }
                        for r in rows
                    ]
            except Exception as e:
                logger.warning("PostgreSQL not okuma uyarısı: %s", e)
            finally:
                pg.close()

        conn = _get_sqlite_conn()
        try:
            rows = conn.execute(
                """
                SELECT note_id, ticker, title, content, created_at, tags_json
                FROM user_notes WHERE user_id = ? ORDER BY sort_order ASC
                """,
                (uid,),
            ).fetchall()
            if rows:
                return [
                    {
                        "id": r["note_id"],
                        "ticker": r["ticker"],
                        "title": r["title"],
                        "content": r["content"],
                        "created_at": r["created_at"],
                        "tags": json.loads(r["tags_json"]) if r["tags_json"] else [],
                    }
                    for r in rows
                ]
        except Exception as e:
            logger.warning("SQLite not okuma uyarısı: %s", e)
        finally:
            conn.close()

        # Legacy JSON varsa tek seferlik içeri aktar
        if uid == "default_local_client" and NOTES_FILE.exists():
            try:
                with open(NOTES_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    save_saved_notes(data, user_id=uid)
                    return data
            except Exception:
                pass

        return []


def save_saved_notes(notes: List[Dict[str, Any]], user_id: Optional[str] = None) -> bool:
    """Kullanıcıya özel analist notlarını atomik transaction ile veritabanına yazar."""
    uid = _resolve_user_id(user_id)
    with _STORAGE_LOCK:
        try:
            pg = _get_pg_connection()
            if pg is not None:
                try:
                    cur = pg.cursor()
                    cur.execute("DELETE FROM user_notes WHERE user_id = %s", (uid,))
                    for idx, n in enumerate(notes):
                        cur.execute(
                            """
                            INSERT INTO user_notes (user_id, note_id, ticker, title, content, created_at, tags_json, sort_order)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                uid,
                                str(n.get("id") or uuid.uuid4().hex[:8]),
                                str(n.get("ticker") or "GENEL"),
                                str(n.get("title") or ""),
                                str(n.get("content") or ""),
                                str(n.get("created_at") or ""),
                                json.dumps(n.get("tags") or [], ensure_ascii=False),
                                idx,
                            ),
                        )
                    pg.commit()
                    cur.close()
                finally:
                    pg.close()

            conn = _get_sqlite_conn()
            try:
                conn.execute("DELETE FROM user_notes WHERE user_id = ?", (uid,))
                for idx, n in enumerate(notes):
                    conn.execute(
                        """
                        INSERT INTO user_notes (user_id, note_id, ticker, title, content, created_at, tags_json, sort_order)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            uid,
                            str(n.get("id") or uuid.uuid4().hex[:8]),
                            str(n.get("ticker") or "GENEL"),
                            str(n.get("title") or ""),
                            str(n.get("content") or ""),
                            str(n.get("created_at") or ""),
                            json.dumps(n.get("tags") or [], ensure_ascii=False),
                            idx,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

            if uid == "default_local_client":
                _atomic_write_json(NOTES_FILE, notes)
            return True
        except Exception as e:
            logger.error("Notlar kaydedilemedi: %s", e)
            return False


def add_saved_note(
    ticker: str,
    title: str,
    content: str,
    tags: Optional[List[str]] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Yeni analist notu ekler, tarihlendirir ve kullanıcının izole deposuna kaydeder."""
    clean_sym = ticker.upper().replace(".IS", "").strip() if ticker else "GENEL"
    note_id = uuid.uuid4().hex[:8]
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")

    note_entry = {
        "id": note_id,
        "ticker": clean_sym,
        "title": title.strip() or f"{clean_sym} Analiz Özeti",
        "content": content.strip(),
        "created_at": now_str,
        "tags": tags or [clean_sym, "KAP/Bilanço"],
    }

    with _STORAGE_LOCK:
        current_notes = load_saved_notes(user_id=user_id)
        current_notes.insert(0, note_entry)
        save_saved_notes(current_notes, user_id=user_id)
    return note_entry


def delete_saved_note(note_id: str, user_id: Optional[str] = None) -> bool:
    """Belirtilen ID'ye sahip notu kullanıcının kendi deposundan siler."""
    with _STORAGE_LOCK:
        current_notes = load_saved_notes(user_id=user_id)
        filtered = [n for n in current_notes if n.get("id") != note_id]
        if len(filtered) != len(current_notes):
            save_saved_notes(filtered, user_id=user_id)
            return True
        return False


def load_model_settings() -> Dict[str, str]:
    """
    Sadece o anki kullanıcının kendi tarayıcısındaki (cookie / parmak izi / DB)
    model ve URL tercihlerini okur. Sunucu üzerindeki diğer kullanıcılarla paylaşılmaz.
    """
    _ensure_dir()
    settings = dict(DEFAULT_MODEL_SETTINGS)
    try:
        import streamlit as st
        from urllib.parse import unquote

        if "user_browser_llm_prefs" in st.session_state and isinstance(st.session_state.user_browser_llm_prefs, dict):
            for k, v in st.session_state.user_browser_llm_prefs.items():
                if k in settings and isinstance(v, str):
                    settings[k] = v.strip()
            return settings

        fp = _get_client_fingerprint()
        with _STORAGE_LOCK:
            conn = _get_sqlite_conn()
            try:
                row = conn.execute(
                    "SELECT prefs_json FROM user_model_prefs WHERE user_id = ?", (fp,)
                ).fetchone()
                if row is not None:
                    client_data = json.loads(row["prefs_json"])
                    if isinstance(client_data, dict):
                        for k, v in client_data.items():
                            if k in settings and isinstance(v, str) and v.strip():
                                settings[k] = v.strip()
            finally:
                conn.close()

        cookies = getattr(st.context, "cookies", None)
        if cookies and BROWSER_MODEL_COOKIE in cookies:
            raw_val = unquote(cookies[BROWSER_MODEL_COOKIE])
            data = json.loads(raw_val)
            if isinstance(data, dict):
                for k, v in data.items():
                    if k in settings and isinstance(v, str) and v.strip():
                        settings[k] = v.strip()

        st.session_state.user_browser_llm_prefs = dict(settings)
    except Exception as e:
        logger.debug("Kullanıcı model tercihi okunamadı: %s", e)

    return settings


def save_model_settings(updates: Dict[str, str]) -> Dict[str, str]:
    """Model sağlayıcı ve URL seçimlerini yalnızca o kullanıcının izole deposuna ve çerezine kaydeder."""
    _ensure_dir()
    current = load_model_settings()
    for k, v in updates.items():
        if k in current and isinstance(v, str):
            val = v.strip()
            if k == "colab_url" and not val and current.get("colab_url"):
                pass
            else:
                current[k] = val

    try:
        import streamlit as st
        import streamlit.components.v1 as components

        st.session_state.user_browser_llm_prefs = dict(current)
        fp = _get_client_fingerprint()
        now_iso = datetime.now().isoformat()
        with _STORAGE_LOCK:
            conn = _get_sqlite_conn()
            try:
                conn.execute(
                    """
                    INSERT INTO user_model_prefs (user_id, prefs_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        prefs_json = excluded.prefs_json,
                        updated_at = excluded.updated_at
                    """,
                    (fp, json.dumps(current, ensure_ascii=False), now_iso),
                )
                conn.commit()
            finally:
                conn.close()

        prefs_json = json.dumps(current, ensure_ascii=False)
        components.html(
            f"""<script>
            (function() {{
                var cookieName = "{BROWSER_MODEL_COOKIE}";
                var prefs = {prefs_json};
                function writeCookie(obj) {{
                    var encoded = encodeURIComponent(JSON.stringify(obj));
                    var cookieStr = cookieName + "=" + encoded + "; path=/; max-age=31536000; SameSite=Lax";
                    try {{ window.parent.document.cookie = cookieStr; }} catch(e) {{}}
                    try {{ document.cookie = cookieStr; }} catch(e) {{}}
                }}
                writeCookie(prefs);
            }})();
            </script>""",
            height=1,
            width=1,
        )
    except Exception as e:
        logger.debug("Kullanıcı model tercihi yazılamadı: %s", e)

    return current


DEFAULT_UNIFIED_PORTFOLIO: List[Dict[str, Any]] = [
    {"symbol": "THYAO", "asset_type": "BIST", "weight": 25.0},
    {"symbol": "ASELS", "asset_type": "BIST", "weight": 25.0},
    {"symbol": "AFA", "asset_type": "TEFAS", "weight": 25.0},
    {"symbol": "PPN", "asset_type": "TEFAS", "weight": 25.0},
]


def load_user_portfolio(user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Kullanıcının kayıtlı birleşik BIST + TEFAS portföyünü SQLite WAL deposundan okur."""
    uid = (user_id or "default").strip() or "default"
    with _STORAGE_LOCK:
        try:
            conn = _get_sqlite_conn()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_portfolios (
                        user_id TEXT PRIMARY KEY,
                        holdings_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                row = conn.execute(
                    "SELECT holdings_json FROM user_portfolios WHERE user_id = ?",
                    (uid,),
                ).fetchone()
                if row and row[0]:
                    data = json.loads(row[0])
                    if isinstance(data, list) and data:
                        return data
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Kullanıcı portföyü okunamadı: %s", exc)
    return [dict(x) for x in DEFAULT_UNIFIED_PORTFOLIO]


def save_user_portfolio(holdings: List[Dict[str, Any]], user_id: Optional[str] = None) -> bool:
    """Kullanıcının birleşik BIST + TEFAS portföyünü atomik olarak kaydeder."""
    uid = (user_id or "default").strip() or "default"
    now_iso = datetime.now().isoformat()
    with _STORAGE_LOCK:
        try:
            conn = _get_sqlite_conn()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_portfolios (
                        user_id TEXT PRIMARY KEY,
                        holdings_json TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO user_portfolios (user_id, holdings_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(user_id) DO UPDATE SET
                        holdings_json = excluded.holdings_json,
                        updated_at = excluded.updated_at
                    """,
                    (uid, json.dumps(holdings, ensure_ascii=False), now_iso),
                )
                conn.commit()
                return True
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Kullanıcı portföyü kaydedilemedi: %s", exc)
            return False


def is_persistent_cloud_db_active() -> bool:
    """Harici kalıcı veritabanı (DATABASE_URL PostgreSQL) yapılandırılmış mı?"""
    db_url = os.environ.get("DATABASE_URL", "").strip()
    return bool(db_url and db_url.startswith(("postgres://", "postgresql://")))


def export_user_workspace_backup(user_id: Optional[str] = None) -> str:
    """İzleme listesi, analist notları, portföy ve alarm kurallarını tek JSON yedek olarak döner."""
    from src.services.alerts.alert_engine import load_alert_rules

    payload = {
        "schema_version": 1,
        "exported_at": datetime.now().isoformat(),
        "watchlist": load_watchlist(user_id=user_id),
        "notes": load_saved_notes(user_id=user_id),
        "portfolio": load_user_portfolio(user_id=user_id),
        "alert_rules": [r.to_dict() for r in load_alert_rules()],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def import_user_workspace_backup(raw_json: str, user_id: Optional[str] = None) -> Dict[str, int]:
    """Dışa aktarılmış JSON yedeğinden izleme listesi, notlar, portföy ve alarm kurallarını geri yükler."""
    from src.services.alerts.alert_engine import AlertRule, save_alert_rules

    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Geçersiz yedek JSON formatı.")

    restored = {"watchlist": 0, "notes": 0, "portfolio": 0, "alert_rules": 0}

    wl = data.get("watchlist")
    if isinstance(wl, list):
        for tk in wl:
            if isinstance(tk, str) and tk.strip():
                add_to_watchlist(tk.strip().upper(), user_id=user_id)
                restored["watchlist"] += 1

    notes = data.get("notes")
    if isinstance(notes, list):
        for n in notes:
            if isinstance(n, dict) and n.get("title") and n.get("content"):
                add_saved_note(
                    ticker=str(n.get("ticker", "BIST")),
                    title=str(n["title"]),
                    content=str(n["content"]),
                    user_id=user_id,
                )
                restored["notes"] += 1

    pf = data.get("portfolio")
    if isinstance(pf, list) and pf:
        save_user_portfolio(pf, user_id=user_id)
        restored["portfolio"] = len(pf)

    ar = data.get("alert_rules")
    if isinstance(ar, list) and ar:
        rules = [AlertRule.from_dict(x) for x in ar if isinstance(x, dict) and x.get("ticker")]
        if rules:
            save_alert_rules(rules)
            restored["alert_rules"] = len(rules)

    return restored
