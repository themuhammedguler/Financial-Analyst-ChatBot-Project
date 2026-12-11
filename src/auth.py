"""Hafif Dahili Kimlik Doğrulama (Auth) & Misafir Modu (Plan 10).

Özellikler:
- Standart Python `hashlib.pbkdf2_hmac("sha256", ..., 260_000)` + sabit zamanlı
  `hmac.compare_digest` parola doğrulama (sıfır ek C-bağımlılığı).
- Mevcut `user_data/bist_platform.db` (SQLite WAL) veya `DATABASE_URL` (PostgreSQL/Supabase)
  üzerinde `users` tablosu.
- **Brute-Force Koruması:** Aynı kullanıcı adında 5 başarısız denemede 60 sn geçici kilit.
- **Tek Tıkla Misafir Modu:** Yeni kullanıcı kayıt duvarına takılmaz; kayıt/giriş yapınca
  misafir oturumundaki izleme listesi, notlar ve birleşik portföy hesabına otomatik aktarılır.
- `ADMIN_USERNAME` ortam değişkeniyle eşleşen kullanıcı otomatik `admin` rolü alır.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.user_storage import USER_DATA_DIR

logger = logging.getLogger(__name__)

_AUTH_LOCK = threading.RLock()
_FAILED_ATTEMPTS: Dict[str, list[float]] = {}
_PBKDF2_ITERS = 260_000
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.\-]{3,32}$")


def _get_auth_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path is not None else (USER_DATA_DIR / "bist_platform.db")
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL,
            last_login_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    """PBKDF2-HMAC-SHA256 (260.000 tur) ile tuzlu parola özeti üretir."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERS)
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Sabit zamanlı (`hmac.compare_digest`) parola doğrulaması."""
    try:
        scheme, iters_s, salt_hex, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iters = int(iters_s)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), iters)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def _is_rate_limited(username_low: str, now_ts: Optional[float] = None) -> bool:
    now = float(now_ts if now_ts is not None else time.time())
    recent = [t for t in _FAILED_ATTEMPTS.get(username_low, []) if (now - t) < 60.0]
    _FAILED_ATTEMPTS[username_low] = recent
    return len(recent) >= 5


def _record_failed_attempt(username_low: str, now_ts: Optional[float] = None) -> None:
    now = float(now_ts if now_ts is not None else time.time())
    _FAILED_ATTEMPTS.setdefault(username_low, []).append(now)


def register_user(
    username: str,
    password: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Yeni kullanıcı hesabı oluşturur (`username`: 3-32 karakter, `password`: en az 6 karakter)."""
    uname = (username or "").strip()
    if not _USERNAME_RE.match(uname):
        return False, "Kullanıcı adı 3–32 karakter (harf, rakam, _, ., -) olmalıdır.", None
    if len(password or "") < 6:
        return False, "Parola en az 6 karakter olmalıdır.", None

    uname_low = uname.lower()
    admin_env = os.getenv("ADMIN_USERNAME", "").strip().lower()
    if not admin_env:
        try:
            import streamlit as st
            admin_env = str(st.secrets.get("ADMIN_USERNAME", "")).strip().lower()
        except Exception:
            admin_env = ""
    role = "admin" if (admin_env and uname_low == admin_env) else "user"
    uid = f"usr_{uuid.uuid4().hex[:12]}"
    now_iso = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(password)

    with _AUTH_LOCK:
        conn = _get_auth_conn(db_path)
        try:
            exists = conn.execute("SELECT 1 FROM users WHERE lower(username) = ?", (uname_low,)).fetchone()
            if exists:
                return False, "Bu kullanıcı adı zaten kayıtlı.", None
            conn.execute(
                """
                INSERT INTO users (user_id, username, password_hash, role, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uid, uname, pw_hash, role, now_iso, now_iso),
            )
            conn.commit()
        finally:
            conn.close()

    return True, "Hesap başarıyla oluşturuldu.", {
        "user_id": uid,
        "username": uname,
        "role": role,
        "is_guest": False,
    }


def authenticate_user(
    username: str,
    password: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Kullanıcı girişini doğrular; 5 hatalı denemede 60 saniye brute-force kilidi uygular."""
    uname_low = (username or "").strip().lower()
    if not uname_low or not password:
        return False, "Kullanıcı adı ve parola gereklidir.", None

    if _is_rate_limited(uname_low):
        return False, "Çok fazla hatalı giriş denemesi. Lütfen 60 saniye sonra tekrar deneyin.", None

    with _AUTH_LOCK:
        conn = _get_auth_conn(db_path)
        try:
            row = conn.execute(
                "SELECT user_id, username, password_hash, role FROM users WHERE lower(username) = ?",
                (uname_low,),
            ).fetchone()
            if not row or not verify_password(password, row["password_hash"]):
                _record_failed_attempt(uname_low)
                return False, "Kullanıcı adı veya parola hatalı.", None

            _FAILED_ATTEMPTS.pop(uname_low, None)
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (now_iso, row["user_id"]))
            conn.commit()
        finally:
            conn.close()

    return True, "Giriş başarılı.", {
        "user_id": row["user_id"],
        "username": row["username"],
        "role": row["role"],
        "is_guest": False,
    }


def create_guest_session() -> Dict[str, Any]:
    """Kayıt zorunluluğu olmadan tek tıkla misafir oturumu oluşturur."""
    return {
        "user_id": f"guest_{uuid.uuid4().hex[:10]}",
        "username": "Misafir",
        "role": "guest",
        "is_guest": True,
    }


def migrate_guest_data_to_user(
    guest_user_id: str,
    target_user_id: str,
    db_path: Optional[Path] = None,
) -> int:
    """
    Misafir oturumunda oluşturulan portföy, izleme listesi ve analist notlarını
    yeni giriş yapılan kullanıcı hesabına aktarır (mevcut hedef veri varsa ezmez).
    """
    if not guest_user_id or not target_user_id or guest_user_id == target_user_id:
        return 0
    migrated = 0
    with _AUTH_LOCK:
        conn = _get_auth_conn(db_path)
        try:
            for tbl in ("user_watchlists", "user_portfolios"):
                exists_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
                ).fetchone()
                if not exists_tbl:
                    continue
                target_has = conn.execute(f"SELECT 1 FROM {tbl} WHERE user_id = ?", (target_user_id,)).fetchone()
                if not target_has:
                    cur = conn.execute(f"UPDATE {tbl} SET user_id = ? WHERE user_id = ?", (target_user_id, guest_user_id))
                    migrated += cur.rowcount
            notes_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_notes'"
            ).fetchone()
            if notes_tbl:
                cur = conn.execute("UPDATE OR IGNORE user_notes SET user_id = ? WHERE user_id = ?", (target_user_id, guest_user_id))
                migrated += cur.rowcount
            conn.commit()
        finally:
            conn.close()
    return migrated
