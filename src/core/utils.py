"""Merkezi Ortak Yardımcılar (Single Source of Truth).

Daha önce birden fazla modülde kopyalanan şu yardımcıları tek güvenli kaynakta birleştirir:
- `normalize_tr`: Türkçe büyük/küçük harf ve boşluk normalizasyonu.
- `get_secret_or_env` / `has_secret_or_env`: Ortam değişkeni + opsiyonel Streamlit Secrets okuyucu.
- `atomic_write_json`: Yarım yazım / dosya bozulmasını önleyen atomik JSON yazıcı.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_TR_LOWER_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "ı",
        "Ş": "ş",
        "Ğ": "ğ",
        "Ü": "ü",
        "Ö": "ö",
        "Ç": "ç",
        "Â": "a",
        "â": "a",
        "Î": "i",
        "î": "i",
        "Û": "u",
        "û": "u",
    }
)


def normalize_tr(text: str) -> str:
    """Türkçe karakterleri tutarlı küçük harfe çevirip fazla boşlukları temizler."""
    s = (text or "").translate(_TR_LOWER_MAP).lower()
    s = s.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", s).strip()


def get_secret_or_env(key: str, default: str = "") -> str:
    """Önce ortam değişkenine, yoksa opsiyonel `st.secrets` deposuna bakar."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        sval = str(st.secrets.get(key, "")).strip()
        if sval:
            return sval
    except Exception:
        pass
    return default


def has_secret_or_env(key: str) -> bool:
    """Belirtilen anahtarın ortam değişkeninde veya Streamlit Secrets'ta tanımlı olup olmadığını döner."""
    return bool(get_secret_or_env(key))


def atomic_write_json(path: Path, data: Any, *, indent: int = 2) -> None:
    """JSON verisini aynı dizindeki geçici dosyaya yazıp atomik olarak hedefe taşır."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=indent)
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
