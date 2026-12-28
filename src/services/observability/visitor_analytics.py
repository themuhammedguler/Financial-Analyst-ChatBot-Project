"""Gizlilik Dostu Ziyaretçi Analitiği & Trafik Takibi (SQLite WAL + Opsiyonel Upstash Redis).

- Ham IP adresi asla saklanmaz; günlük UTC tuzuyla SHA-256 hash üretilir.
- Cihaz tipi (Mobil / Tablet / Masaüstü), işletim sistemi, tarayıcı, ülke/şehir (GFE/Cloudflare başlıkları
  veya önbellekli hafif IP konum çözümleyici) ve trafik kaynağı (Referrer / UTM) kaydedilir.
- Upstash Redis tanımlıysa Cloud Run konteyner yeniden başlatmalarında dahi istatistikler korunur.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from src.services.observability.telemetry import TELEMETRY_DB_PATH

_ANALYTICS_LOCK = threading.RLock()
_GEO_CACHE: Dict[str, Tuple[str, str]] = {}
_REDIS_KEY = "bist:analytics:visits"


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
        CREATE TABLE IF NOT EXISTS visitor_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            visitor_hash TEXT NOT NULL,
            route TEXT,
            device_type TEXT,
            os_name TEXT,
            browser_name TEXT,
            country TEXT,
            city TEXT,
            referrer TEXT,
            utm_source TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_vis_ts ON visitor_events(timestamp_utc);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_vis_hash ON visitor_events(visitor_hash);")
    conn.commit()
    return conn


def parse_user_agent(user_agent: str) -> Dict[str, str]:
    """User-Agent metninden cihaz tipi, işletim sistemi ve tarayıcıyı çıkarır."""
    ua = (user_agent or "").lower()

    if any(k in ua for k in ("ipad", "tablet", "kindle", "silk", "playbook")):
        device_type = "Tablet"
    elif any(k in ua for k in ("iphone", "ipod", "android", "mobile", "windows phone", "blackberry")):
        device_type = "Mobil"
    else:
        device_type = "Masaüstü"

    if "iphone" in ua or "ipad" in ua or "ipod" in ua or "cpu os" in ua:
        os_name = "iOS"
    elif "android" in ua:
        os_name = "Android"
    elif "windows" in ua:
        os_name = "Windows"
    elif "mac os" in ua or "macintosh" in ua:
        os_name = "macOS"
    elif "linux" in ua:
        os_name = "Linux"
    else:
        os_name = "Diğer"

    if "edg/" in ua or "edge/" in ua:
        browser_name = "Edge"
    elif "opr/" in ua or "opera" in ua:
        browser_name = "Opera"
    elif "chrome/" in ua or "crios/" in ua:
        browser_name = "Chrome"
    elif "firefox/" in ua or "fxios/" in ua:
        browser_name = "Firefox"
    elif "safari/" in ua:
        browser_name = "Safari"
    else:
        browser_name = "Diğer"

    return {
        "device_type": device_type,
        "os_name": os_name,
        "browser_name": browser_name,
    }


def normalize_referrer(referrer: str, utm_source: str = "") -> str:
    """Referrer URL veya UTM bilgisini temiz trafik kaynağı etiketine dönüştürür."""
    utm = (utm_source or "").strip()
    if utm:
        return utm[:48]
    raw = (referrer or "").strip()
    if not raw:
        return "Doğrudan"
    try:
        host = (urlparse(raw).netloc or raw).lower().replace("www.", "")
    except Exception:
        return "Doğrudan"
    if not host or "run.app" in host or "localhost" in host or "127.0.0.1" in host:
        return "Doğrudan"
    if "github." in host:
        return "GitHub"
    if "linkedin." in host or "lnkd.in" in host:
        return "LinkedIn"
    if "google." in host:
        return "Google"
    if "twitter." in host or "t.co" in host or host == "x.com":
        return "X (Twitter)"
    if "streamlit." in host:
        return "Streamlit Cloud"
    return host[:64]


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip())
        return not (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved or ip_obj.is_link_local)
    except Exception:
        return False


def resolve_geo(
    client_ip: str,
    headers: Optional[Dict[str, str]] = None,
    *,
    allow_geo_lookup: bool = True,
) -> Tuple[str, str]:
    """Cloud Run / GFE / Cloudflare başlıklarından veya önbellekli hafif IP servisinden (ülke, şehir) çözer."""
    hdr = {k.lower(): v for k, v in (headers or {}).items()}
    country = (
        hdr.get("x-appengine-country")
        or hdr.get("x-client-country")
        or hdr.get("cf-ipcountry")
        or ""
    ).strip()
    city = (hdr.get("x-appengine-city") or hdr.get("cf-ipcity") or "").strip()
    if country and country.upper() not in ("ZZ", "XX", "UNKNOWN"):
        return country.upper() if len(country) == 2 else country, city.title() if city else "Bilinmiyor"

    ip_clean = (client_ip or "").split(",")[0].strip()
    if not (allow_geo_lookup and ip_clean and _is_public_ip(ip_clean)):
        return "Bilinmiyor", "Bilinmiyor"

    if ip_clean in _GEO_CACHE:
        return _GEO_CACHE[ip_clean]

    try:
        resp = requests.get(f"https://ipwho.is/{ip_clean}", timeout=1.2)
        if resp.status_code == 200:
            data = resp.json()
            if data.get("success", True):
                c_out = str(data.get("country") or data.get("country_code") or "Bilinmiyor").strip()
                city_out = str(data.get("city") or "Bilinmiyor").strip()
                _GEO_CACHE[ip_clean] = (c_out or "Bilinmiyor", city_out or "Bilinmiyor")
                return _GEO_CACHE[ip_clean]
    except Exception:
        pass
    return "Bilinmiyor", "Bilinmiyor"


def _upstash_push_visit(event: Dict[str, Any]) -> None:
    url = os.environ.get("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
    tok = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if not (url and tok):
        return
    try:
        headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        payload = [
            ["LPUSH", _REDIS_KEY, json.dumps(event, ensure_ascii=False)],
            ["LTRIM", _REDIS_KEY, "0", "999"],
        ]
        requests.post(f"{url}/pipeline", headers=headers, json=payload, timeout=1.5)
    except Exception:
        pass


def _upstash_read_visits() -> Optional[List[Dict[str, Any]]]:
    url = os.environ.get("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
    tok = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if not (url and tok):
        return None
    try:
        headers = {"Authorization": f"Bearer {tok}"}
        resp = requests.get(f"{url}/lrange/{_REDIS_KEY}/0/999", headers=headers, timeout=2.0)
        if resp.status_code == 200:
            raw_list = resp.json().get("result") or []
            out: List[Dict[str, Any]] = []
            for item in raw_list:
                try:
                    out.append(json.loads(item))
                except Exception:
                    continue
            return out
    except Exception:
        pass
    return None


def record_visit(
    *,
    client_ip: str = "",
    user_agent: str = "",
    route: str = "quick",
    referrer: str = "",
    utm_source: str = "",
    headers: Optional[Dict[str, str]] = None,
    allow_geo_lookup: bool = True,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Tek bir ziyaret olayını gizlilik dostu hash ile kaydeder."""
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    day_salt = now.strftime("%Y-%m-%d")
    raw_id = f"{day_salt}|{(client_ip or 'anon').split(',')[0].strip()}|{user_agent[:120]}"
    visitor_hash = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]

    ua_info = parse_user_agent(user_agent)
    country, city = resolve_geo(client_ip, headers=headers, allow_geo_lookup=allow_geo_lookup)
    ref_clean = normalize_referrer(referrer, utm_source)
    route_clean = (route or "quick").strip()[:48]
    utm_clean = (utm_source or "").strip()[:48]

    event = {
        "timestamp_utc": now_iso,
        "visitor_hash": visitor_hash,
        "route": route_clean,
        "device_type": ua_info["device_type"],
        "os_name": ua_info["os_name"],
        "browser_name": ua_info["browser_name"],
        "country": country,
        "city": city,
        "referrer": ref_clean,
        "utm_source": utm_clean,
    }

    try:
        with _ANALYTICS_LOCK:
            conn = _get_conn(db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO visitor_events (
                        timestamp_utc, visitor_hash, route, device_type, os_name,
                        browser_name, country, city, referrer, utm_source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event["timestamp_utc"],
                        event["visitor_hash"],
                        event["route"],
                        event["device_type"],
                        event["os_name"],
                        event["browser_name"],
                        event["country"],
                        event["city"],
                        event["referrer"],
                        event["utm_source"],
                    ),
                )
                conn.commit()
            finally:
                conn.close()
    except Exception:
        pass

    if db_path is None:
        _upstash_push_visit(event)

    return event


def get_analytics_summary(days: int = 30, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Son N günün ziyaretçi analitiği özetini (cihaz, konum, kaynak, son ziyaretler) döner."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(days)))).isoformat()
    rows: List[Dict[str, Any]] = []

    redis_rows = _upstash_read_visits() if db_path is None else None
    if redis_rows:
        rows = [r for r in redis_rows if str(r.get("timestamp_utc", "")) >= cutoff]
    else:
        try:
            with _ANALYTICS_LOCK:
                conn = _get_conn(db_path)
                try:
                    cur = conn.execute(
                        """
                        SELECT timestamp_utc, visitor_hash, route, device_type, os_name,
                               browser_name, country, city, referrer, utm_source
                        FROM visitor_events
                        WHERE timestamp_utc >= ?
                        ORDER BY id DESC
                        LIMIT 2000
                        """,
                        (cutoff,),
                    )
                    rows = [dict(r) for r in cur.fetchall()]
                finally:
                    conn.close()
        except Exception:
            rows = []

    unique_visitors = len({r.get("visitor_hash") for r in rows if r.get("visitor_hash")})
    by_device = dict(Counter(r.get("device_type") or "Masaüstü" for r in rows).most_common())
    by_os = dict(Counter(r.get("os_name") or "Diğer" for r in rows).most_common())
    by_country = dict(Counter(r.get("country") or "Bilinmiyor" for r in rows).most_common(15))
    by_city = dict(Counter(r.get("city") or "Bilinmiyor" for r in rows).most_common(15))
    by_referrer = dict(Counter(r.get("referrer") or "Doğrudan" for r in rows).most_common(15))
    by_route = dict(Counter(r.get("route") or "quick" for r in rows).most_common(15))

    return {
        "window_days": days,
        "total_visits": len(rows),
        "unique_visitors": unique_visitors,
        "by_device": by_device,
        "by_os": by_os,
        "by_country": by_country,
        "by_city": by_city,
        "by_referrer": by_referrer,
        "by_route": by_route,
        "recent_visits": rows[:25],
    }
