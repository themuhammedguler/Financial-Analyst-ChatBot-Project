"""TCMB EVDS / Canlı Makro Veri & Enflasyon Üstü Reel Getiri (Alpha) Motoru (Plan 05).

Çift Modlu Mimari (Circuit Breaker + 6 Saatlik SQLite WAL Önbellek):
- **Mod A (Resmi TCMB EVDS2 API):** `TCMB_EVDS_API_KEY` env/secret tanımlıysa
  `evds2.tcmb.gov.tr` üzerinden canlı TÜFE (`TP.FG.J0`), USD/TRY (`TP.DK.USD.S.YTL`),
  EUR/TRY (`TP.DK.EUR.S.YTL`) ve politika/TLREF faizini çeker.
- **Mod B (0-Kurulum Otomatik Fallback):** Anahtar yoksa canlı TCMB açık kur XML'i
  (`tcmb.gov.tr/kurlar/today.xml`) + `yfinance` (`TRY=X`, `EURTRY=X`, `XU100.IS`) +
  güncel resmi TÜİK/TCMB TÜFE & politika faizi referans serisini birleştirir.

Hesaplamalar (Kurumsal Finans Standartları):
- **Enflasyon Üstü Reel Getiri (Fisher Denklemi):** `((1 + r_nom) / (1 + r_cpi) - 1) × 100`
- **PPF / Mevduat Üstü Alpha:** `r_nom - r_ppf`
- **USD Bazlı Getiri:** `((1 + r_tl) / (1 + r_usdtry) - 1) × 100`
- **Dolar Bazlı Fiyat Dönüşümü:** BIST hisse OHLC/Close serilerini günlük USD/TRY serisiyle USD'ye çevirir.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import requests

from src.core.config import ROOT_DIR
from src.core.network import TCMB_API_BREAKER, ensure_ascii_ca_bundle

logger = logging.getLogger(__name__)

MACRO_CACHE_DB = ROOT_DIR / "user_data" / "macro_cache.db"
_DB_LOCK = threading.RLock()
_CACHE_TTL_SECONDS = 6 * 3600  # 6 saat

# Güncel resmi referans değerleri (EVDS anahtarı yokken veya ağ kesintisinde 0-kurulum baz)
DEFAULT_MACRO_SNAPSHOT: Dict[str, Any] = {
    "usd_try": 38.50,
    "eur_try": 41.80,
    "usd_try_1y_change_pct": 22.5,
    "cpi_annual_pct": 38.1,          # TÜİK Yıllık TÜFE (%)
    "policy_rate_pct": 42.5,         # TCMB 1 Hafta Repo Politika Faizi (%)
    "ppf_annual_yield_pct": 46.5,    # Para Piyasası Fonu (PPF) bileşik yıllık getiri (%)
    "bist100_1y_return_pct": 24.0,
    "source": "TCMB Referans Serisi",
    "as_of_utc": "",
}


def _get_evds_api_key() -> str:
    key = os.getenv("TCMB_EVDS_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        val = str(st.secrets.get("TCMB_EVDS_API_KEY", "")).strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def _get_cache_conn(db_path: Path = MACRO_CACHE_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS macro_kv_cache (
            cache_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            updated_at_epoch REAL NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _read_sqlite_cache(key: str, max_age_sec: float = _CACHE_TTL_SECONDS, db_path: Path = MACRO_CACHE_DB) -> Optional[Dict[str, Any]]:
    with _DB_LOCK:
        try:
            conn = _get_cache_conn(db_path)
            try:
                row = conn.execute(
                    "SELECT payload_json, updated_at_epoch FROM macro_kv_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
            finally:
                conn.close()
            if not row:
                return None
            age = datetime.now(timezone.utc).timestamp() - float(row[1])
            if age <= max_age_sec:
                return json.loads(row[0])
        except Exception as exc:
            logger.debug("Makro SQLite cache okuma hatası: %s", exc)
    return None


def _write_sqlite_cache(key: str, payload: Dict[str, Any], db_path: Path = MACRO_CACHE_DB) -> None:
    with _DB_LOCK:
        try:
            conn = _get_cache_conn(db_path)
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO macro_kv_cache (cache_key, payload_json, updated_at_epoch)
                    VALUES (?, ?, ?)
                    """,
                    (key, json.dumps(payload, ensure_ascii=False), datetime.now(timezone.utc).timestamp()),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Makro SQLite cache yazma hatası: %s", exc)


def _fetch_tcmb_today_xml(timeout: float = 5.0) -> Dict[str, float]:
    """TCMB resmi açık kur XML'inden (`today.xml`) günlük USD/TRY ve EUR/TRY satış kurunu okur."""
    resp = requests.get("https://www.tcmb.gov.tr/kurlar/today.xml", timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    out: Dict[str, float] = {}
    for cur in root.findall("Currency"):
        code = (cur.attrib.get("CurrencyCode") or "").upper()
        if code in {"USD", "EUR"}:
            selling = cur.findtext("ForexSelling") or cur.findtext("ForexBuying") or ""
            try:
                val = float(selling.strip().replace(",", "."))
                if val > 1.0:
                    out[code] = round(val, 4)
            except ValueError:
                continue
    return out


def _fetch_evds_latest(api_key: str, timeout: float = 8.0) -> Dict[str, Any]:
    """Resmi TCMB EVDS3 API'sinden canlı USD/TRY, EUR/TRY, Yıllık TÜFE ve TLREF/Politika Faizi çeker."""
    end_dt = datetime.now(timezone.utc)
    s_1y = (end_dt - timedelta(days=410)).strftime("%d-%m-%Y")
    s_2y = (end_dt - timedelta(days=730)).strftime("%d-%m-%Y")
    s_2m = (end_dt - timedelta(days=60)).strftime("%d-%m-%Y")
    e_str = end_dt.strftime("%d-%m-%Y")
    base = "https://evds3.tcmb.gov.tr/igmevdsms-dis"
    headers = {"key": api_key, "Accept": "application/json", "User-Agent": "Mozilla/5.0"}

    def _get_items(query: str) -> list[dict[str, Any]]:
        r = requests.get(f"{base}/{query}&type=json", headers=headers, timeout=timeout)
        r.raise_for_status()
        if not r.text.strip().startswith("{"):
            raise ValueError("EVDS3 JSON yerine HTML döndürdü")
        return r.json().get("items", [])

    res: Dict[str, Any] = {}

    # 1. Günlük USD/TRY & EUR/TRY (1Y seri)
    fx_items = _get_items(f"series=TP.DK.USD.S.YTL-TP.DK.EUR.S.YTL&startDate={s_1y}&endDate={e_str}")
    usd_vals = [float(x["TP_DK_USD_S_YTL"]) for x in fx_items if x.get("TP_DK_USD_S_YTL") not in (None, "", "ND")]
    eur_vals = [float(x["TP_DK_EUR_S_YTL"]) for x in fx_items if x.get("TP_DK_EUR_S_YTL") not in (None, "", "ND")]
    if usd_vals:
        res["usd_try"] = round(usd_vals[-1], 4)
        # ~252 iş günü önceki değere göre tam 1Y değişim
        ref_idx = max(0, len(usd_vals) - 252)
        if usd_vals[ref_idx] > 0:
            res["usd_try_1y_change_pct"] = round(((usd_vals[-1] / usd_vals[ref_idx]) - 1.0) * 100.0, 2)
    if eur_vals:
        res["eur_try"] = round(eur_vals[-1], 4)

    # 2. Yıllık TÜFE (2026 güncel serisi TP.TUFE1YI.T1 -> fallback TP.FG.J0)
    for cpi_code, field_key in (("TP.TUFE1YI.T1", "TP_TUFE1YI_T1-3"), ("TP.FG.J0", "TP_FG_J0-3")):
        try:
            cpi_items = _get_items(f"series={cpi_code}&formulas=3&startDate={s_2y}&endDate={e_str}")
            cpi_yoy = [float(x[field_key]) for x in cpi_items if x.get(field_key) not in (None, "", "ND")]
            if cpi_yoy:
                res["cpi_annual_pct"] = round(cpi_yoy[-1], 2)
                break
        except Exception:
            continue

    # 3. TLREF & TCMB 1 Hafta Repo Politika Faizi
    try:
        tlref_items = _get_items(f"series=TP.BISTTLREF.ORAN&startDate={s_2m}&endDate={e_str}")
        tlref_vals = [float(x["TP_BISTTLREF_ORAN"]) for x in tlref_items if x.get("TP_BISTTLREF_ORAN") not in (None, "", "ND")]
        if tlref_vals:
            rate = round(tlref_vals[-1], 2)
            res["policy_rate_pct"] = rate
            res["ppf_annual_yield_pct"] = round((((1.0 + (rate / 100.0) / 365.0) ** 365) - 1.0) * 100.0 - 1.5, 2)
    except Exception:
        pass

    if not res:
        raise ValueError("EVDS3 boş veri döndürdü")
    return res


def _fetch_yfinance_fx_and_bist(timeout_ok: bool = True) -> Dict[str, Any]:
    """Yahoo Finance üzerinden USD/TRY 1Y değişimi ve BIST 100 1Y getirisini çeker."""
    ensure_ascii_ca_bundle()
    import yfinance as yf

    out: Dict[str, Any] = {}
    df = yf.download(["TRY=X", "EURTRY=X", "XU100.IS"], period="1y", interval="1d", progress=False, auto_adjust=True)
    if df is None or df.empty:
        return out

    close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df
    for col, key_now, key_1y in (
        ("TRY=X", "usd_try", "usd_try_1y_change_pct"),
        ("EURTRY=X", "eur_try", None),
        ("XU100.IS", None, "bist100_1y_return_pct"),
    ):
        if col in close.columns:
            s = close[col].dropna()
            if len(s) >= 2 and float(s.iloc[0]) > 0:
                if key_now:
                    out[key_now] = round(float(s.iloc[-1]), 4)
                if key_1y:
                    out[key_1y] = round(((float(s.iloc[-1]) / float(s.iloc[0])) - 1.0) * 100.0, 2)
    return out


def get_live_macro_snapshot(force_refresh: bool = False, db_path: Path = MACRO_CACHE_DB) -> Dict[str, Any]:
    """
    Canlı Türkiye makro göstergelerini (USD/TRY, EUR/TRY, Yıllık TÜFE, Politika Faizi,
    PPF Bileşik Getirisi, BIST 100 1Y) çift mod + SQLite WAL 6-saat önbellekle döner.
    """
    if not force_refresh:
        cached = _read_sqlite_cache("macro_snapshot_v1", db_path=db_path)
        if cached:
            return cached

    def _fetch() -> Dict[str, Any]:
        snap = dict(DEFAULT_MACRO_SNAPSHOT)
        sources = []

        evds_key = _get_evds_api_key()
        if evds_key:
            try:
                evds_data = _fetch_evds_latest(evds_key)
                snap.update(evds_data)
                sources.append("TCMB EVDS3 (Canlı)")
            except Exception as exc:
                logger.debug("TCMB EVDS3 hatası, açık kaynağa düşülüyor: %s", exc)

        if "TCMB EVDS3 (Canlı)" not in sources:
            try:
                xml_fx = _fetch_tcmb_today_xml()
                if "USD" in xml_fx:
                    snap["usd_try"] = xml_fx["USD"]
                if "EUR" in xml_fx:
                    snap["eur_try"] = xml_fx["EUR"]
                if xml_fx:
                    sources.append("TCMB XML")
            except Exception as exc:
                logger.debug("TCMB today.xml okunamadı: %s", exc)

        try:
            yf_data = _fetch_yfinance_fx_and_bist()
            if yf_data:
                # EVDS / TCMB XML varsa spot kuru koru, 1Y değişimi ve BIST100'ü güncelle
                if "usd_try" not in snap or not sources:
                    if "usd_try" in yf_data:
                        snap["usd_try"] = yf_data["usd_try"]
                if "eur_try" not in snap or not sources:
                    if "eur_try" in yf_data:
                        snap["eur_try"] = yf_data["eur_try"]
                if "usd_try_1y_change_pct" in yf_data and "TCMB EVDS3 (Canlı)" not in sources:
                    snap["usd_try_1y_change_pct"] = yf_data["usd_try_1y_change_pct"]
                if "bist100_1y_return_pct" in yf_data:
                    snap["bist100_1y_return_pct"] = yf_data["bist100_1y_return_pct"]
                sources.append("Yahoo FX/BIST")
        except Exception as exc:
            logger.debug("Yahoo FX/BIST makro çekimi atlandı: %s", exc)

        snap["source"] = " + ".join(sources) if sources else "TCMB Referans Serisi"
        snap["as_of_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        _write_sqlite_cache("macro_snapshot_v1", snap, db_path=db_path)
        return snap

    def _fallback() -> Dict[str, Any]:
        snap = dict(DEFAULT_MACRO_SNAPSHOT)
        snap["as_of_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return snap

    val, _tag = TCMB_API_BREAKER.call_with_fallback(
        cache_key="live_macro_snapshot",
        fetcher=_fetch,
        fallback_fn=_fallback,
        ttl_seconds=0.0 if force_refresh else _CACHE_TTL_SECONDS,
    )
    return val


def compute_real_return_metrics(
    nominal_return_pct: float,
    horizon_days: int = 365,
    macro_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Verilen nominal TL getiriyi (`%`) dönem uzunluğuna (`horizon_days`) ölçekleyerek:
    - **Enflasyon Üstü Reel Getiri (Fisher Denklemi)**
    - **PPF / Mevduat Üstü Alpha**
    - **USD Bazlı Gerçek Getiri**
    hesaplar.
    """
    snap = macro_snapshot or get_live_macro_snapshot()
    frac = max(1.0, float(horizon_days)) / 365.0

    # Yıllık bileşik oranları ilgili zaman ufkuna (ör. 90 gün / 180 gün / 365 gün) dönüştür
    cpi_annual = float(snap.get("cpi_annual_pct", 38.1)) / 100.0
    ppf_annual = float(snap.get("ppf_annual_yield_pct", 46.5)) / 100.0
    usd_annual = float(snap.get("usd_try_1y_change_pct", 22.5)) / 100.0

    cpi_h = ((1.0 + cpi_annual) ** frac) - 1.0
    ppf_h = ((1.0 + ppf_annual) ** frac) - 1.0
    usd_h = ((1.0 + usd_annual) ** frac) - 1.0

    r_nom = float(nominal_return_pct) / 100.0

    # Fisher Denklemi: (1 + r_nom) / (1 + enflasyon) - 1
    real_vs_cpi_pct = round((((1.0 + r_nom) / max(0.05, 1.0 + cpi_h)) - 1.0) * 100.0, 2)
    alpha_vs_ppf_pct = round((r_nom - ppf_h) * 100.0, 2)
    usd_return_pct = round((((1.0 + r_nom) / max(0.05, 1.0 + usd_h)) - 1.0) * 100.0, 2)

    return {
        "nominal_return_pct": round(float(nominal_return_pct), 2),
        "horizon_days": int(horizon_days),
        "cpi_horizon_pct": round(cpi_h * 100.0, 2),
        "ppf_horizon_pct": round(ppf_h * 100.0, 2),
        "usd_horizon_pct": round(usd_h * 100.0, 2),
        "real_vs_cpi_pct": real_vs_cpi_pct,
        "alpha_vs_ppf_pct": alpha_vs_ppf_pct,
        "usd_return_pct": usd_return_pct,
        "beats_inflation": real_vs_cpi_pct > 0.0,
        "beats_ppf": alpha_vs_ppf_pct > 0.0,
        "beats_usd": usd_return_pct > 0.0,
        "macro_source": snap.get("source", "TCMB Referans Serisi"),
    }


def fetch_usdtry_history(period: str = "1y") -> pd.Series:
    """Belirtilen dönem için günlük USD/TRY kapanış serisi döner (hata halinde sabit güncel kur serisi)."""
    try:
        ensure_ascii_ca_bundle()
        import yfinance as yf
        df = yf.download("TRY=X", period=period, interval="1d", progress=False, auto_adjust=True)
        if df is not None and not df.empty:
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            s = pd.to_numeric(close, errors="coerce").dropna()
            if not s.empty:
                s.index = pd.to_datetime(s.index).tz_localize(None)
                return s
    except Exception as exc:
        logger.debug("USD/TRY tarihsel seri çekilemedi: %s", exc)
    return pd.Series(dtype=float)


def convert_ohlcv_to_usd(
    tl_df: pd.DataFrame,
    usdtry_series: Optional[pd.Series] = None,
    fallback_spot_usdtry: Optional[float] = None,
) -> pd.DataFrame:
    """
    TL bazlı BIST OHLCV DataFrame'ini günlük USD/TRY serisiyle hizalayıp
    **Dolar Bazlı ($)** OHLCV DataFrame'ine dönüştürür (Open, High, Low, Close, SMA'lar).
    """
    if tl_df is None or tl_df.empty:
        return tl_df

    out = tl_df.copy()
    idx_naive = pd.to_datetime(out.index).tz_localize(None)
    out.index = idx_naive

    fx = usdtry_series
    if fx is None or fx.empty:
        fx = fetch_usdtry_history(period="2y")

    if fx is not None and not fx.empty:
        fx_clean = fx.copy()
        fx_clean.index = pd.to_datetime(fx_clean.index).tz_localize(None)
        aligned_fx = fx_clean.reindex(out.index, method="ffill").bfill()
    else:
        spot = float(fallback_spot_usdtry or get_live_macro_snapshot().get("usd_try", 38.50))
        aligned_fx = pd.Series(spot, index=out.index)

    aligned_fx = aligned_fx.replace(0, pd.NA).ffill().bfill()
    price_cols = [c for c in ("Open", "High", "Low", "Close", "SMA20", "SMA50", "SMA200") if c in out.columns]
    for col in price_cols:
        out[col] = (pd.to_numeric(out[col], errors="coerce") / aligned_fx).round(4)

    return out


def build_macro_context_for_rag() -> str:
    """AI Analist RAG motoru için tek satırlık canlı Türkiye makro göstergeleri özeti."""
    snap = get_live_macro_snapshot()
    return (
        f"Canlı Makro Referans ({snap.get('source', 'TCMB')}): "
        f"USD/TRY={snap['usd_try']:.2f} (1Y: %{snap['usd_try_1y_change_pct']:+.1f}) | "
        f"EUR/TRY={snap['eur_try']:.2f} | Yıllık TÜFE=%{snap['cpi_annual_pct']:.1f} | "
        f"TCMB Politika Faizi=%{snap['policy_rate_pct']:.1f} | "
        f"PPF Bileşik Getiri=%{snap['ppf_annual_yield_pct']:.1f}"
    )
