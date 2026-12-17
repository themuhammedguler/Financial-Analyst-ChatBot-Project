"""BIST-Trend-Forecaster Çift Yönlü Canlı Sinyal Köprüsü (Plan 10).

Özellikler:
1. `FORECASTER_API_URL` tanımlıysa uzaktaki `BIST-Trend-Forecaster` ML servisinden
   30 günlük yön, olasılık ve beklenen getiri tahminini çeker (15 dk önbellek).
2. Uzak servis tanımlı değilse veya erişilemiyorsa yerleşik deterministik
   **Teknik Momentum & Trend Motoru** (RSI-14, SMA50/SMA200 kesişimi, 20G trend)
   üzerinden birebir aynı şemada sinyal üretir ve kaynağını şeffafça etiketler.
3. Temel Araştırma Duygu Skoru + Teknik Olasılık + Yarım-Kelly Kriteri ile
   **Birleşik Yatırım Komitesi Kararı** (`GÜÇLÜ AL`, `AL`, `TUT`, `DİKKAT / AZALT`) hesaplar.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import requests

from src.core.config import REPORTS_DIR
from src.services.api.schemas import FundamentalReport
from src.data_providers.market_data import fetch_ticker_market_data

logger = logging.getLogger(__name__)

_BRIDGE_CACHE: Dict[str, tuple[float, Dict[str, Any]]] = {}
_BRIDGE_TTL_SECONDS = 900.0  # 15 dk

DEFAULT_FORECASTER_AUDIT_URL = (
    "https://raw.githubusercontent.com/themuhammedguler/BIST-Trend-Forecaster/main/data/prediction_audit.json"
)
_AUDIT_LEDGER_CACHE: Dict[str, Any] = {"ts": 0.0, "by_ticker": {}}
_AUDIT_LEDGER_TTL_SECONDS = 900.0  # 15 dk


def _fetch_remote_forecaster(ticker: str, timeout: float = 3.5) -> Optional[Dict[str, Any]]:
    base_url = os.getenv("FORECASTER_API_URL", "").strip().rstrip("/")
    if not base_url:
        return None
    try:
        resp = requests.get(f"{base_url}/api/v1/forecast/{ticker}", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and ("direction" in data or "trend_label" in data or "up_probability" in data):
                return data
    except Exception as exc:
        logger.debug("Forecaster uzak API yanıt vermedi (%s): %s", ticker, exc)
    return None


def _fetch_github_audit_prediction(ticker: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    """
    `BIST-Trend-Forecaster` reposunun her iş günü 18:30 TRT'de otomatik güncellediği
    `data/prediction_audit.json` defterinden gerçek XGBoost/LightGBM/CatBoost ensemble
    tahminini (0 sunucu, 0 gizli anahtar) çeker ve 15 dk bellekte önbellekler.
    """
    sym = (ticker or "").upper().replace(".IS", "").strip()
    now = time.time()
    if (now - float(_AUDIT_LEDGER_CACHE.get("ts", 0.0))) < _AUDIT_LEDGER_TTL_SECONDS and _AUDIT_LEDGER_CACHE.get("by_ticker"):
        return _AUDIT_LEDGER_CACHE["by_ticker"].get(sym)

    audit_url = os.getenv("FORECASTER_AUDIT_URL", DEFAULT_FORECASTER_AUDIT_URL).strip()
    if not audit_url:
        return None
    try:
        resp = requests.get(
            audit_url,
            headers={"User-Agent": "FinancialAnalyst-ForecasterBridge/1.0"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        rows = resp.json()
        if not isinstance(rows, list):
            return None
        latest_by_ticker: Dict[str, Dict[str, Any]] = {}
        for item in rows:
            if not isinstance(item, dict):
                continue
            tk = str(item.get("ticker", "")).upper().replace(".IS", "").strip()
            if not tk:
                continue
            prev = latest_by_ticker.get(tk)
            curr_key = (str(item.get("date", "")), str(item.get("created_at", "")))
            prev_key = (str(prev.get("date", "")), str(prev.get("created_at", ""))) if prev else ("", "")
            if prev is None or curr_key >= prev_key:
                latest_by_ticker[tk] = item
        if latest_by_ticker:
            _AUDIT_LEDGER_CACHE["ts"] = now
            _AUDIT_LEDGER_CACHE["by_ticker"] = latest_by_ticker
            return latest_by_ticker.get(sym)
    except Exception as exc:
        logger.debug("BIST-Trend-Forecaster GitHub audit defteri okunamadı: %s", exc)
    return None


def get_bidirectional_forecaster_signal(
    ticker: str,
    market_info: Optional[Dict[str, Any]] = None,
    fundamental_sentiment: Optional[float] = None,
    use_live_network: bool = True,
) -> Dict[str, Any]:
    """
    Şirket için birleşik **Temel × Teknik (BIST-Trend-Forecaster)** sinyal sözlüğü döner.
    """
    sym = (ticker or "").upper().replace(".IS", "").strip()
    now = time.time()
    cached = _BRIDGE_CACHE.get(sym)
    if cached and (now - cached[0]) < _BRIDGE_TTL_SECONDS and market_info is None and fundamental_sentiment is None:
        return cached[1]

    # 1. Temel duygu skoru
    fund_sent = fundamental_sentiment
    if fund_sent is None:
        rep_path = REPORTS_DIR / f"{sym}_latest.json"
        if rep_path.exists():
            try:
                fund_sent = float(FundamentalReport.load_from_file(rep_path).sentiment_score)
            except Exception:
                fund_sent = 0.0
        else:
            fund_sent = 0.0

    # 2. Katman 1: Uzak BIST-Trend-Forecaster REST API (FORECASTER_API_URL tanımlıysa)
    remote = _fetch_remote_forecaster(sym) if use_live_network else None
    audit_pred = None if remote is not None else (_fetch_github_audit_prediction(sym) if use_live_network else None)

    ml_signal_flag: Optional[int] = None
    if remote is not None:
        up_prob = float(remote.get("up_probability", 0.55))
        exp_ret = float(remote.get("expected_30d_return_pct", (up_prob - 0.5) * 20.0))
        source_label = "BIST-Trend-Forecaster API (Canlı)"
        tech_notes = str(remote.get("rationale") or "Uzak ML tahmin servisinden canlı alındı.")
    elif audit_pred is not None and isinstance(audit_pred.get("prob"), (int, float)):
        # Katman 2: BIST-Trend-Forecaster Günlük Otonom ML Ensemble Defteri (XGBoost/LightGBM/CatBoost)
        up_prob = max(0.15, min(0.88, float(audit_pred["prob"])))
        exp_ret = round((up_prob - 0.50) * 32.0, 1)
        pred_date = str(audit_pred.get("date") or "-")
        pred_dir = str(audit_pred.get("direction") or ("YÜKSELİŞ" if up_prob >= 0.5 else "DÜŞÜŞ"))
        entry_px = audit_pred.get("entry_price")
        if isinstance(audit_pred.get("signal"), int):
            ml_signal_flag = int(audit_pred["signal"])
        px_txt = f" · Ref. Fiyat: {float(entry_px):.2f} TL" if isinstance(entry_px, (int, float)) else ""
        source_label = f"BIST-Trend-Forecaster ML Ensemble ({pred_date})"
        tech_notes = f"ML Yön: {pred_dir} (Yükseliş Olasılığı: %{up_prob * 100.0:.1f}{px_txt})"
    else:
        # Katman 3: BIST 30 dışı hisseler veya çevrimdışı mod için Yerel Teknik Motor (SMA/RSI)
        m = market_info
        if m is None and use_live_network:
            try:
                _df, m = fetch_ticker_market_data(sym, period="6mo")
            except Exception:
                m = {}
        m = m or {}

        price = m.get("current_price")
        sma50 = m.get("sma_50")
        sma200 = m.get("sma_200")
        rsi = m.get("rsi_14")
        chg = float(m.get("change_pct") or 0.0)

        score = 0.50
        reasons = []
        if isinstance(price, (int, float)) and isinstance(sma50, (int, float)) and sma50 > 0:
            if price >= sma50:
                score += 0.10
                reasons.append("Fiyat SMA50 üzerinde")
            else:
                score -= 0.08
                reasons.append("Fiyat SMA50 altında")
        if isinstance(sma50, (int, float)) and isinstance(sma200, (int, float)) and sma200 > 0:
            if sma50 >= sma200:
                score += 0.08
                reasons.append("Golden Cross (SMA50 > SMA200)")
            else:
                score -= 0.07
                reasons.append("Death Cross eğilimi")
        if isinstance(rsi, (int, float)):
            r_val = float(rsi)
            if r_val <= 35:
                score += 0.07
                reasons.append(f"RSI({r_val:.0f}) aşırı satım tepki bölgesi")
            elif r_val >= 72:
                score -= 0.07
                reasons.append(f"RSI({r_val:.0f}) aşırı alım yorgunluğu")
            else:
                score += 0.03
                reasons.append(f"RSI({r_val:.0f}) sağlıklı momentum")
        if abs(chg) >= 3.0:
            score += 0.03 if chg > 0 else -0.03

        up_prob = max(0.15, min(0.88, score))
        exp_ret = round((up_prob - 0.48) * 24.0, 1)
        source_label = "Yerel Teknik Motor (SMA/RSI Fallback)"
        tech_notes = " · ".join(reasons) if reasons else "Nötr teknik momentum profili."

    if ml_signal_flag is not None:
        if ml_signal_flag == 1 and up_prob >= 0.54:
            trend_label = "Yükseliş Eğilimli (Bullish)"
        elif ml_signal_flag == 0 and up_prob <= 0.46:
            trend_label = "Düşüş / Zayıf Momentum (Bearish)"
        else:
            trend_label = "Yatay / Dengeli (Neutral)"
    elif up_prob >= 0.62:
        trend_label = "Yükseliş Eğilimli (Bullish)"
    elif up_prob <= 0.42:
        trend_label = "Düşüş / Zayıf Momentum (Bearish)"
    else:
        trend_label = "Yatay / Dengeli (Neutral)"

    # 4. Temel × Teknik Birleşik Karar & Disiplinli Çeyrek-Kelly Pozisyon Ağırlığı
    # Temel [-1, +1] -> [0, 1] ölçeğine çevir ve %55 Temel + %45 Teknik harmanla
    fund_prob = (max(-1.0, min(1.0, float(fund_sent))) + 1.0) / 2.0
    blended_p = 0.55 * fund_prob + 0.45 * up_prob

    if blended_p >= 0.70:
        decision = "GÜÇLÜ AL"
        color = "#7FA665"
    elif blended_p >= 0.60:
        decision = "AL / BİRİKTİR"
        color = "#7FA665"
    elif blended_p <= 0.40:
        decision = "DİKKAT / AZALT"
        color = "#C85A4A"
    else:
        decision = "TUT / İZLE"
        color = "#D49B4B"

    # Disiplinli Çeyrek-Kelly: yalnızca AL / GÜÇLÜ AL eşiğinde (>= 60/100) pozisyon ağırlığı önerir
    # (b = 1.25 muhafazakâr ödül/risk oranı; AL tavanı %10, GÜÇLÜ AL tavanı %15; TUT/DİKKAT -> %0.0)
    if decision in {"AL / BİRİKTİR", "GÜÇLÜ AL"}:
        b_ratio = 1.25
        raw_kelly = max(0.0, blended_p - ((1.0 - blended_p) / b_ratio))
        cap_pct = 15.0 if decision == "GÜÇLÜ AL" else 10.0
        kelly_pct = round(min(cap_pct, raw_kelly * 25.0), 1)
    else:
        kelly_pct = 0.0

    result = {
        "ticker": sym,
        "source": source_label,
        "up_probability": round(up_prob, 3),
        "confidence_pct": round(abs(up_prob - 0.5) * 200.0 * 0.5 + 50.0, 1),
        "expected_30d_return_pct": round(exp_ret, 1),
        "trend_label": trend_label,
        "technical_notes": tech_notes,
        "fundamental_sentiment": round(float(fund_sent), 2),
        "fundamental_score_100": round(fund_prob * 100.0, 1),
        "blended_score_100": round(blended_p * 100.0, 1),
        "combined_decision": decision,
        "decision_color": color,
        "kelly_pct": kelly_pct,
    }
    _BRIDGE_CACHE[sym] = (now, result)
    return result
