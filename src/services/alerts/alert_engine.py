"""7/24 Kişisel KAP & Fiyat/RSI Alarm Motoru (Plan 08).

Özellikler:
- KAP Önem Sınıflandırıcı (`classify_kap_materiality`): Yeni İş İlişkisi / İhale,
  Temettü, Pay Geri Alım, Finansal Rapor, Bedelsiz / Sermaye Artırımı gibi yüksek
  etkili olayları rutin SPK/MKK bildirimlerinden ayırır.
- Kalıcı Deduplication (`sent_kap_ids`): Aynı KAP bildirim numarası (`disclosureIndex`)
  asla 2 kez gönderilmez.
- Fiyat & RSI Tetikleyicileri + 4 Saatlik Anti-Spam Cooldown:
  Hedef fiyat üstü/altı, günlük %±4 hareket, RSI <= 30 aşırı satım, RSI >= 70 aşırı alım.
- 3 Maddelik Kurumsal Etki Özeti (`summarize_alert_impact`):
  1) Ne Oldu? 2) Bilanço / Değerleme Etkisi 3) İzlenecek Seviye / Aksiyon.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.config import ROOT_DIR

logger = logging.getLogger(__name__)

ALERT_DATA_DIR = ROOT_DIR / "user_data"
ALERT_RULES_PATH = ALERT_DATA_DIR / "alert_rules.json"
ALERT_STATE_PATH = ALERT_DATA_DIR / "alert_state.json"

DEFAULT_KAP_KEYWORDS: List[str] = [
    "Yeni İş İlişkisi",
    "İhale",
    "Kar Payı",
    "Temettü",
    "Payların Geri Alınması",
    "Geri Alım",
    "Finansal Rapor",
    "Sermaye Artırımı",
    "Bedelsiz",
    "Özel Durum Açıklaması",
]

_HIGH_MATERIALITY_TERMS = (
    "yeni iş ilişkisi", "ihale", "sözleşme", "kar payı", "kâr payı", "temettü",
    "geri alım", "geri alınması", "finansal rapor", "sermaye artırımı", "bedelsiz",
    "yatırım teşvik", "satın alma", "birleşme", "devralma", "kredi derecelendirme",
)

_LOW_NOISE_TERMS = (
    "sorumluluk beyanı", "mkk", "merkezi kayıt", "genel kurul bilgilendirme dokümanı",
    "kurumsal yönetim uyum", "sürdürülebilirlik ilkeleri uyum", "ücret politikası",
)


@dataclass
class AlertRule:
    ticker: str
    enabled: bool = True
    kap_enabled: bool = True
    kap_high_impact_only: bool = True
    price_above: Optional[float] = None
    price_below: Optional[float] = None
    daily_change_abs_pct: float = 4.0
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    cooldown_minutes: int = 240
    kap_keywords: List[str] = field(default_factory=lambda: list(DEFAULT_KAP_KEYWORDS))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "AlertRule":
        return cls(
            ticker=str(raw.get("ticker", "")).upper().replace(".IS", "").strip(),
            enabled=bool(raw.get("enabled", True)),
            kap_enabled=bool(raw.get("kap_enabled", True)),
            kap_high_impact_only=bool(raw.get("kap_high_impact_only", True)),
            price_above=float(raw["price_above"]) if raw.get("price_above") not in (None, "", 0, 0.0) else None,
            price_below=float(raw["price_below"]) if raw.get("price_below") not in (None, "", 0, 0.0) else None,
            daily_change_abs_pct=float(raw.get("daily_change_abs_pct", 4.0)),
            rsi_oversold=float(raw.get("rsi_oversold", 30.0)),
            rsi_overbought=float(raw.get("rsi_overbought", 70.0)),
            cooldown_minutes=int(raw.get("cooldown_minutes", 240)),
            kap_keywords=list(raw.get("kap_keywords") or DEFAULT_KAP_KEYWORDS),
        )


from src.core.utils import atomic_write_json as _atomic_write_json, get_secret_or_env as _get_secret_or_env

_UPSTASH_ALERT_RULES_KEY = "bist_alert_rules_v1"


def is_alert_cloud_sync_enabled() -> bool:
    """Streamlit Cloud ve GitHub Actions arasında Upstash Redis ortak alarm senkronu aktif mi?"""
    return bool(_get_secret_or_env("UPSTASH_REDIS_REST_URL") and _get_secret_or_env("UPSTASH_REDIS_REST_TOKEN"))


def _upstash_load_rules() -> Optional[List[AlertRule]]:
    url = _get_secret_or_env("UPSTASH_REDIS_REST_URL").rstrip("/")
    tok = _get_secret_or_env("UPSTASH_REDIS_REST_TOKEN")
    if not (url and tok):
        return None
    try:
        import requests

        resp = requests.get(
            f"{url}/get/{_UPSTASH_ALERT_RULES_KEY}",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=2.0,
        )
        if resp.status_code == 200:
            raw = resp.json().get("result")
            if raw:
                data = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(data, list) and data:
                    return [AlertRule.from_dict(x) for x in data if isinstance(x, dict) and x.get("ticker")]
    except Exception as exc:
        logger.debug("Upstash alarm kuralları okunamadı: %s", exc)
    return None


def _upstash_save_rules(rules: List[AlertRule]) -> bool:
    url = _get_secret_or_env("UPSTASH_REDIS_REST_URL").rstrip("/")
    tok = _get_secret_or_env("UPSTASH_REDIS_REST_TOKEN")
    if not (url and tok):
        return False
    try:
        import requests

        payload = json.dumps([r.to_dict() for r in rules], ensure_ascii=False).encode("utf-8")
        resp = requests.post(
            f"{url}/set/{_UPSTASH_ALERT_RULES_KEY}",
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            data=payload,
            timeout=2.0,
        )
        return resp.status_code == 200
    except Exception as exc:
        logger.debug("Upstash alarm kuralları yazılamadı: %s", exc)
        return False


def load_alert_rules(path: Path = ALERT_RULES_PATH) -> List[AlertRule]:
    if path == ALERT_RULES_PATH:
        cloud_rules = _upstash_load_rules()
        if cloud_rules:
            return cloud_rules
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return [AlertRule.from_dict(x) for x in data if x.get("ticker")]
        except Exception as exc:
            logger.debug("Alarm kuralları okunamadı: %s", exc)
    return [
        AlertRule(ticker="ASELS"),
        AlertRule(ticker="THYAO"),
        AlertRule(ticker="TUPRS"),
        AlertRule(ticker="GARAN"),
        AlertRule(ticker="BIMAS"),
    ]


def save_alert_rules(rules: List[AlertRule], path: Path = ALERT_RULES_PATH) -> None:
    _atomic_write_json(path, [r.to_dict() for r in rules])
    if path == ALERT_RULES_PATH:
        _upstash_save_rules(rules)


def load_alert_state(path: Path = ALERT_STATE_PATH) -> Dict[str, Any]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("sent_kap_ids", [])
                data.setdefault("cooldown_map", {})
                data.setdefault("history", [])
                return data
        except Exception:
            pass
    return {"sent_kap_ids": [], "cooldown_map": {}, "history": []}


def save_alert_state(state: Dict[str, Any], path: Path = ALERT_STATE_PATH) -> None:
    # Dosya büyümesini sınırla: son 2000 KAP ID ve son 100 alarm geçmişi
    state["sent_kap_ids"] = list(dict.fromkeys(state.get("sent_kap_ids", [])))[-2000:]
    state["history"] = state.get("history", [])[-100:]
    _atomic_write_json(path, state)


_TR_MAP = str.maketrans({"İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç"})


def classify_kap_materiality(title: str, summary: str = "") -> Tuple[str, str]:
    """
    KAP bildirimini önem derecesine göre sınıflandırır.
    Returns: `(level, badge)` -> `("HIGH", "YÜKSEK ETKİ KAP") | ("MEDIUM", "ÖDA / KAP") | ("LOW", "RUTİN")`
    """
    text = f"{title or ''} {summary or ''}".translate(_TR_MAP).lower()
    if any(noise in text for noise in _LOW_NOISE_TERMS):
        return "LOW", "RUTİN KAP"
    if any(term in text for term in _HIGH_MATERIALITY_TERMS):
        return "HIGH", "YÜKSEK ETKİ KAP"
    if "özel durum" in text or "açıklama" in text:
        return "MEDIUM", "ÖDA / KAP"
    return "LOW", "RUTİN KAP"


def summarize_alert_impact(
    ticker: str,
    kind: str,
    title: str,
    detail: str = "",
    market_info: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    3 maddelik kısa kurumsal etki özeti üretir (okuma süresi ~5 sn):
    1) Ne Oldu?
    2) Bilanço / Kârlılık Etkisi
    3) Piyasa / İzlenecek Seviye
    """
    sym = ticker.upper().strip()
    t_low = f"{title} {detail}".lower()
    full_headline = f"{title} — {detail}" if (detail and detail.strip().lower() != title.strip().lower()) else title
    b1 = f"Gelişme: {full_headline[:170]}"

    if kind == "KAP":
        if any(k in t_low for k in ("yeni iş", "ihale", "sözleşme")):
            b2 = "Bilanço Etkisi: Yeni sipariş/ihale bakiye hacmini ve ileri dönem ciro görünürlüğünü doğrudan destekler."
        elif any(k in t_low for k in ("temettü", "kar payı", "kâr payı")):
            b2 = "Bilanço Etkisi: Nakit kâr payı dağıtımı hissedar getirisini ve nakit üretim güvenini teyit eder."
        elif "geri alım" in t_low or "geri alınması" in t_low:
            b2 = "Bilanço Etkisi: Pay geri alım programı hisse başına kârı (HBK) destekler ve yönetimin değerleme güvenini gösterir."
        elif "finansal rapor" in t_low:
            b2 = "Bilanço Etkisi: Yeni dönem finansal tabloları açıklandı — Hasılat, Net Marj ve DuPont ROE değişimi incelenmeli."
        elif "sermaye" in t_low or "bedelsiz" in t_low:
            b2 = "Bilanço Etkisi: Özkaynak içi sermaye yapısı güncelleniyor; likidite ve pay bölünme takvimi izlenmeli."
        elif any(k in t_low for k in ("turquality", "marka destek", "teşvik", "ruhsat")):
            b2 = "Stratejik Etki: Devlet/marka desteği veya yeni ruhsatlama ihracat rekabetçiliğini ve marj potansiyelini orta vadede destekler."
        elif any(k in t_low for k in ("ihraç", "tahvil", "bono", "kredi")):
            b2 = "Bilanço Etkisi: Borçlanma/ihraç tavanı adımı finansman yapısı ve faiz yükü açısından yakından izlenmelidir."
        else:
            b2 = f"Özet: {(detail or 'Resmi KAP özel durum bildirimi yayımlandı.')[:150]}"
    else:
        b2 = f"Teknik Sinyal: {(detail or 'Belirlenen fiyat/RSI alarm eşiği kırıldı.')[:140]}"

    if market_info and market_info.get("current_price"):
        p = float(market_info["current_price"])
        chg = float(market_info.get("change_pct") or 0.0)
        rsi = market_info.get("rsi_14")
        rsi_txt = f" | RSI(14): {float(rsi):.1f}" if rsi is not None else ""
        b3 = f"Canlı Piyasa ({sym}): {p:.2f} TL (%{chg:+.2f}){rsi_txt}"
    else:
        b3 = f"Aksiyon: {sym} için BIST Analist Terminali'nden güncel DuPont ve 3 dönemli röntgen kontrolü önerilir."

    return [b1, b2, b3]


def evaluate_alerts(
    rules: List[AlertRule],
    kap_by_ticker: Dict[str, List[Dict[str, Any]]],
    market_by_ticker: Dict[str, Dict[str, Any]],
    state: Dict[str, Any],
    now_epoch: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Tüm aktif kuralları verilen KAP ve canlı piyasa verisi üzerinde değerlendirir,
    deduplication ve cooldown filtrelerini uygular, yalnızca yeni tetiklenen alarmları döner.
    """
    now_ts = float(now_epoch if now_epoch is not None else time.time())
    sent_kap = set(str(x) for x in state.get("sent_kap_ids", []))
    cooldown_map: Dict[str, float] = state.setdefault("cooldown_map", {})
    triggered: List[Dict[str, Any]] = []

    for rule in rules:
        if not rule.enabled:
            continue
        sym = rule.ticker.upper().strip()
        mkt = market_by_ticker.get(sym, {})

        # 1. KAP Bildirim Kontrolü
        if rule.kap_enabled:
            for item in kap_by_ticker.get(sym, []):
                disc_id = str(item.get("disclosure_index") or item.get("id") or item.get("url") or "").strip()
                if not disc_id or disc_id in sent_kap:
                    continue
                title = str(item.get("title") or item.get("subject") or "KAP Bildirimi")
                summary = str(item.get("summary") or "")
                level, badge = classify_kap_materiality(title, summary)
                if rule.kap_high_impact_only and level != "HIGH":
                    continue
                if level == "LOW":
                    continue

                alert_obj = {
                    "id": f"kap:{sym}:{disc_id}",
                    "kind": "KAP",
                    "ticker": sym,
                    "severity": level,
                    "severity_badge": badge,
                    "title": title,
                    "url": str(item.get("kap_url") or item.get("url") or ""),
                    "summary_bullets": summarize_alert_impact(sym, "KAP", title, summary, mkt),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                triggered.append(alert_obj)
                sent_kap.add(disc_id)
                state.setdefault("sent_kap_ids", []).append(disc_id)

        # 2. Fiyat & RSI Kontrolü (Cooldown Korumalı)
        if mkt and isinstance(mkt.get("current_price"), (int, float)):
            price = float(mkt["current_price"])
            chg_pct = float(mkt.get("change_pct") or 0.0)
            rsi = mkt.get("rsi_14")
            cd_sec = max(60, int(rule.cooldown_minutes) * 60)

            checks: List[Tuple[str, str, str]] = []
            if rule.price_above is not None and price >= rule.price_above:
                checks.append(("price_above", f"Hedef Fiyat Üstü ({price:.2f} >= {rule.price_above:.2f} TL)", "FİYAT KIRILIMI"))
            if rule.price_below is not None and price <= rule.price_below:
                checks.append(("price_below", f"Destek Fiyat Altı ({price:.2f} <= {rule.price_below:.2f} TL)", "DESTEK KIRILIMI"))
            if rule.daily_change_abs_pct > 0 and abs(chg_pct) >= rule.daily_change_abs_pct:
                direction = "Yükseliş" if chg_pct > 0 else "Düşüş"
                checks.append(("daily_move", f"Sert Günlük {direction} (%{chg_pct:+.2f})", "VOLATİLİTE ALARMI"))
            if isinstance(rsi, (int, float)):
                if float(rsi) <= rule.rsi_oversold:
                    checks.append(("rsi_oversold", f"RSI Aşırı Satım Bölgesi (RSI={float(rsi):.1f} <= {rule.rsi_oversold:.0f})", "RSI FIRSAT"))
                elif float(rsi) >= rule.rsi_overbought:
                    checks.append(("rsi_overbought", f"RSI Aşırı Alım Bölgesi (RSI={float(rsi):.1f} >= {rule.rsi_overbought:.0f})", "RSI AŞIRI ALIM"))

            for code, headline, badge in checks:
                cd_key = f"{sym}:{code}"
                if cd_key in cooldown_map and (now_ts - float(cooldown_map[cd_key])) < cd_sec:
                    continue
                cooldown_map[cd_key] = now_ts
                triggered.append(
                    {
                        "id": f"tech:{cd_key}:{int(now_ts)}",
                        "kind": "FİYAT/TEKNİK",
                        "ticker": sym,
                        "severity": "HIGH",
                        "severity_badge": badge,
                        "title": headline,
                        "url": f"https://finance.yahoo.com/quote/{sym}.IS",
                        "summary_bullets": summarize_alert_impact(sym, "TECH", headline, f"Anlık fiyat {price:.2f} TL (%{chg_pct:+.2f})", mkt),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                )

    if triggered:
        state.setdefault("history", []).extend(
            [
                {
                    "timestamp_utc": a["timestamp_utc"],
                    "ticker": a["ticker"],
                    "kind": a["kind"],
                    "title": a["title"],
                }
                for a in triggered
            ]
        )

    return triggered
