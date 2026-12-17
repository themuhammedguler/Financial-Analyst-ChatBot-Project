"""Canlı LLMOps Gözlemlenebilirlik Analitiği & Kapalı Döngü DPO Flywheel Motoru (Plan 06).

`user_data/bist_telemetry.db` içindeki canlı çıkarım telemetrisi (`telemetry_events`)
ve kullanıcı geri bildirimlerini (`user_feedback`) analiz ederek:
1. P50 / P95 Gecikme, TTFT, Cache Hit, Hata Oranı, HallucinationGuard Geçiş Oranı
   ve Memnuniyet KPI'larını hesaplar.
2. Günlük sorgu & gecikme trendi + Sağlayıcı / Hisse dağılımı grafiklerini üretir.
3. alan veya Guard uyarısı tetikleyen kayıtları listeleyip 1 tıkla altın yanıt
   (`chosen`) ile **Unsloth DPOTrainer uyumlu JSONL** (`prompt`, `chosen`, `rejected`)
   dışa aktarır (PII ve API anahtarları otomatik maskelenir).
4. Sistem Sağlığı Matrisini (FTS5, KAP Master, FAISS, 4 Circuit Breaker) raporlar.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go

from src.core.config import DATA_DIR, VECTORSTORE_DIR
from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from src.core.network import KAP_API_BREAKER, MARKET_DATA_BREAKER, TCMB_API_BREAKER, TEFAS_API_BREAKER
from src.services.observability.telemetry import TELEMETRY_DB_PATH, _DB_LOCK, _get_conn

_PII_PATTERNS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL_MASKED]"),
    (re.compile(r"\b(?:\+90|0)?5\d{2}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}\b"), "[PHONE_MASKED]"),
    (re.compile(r"\b(?:sk-|AIza|ghp_|mg-bist-)[A-Za-z0-9_\-]{10,}\b"), "[SECRET_MASKED]"),
]


def mask_sensitive_text(text: str) -> str:
    """DPO dışa aktarımında e-posta, telefon veya API anahtarı sızıntılarını otomatik maskeler."""
    out = text or ""
    for pat, repl in _PII_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _ensure_dpo_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dpo_curated_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trace_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            category TEXT DEFAULT 'live_flywheel',
            prompt TEXT NOT NULL,
            chosen TEXT NOT NULL,
            rejected TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_dpo_trace ON dpo_curated_pairs(trace_id);")
    conn.commit()


def get_llmops_kpis(window_days: int = 30, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Son `window_days` günün kurumsal LLMOps KPI özetini döner."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            events = conn.execute(
                """
                SELECT trace_id, timestamp_utc, provider, model, ticker, ttft_ms,
                       total_latency_ms, cache_hit, status, metadata_json
                FROM telemetry_events
                WHERE timestamp_utc >= ?
                ORDER BY id DESC
                """,
                (cutoff,),
            ).fetchall()
            feedbacks = conn.execute(
                "SELECT rating, provider, timestamp_utc FROM user_feedback WHERE timestamp_utc >= ?",
                (cutoff,),
            ).fetchall()
            curated_count = conn.execute("SELECT COUNT(*) FROM dpo_curated_pairs").fetchone()[0]
        finally:
            conn.close()

    total = len(events)
    errors = sum(1 for e in events if (e["status"] or "ok") != "ok")
    cache_hits = sum(1 for e in events if e["cache_hit"])
    lats = sorted(float(e["total_latency_ms"]) for e in events if e["total_latency_ms"] is not None)
    ttfts = [float(e["ttft_ms"]) for e in events if e["ttft_ms"] is not None]

    p50_ms = round(lats[len(lats) // 2], 1) if lats else 0.0
    p95_ms = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0
    avg_ttft_ms = round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0

    # HallucinationGuard geçiş oranı (metadata_json içinde guard_passed varsa ölç)
    guard_checked = 0
    guard_passed = 0
    by_provider: Dict[str, int] = {}
    by_ticker: Dict[str, int] = {}

    for e in events:
        prov = e["provider"] or "unknown"
        by_provider[prov] = by_provider.get(prov, 0) + 1
        tk = (e["ticker"] or "").upper().strip()
        if tk and tk != "BIST":
            by_ticker[tk] = by_ticker.get(tk, 0) + 1

        meta_raw = e["metadata_json"]
        if meta_raw:
            try:
                m = json.loads(meta_raw)
                if "guard_passed" in m:
                    guard_checked += 1
                    if m["guard_passed"]:
                        guard_passed += 1
            except Exception:
                pass

    pos_fb = sum(1 for r in feedbacks if int(r["rating"]) > 0)
    neg_fb = sum(1 for r in feedbacks if int(r["rating"]) < 0)
    total_fb = pos_fb + neg_fb

    return {
        "window_days": int(window_days),
        "total_requests": total,
        "error_requests": errors,
        "error_rate_pct": round((errors / total) * 100.0, 2) if total else 0.0,
        "cache_hit_rate_pct": round((cache_hits / total) * 100.0, 1) if total else 0.0,
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "avg_ttft_ms": avg_ttft_ms,
        "guard_checked": guard_checked,
        "guard_pass_rate_pct": round((guard_passed / guard_checked) * 100.0, 1) if guard_checked else 100.0,
        "feedback_positive": pos_fb,
        "feedback_negative": neg_fb,
        "satisfaction_rate_pct": round((pos_fb / total_fb) * 100.0, 1) if total_fb else 100.0,
        "curated_dpo_pairs": int(curated_count),
        "by_provider": by_provider,
        "top_tickers": sorted(by_ticker.items(), key=lambda kv: kv[1], reverse=True)[:10],
    }


def get_latency_timeseries(window_days: int = 30, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Günlük sorgu hacmi, ortalama/P95 gecikme ve hata serisi DataFrame'i döner."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            rows = conn.execute(
                """
                SELECT substr(timestamp_utc, 1, 10) AS day, total_latency_ms, status
                FROM telemetry_events
                WHERE timestamp_utc >= ?
                ORDER BY day ASC
                """,
                (cutoff,),
            ).fetchall()
        finally:
            conn.close()

    if not rows:
        return pd.DataFrame(columns=["day", "requests", "avg_ms", "p95_ms", "errors"])

    grouped: Dict[str, List[Tuple[float, bool]]] = {}
    for r in rows:
        day = r["day"] or "unknown"
        lat = float(r["total_latency_ms"]) if r["total_latency_ms"] is not None else 0.0
        is_err = (r["status"] or "ok") != "ok"
        grouped.setdefault(day, []).append((lat, is_err))

    records = []
    for day in sorted(grouped.keys()):
        items = grouped[day]
        lats = sorted(x[0] for x in items if x[0] > 0)
        avg_v = round(sum(lats) / len(lats), 1) if lats else 0.0
        p95_v = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0
        errs = sum(1 for _, is_e in items if is_e)
        records.append({"day": day, "requests": len(items), "avg_ms": avg_v, "p95_ms": p95_v, "errors": errs})
    return pd.DataFrame(records)


def get_low_rated_or_flagged_traces(limit: int = 30, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """(rating < 0) almış sorgu-yanıt çiftlerini DPO kürasyonu için getirir."""
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            rows = conn.execute(
                """
                SELECT id, trace_id, timestamp_utc, provider, model, question, answer, comment
                FROM user_feedback
                WHERE rating < 0
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            curated_traces = {
                r[0] for r in conn.execute("SELECT DISTINCT trace_id FROM dpo_curated_pairs").fetchall()
            }
        finally:
            conn.close()

    return [
        {
            "id": r["id"],
            "trace_id": r["trace_id"],
            "timestamp_utc": r["timestamp_utc"],
            "provider": r["provider"] or "-",
            "model": r["model"] or "-",
            "question": r["question"] or "",
            "answer": r["answer"] or "",
            "comment": r["comment"] or "",
            "already_curated": r["trace_id"] in curated_traces,
        }
        for r in rows
    ]


def _upstash_dpo_creds() -> Tuple[str, str]:
    from src.core.utils import get_secret_or_env

    return (
        get_secret_or_env("UPSTASH_REDIS_REST_URL").rstrip("/"),
        get_secret_or_env("UPSTASH_REDIS_REST_TOKEN"),
    )


def _upstash_push_dpo_pair(item: Dict[str, Any]) -> None:
    """Opsiyonel Upstash Redis REST tanımlıysa DPO çiftini bulut listesine (kalıcı) yedekler."""
    url, tok = _upstash_dpo_creds()
    if not (url and tok):
        return
    try:
        import requests

        requests.post(
            f"{url}/rpush/bist_dpo_curated_pairs",
            headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
            data=json.dumps([json.dumps(item, ensure_ascii=False)], ensure_ascii=False).encode("utf-8"),
            timeout=1.5,
        )
    except Exception:
        pass


def _upstash_fetch_dpo_pairs() -> List[Dict[str, Any]]:
    """Opsiyonel Upstash Redis REST yedek listesindeki DPO çiftlerini okur."""
    url, tok = _upstash_dpo_creds()
    if not (url and tok):
        return []
    try:
        import requests

        resp = requests.get(
            f"{url}/lrange/bist_dpo_curated_pairs/0/-1",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=1.5,
        )
        if resp.status_code == 200:
            raw_list = resp.json().get("result") or []
            out: List[Dict[str, Any]] = []
            for entry in raw_list:
                try:
                    parsed = json.loads(entry) if isinstance(entry, str) else entry
                    if isinstance(parsed, dict) and parsed.get("prompt") and parsed.get("chosen"):
                        out.append(parsed)
                except Exception:
                    continue
            return out
    except Exception:
        pass
    return []


def save_curated_dpo_pair(
    trace_id: str,
    prompt: str,
    chosen: str,
    rejected: str,
    category: str = "live_flywheel",
    db_path: Optional[Path] = None,
) -> bool:
    """Kürasyonu tamamlanan (prompt, chosen, rejected) DPO çiftini atomik olarak kaydeder (+ opsiyonel Upstash yedeği)."""
    if not (prompt.strip() and chosen.strip() and rejected.strip()):
        return False
    ts = datetime.now(timezone.utc).isoformat()
    masked_p = mask_sensitive_text(prompt.strip())
    masked_c = mask_sensitive_text(chosen.strip())
    masked_r = mask_sensitive_text(rejected.strip())
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            conn.execute(
                """
                INSERT INTO dpo_curated_pairs (trace_id, timestamp_utc, category, prompt, chosen, rejected)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (trace_id, ts, category, masked_p, masked_c, masked_r),
            )
            conn.commit()
        finally:
            conn.close()
    if db_path is None:
        _upstash_push_dpo_pair(
            {
                "prompt": masked_p,
                "chosen": masked_c,
                "rejected": masked_r,
                "category": category or "live_flywheel",
                "trace_id": trace_id,
                "timestamp_utc": ts,
            }
        )
    return True


def export_curated_dpo_jsonl(db_path: Optional[Path] = None) -> Tuple[str, int]:
    """
    Kürasyonu tamamlanmış tüm DPO çiftlerini (Unsloth `DPOTrainer` doğrudan uyumlu)
    PII-maskeli JSONL metni ve kayıt sayısı olarak döner (yerel SQLite + varsa Upstash birleşik).
    """
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            rows = conn.execute(
                "SELECT trace_id, timestamp_utc, category, prompt, chosen, rejected FROM dpo_curated_pairs ORDER BY id ASC"
            ).fetchall()
        finally:
            conn.close()

    items: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()
    for r in rows:
        item = {
            "prompt": mask_sensitive_text(r["prompt"]),
            "chosen": mask_sensitive_text(r["chosen"]),
            "rejected": mask_sensitive_text(r["rejected"]),
            "category": r["category"] or "live_flywheel",
            "trace_id": r["trace_id"],
            "timestamp_utc": r["timestamp_utc"],
        }
        k = (item["trace_id"], item["prompt"][:80])
        if k not in seen_keys:
            seen_keys.add(k)
            items.append(item)

    if db_path is None:
        for remote_item in _upstash_fetch_dpo_pairs():
            rk = (str(remote_item.get("trace_id", "")), str(remote_item.get("prompt", ""))[:80])
            if rk not in seen_keys:
                seen_keys.add(rk)
                items.append(
                    {
                        "prompt": mask_sensitive_text(str(remote_item.get("prompt", ""))),
                        "chosen": mask_sensitive_text(str(remote_item.get("chosen", ""))),
                        "rejected": mask_sensitive_text(str(remote_item.get("rejected", ""))),
                        "category": str(remote_item.get("category") or "live_flywheel"),
                        "trace_id": str(remote_item.get("trace_id", "")),
                        "timestamp_utc": str(remote_item.get("timestamp_utc", "")),
                    }
                )

    lines = [json.dumps(it, ensure_ascii=False) for it in items]
    return ("\n".join(lines) + ("\n" if lines else "")), len(lines)


def list_curated_dpo_pairs(limit: int = 50, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Kürasyonu yapılmış DPO çiftlerini yönetim/önizleme için en yeniden eskiye döner."""
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            rows = conn.execute(
                """
                SELECT id, trace_id, timestamp_utc, category, prompt, chosen, rejected
                FROM dpo_curated_pairs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        finally:
            conn.close()
    return [dict(r) for r in rows]


def delete_curated_dpo_pair(pair_id: int, db_path: Optional[Path] = None) -> bool:
    """Belirtilen ID'deki DPO çiftini veritabanından siler."""
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            cur = conn.execute("DELETE FROM dpo_curated_pairs WHERE id = ?", (int(pair_id),))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def get_recent_traces(
    limit: int = 100,
    window_days: int = 30,
    provider_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    ticker_filter: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """LangSmith tarzı Canlı Trace Gezgini için filtrelenebilir son sorgu izlerini döner."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            rows = conn.execute(
                """
                SELECT trace_id, timestamp_utc, provider, model, ticker,
                       ttft_ms, total_latency_ms, cache_hit, status, metadata_json
                FROM telemetry_events
                WHERE timestamp_utc >= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (cutoff, max(1, int(limit) * 2)),
            ).fetchall()
        finally:
            conn.close()

    records: List[Dict[str, Any]] = []
    pf = (provider_filter or "").strip().lower()
    sf = (status_filter or "").strip().lower()
    tf = (ticker_filter or "").strip().upper()

    for r in rows:
        prov = str(r["provider"] or "unknown")
        stat = str(r["status"] or "ok")
        tkr = str(r["ticker"] or "BIST").upper()
        if pf and pf != "tümü" and prov.lower() != pf:
            continue
        if sf and sf != "tümü" and stat.lower() != sf:
            continue
        if tf and tf not in tkr:
            continue

        guard_lbl = "—"
        if r["metadata_json"]:
            try:
                m = json.loads(r["metadata_json"])
                if "guard_passed" in m:
                    guard_lbl = "Geçti" if m["guard_passed"] else "Uyarı"
            except Exception:
                pass

        records.append({
            "Zaman (UTC)": str(r["timestamp_utc"] or "")[:19].replace("T", " "),
            "Trace ID": str(r["trace_id"] or "")[:12],
            "Sağlayıcı": prov,
            "Model": str(r["model"] or "-"),
            "Hisse": tkr,
            "TTFT (ms)": round(float(r["ttft_ms"]), 0) if r["ttft_ms"] is not None else None,
            "Toplam (ms)": round(float(r["total_latency_ms"]), 0) if r["total_latency_ms"] is not None else None,
            "Cache": "Hit" if r["cache_hit"] else "Miss",
            "Guard": guard_lbl,
            "Durum": "OK" if stat == "ok" else f"{stat}",
        })
        if len(records) >= int(limit):
            break

    return pd.DataFrame(records)


def get_provider_performance_breakdown(window_days: int = 30, db_path: Optional[Path] = None) -> pd.DataFrame:
    """Sağlayıcı bazlı sorgu adedi, ortalama/P95 gecikme, TTFT, Cache ve hata oranı karşılaştırması."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            rows = conn.execute(
                """
                SELECT provider, ttft_ms, total_latency_ms, cache_hit, status
                FROM telemetry_events
                WHERE timestamp_utc >= ?
                """,
                (cutoff,),
            ).fetchall()
        finally:
            conn.close()

    if not rows:
        return pd.DataFrame(columns=["Sağlayıcı", "Sorgu", "Ort. Süre (ms)", "P95 (ms)", "Ort. TTFT (ms)", "Cache Hit (%)", "Hata (%)"])

    buckets: Dict[str, List[Any]] = {}
    for r in rows:
        p = str(r["provider"] or "unknown")
        buckets.setdefault(p, []).append(r)

    out_rows = []
    for prov, items in sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        n = len(items)
        lats = sorted(float(x["total_latency_ms"]) for x in items if x["total_latency_ms"] is not None)
        ttfts = [float(x["ttft_ms"]) for x in items if x["ttft_ms"] is not None]
        errs = sum(1 for x in items if (x["status"] or "ok") != "ok")
        hits = sum(1 for x in items if x["cache_hit"])
        avg_lat = round(sum(lats) / len(lats), 1) if lats else 0.0
        p95_lat = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0
        avg_ttft = round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0
        out_rows.append({
            "Sağlayıcı": prov,
            "Sorgu": n,
            "Ort. Süre (ms)": avg_lat,
            "P95 (ms)": p95_lat,
            "Ort. TTFT (ms)": avg_ttft,
            "Cache Hit (%)": round((hits / n) * 100.0, 1),
            "Hata (%)": round((errs / n) * 100.0, 2),
        })
    return pd.DataFrame(out_rows)


def get_latency_sla_buckets(window_days: int = 30, db_path: Optional[Path] = None) -> Dict[str, int]:
    """Yanıt sürelerini SLA performans bantlarına (<1sn, 1-3sn, 3-8sn, >8sn) böler."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, int(window_days)))).isoformat()
    buckets = {
        "< 1 sn (Anlık)": 0,
        "1–3 sn (İdeal)": 0,
        "3–8 sn (Orta)": 0,
        "> 8 sn (Cold-Start)": 0,
    }
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            rows = conn.execute(
                "SELECT total_latency_ms FROM telemetry_events WHERE timestamp_utc >= ? AND total_latency_ms IS NOT NULL",
                (cutoff,),
            ).fetchall()
        finally:
            conn.close()

    for r in rows:
        ms = float(r["total_latency_ms"])
        if ms < 1000.0:
            buckets["< 1 sn (Anlık)"] += 1
        elif ms < 3000.0:
            buckets["1–3 sn (İdeal)"] += 1
        elif ms < 8000.0:
            buckets["3–8 sn (Orta)"] += 1
        else:
            buckets["> 8 sn (Cold-Start)"] += 1
    return buckets


def get_system_health_matrix() -> List[Dict[str, str]]:
    """Tek gerçek kaynak (`health_contract.build_health_payload`) üzerinden Türkçe UI sağlık matrisi döner."""
    from src.services.observability.health_contract import build_health_payload

    payload = build_health_payload(include_live_checks=False)
    status_tr = {
        "ok": "Aktif",
        "standby": "Hazır (Beklemede)",
        "degraded": "Yedek / Kısmi",
        "offline": "Devre Dışı",
        "error": "Hata / Sigorta Attı",
    }
    rows: List[Dict[str, str]] = []
    for comp in payload.get("components", []):
        cid = str(comp.get("id", ""))
        st_code = str(comp.get("status", "offline")).lower()
        if cid.endswith("_breaker"):
            badge = (
                "Sağlıklı (Normal)"
                if st_code == "ok"
                else ("Test Ediliyor" if st_code == "degraded" else "Sigorta Attı (Yedek)")
            )
        elif cid == "mg_llm" and st_code == "standby":
            badge = "MG LLM Bulut (7/24 Hazır)"
        elif cid == "mg_llm" and st_code == "offline":
            badge = "MG LLM Aktif Değil"
        else:
            badge = status_tr.get(st_code, st_code.upper())
        rows.append(
            {
                "Bileşen": str(comp.get("name", cid)),
                "Durum": badge,
                "Detay": str(comp.get("detail", "-")),
            }
        )
    return rows


def create_llmops_latency_chart(ts_df: pd.DataFrame) -> go.Figure:
    """Günlük sorgu hacmi (tam sayı eksen) ve Ortalama/P95 yanıt süresi (saniye, SI 'k' ön eki kapalı)."""
    fig = go.Figure()
    max_req = 4
    max_sec = 5.0
    if not ts_df.empty:
        req_vals = [int(v) for v in ts_df["requests"].tolist()]
        avg_ms_vals = [float(v) for v in ts_df["avg_ms"].tolist()]
        p95_ms_vals = [float(v) for v in ts_df["p95_ms"].tolist()]
        avg_sec_vals = [round(v / 1000.0, 2) for v in avg_ms_vals]
        p95_sec_vals = [round(v / 1000.0, 2) for v in p95_ms_vals]

        max_req = max(4, max(req_vals) + 1)
        peak_sec = max(p95_sec_vals + avg_sec_vals) if (p95_sec_vals or avg_sec_vals) else 0.0
        max_sec = max(4.0, math.ceil(peak_sec * 1.25))

        fig.add_trace(
            go.Bar(
                x=ts_df["day"],
                y=req_vals,
                name="Sorgu Sayısı",
                marker_color="rgba(187, 113, 37, 0.72)",
                marker_line=dict(color="#D68C45", width=1),
                width=0.38 if len(ts_df) <= 3 else None,
                hovertemplate="<b>%{x}</b><br>Sorgu: %{y:d} adet<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts_df["day"],
                y=avg_sec_vals,
                customdata=avg_ms_vals,
                name="Ortalama Süre (sn)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#7FA665", width=2, dash="dot"),
                marker=dict(size=7),
                hovertemplate="<b>%{x}</b><br>Ort: %{y:.2f} sn (%{customdata:,.0f} ms)<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts_df["day"],
                y=p95_sec_vals,
                customdata=p95_ms_vals,
                name="P95 Süre (sn)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#D49B4B", width=2.6),
                marker=dict(size=8),
                hovertemplate="<b>%{x}</b><br>P95: %{y:.2f} sn (%{customdata:,.0f} ms)<extra></extra>",
            )
        )
    else:
        fig.add_annotation(
            text="Seçilen zaman aralığında henüz sorgu telemetrisi kaydedilmedi.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color="#9B968D"),
        )

    req_dtick = 1 if max_req <= 10 else max(1, math.ceil(max_req / 5))
    fig.update_layout(
        title=dict(text="Günlük Sorgu Hacmi · Ortalama & P95 Yanıt Süresi (sn)", font=dict(size=13.5, color="#F2EFE9"), x=0.01, y=0.97),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25,0.42)",
        height=340,
        margin=dict(l=46, r=58, t=72, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        yaxis=dict(
            title="Sorgu (Adet)",
            fixedrange=True,
            rangemode="tozero",
            range=[0, max_req],
            dtick=req_dtick,
            tickformat="d",
            gridcolor="rgba(188, 228, 229,0.12)",
        ),
        yaxis2=dict(
            title="Yanıt Süresi (sn)",
            overlaying="y",
            side="right",
            fixedrange=True,
            rangemode="tozero",
            range=[0, max_sec],
            ticksuffix=" sn",
            exponentformat="none",
            separatethousands=True,
            showgrid=False,
        ),
        dragmode=False,
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    fig.update_xaxes(fixedrange=True, type="category")
    return fig


def create_provider_donut_chart(by_provider: Dict[str, int]) -> go.Figure:
    """Sağlayıcı (MG LLM vs Gemini vb.) kullanım payı halka grafiği (zoom-kilitli)."""
    fig = go.Figure()
    palette = ["#D68C45", "#BCE4E5", "#A3C586", "#B59392", "#C85A4A"]
    if by_provider:
        labels = list(by_provider.keys())
        values = [int(by_provider[k]) for k in labels]
        fig.add_trace(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=palette[: len(labels)], line=dict(color="#161C15", width=2)),
                textinfo="label+percent",
                textfont=dict(size=11.5, color="#F2EFE9"),
                hovertemplate="<b>%{label}</b><br>Sorgu: %{value} (%{percent})<extra></extra>",
            )
        )
    else:
        fig.add_annotation(
            text="Veri yok", xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=12, color="#9B968D"),
        )
    fig.update_layout(
        title=dict(text="Sağlayıcı Dağılımı", font=dict(size=13, color="#F2EFE9"), x=0.02, y=0.96),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=270,
        margin=dict(l=16, r=16, t=46, b=16),
        showlegend=False,
        dragmode=False,
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    return fig


def create_top_tickers_bar_chart(top_tickers: List[Tuple[str, int]]) -> go.Figure:
    """En çok sorgulanan BIST hisseleri yatay çubuk grafiği (tam sayı eksen, zoom-kilitli)."""
    fig = go.Figure()
    max_x = 4
    if top_tickers:
        rev = list(reversed(top_tickers[:8]))
        x_vals = [int(v) for _, v in rev]
        max_x = max(4, max(x_vals) + 1)
        fig.add_trace(
            go.Bar(
                x=x_vals,
                y=[str(k) for k, _ in rev],
                orientation="h",
                marker=dict(color="#D68C45", line=dict(color="#9A5A1C", width=1)),
                text=[str(v) for v in x_vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#E5E0D7", size=11),
                hovertemplate="<b>%{y}</b><br>Sorgu: %{x:d} adet<extra></extra>",
            )
        )
    else:
        fig.add_annotation(
            text="Henüz hisse sorgusu yok", xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=12, color="#9B968D"),
        )
    x_dtick = 1 if max_x <= 10 else max(1, math.ceil(max_x / 5))
    fig.update_layout(
        title=dict(text="En Çok Analiz Edilen BIST Hisseleri", font=dict(size=13, color="#F2EFE9"), x=0.02, y=0.96),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25,0.35)",
        height=270,
        margin=dict(l=56, r=32, t=46, b=28),
        xaxis=dict(fixedrange=True, rangemode="tozero", range=[0, max_x], dtick=x_dtick, tickformat="d", gridcolor="rgba(188, 228, 229,0.12)", title=""),
        yaxis=dict(fixedrange=True, title=""),
        dragmode=False,
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    return fig


def create_sla_buckets_chart(buckets: Dict[str, int]) -> go.Figure:
    """Yanıt süresi SLA bantları dağılım grafiği (tam sayı eksen, zoom-kilitli)."""
    fig = go.Figure()
    labels = list(buckets.keys())
    vals = [int(buckets[k]) for k in labels]
    colors = ["#7FA665", "#D68C45", "#D49B4B", "#C85A4A"]
    max_y = max(4, (max(vals) + 1) if vals else 4)
    if sum(vals) > 0:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=vals,
                marker_color=colors[: len(labels)],
                text=[str(v) for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color="#E5E0D7", size=11),
                hovertemplate="<b>%{x}</b><br>Sorgu: %{y:d} adet<extra></extra>",
            )
        )
    else:
        fig.add_annotation(
            text="Gecikme verisi bekleniyor", xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=12, color="#9B968D"),
        )
    y_dtick = 1 if max_y <= 10 else max(1, math.ceil(max_y / 5))
    fig.update_layout(
        title=dict(text="Yanıt Süresi SLA Bant Dağılımı", font=dict(size=13, color="#F2EFE9"), x=0.02, y=0.96),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25,0.35)",
        height=270,
        margin=dict(l=40, r=18, t=46, b=36),
        xaxis=dict(fixedrange=True, tickfont=dict(size=10.5)),
        yaxis=dict(fixedrange=True, rangemode="tozero", range=[0, max_y], dtick=y_dtick, tickformat="d", gridcolor="rgba(188, 228, 229,0.12)"),
        dragmode=False,
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    return fig
