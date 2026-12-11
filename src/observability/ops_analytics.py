"""Canlı LLMOps Gözlemlenebilirlik Analitiği & Kapalı Döngü DPO Flywheel Motoru (Plan 06).

`user_data/bist_telemetry.db` içindeki canlı çıkarım telemetrisi (`telemetry_events`)
ve kullanıcı geri bildirimlerini (`user_feedback`) analiz ederek:
1. P50 / P95 Gecikme, TTFT, Cache Hit, Hata Oranı, HallucinationGuard Geçiş Oranı
   ve 👍 Memnuniyet KPI'larını hesaplar.
2. Günlük sorgu & gecikme trendi + Sağlayıcı / Hisse dağılımı grafiklerini üretir.
3. 👎 alan veya Guard uyarısı tetikleyen kayıtları listeleyip 1 tıkla altın yanıt
   (`chosen`) ile **Unsloth DPOTrainer uyumlu JSONL** (`prompt`, `chosen`, `rejected`)
   dışa aktarır (PII ve API anahtarları otomatik maskelenir).
4. Sistem Sağlığı Matrisini (FTS5, KAP Master, FAISS, 4 Circuit Breaker) raporlar.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go

from src.config import DATA_DIR, VECTORSTORE_DIR
from src.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from src.network import KAP_API_BREAKER, MARKET_DATA_BREAKER, TCMB_API_BREAKER, TEFAS_API_BREAKER
from src.observability.telemetry import TELEMETRY_DB_PATH, _DB_LOCK, _get_conn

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
    """👎 (rating < 0) almış sorgu-yanıt çiftlerini DPO kürasyonu için getirir."""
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


def save_curated_dpo_pair(
    trace_id: str,
    prompt: str,
    chosen: str,
    rejected: str,
    category: str = "live_flywheel",
    db_path: Optional[Path] = None,
) -> bool:
    """Kürasyonu tamamlanan (prompt, chosen, rejected) DPO çiftini atomik olarak kaydeder."""
    if not (prompt.strip() and chosen.strip() and rejected.strip()):
        return False
    ts = datetime.now(timezone.utc).isoformat()
    with _DB_LOCK:
        conn = _get_conn(db_path)
        try:
            _ensure_dpo_table(conn)
            conn.execute(
                """
                INSERT INTO dpo_curated_pairs (trace_id, timestamp_utc, category, prompt, chosen, rejected)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    ts,
                    category,
                    mask_sensitive_text(prompt.strip()),
                    mask_sensitive_text(chosen.strip()),
                    mask_sensitive_text(rejected.strip()),
                ),
            )
            conn.commit()
            return True
        finally:
            conn.close()


def export_curated_dpo_jsonl(db_path: Optional[Path] = None) -> Tuple[str, int]:
    """
    Kürasyonu tamamlanmış tüm DPO çiftlerini (Unsloth `DPOTrainer` doğrudan uyumlu)
    PII-maskeli JSONL metni ve kayıt sayısı olarak döner.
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

    lines = []
    for r in rows:
        item = {
            "prompt": mask_sensitive_text(r["prompt"]),
            "chosen": mask_sensitive_text(r["chosen"]),
            "rejected": mask_sensitive_text(r["rejected"]),
            "category": r["category"] or "live_flywheel",
            "trace_id": r["trace_id"],
            "timestamp_utc": r["timestamp_utc"],
        }
        lines.append(json.dumps(item, ensure_ascii=False))
    return ("\n".join(lines) + ("\n" if lines else "")), len(lines)


def get_system_health_matrix() -> List[Dict[str, str]]:
    """FTS5, KAP Master Finansallar, Hot FAISS ve tüm Circuit Breaker'ların canlı sağlık durumunu döner."""
    rows: List[Dict[str, str]] = []

    # 1. KAP FTS5 Arşivi
    fts_path = DATA_DIR / "kap_fulltext_fts.db"
    if fts_path.exists():
        mb = fts_path.stat().st_size / (1024 * 1024)
        rows.append({"Bileşen": "📚 KAP FTS5 Tam-Metin Arşivi", "Durum": "🟢 Aktif", "Detay": f"{mb:.1f} MB (97 BIST 100 Şirketi)"})
    else:
        rows.append({"Bileşen": "📚 KAP FTS5 Tam-Metin Arşivi", "Durum": "🟡 CDN Bekleniyor", "Detay": "İlk sorguda GitHub Releases'tan iner"})

    # 2. KAP XBRL Master Finansallar
    if MASTER_FINANCIALS_PATH.exists():
        m = load_master_financials()
        s = m.get("summary", {})
        rows.append({
            "Bileşen": "🧾 KAP XBRL Master Finansallar",
            "Durum": "🟢 Aktif",
            "Detay": f"{s.get('high_confidence_companies', 0)}/{s.get('total_companies', 0)} yüksek güven ({s.get('total_company_periods', 0)} dönem)",
        })
    else:
        rows.append({"Bileşen": "🧾 KAP XBRL Master Finansallar", "Durum": "🔴 Eksik", "Detay": "scripts/extract_kap_financials.py çalıştırılmalı"})

    # 3. Hot FAISS
    faiss_idx = VECTORSTORE_DIR / "index.faiss"
    if faiss_idx.exists():
        mb_f = faiss_idx.stat().st_size / (1024 * 1024)
        rows.append({"Bileşen": "⚡ Hot FAISS Vektör İndeksi", "Durum": "🟢 Aktif", "Detay": f"{mb_f:.2f} MB (Hızlı Semantik Katman)"})
    else:
        rows.append({"Bileşen": "⚡ Hot FAISS Vektör İndeksi", "Durum": "🟡 Devre Dışı", "Detay": "FTS5 + Canlı Piyasa aktif"})

    # 4. Circuit Breakers
    for label, brk in (
        ("📈 Yahoo Finance Devre Kesici", MARKET_DATA_BREAKER),
        ("💼 TEFAS API Devre Kesici", TEFAS_API_BREAKER),
        ("📢 KAP Resmi API Devre Kesici", KAP_API_BREAKER),
        ("🏛️ TCMB Makro Devre Kesici", TCMB_API_BREAKER),
    ):
        st_name = brk.state
        badge = "🟢 CLOSED" if st_name == "CLOSED" else ("🟡 HALF_OPEN" if st_name == "HALF_OPEN" else "🔴 OPEN (Fallback)")
        rows.append({"Bileşen": label, "Durum": badge, "Detay": f"Servis: {brk.service_name}"})

    return rows


def create_llmops_latency_chart(ts_df: pd.DataFrame) -> go.Figure:
    """Günlük sorgu hacmi ve P95 gecikme trend grafiği (zoom-kilitli)."""
    fig = go.Figure()
    if not ts_df.empty:
        fig.add_trace(
            go.Bar(
                x=ts_df["day"],
                y=ts_df["requests"],
                name="Sorgu Sayısı",
                marker_color="#38BDF8",
                opacity=0.75,
                hovertemplate="<b>%{x}</b><br>Sorgu: %{y}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts_df["day"],
                y=ts_df["p95_ms"],
                name="P95 Gecikme (ms)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#F59E0B", width=2.5),
                hovertemplate="<b>%{x}</b><br>P95: %{y:,.0f} ms<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text="Günlük Sorgu Hacmi & P95 Yanıt Süresi (ms)", font=dict(size=13.5, color="#E2E8F0"), x=0.01),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.35)",
        height=320,
        margin=dict(l=45, r=50, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        yaxis=dict(title="Sorgu", fixedrange=True, gridcolor="rgba(148,163,184,0.14)"),
        yaxis2=dict(title="P95 (ms)", overlaying="y", side="right", fixedrange=True, showgrid=False),
        dragmode=False,
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font=dict(color="#F8FAFC", size=12)),
    )
    fig.update_xaxes(fixedrange=True)
    return fig
