"""ControlCenter Uyumlu Sistem Sağlığı, Zero-PII Telemetri ve Kontrol Düzlemi Sözleşmesi.

Bu modül, `themuhammedguler/ControlCenter` platformunun beklediği tüm gözlemlenebilirlik
sözleşmelerini (`docs/observability-contract.md`) tek bir hafif, yan etkisiz ve
sıfır GPU uyandırma (zero-wakeup) garantili katmanda birleştirir:

1. `build_health_payload()` — FastAPI `GET /health`, Streamlit `?mode=health` ve
   GitHub Actions `reports/health_snapshot.json` (`github_json_artifact` probe) için
   ortak durum, bağımlılık haritası ve sayısal sağlık metrikleri.
2. `build_observability_summary()` — FastAPI `GET /api/v1/observability/summary` için
   Zero-PII / Zero-Secret toplu LLMOps performans özeti.
3. `render_controlcenter_prometheus_metrics()` — FastAPI `GET /metrics` için
   ControlCenter'ın `metric_prefixes: [http_, rag_, llm_, kap_]` filtresiyle %100 uyumlu
   Prometheus metin metrikleri (+ geriye dönük `bist_llm_*` uyumluluğu).
4. `reset_all_circuit_breakers()` & `clear_runtime_caches()` — Yetkili uzaktan
   iyileştirme (self-healing) kontrol aksiyonları.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from src.core.config import DATA_DIR, REPORTS_DIR, ROOT_DIR, VECTORSTORE_DIR
from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from src.core.network import (
    KAP_API_BREAKER,
    MARKET_DATA_BREAKER,
    TCMB_API_BREAKER,
    TEFAS_API_BREAKER,
)
from src.services.observability.ops_analytics import get_llmops_kpis
from src.services.observability.telemetry import TELEMETRY_DB_PATH, get_telemetry_summary

APP_SEMVER = "2.3.0"
HEALTH_SNAPSHOT_PATH = REPORTS_DIR / "health_snapshot.json"
WEEKLY_EVAL_GATE_PATH = REPORTS_DIR / "weekly_eval_gate.json"

_HEALTHY_STATUSES = {"ok", "standby"}
_DEGRADED_STATUSES = {"degraded", "offline"}
_ERROR_STATUSES = {"error", "down"}


from src.core.utils import has_secret_or_env as _has_env_or_secret


def get_app_version() -> str:
    """Semver + varsa kısa Git SHA bilgisini dış süreç (subprocess) açmadan okur."""
    sha = os.getenv("GITHUB_SHA", "").strip()[:7]
    if not sha:
        head_file = ROOT_DIR / ".git" / "HEAD"
        try:
            if head_file.exists():
                head_txt = head_file.read_text(encoding="utf-8").strip()
                if head_txt.startswith("ref:"):
                    ref_rel = head_txt.split(":", 1)[1].strip()
                    ref_path = ROOT_DIR / ".git" / ref_rel
                    if ref_path.exists():
                        sha = ref_path.read_text(encoding="utf-8").strip()[:7]
                elif len(head_txt) >= 7:
                    sha = head_txt[:7]
        except Exception:
            sha = ""
    return f"{APP_SEMVER}+{sha}" if sha else APP_SEMVER


def _read_eval_gate_score() -> Optional[float]:
    if not WEEKLY_EVAL_GATE_PATH.exists():
        return None
    try:
        payload = json.loads(WEEKLY_EVAL_GATE_PATH.read_text(encoding="utf-8"))
        for key in ("overall_score", "average_score", "score", "pass_rate"):
            val = payload.get(key)
            if isinstance(val, (int, float)):
                return round(float(val), 4)
        summary = payload.get("summary")
        if isinstance(summary, dict):
            for key in ("overall_score", "average_score", "score", "pass_rate"):
                val = summary.get(key)
                if isinstance(val, (int, float)):
                    return round(float(val), 4)
    except Exception:
        return None
    return None


def _run_lightweight_live_probes(timeout_sec: float = 6.0) -> List[Dict[str, Any]]:
    """Yalnızca açıkça istendiğinde (CLI/Workflow) dış veri erişimini hafifçe doğrular.

    Önemli: Modal GPU endpoint'ine ASLA istek atmaz ($0.00 boşta GPU maliyeti garantisi).
    """
    targets: Tuple[Tuple[str, str, str], ...] = (
        (
            "live_yahoo_finance",
            "Yahoo Finance Canlı Erişim",
            "https://query1.finance.yahoo.com/v8/finance/chart/XU100.IS?range=5d&interval=1d",
        ),
        (
            "live_kap_portal",
            "KAP Resmi Portal Erişim",
            "https://www.kap.org.tr/tr/",
        ),
        (
            "live_streamlit_cloud",
            "Streamlit Cloud Container",
            "https://financial-analyst-chatbot-project.streamlit.app/_stcore/health",
        ),
    )
    results: List[Dict[str, Any]] = []
    headers = {"User-Agent": "FinancialAnalyst-HealthProbe/1.0"}
    for comp_id, name, url in targets:
        t0 = time.perf_counter()
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_sec)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                results.append(
                    {
                        "id": comp_id,
                        "name": name,
                        "status": "ok",
                        "critical": False,
                        "detail": f"HTTP 200 ({lat_ms} ms)",
                        "latency_ms": lat_ms,
                    }
                )
            else:
                results.append(
                    {
                        "id": comp_id,
                        "name": name,
                        "status": "degraded",
                        "critical": False,
                        "detail": f"HTTP {resp.status_code} ({lat_ms} ms)",
                        "latency_ms": lat_ms,
                    }
                )
        except Exception as exc:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            results.append(
                {
                    "id": comp_id,
                    "name": name,
                    "status": "degraded",
                    "critical": False,
                    "detail": f"Erişim hatası: {type(exc).__name__} ({lat_ms} ms)",
                    "latency_ms": lat_ms,
                }
            )
    return results


def build_health_payload(
    *,
    include_live_checks: bool = False,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """ControlCenter `observability-contract.md` ile tam uyumlu derin sağlık yükü üretir.

    - Yan etkisiz ve hızlıdır (<150 ms, `include_live_checks=False` iken).
    - Modal Serverless GPU'yu ASLA uyandırmaz (`check_live=False`).
    - Sıfır PII / Sıfır gizli anahtar sızıntısı garantisi taşır.
    """
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    components: List[Dict[str, Any]] = []
    metrics: Dict[str, float] = {}
    data_cutoff_date = now_dt.strftime("%Y-%m-%d")

    # 1. KAP XBRL Master Finansallar (KRİTİK)
    kap_companies = 0
    kap_high_conf = 0
    kap_periods = 0
    if MASTER_FINANCIALS_PATH.exists():
        try:
            master = load_master_financials()
            summary = master.get("summary", {})
            kap_companies = int(summary.get("total_companies", 0))
            kap_high_conf = int(summary.get("high_confidence_companies", 0))
            kap_periods = int(summary.get("total_company_periods", 0))
            gen_at = str(master.get("generated_at", "") or "").strip()
            if len(gen_at) >= 10:
                data_cutoff_date = gen_at[:10]
            comp_status = "ok" if kap_companies >= 80 else ("degraded" if kap_companies > 0 else "error")
            components.append(
                {
                    "id": "kap_xbrl_master",
                    "name": "KAP XBRL Master Finansallar",
                    "status": comp_status,
                    "critical": True,
                    "detail": f"{kap_high_conf}/{kap_companies} yüksek güven ({kap_periods} dönem)",
                }
            )
        except Exception as exc:
            components.append(
                {
                    "id": "kap_xbrl_master",
                    "name": "KAP XBRL Master Finansallar",
                    "status": "error",
                    "critical": True,
                    "detail": f"Okuma hatası: {type(exc).__name__}",
                }
            )
    else:
        components.append(
            {
                "id": "kap_xbrl_master",
                "name": "KAP XBRL Master Finansallar",
                "status": "error",
                "critical": True,
                "detail": "kap_financials_master.json bulunamadı",
            }
        )

    # 2. Temel Analiz JSON Raporları (KRİTİK)
    report_files = list(REPORTS_DIR.glob("*_latest.json")) if REPORTS_DIR.exists() else []
    report_count = len(report_files)
    rep_status = "ok" if report_count >= 80 else ("degraded" if report_count > 0 else "error")
    components.append(
        {
            "id": "fundamental_reports",
            "name": "BIST 100 Temel Analiz Raporları",
            "status": rep_status,
            "critical": True,
            "detail": f"{report_count} adet güncel şirket raporu (*_latest.json)",
        }
    )

    # 3. Hot FAISS Vektör İndeksi
    faiss_idx = VECTORSTORE_DIR / "index.faiss"
    faiss_mb = 0.0
    if faiss_idx.exists():
        faiss_mb = round(faiss_idx.stat().st_size / (1024 * 1024), 2)
        components.append(
            {
                "id": "hot_faiss",
                "name": "Hot FAISS Vektör İndeksi",
                "status": "ok",
                "critical": False,
                "detail": f"{faiss_mb:.2f} MB semantik katman hazır",
            }
        )
    else:
        components.append(
            {
                "id": "hot_faiss",
                "name": "Hot FAISS Vektör İndeksi",
                "status": "degraded",
                "critical": False,
                "detail": "index.faiss yok (FTS5 + Canlı Piyasa yedekte)",
            }
        )

    # 4. KAP FTS5 Tam-Metin Arşivi (Bulutta CDN'den lazy-download edildiği için yoksa standby)
    fts_path = DATA_DIR / "kap_fulltext_fts.db"
    fts_mb = 0.0
    if fts_path.exists():
        fts_mb = round(fts_path.stat().st_size / (1024 * 1024), 1)
        components.append(
            {
                "id": "kap_fts5",
                "name": "KAP FTS5 Tam-Metin Arşivi",
                "status": "ok",
                "critical": False,
                "detail": f"{fts_mb:.1f} MB tam-metin indeksi aktif",
            }
        )
    else:
        components.append(
            {
                "id": "kap_fts5",
                "name": "KAP FTS5 Tam-Metin Arşivi",
                "status": "standby",
                "critical": False,
                "detail": "CDN lazy-load modunda (ilk sorguda iner)",
            }
        )

    # 5. MG LLM Çıkarım Motoru (ZERO-WAKEUP: check_live=False)
    mg_status = "offline"
    mg_detail = "Yapılandırılmadı veya kapalı"
    try:
        from src.core.llm_provider import LLMProviderHub

        mg_st = LLMProviderHub.get_mg_llm_schedule_status(check_live=False)
        mg_mode = str(mg_st.get("mode", "")).strip().lower()
        is_online = bool(mg_st.get("is_server_online"))
        badge = str(mg_st.get("status_badge", ""))
        ping_msg = str(mg_st.get("ping_message") or mg_st.get("active_window_str") or "")
        if is_online and mg_mode == "modal_serverless":
            mg_status = "standby"
            mg_detail = ping_msg or "Modal Serverless L4 hazır (boşta $0)"
        elif is_online:
            mg_status = "ok"
            mg_detail = ping_msg or badge or "MG LLM çevrimiçi"
        else:
            mg_status = "offline"
            mg_detail = ping_msg or badge or "MG LLM kapalı (Gemini yedeği aktif)"
    except ModuleNotFoundError:
        modal_url = os.getenv("MG_LLM_MODAL_URL", "").strip()
        gw_url = os.getenv("MG_LLM_GATEWAY_URL", "").strip()
        if modal_url:
            mg_status = "standby"
            mg_detail = "Modal Serverless L4 yapılandırıldı (hafif probe · boşta $0)"
        elif gw_url:
            mg_status = "standby"
            mg_detail = "MG LLM Gateway adresi yapılandırıldı (hafif probe)"
        else:
            mg_status = "offline"
            mg_detail = "MG_LLM_MODAL_URL / GATEWAY_URL tanımlı değil (Gemini yedeği aktif)"
    except Exception as exc:
        mg_status = "degraded"
        mg_detail = f"Sağlayıcı durumu okunamadı: {type(exc).__name__}"

    components.append(
        {
            "id": "mg_llm",
            "name": "MG LLM Çıkarım Motoru",
            "status": mg_status,
            "critical": False,
            "detail": mg_detail,
        }
    )

    # 6. Gemini Bulut LLM Yedeği
    gemini_ok = _has_env_or_secret("GOOGLE_API_KEY")
    components.append(
        {
            "id": "gemini_api",
            "name": "Gemini LLM Sağlayıcısı",
            "status": "ok" if gemini_ok else "offline",
            "critical": False,
            "detail": "GOOGLE_API_KEY yapılandırıldı" if gemini_ok else "GOOGLE_API_KEY ortam değişkeni yok",
        }
    )

    # 7. Telegram 7/24 Alarm Botu
    tg_ok = _has_env_or_secret("TELEGRAM_BOT_TOKEN") and _has_env_or_secret("TELEGRAM_CHAT_ID")
    components.append(
        {
            "id": "telegram_bot",
            "name": "Telegram 7/24 Alarm Botu",
            "status": "ok" if tg_ok else "offline",
            "critical": False,
            "detail": "Bot token ve hedef sohbet hazır" if tg_ok else "TELEGRAM_BOT_TOKEN / CHAT_ID eksik",
        }
    )

    # 8. TCMB EVDS3 Makro API
    evds_ok = _has_env_or_secret("TCMB_EVDS_API_KEY")
    components.append(
        {
            "id": "tcmb_evds3",
            "name": "TCMB EVDS3 Makro API",
            "status": "ok" if evds_ok else "degraded",
            "critical": False,
            "detail": "Canlı EVDS3 anahtarı aktif" if evds_ok else "Yedek makro profili aktif",
        }
    )

    # 9. 24 Saatlik Niteliksel Önbellek
    qc_entries = 0
    try:
        from src.ai.rag.qualitative_cache import get_qualitative_cache_stats

        qc = get_qualitative_cache_stats()
        qc_entries = int(qc.get("active_entries", 0))
        components.append(
            {
                "id": "qualitative_cache",
                "name": "24s Hisse Niteliksel Önbelleği",
                "status": "ok",
                "critical": False,
                "detail": f"{qc_entries} hisse sıcak ({qc.get('backend', 'sqlite')})",
            }
        )
    except Exception as exc:
        components.append(
            {
                "id": "qualitative_cache",
                "name": "24s Hisse Niteliksel Önbelleği",
                "status": "degraded",
                "critical": False,
                "detail": f"İstatistik okunamadı: {type(exc).__name__}",
            }
        )

    # 10. Telemetri & DPO SQLite (WAL)
    target_db = Path(db_path) if db_path is not None else TELEMETRY_DB_PATH
    if target_db.exists():
        kb_t = round(target_db.stat().st_size / 1024.0, 1)
        components.append(
            {
                "id": "telemetry_db",
                "name": "Telemetri & DPO SQLite (WAL)",
                "status": "ok",
                "critical": False,
                "detail": f"{kb_t:.1f} KB aktif",
            }
        )
    else:
        components.append(
            {
                "id": "telemetry_db",
                "name": "Telemetri & DPO SQLite (WAL)",
                "status": "standby",
                "critical": False,
                "detail": "İlk sorguda otomatik oluşturulacak",
            }
        )

    # 11. Dış Servis Devre Kesicileri (4 Adet)
    open_breakers = 0
    for comp_id, name, breaker in (
        ("yahoo_breaker", "Yahoo Finance Devre Kesici", MARKET_DATA_BREAKER),
        ("tefas_breaker", "TEFAS API Devre Kesici", TEFAS_API_BREAKER),
        ("kap_breaker", "KAP Resmi API Devre Kesici", KAP_API_BREAKER),
        ("tcmb_breaker", "TCMB Makro Devre Kesici", TCMB_API_BREAKER),
    ):
        st_name = breaker.state
        if st_name == "CLOSED":
            b_status = "ok"
            b_detail = f"Normal (CLOSED · {breaker.service_name})"
        elif st_name == "HALF_OPEN":
            b_status = "degraded"
            b_detail = f"Kurtarma testinde (HALF_OPEN · {breaker.service_name})"
        else:
            b_status = "error"
            b_detail = f"Sigorta attı, yedek aktif (OPEN · {breaker.service_name})"
            open_breakers += 1
        components.append(
            {
                "id": comp_id,
                "name": name,
                "status": b_status,
                "critical": False,
                "detail": b_detail,
            }
        )

    # 12. Opsiyonel Canlı Ağ Kontrolleri (Yalnızca CLI / Workflow tanılama modunda)
    if include_live_checks:
        components.extend(_run_lightweight_live_probes())

    # Genel Durum Hesabı (ControlCenter sözleşmesi: "ok" | "degraded" | "error")
    dependencies: Dict[str, str] = {c["id"]: c["status"] for c in components}
    has_critical_error = any(c["critical"] and c["status"] in _ERROR_STATUSES for c in components)
    has_any_degraded = any(
        (c["critical"] and c["status"] not in _HEALTHY_STATUSES)
        or (c["id"].endswith("_breaker") and c["status"] != "ok")
        or (c["id"] == "hot_faiss" and c["status"] != "ok")
        for c in components
    )

    if has_critical_error:
        overall_status = "error"
    elif has_any_degraded:
        overall_status = "degraded"
    else:
        overall_status = "ok"

    healthy_count = sum(1 for c in components if c["status"] in _HEALTHY_STATUSES)
    degraded_count = sum(1 for c in components if c["status"] == "degraded")
    offline_count = sum(1 for c in components if c["status"] == "offline")
    error_count = sum(1 for c in components if c["status"] in _ERROR_STATUSES)
    total_count = len(components)
    health_score_pct = round((healthy_count / total_count) * 100.0, 1) if total_count else 0.0

    # ControlCenter GithubJsonArtifactProbe -> details["model_metrics"] ile otomatik uyumlu sayısal özet
    metrics = {
        "health_score_pct": health_score_pct,
        "healthy_components": float(healthy_count),
        "total_components": float(total_count),
        "kap_xbrl_companies": float(kap_companies),
        "kap_high_confidence_companies": float(kap_high_conf),
        "kap_company_periods": float(kap_periods),
        "fundamental_reports_count": float(report_count),
        "faiss_index_mb": float(faiss_mb),
        "fts5_archive_mb": float(fts_mb),
        "qualitative_cache_entries": float(qc_entries),
        "open_circuit_breakers": float(open_breakers),
    }
    eval_score = _read_eval_gate_score()
    if eval_score is not None:
        metrics["eval_gate_score"] = eval_score

    return {
        "status": overall_status,
        "service": "financial-analyst-chatbot",
        "version": get_app_version(),
        "created_at": now_iso,
        "checked_at": now_iso,
        "data_cutoff_date": data_cutoff_date,
        "summary": {
            "healthy": healthy_count,
            "degraded": degraded_count,
            "offline": offline_count,
            "error": error_count,
            "total": total_count,
            "health_score_pct": health_score_pct,
        },
        "dependencies": dependencies,
        "components": components,
        "metrics": metrics,
    }


def build_observability_summary(
    *,
    window_days: int = 7,
    db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """ControlCenter `metrics_url` (`/api/v1/observability/summary`) için Zero-PII özet."""
    base = get_telemetry_summary(db_path=db_path)
    kpis = get_llmops_kpis(window_days=window_days, db_path=db_path)
    health = build_health_payload(include_live_checks=False, db_path=db_path)

    return {
        "service": "financial-analyst-chatbot",
        "version": health["version"],
        "status": health["status"],
        "generated_at": health["checked_at"],
        "window_days": int(window_days),
        # Geriye dönük uyumlu alanlar
        "total_requests": base["total_requests"],
        "error_requests": base["error_requests"],
        "error_rate": base["error_rate"],
        "cache_hits": base["cache_hits"],
        "cache_hit_rate": base["cache_hit_rate"],
        "avg_latency_ms": base["avg_latency_ms"],
        "p50_latency_ms": kpis["p50_latency_ms"],
        "p95_latency_ms": kpis["p95_latency_ms"] or base["p95_latency_ms"],
        "avg_ttft_ms": kpis["avg_ttft_ms"] or base["avg_ttft_ms"],
        "guard_checked": kpis["guard_checked"],
        "guard_pass_rate_pct": kpis["guard_pass_rate_pct"],
        "feedback_positive": base["feedback_positive"],
        "feedback_negative": base["feedback_negative"],
        "satisfaction_rate_pct": kpis["satisfaction_rate_pct"],
        "curated_dpo_pairs": kpis["curated_dpo_pairs"],
        "by_provider": base["by_provider"],
        "dependencies": health["dependencies"],
        "health_summary": health["summary"],
        "metrics": health["metrics"],
    }


def render_controlcenter_prometheus_metrics(db_path: Optional[Path] = None) -> str:
    """ControlCenter `metric_prefixes: [http_, rag_, llm_, kap_]` ile %100 uyumlu Prometheus çıktısı."""
    summary = build_observability_summary(window_days=7, db_path=db_path)
    m = summary["metrics"]
    deps = summary["dependencies"]

    status_up = 1 if summary["status"] == "ok" else (0.5 if summary["status"] == "degraded" else 0)
    faiss_ready = 1 if deps.get("hot_faiss") == "ok" else 0
    fts_ready = 1 if deps.get("kap_fts5") == "ok" else 0

    lines: List[str] = [
        # --- ControlCenter uyumlu önekler: http_, llm_, rag_, kap_ ---
        "# HELP http_service_health_status Genel servis sağlık durumu (1=ok, 0.5=degraded, 0=error)",
        "# TYPE http_service_health_status gauge",
        f"http_service_health_status {status_up}",
        "# HELP http_service_health_score_pct Sağlıklı alt bileşen yüzdesi",
        "# TYPE http_service_health_score_pct gauge",
        f"http_service_health_score_pct {m.get('health_score_pct', 0.0)}",
        "# HELP http_open_circuit_breakers Açık (OPEN) dış servis devre kesici sayısı",
        "# TYPE http_open_circuit_breakers gauge",
        f"http_open_circuit_breakers {int(m.get('open_circuit_breakers', 0))}",
        "# HELP llm_requests_total Toplam işlenen LLM/API istek sayısı",
        "# TYPE llm_requests_total counter",
        f"llm_requests_total {summary['total_requests']}",
        "# HELP llm_errors_total Hata ile sonuçlanan LLM/API istek sayısı",
        "# TYPE llm_errors_total counter",
        f"llm_errors_total {summary['error_requests']}",
        "# HELP llm_latency_avg_ms Ortalama yanıt gecikmesi (ms)",
        "# TYPE llm_latency_avg_ms gauge",
        f"llm_latency_avg_ms {summary['avg_latency_ms']}",
        "# HELP llm_latency_p95_ms P95 yanıt gecikmesi (ms)",
        "# TYPE llm_latency_p95_ms gauge",
        f"llm_latency_p95_ms {summary['p95_latency_ms']}",
        "# HELP llm_ttft_avg_ms Ortalama ilk token süresi (ms)",
        "# TYPE llm_ttft_avg_ms gauge",
        f"llm_ttft_avg_ms {summary['avg_ttft_ms']}",
        "# HELP llm_dpo_curated_pairs Kürasyonu tamamlanmış DPO eğitim çifti sayısı",
        "# TYPE llm_dpo_curated_pairs gauge",
        f"llm_dpo_curated_pairs {summary['curated_dpo_pairs']}",
        "# HELP rag_cache_hit_ratio RAG yanıt önbellek isabet oranı (0-1)",
        "# TYPE rag_cache_hit_ratio gauge",
        f"rag_cache_hit_ratio {summary['cache_hit_rate']}",
        "# HELP rag_qualitative_cache_entries 24 saatlik sıcak hisse önbelleği kayıt sayısı",
        "# TYPE rag_qualitative_cache_entries gauge",
        f"rag_qualitative_cache_entries {int(m.get('qualitative_cache_entries', 0))}",
        "# HELP rag_faiss_index_ready Hot FAISS vektör indeksi hazır durumu (1/0)",
        "# TYPE rag_faiss_index_ready gauge",
        f"rag_faiss_index_ready {faiss_ready}",
        "# HELP rag_guard_pass_rate_pct HallucinationGuard geçiş yüzdesi",
        "# TYPE rag_guard_pass_rate_pct gauge",
        f"rag_guard_pass_rate_pct {summary['guard_pass_rate_pct']}",
        "# HELP kap_xbrl_companies_total KAP XBRL Master veritabanındaki toplam şirket sayısı",
        "# TYPE kap_xbrl_companies_total gauge",
        f"kap_xbrl_companies_total {int(m.get('kap_xbrl_companies', 0))}",
        "# HELP kap_xbrl_high_confidence_companies Yüksek güvenli KAP XBRL şirket sayısı",
        "# TYPE kap_xbrl_high_confidence_companies gauge",
        f"kap_xbrl_high_confidence_companies {int(m.get('kap_high_confidence_companies', 0))}",
        "# HELP kap_fundamental_reports_total Güncel temel analiz JSON rapor sayısı",
        "# TYPE kap_fundamental_reports_total gauge",
        f"kap_fundamental_reports_total {int(m.get('fundamental_reports_count', 0))}",
        "# HELP kap_fts5_archive_ready Yerel KAP FTS5 tam-metin arşivi durumu (1/0)",
        "# TYPE kap_fts5_archive_ready gauge",
        f"kap_fts5_archive_ready {fts_ready}",
        # --- Geriye dönük uyumluluk: bist_llm_* ---
        "# HELP bist_llm_requests_total Toplam işlenen LLM/API istek sayısı",
        "# TYPE bist_llm_requests_total counter",
        f"bist_llm_requests_total {summary['total_requests']}",
        "# HELP bist_llm_errors_total Hata ile sonuçlanan istek sayısı",
        "# TYPE bist_llm_errors_total counter",
        f"bist_llm_errors_total {summary['error_requests']}",
        "# HELP bist_llm_cache_hit_ratio Önbellek isabet oranı (0-1)",
        "# TYPE bist_llm_cache_hit_ratio gauge",
        f"bist_llm_cache_hit_ratio {summary['cache_hit_rate']}",
        "# HELP bist_llm_latency_avg_ms Ortalama yanıt süresi (ms)",
        "# TYPE bist_llm_latency_avg_ms gauge",
        f"bist_llm_latency_avg_ms {summary['avg_latency_ms']}",
        "# HELP bist_llm_latency_p95_ms P95 yanıt süresi (ms)",
        "# TYPE bist_llm_latency_p95_ms gauge",
        f"bist_llm_latency_p95_ms {summary['p95_latency_ms']}",
        "# HELP bist_llm_feedback_positive_total Pozitif kullanıcı geri bildirimi sayısı",
        "# TYPE bist_llm_feedback_positive_total counter",
        f"bist_llm_feedback_positive_total {summary['feedback_positive']}",
        "# HELP bist_llm_feedback_negative_total Negatif kullanıcı geri bildirimi sayısı",
        "# TYPE bist_llm_feedback_negative_total counter",
        f"bist_llm_feedback_negative_total {summary['feedback_negative']}",
    ]

    if "eval_gate_score" in m:
        lines.extend(
            [
                "# HELP rag_eval_gate_score Son Altın Regresyon Eval Gate skoru (0-1)",
                "# TYPE rag_eval_gate_score gauge",
                f"rag_eval_gate_score {m['eval_gate_score']}",
            ]
        )

    for prov, cnt in sorted(summary["by_provider"].items()):
        safe_p = str(prov).replace('"', "").replace("\\", "")
        lines.append(f'llm_requests_by_provider_total{{provider="{safe_p}"}} {cnt}')
        lines.append(f'bist_llm_requests_by_provider_total{{provider="{safe_p}"}} {cnt}')

    return "\n".join(lines) + "\n"


def reset_all_circuit_breakers() -> Dict[str, Any]:
    """Tüm dış servis devre kesicilerini ve Modal 404 önbelleğini sıfırlar (Control Plane self-heal)."""
    states: Dict[str, str] = {}
    for name, brk in (
        ("yahoo_breaker", MARKET_DATA_BREAKER),
        ("tefas_breaker", TEFAS_API_BREAKER),
        ("kap_breaker", KAP_API_BREAKER),
        ("tcmb_breaker", TCMB_API_BREAKER),
    ):
        brk.reset()
        states[name] = brk.state

    modal_cleared = 0
    try:
        from src.core.llm_provider import LLMProviderHub

        modal_cleared = len(LLMProviderHub._MODAL_OFFLINE_STATE)
        LLMProviderHub._MODAL_OFFLINE_STATE.clear()
        LLMProviderHub._MODAL_BREAKER_EPOCH += 1
    except Exception:
        pass

    return {
        "reset": True,
        "circuit_breakers": states,
        "modal_offline_entries_cleared": modal_cleared,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def clear_runtime_caches(*, clear_qualitative: bool = False) -> Dict[str, Any]:
    """Çalışma zamanı önbelleklerini temizler (opsiyonel olarak 24s niteliksel önbelleği de)."""
    qual_cleared = 0
    if clear_qualitative:
        try:
            from src.ai.rag.qualitative_cache import clear_qualitative_cache

            qual_cleared = int(clear_qualitative_cache())
        except Exception:
            qual_cleared = 0

    return {
        "cleared": True,
        "qualitative_cache_cleared": clear_qualitative,
        "qualitative_entries_removed": qual_cleared,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
