import hashlib
import hmac
import os
import threading
import time
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from src.core.config import TICKER_TO_COMPANY, REPORTS_DIR, get_company_for_ticker
from src.core.guardrails import SlidingWindowRateLimiter, validate_financial_output, validate_user_input
from src.services.observability.health_contract import (
    build_health_payload,
    build_observability_summary,
    clear_runtime_caches,
    render_controlcenter_prometheus_metrics,
    reset_all_circuit_breakers,
)
from src.services.observability.telemetry import (
    generate_trace_id,
    record_inference_event,
    record_user_feedback,
)
from src.services.api.schemas import (
    FundamentalReport,
    SentimentRankItem,
    SentimentRankResponse,
    SentimentSummaryResponse,
    HybridSignalResponse,
)
from src.services.api.report_generator import FundamentalReportGenerator
from src.ai.tools.financial_tools import (
    tool_calculate_dupont,
    tool_calculate_altman_z,
    tool_calculate_dcf,
    tool_calculate_kelly_allocation,
    tool_calculate_macro_sensitivity,
    tool_compare_peers,
    tool_get_kap_disclosures,
    tool_get_multiyear_trend,
)
from src.domain.equity.dividend import calculate_dividend_metrics

app = FastAPI(
    title="BIST Temel Analiz & RAG Entegrasyon Servisi",
    description="BIST-Trend-Forecaster karar destek sistemi için KAP, hibrit RAG, DuPont, Altman Z-Skoru, DCF, Makro Stres Testi ve Kelly portföy tahsisini JSON formatında sağlayan API.",
    version="2.0.0",
)

# Cross-origin desteği: Ortam değişkeni (ALLOWED_ORIGINS) ile sıkılaştırılabilir
_raw_origins = os.environ.get(
    "ALLOWED_ORIGINS",
    "https://financial-analyst-chatbot-project.streamlit.app,https://bist-trend-forecaster.streamlit.app,http://localhost:8501,http://127.0.0.1:8501",
).strip()
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

# Thread-safe API Hız Sınırlayıcı (Varsayılan: dakikada 120 istek / IP)
api_rate_limiter = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("API_RATE_LIMIT_PER_MIN", "120")),
    window_seconds=60,
)

# Diskten 100 JSON okumayı engelleyen 60 saniyelik TTL Rapor Önbelleği
_REPORTS_CACHE: Dict[str, Any] = {"ts": 0.0, "dir": None, "data": []}
_REPORTS_CACHE_TTL_SEC = float(os.environ.get("REPORTS_CACHE_TTL_SEC", "60"))

# /api/v1/ask için Singleton RAG Motor Havuzu ve TTL Sorgu Önbelleği (Cold-Init & GPU Maliyet Önleyici)
_RAG_ENGINE_POOL: Dict[tuple, Any] = {}
_RAG_ENGINE_LOCK = threading.Lock()
_ASK_RESPONSE_CACHE: Dict[str, tuple] = {}
_ASK_CACHE_TTL_SEC = float(os.environ.get("ASK_CACHE_TTL_SEC", "300"))


def _get_cached_rag_engine(provider: str, base_url: Optional[str]) -> Any:
    """Aynı (provider, base_url) çifti için FinancialRAGEngine örneğini tekil olarak yeniden kullanır."""
    key = ((provider or "gemini").strip().lower(), (base_url or "").strip())
    with _RAG_ENGINE_LOCK:
        engine = _RAG_ENGINE_POOL.get(key)
        if engine is None:
            from src.ai.rag.engine import FinancialRAGEngine

            engine = FinancialRAGEngine(provider=provider, base_url=base_url)
            _RAG_ENGINE_POOL[key] = engine
        return engine


def _build_ask_cache_key(
    question: str,
    company_filter: Optional[str],
    year_filter: Optional[int],
    provider: str,
) -> str:
    norm_q = " ".join((question or "").lower().split())
    raw = f"{norm_q}|{company_filter or ''}|{year_filter or ''}|{provider.lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Her HTTP isteğine Trace ID, Rate Limiting ve gecikme başlığı ekler."""
    trace_id = request.headers.get("X-Trace-Id") or generate_trace_id()
    client_ip = request.client.host if request.client else "unknown"
    path = request.url.path

    # Sağlık kontrolü ve Prometheus scrape uçları rate-limit dışındadır
    if path not in ("/health", "/metrics"):
        cost = 5 if request.query_params.get("force_refresh", "").lower() == "true" else 1
        allowed, remaining, retry_after = api_rate_limiter.check(client_ip, cost=cost)
        if not allowed:
            return JSONResponse(
                status_code=429,
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Remaining": "0",
                    "X-Trace-Id": trace_id,
                },
                content={
                    "detail": "Çok fazla istek gönderildi (Rate Limit). Lütfen kısa bir süre bekleyin.",
                    "retry_after_seconds": retry_after,
                },
            )
    else:
        remaining = api_rate_limiter.max_requests

    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    return response


def _resolve_server_api_keys() -> List[str]:
    """Sunucu tarafında tanımlı API anahtarlarını (`FINANCIAL_API_KEY` / `BIST_API_KEY`) döner."""
    keys: List[str] = []
    for env_name in ("FINANCIAL_API_KEY", "BIST_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def _extract_request_api_key(request: Optional[Request]) -> str:
    if request is None:
        return ""
    x_key = (request.headers.get("X-API-Key") or "").strip()
    if x_key:
        return x_key
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _enforce_optional_api_key(request: Optional[Request], required_for_write: bool = False) -> None:
    """
    `FINANCIAL_API_KEY` veya `BIST_API_KEY` tanımlıysa hassas / maliyetli uçlarda doğrulama yapar.
    """
    expected_keys = _resolve_server_api_keys()
    if not expected_keys or request is None:
        return
    if not required_for_write:
        return
    req_key = _extract_request_api_key(request)
    if not req_key or not any(hmac.compare_digest(req_key, k) for k in expected_keys):
        raise HTTPException(status_code=401, detail="Yetkisiz erişim: Geçersiz veya eksik X-API-Key / Bearer token.")


def _enforce_control_plane_auth(request: Request) -> None:
    """ControlCenter kontrol uçları için fail-closed anahtar doğrulaması uygular."""
    expected_keys = _resolve_server_api_keys()
    if not expected_keys:
        raise HTTPException(
            status_code=503,
            detail="Kontrol düzlemi kilitli: Sunucuda FINANCIAL_API_KEY veya BIST_API_KEY tanımlı değil.",
        )
    req_key = _extract_request_api_key(request)
    if not req_key or not any(hmac.compare_digest(req_key, k) for k in expected_keys):
        raise HTTPException(
            status_code=401,
            detail="Yetkisiz kontrol aksiyonu: Geçersiz veya eksik X-API-Key / Bearer token.",
        )


report_generator = FundamentalReportGenerator()


def get_all_reports(force_reload: bool = False) -> List[FundamentalReport]:
    """Diskteki tüm *_latest.json raporlarını 60 sn TTL önbellekle yükler."""
    now = time.monotonic()
    if (
        not force_reload
        and _REPORTS_CACHE["dir"] == REPORTS_DIR
        and (now - _REPORTS_CACHE["ts"]) < _REPORTS_CACHE_TTL_SEC
        and _REPORTS_CACHE["data"]
    ):
        return list(_REPORTS_CACHE["data"])

    reports: List[FundamentalReport] = []
    if not REPORTS_DIR.exists():
        return reports
    for p in REPORTS_DIR.glob("*_latest.json"):
        try:
            reports.append(FundamentalReport.load_from_file(p))
        except Exception:
            continue
    _REPORTS_CACHE["ts"] = now
    _REPORTS_CACHE["dir"] = REPORTS_DIR
    _REPORTS_CACHE["data"] = list(reports)
    return reports


@app.get("/health", tags=["Status"])
def health_check() -> Dict[str, Any]:
    """ControlCenter `observability-contract.md` uyumlu, yan etkisiz ve zero-wakeup derin sağlık ucu."""
    return build_health_payload(include_live_checks=False)


@app.get("/metrics", response_class=PlainTextResponse, tags=["Observability"])
def prometheus_metrics() -> str:
    """ControlCenter `metric_prefixes: [http_, rag_, llm_, kap_]` uyumlu Prometheus metriklerini döner."""
    return render_controlcenter_prometheus_metrics()


@app.get("/api/v1/observability/summary", tags=["Observability"])
def observability_summary(
    window_days: int = Query(default=7, ge=1, le=90, description="Gözlemlenebilirlik penceresi (gün)"),
) -> Dict[str, Any]:
    """Zero-PII toplu LLMOps performansı, P50/P95 gecikme, cache hit, guard ve bileşen sağlık özeti."""
    return build_observability_summary(window_days=window_days)


class ClearCacheRequest(BaseModel):
    """ControlCenter uzaktan önbellek temizleme isteği."""
    clear_qualitative: bool = Field(
        default=False,
        description="24 saatlik hisse niteliksel önbelleğini de sıfırla",
    )


@app.get("/api/v1/control/capabilities", tags=["Control Plane"])
def control_plane_capabilities() -> Dict[str, Any]:
    """ControlCenter için bu servisin desteklediği uzaktan kontrol ve tanılama yeteneklerini döner."""
    return {
        "service": "financial-analyst-chatbot",
        "control_auth_configured": bool(_resolve_server_api_keys()),
        "actions": [
            {"id": "reset-breakers", "method": "POST", "path": "/api/v1/control/reset-breakers"},
            {"id": "clear-cache", "method": "POST", "path": "/api/v1/control/clear-cache"},
        ],
        "health_endpoint": "/health",
        "summary_endpoint": "/api/v1/observability/summary",
        "metrics_endpoint": "/metrics",
    }


@app.post("/api/v1/control/reset-breakers", tags=["Control Plane"])
def control_reset_breakers(request: Request) -> Dict[str, Any]:
    """Tüm dış servis devre kesicilerini ve Modal 404 önbelleğini yetkili olarak sıfırlar."""
    _enforce_control_plane_auth(request)
    res = reset_all_circuit_breakers()
    res["health_status"] = build_health_payload(include_live_checks=False)["status"]
    return res


@app.post("/api/v1/control/clear-cache", tags=["Control Plane"])
def control_clear_cache(
    request: Request,
    body: Optional[ClearCacheRequest] = None,
) -> Dict[str, Any]:
    """API yanıt, rapor ve isteğe bağlı olarak 24 saatlik niteliksel önbelleği sıfırlar."""
    _enforce_control_plane_auth(request)
    ask_cleared = len(_ASK_RESPONSE_CACHE)
    _ASK_RESPONSE_CACHE.clear()
    _REPORTS_CACHE["ts"] = 0.0
    _REPORTS_CACHE["data"] = []
    clear_qual = bool(body.clear_qualitative) if body is not None else False
    res = clear_runtime_caches(clear_qualitative=clear_qual)
    res["ask_cache_entries_removed"] = ask_cleared
    res["reports_cache_cleared"] = True
    return res


@app.get("/api/v1/tickers", tags=["Tickers"])
def list_supported_tickers() -> Dict[str, Any]:
    """Sistemde desteklenen BIST hisselerinin listesini döner."""
    return {
        "count": len(TICKER_TO_COMPANY),
        "tickers": [
            {"ticker": k, "company_name": v}
            for k, v in TICKER_TO_COMPANY.items()
        ]
    }


@app.get(
    "/api/v1/fundamental/{ticker}",
    response_model=FundamentalReport,
    tags=["Fundamental Analysis"]
)
def get_fundamental_analysis(
    ticker: str,
    request: Request,
    force_refresh: bool = Query(
        default=False, 
        description="Önbellekteki rapor yerine yeniden RAG analizi üretmeye zorla"
    )
) -> FundamentalReport:
    """
    Belirtilen BIST hissesi için KAP ve finansal rapor özetini,
    duygu skorunu (sentiment_score) ve temel göstergeleri döner.
    """
    if force_refresh:
        if os.environ.get("REQUIRE_API_KEY_FOR_ASK", "false").strip().lower() == "true":
            _enforce_control_plane_auth(request)
        else:
            _enforce_optional_api_key(request, required_for_write=True)
    ticker_clean = ticker.upper().strip()
    try:
        report = report_generator.generate_report(ticker=ticker_clean, force_refresh=force_refresh)
        return report
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"{ticker_clean} için temel analiz raporu üretilirken hata oluştu: {str(e)}"
        )


@app.get(
    "/api/v1/sentiment/summary",
    response_model=SentimentSummaryResponse,
    tags=["Sentiment Analysis"]
)
def get_sentiment_summary() -> SentimentSummaryResponse:
    """
    Piyasa genelindeki tüm üretilmiş raporlar üzerinden duygu (sentiment) analiz özetini döner.
    Ortalama skor, pozitif/nötr/negatif dağılımı ve en yüksek/en düşük hisseleri içerir.
    """
    reports = get_all_reports()
    if not reports:
        return SentimentSummaryResponse(
            total_reports=0,
            average_sentiment_score=0.0,
            sentiment_breakdown={"Pozitif": 0, "Nötr": 0, "Negatif": 0},
            positive_ratio=0.0,
            top_bullish_tickers=[],
            top_bearish_tickers=[],
            available_tickers=[]
        )

    total = len(reports)
    avg_score = round(sum(r.sentiment_score for r in reports) / total, 3)
    breakdown: Dict[str, int] = {"Pozitif": 0, "Nötr": 0, "Negatif": 0}
    for r in reports:
        breakdown[r.sentiment_label] = breakdown.get(r.sentiment_label, 0) + 1

    sorted_desc = sorted(reports, key=lambda x: x.sentiment_score, reverse=True)
    sorted_asc = sorted(reports, key=lambda x: x.sentiment_score)

    top_bullish = [r.ticker for r in sorted_desc[:3]]
    top_bearish = [r.ticker for r in sorted_asc[:3]]
    all_tickers = sorted([r.ticker for r in reports])
    pos_ratio = round(breakdown["Pozitif"] / total, 3) if total > 0 else 0.0

    return SentimentSummaryResponse(
        total_reports=total,
        average_sentiment_score=avg_score,
        sentiment_breakdown=breakdown,
        positive_ratio=pos_ratio,
        top_bullish_tickers=top_bullish,
        top_bearish_tickers=top_bearish,
        available_tickers=all_tickers
    )


@app.get(
    "/api/v1/sentiment/top-bullish",
    response_model=SentimentRankResponse,
    tags=["Sentiment Analysis"]
)
def get_top_bullish_stocks(
    limit: int = Query(default=5, ge=1, le=50, description="Döndürülecek maksimum hisse sayısı")
) -> SentimentRankResponse:
    """
    KAP ve bilanço analizlerine göre en pozitif duygu skoruna (sentiment_score) sahip hisseleri döner.
    """
    reports = get_all_reports()
    sorted_reports = sorted(reports, key=lambda x: x.sentiment_score, reverse=True)[:limit]

    rankings = [
        SentimentRankItem(
            rank=idx + 1,
            ticker=r.ticker,
            company_name=r.company_name,
            sentiment_score=r.sentiment_score,
            sentiment_label=r.sentiment_label,
            fundamental_summary=r.fundamental_summary,
            key_metrics=r.key_metrics,
            catalysts=r.catalysts,
            risk_factors=r.risk_factors,
            report_date=r.report_date
        )
        for idx, r in enumerate(sorted_reports)
    ]

    return SentimentRankResponse(
        category="bullish",
        count=len(rankings),
        limit=limit,
        rankings=rankings
    )


@app.get(
    "/api/v1/sentiment/top-bearish",
    response_model=SentimentRankResponse,
    tags=["Sentiment Analysis"]
)
def get_top_bearish_stocks(
    limit: int = Query(default=5, ge=1, le=50, description="Döndürülecek maksimum hisse sayısı")
) -> SentimentRankResponse:
    """
    KAP ve bilanço analizlerine göre en düşük veya negatif duygu skoruna (sentiment_score) sahip hisseleri döner.
    """
    reports = get_all_reports()
    sorted_reports = sorted(reports, key=lambda x: x.sentiment_score)[:limit]

    rankings = [
        SentimentRankItem(
            rank=idx + 1,
            ticker=r.ticker,
            company_name=r.company_name,
            sentiment_score=r.sentiment_score,
            sentiment_label=r.sentiment_label,
            fundamental_summary=r.fundamental_summary,
            key_metrics=r.key_metrics,
            catalysts=r.catalysts,
            risk_factors=r.risk_factors,
            report_date=r.report_date
        )
        for idx, r in enumerate(sorted_reports)
    ]

    return SentimentRankResponse(
        category="bearish",
        count=len(rankings),
        limit=limit,
        rankings=rankings
    )


@app.get(
    "/api/v1/signal/{ticker}",
    response_model=HybridSignalResponse,
    tags=["Hybrid Decision Engine"]
)
def get_hybrid_signal(
    ticker: str,
    technical_trend: Optional[str] = Query(default=None, description="BIST-Trend-Forecaster teknik trendi: Yükseliş | Yatay | Düşüş"),
    technical_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0, description="Teknik model güven skoru (0.0 - 1.0)"),
) -> HybridSignalResponse:
    """
    RAG Temel Analiz Duygusu (%60) ile BIST-Trend-Forecaster Teknik Analiz Tahminini (%40)
    birleştirerek hibrit yatırım kararı ve Kelly Sermaye Tahsis oranı üretir.
    """
    ticker_clean = ticker.upper().strip()
    try:
        report = report_generator.generate_report(ticker=ticker_clean, force_refresh=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{ticker_clean} raporu alınamadı: {e}")

    # 1. Temel Analiz Skoru (0-100 ölçeğine normalize)
    fund_score = round(((report.sentiment_score + 1.0) / 2.0) * 100, 1)

    # 2. Teknik Analiz Skoru & Karar (Tek gerçek kaynak: forecaster_bridge; açıkça override verilirse kullan)
    if not (isinstance(technical_trend, str) and technical_trend.strip()):
        from datetime import date
        from src.services.api.forecaster_bridge import get_bidirectional_forecaster_signal

        fc = get_bidirectional_forecaster_signal(
            ticker_clean,
            fundamental_sentiment=float(report.sentiment_score),
            use_live_network=True,
        )
        _dec_map = {
            "GÜÇLÜ AL": "GÜÇLÜ AL",
            "AL / BİRİKTİR": "AL",
            "TUT / İZLE": "TUT / NÖTR",
            "DİKKAT / AZALT": "SAT",
        }
        t_lbl = fc["trend_label"].split("(")[0].strip()
        if "Yükseliş" in t_lbl:
            t_lbl = "Yükseliş"
        elif "Düşüş" in t_lbl:
            t_lbl = "Düşüş"
        else:
            t_lbl = "Yatay"
        return HybridSignalResponse(
            ticker=ticker_clean,
            company_name=report.company_name,
            fundamental_score=float(fc.get("fundamental_score_100", fund_score)),
            fundamental_sentiment=report.sentiment_label,
            technical_score=round(float(fc["up_probability"]) * 100.0, 1),
            technical_trend=t_lbl,
            composite_score=float(fc["blended_score_100"]),
            decision=_dec_map.get(fc["combined_decision"], "TUT / NÖTR"),
            kelly_allocation_percent=float(fc["kelly_pct"]),
            rationale=f"{fc['technical_notes']} · Kaynak: {fc['source']}",
            report_date=date.today().isoformat(),
        )

    t_lower = technical_trend.lower()
    conf = technical_confidence if isinstance(technical_confidence, (int, float)) else 0.75
    if "yüksel" in t_lower or "bull" in t_lower or "al" in t_lower:
        tech_score = round(60.0 + (conf * 35.0), 1)
        t_label = "Yükseliş"
    elif "düş" in t_lower or "bear" in t_lower or "sat" in t_lower:
        tech_score = round(40.0 - (conf * 30.0), 1)
        t_label = "Düşüş"
    else:
        tech_score = 50.0
        t_label = "Yatay"

    # 3. Bileşik Karar Skoru (%60 Temel + %40 Teknik)
    comp_score = round((0.60 * fund_score) + (0.40 * tech_score), 1)

    # 4. Tavsiye Sinyali ve Kelly Sermaye Tahsisi
    if comp_score >= 76.0:
        decision = "GÜÇLÜ AL"
        kelly = round(min(20.0, 8.0 + (comp_score - 76.0) * 0.5), 1)
        rationale = f"Güçlü temel göstergeler ({report.sentiment_label}, Skor: {fund_score}) ve pozitif teknik trend ({t_label}, Skor: {tech_score}) hisseyi yüksek güvenlik marjıyla desteklemektedir."
    elif comp_score >= 60.0:
        decision = "AL"
        kelly = round(min(12.0, 4.0 + (comp_score - 60.0) * 0.5), 1)
        rationale = f"Pozitif temel görünüm ve teknik ivme ({t_label}) hissede yukarı yönlü potansiyeli artırmaktadır."
    elif comp_score >= 45.0:
        decision = "TUT / NÖTR"
        kelly = 0.0
        rationale = f"Temel rasyolar dengeli olmakla birlikte teknik momentum yatay seyretmektedir. Yeni pozisyon açmadan önce katalizörler beklenmelidir."
    elif comp_score >= 30.0:
        decision = "SAT"
        kelly = 0.0
        rationale = f"Kârlılık veya borçluluk baskısı ve negatif teknik sinyaller ({t_label}) hissede aşağı yönlü risk oluşturmaktadır."
    else:
        decision = "GÜÇLÜ SAT"
        kelly = 0.0
        rationale = f"Zayıf temel finansal sağlık ve negatif teknik momentum hissede sermaye kaybı riskini artırmaktadır."

    from datetime import date
    return HybridSignalResponse(
        ticker=ticker_clean,
        company_name=report.company_name,
        fundamental_score=fund_score,
        fundamental_sentiment=report.sentiment_label,
        technical_score=tech_score,
        technical_trend=t_label,
        composite_score=comp_score,
        decision=decision,
        kelly_allocation_percent=kelly,
        rationale=rationale,
        report_date=date.today().isoformat()
    )


class AskRequest(BaseModel):
    """BIST-Trend-Forecaster üzerinden gönderilen doğal dil analiz sorgusu."""
    question: str = Field(..., description="Analist sorusu (Örn: THY 2024 uçak sayısı kaçtır?)")
    company_filter: Optional[str] = Field(default=None, description="Şirket filtresi (Örn: Türk Hava Yolları)")
    year_filter: Optional[int] = Field(default=None, description="Mali yıl filtresi (Örn: 2024)")
    provider: str = Field(default="gemini", description="LLM sağlayıcısı: gemini | colab | ollama")
    base_url: Optional[str] = Field(default=None, description="Colab / Özel sunucu API adresi")


@app.get(
    "/api/v1/quant/{ticker}",
    tags=["Quantitative & Valuation Engine"]
)
def get_quantitative_metrics(
    ticker: str,
    growth_rate_pct: float = Query(default=15.0, description="DCF büyüme beklentisi (%)"),
    discount_rate_pct: float = Query(default=24.0, description="DCF WACC iskonto oranı (%)"),
) -> Dict[str, Any]:
    """
    BIST-Trend-Forecaster için tek çağrıda tüm deterministik kantitatif metrikleri döner:
    - DuPont 3-Aşamalı ROE Ayrıştırması
    - Altman Z-Skoru İflas & Dayanıklılık Analizi
    - İndirgenmiş Nakit Akımları (DCF) Adil Değerleme
    - Temettü & Serbest Nakit Akışı (FCF) Güvenlik Skoru
    - Kelly Kriteri Optimal Sermaye Tahsisi
    - Resmi KAP Bildirimleri
    """
    sym = ticker.upper().replace(".IS", "").strip()
    return {
        "ticker": sym,
        "company_name": get_company_for_ticker(sym),
        "dupont": tool_calculate_dupont(sym),
        "altman_z": tool_calculate_altman_z(sym),
        "dcf_valuation": tool_calculate_dcf(sym, growth_rate_pct=growth_rate_pct, discount_rate_pct=discount_rate_pct),
        "dividend_safety": calculate_dividend_metrics(sym),
        "kelly_allocation": tool_calculate_kelly_allocation(sym),
        "kap_disclosures": tool_get_kap_disclosures(sym, limit=3),
    }


@app.get(
    "/api/v1/macro-stress/{ticker}",
    tags=["Quantitative & Valuation Engine"]
)
def get_macro_stress_test(
    ticker: str,
    usd_change_pct: float = Query(default=10.0, description="USD/TRY şok yüzdesi (%)"),
    rate_change_bps: float = Query(default=250.0, description="Politika faizi değişimi (baz puan)"),
    oil_change_pct: float = Query(default=15.0, description="Brent petrol değişimi (%)"),
) -> Dict[str, Any]:
    """
    Döviz kuru, TCMB politika faizi ve Brent petrol şoklarının hisse net kârı üzerindeki
    etkisini (Tornado duyarlılık simülasyonu) hesaplar.
    """
    sym = ticker.upper().replace(".IS", "").strip()
    return tool_calculate_macro_sensitivity(
        ticker=sym,
        usd_change_pct=usd_change_pct,
        rate_change_bps=rate_change_bps,
        oil_change_pct=oil_change_pct,
    )


@app.get(
    "/api/v1/compare/{ticker_a}/{ticker_b}",
    tags=["Quantitative & Valuation Engine"]
)
def compare_two_stocks(ticker_a: str, ticker_b: str) -> Dict[str, Any]:
    """
    İki BIST hissesini DuPont kârlılık marjları, finansal kaldıraç ve Altman Z-skoru
    açısından eşler arası (peer-to-peer) kıyaslar.
    """
    return tool_compare_peers(ticker_a, ticker_b)


@app.get(
    "/api/v1/trend/{ticker}",
    tags=["Quantitative & Valuation Engine"]
)
def get_multiyear_trend_analysis(
    ticker: str,
    start_year: int = Query(default=2020, ge=2020, le=2026, description="Başlangıç yılı (2020)"),
    end_year: int = Query(default=2026, ge=2020, le=2026, description="Bitiş yılı (2026)"),
) -> Dict[str, Any]:
    """
    Belirtilen BIST hissesinin 2020–2026 (7 Yıllık) KAP gerçekleşen verilerini ve
    2025T–2026T analist projeksiyon serisini (Hasılat, Net Kâr, ROE, Borç/Özkaynak ve CAGR) döner.
    """
    return tool_get_multiyear_trend(ticker=ticker, start_year=start_year, end_year=end_year)


class FeedbackRequest(BaseModel):
    """Kullanıcı yanıt değerlendirmesi (DPO Data Flywheel)."""
    trace_id: str = Field(..., description="İlgili analist yanıtının Trace ID değeri")
    rating: int = Field(..., description="+1 (Yararlı) veya -1 (Hatalı)")
    question: str = Field(default="", description="Kullanıcı sorusu")
    answer: str = Field(default="", description="Model yanıtı")
    comment: str = Field(default="", description="Opsiyonel analist notu")
    provider: str = Field(default="mg-llm", description="Model sağlayıcısı")
    model: str = Field(default="mg-llm-bist-analyst", description="Model adı")


@app.post(
    "/api/v1/feedback",
    tags=["Observability"]
)
def submit_user_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """Kullanıcı /geri bildirimini DPO eğitim havuzuna kaydeder."""
    saved = record_user_feedback(
        trace_id=req.trace_id,
        rating=req.rating,
        question=req.question,
        answer=req.answer,
        comment=req.comment,
        provider=req.provider,
        model=req.model,
    )
    return {"saved": saved, "trace_id": req.trace_id, "rating": 1 if req.rating > 0 else -1}


@app.post(
    "/api/v1/ask",
    tags=["RAG & Hybrid Analyst Q&A"]
)
def ask_financial_analyst(req: AskRequest, request: Request) -> Dict[str, Any]:
    """
    Hibrit RAG (FAISS + BM25 + Aynı Sayfa Tablo Birleştirme), Guardrails ve Deterministik Finansal Motoru
    kullanarak doğal dildeki soruları kaynak kanıtlarıyla yanıtlar.
    """
    if os.environ.get("REQUIRE_API_KEY_FOR_ASK", "false").strip().lower() == "true":
        _enforce_control_plane_auth(request)
    else:
        _enforce_optional_api_key(request, required_for_write=True)
    trace_id = request.headers.get("X-Trace-Id") or generate_trace_id()
    t0 = time.perf_counter()

    # 1. Girdi Güvenlik Kontrolü (Prompt Injection / Token Injection Guardrail)
    in_verdict = validate_user_input(req.question)
    if not in_verdict.allowed:
        record_inference_event(
            trace_id=trace_id,
            event_type="api_ask_blocked",
            provider=req.provider,
            model="guardrail",
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            input_chars=len(req.question or ""),
            status="blocked",
            error_type="guardrail_violation",
        )
        raise HTTPException(status_code=400, detail=in_verdict.blocked_reason)

    cache_key = _build_ask_cache_key(
        in_verdict.sanitized_text, req.company_filter, req.year_filter, req.provider
    )
    now_mono = time.monotonic()
    cached_entry = _ASK_RESPONSE_CACHE.get(cache_key)
    if cached_entry is not None and (now_mono - cached_entry[0]) <= _ASK_CACHE_TTL_SEC:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cached_payload = dict(cached_entry[1])
        cached_payload["trace_id"] = trace_id
        cached_payload["cache_hit"] = True
        record_inference_event(
            trace_id=trace_id,
            event_type="api_ask",
            provider=req.provider,
            model=req.provider,
            total_latency_ms=elapsed_ms,
            input_chars=len(in_verdict.sanitized_text),
            output_chars=len(cached_payload.get("answer", "")),
            cache_hit=True,
            status="ok",
        )
        return cached_payload

    engine = _get_cached_rag_engine(provider=req.provider, base_url=req.base_url)
    res = engine.answer_query(
        question=in_verdict.sanitized_text,
        company_filter=req.company_filter,
        year_filter=req.year_filter,
    )
    # 2. Çıktı SPK Uyumluluk & Risk Kontrolü
    out_verdict = validate_financial_output(res.get("answer", ""))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    record_inference_event(
        trace_id=trace_id,
        event_type="api_ask",
        provider=req.provider,
        model=req.provider,
        total_latency_ms=elapsed_ms,
        input_chars=len(in_verdict.sanitized_text),
        output_chars=len(out_verdict.sanitized_text),
        cache_hit=False,
        status="ok",
    )
    payload = {
        "trace_id": trace_id,
        "cache_hit": False,
        "question": in_verdict.sanitized_text,
        "answer": out_verdict.sanitized_text,
        "guard_result": res.get("guard_result", {}),
        "guardrail_warnings": in_verdict.warnings + out_verdict.warnings,
        "sources": [
            {
                "company": d.metadata.get("company"),
                "year": d.metadata.get("year"),
                "file_name": d.metadata.get("file_name"),
                "page": d.metadata.get("page"),
            }
            for d in res.get("docs", [])
        ],
    }
    _ASK_RESPONSE_CACHE[cache_key] = (now_mono, dict(payload))
    return payload


@app.get(
    "/api/v1/funds",
    tags=["TEFAS Investment Funds"]
)
def list_tefas_funds(
    category: Optional[str] = Query(default=None, description="Opsiyonel fon kategorisi filtresi"),
    max_risk: int = Query(default=7, ge=1, le=7, description="Maksimum risk seviyesi (1-7)"),
) -> Dict[str, Any]:
    """Kurumsal katalogdaki TEFAS yatırım fonlarını listeler."""
    from src.data_providers.fund_data import list_catalog_funds

    items = [f for f in list_catalog_funds(category=category) if int(f.get("risk_level", 7)) <= max_risk]
    return {
        "count": len(items),
        "funds": [
            {
                "code": f["code"],
                "name": f["name"],
                "founder": f["founder"],
                "category": f["category"],
                "risk_level": f["risk_level"],
                "management_fee_pct": f["management_fee_pct"],
                "stopaj_pct": f["stopaj_pct"],
                "return_1y_tl_pct": f["returns_tl"]["1y"],
            }
            for f in items
        ],
    }


@app.get(
    "/api/v1/funds/compare",
    tags=["TEFAS Investment Funds"]
)
def compare_tefas_funds(
    codes: str = Query(default="AFA,AFT,AFV,GRT", description="Virgülle ayrılmış TEFAS fon kodları"),
    allow_live_tefas: bool = Query(default=False, description="Canlı TEFAS API sorgusuna izin ver"),
) -> Dict[str, Any]:
    """Birden fazla TEFAS fonunu Sharpe, Sortino, MDD, Korelasyon Matrisi ve Örtüşme açısından kıyaslar."""
    from src.ai.agents.fund_agent import FundQuantAgent

    code_list = [c.strip().upper() for c in codes.split(",") if c.strip()]
    if not code_list:
        raise HTTPException(status_code=400, detail="En az bir TEFAS fon kodu belirtilmelidir.")
    res = FundQuantAgent.compare_funds_quant(code_list, allow_live_tefas=allow_live_tefas)
    # API yanıtını hafif tutmak için uzun günlük fiyat serilerini hariç tut
    compact_profiles = {
        k: {pk: pv for pk, pv in v.items() if pk != "series"}
        for k, v in res["profiles"].items()
    }
    return {
        "codes": res["codes"],
        "profiles": compact_profiles,
        "correlation_matrix": res["correlation_matrix"],
        "overlap_warnings": res["overlap_warnings"],
        "diversification_note": res["diversification_note"],
    }


@app.get(
    "/api/v1/funds/{code}",
    tags=["TEFAS Investment Funds"]
)
def get_tefas_fund_profile(
    code: str,
    custom_stopaj_pct: Optional[float] = Query(default=None, ge=0.0, le=50.0, description="Özel stopaj oranı (%)"),
    allow_live_tefas: bool = Query(default=False, description="Canlı TEFAS API sorgusuna izin ver"),
) -> Dict[str, Any]:
    """Belirtilen TEFAS fon kodu için deterministik risk/getiri, USD reel getiri ve stopaj neti profili döner."""
    from src.ai.agents.fund_agent import FundQuantAgent

    try:
        prof = FundQuantAgent.get_fund_quant_profile(
            code.upper().strip(),
            custom_stopaj_pct=custom_stopaj_pct,
            allow_live_tefas=allow_live_tefas,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {k: v for k, v in prof.items() if k != "series"}


@app.get(
    "/api/v1/financials/{ticker}",
    tags=["KAP XBRL Financials"]
)
def get_kap_xbrl_financials(ticker: str) -> Dict[str, Any]:
    """Plan 01/02: Şirketin 2024-2026 resmi KAP XBRL bilanço, gelir ve TTM finansallarını döner."""
    from src.domain.financials.kap_xbrl_extractor import get_company_period_history

    sym = ticker.upper().replace(".IS", "").strip()
    hist = get_company_period_history(sym)
    if not hist:
        raise HTTPException(status_code=404, detail=f"{sym} için KAP XBRL finansal verisi bulunamadı.")
    return hist


@app.get(
    "/api/v1/forecaster-bridge/{ticker}",
    tags=["Forecaster Bridge"]
)
def get_forecaster_bridge_signal(ticker: str) -> Dict[str, Any]:
    """Plan 10: BIST-Trend-Forecaster çift yönlü Temel × Teknik birleşik sinyalini döner."""
    from src.services.api.forecaster_bridge import get_bidirectional_forecaster_signal

    return get_bidirectional_forecaster_signal(ticker.upper().replace(".IS", "").strip())


# --- CLOUD RUN WEB TERMİNALİ (STREAMLİT'SİZ REACT/VITE SPA + SSE) ---
from pathlib import Path as _SpaPath
from fastapi.responses import FileResponse as _FileResponse
from fastapi.staticfiles import StaticFiles as _StaticFiles
from src.services.api.cloudrun_routes import cloudrun_router

app.include_router(cloudrun_router)

_PROJECT_ROOT = _SpaPath(__file__).resolve().parents[3]
_WEB_DIST_DIR = _PROJECT_ROOT / "web" / "dist"
_ASSETS_DIR = _PROJECT_ROOT / "assets"

if (_WEB_DIST_DIR / "assets").is_dir():
    app.mount("/assets", _StaticFiles(directory=str(_WEB_DIST_DIR / "assets")), name="web_assets")


@app.get("/brand/avatar.png", include_in_schema=False)
def serve_brand_avatar():
    headers = {"Cache-Control": "public, max-age=86400"}
    dist_avatar = _WEB_DIST_DIR / "brand" / "avatar.png"
    if dist_avatar.exists():
        return _FileResponse(str(dist_avatar), media_type="image/png", headers=headers)
    avatar_p = _ASSETS_DIR / "chatbot_avatar.png"
    if avatar_p.exists():
        return _FileResponse(str(avatar_p), media_type="image/png", headers=headers)
    raise HTTPException(status_code=404, detail="Logo bulunamadı.")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    headers = {"Cache-Control": "public, max-age=86400"}
    dist_ico = _WEB_DIST_DIR / "favicon.ico"
    if dist_ico.exists():
        return _FileResponse(str(dist_ico), media_type="image/x-icon", headers=headers)
    pub_ico = _PROJECT_ROOT / "web" / "public" / "favicon.ico"
    if pub_ico.exists():
        return _FileResponse(str(pub_ico), media_type="image/x-icon", headers=headers)
    avatar_p = _ASSETS_DIR / "chatbot_avatar.png"
    if avatar_p.exists():
        return _FileResponse(str(avatar_p), media_type="image/png", headers=headers)
    raise HTTPException(status_code=404, detail="Favicon bulunamadı.")


@app.get("/", include_in_schema=False)
def serve_spa_root():
    index_p = _WEB_DIST_DIR / "index.html"
    if index_p.exists():
        return _FileResponse(str(index_p), media_type="text/html")
    return {
        "service": "BIST Finansal Analist Asistanı API",
        "status": "online",
        "docs": "/docs",
        "health": "/health",
        "note": "Web arayüzü henüz derlenmemiş (web/dist bulunamadı). `cd web && npm run build` çalıştırın.",
    }


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa_fallback(full_path: str):
    if full_path.startswith(("api/", "docs", "redoc", "openapi.json", "health", "metrics")):
        raise HTTPException(status_code=404, detail="Endpoint bulunamadı.")
    candidate = _WEB_DIST_DIR / full_path
    if candidate.is_file() and _WEB_DIST_DIR.resolve() in candidate.resolve().parents:
        return _FileResponse(str(candidate))
    index_p = _WEB_DIST_DIR / "index.html"
    if index_p.exists():
        return _FileResponse(str(index_p), media_type="text/html")
    raise HTTPException(status_code=404, detail="Sayfa bulunamadı.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.services.api.server:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", os.environ.get("API_PORT", "8501"))),
        reload=True,
    )
