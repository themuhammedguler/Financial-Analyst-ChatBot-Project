"""Google Cloud Run Streamlit'siz Web Terminali (React + Vite SPA) için FastAPI Uçları."""

from __future__ import annotations

import hmac
import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from src.core.config import REPORTS_DIR, get_company_for_ticker
from src.core.guardrails import validate_financial_output, validate_user_input
from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.data_providers.macro_data import (
    compute_real_return_metrics,
    convert_ohlcv_to_usd,
    get_live_macro_snapshot,
)
from src.services.observability.telemetry import (
    generate_trace_id,
    record_inference_event,
    record_user_feedback,
)

cloudrun_router = APIRouter(prefix="/api/v1", tags=["Cloud Run Web Terminal"])

_QUICK_UNIVERSE_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_QUICK_UNIVERSE_TTL_SEC = 600.0

_ROUTE_CACHE_LOCK = threading.Lock()
_MARKET_CACHE: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
_COMPARE_CACHE: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
_SCREENER_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_ROUTE_CACHE_TTL_SEC = 300.0
_ROUTE_CACHE_MAX_ITEMS = 128


def _ttl_cache_get(store: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]], key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    now = time.monotonic()
    with _ROUTE_CACHE_LOCK:
        entry = store.get(key)
        if entry is not None and (now - entry[0]) < _ROUTE_CACHE_TTL_SEC:
            return entry[1]
    return None


def _ttl_cache_set(store: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]], key: Tuple[Any, ...], val: Dict[str, Any]) -> None:
    now = time.monotonic()
    with _ROUTE_CACHE_LOCK:
        if len(store) >= _ROUTE_CACHE_MAX_ITEMS:
            oldest_key = min(store.items(), key=lambda kv: kv[1][0])[0]
            store.pop(oldest_key, None)
        store[key] = (now, val)


def _clean_json(obj: Any) -> Any:
    """NaN / Inf / pandas / numpy tiplerini güvenli JSON primitive'lere dönüştürür."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return _clean_json(obj.item())
        except Exception:
            return str(obj)
    return str(obj)


class StreamAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    provider: str = Field(default="mg_llm", description="mg_llm veya gemini")
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    company_filter: str = Field(default="Tümü")
    year_filter: str = Field(default="Tümü")


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., min_length=1, max_length=128)
    rating: int = Field(..., ge=-1, le=1)
    question: str = Field(default="")
    answer: str = Field(default="")
    provider: str = Field(default="mg_llm")
    model: str = Field(default="MG LLM")


class MacroSimulateRequest(BaseModel):
    ticker: str = Field(default="THYAO")
    fx_shock_pct: float = Field(default=0.0, ge=-50.0, le=100.0)
    rate_shock_bps: int = Field(default=0, ge=-2000, le=2000)
    oil_shock_pct: float = Field(default=0.0, ge=-60.0, le=100.0)


class PortfolioHoldingItem(BaseModel):
    symbol: str
    asset_type: str = Field(default="BIST")
    weight: float = Field(..., gt=0.0)


class PortfolioAnalyzeRequest(BaseModel):
    holdings: List[PortfolioHoldingItem]
    portfolio_value_tl: float = Field(default=250_000.0, ge=1000.0, le=1_000_000_000.0)
    max_single_weight: float = Field(default=0.40, ge=0.15, le=1.0)
    use_live_network: bool = Field(default=True)


class WorkspaceSyncPayload(BaseModel):
    backup_json: str = Field(..., min_length=2)
    user_id: Optional[str] = Field(default=None)


class VisitPayload(BaseModel):
    route: str = Field(default="quick", max_length=64)
    referrer: str = Field(default="", max_length=512)
    utm_source: str = Field(default="", max_length=64)


@cloudrun_router.get("/meta/tickers")
def get_meta_tickers() -> Dict[str, Any]:
    """BIST 100 şirket listesini, sektörleri, TEFAS katalog özetini ve canlı makro veriyi döner."""
    from src.data_providers.fund_data import TEFAS_FUND_CATALOG
    from src.core.llm_provider import LLMProviderHub

    tickers = [
        {
            "ticker": sym,
            "name": meta.get("name", sym),
            "sector": meta.get("sector", "Genel"),
        }
        for sym, meta in sorted(BIST_100_COMPANIES.items())
    ]
    funds = [
        {
            "code": code,
            "name": fmeta.get("name", code),
            "category": fmeta.get("category", "Genel"),
            "risk_level": fmeta.get("risk_level", 5),
            "stopaj_pct": fmeta.get("stopaj_pct", 15),
        }
        for code, fmeta in sorted(TEFAS_FUND_CATALOG.items())
    ]
    macro = get_live_macro_snapshot()
    mg_ep = LLMProviderHub.resolve_mg_llm_endpoint()
    mg_status = LLMProviderHub.get_mg_llm_schedule_status(base_url=mg_ep, check_live=False)
    return _clean_json({
        "count": len(tickers),
        "tickers": tickers,
        "funds": funds,
        "macro": macro,
        "mg_llm_status": mg_status,
    })


@cloudrun_router.get("/quick-decision")
def get_quick_decision() -> Dict[str, Any]:
    """0 sn BIST 100 & TEFAS hızlı karar evrenini (En Güçlü 5 / Uzak Durulacak 5 + tüm puanlar) döner."""
    now = time.monotonic()
    if _QUICK_UNIVERSE_CACHE["data"] is not None and (now - _QUICK_UNIVERSE_CACHE["ts"]) < _QUICK_UNIVERSE_TTL_SEC:
        return _QUICK_UNIVERSE_CACHE["data"]

    from src.domain.financials.trap_detector import build_quick_decision_universe

    uni = _clean_json(build_quick_decision_universe())
    _QUICK_UNIVERSE_CACHE["data"] = uni
    _QUICK_UNIVERSE_CACHE["ts"] = now
    return uni


@cloudrun_router.get("/screener")
def get_bist_screener() -> Dict[str, Any]:
    """100/100 BIST 100 şirketini puan, ROE, F/K, PD/DD, Z-Skoru, tuzak ve CAPEX bilgileriyle döner (600s önbellek)."""
    now = time.monotonic()
    if _SCREENER_CACHE["data"] is not None and (now - _SCREENER_CACHE["ts"]) < _QUICK_UNIVERSE_TTL_SEC:
        return _SCREENER_CACHE["data"]

    from src.services.api.report_generator import resolve_valuation_multiples

    uni = get_quick_decision()
    stocks_map = uni.get("stocks_by_ticker") or {}
    items: List[Dict[str, Any]] = []
    sectors_set = set()

    for sym, s in sorted(stocks_map.items()):
        pe_val, pb_val = resolve_valuation_multiples(sym)
        sec = str(s.get("sector") or "BIST 100")
        sectors_set.add(sec)
        items.append({
            "ticker": sym,
            "company_name": s.get("company_name", sym),
            "sector": sec,
            "accounting_standard": s.get("accounting_standard", "TMS 29"),
            "latest_period": s.get("latest_period", ""),
            "decision_score": s.get("decision_score", 0),
            "verdict_badge": s.get("verdict_badge", ""),
            "verdict_color": s.get("verdict_color", ""),
            "roe_pct": s.get("roe_pct", 0.0),
            "net_margin_pct": s.get("net_margin_pct", 0.0),
            "leverage": s.get("leverage", 0.0),
            "z_score": s.get("z_score", 0.0),
            "z_model": s.get("z_model", "Altman Z"),
            "z_zone": s.get("z_zone", ""),
            "pe_ratio": pe_val,
            "pb_ratio": pb_val,
            "trap_count": int(s.get("trap_count", 0)),
            "capex_expansion": bool(s.get("capex_expansion", False)),
            "growth_quality_tag": s.get("growth_quality_tag", ""),
        })

    items.sort(key=lambda x: float(x.get("decision_score") or 0), reverse=True)
    payload = _clean_json({
        "count": len(items),
        "sectors": sorted(sectors_set),
        "items": items,
    })
    _SCREENER_CACHE["data"] = payload
    _SCREENER_CACHE["ts"] = now
    return payload


@cloudrun_router.post("/ask/stream")
def ask_stream_sse(req: StreamAskRequest) -> StreamingResponse:
    """HTTP Server-Sent Events (SSE) ile kesintisiz AI Analist akışı (Cloud Run Scale-to-Zero uyumlu)."""
    from src.core.config import ADVANCED_LLM_MODEL
    from src.core.llm_provider import LLMProviderHub, MG_LLM_MODEL_ID
    from src.services.api.server import _get_cached_rag_engine

    trace_id = generate_trace_id()
    t0 = time.perf_counter()
    in_guard = validate_user_input(req.question)
    prov = "mg_llm" if req.provider.strip().lower() in ("mg_llm", "colab", "modal") else "gemini"
    model_label = "MG LLM" if prov == "mg_llm" else "Gemini 3.5 Flash"
    base_url = LLMProviderHub.resolve_mg_llm_endpoint() if prov == "mg_llm" else None

    def _sse(event_type: str, payload: Dict[str, Any]) -> str:
        return f"event: {event_type}\ndata: {json.dumps(_clean_json(payload), ensure_ascii=False)}\n\n"

    def _event_gen():
        if not in_guard.allowed:
            blocked_txt = f"**Güvenlik Denetimi:** {in_guard.blocked_reason}"
            record_inference_event(
                trace_id=trace_id,
                event_type="cloudrun_guardrail_blocked",
                provider=prov,
                model=model_label,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                input_chars=len(req.question),
                output_chars=len(blocked_txt),
                status="blocked",
                error_type="prompt_injection",
            )
            yield _sse("content", {"text": blocked_txt})
            yield _sse("done", {
                "trace_id": trace_id,
                "model_label": model_label,
                "docs": [],
                "structured_sources": [],
                "guard_result": {"is_safe": False, "status_badge": "Güvenlik Kalkanı Engelledi"},
            })
            return

        full_text = ""
        ttft_ms = None
        captured_docs: List[Dict[str, Any]] = []
        captured_struct: List[Dict[str, Any]] = []
        captured_guard: Dict[str, Any] = {}
        captured_tickers: List[str] = []
        captured_details_md = ""
        cache_hit = False

        try:
            if prov == "mg_llm":
                yield _sse("status", {
                    "phase": "waking_gpu",
                    "message": "MG LLM v3.1 (Modal L4) bağlanıyor · GPU uykudaysa uyanması 20–40 sn sürebilir...",
                    "allow_gemini_fallback": True,
                })
            else:
                yield _sse("status", {
                    "phase": "retrieving",
                    "message": "100/100 KAP bilançoları ve canlı veriler taranıyor...",
                    "allow_gemini_fallback": False,
                })

            engine = _get_cached_rag_engine(provider=prov, base_url=base_url)
            if prov == "gemini":
                engine.model_name = ADVANCED_LLM_MODEL
            else:
                engine.model_name = MG_LLM_MODEL_ID

            for ev in engine.stream_answer(
                question=in_guard.sanitized_text,
                chat_history=req.chat_history[-10:],
                company_filter=req.company_filter,
                year_filter=req.year_filter,
            ):
                ev_type = ev.get("type")
                if ev_type == "content":
                    chunk = str(ev.get("content") or "")
                    if chunk:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        full_text += chunk
                        yield _sse("content", {"text": chunk})
                elif ev_type == "done":
                    raw_docs = ev.get("docs") or []
                    captured_docs = [
                        {
                            "company": d.metadata.get("company", ""),
                            "year": d.metadata.get("year", ""),
                            "period": d.metadata.get("period", ""),
                            "accounting_standard": d.metadata.get("accounting_standard", ""),
                            "kap_url": d.metadata.get("kap_url", ""),
                            "file_name": d.metadata.get("file_name", ""),
                            "page": d.metadata.get("page", ""),
                            "snippet": (d.page_content or "")[:220].replace("\n", " ").strip(),
                        }
                        for d in raw_docs[:6]
                    ]
                    captured_struct = ev.get("structured_sources") or []
                    captured_guard = ev.get("guard_result") or {}
                    captured_tickers = ev.get("detected_tickers") or []
                    captured_details_md = str(ev.get("details_markdown") or "")
                    cache_hit = bool(ev.get("cache_hit", False))

            out_guard = validate_financial_output(full_text)
            final_text = out_guard.sanitized_text or full_text
            record_inference_event(
                trace_id=trace_id,
                event_type="cloudrun_chat_sse",
                provider=prov,
                model=model_label,
                ticker=captured_tickers[0] if captured_tickers else "BIST",
                ttft_ms=ttft_ms,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                cache_hit=cache_hit,
                input_chars=len(in_guard.sanitized_text),
                output_chars=len(final_text),
                status="ok",
                metadata={"guard_passed": bool(captured_guard.get("is_safe", True))},
            )
            yield _sse("done", {
                "trace_id": trace_id,
                "model_label": model_label,
                "final_text": final_text,
                "docs": captured_docs,
                "structured_sources": captured_struct,
                "detected_tickers": captured_tickers,
                "guard_result": captured_guard,
                "details_markdown": captured_details_md,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            })
        except Exception as exc:
            record_inference_event(
                trace_id=trace_id,
                event_type="cloudrun_chat_sse",
                provider=prov,
                model=model_label,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                input_chars=len(in_guard.sanitized_text),
                output_chars=len(full_text),
                status="error",
                error_type=type(exc).__name__,
            )
            yield _sse("error", {"detail": f"Analiz akışı sırasında hata: {exc}", "trace_id": trace_id})

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@cloudrun_router.post("/feedback")
def submit_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """DPO geri bildirim sinyalini (Faydalı=+1 / Eksik=-1) telemetri havuzuna kaydeder."""
    record_user_feedback(
        trace_id=req.trace_id,
        rating=req.rating,
        question=req.question,
        answer=req.answer,
        provider=req.provider,
        model=req.model,
    )
    return {"status": "ok", "trace_id": req.trace_id, "rating": req.rating}


@cloudrun_router.get("/market/{ticker}")
def get_market_bundle(
    ticker: str,
    period: str = Query(default="1y", pattern="^(1mo|3mo|6mo|1y|2y|5y)$"),
    currency: str = Query(default="TRY", pattern="^(TRY|USD)$"),
    live: bool = Query(default=True),
) -> Dict[str, Any]:
    """TradingView Lightweight Charts mum serisi + SMA200 + KAP pinleri + DuPont + Z/Z'' + Tuzak + 3 Dönem X-Ray."""
    from src.data_providers.kap_feed import get_recent_kap_disclosures
    from src.data_providers.market_data import fetch_ticker_market_data
    from src.domain.equity.dividend import calculate_dividend_metrics
    from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
    from src.domain.equity.earnings_surprise import analyze_earnings_surprise
    from src.domain.financials.multi_period_xray import build_multi_period_xray
    from src.domain.financials.trap_detector import detect_financial_traps_and_capex
    from src.services.api.report_generator import resolve_valuation_multiples

    sym = ticker.upper().replace(".IS", "").strip()
    cache_key = (sym, period, currency, bool(live))
    cached_resp = _ttl_cache_get(_MARKET_CACHE, cache_key)
    if cached_resp is not None:
        return cached_resp

    meta = BIST_100_COMPANIES.get(sym, {"name": get_company_for_ticker(sym) or sym, "sector": "BIST 100"})
    macro = get_live_macro_snapshot()

    df_hist, m_info = (fetch_ticker_market_data(sym, period=period) if live else (None, {}))
    m_info = m_info or {}

    candles: List[Dict[str, Any]] = []
    sma20: List[Dict[str, Any]] = []
    sma50: List[Dict[str, Any]] = []
    sma200: List[Dict[str, Any]] = []
    volumes: List[Dict[str, Any]] = []
    real_metrics: Optional[Dict[str, Any]] = None

    if df_hist is not None and not df_hist.empty:
        plot_df = convert_ohlcv_to_usd(df_hist, fallback_spot_usdtry=macro["usd_try"]) if currency == "USD" else df_hist
        for dt_idx, row in plot_df.iterrows():
            day_str = dt_idx.strftime("%Y-%m-%d")
            o, h, l_val, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            v = float(row.get("Volume", 0.0) or 0.0)
            candles.append({"time": day_str, "open": round(o, 2), "high": round(h, 2), "low": round(l_val, 2), "close": round(c, 2)})
            volumes.append({"time": day_str, "value": round(v, 0), "up": c >= o})
            if "SMA20" in plot_df.columns and row["SMA20"] == row["SMA20"]:
                sma20.append({"time": day_str, "value": round(float(row["SMA20"]), 2)})
            if "SMA50" in plot_df.columns and row["SMA50"] == row["SMA50"]:
                sma50.append({"time": day_str, "value": round(float(row["SMA50"]), 2)})
            if "SMA200" in plot_df.columns and row["SMA200"] == row["SMA200"]:
                sma200.append({"time": day_str, "value": round(float(row["SMA200"]), 2)})

        close_s = df_hist["Close"].dropna()
        if len(close_s) >= 2 and float(close_s.iloc[0]) > 0:
            p_days = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730, "5y": 1825}.get(period, 365)
            nom_ret = ((float(close_s.iloc[-1]) / float(close_s.iloc[0])) - 1.0) * 100.0
            real_metrics = compute_real_return_metrics(nom_ret, horizon_days=p_days, macro_snapshot=macro)

    kap_events = get_recent_kap_disclosures(ticker_filter=sym, limit=12, allow_live=live) or []
    dupont = calculate_dupont_model(sym, use_live_yfinance=False)
    altman = calculate_altman_z_score(sym, dupont)
    fb_pe, fb_pb = resolve_valuation_multiples(sym)
    pe_final = m_info.get("pe_ratio") or fb_pe
    pb_final = m_info.get("pb_ratio") or fb_pb
    traps = detect_financial_traps_and_capex(sym, pe_ratio=pe_final, pb_ratio=pb_final, dupont_override=dupont)

    xray_raw = build_multi_period_xray(sym)
    xray_clean = {k: v for k, v in xray_raw.items() if k != "comparison_df"}
    if xray_raw.get("available") and xray_raw.get("comparison_df") is not None and not xray_raw["comparison_df"].empty:
        xray_clean["table_rows"] = xray_raw["comparison_df"].to_dict(orient="records")
    else:
        xray_clean["table_rows"] = []

    surprise = analyze_earnings_surprise(sym)
    dividend = calculate_dividend_metrics(sym)

    result = _clean_json({
        "ticker": sym,
        "company_name": meta.get("name", sym),
        "sector": meta.get("sector", "BIST 100"),
        "period": period,
        "currency": currency,
        "macro": macro,
        "metrics": {
            **m_info,
            "pe_ratio": pe_final,
            "pb_ratio": pb_final,
        },
        "real_return": real_metrics,
        "candles": candles,
        "volumes": volumes,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "kap_events": kap_events,
        "dupont": dupont,
        "altman": altman,
        "traps": traps,
        "xray": xray_clean,
        "earnings_surprise": surprise,
        "dividend": dividend,
    })
    _ttl_cache_set(_MARKET_CACHE, cache_key, result)
    return result


@cloudrun_router.get("/reports/{ticker}/one-page-pdf")
def download_one_page_pdf(ticker: str) -> Response:
    """Seçili hisse için tek sayfalık A4 Equity Research PDF raporunu indirir."""
    from src.data_providers.kap_feed import get_recent_kap_disclosures
    from src.data_providers.market_data import fetch_ticker_market_data
    from src.reporting.committee_pdf import generate_one_page_research_pdf_bytes
    from src.services.api.report_generator import resolve_valuation_multiples
    from src.services.api.schemas import FundamentalReport

    sym = ticker.upper().replace(".IS", "").strip()
    meta = BIST_100_COMPANIES.get(sym, {"name": get_company_for_ticker(sym) or sym})
    _, m_info = fetch_ticker_market_data(sym, period="3mo")
    fb_pe, fb_pb = resolve_valuation_multiples(sym)
    kap_ev = get_recent_kap_disclosures(ticker_filter=sym, limit=5, allow_live=False) or []

    rep_obj = None
    rf = REPORTS_DIR / f"{sym}_latest.json"
    if rf.exists():
        try:
            rep_obj = FundamentalReport(**json.loads(rf.read_text(encoding="utf-8")))
        except Exception:
            rep_obj = None

    pdf_bytes = generate_one_page_research_pdf_bytes(
        ticker=sym,
        company_name=meta.get("name", sym),
        market_data=m_info or {},
        kap_events=kap_ev,
        report=rep_obj,
        pe_override=fb_pe,
        pb_override=fb_pb,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="MG_Equity_Research_{sym}.pdf"'},
    )


@cloudrun_router.get("/compare")
def compare_stocks(
    tickers: str = Query(default="THYAO,PGSUS", description="Virgülle ayrılmış 2 veya 3 BIST kodu"),
    live: bool = Query(default=True),
) -> Dict[str, Any]:
    """2'li veya 3'lü Hisse Düellosu: 10 kriter skorbordu, 5D radar, 6A normalize getiri ve KAP kartları."""
    from src.data_providers.market_data import fetch_ticker_market_data
    from src.domain.equity.comparison import (
        PEER_RIVAL_PRESETS,
        PEER_TRIPLE_PRESETS,
        build_head_to_head_scoreboard,
        extract_company_peer_snapshot,
        generate_peer_comparison_summary,
        get_5d_profile_scores,
    )
    from src.domain.financials.multi_period_xray import get_standard_comparison_warning
    from src.services.api.report_generator import FundamentalReportGenerator, resolve_valuation_multiples
    from src.services.api.schemas import FundamentalReport

    syms = [s.upper().replace(".IS", "").strip() for s in tickers.split(",") if s.strip()]
    syms = list(dict.fromkeys(syms))[:3]
    if len(syms) < 2:
        raise HTTPException(status_code=400, detail="Kıyaslama için en az 2 farklı BIST hisse kodu gereklidir.")

    cmp_cache_key = (tuple(syms), bool(live))
    cached_cmp = _ttl_cache_get(_COMPARE_CACHE, cmp_cache_key)
    if cached_cmp is not None:
        return cached_cmp

    gen = FundamentalReportGenerator()

    def _load_rep(s: str) -> FundamentalReport:
        rf = REPORTS_DIR / f"{s}_latest.json"
        if rf.exists():
            try:
                return FundamentalReport(**json.loads(rf.read_text(encoding="utf-8")))
            except Exception:
                pass
        return gen.generate_report(s)

    reps: List[FundamentalReport] = []
    snaps: List[Dict[str, Any]] = []
    radar_map: Dict[str, Dict[str, float]] = {}
    ret_6m: Dict[str, Optional[float]] = {}
    rel_series: Dict[str, List[Dict[str, Any]]] = {}

    for s in syms:
        rep = _load_rep(s)
        reps.append(rep)
        df_h, m_i = (fetch_ticker_market_data(s, period="6mo") if live else (None, {}))
        fb_pe, fb_pb = resolve_valuation_multiples(s, rep)
        snaps.append(extract_company_peer_snapshot(s, rep, m_i or {}, fb_pe, fb_pb))
        radar_map[s] = get_5d_profile_scores(rep)
        if df_h is not None and not df_h.empty and "Close" in df_h.columns:
            cs = df_h["Close"].dropna()
            if len(cs) >= 2 and float(cs.iloc[0]) > 0:
                base = float(cs.iloc[0])
                ret_6m[s] = round(((float(cs.iloc[-1]) / base) - 1.0) * 100.0, 2)
                rel_series[s] = [
                    {"date": idx.strftime("%Y-%m-%d"), "value": round((float(val) / base) * 100.0, 2)}
                    for idx, val in cs.items()
                ]
            else:
                ret_6m[s] = None
                rel_series[s] = []
        else:
            ret_6m[s] = None
            rel_series[s] = []

    h2h = build_head_to_head_scoreboard(
        snaps[0],
        snaps[1],
        ret_6m_a=ret_6m.get(syms[0]),
        ret_6m_b=ret_6m.get(syms[1]),
        snap_c=snaps[2] if len(snaps) == 3 else None,
        ret_6m_c=ret_6m.get(syms[2]) if len(syms) == 3 else None,
    )
    summary = generate_peer_comparison_summary(reps[0], reps[1])

    warnings: List[str] = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            w = get_standard_comparison_warning(syms[i], syms[j])
            if w and w not in warnings:
                warnings.append(w)

    cmp_result = _clean_json({
        "tickers": syms,
        "snapshots": snaps,
        "radar": radar_map,
        "returns_6m": ret_6m,
        "relative_series": rel_series,
        "scoreboard": h2h,
        "summary": summary,
        "warnings": warnings,
        "presets_2": [{"label": p[0], "tickers": [p[1], p[2]]} for p in PEER_RIVAL_PRESETS],
        "presets_3": [{"label": p[0], "tickers": [p[1], p[2], p[3]]} for p in PEER_TRIPLE_PRESETS],
    })
    _ttl_cache_set(_COMPARE_CACHE, cmp_cache_key, cmp_result)
    return cmp_result


@cloudrun_router.get("/macro/presets")
def get_macro_presets() -> Dict[str, Any]:
    from src.domain.macro.simulator import MACRO_REGIME_PRESETS

    return _clean_json({"presets": MACRO_REGIME_PRESETS})


@cloudrun_router.post("/macro/simulate")
def run_macro_simulation(req: MacroSimulateRequest) -> Dict[str, Any]:
    """USD/TRY, TCMB politika faizi ve Brent petrol şok simülasyonu + BIST Dayanıklılık Ligi."""
    from src.domain.macro.simulator import (
        MACRO_REGIME_PRESETS,
        simulate_macro_shock,
        simulate_sector_leaderboard_under_shock,
    )

    sym = req.ticker.upper().replace(".IS", "").strip()
    sim = simulate_macro_shock(
        ticker=sym,
        fx_shock_pct=req.fx_shock_pct,
        rate_shock_bps=req.rate_shock_bps,
        oil_shock_pct=req.oil_shock_pct,
    )
    leaderboard = simulate_sector_leaderboard_under_shock(
        fx_shock_pct=req.fx_shock_pct,
        rate_shock_bps=req.rate_shock_bps,
        oil_shock_pct=req.oil_shock_pct,
    )
    return _clean_json({
        "simulation": sim,
        "leaderboard": leaderboard,
        "presets": MACRO_REGIME_PRESETS,
    })


@cloudrun_router.get("/portfolio/templates")
def get_portfolio_templates() -> Dict[str, Any]:
    from src.domain.portfolio.risk_desk import PORTFOLIO_TEMPLATES

    return _clean_json({"templates": PORTFOLIO_TEMPLATES})


@cloudrun_router.post("/portfolio/analyze")
def analyze_portfolio_endpoint(req: PortfolioAnalyzeRequest) -> Dict[str, Any]:
    """Birleşik BIST + TEFAS Markowitz optimizasyonu, VaR/CVaR, Efektif Maruziyet ve 4 Kriz Stres Testi."""
    from src.domain.portfolio.risk_desk import PORTFOLIO_TEMPLATES, analyze_unified_portfolio

    raw_holdings = [h.model_dump() for h in req.holdings]
    res = analyze_unified_portfolio(
        raw_holdings,
        portfolio_value_tl=req.portfolio_value_tl,
        max_single_weight=req.max_single_weight,
        use_live_network=req.use_live_network,
    )
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])

    # pandas Series olan drawdown_series alanını JSON'a çevir
    risk_clean = {k: v for k, v in (res.get("risk") or {}).items() if k != "drawdown_series"}
    return _clean_json({
        "holdings": res.get("holdings", []),
        "exposure": res.get("exposure", {}),
        "optimization": {
            "max_sharpe": res["optimization"]["max_sharpe"],
            "min_vol": res["optimization"]["min_vol"],
            "risk_parity": res["optimization"]["risk_parity"],
            "max_single_weight_cap_pct": res["optimization"]["max_single_weight_cap_pct"],
        },
        "risk": risk_clean,
        "macro_snapshot": res.get("macro_snapshot", {}),
        "templates": PORTFOLIO_TEMPLATES,
    })


@cloudrun_router.get("/kap/feed")
def get_kap_feed(
    ticker: str = Query(default="Tümü"),
    category: str = Query(default="Tümü"),
    scope: str = Query(default="BIST 100"),
    days_back: int = Query(default=7, ge=1, le=90),
    limit: int = Query(default=30, ge=1, le=100),
    live: bool = Query(default=True),
) -> Dict[str, Any]:
    """Canlı KAP bildirim akışını JSON formatında döner."""
    from src.data_providers.kap_feed import get_recent_kap_disclosures

    items = get_recent_kap_disclosures(
        ticker_filter=ticker,
        category_filter=category,
        scope=scope,
        days_back=days_back,
        limit=limit,
        allow_live=live,
    )
    return _clean_json({"count": len(items), "items": items})


@cloudrun_router.get("/workspace/sync")
def export_workspace(user_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    """Kullanıcı çalışma alanı (izleme listesi, portföy, notlar, alarmlar) JSON yedeğini döner."""
    from src.core.storage import export_user_workspace_backup, is_persistent_cloud_db_active

    return {
        "cloud_db_active": is_persistent_cloud_db_active(),
        "backup": json.loads(export_user_workspace_backup(user_id=user_id)),
    }


@cloudrun_router.post("/workspace/sync")
def import_workspace(req: WorkspaceSyncPayload) -> Dict[str, Any]:
    """JSON yedekten kullanıcı çalışma alanını geri yükler (Upstash Redis varsa buluta senkronlar)."""
    from src.core.storage import import_user_workspace_backup

    try:
        counts = import_user_workspace_backup(req.backup_json, user_id=req.user_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Yedek geçersiz: {exc}")
    return {"status": "ok", "imported": counts}


@cloudrun_router.post("/analytics/visit")
def track_visitor_event(payload: VisitPayload, request: Request) -> Dict[str, Any]:
    """Gizlilik dostu ziyaretçi olayını (cihaz, OS, ülke/şehir, kaynak) kaydeder."""
    from src.services.observability.visitor_analytics import record_visit

    fwd = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = fwd or (request.client.host if request.client else "")
    ua = request.headers.get("user-agent", "")
    record_visit(
        client_ip=client_ip,
        user_agent=ua,
        route=payload.route,
        referrer=payload.referrer,
        utm_source=payload.utm_source,
        headers=dict(request.headers),
        allow_geo_lookup=True,
    )
    return {"status": "ok"}


@cloudrun_router.get("/analytics/summary")
def get_visitor_analytics_summary(
    request: Request,
    days: int = Query(default=30, ge=1, le=365),
    key: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Yönetici ziyaretçi analitiği özetini döner (ADMIN_ANALYTICS_KEY / FINANCIAL_API_KEY korumalı)."""
    from src.services.observability.visitor_analytics import get_analytics_summary

    valid_keys = [
        os.environ.get(name, "").strip()
        for name in ("ADMIN_ANALYTICS_KEY", "FINANCIAL_API_KEY", "BIST_API_KEY")
        if os.environ.get(name, "").strip()
    ]
    if valid_keys:
        provided = (
            (request.headers.get("x-api-key") or "").strip()
            or ((request.headers.get("authorization") or "").replace("Bearer ", "").strip())
            or (key or "").strip()
        )
        if not provided or not any(hmac.compare_digest(provided, vk) for vk in valid_keys):
            raise HTTPException(status_code=401, detail="Geçersiz veya eksik analitik anahtarı.")

    summary = get_analytics_summary(days=days)
    summary["auth_configured"] = bool(valid_keys)
    return _clean_json(summary)
