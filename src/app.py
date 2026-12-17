import os
import sys
import time
import json
import io
import html as html_lib
import base64
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw

# Proje kökünü sys.path'e ekle
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
from src.config import (
    GOOGLE_API_KEY,
    DEFAULT_LLM_MODEL,
    ADVANCED_LLM_MODEL,
    COMPANIES,
    SUPPORTED_YEARS,
    VECTORSTORE_DIR,
    FORECASTER_BASE_URL,
    REPORTS_DIR,
    TICKER_TO_COMPANY,
    get_company_for_ticker,
    get_ticker_for_company,
)
import plotly.graph_objects as go
import importlib

# Streamlit Cloud canlı hot-reload:
# - Normal menü tıklamalarında yalnızca `src/app.py` mtime'ına bakar (<0.02 ms, sıfır disk taraması).
# - `git pull` / deploy algılandığında (veya önceki deploy'dan sys.modules'da kalmış modül varsa)
#   import satırlarından ÖNCE `_reload_module_if_changed` ile değişen `src.*` modüllerini tazeler.
# - `src.network` gibi süreç-geneli singleton (Circuit Breaker) tutan modüller ve pytest oturumu
#   asla reload edilmez (nesne kimliği bölünmesini önler).
_HOT_RELOAD_MODULE_NAMES = (
    "src.theme",
    "src.market_data",
    "src.kap_feed",
    "src.llm_provider",
    "src.rag.guard",
    "src.rag.fts_store",
    "src.rag.reranker",
    "src.rag.table_aligner",
    "src.rag.engine",
    "src.financials.kap_xbrl_extractor",
    "src.financials.multi_period_xray",
    "src.macro_data",
    "src.portfolio_risk_desk",
    "src.observability.ops_analytics",
    "src.observability.health_contract",
    "src.rag.stream_utils",
    "src.rag.qualitative_cache",
    "src.alerts.alert_engine",
    "src.alerts.telegram_notifier",
    "src.auth",
    "src.committee_pdf",
    "src.integration.forecaster_bridge",
    "src.visualizations",
    "src.comparison",
    "src.portfolio",
    "src.dupont_analysis",
    "src.market_heatmap",
    "src.screener",
    "src.integration.report_generator",
    "src.export_report",
    "src.chat_export",
)


@st.cache_resource(show_spinner=False)
def _get_hot_reload_state() -> Dict[str, Any]:
    return {"app_mtime": None, "mod_mtimes": {}}


def _reload_module_if_changed(mod, mod_mtimes: Optional[Dict[str, float]] = None, force_if_untracked: bool = False) -> None:
    try:
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            return
        mod_name = getattr(mod, "__name__", mod_file)
        curr_mtime = os.path.getmtime(mod_file)
        if mod_mtimes is not None:
            prev_mtime = mod_mtimes.get(mod_name)
            if (prev_mtime is not None and curr_mtime != prev_mtime) or (force_if_untracked and prev_mtime is None):
                mod = importlib.reload(mod)
            mod_mtimes[mod_name] = curr_mtime
        else:
            prev_mtime = getattr(mod, "__mg_loaded_mtime__", None)
            if prev_mtime is not None and curr_mtime != prev_mtime:
                mod = importlib.reload(mod)
            setattr(mod, "__mg_loaded_mtime__", curr_mtime)
    except Exception:
        pass


def _sync_hot_reloaded_modules() -> None:
    if "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST"):
        return
    state = _get_hot_reload_state()
    try:
        curr_app_mtime = os.path.getmtime(__file__)
    except OSError:
        return

    prev_app_mtime = state.get("app_mtime")
    if prev_app_mtime is not None and curr_app_mtime == prev_app_mtime:
        return

    state["app_mtime"] = curr_app_mtime
    mod_mtimes: Dict[str, float] = state["mod_mtimes"]
    for _mod_name in _HOT_RELOAD_MODULE_NAMES:
        _mod = sys.modules.get(_mod_name)
        if _mod is not None:
            _reload_module_if_changed(_mod, mod_mtimes=mod_mtimes, force_if_untracked=True)


_sync_hot_reloaded_modules()

# Hafif çekirdek importlar (LangChain/FAISS/RAG motoru yalnızca sohbet veya rapor anında lazy-load edilir -> ~11 sn hızlı açılış!)
from src.data_collection.kap_downloader import BIST_100_COMPANIES
from src.integration.models import FundamentalReport
from src.market_data import fetch_ticker_market_data, create_candlestick_chart
from src.comparison import (
    PEER_RIVAL_PRESETS,
    build_head_to_head_scoreboard,
    create_comparison_radar_chart,
    create_dupont_comparison_bar_chart,
    create_relative_performance_chart,
    extract_company_peer_snapshot,
    generate_peer_comparison_summary,
)
from src.export_report import generate_executive_html_report, generate_executive_pdf_report
from src.committee_pdf import generate_committee_pdf_bytes, generate_committee_html_bulletin
from src.integration.forecaster_bridge import get_bidirectional_forecaster_signal
from src.auth import (
    authenticate_user,
    create_guest_session,
    migrate_guest_data_to_user,
    register_user,
)
from src.kap_feed import get_recent_kap_disclosures
from src.portfolio import analyze_portfolio, create_sector_donut_chart, create_portfolio_radar_chart
from src.macro_data import (
    get_live_macro_snapshot,
    compute_real_return_metrics,
    convert_ohlcv_to_usd,
)
from src.portfolio_risk_desk import (
    analyze_unified_portfolio,
    create_efficient_frontier_chart,
    create_effective_exposure_chart,
    create_stress_test_bar_chart,
)
from src.observability.ops_analytics import (
    get_llmops_kpis,
    get_latency_timeseries,
    get_low_rated_or_flagged_traces,
    get_recent_traces,
    get_provider_performance_breakdown,
    get_latency_sla_buckets,
    save_curated_dpo_pair,
    list_curated_dpo_pairs,
    delete_curated_dpo_pair,
    export_curated_dpo_jsonl,
    get_system_health_matrix,
    create_llmops_latency_chart,
    create_provider_donut_chart,
    create_top_tickers_bar_chart,
    create_sla_buckets_chart,
)
from src.user_storage import load_user_portfolio, save_user_portfolio
from src.alerts.alert_engine import (
    AlertRule,
    load_alert_rules,
    save_alert_rules,
    load_alert_state,
)
from src.alerts.telegram_notifier import (
    get_telegram_credentials,
    send_telegram_message,
    format_alert_telegram_html,
)
from src.fund_data import TEFAS_FUND_CATALOG
from src.dupont_analysis import calculate_dupont_model, calculate_altman_z_score, create_dupont_breakdown_chart
from src.financials.multi_period_xray import (
    build_multi_period_xray,
    create_multi_period_profitability_chart,
    create_balance_sheet_leverage_chart,
    get_standard_comparison_warning,
)
from src.market_heatmap import get_heatmap_dataset, create_bist_treemap
from src.screener import build_screener_universe, filter_and_rank_screener
from src.earnings_surprise import analyze_earnings_surprise, create_growth_comparison_chart
from src.dividend_analysis import calculate_dividend_metrics, create_dividend_chart
from src.macro_sensitivity import analyze_macro_sensitivity, create_sensitivity_tornado_chart
from src.user_storage import (
    load_watchlist,
    add_to_watchlist,
    remove_from_watchlist,
    load_saved_notes,
    add_saved_note,
    delete_saved_note,
    load_model_settings,
    save_model_settings,
)
from src.chat_export import (
    export_chat_history_markdown,
    export_chat_history_html,
    export_chat_history_pdf,
    resolve_export_ticker_scope,
)
from src.visualizations import (
    create_quant_spider_chart,
    create_dupont_sankey_chart,
    detect_visualizable_tickers_from_text,
    create_fund_spider_chart,
    create_fund_comparison_charts,
    detect_visualizable_fund_codes_from_text,
)
from src.fund_data import TEFAS_FUND_CATALOG, get_fund_categories, list_catalog_funds
from src.agents.fund_agent import FundQuantAgent
from src.macro_simulator import (
    MACRO_REGIME_PRESETS,
    simulate_macro_shock,
    simulate_sector_leaderboard_under_shock,
    create_whatif_waterfall_chart,
    create_whatif_before_after_chart,
)
from src.guardrails import validate_financial_output, validate_user_input
from src.observability.telemetry import (
    generate_trace_id,
    record_inference_event,
    record_user_feedback,
)

# --- CHATBOT LOGO VE AVATAR YAPILANDIRMASI ---
AVATAR_ORIGINAL_PATH = project_root / "png" / "Chatbot_avatar_logo_design_ae724d6f.jpg"
AVATAR_SQUARE_PATH = project_root / "png" / "chatbot_avatar.png"

def get_circular_image(img: Image.Image) -> Image.Image:
    """Görseli dairesel formatta kırparak köşelerini tamamen şeffaf (RGBA) yapar."""
    img_rgba = img.convert("RGBA")
    w, h = img_rgba.size
    min_dim = min(w, h)
    left = (w - min_dim) // 2
    top = (h - min_dim) // 2
    square = img_rgba.crop((left, top, left + min_dim, top + min_dim))
    
    scale = 4
    large_size = min_dim * scale
    mask = Image.new("L", (large_size, large_size), 0)
    draw_mask = ImageDraw.Draw(mask)
    padding = 4 * scale
    draw_mask.ellipse((padding, padding, large_size - padding, large_size - padding), fill=255)
    mask = mask.resize((min_dim, min_dim), Image.Resampling.LANCZOS)
    
    circular = square.copy()
    circular.putalpha(mask)
    return circular

@st.cache_resource(show_spinner=False)
def _load_brand_assets():
    """Logo ve Base64 kodlamasını sunucu ömrü boyunca yalnızca 1 kez çalıştırır (her menü tıklamasında 0 ms)."""
    c_avatar = None
    p_favicon = None
    b64_str = ""
    try:
        loaded = None
        if AVATAR_SQUARE_PATH.exists():
            loaded = Image.open(AVATAR_SQUARE_PATH)
            loaded.load()
            if loaded.mode != "RGBA":
                loaded = get_circular_image(loaded)
        elif AVATAR_ORIGINAL_PATH.exists():
            raw = Image.open(AVATAR_ORIGINAL_PATH)
            loaded = get_circular_image(raw)
            loaded.load()
        if loaded is not None:
            c_avatar = loaded
            p_favicon = loaded
            buf = io.BytesIO()
            loaded.resize((96, 96)).save(buf, format="PNG")
            b64_str = base64.b64encode(buf.getvalue()).decode()
    except Exception:
        pass
    return c_avatar, p_favicon, b64_str


CHATBOT_AVATAR, PAGE_FAVICON, LOGO_B64 = _load_brand_assets()

ASSISTANT_AVATAR = CHATBOT_AVATAR
USER_AVATAR = None

# --- SAYFA YAPILANDIRMASI ---
st.set_page_config(
    page_title="BIST Finansal Analist Asistanı",
    page_icon=PAGE_FAVICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- DEEP-LINKING (URL QUERY PARAMS DESTEĞİ - 1. ADIM) ---
query_params = st.query_params
if str(query_params.get("mode", "")).strip().lower() == "health":
    from src.observability.health_contract import build_health_payload, build_observability_summary

    _hc = build_health_payload(include_live_checks=False)
    _obs = build_observability_summary(window_days=7)
    _sum = _hc["summary"]
    st.title("Financial Analyst ChatBot — ControlCenter Health & Telemetry")
    st.caption(
        f"Servis: {_hc['service']} | Sürüm: {_hc['version']} | "
        f"Durum: {_hc['status'].upper()} | Zaman (UTC): {_hc['checked_at']}"
    )
    _c1, _c2, _c3, _c4 = st.columns(4)
    _c1.metric("Genel Durum", _hc["status"].upper())
    _c2.metric("Sağlıklı Bileşen", f"{_sum['healthy']} / {_sum['total']}", f"%{_sum['health_score_pct']}")
    _c3.metric("KAP XBRL Kapsamı", f"{int(_hc['metrics'].get('kap_xbrl_companies', 0))} Şirket")
    _c4.metric("7G Toplam Sorgu", f"{_obs['total_requests']}", f"P95: {_obs['p95_latency_ms']} ms")
    st.dataframe(pd.DataFrame(_hc["components"]), use_container_width=True, hide_index=True)
    with st.expander("ControlCenter Ham JSON Sözleşmesi (/health)", expanded=True):
        st.json(_hc)
    with st.expander("Zero-PII Gözlemlenebilirlik Özeti (/api/v1/observability/summary)", expanded=False):
        st.json(_obs)
    st.stop()

raw_ticker_param = query_params.get("ticker") or query_params.get("symbol")
url_ticker = raw_ticker_param.upper().strip() if raw_ticker_param else None

# Ticker'a karşılık gelen şirket adını belirle
url_company_name = get_company_for_ticker(url_ticker) if url_ticker else None

# --- SANZO WADA (A DICTIONARY OF COLOR COMBINATIONS · COMBINATION #268) DARK EDITORIAL CSS ---
# Deep Slate Olive (#253122) · Raw Sienna (#BB7125) · Nile Blue (#BCE4E5) · Light Brown Drab (#B59392)
st.markdown("""
<style>
    :root {
        --sw-canvas: #111611;
        --sw-sidebar: #161C15;
        --sw-surface: #1A2219;
        --sw-olive: #253122;
        --sw-border: #2D392A;
        --sw-border-strong: #3E4E3A;
        --sw-sienna: #BB7125;
        --sw-sienna-light: #D68C45;
        --sw-nile: #BCE4E5;
        --sw-drab: #B59392;
        --sw-text: #F2EFE9;
        --sw-text-muted: #9B968D;
        --sw-pos: #A3C586;
        --sw-neg: #E08679;
    }

    /* Global zemin ve sıcak Washi parşömen tipografi */
    .stApp {
        background-color: var(--sw-canvas);
        color: var(--sw-text);
    }

    /* Finansal metrik ve tablolarda hizalı rakamlar (tabular-nums) */
    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    [data-testid="stDataFrame"] {
        font-variant-numeric: tabular-nums;
    }

    /* Kurumsal Metrik Kartları */
    [data-testid="stMetric"] {
        background: rgba(26, 34, 25, 0.72) !important;
        border: 1px solid var(--sw-border) !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22) !important;
    }
    [data-testid="stMetricLabel"] {
        color: var(--sw-text-muted) !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: var(--sw-text) !important;
        font-weight: 700 !important;
    }

    /* Sol Kenar Çubuğu (Sidebar — Deep Slate Olive Night) */
    [data-testid="stSidebar"] {
        background-color: var(--sw-sidebar) !important;
        border-right: 1px solid var(--sw-border) !important;
    }

    /* Multiselect / TEFAS Fon Seçici Etiketleri (Sert Mavi Yerine Mat Deep Slate Olive + Raw Sienna) */
    [data-baseweb="tag"] {
        background-color: #253122 !important;
        color: #F2EFE9 !important;
        border: 1px solid rgba(187, 113, 37, 0.62) !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        font-size: 0.80rem !important;
        padding: 2px 8px !important;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25) !important;
        transition: all 0.16s ease !important;
    }
    [data-baseweb="tag"]:hover {
        background-color: #2F3F2B !important;
        border-color: #D68C45 !important;
    }
    [data-baseweb="tag"] span[role="presentation"],
    [data-baseweb="tag"] svg {
        color: #D68C45 !important;
        fill: #D68C45 !important;
    }

    /* Selectbox, Multiselect, TextInput ve NumberInput Kutuları */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"] {
        background-color: #182017 !important;
        border-color: var(--sw-border) !important;
        color: var(--sw-text) !important;
        border-radius: 9px !important;
    }
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"] > div:focus-within {
        border-color: var(--sw-sienna) !important;
        box-shadow: 0 0 0 2px rgba(187, 113, 37, 0.22) !important;
    }
    /* Dropdown açılır menü */
    [data-baseweb="popover"] ul[role="listbox"] {
        background-color: #161C15 !important;
        border: 1px solid var(--sw-border-strong) !important;
    }
    [data-baseweb="popover"] li[role="option"]:hover,
    [data-baseweb="popover"] li[aria-selected="true"] {
        background-color: rgba(187, 113, 37, 0.18) !important;
        color: #F2EFE9 !important;
    }

    /* Sekmeler (st.tabs — Raw Sienna aktif alt çizgi) */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 6px !important;
        border-bottom: 1px solid var(--sw-border) !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: var(--sw-text-muted) !important;
        font-weight: 600 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 14px !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #F2EFE9 !important;
        background-color: rgba(187, 113, 37, 0.12) !important;
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: var(--sw-sienna) !important;
    }

    /* Expander ve Diyalog (Modal) Pencereleri */
    [data-testid="stExpander"] {
        background-color: rgba(26, 34, 25, 0.55) !important;
        border: 1px solid var(--sw-border) !important;
        border-radius: 10px !important;
    }
    [data-testid="stDialog"] > div > div {
        background-color: #161C15 !important;
        border: 1px solid var(--sw-border-strong) !important;
        border-radius: 14px !important;
    }

    /* Başlık ve Alt Başlık */
    .main-header {
        font-size: 2.15rem;
        font-weight: 800;
        color: #F2EFE9;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .main-header .brand-highlight {
        color: #D68C45;
    }
    .main-header .version-tag {
        font-size: 0.78rem;
        color: #BCE4E5;
        font-weight: 600;
        padding: 3px 8px;
        background: rgba(188, 228, 229, 0.10);
        border: 1px solid rgba(188, 228, 229, 0.28);
        border-radius: 6px;
        margin-left: 6px;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #9B968D;
        line-height: 1.5;
        margin-bottom: 1.2rem;
    }

    /* Durum ve Deep-Link Rozetleri */
    .status-badge {
        display: inline-flex;
        align-items: center;
        background-color: rgba(127, 166, 101, 0.14);
        color: #A3C586;
        font-size: 0.80rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 9999px;
        border: 1px solid rgba(163, 197, 134, 0.34);
        margin-bottom: 1rem;
    }
    .deep-link-badge {
        display: inline-flex;
        align-items: center;
        background-color: rgba(187, 113, 37, 0.14);
        color: #D68C45;
        font-size: 0.80rem;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 9999px;
        border: 1px solid rgba(187, 113, 37, 0.38);
        margin-bottom: 1rem;
        margin-left: 6px;
    }

    /* Şirket Rozetleri (Sanzo Wada Toprak/Mineral Pigmentleri) */
    .tag-akbank {
        background-color: rgba(200, 90, 74, 0.15);
        color: #E08679;
        border: 1px solid rgba(200, 90, 74, 0.36);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .tag-thy {
        background-color: rgba(181, 147, 146, 0.16);
        color: #D4B5B4;
        border: 1px solid rgba(181, 147, 146, 0.38);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .tag-tupras {
        background-color: rgba(187, 113, 37, 0.16);
        color: #D68C45;
        border: 1px solid rgba(187, 113, 37, 0.38);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }
    .tag-eregli {
        background-color: rgba(188, 228, 229, 0.14);
        color: #BCE4E5;
        border: 1px solid rgba(188, 228, 229, 0.35);
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.78rem;
    }

    /* Kaynak / Alıntı Kartı (Source Box) */
    .source-box {
        background-color: #182017;
        border: 1px solid #2D392A;
        border-left: 4px solid #BB7125;
        color: #CFCAC0;
        padding: 12px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 0.86rem;
        line-height: 1.5;
    }
    .source-box code {
        background-color: #253122 !important;
        color: #BCE4E5 !important;
        border: 1px solid rgba(188, 228, 229, 0.25) !important;
        padding: 1px 5px !important;
        border-radius: 4px !important;
    }

    /* BIST-Trend-Forecaster Köprü Kartı */
    .forecaster-card {
        background: linear-gradient(145deg, #182017 0%, #253122 100%);
        border: 1px solid rgba(187, 113, 37, 0.34);
        border-radius: 10px;
        padding: 14px 14px;
        margin-top: 10px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.38);
    }

    /* Sohbet Mesajı Kutuları (Merkezi Editoryal Okuma Sütunu) */
    [data-testid="stChatMessage"] {
        background-color: #161C15 !important;
        border: 1px solid #263124 !important;
        border-radius: 14px !important;
        margin-bottom: 0.9rem !important;
        max-width: 880px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding: 14px 18px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.26) !important;
    }

    /* Karşılama Ekranı (Hero Empty State) */
    .claude-hero-wrapper {
        max-width: 840px;
        margin: 2.2rem auto 1.4rem auto;
        text-align: center;
        padding: 28px 20px 14px 20px;
    }
    .claude-hero-logo {
        width: 72px;
        height: 72px;
        border-radius: 50%;
        object-fit: cover;
        border: 2px solid rgba(187, 113, 37, 0.65);
        box-shadow: 0 0 24px rgba(187, 113, 37, 0.28), 0 0 42px rgba(188, 228, 229, 0.10);
        margin-bottom: 16px;
    }
    .claude-hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        color: #F2EFE9;
        letter-spacing: -0.025em;
        margin-bottom: 8px;
        line-height: 1.25;
    }
    .claude-hero-sub {
        font-size: 0.94rem;
        color: #9B968D;
        max-width: 620px;
        margin: 0 auto 14px auto;
        line-height: 1.55;
    }
    .model-pill-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 9999px;
        margin-bottom: 8px;
    }
    .model-pill-mg {
        background: rgba(187, 113, 37, 0.16);
        color: #D68C45;
        border: 1px solid rgba(187, 113, 37, 0.44);
    }
    .model-pill-gemini {
        background: rgba(188, 228, 229, 0.12);
        color: #BCE4E5;
        border: 1px solid rgba(188, 228, 229, 0.35);
    }

    /* Alt Composer (Mesaj Gönderme + Model Seçici) Hizalaması */
    [data-testid="stBottom"] > div {
        max-width: 880px !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }
    [data-testid="stBottom"] [data-testid="stRadio"] > div {
        background: #161C15 !important;
        border: 1px solid #2D392A !important;
        border-radius: 12px !important;
        padding: 3px 6px !important;
        display: inline-flex !important;
        gap: 4px !important;
    }
    [data-testid="stBottom"] [data-testid="stRadio"] label {
        background: transparent !important;
        border-radius: 9px !important;
        padding: 4px 12px !important;
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        color: #9B968D !important;
        cursor: pointer !important;
        transition: all 0.18s ease !important;
        margin: 0 !important;
    }
    [data-testid="stBottom"] [data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(135deg, #8F5219 0%, #BB7125 65%, #C97D30 100%) !important;
        color: #F2EFE9 !important;
        border: 1px solid rgba(214, 140, 69, 0.65) !important;
        box-shadow: 0 0 12px rgba(187, 113, 37, 0.30) !important;
    }
    [data-testid="stBottom"] [data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }

    /* Özel Chatbot Avatarı Stili */
    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarCustom"] img,
    [data-testid="stChatMessage"] img {
        border-radius: 50% !important;
        object-fit: cover !important;
        border: 1.5px solid rgba(187, 113, 37, 0.50) !important;
        box-shadow: 0 0 10px rgba(187, 113, 37, 0.22) !important;
    }

    /* Standart Butonlar & Prompt Chips */
    div.stButton > button {
        background-color: #1A2219 !important;
        color: #CFCAC0 !important;
        border: 1px solid #2D392A !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        transition: all 0.18s ease-in-out !important;
    }
    div.stButton > button:hover {
        background-color: #253122 !important;
        color: #F2EFE9 !important;
        border-color: #BB7125 !important;
        box-shadow: 0 0 10px rgba(187, 113, 37, 0.22) !important;
    }
    div.stButton > button[kind="primary"],
    button[kind="primaryFormSubmit"] {
        background: linear-gradient(135deg, #9A5A1C 0%, #BB7125 100%) !important;
        color: #F2EFE9 !important;
        border: 1px solid #D68C45 !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="primary"]:hover,
    button[kind="primaryFormSubmit"]:hover {
        background: linear-gradient(135deg, #BB7125 0%, #D68C45 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 14px rgba(187, 113, 37, 0.34) !important;
    }

    /* Taban Chat Input Barı */
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(17, 22, 17, 0) 0%, rgba(17, 22, 17, 0.96) 40%, #111611 100%) !important;
        padding-bottom: 1.2rem !important;
        padding-top: 0.8rem !important;
    }
    [data-testid="stBottom"] > div {
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        z-index: 99 !important;
    }
    [data-testid="stChatInput"] > div {
        background-color: #182017 !important;
        border: 1.5px solid #2D392A !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(242, 239, 233, 0.04) !important;
        transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
        padding: 4px 8px !important;
    }
    [data-testid="stChatInput"] > div:hover {
        border-color: #3E4E3A !important;
    }
    [data-testid="stChatInput"] > div:focus-within {
        background-color: #1C251B !important;
        border-color: #BB7125 !important;
        box-shadow: 0 0 0 3px rgba(187, 113, 37, 0.18), 0 8px 25px rgba(0, 0, 0, 0.48) !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] div[data-baseweb="base-input"],
    [data-testid="stChatInput"] div[data-baseweb="textarea"] {
        background-color: transparent !important;
        border: none !important;
        outline: none !important;
        box-shadow: none !important;
        color: #F2EFE9 !important;
        font-size: 0.96rem !important;
        line-height: 1.5 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #7D7870 !important;
        font-weight: 400 !important;
    }
    [data-testid="stChatInputSubmitButton"] button,
    [data-testid="stChatInput"] button {
        background-color: transparent !important;
        border: none !important;
        color: #D68C45 !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stChatInputSubmitButton"] button:hover,
    [data-testid="stChatInput"] button:hover {
        background-color: rgba(187, 113, 37, 0.18) !important;
        color: #F2EFE9 !important;
        transform: scale(1.05) !important;
    }

    /* Sidebar Navigation Menüsü: Aktif Menü Sıcak Raw Sienna, Diğerleri Sakin Zeytin-Kömür */
    [data-testid="stSidebar"] .stButton {
        margin-bottom: -6px !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
    [data-testid="stSidebar"] button[kind="secondary"] {
        background: #121711 !important;
        color: #8E8A82 !important;
        border: 1px solid #20291E !important;
        border-radius: 9px !important;
        padding: 9px 14px !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        box-shadow: none !important;
        opacity: 0.78 !important;
        transition: all 0.18s ease-in-out !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p,
    [data-testid="stSidebar"] button[kind="secondary"] p {
        color: #8E8A82 !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        margin: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stSidebar"] button[kind="secondary"]:hover {
        background: #1E271D !important;
        color: #F2EFE9 !important;
        border-color: #3E4E3A !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover p,
    [data-testid="stSidebar"] button[kind="secondary"]:hover p {
        color: #F2EFE9 !important;
    }

    /* Aktif Menü -> Sanzo Wada Raw Sienna (#BB7125) Editoryal Vurgu */
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] button[kind="primary"] {
        background: linear-gradient(135deg, #8F5219 0%, #BB7125 65%, #C97D30 100%) !important;
        color: #F2EFE9 !important;
        border: 1px solid #D68C45 !important;
        border-radius: 9px !important;
        padding: 10px 14px !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        box-shadow: 0 2px 14px rgba(187, 113, 37, 0.34), inset 0 1px 0 rgba(242, 239, 233, 0.18) !important;
        opacity: 1 !important;
        transition: all 0.18s ease-in-out !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p,
    [data-testid="stSidebar"] button[kind="primary"] p {
        color: #F2EFE9 !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] input,
    [data-testid="stSidebar"] [data-testid="stRadio"] div[data-testid="stRadioCircle"],
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] iframe[height="1"] {
        opacity: 0 !important;
        pointer-events: none !important;
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        width: 1px !important;
        height: 1px !important;
        border: none !important;
        margin: 0 !important;
        padding: 0 !important;
    }
</style>
""", unsafe_allow_html=True)


# --- ENGINE VE REPORT GENERATOR ÖNBELLEKLEME ---
def get_vectorstore_version() -> str:
    """FAISS, FTS5 veya RAG/LLM çekirdek kodu değiştiğinde cache'i otomatik tazeleyen sürüm anahtarı."""
    idx_p = Path("vectorstore/db_faiss/index.faiss")
    fts_p = project_root / "data" / "kap_fulltext_fts.db"
    fts_gz = project_root / "data" / "kap_fulltext_fts.db.gz"
    eng_p = project_root / "src" / "rag" / "engine.py"
    grd_p = project_root / "src" / "rag" / "guard.py"
    llm_p = project_root / "src" / "llm_provider.py"
    idx_m = idx_p.stat().st_mtime if idx_p.exists() else 0.0
    fts_m = fts_p.stat().st_mtime if fts_p.exists() else (fts_gz.stat().st_mtime if fts_gz.exists() else 0.0)
    eng_m = eng_p.stat().st_mtime if eng_p.exists() else 0.0
    grd_m = grd_p.stat().st_mtime if grd_p.exists() else 0.0
    llm_m = llm_p.stat().st_mtime if llm_p.exists() else 0.0
    return f"v5.0:{idx_m:.0f}:{fts_m:.0f}:{eng_m:.0f}:{grd_m:.0f}:{llm_m:.0f}"

@st.cache_resource(show_spinner=False)
def load_rag_engine(
    model_choice: str,
    provider: str = "gemini",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    vs_version: str = ""
):
    from src.rag.engine import FinancialRAGEngine
    return FinancialRAGEngine(
        model_name=model_choice,
        provider=provider,
        base_url=base_url,
        api_key=api_key,
    )

@st.cache_resource(show_spinner=False)
def load_report_generator():
    from src.integration.report_generator import FundamentalReportGenerator
    return FundamentalReportGenerator()


def _resolve_multiples_lazy(ticker: str, report: Optional[FundamentalReport] = None) -> tuple:
    """F/K ve PD/DD çarpanlarını ağır RAG/report_generator importu olmadan hafifçe çözer."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    pe = getattr(report.key_metrics, "pe_ratio", None) if report and report.key_metrics else None
    pb = getattr(report.key_metrics, "pb_ratio", None) if report and report.key_metrics else None
    if pe is not None and pb is not None:
        return round(float(pe), 2), round(float(pb), 2)
    from src.integration.report_generator import resolve_valuation_multiples
    return resolve_valuation_multiples(sym, report)


@st.dialog("BIST Analytics — Hesap Erişimi")
def _render_auth_dialog() -> None:
    """Modern ortalanmış Giriş Yap / Hesap Oluştur penceresi."""
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, rgba(26, 34, 25, 0.95), rgba(37, 49, 34, 0.78));
                    border: 1px solid rgba(187, 113, 37, 0.28); border-radius: 12px;
                    padding: 14px 16px; margin-bottom: 14px;">
            <div style="font-size: 0.96rem; font-weight: 700; color: #F2EFE9; margin-bottom: 4px;">
                Kurumsal BIST Araştırma Hesabı
            </div>
            <div style="font-size: 0.78rem; color: #9B968D; line-height: 1.45;">
                İzleme listenizi, portföyünüzü ve analiz notlarınızı hesabınıza bağlayın.
                Misafir oturumundaki mevcut verileriniz giriş yapınca otomatik aktarılır.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_login, tab_register = st.tabs(["Giriş Yap", "Kayıt Ol"])
    curr_guest_id = (st.session_state.get("auth_user") or {}).get("user_id", "")

    with tab_login:
        with st.form("modal_login_form", clear_on_submit=False):
            login_user = st.text_input(
                "Kullanıcı Adı",
                placeholder="ör. molymen",
                key="modal_login_username",
            )
            login_pass = st.text_input(
                "Parola",
                type="password",
                placeholder="Parolanızı girin",
                key="modal_login_password",
            )
            submitted_login = st.form_submit_button(
                "Giriş Yap",
                type="primary",
                use_container_width=True,
            )
            if submitted_login:
                ok_l, msg_l, u_obj = authenticate_user(login_user, login_pass)
                if ok_l and u_obj:
                    migrate_guest_data_to_user(curr_guest_id, u_obj["user_id"])
                    st.session_state.auth_user = u_obj
                    st.toast(f"Hoş geldin, {u_obj['username']}!")
                    st.rerun()
                else:
                    st.error(msg_l)
        st.caption("5 hatalı denemede 60 saniye otomatik brute-force koruması uygulanır.")

    with tab_register:
        with st.form("modal_register_form", clear_on_submit=False):
            reg_user = st.text_input(
                "Kullanıcı Adı",
                placeholder="3–32 karakter (harf, rakam, _, ., -)",
                key="modal_reg_username",
            )
            reg_pass = st.text_input(
                "Parola",
                type="password",
                placeholder="En az 6 karakter",
                key="modal_reg_password",
            )
            reg_pass2 = st.text_input(
                "Parola (Tekrar)",
                type="password",
                placeholder="Parolanızı doğrulayın",
                key="modal_reg_password_confirm",
            )
            submitted_reg = st.form_submit_button(
                "Hesap Oluştur ve Başla",
                type="primary",
                use_container_width=True,
            )
            if submitted_reg:
                if reg_pass != reg_pass2:
                    st.error("Girdiğiniz parolalar eşleşmiyor. Lütfen kontrol edin.")
                else:
                    ok_r, msg_r, u_obj = register_user(reg_user, reg_pass)
                    if ok_r and u_obj:
                        migrate_guest_data_to_user(curr_guest_id, u_obj["user_id"])
                        st.session_state.auth_user = u_obj
                        st.toast(f"Hesap oluşturuldu! Hoş geldin, {u_obj['username']}.")
                        st.rerun()
                    else:
                        st.error(msg_r)
        st.caption("Parolalar PBKDF2-SHA256 (260.000 tur) ile şifrelenerek saklanır.")


@st.cache_data(ttl=60, show_spinner=False)
def get_cached_mg_llm_status(base_url: Optional[str], breaker_epoch: int = 0) -> Dict[str, Any]:
    """MG LLM /health durumunu 60 sn önbellekli ve 1.5 sn kısa timeout ile sorgular (404 devre kesicisi anında geçersiz kılar)."""
    from src.llm_provider import LLMProviderHub

    return LLMProviderHub.get_mg_llm_schedule_status(
        base_url=base_url,
        check_live=True,
        timeout=1.5,
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_tefas_comparison(codes_tuple: tuple, allow_live: bool = False) -> Dict[str, Any]:
    return FundQuantAgent.compare_funds_quant(list(codes_tuple), allow_live_tefas=allow_live)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_tefas_screener_rows(category: str) -> List[Dict[str, Any]]:
    rows = []
    for f_meta in list_catalog_funds(category=category):
        prof = FundQuantAgent.get_fund_quant_profile(f_meta["code"], allow_live_tefas=False)
        rows.append({
            "Fon": prof["code"],
            "Fon Adı": prof["name"],
            "Kategori": prof["category"],
            "Risk": prof["risk_level"],
            "1Y Brüt (%)": prof["returns_tl"]["1y"],
            "Stopaj (%)": prof["stopaj_pct"],
            "1Y Net (%)": prof["net_after_stopaj_1y_pct"],
            "USD Reel (%)": prof["usd_1y_return_pct"],
            "Sharpe": prof["sharpe_ratio"],
            "Max DD (%)": prof["max_drawdown_pct"],
            "Yön. Ücr. (%)": prof["management_fee_pct"],
        })
    return rows


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_heatmap_dataset():
    return get_heatmap_dataset()


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_screener_universe():
    return build_screener_universe()


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_kap_disclosures(
    ticker_filter: str,
    category_filter: str,
    scope: str,
    days_back: int,
    limit: int = 30,
) -> List[Dict[str, Any]]:
    return get_recent_kap_disclosures(
        ticker_filter=ticker_filter,
        category_filter=category_filter,
        scope=scope,
        days_back=days_back,
        limit=limit,
        allow_live=True,
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_macro_snapshot() -> Dict[str, Any]:
    return get_live_macro_snapshot()


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_ticker_market_data(ticker: str, period: str = "6mo"):
    return fetch_ticker_market_data(ticker, period=period)


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_dividend_metrics(ticker: str) -> Dict[str, Any]:
    return calculate_dividend_metrics(ticker)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_hybrid_signal(ticker: str):
    from src.integration.api import get_hybrid_signal
    return get_hybrid_signal(ticker=ticker)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_forecaster_signal(ticker: str, m_quick_json: str, sentiment_score: float) -> Dict[str, Any]:
    m_quick = json.loads(m_quick_json) if m_quick_json else {}
    return get_bidirectional_forecaster_signal(
        ticker,
        market_info=m_quick,
        fundamental_sentiment=sentiment_score,
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_unified_portfolio(holdings_json: str, portfolio_value_tl: float, max_single_weight: float) -> Dict[str, Any]:
    holdings = json.loads(holdings_json) if holdings_json else []
    return analyze_unified_portfolio(
        holdings,
        portfolio_value_tl=float(portfolio_value_tl),
        max_single_weight=float(max_single_weight),
        use_live_network=True,
    )


def lock_plotly_chart_interactions(fig: go.Figure) -> go.Figure:
    """
    Analitik grafiklerde yanlışlıkla tıklama/sürükleme/scroll ile zoom yapılmasını
    tamamen kilitler; yalnızca hover bilgi kutularını aktif bırakır.
    """
    fig.update_layout(dragmode=False)
    try:
        fig.update_xaxes(fixedrange=True)
        fig.update_yaxes(fixedrange=True)
    except Exception:
        pass
    return fig


def render_clean_plotly_chart(
    fig: go.Figure,
    *,
    allow_zoom: bool = False,
    key: Optional[str] = None,
) -> None:
    """
    Tüm Plotly grafiklerini kurumsal standartta çizer:
    - allow_zoom=False: Zoom/pan tamamen kilitli (Korelasyon, DuPont, Radar, Drawdown, Waterfall vb.).
    - allow_zoom=True : Yalnızca Fiyat & Mum Grafiği için sade Pan/Zoom/Sıfırla araç çubuğu.
    """
    if allow_zoom:
        cfg = {
            "displayModeBar": True,
            "displaylogo": False,
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["zoom2d", "select2d", "lasso2d", "toImage"],
        }
    else:
        lock_plotly_chart_interactions(fig)
        cfg = {
            "displayModeBar": False,
            "scrollZoom": False,
            "doubleClick": False,
        }
    kwargs: Dict[str, Any] = {"use_container_width": True, "config": cfg}
    if key is not None:
        kwargs["key"] = key
    st.plotly_chart(fig, **kwargs)


# --- YARDIMCI GÖRSEL FONKSİYONLAR ---
def create_radar_chart(report: FundamentalReport) -> go.Figure:
    """Hisse için 5 boyutlu kurumsal finansal sağlık radar grafiği oluşturur."""
    sentiment_score_norm = max(10.0, min(100.0, ((report.sentiment_score + 1.0) / 2.0) * 100))
    
    prof_trend = str(report.key_metrics.net_profit_margin_trend).lower()
    if "artış" in prof_trend or "pozitif" in prof_trend or "yüksek" in prof_trend:
        prof_score = 88.0
    elif "azalış" in prof_trend or "düşüş" in prof_trend:
        prof_score = 45.0
    else:
        prof_score = 65.0

    debt = str(report.key_metrics.debt_to_equity).lower()
    if "düşük" in debt or "yönetilebilir" in debt:
        debt_score = 88.0
    elif "orta" in debt:
        debt_score = 65.0
    else:
        debt_score = 40.0

    catalyst_score = min(95.0, 45.0 + len(report.catalysts) * 15.0)
    risk_score = max(35.0, 95.0 - len(report.risk_factors) * 15.0)

    categories = [
        "Kârlılık & Marj",
        "Finansal Sağlık",
        "Büyüme Katalizörü",
        "Piyasa Duygusu",
        "Risk Dayanıklılığı"
    ]
    values = [prof_score, debt_score, catalyst_score, sentiment_score_norm, risk_score]
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill='toself',
        fillcolor='rgba(187, 113, 37, 0.22)',
        line=dict(color='#D68C45', width=2),
        marker=dict(size=5, color='#D68C45'),
        name=report.ticker,
        hoveron='points',
        hovertemplate=f"<b>{report.ticker}</b> · %{{theta}}: <b>%{{r:.0f}}/100</b><extra></extra>",
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#D68C45", font=dict(color="#F2EFE9", size=12)),
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=False,
                linecolor='rgba(188, 228, 229, 0.2)',
                gridcolor='rgba(188, 228, 229, 0.15)',
            ),
            angularaxis=dict(
                tickfont=dict(size=10, color='#CFCAC0'),
                linecolor='rgba(188, 228, 229, 0.2)',
                gridcolor='rgba(188, 228, 229, 0.15)',
            ),
            bgcolor='rgba(26, 34, 25, 0.6)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=25, r=25, t=20, b=20),
        showlegend=False,
        height=260
    )
    return fig


def get_company_badge(company_name: str) -> str:
    comp = str(company_name).lower()
    if "akbank" in comp:
        return f'<span class="tag-akbank">Akbank</span>'
    elif "hava yolları" in comp or "thy" in comp:
        return f'<span class="tag-thy">THY</span>'
    elif "tüpraş" in comp or "tupras" in comp:
        return f'<span class="tag-tupras">Tüpraş</span>'
    elif "ereğli" in comp or "eregli" in comp or "erdemir" in comp:
        return f'<span class="tag-eregli">Ereğli</span>'
    return f'<span style="background:rgba(188, 228, 229, 0.12); color:#CFCAC0; border:1px solid rgba(188, 228, 229, 0.25); padding:2px 8px; border-radius:6px; font-size:0.78rem;">{company_name}</span>'


def parse_cot_response(text: str) -> tuple[Optional[str], str]:
    """
    Model yanıtındaki <think>...</think> düşünme zincirini ayıklar.
    Döner: (thought_content, clean_executive_response)
    """
    if not text:
        return None, ""
    import re
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        thought = match.group(1).strip()
        clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        return thought, clean
    # Model kapanış etiketini eksik bırakmışsa (<think> açılmış ama kapanmamış)
    if "<think>" in text and "</think>" not in text:
        parts = text.split("<think>", 1)
        return parts[1].strip(), parts[0].strip() or parts[1].strip()
    return None, text


def render_analyst_response(content: str, msg_key: str = "live"):
    """Asistan mesajını CoT (Düşünce Süreci) expander'ı ve temiz kurumsal analist metniyle çizer."""
    thought, clean_text = parse_cot_response(content)
    if thought:
        with st.expander("Analistin Akıl Yürütme Süreci (Chain of Thought)", expanded=False):
            st.markdown(
                f"""<div style="font-size:0.84rem; color:#9B968D; background:rgba(26, 34, 25,0.65); padding:12px 14px; border-radius:8px; border-left:3px solid #D68C45; font-family:monospace; white-space:pre-wrap; line-height:1.6;">{thought}</div>""",
                unsafe_allow_html=True
            )
    st.markdown(clean_text, unsafe_allow_html=True)

    # TEFAS Fon Analizlerinde Otomatik 5 Eksenli Fon Performans Radarı
    vis_funds, should_vis_funds = detect_visualizable_fund_codes_from_text(clean_text)
    if should_vis_funds and vis_funds:
        try:
            render_clean_plotly_chart(
                create_fund_spider_chart(vis_funds),
                allow_zoom=False,
                key=f"chat_fund_spider_{msg_key}",
            )
        except Exception:
            pass


# --- KENAR ÇUBUĞU (SIDEBAR) ---
with st.sidebar:
    sidebar_brand_icon = f'<img src="data:image/png;base64,{LOGO_B64}"style="width: 38px; height: 38px; border-radius: 50%; object-fit: cover; border: 1.5px solid rgba(187, 113, 37, 0.45); box-shadow: 0 0 10px rgba(187, 113, 37, 0.2);">' if LOGO_B64 else '<span style="font-size: 1.5rem;"></span>'
    st.markdown(f"""
    <div style="padding: 12px 14px; margin-bottom: 12px; background: linear-gradient(135deg, #1A2219, #2D392A); border: 1px solid #2D392A; border-radius: 10px; display: flex; align-items: center; gap: 12px;">
        {sidebar_brand_icon}
        <div>
            <div style="font-weight: 700; font-size: 0.96rem; color: #F2EFE9; letter-spacing: -0.01em;">BIST ANALYTICS</div>
            <div style="font-size: 0.73rem; color: #D68C45; font-weight: 600;">KAP RAG & Finans Terminali</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Oturum başlatma (Görsel hesap kartı sol menünün en altında konumlandırılır)
    if "auth_user" not in st.session_state:
        st.session_state.auth_user = create_guest_session()
    _curr_user = st.session_state.auth_user

    # 1. ANA NAVİGASYON MENÜSÜ (Başlık ve Check/Daire Yok: Olduğumuz Menü Aydınlık, Diğerleri Karanlık)
    MENU_OPTIONS = [
        "AI Analist Terminali",
        "TEFAS Fon Terminali",
        "Fiyat & Mum Grafiği",
        "Çift Şirket Kıyaslama",
        "Makro What-If Simülatörü",
        "Portföy Risk Simülatörü",
        "Piyasa Haritası & Screener",
        "Canlı KAP Akışı & Radar",
        "İzleme Listesi & Not Defteri",
        "Temel Analiz & Rapor Merkezi",
        "LLMOps & DPO Merkezi",
    ]
    if "active_module" not in st.session_state or st.session_state.active_module not in MENU_OPTIONS:
        st.session_state.active_module = MENU_OPTIONS[0]

    def _select_nav_module(target_mod: str) -> None:
        st.session_state.active_module = target_mod

    for nav_idx, nav_item in enumerate(MENU_OPTIONS):
        is_current = (st.session_state.active_module == nav_item)
        st.button(
            nav_item,
            key=f"sidebar_nav_{nav_idx}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
            on_click=_select_nav_module,
            args=(nav_item,),
        )

    active_module = st.session_state.active_module

    # 2. MODEL VE ÇIKARIM YÖNETİMİ (Anlık Menü Geçişi: Yalnızca AI Analist Terminali + MG LLM'de 60 sn önbellekli /health)
    from src.llm_provider import LLMProviderHub, MG_LLM_MODEL_ID
    saved_model_cfg = load_model_settings()
    MODEL_DISPLAY_OPTIONS = ["MG LLM", "Gemini 3.5 Flash"]

    if (
        "selected_chat_model" not in st.session_state
        or st.session_state.selected_chat_model not in MODEL_DISPLAY_OPTIONS
    ):
        old_sel = str(st.session_state.get("selected_chat_model") or "")
        if "MG LLM" in old_sel:
            st.session_state.selected_chat_model = "MG LLM"
        elif "Gemini" in old_sel:
            st.session_state.selected_chat_model = "Gemini 3.5 Flash"
        else:
            saved_prov = saved_model_cfg.get("provider", "mg_llm")
            st.session_state.selected_chat_model = (
                "MG LLM" if saved_prov in ("mg_llm", "colab") else "Gemini 3.5 Flash"
            )
    if (
        "composer_model_switcher_radio" in st.session_state
        and st.session_state.composer_model_switcher_radio not in MODEL_DISPLAY_OPTIONS
    ):
        st.session_state.pop("composer_model_switcher_radio", None)

    active_chat_model_label = st.session_state.selected_chat_model
    if active_chat_model_label == "MG LLM":
        provider_choice = "mg_llm"
        model_option = MG_LLM_MODEL_ID
        custom_base_url = LLMProviderHub.resolve_mg_llm_endpoint(saved_model_cfg.get("colab_url"))
    else:
        provider_choice = "gemini"
        model_option = ADVANCED_LLM_MODEL
        custom_base_url = None

    if active_module == "AI Analist Terminali" and provider_choice == "mg_llm":
        mg_schedule_info = get_cached_mg_llm_status(custom_base_url, LLMProviderHub.get_modal_breaker_epoch())
    else:
        mg_schedule_info = LLMProviderHub.get_mg_llm_schedule_status(base_url=custom_base_url, check_live=False)

    # Aktif Şirket / Varsayılan Ticker Belirleme
    active_ticker = url_ticker if url_ticker else "THYAO"
    selected_company = "Tümü"
    selected_year = "Tümü"

    st.divider()

    # BIST-Trend-Forecaster Köprü Linki
    st.markdown(f'''<div style="text-align: center; margin-top: 8px; margin-bottom: 12px;">
<a href="{FORECASTER_BASE_URL}/?ticker={active_ticker if active_ticker != "BIST" else ""}" target="_blank" style="display: block; background: #253122; color: #BCE4E5; padding: 7px 10px; border-radius: 6px; text-decoration: none; font-size: 0.78rem; font-weight: 600; border: 1px solid rgba(187, 113, 37, 0.25);">
BIST-Trend-Forecaster ↗
</a>
</div>''', unsafe_allow_html=True)

    # SOL ALT HESAP & GİRİŞ KARTI (Geçici olarak gizli — tekrar açmak için SHOW_SIDEBAR_AUTH_UI=true yapın)
    _show_sidebar_auth_ui = os.getenv("SHOW_SIDEBAR_AUTH_UI", "false").strip().lower() == "true"
    if _show_sidebar_auth_ui:
        if _curr_user.get("is_guest"):
            st.markdown(
                """
                <div style="display:flex; align-items:center; gap:10px; padding:10px 11px; margin-bottom:8px;
                            background:rgba(26, 34, 25, 0.72); border:1px solid rgba(188, 228, 229, 0.18);
                            border-radius:10px;">
                    <div style="width:32px; height:32px; border-radius:50%; background:rgba(187, 113, 37, 0.14);
                                border:1px solid rgba(187, 113, 37, 0.35); color:#D68C45; font-weight:700;
                                font-size:0.85rem; display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                        M
                    </div>
                    <div style="min-width:0; line-height:1.25;">
                        <div style="font-size:0.80rem; font-weight:600; color:#E5E0D7;">Misafir Modu</div>
                        <div style="font-size:0.69rem; color:#9B968D;">Yerel oturum aktif</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Giriş Yap / Kayıt Ol", use_container_width=True, key="sb_open_auth_dialog", type="primary"):
                _render_auth_dialog()
        else:
            _safe_uname = html_lib.escape(str(_curr_user.get("username", "Kullanıcı")))
            _initial = html_lib.escape((str(_curr_user.get("username", "U")).strip()[:1] or "U").upper())
            _is_adm = str(_curr_user.get("role", "user")).lower() == "admin"
            _role_badge = (
                "<span style='background:rgba(127, 166, 101,0.16); color:#A3C586; border:1px solid rgba(127, 166, 101,0.35); padding:1px 6px; border-radius:999px; font-size:0.64rem; font-weight:700;'>ADMIN</span>"
                if _is_adm
                else "<span style='background:rgba(187, 113, 37,0.14); color:#D68C45; border:1px solid rgba(187, 113, 37,0.30); padding:1px 6px; border-radius:999px; font-size:0.64rem; font-weight:700;'>ÜYE</span>"
            )
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:10px; padding:10px 11px; margin-bottom:8px;
                            background:rgba(26, 34, 25, 0.85); border:1px solid rgba(127, 166, 101, 0.28);
                            border-radius:10px;">
                    <div style="width:32px; height:32px; border-radius:50%; background:linear-gradient(135deg,#BB7125,#7FA665);
                                color:#FFFFFF; font-weight:700; font-size:0.86rem;
                                display:flex; align-items:center; justify-content:center; flex-shrink:0;">
                        {_initial}
                    </div>
                    <div style="min-width:0; line-height:1.3;">
                        <div style="font-size:0.82rem; font-weight:700; color:#F2EFE9; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{_safe_uname}</div>
                        <div>{_role_badge}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Çıkış Yap", use_container_width=True, key="sb_logout_btn"):
                st.session_state.auth_user = create_guest_session()
                st.toast("Misafir moduna dönüldü.")
                st.rerun()

# RAG motoru diğer sekmeleri yavaşlatmamak için yalnızca AI Analist Terminali'nde soru sorulduğunda lazy-load edilir.

# --- SOHBET GEÇMİŞİNİ BAŞLAT (CLAUDE / CHATGPT BOŞ KARŞILAMA EKRANI MİMARİSİ) ---
if "messages" not in st.session_state:
    st.session_state.messages = []
# Eski sürümden kalan tekil otomatik karşılama mesajı varsa temizle ki Hero ekranı karşılama yapsın
if (
    len(st.session_state.messages) == 1
    and st.session_state.messages[0].get("role") == "assistant"
    and "Kıdemli Finansal Analist Asistanınızım" in st.session_state.messages[0].get("content", "")
):
    st.session_state.messages = []

# Diğer sekmelerde (Sohbet dışındaki modüllerde) üst kurumsal başlığı göster
if active_module != "AI Analist Terminali":
    main_header_icon = f'<img src="data:image/png;base64,{LOGO_B64}"style="width: 44px; height: 44px; border-radius: 50%; object-fit: cover; vertical-align: middle; margin-right: 12px; border: 2px solid rgba(187, 113, 37, 0.45); box-shadow: 0 0 12px rgba(187, 113, 37, 0.25);">' if LOGO_B64 else '<span style="font-size: 2.1rem; margin-right: 8px;"></span>'
    st.markdown(f"""
    <div class="main-header" style="display: flex; align-items: center;">
        {main_header_icon}
        <div>
            <span>BIST <span class="brand-highlight">Finansal Analist</span> Terminali</span>
            <span class="version-tag">v2.5 Institutional</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- SAYFA VE MODÜL YÖNETİMİ ---
if active_module == "AI Analist Terminali":
    selected_quick_prompt = None
    is_empty_chat = (len(st.session_state.messages) == 0)

    # 1. CLAUDE & CHATGPT TARZI MERKEZİ KARŞILAMA EKRANI (HENÜZ MESAJ YOKKEN)
    if is_empty_chat:
        hero_avatar_html = (
            f'<img src="data:image/png;base64,{LOGO_B64}" class="claude-hero-logo">'
            if LOGO_B64
            else '<div style="font-size: 3.2rem; margin-bottom: 10px;"></div>'
        )
        if url_ticker:
            comp_title = url_company_name if url_company_name else url_ticker
            hero_greeting = f"{url_ticker} ({comp_title}) için bugün neyi analiz edelim?"
        else:
            hero_greeting = "Bugün hangi BIST şirketini veya bilançoyu analiz edelim?"

        active_badge_cls = "model-pill-mg" if provider_choice == "mg_llm" else "model-pill-gemini"
        active_badge_txt = (
            mg_schedule_info["status_badge"]
            if provider_choice == "mg_llm"
            else "Aktif Model: Gemini 3.5 Flash"
        )

        st.markdown(
            f"""
            <div class="claude-hero-wrapper">
                {hero_avatar_html}
                <div><span class="model-pill-tag {active_badge_cls}">{active_badge_txt}</span></div>
                <div class="claude-hero-title">{hero_greeting}</div>
                <div class="claude-hero-sub">
                    2020–2026 KAP faaliyet raporları, DuPont 3-Aşamalı ROE ayrıştırması, Altman Z-Skoru ve makro stres testleri için aşağıdan bir analiz seçin veya doğrudan sorunuzu yazın.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2x2 Claude / ChatGPT Öneri Kartları Grid'i (Merkezi 840px)
        _, center_grid_col, _ = st.columns([0.6, 5.2, 0.6])
        with center_grid_col:
            if url_ticker:
                comp_name_short = url_company_name if url_company_name else url_ticker
                starter_cards = [
                    (f"{url_ticker} DuPont & Altman Z-Skoru", f"{url_ticker} hissesinin DuPont kârlılık sürücüleri ve finansal sağlamlık Z-skoru nedir?"),
                    (f"{url_ticker} Parasal Sıkılaşma Analizi", f"{url_ticker} hissesini TCMB'nin parasal sıkılaşma ve reel değerlenen TL rejiminde değerlendir. Operasyonel marjlar, net döviz pozisyonu ve işletme sermayesi yönetimi finansallara nasıl yansıyor?"),
                    (f"{url_ticker} 2020–2026 Trend & Projeksiyon", f"{url_ticker} 2020-2026 finansal trendi ve 2025T-2026T projeksiyonları nedir?"),
                    (f"{url_ticker} Temettü & Serbest Nakit Akışı", f"{url_ticker} temettü verimi ve kâr dağıtım güvenliği ne durumdadır?"),
                ]
            else:
                starter_cards = [
                    ("THYAO vs PGSUS — DuPont & Kaldıraç Düellosu", "THYAO ile PGSUS hisselerini DuPont kârlılık marjları, net kâr marjı, finansal kaldıraç ve Altman Z-skoru açısından detaylı karşılaştır. Yanıtında mutlaka karşılaştırma tablosu sun."),
                    ("AKBNK vs GARAN — Bankacılık Rasyo & NIM Analizi", "AKBNK ile GARAN bankalarını Net Faiz Marjı (NIM), Takipteki Krediler Oranı (NPL), Sermaye Yeterlilik Rasyosu (SYR) ve Özkaynak Kârlılığı (ROE) metrikleriyle kıyasla. Yüksek faiz ortamından hangisi daha defansif çıkar?"),
                    ("TUPRS — Parasal Sıkılaşma & Reel TL Rejimi", "TUPRS hissesini TCMB'nin parasal sıkılaşma ve reel değerlenen TL rejiminde değerlendir. Rafineri marjları, net döviz pozisyonu ve işletme sermayesi yönetimi şirketin finansallarına nasıl yansıyor?"),
                    ("BIMAS, MGROS, SOKM — 3'lü Perakende Matrisi", "BIMAS, MGROS ve SOKM hisselerini mağaza büyümesi, VAFÖK marjı, stok devir hızı ve negatif işletme sermayesi avantajı açısından 3'lü bir matrisle kıyasla. En güçlü nakit akışı profiline hangi perakendeci sahip?"),
                ]

            row1_c1, row1_c2 = st.columns(2)
            with row1_c1:
                if st.button(starter_cards[0][0], key="claude_starter_0", use_container_width=True):
                    selected_quick_prompt = starter_cards[0][1]
            with row1_c2:
                if st.button(starter_cards[1][0], key="claude_starter_1", use_container_width=True):
                    selected_quick_prompt = starter_cards[1][1]

            row2_c1, row2_c2 = st.columns(2)
            with row2_c1:
                if st.button(starter_cards[2][0], key="claude_starter_2", use_container_width=True):
                    selected_quick_prompt = starter_cards[2][1]
            with row2_c2:
                if st.button(starter_cards[3][0], key="claude_starter_3", use_container_width=True):
                    selected_quick_prompt = starter_cards[3][1]

    # --- SOHBET MESAJLARI KONTEYNERİ ---
    chat_container = st.container()

    # --- CLAUDE / CHATGPT ALT MESAJ GÖNDERME & MODEL SEÇİCİ KUTUSU (DOCKED COMPOSER) ---
    with st._bottom:
        user_input = st.chat_input(
            f"{active_chat_model_label} ile BIST şirketlerini, bilançoları veya DuPont rasyolarını analiz edin..."
        )
        comp_bar_c1, comp_bar_c2 = st.columns([3.8, 1.2], vertical_alignment="center")
        with comp_bar_c1:
            chosen_model = st.radio(
                "Model Seçimi",
                options=MODEL_DISPLAY_OPTIONS,
                index=MODEL_DISPLAY_OPTIONS.index(active_chat_model_label) if active_chat_model_label in MODEL_DISPLAY_OPTIONS else 0,
                horizontal=True,
                label_visibility="collapsed",
                key="composer_model_switcher_radio",
            )
            if chosen_model != st.session_state.selected_chat_model:
                st.session_state.selected_chat_model = chosen_model
                new_prov = "mg_llm" if chosen_model == "MG LLM" else "gemini"
                save_model_settings({
                    "provider": new_prov,
                    "gemini_model": ADVANCED_LLM_MODEL,
                    "colab_url": custom_base_url or LLMProviderHub.resolve_mg_llm_endpoint(),
                    "colab_model": MG_LLM_MODEL_ID,
                })
                st.rerun()
        with comp_bar_c2:
            if st.button(
                "Yeni Sohbet Başlat",
                key="chat_composer_new_chat_btn",
                use_container_width=True,
                help="Sohbet geçmişini temizler ve yeni bir analiz başlatır",
            ):
                st.session_state.messages = []
                st.rerun()

    prompt_to_process = selected_quick_prompt if selected_quick_prompt else user_input

    # Yeni soru gönderildiği anda beklemeden doğrudan listeye ekle
    if prompt_to_process:
        st.session_state.messages.append({
            "role": "user",
            "content": prompt_to_process,
            "model_label": active_chat_model_label,
        })

    # --- GEÇMİŞ VE YENİ MESAJLARI KONTEYNER İÇİNDE RENDER ET ---
    with chat_container:
        for m_idx, msg in enumerate(st.session_state.messages):
            msg_avatar = USER_AVATAR if msg.get("role") == "user" else ASSISTANT_AVATAR
            with st.chat_message(msg["role"], avatar=msg_avatar):
                if msg.get("role") == "assistant":
                    used_m_label = msg.get("model_label", active_chat_model_label)
                    m_cls = "model-pill-mg" if "MG LLM" in used_m_label else "model-pill-gemini"
                    st.markdown(
                        f'<div><span class="model-pill-tag {m_cls}">{used_m_label}</span></div>',
                        unsafe_allow_html=True,
                    )
                    render_analyst_response(msg["content"], msg_key=f"hist_{m_idx}")
                else:
                    st.markdown(msg["content"], unsafe_allow_html=True)
                # Eğer kaydedilmiş PDF veya canlı hibrit kaynaklar varsa şeffaf şekilde göster
                has_pdf_srcs = bool(msg.get("sources"))
                has_live_srcs = bool(msg.get("structured_sources"))
                if has_pdf_srcs or has_live_srcs:
                    expander_title = (
                        "Referans Alınan KAP Raporları & Canlı Kaynaklar"
                        if (has_pdf_srcs and has_live_srcs)
                        else ("Referans Alınan KAP Raporları & Sayfalar" if has_pdf_srcs else "Kullanılan Canlı Veri Kaynakları")
                    )
                    with st.expander(expander_title):
                        for s_idx, src in enumerate(msg.get("sources") or []):
                            comp_badge = get_company_badge(src.get("company", ""))
                            kap_lnk = src.get("kap_url", "")
                            kap_html = (
                                f' &nbsp;<a href="{kap_lnk}" target="_blank" style="color:#D68C45; text-decoration:none; font-weight:600;">[Resmi KAP PDF ↗]</a>'
                                if kap_lnk else ""
                            )
                            meta_bits = [b for b in (src.get("period"), src.get("accounting_standard"), src.get("monetary_unit")) if b]
                            meta_tag = f" | <span style='color:#9B968D; font-size:0.78rem;'>{' · '.join(meta_bits)}</span>" if meta_bits else ""
                            st.markdown(
                                f"""<div class="source-box">
                                <strong>PDF Kaynak {s_idx+1}:</strong> {comp_badge}{kap_html}
                                <br><code>{src.get('file_name')}</code> | <strong>Sayfa:</strong> {src.get('page')}{meta_tag}
                                <br><br>
                                <em>"{src.get('snippet')}..."</em>
                                </div>""",
                                unsafe_allow_html=True
                            )
                        for l_src in (msg.get("structured_sources") or []):
                            l_badge = l_src.get("badge", "Veri Kaynağı")
                            l_title = l_src.get("title", "")
                            l_detail = l_src.get("detail", "")
                            l_url = l_src.get("url", "")
                            link_html = (
                                f' &nbsp;·&nbsp; <a href="{l_url}" target="_blank" style="color:#D68C45; text-decoration:none; font-weight:600;">Kaynağa Git ↗</a>'
                                if l_url else ""
                            )
                            st.markdown(
                                f"""<div class="source-box">
                                <strong>{l_badge}</strong> &nbsp;|&nbsp; <strong>{l_title}</strong>{link_html}
                                <br><span style="color:#CFCAC0; font-size:0.84rem;">{l_detail}</span>
                                </div>""",
                                unsafe_allow_html=True
                            )
                # Asistan mesajı için 'Notlarıma Kaydet've / DPO Geri Bildirim butonları
                if msg.get("role") == "assistant":
                    msg_trace_id = msg.get("trace_id") or f"hist-{m_idx}"
                    msg_ticker = msg.get("ticker") or (active_ticker if active_ticker != "BIST" else "BIST")
                    prev_user_q = (
                        st.session_state.messages[m_idx - 1]["content"]
                        if m_idx > 0 and st.session_state.messages[m_idx - 1].get("role") == "user"
                        else ""
                    )
                    note_save_col1, fb_up_col, fb_down_col, _ = st.columns([1.4, 0.55, 0.55, 2.5])
                    with note_save_col1:
                        if st.button("Notlarıma Kaydet", key=f"btn_save_note_{m_idx}", help="Bu analizi kalıcı not defterinize ekler"):
                            _, clean_note_text = parse_cot_response(msg["content"])
                            add_saved_note(
                                ticker=msg_ticker,
                                title=f"{msg_ticker} Analist Değerlendirmesi",
                                content=clean_note_text or msg["content"]
                            )
                            st.toast(f"{msg_ticker} analist değerlendirmesi kalıcı not defterinize kaydedildi!")
                            st.rerun()
                    with fb_up_col:
                        if st.button("Faydalı", key=f"btn_fb_up_{m_idx}", help="Yanıt faydalıydı (DPO eğitim havuzuna pozitif sinyal ekler)"):
                            record_user_feedback(
                                trace_id=msg_trace_id,
                                rating=1,
                                question=prev_user_q,
                                answer=msg["content"],
                                provider=msg.get("model_label", active_chat_model_label),
                                model=msg.get("model_label", active_chat_model_label),
                            )
                            st.toast("Teşekkürler! Pozitif geri bildirim MLOps değerlendirme havuzuna kaydedildi.")
                    with fb_down_col:
                        if st.button("Eksik", key=f"btn_fb_down_{m_idx}", help="Yanıtta eksiklik/hata var (DPO iyileştirme havuzuna kaydeder)"):
                            record_user_feedback(
                                trace_id=msg_trace_id,
                                rating=-1,
                                question=prev_user_q,
                                answer=msg["content"],
                                provider=msg.get("model_label", active_chat_model_label),
                                model=msg.get("model_label", active_chat_model_label),
                            )
                            st.toast("Geri bildiriminiz model iyileştirme (DPO) kuyruğuna kaydedildi.")

        # Eğer yeni bir soru işleniyorsa, asistan cevabını canlı streaming ile üret
        if prompt_to_process:
            live_trace_id = generate_trace_id()
            live_t0 = time.perf_counter()
            live_ttft_ms = None
            in_guard = validate_user_input(prompt_to_process)

            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                m_cls_live = "model-pill-mg" if provider_choice == "mg_llm" else "model-pill-gemini"
                st.markdown(
                    f'<div><span class="model-pill-tag {m_cls_live}">{active_chat_model_label}</span></div>',
                    unsafe_allow_html=True,
                )
                full_response = ""
                captured_docs = []
                captured_structured_sources = []
                captured_tickers = []
                rewritten_q = prompt_to_process
                captured_guard = {}
                captured_cache_hit = False

                if not in_guard.allowed:
                    full_response = f"**Güvenlik Denetimi:** {in_guard.blocked_reason}"
                    st.warning(full_response)
                    record_inference_event(
                        trace_id=live_trace_id,
                        event_type="chat_guardrail_blocked",
                        provider=provider_choice,
                        model=active_chat_model_label,
                        ticker=active_ticker,
                        total_latency_ms=(time.perf_counter() - live_t0) * 1000.0,
                        input_chars=len(prompt_to_process),
                        output_chars=len(full_response),
                        status="blocked",
                        error_type="prompt_injection",
                    )
                else:
                    # Sade & Tıklanamaz Yükleme Göstergesi (Sadece dönen spinner ve tek başlık)
                    spinner_label = (
                        "MG LLM Bilanço Dipnotlarını İnceliyor..."
                        if provider_choice == "mg_llm"
                        else "Gemini 3.5 Flash Bilanço Dipnotlarını İnceliyor..."
                    )
                    stream_placeholder = st.empty()

                    with st.spinner(spinner_label):
                        engine = load_rag_engine(
                            model_choice=model_option,
                            provider=provider_choice,
                            base_url=custom_base_url,
                            vs_version=get_vectorstore_version(),
                        )
                        generator = engine.stream_answer(
                            question=in_guard.sanitized_text,
                            chat_history=st.session_state.messages[:-1],
                            company_filter=selected_company,
                            year_filter=selected_year,
                        )

                        for event in generator:
                            ev_type = event.get("type")
                            if ev_type == "content":
                                if live_ttft_ms is None:
                                    live_ttft_ms = (time.perf_counter() - live_t0) * 1000.0
                                full_response += event["content"]
                                _, preview_clean = parse_cot_response(full_response)
                                if preview_clean:
                                    stream_placeholder.markdown(preview_clean + "▌", unsafe_allow_html=True)
                            elif ev_type == "done":
                                captured_docs = event.get("docs", [])
                                captured_structured_sources = event.get("structured_sources", [])
                                captured_tickers = event.get("detected_tickers", [])
                                rewritten_q = event.get("rewritten_query", prompt_to_process)
                                captured_guard = event.get("guard_result", {})
                                captured_cache_hit = bool(event.get("cache_hit", False))

                    if full_response.strip():
                        out_guard = validate_financial_output(full_response)
                        full_response = out_guard.sanitized_text
                        stream_placeholder.empty()
                        with stream_placeholder.container():
                            render_analyst_response(full_response)
                    else:
                        fallback_msg = "Finansal raporlardan veri getirilirken bir aksaklık oluştu. Lütfen sorunuzu tekrar iletiniz."
                        stream_placeholder.markdown(fallback_msg, unsafe_allow_html=True)
                        full_response = fallback_msg

                    record_inference_event(
                        trace_id=live_trace_id,
                        event_type="chat_inference",
                        provider=provider_choice,
                        model=active_chat_model_label,
                        ticker=captured_tickers[0] if captured_tickers else active_ticker,
                        ttft_ms=live_ttft_ms,
                        total_latency_ms=(time.perf_counter() - live_t0) * 1000.0,
                        cache_hit=captured_cache_hit,
                        input_chars=len(in_guard.sanitized_text),
                        output_chars=len(full_response),
                        status="ok",
                        metadata={"guard_passed": bool(captured_guard.get("is_safe", True))},
                    )

                if captured_guard and captured_guard.get("status_badge"):
                    guard_badge_text = captured_guard["status_badge"]
                    guard_color = "#A3C586" if captured_guard.get("is_safe", True) else "#E0B36B"
                    st.markdown(f"""
                    <div style="margin-top: 10px; margin-bottom: 4px; padding: 5px 12px; background: rgba(127, 166, 101, 0.08); border: 1px solid rgba(52, 211, 153, 0.25); border-radius: 6px; font-size: 0.80rem; color: {guard_color}; display: inline-flex; align-items: center; gap: 8px;">
                        <span>{guard_badge_text}</span>
                    </div>
                    """, unsafe_allow_html=True)

                detected_or_active_ticker = captured_tickers[0] if captured_tickers else active_ticker
                st.markdown(f"""
                <div style="margin-top: 14px; padding: 10px 16px; background: #182017; border-radius: 8px; border: 1px solid #2D392A; display: inline-flex; align-items: center; gap: 12px; box-shadow: 0 4px 14px rgba(0,0,0,0.35);">
                    <span style="font-size: 0.85rem; color: #E5E0D7;"><strong>{detected_or_active_ticker}</strong> hissesinin teknik model tahminlerini görmek ister misiniz?</span>
                    <a href="{FORECASTER_BASE_URL}/?ticker={detected_or_active_ticker}" target="_blank" style="background: linear-gradient(135deg, #BB7125, #9A5A1C); color: white; font-size: 0.78rem; font-weight: 600; padding: 5px 12px; border-radius: 6px; text-decoration: none; border: 1px solid rgba(187, 113, 37, 0.35); box-shadow: 0 2px 6px rgba(187, 113, 37,0.3);">BIST-Trend-Forecaster'a Git ↗</a>
                </div>
                """, unsafe_allow_html=True)

                formatted_sources = []
                if captured_docs or captured_structured_sources:
                    live_exp_title = (
                        "Referans Alınan KAP Raporları & Canlı Kaynaklar"
                        if (captured_docs and captured_structured_sources)
                        else ("Referans Alınan KAP Raporları & Sayfalar" if captured_docs else "Kullanılan Canlı Veri Kaynakları")
                    )
                    with st.expander(live_exp_title):
                        for s_idx, doc in enumerate(captured_docs):
                            comp = doc.metadata.get("company", "Bilinmeyen")
                            yr = doc.metadata.get("year", "")
                            period = doc.metadata.get("period", "")
                            std = doc.metadata.get("accounting_standard", "")
                            unit = doc.metadata.get("monetary_unit", "")
                            kap_url = doc.metadata.get("kap_url", "")
                            fname = doc.metadata.get("file_name", os.path.basename(doc.metadata.get("source", "")))
                            page = doc.metadata.get("page", "Bilinmiyor")
                            snippet = doc.page_content[:240].replace("\n", " ").strip()
                            
                            formatted_sources.append({
                                "company": comp,
                                "year": yr,
                                "period": period,
                                "accounting_standard": std,
                                "monetary_unit": unit,
                                "kap_url": kap_url,
                                "file_name": fname,
                                "page": page,
                                "snippet": snippet
                            })

                            comp_badge = get_company_badge(comp)
                            kap_html = (
                                f' &nbsp;<a href="{kap_url}" target="_blank" style="color:#D68C45; text-decoration:none; font-weight:600;">[Resmi KAP PDF ↗]</a>'
                                if kap_url else ""
                            )
                            meta_bits = [b for b in (period, std, unit) if b]
                            meta_tag = f" | <span style='color:#9B968D; font-size:0.78rem;'>{' · '.join(meta_bits)}</span>" if meta_bits else ""
                            st.markdown(
                                f"""<div class="source-box">
                                <strong>PDF Kaynak {s_idx+1}:</strong> {comp_badge}{kap_html}
                                <br><code>{fname}</code> | <strong>Sayfa:</strong> {page}{meta_tag}
                                <br><br>
                                <em>"{snippet}..."</em>
                                </div>""",
                                unsafe_allow_html=True
                            )
                        for l_src in captured_structured_sources:
                            l_badge = l_src.get("badge", "Veri Kaynağı")
                            l_title = l_src.get("title", "")
                            l_detail = l_src.get("detail", "")
                            l_url = l_src.get("url", "")
                            link_html = (
                                f' &nbsp;·&nbsp; <a href="{l_url}" target="_blank" style="color:#D68C45; text-decoration:none; font-weight:600;">Kaynağa Git ↗</a>'
                                if l_url else ""
                            )
                            st.markdown(
                                f"""<div class="source-box">
                                <strong>{l_badge}</strong> &nbsp;|&nbsp; <strong>{l_title}</strong>{link_html}
                                <br><span style="color:#CFCAC0; font-size:0.84rem;">{l_detail}</span>
                                </div>""",
                                unsafe_allow_html=True
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": formatted_sources,
                    "structured_sources": captured_structured_sources,
                    "ticker": detected_or_active_ticker,
                    "model_label": active_chat_model_label,
                    "trace_id": live_trace_id,
                })

            st.rerun()

    # --- SOHBETİ İNDİR VE DIŞA AKTAR EYLEM ÇUBUĞU (AKTİF SOHBET VARSA GÖSTERİLİR) ---
    if len(st.session_state.messages) >= 1 and not prompt_to_process:
        st.markdown("<div style='margin-top: 18px; margin-bottom: 8px;'></div>", unsafe_allow_html=True)
        _, act_center_col, _ = st.columns([0.5, 5.4, 0.5])
        with act_center_col:
            export_ticker, _export_scope = resolve_export_ticker_scope(
                st.session_state.messages,
                fallback_ticker=active_ticker or "BIST",
            )
            exp_col1, exp_col2, exp_col3 = st.columns(3)
            with exp_col1:
                pdf_bytes = export_chat_history_pdf(st.session_state.messages, current_ticker=export_ticker or "THYAO")
                st.download_button(
                    "Kurumsal PDF Raporu İndir (.pdf)",
                    data=pdf_bytes,
                    file_name=f"BIST_Kurumsal_Rapor_{export_ticker}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    key="btn_dl_chat_pdf_bottom",
                    use_container_width=True,
                    help="Antetli, logolu, 5 eksenli Radar grafikli ve DuPont tablolu kurumsal PDF araştırma bülteni"
                )
            with exp_col2:
                md_export = export_chat_history_markdown(st.session_state.messages, current_ticker=export_ticker or "BIST")
                st.download_button(
                    "Seansı İndir (.md)",
                    data=md_export,
                    file_name=f"BIST_Sohbet_{export_ticker}_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
                    mime="text/markdown",
                    key="btn_dl_chat_md_bottom",
                    use_container_width=True,
                    help="Tüm araştırma ve analiz seansını Markdown olarak indir"
                )
            with exp_col3:
                html_export = export_chat_history_html(st.session_state.messages, current_ticker=export_ticker or "BIST")
                st.download_button(
                    "Raporu İndir (.html / Yazdır)",
                    data=html_export,
                    file_name=f"BIST_Sohbet_{export_ticker}_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
                    mime="text/html",
                    key="btn_dl_chat_html_bottom",
                    use_container_width=True,
                    help="Profesyonel antetli araştırma formatında yazdırılabilir HTML raporu"
                )


# --- 2. SEKME: CANLI FİYAT & MUM GRAFİĞİ ---
elif active_module == "Fiyat & Mum Grafiği":
    st.markdown("### BIST Canlı Piyasa ve Fiyat Grafiği")
    st.caption("Borsa İstanbul gerçek zamanlı fiyatları, hacim analizi, SMA 20/50/200 trend çizgileri ve 14 günlük RSI göstergesi.")

    col_sym, col_period, col_cur = st.columns([2.5, 1.0, 0.9])
    with col_sym:
        chart_ticker_default = active_ticker if (active_ticker and active_ticker != "BIST") else "THYAO"
        all_tickers = sorted(list(BIST_100_COMPANIES.keys()))
        def_idx = all_tickers.index(chart_ticker_default) if chart_ticker_default in all_tickers else 0
        chart_ticker = st.selectbox(
            "İncelenecek Hisse",
            options=all_tickers,
            index=def_idx,
            format_func=lambda x: f"{x} - {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="chart_ticker_select"
        )
    with col_period:
        chart_period = st.selectbox(
            "Zaman Aralığı",
            options=["1mo", "3mo", "6mo", "1y", "2y", "5y"],
            index=3,
            format_func=lambda x: {"1mo": "1 Ay", "3mo": "3 Ay", "6mo": "6 Ay", "1y": "1 Yıl", "2y": "2 Yıl", "5y": "5 Yıl"}.get(x, x),
            key="chart_period_select"
        )
    with col_cur:
        chart_currency = st.radio(
            "Para Birimi",
            options=["TL (₺)", "USD ($)"],
            horizontal=True,
            key="chart_currency_toggle",
        )

    macro_snap = get_cached_macro_snapshot()
    st.markdown(
        f"""
        <div style="background:#182017; border:1px solid #2D392A; border-radius:8px; padding:8px 14px; margin-bottom:10px;
            display:flex; flex-wrap:wrap; gap:18px; font-size:0.78rem; color:#CFCAC0;">
            <span><b>Makro ({macro_snap.get('source', 'TCMB')}):</b></span>
            <span>USD/TRY: <b>{macro_snap['usd_try']:.2f}</b> (1Y: %{macro_snap['usd_try_1y_change_pct']:+.1f})</span>
            <span>Yıllık TÜFE: <b>%{macro_snap['cpi_annual_pct']:.1f}</b></span>
            <span>Politika Faizi: <b>%{macro_snap['policy_rate_pct']:.1f}</b></span>
            <span>PPF Referans: <b>%{macro_snap['ppf_annual_yield_pct']:.1f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner(f"{chart_ticker} için canlı piyasa verileri ve grafik yükleniyor..."):
        df_hist, m_info = get_cached_ticker_market_data(chart_ticker, period=chart_period)

    if df_hist is not None and not df_hist.empty:
        ch_val = m_info.get("change_val") or 0.0
        ch_pct = m_info.get("change_pct") or 0.0
        delta_str = f"{ch_val:+.2f} TL ({ch_pct:+.2f}%)"

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Son Kapanış Fiyatı", f"{m_info.get('current_price', 0.0):.2f} TL", delta=delta_str)
        m_col2.metric("Piyasa Değeri", m_info.get("market_cap_str", "N/A"), help="Şirketin güncel BIST piyasa değeri")

        fb_pe, fb_pb = _resolve_multiples_lazy(chart_ticker)
        pe_v = f"{m_info['pe_ratio']:.2f}x" if m_info.get("pe_ratio") else f"{fb_pe:.2f}x"
        pb_v = f"{m_info['pb_ratio']:.2f}x" if m_info.get("pb_ratio") else f"{fb_pb:.2f}x"
        m_col3.metric("F/K & PD/DD", f"{pe_v} / {pb_v}", help="Fiyat/Kazanç ve Piyasa Değeri/Defter Değeri rasyoları")

        rsi_v = f"{m_info['rsi_14']:.1f}" if m_info.get("rsi_14") else "N/A"
        m_col4.metric("14 Günlük RSI", rsi_v, help="30 altı aşırı satım, 70 üzeri aşırı alım bölgesi")

        # Enflasyon Üstü Reel Getiri & PPF Alpha Şeridi (Plan 05)
        period_days_map = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730, "5y": 1825}
        h_days = period_days_map.get(chart_period, 365)
        close_s = df_hist["Close"].dropna()
        if len(close_s) >= 2 and float(close_s.iloc[0]) > 0:
            nom_ret = ((float(close_s.iloc[-1]) / float(close_s.iloc[0])) - 1.0) * 100.0
            real_m = compute_real_return_metrics(nom_ret, horizon_days=h_days, macro_snapshot=macro_snap)
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Dönem Nominal Getiri (TL)", f"%{real_m['nominal_return_pct']:+.1f}")
            rc2.metric(
                "Enflasyon Üstü Reel Getiri",
                f"%{real_m['real_vs_cpi_pct']:+.1f}",
                delta="TÜFE'yi Yendi" if real_m["beats_inflation"] else "TÜFE Altında",
                delta_color="normal" if real_m["beats_inflation"] else "inverse",
            )
            rc3.metric(
                "PPF / Mevduat Üstü Alpha",
                f"%{real_m['alpha_vs_ppf_pct']:+.1f}",
                delta="PPF Üstü" if real_m["beats_ppf"] else "PPF Altında",
                delta_color="normal" if real_m["beats_ppf"] else "inverse",
            )
            rc4.metric(
                "USD Bazlı Getiri ($)",
                f"%{real_m['usd_return_pct']:+.1f}",
                delta="Dolar Üstü" if real_m["beats_usd"] else "Dolar Altında",
                delta_color="normal" if real_m["beats_usd"] else "inverse",
            )

        chart_comp_name = BIST_100_COMPANIES.get(chart_ticker, {}).get("name", chart_ticker)
        plot_df = df_hist
        plot_title_suffix = ""
        if chart_currency == "USD ($)":
            plot_df = convert_ohlcv_to_usd(df_hist, fallback_spot_usdtry=macro_snap["usd_try"])
            plot_title_suffix = " (USD Bazlı $)"
        fig_candle = create_candlestick_chart(plot_df, f"{chart_ticker}{plot_title_suffix}", chart_comp_name)
        render_clean_plotly_chart(fig_candle, allow_zoom=True)
    else:
        st.warning(f"{chart_ticker} için canlı fiyat verisi alınamadı veya piyasa kapalı. Lütfen daha sonra tekrar deneyiniz.")

    # --- DERİN FİNANSAL RASYOLAR: DUPONT & ALTMAN Z-SKORU ---
    st.markdown("---")
    st.markdown(f"#### {chart_ticker} Derin Finansal Rasyolar & Risk Dayanıklılığı")
    st.caption("3 Aşamalı DuPont Modeli (Kârlılık Sürücüleri) ve Altman Z-Skoru (Finansal Dayanıklılık ve İflas Riski İndeksi).")

    with st.spinner(f"{chart_ticker} için DuPont ve Altman Z-Skoru hesaplanıyor..."):
        dupont_res = calculate_dupont_model(chart_ticker)
        altman_res = calculate_altman_z_score(chart_ticker, dupont_res)

    col_dp1, col_dp2 = st.columns([1, 1])
    with col_dp1:
        st.markdown(f"""
        <div style="background: #161C15; border: 1px solid #2D392A; border-radius: 10px; padding: 16px; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 700; color: #F2EFE9; font-size: 0.95rem;">Altman Z-Skoru (İflas/Stres Riski)</span>
                {altman_res['badge_html']}
            </div>
            <div style="font-size: 1.8rem; font-weight: 800; color: {altman_res['zone_color']}; margin: 6px 0;">
                Z = {altman_res['z_score']:.2f}
            </div>
            <p style="font-size: 0.82rem; color: #CFCAC0; margin-bottom: 12px; line-height: 1.5;">
                {altman_res['interpretation']}
            </p>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 0.78rem; color: #9B968D; background: #111611; padding: 10px; border-radius: 8px;">
                <div><b>X1 Likidite:</b> {altman_res['components']['Likidite (X1)']:.2f}</div>
                <div><b>X2 Küm. Kâr:</b> {altman_res['components']['Kümülatif Kârlılık (X2)']:.2f}</div>
                <div><b>X3 Faaliyet Get.:</b> {altman_res['components']['Faaliyet Getirisi (X3)']:.2f}</div>
                <div><b>X4 Kaldıraç:</b> {altman_res['components']['Kaldıraç Gücü (X4)']:.2f}</div>
                <div style="grid-column: span 2;"><b>X5 Varlık Verimi:</b> {altman_res['components']['Varlık Verimi (X5)']:.2f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_dp2:
        st.markdown(f"""
        <div style="background: #161C15; border: 1px solid #2D392A; border-radius: 10px; padding: 16px; margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <span style="font-weight: 700; color: #F2EFE9; font-size: 0.95rem;">DuPont 3-Aşamalı ROE Ayrıştırması</span>
                <span style="background: rgba(187, 113, 37, 0.15); color: #D68C45; border: 1px solid #D68C45; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 700;">
                    ROE: %{dupont_res['roe_pct']:.1f}
                </span>
            </div>
            <div style="font-size: 0.85rem; color: #9B968D; margin-bottom: 6px;">
                <b>Ana Sürücü:</b> <span style="color: #D68C45; font-weight: 600;">{dupont_res['driver']}</span>
            </div>
            <p style="font-size: 0.82rem; color: #CFCAC0; margin-bottom: 10px; line-height: 1.4;">
                {dupont_res['quality_assessment']}
            </p>
            <div style="display: flex; justify-content: space-between; font-size: 0.78rem; background: #111611; padding: 8px 10px; border-radius: 8px; color: #E5E0D7;">
                <span><b>Net Marj:</b> %{dupont_res['net_profit_margin_pct']:.1f}</span>
                <span></span>
                <span><b>Aktif Devir:</b> {dupont_res['asset_turnover']:.2f}x</span>
                <span></span>
                <span><b>Kaldıraç:</b> {dupont_res['equity_multiplier']:.2f}x</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    fig_dupont = create_dupont_breakdown_chart(dupont_res, chart_ticker)
    render_clean_plotly_chart(fig_dupont, allow_zoom=False)

    fig_sankey = create_dupont_sankey_chart(chart_ticker)
    render_clean_plotly_chart(fig_sankey, allow_zoom=False)

    # --- ÇOK YILLI BİLANÇO RÖNTGENİ (2024-12A -> 2025-12A -> 2026-9A / TTM) & TMS 29 / BDDK ---
    st.markdown("---")
    st.markdown(f"#### {chart_ticker} Çok Yıllı Resmi KAP Bilanço Röntgeni (2024–2026)")
    xray_data = build_multi_period_xray(chart_ticker)
    if xray_data.get("available"):
        std_meta = xray_data["standard_meta"]
        fx_badge_html = (
            '<span style="background:rgba(20,184,166,0.16); color:#2DD4BF; border:1px solid #14B8A6; '
            'padding:3px 10px; border-radius:9999px; font-size:0.76rem; font-weight:700; margin-left:8px;">'
            'Döviz Fonksiyonel Gelir Ağırlıklı</span>'
            if xray_data.get("fx_functional")
            else ""
        )
        kap_links_html = " · ".join(
            f'<a href="{p["kap_url"]}" target="_blank" style="color:#D68C45; text-decoration:none;">{p["period_key"]} KAP ↗</a>'
            for p in xray_data["periods"]
            if p.get("kap_url")
        )
        st.markdown(
            f"""
            <div style="background:#161C15; border:1px solid #2D392A; border-radius:10px; padding:12px 16px; margin-bottom:12px;">
                <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px;">
                    <div>
                        <span style="background:{std_meta['bg']}; color:{std_meta['color']}; border:1px solid {std_meta['color']};
                            padding:3px 10px; border-radius:9999px; font-size:0.78rem; font-weight:700;">
                            {std_meta['badge']}
                        </span>
                        {fx_badge_html}
                    </div>
                    <div style="font-size:0.78rem; color:#9B968D;">Resmi Kaynaklar: {kap_links_html or 'KAP XBRL Arşivi'}</div>
                </div>
                <div style="font-size:0.80rem; color:#CFCAC0; margin-top:8px; line-height:1.45;">
                    {std_meta['note']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        xray_df = xray_data["comparison_df"]
        if not xray_df.empty:
            st.dataframe(xray_df, use_container_width=True, hide_index=True)
            csv_bytes = xray_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label=f"⬇ {chart_ticker} 3 Dönemli KAP Tablosunu CSV İndir",
                data=csv_bytes,
                file_name=f"{chart_ticker}_KAP_3Donem_Rontgen.csv",
                mime="text/csv",
                key=f"dl_xray_csv_{chart_ticker}",
            )

        col_xr1, col_xr2 = st.columns(2)
        with col_xr1:
            render_clean_plotly_chart(
                create_multi_period_profitability_chart(xray_data),
                allow_zoom=False,
                key=f"xray_prof_{chart_ticker}",
            )
        with col_xr2:
            render_clean_plotly_chart(
                create_balance_sheet_leverage_chart(xray_data),
                allow_zoom=False,
                key=f"xray_bal_{chart_ticker}",
            )
    else:
        st.info(xray_data.get("reason", "Çok dönemli KAP finansal verisi henüz bulunmuyor."))

    # --- BİLANÇO & KÂR SÜRPRİZİ ANALİZÖRÜ ---
    st.markdown("---")
    st.markdown(f"#### {chart_ticker} Bilanço & Kâr Sürprizi Analizörü (YoY Growth)")
    st.caption("Son dönem mali tablolarındaki net kâr ve hasılatın geçen yılın aynı dönemine göre büyüme hızı ve kâr sürprizi tespiti.")

    surprise_data = analyze_earnings_surprise(chart_ticker)

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    np_delta = f"%{surprise_data['net_profit_growth_pct']:+.1f}"
    col_s1.metric("Yıllık Net Kâr Büyümesi", f"%{surprise_data['net_profit_growth_pct']:.1f}", delta=np_delta, help="Önceki yılın aynı dönemine göre Net Kâr değişimi")

    rev_delta = f"%{surprise_data['revenue_growth_pct']:+.1f}"
    col_s2.metric("Yıllık Satış (Hasılat) Büyümesi", f"%{surprise_data['revenue_growth_pct']:.1f}", delta=rev_delta, help="Önceki yılın aynı dönemine göre Hasılat değişimi")

    col_s3.metric("FAVÖK Marj Trendi", surprise_data.get("margin_trend", "Dengeli"), help="Operasyonel kârlılık marjının genişleme/daralma yönü")
    col_s4.metric("Kâr Sürprizi Derecesi", surprise_data.get("surprise_category", "Pozitif").split(" ")[1] if " " in surprise_data.get("surprise_category", "") else surprise_data.get("surprise_category", "Nötr"), help="Bilanço kâr sürprizi kategorisi")

    col_chart_s, col_text_s = st.columns([1.2, 1])
    with col_chart_s:
        fig_surprise = create_growth_comparison_chart(surprise_data, chart_ticker)
        render_clean_plotly_chart(fig_surprise, allow_zoom=False)

    with col_text_s:
        st.markdown(f"""
        <div style="background: #161C15; border-left: 4px solid {surprise_data['surprise_badge_color']}; padding: 14px 16px; border-radius: 8px; margin-top: 25px;">
            <div style="font-size: 0.95rem; font-weight: 700; color: #F2EFE9; margin-bottom: 8px;">
                {surprise_data['surprise_category']}
            </div>
            <p style="font-size: 0.85rem; color: #CFCAC0; line-height: 1.5; margin-bottom: 0;">
                {surprise_data['analyst_takeaway']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # --- TEMETTÜ ŞAMPİYONLARI & SERBEST NAKİT AKIŞI (FCF) GÜVENLİĞİ ---
    st.markdown("---")
    st.markdown(f"#### {chart_ticker} Temettü Gücü & Serbest Nakit Akışı (FCF) Güvenliği")
    st.caption("Temettü verimi, kâr dağıtım oranı (Payout Ratio), Serbest Nakit Akış Marjı (FCF Margin) ve Temettü Sürdürülebilirlik Skoru.")

    div_metrics = get_cached_dividend_metrics(chart_ticker)

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    col_d1.metric(
        "Temettü Güvenlik Skoru",
        f"{div_metrics['dividend_safety_score']:.0f} / 100",
        help="0-100 arası; FCF gücü, dağıtım oranı dengesi ve düzenli ödeme geçmişine göre hesaplanır"
    )
    col_d2.metric(
        "Temettü Verimi",
        f"%{div_metrics['yield_pct']:.2f}",
        help="Yıllık hisse başına ödenen temettünün güncel hisse fiyatına oranı"
    )
    col_d3.metric(
        "Kâr Dağıtım Oranı",
        f"%{div_metrics['payout_pct']:.1f}",
        help="Net kârın yüzde kaçının temettü olarak ortaklara dağıtıldığı (%30-%75 arası dengeli kabul edilir)"
    )
    col_d4.metric(
        "Serbest Nakit Akış (FCF) Marjı",
        f"%{div_metrics['fcf_margin_pct']:.1f}",
        help="Toplam gelire oranla net nakit yaratma gücü; temettünün borçlanmadan ödenebilirliğini güvenceler"
    )

    col_chart_d, col_text_d = st.columns([1.2, 1])
    with col_chart_d:
        fig_div = create_dividend_chart(div_metrics, chart_ticker)
        render_clean_plotly_chart(fig_div, allow_zoom=False)

    with col_text_d:
        st.markdown(f"""
        <div style="background: #161C15; border-left: 4px solid {div_metrics['badge_color']}; padding: 14px 16px; border-radius: 8px; margin-top: 25px;">
            <div style="font-size: 0.95rem; font-weight: 700; color: #F2EFE9; margin-bottom: 8px;">
                {div_metrics['category']}
            </div>
            <p style="font-size: 0.85rem; color: #CFCAC0; line-height: 1.5; margin-bottom: 10px;">
                {div_metrics['takeaway']}
            </p>
            <div style="font-size: 0.78rem; color: #9B968D;">
                ● Düzenli Temettü Geçmişi: <b>{div_metrics['consecutive_years']} Yıl</b><br>
                ● Sermaye Koruma Puanı: <b>{div_metrics['dividend_safety_score']:.0f} Puan</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- MAKROEKONOMİK SENARYO & DUYARLILIK ANALİZÖRÜ (TORNADO) ---
    st.markdown("---")
    st.markdown(f"#### {chart_ticker} Makroekonomik Duyarlılık & Senaryo Analizörü (Tornado)")
    st.caption("Döviz Kuru (USD/TRY), TCMB Politika Faizi ve Brent Petrol şoklarının şirket kârlılığı üzerindeki duyarlılık simülasyonu.")

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        macro_usd = st.slider("USD/TRY Şoku (%)", min_value=-20.0, max_value=30.0, value=10.0, step=2.5, key="macro_usd_sl")
    with col_m2:
        macro_rate = st.slider("TCMB Faiz Şoku (bps)", min_value=-1000, max_value=1000, value=250, step=50, key="macro_rate_sl", help="+250 bps = +%2.5 faiz artışı")
    with col_m3:
        macro_oil = st.slider("Brent Petrol Şoku (%)", min_value=-30.0, max_value=50.0, value=15.0, step=5.0, key="macro_oil_sl")

    sens_data = analyze_macro_sensitivity(chart_ticker, usd_change_pct=macro_usd, rate_change_bps=macro_rate, oil_change_pct=macro_oil)

    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
    u_sc = sens_data["scenarios"]["usd_try"]
    r_sc = sens_data["scenarios"]["interest_rate"]
    o_sc = sens_data["scenarios"]["brent_oil"]

    col_res1.metric("USD/TRY Kâr Etkisi", f"%{u_sc['impact_pct']:+.2f}", delta=f"{macro_usd:+.1f}% Kur")
    col_res2.metric("Faiz Kâr Etkisi", f"%{r_sc['impact_pct']:+.2f}", delta=f"{macro_rate:+d} bps Faiz")
    col_res3.metric("Brent Petrol Kâr Etkisi", f"%{o_sc['impact_pct']:+.2f}", delta=f"{macro_oil:+.1f}% Emtia")
    tot_delta = f"%{sens_data['total_impact_pct']:+.2f}"
    col_res4.metric("Bileşik Net Kâr Etkisi", tot_delta, delta=tot_delta)

    col_chart_m, col_text_m = st.columns([1.2, 1])
    with col_chart_m:
        fig_tornado = create_sensitivity_tornado_chart(sens_data, chart_ticker)
        render_clean_plotly_chart(fig_tornado, allow_zoom=False)

    with col_text_m:
        st.markdown(f"""
        <div style="background: #161C15; border-left: 4px solid {sens_data['badge_color']}; padding: 14px 16px; border-radius: 8px; margin-top: 25px;">
            <div style="font-size: 0.95rem; font-weight: 700; color: #F2EFE9; margin-bottom: 8px;">
                {sens_data['resilience_badge']}
            </div>
            <p style="font-size: 0.85rem; color: #CFCAC0; line-height: 1.5; margin-bottom: 12px;">
                {sens_data['verdict']}
            </p>
            <div style="font-size: 0.76rem; color: #9B968D; line-height: 1.45; background: #111611; padding: 10px; border-radius: 6px;">
                <div><b>Kur Dinamiği:</b> {u_sc['driver']}</div>
                <div style="margin-top: 4px;"><b>Faiz Dinamiği:</b> {r_sc['driver']}</div>
                <div style="margin-top: 4px;"><b>Emtia/Enerji:</b> {o_sc['driver']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# --- 3. SEKME: ÇİFT ŞİRKET KIYASLAMA (HEAD-TO-HEAD RAKİP ANALİZ MASASI — SANZO WADA #268) ---
elif active_module == "Çift Şirket Kıyaslama":
    st.markdown("### Rakip Kıyaslama & Head-to-Head Analiz Masası")
    st.caption("İki BIST 100 şirketinin canlı piyasa performansını, anlık F/K–PD/DD değerlemesini, 2026 KAP bilanço röntgenini ve 5D finansal sağlık profilini yan yana yarıştırın.")

    all_tickers = sorted(list(BIST_100_COMPANIES.keys()))
    if "compare_ticker_a" not in st.session_state or st.session_state.compare_ticker_a not in all_tickers:
        comp_a_def = active_ticker if (active_ticker and active_ticker in all_tickers) else "THYAO"
        st.session_state.compare_ticker_a = comp_a_def
    if "compare_ticker_b" not in st.session_state or st.session_state.compare_ticker_b not in all_tickers:
        st.session_state.compare_ticker_b = "PGSUS" if st.session_state.compare_ticker_a != "PGSUS" else "ASELS"

    def _apply_peer_preset(sym_a: str, sym_b: str) -> None:
        st.session_state.compare_ticker_a = sym_a
        st.session_state.compare_ticker_b = sym_b

    def _swap_peers() -> None:
        a_cur = st.session_state.compare_ticker_a
        b_cur = st.session_state.compare_ticker_b
        st.session_state.compare_ticker_a = b_cur
        st.session_state.compare_ticker_b = a_cur

    # 1-Tık Sektör Rakip Eşleşmeleri
    preset_cols = st.columns(len(PEER_RIVAL_PRESETS))
    for p_col, (p_label, p_a, p_b) in zip(preset_cols, PEER_RIVAL_PRESETS):
        is_active_pair = (st.session_state.compare_ticker_a == p_a and st.session_state.compare_ticker_b == p_b)
        p_col.button(
            f"{p_a} vs {p_b}",
            key=f"peer_preset_{p_a}_{p_b}",
            help=f"{p_label} Sektör Kıyaslaması",
            use_container_width=True,
            type="primary" if is_active_pair else "secondary",
            on_click=_apply_peer_preset,
            args=(p_a, p_b),
        )

    col_c1, col_sw, col_c2 = st.columns([2.4, 0.55, 2.4])
    with col_c1:
        ticker_a = st.selectbox(
            "1. Şirket (Baz — Raw Sienna)",
            options=all_tickers,
            format_func=lambda x: f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="compare_ticker_a",
        )
    with col_sw:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        st.button("⇄", key="btn_swap_peers", help="İki şirketin yerini değiştir", use_container_width=True, on_click=_swap_peers)
    with col_c2:
        ticker_b = st.selectbox(
            "2. Şirket (Rakip — Nile Blue)",
            options=all_tickers,
            format_func=lambda x: f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="compare_ticker_b",
        )

    def _load_report_fast(sym: str) -> Optional[FundamentalReport]:
        rf_p = REPORTS_DIR / f"{sym}_latest.json"
        if rf_p.exists():
            try:
                return FundamentalReport(**json.loads(rf_p.read_text(encoding="utf-8")))
            except Exception:
                pass
        return load_report_generator().generate_report(sym)

    rep_a, rep_b = None, None
    df_a, m_a, df_b, m_b = None, {}, None, {}
    with st.spinner(f"{ticker_a} vs {ticker_b} canlı piyasa ve KAP verileri hazırlanıyor..."):
        try:
            rep_a = _load_report_fast(ticker_a)
            rep_b = _load_report_fast(ticker_b)
            df_a, m_a = get_cached_ticker_market_data(ticker_a, period="6mo")
            df_b, m_b = get_cached_ticker_market_data(ticker_b, period="6mo")
        except Exception as e:
            st.error(f"Rapor yüklenirken hata: {e}")

    if rep_a and rep_b:
        std_warn = get_standard_comparison_warning(ticker_a, ticker_b)
        if std_warn:
            st.warning(std_warn)

        fb_pe_a, fb_pb_a = _resolve_multiples_lazy(rep_a.ticker, rep_a)
        fb_pe_b, fb_pb_b = _resolve_multiples_lazy(rep_b.ticker, rep_b)
        snap_a = extract_company_peer_snapshot(ticker_a, rep_a, m_a, fb_pe_a, fb_pb_a)
        snap_b = extract_company_peer_snapshot(ticker_b, rep_b, m_b, fb_pe_b, fb_pb_b)
        comp_summary = generate_peer_comparison_summary(rep_a, rep_b)
        fig_rel, ret_6m_a, ret_6m_b = create_relative_performance_chart(df_a, df_b, ticker_a, ticker_b)
        h2h = build_head_to_head_scoreboard(snap_a, snap_b, ret_6m_a=ret_6m_a, ret_6m_b=ret_6m_b)

        def _fmt_px(s: Dict[str, Any]) -> str:
            p = s.get("price")
            c = s.get("change_pct")
            if isinstance(p, (int, float)):
                chg_s = f" ({float(c):+.2f}%)" if isinstance(c, (int, float)) else ""
                return f"{float(p):.2f} TL{chg_s}"
            return "—"

        def _fmt_mult(s: Dict[str, Any]) -> str:
            pe = f"{s['pe_ratio']:.2f}x" if isinstance(s.get("pe_ratio"), (int, float)) else "—"
            pb = f"{s['pb_ratio']:.2f}x" if isinstance(s.get("pb_ratio"), (int, float)) else "—"
            return f"F/K {pe} · PD/DD {pb}"

        winner_txt = (
            f"ÖNE ÇIKAN: {h2h['overall_winner']}"
            if h2h["overall_winner"] != "Berabere"
            else "DENGELİ DÜELLO"
        )
        win_color = "#D68C45" if h2h["overall_winner"] == ticker_a else ("#BCE4E5" if h2h["overall_winner"] == ticker_b else "#B59392")

        # Hero Head-to-Head Skorbord Kartı (CommonMark kod bloğu tuzağını önlemek için sıfır girintili tek parça HTML)
        hero_html = (
            "<div style='display:grid; grid-template-columns:1.35fr 0.7fr 1.35fr; gap:14px; align-items:stretch; margin:10px 0 16px 0;'>"
            "<div style='background:linear-gradient(145deg, #182017 0%, #253122 100%); border:1px solid rgba(187,113,37,0.48); border-top:3px solid #D68C45; border-radius:12px; padding:16px 18px; min-width:0;'>"
            "<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;'>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#D68C45;'>{html_lib.escape(snap_a['ticker'])}</span>"
            f"<span style='font-size:0.72rem; font-weight:700; color:#F2EFE9; background:rgba(187,113,37,0.22); border:1px solid rgba(187,113,37,0.5); padding:2px 9px; border-radius:999px; white-space:nowrap; flex-shrink:0;'>{html_lib.escape(snap_a['accounting_standard'])} · {html_lib.escape(snap_a['latest_period'])}</span>"
            "</div>"
            f"<div style='font-size:0.84rem; color:#CFCAC0; margin-bottom:10px;'>{html_lib.escape(snap_a['company_name'])} · <span style='color:#9B968D;'>{html_lib.escape(snap_a['sector'])}</span></div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.86rem; color:#F2EFE9; font-weight:700; margin-bottom:5px;'>"
            f"<span>{_fmt_px(snap_a)}</span>"
            f"<span style='white-space:nowrap;'>{html_lib.escape(snap_a['market_cap_str'])}</span>"
            "</div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.78rem; color:#9B968D;'>"
            f"<span>{_fmt_mult(snap_a)}</span>"
            f"<span style='white-space:nowrap;'>5D Skor: <b style='color:#D68C45;'>{comp_summary['score1']}/100</b></span>"
            "</div>"
            "</div>"
            "<div style='background:#161C15; border:1px solid #2D392A; border-radius:12px; padding:14px 10px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; min-width:0;'>"
            "<div style='font-size:0.70rem; color:#9B968D; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:4px;'>10 KRİTER DÜELLO</div>"
            "<div style='font-size:1.65rem; font-weight:800; color:#F2EFE9; letter-spacing:0.03em; margin-bottom:6px;'>"
            f"<span style='color:#D68C45;'>{h2h['wins_a']}</span>"
            "<span style='color:#7D7870; font-size:1.1rem; margin:0 6px;'>–</span>"
            f"<span style='color:#BCE4E5;'>{h2h['wins_b']}</span>"
            "</div>"
            f"<span style='font-size:0.72rem; font-weight:700; color:{win_color}; background:rgba(37,49,34,0.85); border:1px solid {win_color}; padding:3px 10px; border-radius:999px; white-space:nowrap;'>{html_lib.escape(winner_txt)}</span>"
            "</div>"
            "<div style='background:linear-gradient(145deg, #182017 0%, #253122 100%); border:1px solid rgba(188,228,229,0.40); border-top:3px solid #BCE4E5; border-radius:12px; padding:16px 18px; min-width:0;'>"
            "<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;'>"
            f"<span style='font-size:1.25rem; font-weight:800; color:#BCE4E5;'>{html_lib.escape(snap_b['ticker'])}</span>"
            f"<span style='font-size:0.72rem; font-weight:700; color:#F2EFE9; background:rgba(188,228,229,0.16); border:1px solid rgba(188,228,229,0.42); padding:2px 9px; border-radius:999px; white-space:nowrap; flex-shrink:0;'>{html_lib.escape(snap_b['accounting_standard'])} · {html_lib.escape(snap_b['latest_period'])}</span>"
            "</div>"
            f"<div style='font-size:0.84rem; color:#CFCAC0; margin-bottom:10px;'>{html_lib.escape(snap_b['company_name'])} · <span style='color:#9B968D;'>{html_lib.escape(snap_b['sector'])}</span></div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.86rem; color:#F2EFE9; font-weight:700; margin-bottom:5px;'>"
            f"<span>{_fmt_px(snap_b)}</span>"
            f"<span style='white-space:nowrap;'>{html_lib.escape(snap_b['market_cap_str'])}</span>"
            "</div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.78rem; color:#9B968D;'>"
            f"<span>{_fmt_mult(snap_b)}</span>"
            f"<span style='white-space:nowrap;'>5D Skor: <b style='color:#BCE4E5;'>{comp_summary['score2']}/100</b></span>"
            "</div>"
            "</div>"
            "</div>"
        )
        st.markdown(hero_html, unsafe_allow_html=True)

        cmp_t1, cmp_t2, cmp_t3 = st.tabs([
            "5D Sağlık Radarı & 6A Göreli Getiri",
            "DuPont Kârlılık & Resmi KAP Bilanço",
            "Head-to-Head Karar Matrisi & Risk/Katalizör",
        ])

        with cmp_t1:
            g_left, g_right = st.columns([1.0, 1.15])
            with g_left:
                fig_comp = create_comparison_radar_chart(rep_a, rep_b)
                render_clean_plotly_chart(fig_comp, allow_zoom=False, key=f"cmp_radar_{ticker_a}_{ticker_b}")
            with g_right:
                render_clean_plotly_chart(fig_rel, allow_zoom=False, key=f"cmp_rel_{ticker_a}_{ticker_b}")

            st.markdown(
                f"""
                <div style="background:#1A2219; border:1px solid #2D392A; border-left:4px solid #BB7125;
                            border-radius:9px; padding:12px 16px; margin-top:6px;">
                    <div style="font-size:0.78rem; color:#D68C45; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;">
                        Analitik Mukayese Sentezi
                    </div>
                    <div style="font-size:0.88rem; color:#E5E0D7; line-height:1.55;">
                        {comp_summary['verdict_text'].replace('**', '')}
                        &nbsp;·&nbsp; 10 kriterlik kantitatif kıyaslamada <b>{ticker_a}</b> <b>{h2h['wins_a']}</b>,
                        <b>{ticker_b}</b> <b>{h2h['wins_b']}</b> kategoride öne çıkmaktadır.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with cmp_t2:
            fig_dup_cmp = create_dupont_comparison_bar_chart(snap_a, snap_b, ticker_a, ticker_b)
            render_clean_plotly_chart(fig_dup_cmp, allow_zoom=False, key=f"cmp_dup_{ticker_a}_{ticker_b}")

            def _kap_card_html(s: Dict[str, Any], accent: str) -> str:
                rev_s = f"{s['revenue_mlr']:.1f} Mlr TL" if isinstance(s.get("revenue_mlr"), (int, float)) else "—"
                ni_s = f"{s['net_income_mlr']:.1f} Mlr TL" if isinstance(s.get("net_income_mlr"), (int, float)) else "—"
                eq_s = f"{s['equity_mlr']:.1f} Mlr TL" if isinstance(s.get("equity_mlr"), (int, float)) else "—"
                nd_s = f"{s['net_debt_to_ebitda']:.2f}x" if isinstance(s.get("net_debt_to_ebitda"), (int, float)) else "—"
                cr_s = f"{s['current_ratio']:.2f}x" if isinstance(s.get("current_ratio"), (int, float)) else "—"
                return (
                    f"<div style='background:#182017; border:1px solid #2D392A; border-left:3px solid {accent}; "
                    f"border-radius:10px; padding:14px 16px;'>"
                    f"<div style='font-weight:700; color:{accent}; font-size:0.94rem; margin-bottom:10px;'>"
                    f"{html_lib.escape(s['ticker'])} — Resmi KAP ({html_lib.escape(s['latest_period'])} · {html_lib.escape(s['accounting_standard'])})</div>"
                    f"<div style='display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.82rem; color:#CFCAC0;'>"
                    f"<div>Hasılat: <b style='color:#F2EFE9;'>{rev_s}</b></div>"
                    f"<div>Net Kâr: <b style='color:#F2EFE9;'>{ni_s}</b></div>"
                    f"<div>Özkaynak: <b style='color:#F2EFE9;'>{eq_s}</b></div>"
                    f"<div>Net Borç / FAVÖK: <b style='color:#F2EFE9;'>{nd_s}</b></div>"
                    f"<div>Cari Oran: <b style='color:#F2EFE9;'>{cr_s}</b></div>"
                    f"<div>Aktif Devir / Kaldıraç: <b style='color:#F2EFE9;'>{s['asset_turnover']:.2f}x / {s['equity_multiplier']:.2f}x</b></div>"
                    f"</div></div>"
                )

            kb1, kb2 = st.columns(2)
            kb1.markdown(_kap_card_html(snap_a, "#D68C45"), unsafe_allow_html=True)
            kb2.markdown(_kap_card_html(snap_b, "#BCE4E5"), unsafe_allow_html=True)

        with cmp_t3:
            h2h_df = pd.DataFrame(h2h["rows"])
            st.dataframe(h2h_df, use_container_width=True, hide_index=True)

            cr_a, cr_b = st.columns(2)
            with cr_a:
                cats_a = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(c)}</li>" for c in (rep_a.catalysts or ["Operasyonel verimlilik"])[:3])
                risks_a = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(r)}</li>" for r in (rep_a.risk_factors or ["Makroekonomik dalgalanma"])[:3])
                st.markdown(
                    f"""
                    <div style="background:#182017; border:1px solid rgba(187,113,37,0.38); border-radius:10px; padding:14px 16px;">
                        <div style="font-weight:700; color:#D68C45; font-size:0.92rem; margin-bottom:8px;">{html_lib.escape(ticker_a)} — Katalizörler & Riskler</div>
                        <div style="font-size:0.76rem; color:#A3C586; font-weight:700; text-transform:uppercase;">Büyüme Katalizörleri</div>
                        <ul style="margin:4px 0 10px 16px; padding:0; font-size:0.82rem; color:#CFCAC0;">{cats_a}</ul>
                        <div style="font-size:0.76rem; color:#E08679; font-weight:700; text-transform:uppercase;">İzlenecek Riskler</div>
                        <ul style="margin:4px 0 0 16px; padding:0; font-size:0.82rem; color:#CFCAC0;">{risks_a}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with cr_b:
                cats_b = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(c)}</li>" for c in (rep_b.catalysts or ["Operasyonel verimlilik"])[:3])
                risks_b = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(r)}</li>" for r in (rep_b.risk_factors or ["Makroekonomik dalgalanma"])[:3])
                st.markdown(
                    f"""
                    <div style="background:#182017; border:1px solid rgba(188,228,229,0.34); border-radius:10px; padding:14px 16px;">
                        <div style="font-weight:700; color:#BCE4E5; font-size:0.92rem; margin-bottom:8px;">{html_lib.escape(ticker_b)} — Katalizörler & Riskler</div>
                        <div style="font-size:0.76rem; color:#A3C586; font-weight:700; text-transform:uppercase;">Büyüme Katalizörleri</div>
                        <ul style="margin:4px 0 10px 16px; padding:0; font-size:0.82rem; color:#CFCAC0;">{cats_b}</ul>
                        <div style="font-size:0.76rem; color:#E08679; font-weight:700; text-transform:uppercase;">İzlenecek Riskler</div>
                        <ul style="margin:4px 0 0 16px; padding:0; font-size:0.82rem; color:#CFCAC0;">{risks_b}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.download_button(
                f"Kıyaslama Matrisini İndir ({ticker_a}_vs_{ticker_b}.csv)",
                data=h2h_df.to_csv(index=False).encode("utf-8"),
                file_name=f"BIST_Kiyaslama_{ticker_a}_vs_{ticker_b}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="btn_dl_peer_csv",
            )


# --- TEFAS YATIRIM FONLARI TERMİNALİ (AFA, AFT, AFV, GRT & TÜM TEFAS EVRENİ) ---
elif active_module == "TEFAS Fon Terminali":
    st.markdown("### TEFAS Yatırım Fonları Kurumsal Analiz & Kıyaslama Terminali")
    st.caption(
        "AFA, AFT, AFV, GRT, YAY, MAC, IIH, PPN başta olmak üzere 42+ popüler fonun ve canlı TEFAS API üzerinden "
        "tüm 1.500+ TEFAS fonunun Sharpe, Sortino, Max Drawdown, USD bazlı reel getiri, stopaj neti ve örtüşme analizi."
    )

    fund_tab1, fund_tab2, fund_tab3 = st.tabs([
        "Çoklu Fon Kıyaslama & Örtüşme",
        "TEFAS Fon Tarayıcı & Canlı Sorgu",
        "Stopaj & Fon Sepeti Makro What-If",
    ])

    all_catalog_codes = sorted(list(TEFAS_FUND_CATALOG.keys()))

    with fund_tab1:
        default_cmp = [c for c in ("AFA", "AFT", "AFV", "GRT") if c in all_catalog_codes]
        selected_funds = st.multiselect(
            "Kıyaslanacak TEFAS Fonlarını Seçin (2–5 fon önerilir)",
            options=all_catalog_codes,
            default=default_cmp,
            format_func=lambda c: f"{c} — {TEFAS_FUND_CATALOG[c]['name']} ({TEFAS_FUND_CATALOG[c]['category']})",
            key="tefas_cmp_multiselect",
        )
        extra_code = st.text_input(
            "Katalog Dışı Herhangi Bir TEFAS Fon Kodu Ekle (Opsiyonel, örn: KYA, ZFB, GMR)",
            value="",
            max_chars=5,
            key="tefas_extra_code_input",
        ).upper().strip()
        if extra_code and len(extra_code) == 3 and extra_code not in selected_funds:
            selected_funds = list(selected_funds) + [extra_code]

        use_live_tefas = st.checkbox(
            "Canlı TEFAS API'den güncel fiyat serisini çek (Circuit Breaker + 24s SQLite önbellek korumalı)",
            value=False,
            key="tefas_live_toggle",
        )

        if selected_funds:
            comp_res = get_cached_tefas_comparison(tuple(selected_funds), allow_live=use_live_tefas)
            valid_f = comp_res["codes"]
            if valid_f:
                if comp_res["diversification_note"]:
                    st.info(f"**Kurumsal Portföy Özeti:** {comp_res['diversification_note']}")
                for warn in comp_res["overlap_warnings"]:
                    st.warning(warn)

                # Özet Metrik Tablosu
                table_rows = []
                for c in valid_f:
                    p = comp_res["profiles"][c]
                    table_rows.append({
                        "Fon": c,
                        "Kategori": p["category"],
                        "Risk": f"{p['risk_level']}/7",
                        "1A (%)": p["returns_tl"]["1m"],
                        "YTD (%)": p["returns_tl"]["ytd"],
                        "1Y Brüt (%)": p["returns_tl"]["1y"],
                        "Stopaj (%)": p["stopaj_pct"],
                        "1Y Net (%)": p["net_after_stopaj_1y_pct"],
                        "1Y USD Reel (%)": p["usd_1y_return_pct"],
                        "Volatilite (%)": p["volatility_pct"],
                        "Sharpe": p["sharpe_ratio"],
                        "Sortino": p["sortino_ratio"],
                        "Max DD (%)": p["max_drawdown_pct"],
                        "Yön. Ücr. (%)": p["management_fee_pct"],
                    })
                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

                fig_growth, fig_dd, fig_corr = create_fund_comparison_charts(valid_f)
                fig_f_radar = create_fund_spider_chart(valid_f)

                fc1, fc2 = st.columns([1.25, 1.0])
                with fc1:
                    render_clean_plotly_chart(fig_growth, allow_zoom=False, key="tefas_growth_chart")
                with fc2:
                    render_clean_plotly_chart(fig_f_radar, allow_zoom=False, key="tefas_radar_chart")

                fc3, fc4 = st.columns([1.15, 1.0])
                with fc3:
                    render_clean_plotly_chart(fig_dd, allow_zoom=False, key="tefas_dd_chart")
                with fc4:
                    render_clean_plotly_chart(fig_corr, allow_zoom=False, key="tefas_corr_chart")

                # Varlık Dağılımı & İlk Pozisyon Detayları
                with st.expander("Fonların Varlık Dağılımı, Benchmark & Başlıca Pozisyonları", expanded=False):
                    for c in valid_f:
                        p = comp_res["profiles"][c]
                        alloc_s = " • ".join(f"{k}: **%{v:.1f}**" for k, v in p.get("allocation", {}).items())
                        holds_s = ", ".join(p.get("top_holdings", []))
                        st.markdown(
                            f"**{c} — {p['name']}** (`{p['founder']}` | Kaynak: `{p['data_source']}`)  \n"
                            f"• **Benchmark:** {p['benchmark']} (Alfa: `{p['alpha_pct']:+.1f}%`, Beta: `{p['beta']:.2f}`)  \n"
                            f"• **Varlık Dağılımı:** {alloc_s}  \n"
                            f"• **Başlıca Varlıklar:** `{holds_s}`"
                        )
            else:
                st.error("Seçilen fon kodları için veri getirilemedi.")

    with fund_tab2:
        sc_c1, sc_c2, sc_c3, sc_c4 = st.columns([1.4, 1.0, 1.0, 1.0])
        with sc_c1:
            sel_cat = st.selectbox("Fon Kategorisi", options=get_fund_categories(), key="tefas_sc_cat")
        with sc_c2:
            max_risk = st.slider("Maks. Risk Seviyesi", 1, 7, 7, key="tefas_sc_risk")
        with sc_c3:
            min_sharpe = st.number_input("⭐ Min. Sharpe", value=-1.0, step=0.1, key="tefas_sc_sharpe")
        with sc_c4:
            only_zero_tax = st.checkbox("Yalnızca %0 Stopaj", value=False, key="tefas_sc_tax0")

        scr_rows = [
            row for row in get_cached_tefas_screener_rows(sel_cat)
            if row["Risk"] <= max_risk
            and row["Sharpe"] >= min_sharpe
            and (not only_zero_tax or row["Stopaj (%)"] == 0)
        ]
        scr_df = pd.DataFrame(scr_rows)
        if not scr_df.empty:
            scr_df = scr_df.sort_values(by="Sharpe", ascending=False)
            st.caption(f"Filtreye uyan **{len(scr_df)} TEFAS fonu** (Sharpe oranına göre sıralı):")
            st.dataframe(scr_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Bu filtrelere uyan fon bulunamadı.")

    with fund_tab3:
        st.markdown("#### Fon Sepeti Makro 'What-If'Stres Testi & Stopaj Net Getiri Hesaplayıcı")
        w_col1, w_col2 = st.columns([1.1, 1.3])
        with w_col1:
            basket_funds = st.multiselect(
                "Sepet Fonları",
                options=all_catalog_codes,
                default=[c for c in ("AFA", "AFT", "AFV", "GRT") if c in all_catalog_codes],
                key="tefas_macro_basket",
            )
            init_cap = st.number_input("Yatırım Tutarı (TL)", min_value=10_000.0, value=250_000.0, step=10_000.0, key="tefas_macro_cap")
            custom_weights: Dict[str, float] = {}
            for bf in basket_funds:
                custom_weights[bf] = st.slider(
                    f"Ağırlık — {bf} (%)",
                    min_value=0,
                    max_value=100,
                    value=int(100 // max(len(basket_funds), 1)),
                    key=f"tefas_w_{bf}",
                )
        with w_col2:
            sh_usd = st.slider("USD/TRY Değişimi (%)", -20, 50, 15, key="tefas_sh_usd")
            sh_sp = st.slider("🇺🇸 S&P 500 / NASDAQ Değişimi (%)", -35, 40, -10, key="tefas_sh_sp")
            sh_eu = st.slider("🇪🇺 Avrupa Borsaları Değişimi (%)", -30, 35, -5, key="tefas_sh_eu")
            sh_gold = st.slider("Ons Altın Değişimi (%)", -25, 45, 15, key="tefas_sh_gold")
            sh_bist = st.slider("🇹🇷 BIST-100 Değişimi (%)", -35, 50, 5, key="tefas_sh_bist")
            sh_rate = st.slider("TCMB Faiz Değişimi (bps)", -1000, 1000, 0, step=100, key="tefas_sh_rate")

        if custom_weights and sum(custom_weights.values()) > 0:
            sim_out = FundQuantAgent.simulate_fund_portfolio_macro_shock(
                custom_weights,
                usd_change_pct=float(sh_usd),
                sp500_change_pct=float(sh_sp),
                eu_equity_change_pct=float(sh_eu),
                gold_change_pct=float(sh_gold),
                bist_change_pct=float(sh_bist),
                rate_change_bps=float(sh_rate),
                initial_capital_tl=float(init_cap),
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Sepet Toplam Etki", f"{sim_out['portfolio_impact_pct']:+.2f}%")
            m2.metric("Tahmini Kâr / Zarar", f"{sim_out['pnl_tl']:+,.0f} TL")
            m3.metric("Senaryo Sonu Portföy", f"{sim_out['final_capital_tl']:,.0f} TL")

            if sim_out["breakdown"]:
                st.dataframe(pd.DataFrame(sim_out["breakdown"]), use_container_width=True, hide_index=True)


# --- 3.5 SEKME: MAKRO 'WHAT-IF' ŞOK & BİLANÇO STRES TESTİ SİMÜLATÖRÜ ---
elif active_module == "Makro What-If Simülatörü":
    st.markdown("### BIST Makroekonomik 'What-If'Şok & Bilanço Stres Testi Simülatörü")
    st.caption("USD/TRY döviz kuru, TCMB politika faizi ve Brent petrol şoklarında şirketlerin Satış Hasılatı, FAVÖK, Net Dönem Kârı, DuPont ROE ve Altman Z-Skorunun nasıl değiştiğini anlık simüle edin.")

    all_bist_sim = sorted(list(BIST_100_COMPANIES.keys()))
    sim_default_tk = active_ticker if (active_ticker and active_ticker != "BIST") else "THYAO"
    sim_def_idx = all_bist_sim.index(sim_default_tk) if sim_default_tk in all_bist_sim else 0

    top_c1, top_c2 = st.columns([1.2, 1.8])
    with top_c1:
        sim_ticker = st.selectbox(
            "Stres Testi Yapılacak Şirket",
            options=all_bist_sim,
            index=sim_def_idx,
            format_func=lambda x: f"{x} - {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="whatif_ticker_sel",
        )
    with top_c2:
        preset_names = list(MACRO_REGIME_PRESETS.keys())
        selected_preset = st.selectbox(
            "Hazır Makroekonomik Rejim Senaryosu Seçin",
            options=preset_names,
            index=0,
            key="whatif_preset_sel",
        )

    preset_cfg = MACRO_REGIME_PRESETS[selected_preset]
    st.info(f"**Senaryo Tanımı:** {preset_cfg['description']}")

    sl_c1, sl_c2, sl_c3 = st.columns(3)
    with sl_c1:
        wf_fx = st.slider(
            "USD/TRY Kur Şoku (%)",
            min_value=-20.0,
            max_value=50.0,
            value=float(preset_cfg["fx_shock_pct"]),
            step=2.0,
            key=f"wf_fx_{selected_preset}",
        )
    with sl_c2:
        wf_rate = st.slider(
            "TCMB Politika Faizi Şoku (bps)",
            min_value=-1000,
            max_value=1000,
            value=int(preset_cfg["rate_shock_bps"]),
            step=50,
            key=f"wf_rate_{selected_preset}",
            help="+500 bps = +%5.0 politika faizi artışı, -500 bps = 500 baz puan faiz indirimi",
        )
    with sl_c3:
        wf_oil = st.slider(
            "Brent Petrol / Emtia Şoku (%)",
            min_value=-30.0,
            max_value=50.0,
            value=float(preset_cfg["oil_shock_pct"]),
            step=2.5,
            key=f"wf_oil_{selected_preset}",
        )

    sim_res = simulate_macro_shock(
        ticker=sim_ticker,
        fx_shock_pct=wf_fx,
        rate_shock_bps=wf_rate,
        oil_shock_pct=wf_oil,
    )

    b_data = sim_res["baseline"]
    s_data = sim_res["simulated"]
    d_data = sim_res["deltas"]

    # 4 Ana Simülasyon Metrik Kartı
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric(
        "Simüle Net Dönem Kârı",
        f"{s_data['net_profit_billion_tl']:.2f} Mr TL",
        delta=f"{d_data['net_profit_delta_billion_tl']:+.2f} Mr TL (%{d_data['net_profit_change_pct']:+.2f})",
        help=f"Baz Net Kâr: {b_data['net_profit_billion_tl']:.2f} Milyar TL",
    )
    mc2.metric(
        "Simüle FAVÖK (EBITDA)",
        f"{s_data['ebitda_billion_tl']:.2f} Mr TL",
        delta=f"{d_data['ebitda_delta_billion_tl']:+.2f} Mr TL (%{d_data['ebitda_change_pct']:+.2f})",
        help=f"Baz FAVÖK: {b_data['ebitda_billion_tl']:.2f} Milyar TL",
    )
    mc3.metric(
        "Simüle DuPont ROE (%)",
        f"%{s_data['roe_pct']:.1f}",
        delta=f"%{d_data['roe_delta_pct']:+.1f} (Baz: %{b_data['roe_pct']:.1f})",
        help="Şok sonrası yeni Özkaynak Kârlılığı",
    )
    mc4.metric(
        "Simüle Altman Z-Skoru",
        f"{s_data['z_score']:.2f}",
        delta=f"{d_data['z_score_delta']:+.2f} ({s_data['zone'].split('(')[0].strip()})",
        help=f"Baz Altman Z-Skoru: {b_data['z_score']:.2f}",
    )

    with st.expander("Analistin Makro Şok Geçişkenlik Muhakemesi (<think>)", expanded=False):
        clean_th = sim_res["think_reasoning"].replace("<think>", "").replace("</think>", "").strip()
        st.markdown(
            f"""<div style="font-size:0.84rem; color:#BCE4E5; background:rgba(26, 34, 25,0.8); padding:12px 14px; border-radius:8px; border-left:3px solid #D68C45; font-family:monospace; white-space:pre-wrap; line-height:1.6;">{clean_th}</div>""",
            unsafe_allow_html=True,
        )

    ch_col1, ch_col2 = st.columns([1.15, 1.0])
    with ch_col1:
        fig_wf = create_whatif_waterfall_chart(sim_res)
        render_clean_plotly_chart(fig_wf, allow_zoom=False)
    with ch_col2:
        fig_ba = create_whatif_before_after_chart(sim_res)
        render_clean_plotly_chart(fig_ba, allow_zoom=False)

    st.markdown(
        f"""
        <div style="background: #161C15; border-left: 4px solid {sim_res['badge_color']}; padding: 14px 18px; border-radius: 8px; margin-top: 8px; margin-bottom: 18px;">
            <div style="font-size: 0.98rem; font-weight: 700; color: #F2EFE9; margin-bottom: 6px;">
                {sim_res['resilience_badge']} — Stratejik Bilanço Değerlendirmesi
            </div>
            <p style="font-size: 0.86rem; color: #CFCAC0; line-height: 1.55; margin-bottom: 8px;">
                {sim_res['verdict']}
            </p>
            <div style="font-size: 0.80rem; color: #9B968D; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; background: #111611; padding: 10px 12px; border-radius: 6px;">
                <div><b>Kur Geçişkenliği:</b> {sim_res['scenarios']['usd_try']['driver']}</div>
                <div><b>Faiz Hassasiyeti:</b> {sim_res['scenarios']['interest_rate']['driver']}</div>
                <div><b>Emtia / Enerji:</b> {sim_res['scenarios']['brent_oil']['driver']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("##### Aynı Makro Şok Altında BIST Öncü Hisseler Dayanıklılık Ligi")
    st.caption(f"Seçili senaryoda (USD/TRY: {wf_fx:+.0f}%, Faiz: {wf_rate:+d} bps, Brent: {wf_oil:+.0f}%) en pozitif ayrışan ve en çok baskılanan BIST hisseleri.")
    lb_rows = simulate_sector_leaderboard_under_shock(
        fx_shock_pct=wf_fx,
        rate_shock_bps=wf_rate,
        oil_shock_pct=wf_oil,
    )
    lb_df = pd.DataFrame([
        {
            "Hisse": r["ticker"],
            "Şirket": r["company_name"],
            "Sektör": r["sector"],
            "Baz Net Kâr (Mr TL)": f"{r['base_np_billion_tl']:.2f}",
            "Simüle Net Kâr (Mr TL)": f"{r['sim_np_billion_tl']:.2f}",
            "Net Kâr Değişimi (%)": f"%{r['np_change_pct']:+.2f}",
            "Baz ROE (%)": f"%{r['base_roe_pct']:.1f}",
            "Simüle ROE (%)": f"%{r['sim_roe_pct']:.1f}",
            "Simüle Altman Z": f"{r['sim_z_score']:.2f}",
            "Dayanıklılık Sınıfı": r["resilience_badge"],
        }
        for r in lb_rows
    ])
    st.dataframe(lb_df, use_container_width=True, hide_index=True)


# --- 4. SEKME: BİRLEŞİK PORTFÖY OPTİMİZASYON & RİSK MASASI (BIST + TEFAS) ---
elif active_module == "Portföy Risk Simülatörü":
    st.markdown("### Birleşik Portföy Optimizasyon & Risk Masası (BIST + TEFAS)")
    st.caption("BIST hisseleri ile TEFAS fonlarını tek portföyde birleştirin; gizli örtüşme (Overlap X-Ray), Markowitz Max-Sharpe ağırlıkları, %95/%99 VaR-CVaR ve stres testlerini ölçün.")

    ptab_unified, ptab_classic = st.tabs([
        "Birleşik BIST + TEFAS Risk & Optimizasyon Masası",
        "Klasik BIST Temel Sağlık & Kelly Simülatörü",
    ])

    with ptab_unified:
        if "unified_portfolio" not in st.session_state:
            st.session_state.unified_portfolio = load_user_portfolio()

        u_left, u_right = st.columns([1.05, 2.0])
        with u_left:
            st.markdown("##### Varlık Ekle (BIST Hisse veya TEFAS Fon)")
            asset_kind = st.radio("Varlık Türü", ["BIST Hisse", "TEFAS Fonu"], horizontal=True, key="uni_asset_kind")
            with st.form("add_unified_asset_form", clear_on_submit=True):
                if asset_kind == "BIST Hisse":
                    sym_pick = st.selectbox("BIST 100 Hissesi", sorted(list(BIST_100_COMPANIES.keys())), key="uni_bist_pick")
                    atype_val = "BIST"
                else:
                    tefas_opts = sorted(list(TEFAS_FUND_CATALOG.keys()))
                    sym_pick = st.selectbox(
                        "TEFAS Fonu",
                        tefas_opts,
                        format_func=lambda c: f"{c} — {TEFAS_FUND_CATALOG[c]['name'][:34]}",
                        key="uni_tefas_pick",
                    )
                    atype_val = "TEFAS"
                w_pick = st.number_input("Ağırlık (%)", min_value=1.0, max_value=100.0, value=20.0, step=5.0)
                if st.form_submit_button("Sepete Ekle / Güncelle", use_container_width=True):
                    found = [x for x in st.session_state.unified_portfolio if x["symbol"] == sym_pick and x["asset_type"] == atype_val]
                    if found:
                        found[0]["weight"] = float(w_pick)
                    else:
                        st.session_state.unified_portfolio.append({"symbol": sym_pick, "asset_type": atype_val, "weight": float(w_pick)})
                    save_user_portfolio(st.session_state.unified_portfolio)
                    st.rerun()

            port_tl = st.number_input("Toplam Portföy Tutarı (TL)", min_value=10_000.0, max_value=100_000_000.0, value=250_000.0, step=25_000.0, key="uni_port_tl")
            max_cap_pct = st.slider("Maksimum Tek Varlık Tavanı (%)", min_value=20, max_value=80, value=40, step=5, key="uni_max_cap")

            st.markdown("###### Aktif Birleşik Sepet:")
            rem_idx = None
            for idx, it in enumerate(st.session_state.unified_portfolio):
                c1, c2, c3 = st.columns([2.2, 1.0, 0.8])
                badge = "[BIST]" if it.get("asset_type") == "BIST" else "[TEFAS]"
                c1.write(f"**{badge} {it['symbol']}**")
                c2.write(f"%{float(it.get('weight', 0)):.0f}")
                if c3.button("Sil", key=f"del_uni_{idx}_{it['symbol']}"):
                    rem_idx = idx
            if rem_idx is not None:
                st.session_state.unified_portfolio.pop(rem_idx)
                save_user_portfolio(st.session_state.unified_portfolio)
                st.rerun()

        with u_right:
            if st.session_state.unified_portfolio:
                with st.spinner("Birleşik BIST + TEFAS kovaryans, Markowitz Etkin Sınır ve VaR/CVaR hesaplanıyor..."):
                    uni_res = get_cached_unified_portfolio(
                        json.dumps(st.session_state.unified_portfolio, sort_keys=True),
                        portfolio_value_tl=float(port_tl),
                        max_single_weight=float(max_cap_pct) / 100.0,
                    )
                if "error" in uni_res:
                    st.error(uni_res["error"])
                else:
                    rk = uni_res["risk"]
                    exp_info = uni_res["exposure"]
                    opt_info = uni_res["optimization"]
                    rm_p = rk["real_return_metrics"]

                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Yıllık Getiri / Sharpe", f"%{rk['annual_return_pct']:.1f}", delta=f"Sharpe: {rk['sharpe']:.2f}")
                    k2.metric("Enflasyon Üstü Reel", f"%{rm_p['real_vs_cpi_pct']:+.1f}", delta=f"PPF Alpha: %{rm_p['alpha_vs_ppf_pct']:+.1f}")
                    k3.metric("1G %95 VaR", f"%{rk['var_95_1d_pct']:.2f}", delta=f"-{rk['var_95_1d_tl']:,.0f} TL", delta_color="inverse")
                    k4.metric("1A %95 CVaR (Stres)", f"%{rk['cvar_95_1m_pct']:.1f}", delta=f"-{rk['cvar_95_1m_tl']:,.0f} TL", delta_color="inverse")
                    k5.metric("Max Drawdown", f"%{rk['max_drawdown_pct']:.1f}", delta=f"Vol: %{rk['annual_vol_pct']:.1f}", delta_color="off")

                    for w_msg in exp_info.get("overlap_warnings", []):
                        st.warning(w_msg)

                    uc1, uc2 = st.columns([1.25, 1.0])
                    with uc1:
                        render_clean_plotly_chart(create_efficient_frontier_chart(uni_res), allow_zoom=False, key="uni_ef_chart")
                    with uc2:
                        render_clean_plotly_chart(create_effective_exposure_chart(exp_info), allow_zoom=False, key="uni_exp_chart")

                    render_clean_plotly_chart(create_stress_test_bar_chart(rk), allow_zoom=False, key="uni_stress_chart")

                    # Optimal Ağırlık Karşılaştırma Tablosu
                    ms_w = opt_info.get("max_sharpe", {}).get("weights_pct", {})
                    mv_w = opt_info.get("min_vol", {}).get("weights_pct", {})
                    rp_w = opt_info.get("risk_parity", {}).get("weights_pct", {})
                    opt_rows = [
                        {
                            "Sembol": h["symbol"],
                            "Tür": h["asset_type"],
                            "Kategori / Sektör": h["category"],
                            "Mevcut (%)": f"%{h['weight_pct']:.1f}",
                            "Max-Sharpe (%)": f"%{ms_w.get(h['symbol'], 0.0):.1f}",
                            "Min-Risk (%)": f"%{mv_w.get(h['symbol'], 0.0):.1f}",
                            "Risk Parity (%)": f"%{rp_w.get(h['symbol'], 0.0):.1f}",
                        }
                        for h in uni_res["holdings"]
                    ]
                    st.markdown("##### Optimal Ağırlık Önerileri (Ledoit-Wolf Shrinkage + Tavan Korumalı)")
                    st.dataframe(pd.DataFrame(opt_rows), use_container_width=True, hide_index=True)

                    if st.button("Max-Sharpe Optimal Ağırlıkları Sepetime Uygula", key="apply_max_sharpe_btn"):
                        st.session_state.unified_portfolio = [
                            {"symbol": h["symbol"], "asset_type": h["asset_type"], "weight": float(ms_w.get(h["symbol"], h["weight_pct"]))}
                            for h in uni_res["holdings"]
                        ]
                        save_user_portfolio(st.session_state.unified_portfolio)
                        st.rerun()
            else:
                st.info("Analiz için sol taraftan en az bir BIST hissesi veya TEFAS fonu ekleyin.")

    with ptab_classic:
        if "portfolio_items" not in st.session_state:
            st.session_state.portfolio_items = [
                {"ticker": "THYAO", "weight": 35.0},
                {"ticker": "TUPRS", "weight": 30.0},
                {"ticker": "AKBNK", "weight": 20.0},
                {"ticker": "EREGL", "weight": 15.0},
            ]

        port_col1, port_col2 = st.columns([1, 2])

        with port_col1:
            st.markdown("##### Portföy Varlıkları & Ağırlıklar")
            all_bist = sorted(list(BIST_100_COMPANIES.keys()))

            with st.form("add_stock_to_portfolio_form", clear_on_submit=True):
                add_ticker = st.selectbox("Hisse Ekle", options=all_bist, index=0)
                add_weight = st.number_input("Hedef Ağırlık (%)", min_value=1.0, max_value=100.0, value=20.0, step=5.0)
                submitted_add = st.form_submit_button("Portföye Ekle / Güncelle", use_container_width=True)
                if submitted_add:
                    existing = [it for it in st.session_state.portfolio_items if it["ticker"] == add_ticker]
                    if existing:
                        existing[0]["weight"] = add_weight
                    else:
                        st.session_state.portfolio_items.append({"ticker": add_ticker, "weight": add_weight})
                    st.rerun()

            st.markdown("###### Mevcut Pozisyonlar:")
            total_w = sum(it.get("weight", 0.0) for it in st.session_state.portfolio_items)

            to_remove = None
            for idx, item in enumerate(st.session_state.portfolio_items):
                c_name, c_w, c_del = st.columns([2, 1, 1])
                with c_name:
                    st.write(f"**{item['ticker']}**")
                with c_w:
                    st.write(f"%{item['weight']:.0f}")
                with c_del:
                    if st.button("Sil", key=f"del_port_{idx}_{item['ticker']}"):
                        to_remove = idx

            if to_remove is not None:
                st.session_state.portfolio_items.pop(to_remove)
                st.rerun()

            if total_w != 100.0:
                st.caption(f"Toplam ağırlık: **%{total_w:.0f}** (Analiz sırasında otomatik %100'e normalize edilir).")
            else:
                st.caption(f"Toplam ağırlık: **%{total_w:.0f}**")

            if st.button("Varsayılan BIST Sepetine Sıfırla", use_container_width=True):
                st.session_state.portfolio_items = [
                    {"ticker": "THYAO", "weight": 35.0},
                    {"ticker": "TUPRS", "weight": 30.0},
                    {"ticker": "AKBNK", "weight": 20.0},
                    {"ticker": "EREGL", "weight": 15.0},
                ]
                st.rerun()

        with port_col2:
            if st.session_state.portfolio_items:
                res_port = analyze_portfolio(st.session_state.portfolio_items)
                if "error" in res_port:
                    st.error(res_port["error"])
                else:
                    m1, m2, m3, m4 = st.columns(4)
                    comp_score = res_port.get('composite_health_score', res_port.get('portfolio_composite_score', 0.0))
                    m1.metric("Portföy Sağlık Skoru", f"{comp_score:.1f} / 100", help="Tüm varlıkların temel analiz ve finansal sağlamlık ağırlıklı puanı")
                    sent_emoji = "Pozitif" if res_port['weighted_sentiment'] > 0.1 else ("Negatif" if res_port['weighted_sentiment'] < -0.1 else "Nötr")
                    m2.metric("Ağırlıklı Duygu", f"{sent_emoji} {res_port['weighted_sentiment']:+.2f}", help="-1.0 (Aşırı Negatif) ile +1.0 (Aşırı Pozitif) arası")
                    m3.metric("Sektör Dağılımı", f"{len(res_port['sector_distribution'])} Sektör", help="Portföyün maruz kaldığı farklı sektör sayısı")
                    m4.metric("Duygu Durumu", res_port.get('port_sentiment_label', 'Dengeli'), help="Genel ağırlıklı piyasa duygu etiketi")

                    chart_col1, chart_col2 = st.columns([1, 1])
                    with chart_col1:
                        donut_fig = create_sector_donut_chart(res_port['sector_distribution'])
                        render_clean_plotly_chart(donut_fig, allow_zoom=False)
                    with chart_col2:
                        radar_fig = create_portfolio_radar_chart(res_port['weighted_5d'])
                        render_clean_plotly_chart(radar_fig, allow_zoom=False)

                    st.markdown("##### Pozisyon Analizi & Kelly Ağırlık Optimizasyonu")
                    reb_map = {r["ticker"]: r for r in res_port.get("rebalance_suggestions", [])}
                    holdings_df = pd.DataFrame([
                        {
                            "Hisse": h["ticker"],
                            "Şirket": h.get("company_name", h.get("name", h["ticker"])),
                            "Sektör": h["sector"],
                            "Mevcut": f"%{h.get('weight_pct', h.get('current_weight', 0.0)):.1f}",
                            "Sağlık Skoru": f"{h.get('stock_avg_score', h.get('fundamental_score', 0.0)):.1f}",
                            "Duygu": f"{h.get('sentiment_score', 0.0):+.2f}",
                            "Kelly Optimize": f"%{reb_map.get(h['ticker'], {}).get('optimal_weight', h.get('weight_pct', 0.0)):.1f}",
                            "Aksiyon": reb_map.get(h['ticker'], {}).get('action', 'KORU')
                        }
                        for h in res_port.get("holdings", res_port.get("holdings_breakdown", []))
                    ])
                    st.dataframe(holdings_df, use_container_width=True, hide_index=True)

                    sec_cnt = len(res_port['sector_distribution'])
                    st.markdown(f"""
                    <div style="background: #161C15; border-left: 4px solid #D68C45; padding: 12px 16px; border-radius: 6px; margin-top: 10px; font-size: 0.85rem; color: #CFCAC0;">
                        <b>Analist Strateji Notu:</b> Portföyünüz {sec_cnt} farklı sektöre dağılmış olup genel temel sağlık skoru 100 üzerinden <b>{comp_score:.1f}</b> seviyesindedir. Ağırlıklı piyasa duygu derecesi <b>{res_port.get('port_sentiment_label', 'Dengeli')}</b> ({res_port['weighted_sentiment']:+.2f}) olarak ölçülmüştür. Kelly optimizasyonuna göre yüksek sağlık puanına sahip hisselere sermaye kaydırılması riski minimize eder.
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("Portföy simülatörünü çalıştırmak için lütfen sol menüden en az bir hisse ekleyiniz.")


# --- 5. SEKME: PİYASA ISI HARİTASI & BIST SCREENER ---
elif active_module == "Piyasa Haritası & Screener":
    st.markdown("### BIST 100 Sektörel Piyasa Isı Haritası & Hisse Tarayıcı")
    st.caption("Piyasa değeri ağırlıklı sektörel ısı haritası (Treemap) ve DuPont ROE, Altman Z-Skoru ile çarpanlara dayalı liderlik tarayıcısı.")

    # 1. BÖLÜM: PİYASA ISI HARİTASI (TREEMAP)
    col_t_title, col_t_btn = st.columns([3, 1])
    with col_t_title:
        st.markdown("##### Canlı Sektörel Piyasa Dağılımı")
    with col_t_btn:
        refresh_heat = st.button("Haritayı Yenile", key="btn_refresh_heat", use_container_width=True)

    with st.spinner("BIST 100 sektörel piyasa haritası derleniyor..."):
        if refresh_heat:
            get_cached_heatmap_dataset.clear()
        df_heatmap = get_cached_heatmap_dataset()
        fig_treemap = create_bist_treemap(df_heatmap)
        render_clean_plotly_chart(fig_treemap, allow_zoom=False)

    st.divider()

    # 2. BÖLÜM: BIST SCREENER / LEADERBOARD
    st.markdown("##### Sektörel Liderlik & Rasyo Filtreleme Tablosu (BIST Screener)")
    st.caption("DuPont Özkaynak Kârlılığı, Altman Dayanıklılık Z-Skoru, F/K Çarpanları ve Birleşik Kalite Puanına göre hisseleri filtreleyin.")

    all_sectors = ["Tümü"] + sorted(list(set(BIST_100_COMPANIES[t].get("sector", "Genel") for t in BIST_100_COMPANIES)))

    col_flt1, col_flt2, col_flt3, col_flt4 = st.columns(4)
    with col_flt1:
        scr_sector = st.selectbox("Sektör Seçimi", options=all_sectors, index=0, key="scr_sec_sel")
    with col_flt2:
        scr_min_roe = st.slider("Asgari DuPont ROE (%)", min_value=0.0, max_value=40.0, value=10.0, step=2.0, key="scr_roe_sl")
    with col_flt3:
        scr_min_z = st.slider("Asgari Altman Z-Skoru", min_value=0.0, max_value=3.5, value=1.2, step=0.1, help="1.23 altı stres bölgesi, 2.90 üzeri güvenli bölge", key="scr_z_sl")
    with col_flt4:
        scr_sort_by = st.selectbox(
            "Sıralama Ölçütü",
            options=["composite_score", "roe_pct", "z_score", "pe_ratio"],
            format_func=lambda x: {
                "composite_score": "⭐ Birleşik Kalite Skoru",
                "roe_pct": "DuPont ROE (%)",
                "z_score": "Altman Z-Skoru",
                "pe_ratio": "F/K Oranı (En Düşük)"
            }.get(x, x),
            key="scr_sort_sel"
        )

    # Sıralama yönü (F/K için azalan yerine artan tercih edilir)
    sort_ascending = (scr_sort_by == "pe_ratio")

    with st.spinner("BIST rasyo evreni taranıyor..."):
        df_screener_raw = get_cached_screener_universe()
        df_ranked = filter_and_rank_screener(
            df_screener_raw,
            sector=scr_sector,
            min_roe=scr_min_roe,
            min_z_score=scr_min_z,
            sort_by=scr_sort_by,
            ascending=sort_ascending,
            top_n=30
        )

    if not df_ranked.empty:
        # Formatlanmış kurumsal gösterim tablosu
        display_df = pd.DataFrame([
            {
                "Hisse": r["ticker"],
                "Şirket": r["company_name"],
                "Sektör": r["sector"],
                "KAP Dönem": r.get("kap_period", "-"),
                "Standart": r.get("accounting_standard", "TMS29"),
                "DuPont ROE": f"%{r['roe_pct']:.1f}",
                "Net Marj": f"%{r['net_margin_pct']:.1f}",
                "Temettü": f"%{r.get('dividend_yield_pct', 0.0):.1f}",
                "Altman Z": f"{r['z_score']:.2f}",
                "Risk Bölgesi": r["zone"].split(" ")[0] if " " in r["zone"] else r["zone"],
                "F/K": f"{r['pe_ratio']:.2f}",
                "PD/DD": f"{r['pb_ratio']:.2f}",
                "Kalite Skoru": f"{r['composite_score']:.1f}",
                "Analist Kararı": r["decision"]
            }
            for _, r in df_ranked.iterrows()
        ])
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.caption(f"Filtrelere uyan toplam **{len(df_ranked)}** hisse listelendi. Sıralama ölçütü: **{scr_sort_by}**.")
    else:
        st.warning("Belirlenen kriterlere uyan hisse bulunamadı. Lütfen filtre parametrelerini genişletiniz.")


# --- 6. SEKME: CANLI KAP BİLDİRİMLERİ ---
elif active_module == "Canlı KAP Akışı & Radar":
    st.markdown("### Canlı KAP Bildirimleri & Fırsat Radarı")
    st.caption("Kamuyu Aydınlatma Platformu (kap.org.tr) resmi API'sinden gerçek zamanlı şirket, özel durum (ÖDA), finansal rapor ve TEFAS fon bildirimleri.")

    top_k1, top_k2, top_k3 = st.columns([1.4, 1.0, 0.8])
    with top_k1:
        kap_scope = st.radio(
            "Bildirim Kapsamı",
            options=["BIST 100", "Tüm BIST (500+)", "TEFAS Fon & SPK"],
            horizontal=True,
            key="kap_scope_radio",
        )
    with top_k2:
        kap_days_label = st.selectbox(
            "Tarih Aralığı",
            options=["Son 1 Gün", "Son 3 Gün", "Son 7 Gün", "Son 30 Gün"],
            index=2,
            key="kap_days_sel",
        )
        kap_days_map = {"Son 1 Gün": 1, "Son 3 Gün": 3, "Son 7 Gün": 7, "Son 30 Gün": 30}
        kap_days_val = kap_days_map[kap_days_label]
    with top_k3:
        st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        force_kap_refresh = st.button("Canlı Yenile", key="btn_kap_live_refresh", use_container_width=True)

    col_kf1, col_kf2 = st.columns([1, 1])
    with col_kf1:
        if kap_scope == "BIST 100":
            kap_ticker_filter = st.selectbox(
                "Şirket Filtrele",
                options=["Tümü"] + sorted(list(BIST_100_COMPANIES.keys())),
                index=0,
                key="kap_filter_ticker",
            )
        else:
            kap_ticker_filter = st.text_input(
                "Hisse / Fon Kodu Ara (Opsiyonel, örn: PGSUS, KCHOL, AFA)",
                value="",
                key="kap_filter_text_code",
            ).upper().strip() or "Tümü"
    with col_kf2:
        kap_cat_filter = st.selectbox(
            "Kategori",
            options=[
                "Tümü",
                "Yeni İş İlişkisi",
                "Temettü",
                "Finansal Rapor",
                "Yatırım",
                "Finansman",
                "Pay Alım",
                "Operasyonel",
                "Özel Durum",
                "SPK / Fon",
            ],
            index=0,
            key="kap_filter_cat",
        )

    if force_kap_refresh:
        get_cached_kap_disclosures.clear()
        disclosures = get_recent_kap_disclosures(
            ticker_filter=kap_ticker_filter,
            category_filter=kap_cat_filter,
            scope=kap_scope,
            days_back=kap_days_val,
            limit=30,
            allow_live=True,
            force_refresh=True,
        )
    else:
        disclosures = get_cached_kap_disclosures(
            ticker_filter=kap_ticker_filter,
            category_filter=kap_cat_filter,
            scope=kap_scope,
            days_back=kap_days_val,
            limit=30,
        )

    src_mode = disclosures[0].get("source", "kap_live") if disclosures else "kap_live"
    if src_mode == "kap_live":
        src_badge = "Canlı KAP API Bağlı"
    elif src_mode == "kap_sqlite_cache":
        src_badge = "Canlı KAP Önbellek (5 dk TTL)"
    else:
        src_badge = "Yedek Arşiv Modu (KAP API geçici erişilemedi)"

    st.markdown(
        f"<div style='font-size:0.78rem; color:#9B968D; margin-bottom:10px;'>"
        f"<b>{src_badge}</b> &nbsp;•&nbsp; Kapsam: <b>{kap_scope}</b> ({kap_days_label}) "
        f"&nbsp;•&nbsp; Listelenen: <b>{len(disclosures)} bildirim</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if disclosures:
        for item in disclosures:
            btn_label = f"Bildirimi KAP'ta Aç (#{item['id']}) ↗" if "/Bildirim/" in item.get("kap_url", "") else f"{item['ticker']} Resmi KAP Bildirimleri ↗"
            st.markdown(f"""
            <div style="background: #161C15; border: 1px solid #182236; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                    <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
                        <span style="font-weight: 800; font-size: 0.95rem; color: #D68C45;">{item['ticker']}</span>
                        <span style="color: #9B968D; font-size: 0.82rem;">{item['company_name']}</span>
                        <span style="background: rgba(188, 228, 229, 0.1); color: #9B968D; padding: 2px 8px; border-radius: 4px; font-size: 0.72rem;">{item['category']}</span>
                    </div>
                    <div>
                        {item['badge_html']}
                    </div>
                </div>
                <div style="font-weight: 600; font-size: 0.88rem; color: #F2EFE9; margin-bottom: 6px;">
                    {item['title']}
                </div>
                <div style="color: #CFCAC0; font-size: 0.82rem; line-height: 1.5; margin-bottom: 8px;">
                    {item['summary']}
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; font-size: 0.75rem; color: #7D7870;">
                    <span>Bildirim Tarihi: {item['time_str']}</span>
                    <a href="{item['kap_url']}" target="_blank" style="color: #D68C45; text-decoration: none; font-weight: 600; background: rgba(187, 113, 37, 0.08); padding: 4px 10px; border-radius: 6px; border: 1px solid rgba(187, 113, 37, 0.25);">{btn_label}</a>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("Seçili tarih aralığı ve filtrelere uygun KAP bildirimi bulunamadı. Tarih aralığını genişletebilir veya kapsamı 'Tüm BIST (500+)' yapabilirsiniz.")



elif active_module == "İzleme Listesi & Not Defteri":
    st.markdown("### Kalıcı İzleme Listesi, Analist Not Defteri & 7/24 Telegram Alarm Merkezi")
    st.caption("Kişiselleştirilmiş hisse portföy takip listeniz, analist notları ve 7/24 çalışan Telegram KAP/Fiyat alarm kuralları (`user_data/`).")

    wl_tab_main, wl_tab_alerts = st.tabs([
        "İzleme Listesi & Not Defteri",
        "7/24 Telegram KAP & Fiyat Alarm Merkezi",
    ])

    with wl_tab_main:
        col_wl_view, col_notes_view = st.columns([1, 1], gap="large")

        with col_wl_view:
            st.markdown("#### Takip Listem (Watchlist)")
            user_wl = load_watchlist()

            with st.container():
                w_add_c1, w_add_c2 = st.columns([3, 1])
                with w_add_c1:
                    all_bist_symbols = sorted(list(BIST_100_COMPANIES.keys()))
                    add_sym_choice = st.selectbox("Hisse Ekle", options=all_bist_symbols, key="wl_screen_add_sym", label_visibility="collapsed")
                with w_add_c2:
                    if st.button("Ekle", key="btn_wl_screen_add", use_container_width=True):
                        add_to_watchlist(add_sym_choice)
                        st.toast(f"{add_sym_choice} listenize eklendi!")
                        st.rerun()

            if user_wl:
                for sym in user_wl:
                    info = BIST_100_COMPANIES.get(sym, {})
                    comp_n = info.get("name", sym)
                    sec_n = info.get("sector", "Genel")

                    st.markdown(f"""
                    <div style="background:#182017; border:1px solid #2D392A; border-radius:10px; padding:12px 14px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-weight:700; color:#D68C45; font-size:1.05rem;">{sym} <span style="font-size:0.78rem; color:#9B968D; font-weight:normal;">({sec_n})</span></div>
                            <div style="font-size:0.84rem; color:#E5E0D7;">{comp_n}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_act1, c_act2 = st.columns([3, 1])
                    with c_act1:
                        if st.button(f"{sym} Analizine Odaklan", key=f"btn_foc_{sym}", use_container_width=True):
                            st.session_state["user_selected_ticker_company"] = comp_n
                            st.toast(f"{sym} aktif filtreye alındı!")
                            st.rerun()
                    with c_act2:
                        if st.button("Sil", key=f"btn_rm_wl_{sym}", help=f"{sym} hissesini çıkar", use_container_width=True):
                            remove_from_watchlist(sym)
                            st.toast(f"{sym} listeden çıkarıldı.")
                            st.rerun()
            else:
                st.info("İzleme listeniz şu anda boş. Yukarıdaki menüden BIST hisselerini ekleyerek takip listenizi oluşturabilirsiniz.")

        with col_notes_view:
            st.markdown("#### Analist Not Defteri")
            saved_notes_list = load_saved_notes()

            with st.form("screen_new_note_form", clear_on_submit=True):
                st.markdown("##### Yeni Analist Notu Ekle")
                c_sym = active_ticker if (active_ticker and active_ticker != "BIST") else "GENEL"
                n_title = st.text_input("Başlık", placeholder=f"Örn: {c_sym} Kârlılık ve Marj Trendi Değerlendirmesi")
                n_content = st.text_area("Not Detayı", placeholder="Analiz dipnotları, marj beklentileri veya katalizörler...", height=110)
                if st.form_submit_button("Notu Kaydet", use_container_width=True):
                    if n_content.strip():
                        add_saved_note(ticker=c_sym, title=n_title or f"{c_sym} Notu", content=n_content)
                        st.toast("Analist notu kaydedildi!")
                        st.rerun()

            st.markdown("---")
            if saved_notes_list:
                for n in saved_notes_list:
                    st.markdown(f"""
                    <div style="background: #111611; border: 1px solid #2D392A; border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                            <span style="font-weight: 700; color: #D68C45; font-size: 0.92rem;">{n.get('ticker', 'GENEL')}</span>
                            <span style="font-size: 0.74rem; color: #7D7870;">{n.get('created_at', '')}</span>
                        </div>
                        <div style="font-weight: 600; font-size: 0.88rem; color: #F2EFE9; margin-bottom: 6px;">{n.get('title', '')}</div>
                        <div style="font-size: 0.82rem; color: #CFCAC0; line-height: 1.5; white-space: pre-wrap;">{n.get('content', '')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    if st.button("Notu Sil", key=f"screen_del_note_{n.get('id')}", use_container_width=True):
                        delete_saved_note(n.get("id"))
                        st.toast("Not silindi.")
                        st.rerun()
            else:
                st.info("Kayıtlı not bulunmuyor. Sohbet ekranındaki 'Notlarıma Kaydet'butonuyla veya yukarıdaki form ile notlarınızı ekleyebilirsiniz.")

    with wl_tab_alerts:
        tg_tok, tg_cid = get_telegram_credentials()
        tg_ready = bool(tg_tok and tg_cid)
        st.markdown(
            f"""
            <div style="background:#0B1220; border:1px solid #2D392A; border-radius:10px; padding:12px 16px; margin-bottom:12px;">
                <b>Telegram Bot Durumu:</b> {'Bağlı (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` tanımlı)' if tg_ready else 'Yapılandırma Bekliyor — GitHub Secrets / `.env` içine `TELEGRAM_BOT_TOKEN` ve `TELEGRAM_CHAT_ID` ekleyin'}
                <div style="font-size:0.78rem; color:#9B968D; margin-top:4px;">
                    GitHub Actions (<code>.github/workflows/kap_price_alert_bot.yml</code>) BIST seans saatlerinde (Pzt–Cum 09:00–19:00 TR) her 30 dakikada bir ücretsiz ve 7/24 tarama yapar.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        al_c1, al_c2 = st.columns([1.2, 1.8])
        alert_rules = load_alert_rules()
        with al_c1:
            st.markdown("##### Yeni Alarm Kuralı Ekle / Güncelle")
            with st.form("telegram_alert_rule_form", clear_on_submit=True):
                al_sym = st.selectbox("Hisse", sorted(list(BIST_100_COMPANIES.keys())), key="al_sym_pick")
                al_kap_hi = st.checkbox("Sadece Yüksek Etkili KAP (Sözleşme, Temettü, Geri Alım, Bilanço)", value=True)
                al_p_above = st.number_input("Hedef Fiyat Üstü (TL · 0=Kapalı)", min_value=0.0, value=0.0, step=5.0)
                al_p_below = st.number_input("Destek Fiyat Altı (TL · 0=Kapalı)", min_value=0.0, value=0.0, step=5.0)
                al_chg = st.number_input("Günlük Sert Hareket Eşiği (%±)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)
                al_rsi_lo = st.number_input("RSI Aşırı Satım Eşiği (<=)", min_value=10.0, max_value=45.0, value=30.0, step=2.0)
                if st.form_submit_button("Alarm Kuralını Kaydet", use_container_width=True):
                    new_r = AlertRule(
                        ticker=al_sym,
                        kap_high_impact_only=al_kap_hi,
                        price_above=al_p_above if al_p_above > 0 else None,
                        price_below=al_p_below if al_p_below > 0 else None,
                        daily_change_abs_pct=float(al_chg),
                        rsi_oversold=float(al_rsi_lo),
                    )
                    updated_rules = [r for r in alert_rules if r.ticker != al_sym] + [new_r]
                    save_alert_rules(updated_rules)
                    st.toast(f"{al_sym} alarm kuralı kaydedildi!")
                    st.rerun()

            if st.button("Telegram Test Mesajı Gönder", use_container_width=True, key="btn_tg_test_msg"):
                sample_html = format_alert_telegram_html({
                    "ticker": "ASELS",
                    "kind": "TEST",
                    "severity_badge": "BAĞLANTI TESTİ",
                    "title": "BIST Analist 7/24 Alarm Botu Aktif!",
                    "summary_bullets": [
                        "Gelişme: Telegram bot bağlantınız başarıyla doğrulandı.",
                        "Kapsam: Kritik KAP bildirimleri + Fiyat/RSI eşikleri 7/24 izleniyor.",
                        "Anti-Spam: Aynı KAP asla 2 kez gelmez, fiyat alarmları 4 saat cooldown korumalıdır.",
                    ],
                })
                ok_tg, msg_tg = send_telegram_message(sample_html)
                if ok_tg:
                    st.success(f"{msg_tg}")
                else:
                    st.warning(f"{msg_tg}")

        with al_c2:
            st.markdown("##### Aktif Alarm Kuralları")
            if alert_rules:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Hisse": r.ticker,
                            "KAP Filtresi": "Yüksek Etki" if r.kap_high_impact_only else "Tümü",
                            "Fiyat Üstü": f"{r.price_above:.2f} TL" if r.price_above else "—",
                            "Fiyat Altı": f"{r.price_below:.2f} TL" if r.price_below else "—",
                            "Günlük %±": f"%{r.daily_change_abs_pct:.1f}",
                            "RSI Alt": f"<= {r.rsi_oversold:.0f}",
                        }
                        for r in alert_rules
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            al_state = load_alert_state()
            al_hist = al_state.get("history", [])
            if al_hist:
                st.markdown("##### Son Tetiklenen Alarmlar")
                st.dataframe(pd.DataFrame(list(reversed(al_hist[-15:]))), use_container_width=True, hide_index=True)


elif active_module == "Temel Analiz & Rapor Merkezi":
    all_bist_tickers = sorted(list(BIST_100_COMPANIES.keys()))
    def_rep_idx = all_bist_tickers.index(active_ticker) if active_ticker in all_bist_tickers else 0

    col_rep_head, col_rep_pick = st.columns([3, 2])
    with col_rep_head:
        st.markdown(f"### {active_ticker} Temel Analiz & Kurumsal Rapor Merkezi")
        st.caption("BIST 100 hisselerinin yapılandırılmış JSON araştırma modelleri, 5D finansal sağlık radarı, BIST-Trend-Forecaster hibrit karar köprüsü ve RAG benchmark karnesi.")
    with col_rep_pick:
        active_ticker = st.selectbox(
            "Raporu Görüntülenecek Şirket",
            options=all_bist_tickers,
            index=def_rep_idx,
            format_func=lambda x: f"{x} - {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="rep_center_active_ticker"
        )
    
    rep_file = REPORTS_DIR / f"{active_ticker}_latest.json"
    active_report_obj = None
    if rep_file.exists():
        try:
            with open(rep_file, "r", encoding="utf-8") as rf:
                active_report_obj = FundamentalReport(**json.load(rf))
        except Exception:
            pass

    # Üst Bölüm: Hibrit Karar Kartı & 5D Radar
    col_rep_l, col_rep_r = st.columns([1, 1], gap="large")
    
    with col_rep_l:
        st.markdown("#### BIST-Trend-Forecaster Hibrit Karar Kartı")
        fc_sig: Optional[Dict[str, Any]] = None
        m_quick: Optional[Dict[str, Any]] = None
        if active_report_obj:
            try:
                _, m_quick = get_cached_ticker_market_data(active_ticker, period="3mo")
                fc_sig = get_cached_forecaster_signal(
                    active_ticker,
                    json.dumps(m_quick or {}, default=str, sort_keys=True),
                    float(active_report_obj.sentiment_score),
                )
            except Exception:
                fc_sig = None

        if fc_sig:
            dec = fc_sig["combined_decision"]
            decision_color = fc_sig["decision_color"]
            fund_sc = fc_sig.get("fundamental_score_100", round(((float(fc_sig.get("fundamental_sentiment", 0.0)) + 1.0) / 2.0) * 100.0, 1))
            trend_short = fc_sig["trend_label"].split("(")[0].strip()
            blended_sc = fc_sig["blended_score_100"]
            kelly_v = fc_sig["kelly_pct"]
            exp_30d = fc_sig["expected_30d_return_pct"]
            if dec == "GÜÇLÜ AL":
                rationale_txt = f"Güçlü temel görünüm ({fund_sc}/100) ve pozitif canlı teknik ivme ({trend_short}) hisseyi destekliyor; disiplinli Çeyrek-Kelly ağırlığı %{kelly_v:.1f}."
            elif dec == "AL / BİRİKTİR":
                rationale_txt = f"Temel ({fund_sc}/100) ve canlı teknik momentum ({trend_short}) dengeli yükseliş sinyali veriyor; kademeli birikim için Kelly ağırlığı %{kelly_v:.1f}."
            elif dec == "DİKKAT / AZALT":
                rationale_txt = f"Temel veya teknik zayıflık nedeniyle yeni alım riski yüksek; sermaye koruma odaklı Kelly tahsisi %0.0."
            else:
                rationale_txt = f"Birleşik skor ({blended_sc:.1f}/100) yeni alım eşiğinin (60/100) altında; mevcut pozisyon izlenmeli, yeni alım için ek katalizör beklenmelidir (Kelly: %0.0)."

            unified_card_html = (
                "<div style='background:linear-gradient(145deg, #182017 0%, #253122 100%); border:1px solid rgba(187,113,37,0.38); border-radius:12px; padding:18px; margin-bottom:14px; box-shadow:0 4px 14px rgba(0,0,0,0.4);'>"
                "<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:12px;'>"
                f"<span style='font-size:1.08rem; font-weight:700; color:#F2EFE9;'>{html_lib.escape(active_ticker)} Hibrit Karar Sinyali</span>"
                f"<span style='background:rgba(187,113,37,0.15); color:{decision_color}; border:1px solid {decision_color}; padding:4px 12px; border-radius:9999px; font-weight:700; font-size:0.83rem; white-space:nowrap;'>{html_lib.escape(dec)}</span>"
                "</div>"
                "<div style='display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:12px; font-size:0.86rem;'>"
                "<div style='background:rgba(26,34,25,0.65); padding:8px 12px; border-radius:8px; border:1px solid #2D392A;'>"
                f"<span style='color:#9B968D;'>Temel Analiz Skoru:</span><br><strong style='color:#D68C45; font-size:1.02rem;'>{fund_sc:.1f} / 100</strong></div>"
                "<div style='background:rgba(26,34,25,0.65); padding:8px 12px; border-radius:8px; border:1px solid #2D392A;'>"
                f"<span style='color:#9B968D;'>Canlı Teknik Yön:</span><br><strong style='color:#A3C586; font-size:1.02rem;'>{html_lib.escape(trend_short)}</strong></div>"
                "<div style='background:rgba(26,34,25,0.65); padding:8px 12px; border-radius:8px; border:1px solid #2D392A;'>"
                f"<span style='color:#9B968D;'>Birleşik Karar Skoru:</span><br><strong style='color:#F2EFE9; font-size:1.02rem;'>{blended_sc:.1f} / 100</strong></div>"
                "<div style='background:rgba(26,34,25,0.65); padding:8px 12px; border-radius:8px; border:1px solid #2D392A;'>"
                f"<span style='color:#9B968D;'>Kelly Tahsisi (Çeyrek-Kelly):</span><br><strong style='color:#D49B4B; font-size:1.02rem;'>%{kelly_v:.1f} Portföy</strong></div>"
                "</div>"
                f"<div style='font-size:0.82rem; color:#CFCAC0; line-height:1.45; margin-bottom:8px;'>{html_lib.escape(rationale_txt)}</div>"
                f"<div style='font-size:0.75rem; color:#9B968D; margin-bottom:14px;'><b>30G Beklenti:</b> %{exp_30d:+.1f} · {html_lib.escape(fc_sig['technical_notes'])} · <i>{html_lib.escape(fc_sig['source'])}</i></div>"
                f"<a href='{FORECASTER_BASE_URL}/?ticker={active_ticker}' target='_blank' style='display:block; text-align:center; background:linear-gradient(135deg, #BB7125, #9A5A1C); color:white; padding:10px 14px; border-radius:8px; text-decoration:none; font-weight:600; font-size:0.88rem; box-shadow:0 2px 8px rgba(187,113,37,0.4);'>BIST-Trend-Forecaster'da Teknik Modeli İncele ↗</a>"
                "</div>"
            )
            st.markdown(unified_card_html, unsafe_allow_html=True)

        # Antetli Kurumsal Araştırma Raporu (PDF & HTML) + 4 Sayfalık Yatırım Komitesi Bülteni (Plan 10)
        if active_report_obj and fc_sig:
            try:

                committee_pdf = generate_committee_pdf_bytes(active_report_obj, market_data=m_quick, forecaster_signal=fc_sig)
                st.download_button(
                    label=f"{active_ticker} 4 Sayfalık Yatırım Komitesi PDF Bülteni (.pdf)",
                    data=committee_pdf,
                    file_name=f"{active_ticker}_4Sayfa_Yatirim_Komitesi_Bulteni.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    help="Sayfa 1: Yönetici Özeti | Sayfa 2: 3 Dönemli KAP & DuPont | Sayfa 3: Makro Reel Getiri | Sayfa 4: Tez & Resmi KAP Kaynakları",
                )
                committee_html = generate_committee_html_bulletin(active_report_obj, market_data=m_quick, forecaster_signal=fc_sig)
                st.download_button(
                    label=f"{active_ticker} 4 Sayfalık A4 Print-HTML Bülteni (.html)",
                    data=committee_html,
                    file_name=f"{active_ticker}_4Sayfa_Yatirim_Komitesi_Bulteni.html",
                    mime="text/html",
                    use_container_width=True,
                )

                exec_pdf = generate_executive_pdf_report(ticker=active_ticker)
                st.download_button(
                    label=f"{active_ticker} Antetli Kurumsal Araştırma Raporunu İndir (.pdf)",
                    data=exec_pdf,
                    file_name=f"{active_ticker}_Kurumsal_Arastirma_Raporu.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    help="Doğrudan indirilebilir antetli, logolu, 5 eksenli Radar ve DuPont tablolu PDF bülteni"
                )
                from src.integration.models import HybridSignalResponse
                _dec_map = {
                    "GÜÇLÜ AL": "GÜÇLÜ AL",
                    "AL / BİRİKTİR": "AL",
                    "TUT / İZLE": "TUT / NÖTR",
                    "DİKKAT / AZALT": "SAT",
                }
                synced_hybrid_sig = HybridSignalResponse(
                    ticker=active_ticker,
                    company_name=active_report_obj.company_name,
                    fundamental_score=float(fund_sc),
                    fundamental_sentiment=active_report_obj.sentiment_label,
                    technical_score=round(float(fc_sig["up_probability"]) * 100.0, 1),
                    technical_trend=trend_short,
                    composite_score=float(blended_sc),
                    decision=_dec_map.get(dec, "TUT / NÖTR"),
                    kelly_allocation_percent=float(kelly_v),
                    rationale=rationale_txt,
                    report_date=datetime.now().strftime("%Y-%m-%d"),
                )
                exec_html = generate_executive_html_report(active_report_obj, market_data=m_quick, hybrid_signal=synced_hybrid_sig)
                st.download_button(
                    label=f"{active_ticker} Antetli Araştırma Raporunu İndir (.html)",
                    data=exec_html,
                    file_name=f"{active_ticker}_Kurumsal_Arastirma_Raporu.html",
                    mime="text/html",
                    use_container_width=True,
                    help="Yazdırılabilir profesyonel antetli araştırma notu"
                )
            except Exception as e:
                st.caption(f"Araştırma raporu hazırlanamadı: {e}")

    with col_rep_r:
        st.markdown("#### 5 Boyutlu Finansal Sağlık Radarı")
        if active_report_obj:
            fig_rad = create_radar_chart(active_report_obj)
            render_clean_plotly_chart(fig_rad, allow_zoom=False)
        else:
            st.info(f"{active_ticker} için henüz finansal karne oluşturulmadı.")

    st.divider()

    # 2020-2026 Çoklu Yıl Trend Evrimi & Projeksiyon Tablosu
    st.markdown(f"#### {active_ticker} 2020–2026 Çoklu Yıl Finansal Trend Evrimi & Projeksiyon Tablosu")
    st.caption("2020–2024 KAP gerçekleşen mali verileri ve 2025T–2026T ileriye dönük analist projeksiyon serisi.")
    try:
        from src.tools.financial_tools import tool_get_multiyear_trend
        trend_res = tool_get_multiyear_trend(active_ticker, start_year=2020, end_year=2026)
        t_c1, t_c2, t_c3 = st.columns(3)
        t_c1.metric("Analiz Ufku", "2020 – 2026 (7 Yıl)")
        t_c2.metric("2020–2026 Hasılat YBBO (CAGR)", f"%{trend_res['cagr_revenue_pct']:.1f}")
        t_c3.metric("2020–2026 Net Kâr YBBO (CAGR)", f"%{trend_res['cagr_net_profit_pct']:.1f}")

        trend_df = pd.DataFrame([
            {
                "Yıl": r["year_label"],
                "Dönem Türü": r["status"],
                "Satış Hasılatı (Milyar TL)": f"{r['revenue_billion_tl']:,.1f}",
                "Net Dönem Kârı (Milyar TL)": f"{r['net_profit_billion_tl']:,.1f}",
                "Net Kâr Marjı (%)": f"%{r['net_margin_pct']:.1f}",
                "Özkaynak Kârlılığı (ROE %)": f"%{r['roe_pct']:.1f}",
                "Borç / Özkaynak": f"{r['debt_to_equity']:.2f}x",
            }
            for r in trend_res.get("yearly_series", [])
        ])
        st.dataframe(trend_df, use_container_width=True, hide_index=True)
        st.info(f"**2020–2026 Trend Değerlendirmesi:** {trend_res['analyst_summary']}")
    except Exception as e:
        st.caption(f"Çoklu yıl trend tablosu oluşturulamadı: {e}")

    st.divider()
    
    # Alt Bölüm: RAG Kalite & Benchmark Karnesi
    st.markdown("#### RAG Kalite ve Halüsinasyon Savunma Benchmark Karnesi")
    st.caption("Ragas ve TruLens endüstriyel metrikleri baz alınarak ölçülen BIST RAG doğruluk skorları.")
    
    bm_path = REPORTS_DIR / "rag_benchmark_report.json"
    if bm_path.exists():
        try:
            with open(bm_path, "r", encoding="utf-8") as bf:
                bm_data = json.load(bf)
            sm = bm_data.get("summary_metrics", {})
            b_c1, b_c2, b_c3, b_c4 = st.columns(4)
            b_c1.metric("Sadakat (Faithfulness)", sm.get("faithfulness_percent", "%85.1"))
            b_c2.metric("Tuzak Savunması", sm.get("trap_defense_success_percent", "%100.0"))
            b_c3.metric("Bağlam İsabeti", sm.get("context_relevance_percent", "%88.5"))
            b_c4.metric("Test Senaryosu", f"{bm_data.get('total_test_cases', 8)} Vaka")
            
            st.download_button(
                label="rag_benchmark_report.json İndir",
                data=json.dumps(bm_data, ensure_ascii=False, indent=2),
                file_name="rag_benchmark_report.json",
                mime="application/json",
                use_container_width=True
            )
        except Exception as e:
            st.caption(f"Benchmark verisi okunamadı: {e}")


# --- 9. SEKME: CANLI LLMOPS KONTROL MERKEZİ & DPO FLYWHEEL (PLAN 06 — ENTERPRISE UPGRADE) ---
elif active_module == "LLMOps & DPO Merkezi":
    import uuid as _uuid_ops

    _ops_user = st.session_state.get("auth_user") or {}
    _ops_is_admin = (not _ops_user.get("is_guest", True)) and str(_ops_user.get("role", "")).lower() == "admin"

    # Üst Kontrol Çubuğu (Pencere Seçimi + Canlı Yenileme)
    hdr_l, hdr_r1, hdr_r2 = st.columns([3.2, 1.1, 0.8])
    with hdr_l:
        st.markdown("### Canlı LLMOps Kontrol Merkezi & DPO Data Flywheel")
        st.caption("Gerçek zamanlı çıkarım telemetrisi (TTFT / P95), LangSmith tarzı Trace Gezgini, altyapı sağlık matrisi ve MG LLM v2 kapalı döngü DPO stüdyosu.")
    with hdr_r1:
        ops_window = st.selectbox(
            "Zaman Penceresi",
            [7, 30, 90],
            index=1,
            format_func=lambda d: f"Son {d} Gün",
            key="ops_window_sel",
            label_visibility="collapsed",
        )
    with hdr_r2:
        if st.button("Yenile", use_container_width=True, key="ops_refresh_btn"):
            st.rerun()

    kpis = get_llmops_kpis(window_days=ops_window)
    health_rows = get_system_health_matrix()
    def _is_ops_healthy(st_text: str) -> bool:
        low_s = str(st_text or "").lower()
        if "aktif değil" in low_s or "sigorta" in low_s or "hata" in low_s:
            return False
        return any(k in low_s for k in ("aktif", "sağlıklı", "hazır", "yapılandırıldı", "canlı"))

    def _is_ops_warning(st_text: str) -> bool:
        low_s = str(st_text or "").lower()
        return any(k in low_s for k in ("bekleniyor", "devre dışı", "test", "eksik", "yedek", "yeni oluşacak", "kontrol"))

    healthy_cnt = sum(1 for r in health_rows if _is_ops_healthy(r["Durum"]))
    total_comp = max(1, len(health_rows))
    health_pct = round((healthy_cnt / total_comp) * 100.0)
    sla_success_pct = round(max(0.0, 100.0 - float(kpis["error_rate_pct"])), 2)
    _health_color = "#7FA665" if health_pct >= 80 else ("#D49B4B" if health_pct >= 55 else "#C85A4A")
    _role_pill = (
        "<span style='background:rgba(127, 166, 101,0.16); color:#A3C586; border:1px solid rgba(127, 166, 101,0.35); padding:3px 10px; border-radius:999px; font-size:0.74rem; font-weight:700;'>ADMIN YETKİSİ AKTİF</span>"
        if _ops_is_admin
        else "<span style='background:rgba(188, 228, 229,0.14); color:#CFCAC0; border:1px solid rgba(188, 228, 229,0.28); padding:3px 10px; border-radius:999px; font-size:0.74rem; font-weight:600;'>Salt İzleme Modu (Yönetici işlemleri için Admin girişi)</span>"
    )

    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;
                    padding:14px 18px; margin:4px 0 14px 0; border-radius:12px;
                    background:linear-gradient(135deg, rgba(26, 34, 25,0.92), rgba(37, 49, 34,0.72));
                    border:1px solid rgba(187, 113, 37,0.24);">
            <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
                <div>
                    <div style="font-size:0.72rem; color:#9B968D; text-transform:uppercase; letter-spacing:0.05em;">Sistem Sağlık Skoru</div>
                    <div style="font-size:1.35rem; font-weight:800; color:{_health_color};">%{health_pct} <span style="font-size:0.78rem; font-weight:600; color:#CFCAC0;">({healthy_cnt}/{total_comp} bileşen sağlıklı)</span></div>
                </div>
                <div style="height:28px; width:1px; background:rgba(188, 228, 229,0.22);"></div>
                <div>
                    <div style="font-size:0.72rem; color:#9B968D; text-transform:uppercase; letter-spacing:0.05em;">SLA Başarı Oranı</div>
                    <div style="font-size:1.15rem; font-weight:700; color:#D68C45;">%{sla_success_pct:.1f}</div>
                </div>
                <div style="height:28px; width:1px; background:rgba(188, 228, 229,0.22);"></div>
                <div>
                    <div style="font-size:0.72rem; color:#9B968D; text-transform:uppercase; letter-spacing:0.05em;">DPO Flywheel Havuzu</div>
                    <div style="font-size:1.15rem; font-weight:700; color:#B59392;">{kpis['curated_dpo_pairs']} Çift</div>
                </div>
            </div>
            <div>{_role_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6 Kurumsal KPI Kartı (1000 ms üstünü otomatik saniye 'sn' cinsinden okunaklı göster)
    def _fmt_lat(val_ms: float) -> str:
        v = float(val_ms or 0.0)
        return f"{v / 1000.0:.2f} sn" if v >= 1000.0 else f"{v:,.0f} ms"

    ok1, ok2, ok3, ok4, ok5, ok6 = st.columns(6)
    ok1.metric("Toplam Sorgu", f"{kpis['total_requests']}", delta=f"Hata: {kpis['error_requests']} (%{kpis['error_rate_pct']:.1f})", delta_color="inverse")
    ok2.metric("P95 Yanıt Süresi", _fmt_lat(kpis["p95_latency_ms"]), delta=f"P50: {_fmt_lat(kpis['p50_latency_ms'])}", delta_color="off")
    ok3.metric("Ortalama TTFT", _fmt_lat(kpis["avg_ttft_ms"]), delta="İlk Token Hızı", delta_color="off")
    ok4.metric("Önbellek (Cache)", f"%{kpis['cache_hit_rate_pct']:.1f}", delta="0 ms isabet", delta_color="off")
    ok5.metric("Guard Doğrulama", f"%{kpis['guard_pass_rate_pct']:.1f}", delta=f"{kpis['guard_checked']} denetim", delta_color="off")
    ok6.metric("Memnuniyet", f"%{kpis['satisfaction_rate_pct']:.1f}", delta=f"{kpis['feedback_positive']} Olumlu / {kpis['feedback_negative']} Olumsuz", delta_color="off")

    tab_perf, tab_traces, tab_health, tab_dpo = st.tabs([
        "Performans & SLA",
        "Canlı Trace Gezgini",
        "Altyapı & Sağlık Matrisi",
        f"DPO Flywheel Stüdyosu ({kpis['curated_dpo_pairs']})",
    ])

    # --- TAB 1: PERFORMANS & SLA ANALİTİĞİ ---
    with tab_perf:
        ts_df = get_latency_timeseries(window_days=ops_window)
        render_clean_plotly_chart(create_llmops_latency_chart(ts_df), allow_zoom=False, key="llmops_lat_chart")

        g1, g2, g3 = st.columns([1.0, 1.15, 1.15])
        with g1:
            render_clean_plotly_chart(
                create_provider_donut_chart(kpis.get("by_provider") or {}),
                allow_zoom=False,
                key="llmops_prov_donut",
            )
        with g2:
            render_clean_plotly_chart(
                create_top_tickers_bar_chart(kpis.get("top_tickers") or []),
                allow_zoom=False,
                key="llmops_top_tickers",
            )
        with g3:
            sla_buckets = get_latency_sla_buckets(window_days=ops_window)
            render_clean_plotly_chart(
                create_sla_buckets_chart(sla_buckets),
                allow_zoom=False,
                key="llmops_sla_buckets",
            )

        st.markdown("##### Sağlayıcı Bazlı Performans & Maliyet Kıyaslaması")
        prov_df = get_provider_performance_breakdown(window_days=ops_window)
        if not prov_df.empty:
            st.dataframe(prov_df, use_container_width=True, hide_index=True)
        else:
            st.info("Henüz sağlayıcı performans verisi oluşmadı. AI Analist Terminali'nde birkaç soru sorduktan sonra canlı kıyaslama burada görünecek.")

    # --- TAB 2: CANLI TRACE GEZGİNİ (LANGSMITH TARZI) ---
    with tab_traces:
        tf1, tf2, tf3, tf4 = st.columns([1.2, 1.1, 1.2, 1.0])
        with tf1:
            prov_opts = ["Tümü"] + sorted(list((kpis.get("by_provider") or {}).keys()))
            tr_prov = st.selectbox("Sağlayıcı", prov_opts, key="tr_filter_prov")
        with tf2:
            tr_status = st.selectbox("Durum", ["Tümü", "ok", "error"], key="tr_filter_stat")
        with tf3:
            tr_ticker = st.text_input("Hisse Filtresi", placeholder="ör. ASELS, THYAO", key="tr_filter_tkr")
        with tf4:
            tr_limit = st.selectbox("Kayıt Limiti", [25, 50, 100, 250], index=1, key="tr_filter_lim")

        traces_df = get_recent_traces(
            limit=tr_limit,
            window_days=ops_window,
            provider_filter=tr_prov,
            status_filter=tr_status,
            ticker_filter=tr_ticker,
        )
        if not traces_df.empty:
            st.dataframe(traces_df, use_container_width=True, hide_index=True, height=390)
            st.download_button(
                "⬇ Trace Günlüğünü İndir (.csv)",
                data=traces_df.to_csv(index=False).encode("utf-8"),
                file_name=f"bist_llmops_traces_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                key="btn_dl_traces_csv",
            )
        else:
            st.info("Seçilen filtreyle eşleşen canlı trace kaydı bulunamadı.")

    # --- TAB 3: ALTYAPI & SİSTEM SAĞLIĞI MATRİSİ ---
    with tab_health:
        st.markdown("##### Gerçek Zamanlı Bileşen & Devre Kesici Durumu")
        hc1, hc2 = st.columns(2)
        for idx_h, h_row in enumerate(health_rows):
            status_txt = str(h_row.get("Durum", ""))
            if _is_ops_healthy(status_txt):
                border_c, pill_bg, pill_c = "rgba(127, 166, 101,0.30)", "rgba(127, 166, 101,0.14)", "#A3C586"
            elif _is_ops_warning(status_txt):
                border_c, pill_bg, pill_c = "rgba(212, 155, 75,0.32)", "rgba(212, 155, 75,0.14)", "#E0B36B"
            else:
                border_c, pill_bg, pill_c = "rgba(200, 90, 74,0.35)", "rgba(200, 90, 74,0.15)", "#E08679"

            card_html = (
                f"<div style='padding:12px 14px; margin-bottom:10px; border-radius:10px; "
                f"background:rgba(26, 34, 25,0.72); border:1px solid {border_c};'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:5px;'>"
                f"<span style='font-weight:700; font-size:0.86rem; color:#F2EFE9;'>{html_lib.escape(str(h_row['Bileşen']))}</span>"
                f"<span style='background:{pill_bg}; color:{pill_c}; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700; white-space:nowrap;'>{html_lib.escape(status_txt)}</span>"
                f"</div>"
                f"<div style='font-size:0.76rem; color:#9B968D;'>{html_lib.escape(str(h_row['Detay']))}</div>"
                f"</div>"
            )
            with (hc1 if idx_h % 2 == 0 else hc2):
                st.markdown(card_html, unsafe_allow_html=True)

        st.divider()
        st.markdown("##### Yönetici Operasyon Araçları")
        adm_c1, adm_c2, adm_c3 = st.columns(3)
        with adm_c1:
            if st.button(
                "Modal 404 Devre Kesiciyi Sıfırla",
                use_container_width=True,
                disabled=not _ops_is_admin,
                help="Modal.com'u tekrar deploy ettikten sonra 404 devre kesici soğuma süresini anında sıfırlar.",
                key="ops_reset_modal_breaker",
            ):
                from src.llm_provider import LLMProviderHub
                ep_reset = LLMProviderHub.resolve_mg_llm_endpoint()
                LLMProviderHub.mark_modal_endpoint_online(ep_reset)
                st.toast("Modal 404 devre kesicisi sıfırlandı!")
                st.rerun()
        with adm_c2:
            if st.button(
                "Dış API Devre Kesicilerini Sıfırla",
                use_container_width=True,
                disabled=not _ops_is_admin,
                help="Yahoo Finance, TEFAS, KAP ve TCMB devre kesicilerini sağlıklı duruma getirir.",
                key="ops_reset_api_breakers",
            ):
                from src.network import KAP_API_BREAKER, MARKET_DATA_BREAKER, TCMB_API_BREAKER, TEFAS_API_BREAKER
                for _brk in (MARKET_DATA_BREAKER, TEFAS_API_BREAKER, KAP_API_BREAKER, TCMB_API_BREAKER):
                    _brk.record_success()
                st.toast("Tüm API devre kesicileri sıfırlandı!")
                st.rerun()
        with adm_c3:
            if st.button(
                "24s Hisse Önbelleğini Temizle",
                use_container_width=True,
                disabled=not _ops_is_admin,
                help="24 saatlik hisse bazlı niteliksel özet önbelleğini sıfırlar.",
                key="ops_clear_qual_cache",
            ):
                from src.rag.qualitative_cache import clear_qualitative_cache
                n_del = clear_qualitative_cache()
                st.toast(f"{n_del} önbellek kaydı temizlendi!")
                st.rerun()
        if not _ops_is_admin:
            st.caption("ℹ Devre kesici sıfırlama düğmeleri güvenlik gereği yalnızca **Admin** oturumunda aktiftir (sol alttan giriş yapabilirsiniz).")

    # --- TAB 4: DPO DATA FLYWHEEL STÜDYOSU (MG LLM v2) ---
    with tab_dpo:
        jsonl_str, curated_cnt = export_curated_dpo_jsonl()
        target_pairs = 50
        prog_val = min(1.0, curated_cnt / float(target_pairs))

        dpo_top1, dpo_top2 = st.columns([2.3, 1.0])
        with dpo_top1:
            st.markdown(
                f"""
                <div style="padding:12px 15px; border-radius:10px; background:rgba(181, 147, 146,0.16);
                            border:1px solid rgba(181, 147, 146,0.32); margin-bottom:8px;">
                    <div style="font-weight:700; font-size:0.90rem; color:#F2EFE9; margin-bottom:3px;">
                        MG LLM v2 Kapalı Döngü DPO Havuzu — {curated_cnt} / {target_pairs} Hedef Çift
                    </div>
                    <div style="font-size:0.76rem; color:#D4B5B4;">
                        Tüm dışa aktarımlar e-posta, telefon ve API anahtarlarını otomatik maskeler (PII-Safe) ve doğrudan Unsloth <code>DPOTrainer</code> ile uyumludur.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(prog_val)
        with dpo_top2:
            st.download_button(
                label=f"⬇ Unsloth DPO JSONL İndir ({curated_cnt})",
                data=jsonl_str or "",
                file_name=f"mg_llm_v2_dpo_flywheel_{datetime.now().strftime('%Y%m%d')}.jsonl",
                mime="application/jsonl",
                disabled=(curated_cnt == 0),
                type="primary",
                use_container_width=True,
                key="ops_dl_dpo_jsonl",
            )
            st.caption("`scripts/build_mg_llm_v2_dataset.py` ile otomatik birleştirilir.")

        dpo_sub1, dpo_sub2, dpo_sub3 = st.tabs([
            "İnceleme Kuyruğu",
            "Manuel Altın Çift Ekle",
            f"Kürasyon Arşivi ({curated_cnt})",
        ])

        DPO_CATS = ["live_flywheel", "tms29_math", "valuation_fix", "hallucination_fix", "style_upgrade", "tefas_fund"]

        with dpo_sub1:
            flagged = get_low_rated_or_flagged_traces(limit=15)
            if flagged:
                for item in flagged:
                    status_tag = "Kürasyon Yapıldı" if item["already_curated"] else "İnceleme Bekliyor"
                    with st.expander(f"{status_tag} | {item['provider']} | {item['question'][:75]}...", expanded=not item["already_curated"]):
                        st.caption(f"Trace: `{item['trace_id']}` · Tarih: {item['timestamp_utc'][:19]} · Yorum: {item['comment'] or '-'}")
                        diff_l, diff_r = st.columns(2)
                        with diff_l:
                            st.markdown("**Reddedilen Yanıt (`rejected`):**")
                            st.text_area("Rejected", value=item["answer"], height=130, disabled=True, key=f"rej_{item['id']}", label_visibility="collapsed")
                        with diff_r:
                            st.markdown("**Altın Doğru Yanıt (`chosen`):**")
                            chosen_val = st.text_area(
                                "Chosen",
                                placeholder="Doğru KAP rakamları ve TMS 29 uyumlu kurumsal analist yanıtını yazın...",
                                height=130,
                                key=f"chs_{item['id']}",
                                label_visibility="collapsed",
                            )
                        sv1, sv2 = st.columns([1.2, 1.0])
                        with sv1:
                            sel_cat = st.selectbox("Hata Kategorisi", DPO_CATS, key=f"cat_{item['id']}", label_visibility="collapsed")
                        with sv2:
                            if st.button("DPO Çifti Olarak Kaydet", key=f"save_dpo_{item['id']}", type="primary", use_container_width=True):
                                if save_curated_dpo_pair(
                                    trace_id=item["trace_id"],
                                    prompt=item["question"],
                                    chosen=chosen_val,
                                    rejected=item["answer"],
                                    category=sel_cat,
                                ):
                                    st.toast("DPO çifti PII-maskeli olarak kaydedildi!")
                                    st.rerun()
                                else:
                                    st.warning("Lütfen geçerli bir altın yanıt yazın.")
            else:
                st.success("Henüz geri bildirimi yok — tüm canlı yanıtlar temiz görünüyor!")

        with dpo_sub2:
            with st.form("manual_dpo_pair_form", clear_on_submit=True):
                m_cat = st.selectbox("Eğitim Kategorisi", DPO_CATS, key="man_dpo_cat")
                m_prompt = st.text_area("Yatırımcı Sorusu (`prompt`)", placeholder="ör. ASELS hissesinin TMS 29 reel ROE ve F/K değerlemesini yorumla", height=75)
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_chosen = st.text_area("Altın İdeal Yanıt (`chosen`)", placeholder="Doğrulanmış KAP rakamları, TMS 29 reel getiri matematiği ve net pozisyon kararı içeren ideal yanıt...", height=140)
                with mc2:
                    m_rejected = st.text_area("Hatalı / İstenmeyen Yanıt (`rejected`)", placeholder="Halüsinasyonlu sayı, bayat çarpan veya TMS 29 çifte sayımı içeren reddedilecek örnek...", height=140)
                if st.form_submit_button("Manuel DPO Çiftini Havuza Ekle", type="primary", use_container_width=True):
                    if save_curated_dpo_pair(
                        trace_id=f"manual_{_uuid_ops.uuid4().hex[:10]}",
                        prompt=m_prompt,
                        chosen=m_chosen,
                        rejected=m_rejected,
                        category=m_cat,
                    ):
                        st.toast("Manuel altın DPO çifti kaydedildi!")
                        st.rerun()
                    else:
                        st.warning("Lütfen prompt, chosen ve rejected alanlarının tamamını doldurun.")

        with dpo_sub3:
            saved_pairs = list_curated_dpo_pairs(limit=30)
            if saved_pairs:
                for sp in saved_pairs:
                    with st.expander(f"#{sp['id']} · [{sp['category']}] · {sp['prompt'][:70]}", expanded=False):
                        st.caption(f"Trace: `{sp['trace_id']}` · Kayıt: {str(sp['timestamp_utc'])[:19]}")
                        arc1, arc2 = st.columns(2)
                        with arc1:
                            st.markdown("**Chosen (Altın)**")
                            st.info(sp["chosen"])
                        with arc2:
                            st.markdown("**Rejected**")
                            st.error(sp["rejected"])
                        if _ops_is_admin:
                            if st.button("Bu Çifti Sil", key=f"del_dpo_{sp['id']}"):
                                delete_curated_dpo_pair(sp["id"])
                                st.toast("DPO çifti silindi.")
                                st.rerun()
            else:
                st.info("Henüz kaydedilmiş DPO çifti yok. İnceleme kuyruğundan veya 'Manuel Altın Çift Ekle' sekmesinden ilk çiftinizi oluşturabilirsiniz.")
