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
from src.core.config import (
    ADVANCED_LLM_MODEL,
    FORECASTER_BASE_URL,
    REPORTS_DIR,
    get_company_for_ticker,
)
import plotly.graph_objects as go
import importlib

# Streamlit Cloud canlı hot-reload:
# - Normal menü tıklamalarında yalnızca `src/app.py` mtime'ına bakar (<0.02 ms, sıfır disk taraması).
# - `git pull` / deploy algılandığında (veya önceki deploy'dan sys.modules'da kalmış modül varsa)
#   import satırlarından ÖNCE `_reload_module_if_changed` ile değişen `src.*` modüllerini tazeler.
# - `src.core.network` gibi süreç-geneli singleton (Circuit Breaker) tutan modüller ve pytest oturumu
#   asla reload edilmez (nesne kimliği bölünmesini önler).
_HOT_RELOAD_MODULE_NAMES = (
    "src.ui.theme",
    "src.data_providers.market_data",
    "src.data_providers.kap_feed",
    "src.core.llm_provider",
    "src.ai.rag.guard",
    "src.ai.rag.fts_store",
    "src.ai.rag.reranker",
    "src.ai.rag.table_aligner",
    "src.ai.rag.bulletin_builder",
    "src.ai.rag.engine",
    "src.domain.financials.kap_xbrl_extractor",
    "src.domain.financials.multi_period_xray",
    "src.data_providers.macro_data",
    "src.domain.portfolio.risk_desk",
    "src.services.observability.ops_analytics",
    "src.services.observability.health_contract",
    "src.ai.rag.stream_utils",
    "src.ai.rag.qualitative_cache",
    "src.services.alerts.alert_engine",
    "src.services.alerts.telegram_notifier",
    "src.core.auth",
    "src.reporting.committee_pdf",
    "src.services.api.forecaster_bridge",
    "src.ui.charts",
    "src.domain.equity.comparison",
    "src.domain.portfolio.optimizer",
    "src.domain.equity.dupont",
    "src.domain.market.heatmap",
    "src.domain.market.screener",
    "src.services.api.report_generator",
    "src.reporting.executive_report",
    "src.reporting.chat_export",
    "src.ui.views.health_view",
    "src.ui.views.llmops_view",
    "src.ui.views.comparison_view",
    "src.ui.views.screener_view",
    "src.ui.views.macro_view",
    "src.ui.views.kap_feed_view",
    "src.domain.financials.trap_detector",
    "src.ui.page_guide",
    "src.ui.views.quick_decision_view",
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
from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.services.api.schemas import FundamentalReport
from src.data_providers.market_data import fetch_ticker_market_data, create_candlestick_chart
from src.reporting.committee_pdf import (
    generate_committee_html_bulletin,
    generate_committee_pdf_bytes,
    generate_one_page_research_pdf_bytes,
)
from src.services.api.forecaster_bridge import get_bidirectional_forecaster_signal
from src.core.auth import (
    authenticate_user,
    create_guest_session,
    migrate_guest_data_to_user,
    register_user,
)
from src.data_providers.kap_feed import get_recent_kap_disclosures
from src.domain.portfolio.optimizer import analyze_portfolio, create_sector_donut_chart, create_portfolio_radar_chart
from src.data_providers.macro_data import (
    get_live_macro_snapshot,
    compute_real_return_metrics,
    convert_ohlcv_to_usd,
)
from src.domain.portfolio.risk_desk import (
    PORTFOLIO_TEMPLATES,
    analyze_unified_portfolio,
    create_current_vs_optimal_weights_chart,
    create_efficient_frontier_chart,
    create_effective_exposure_chart,
    create_stress_test_bar_chart,
)
from src.core.storage import load_user_portfolio, save_user_portfolio
from src.services.alerts.alert_engine import (
    AlertRule,
    load_alert_rules,
    save_alert_rules,
    load_alert_state,
)
from src.services.alerts.telegram_notifier import (
    get_telegram_credentials,
    send_telegram_message,
    format_alert_telegram_html,
)
from src.domain.equity.dupont import calculate_dupont_model, calculate_altman_z_score, create_dupont_breakdown_chart
from src.domain.financials.multi_period_xray import (
    build_multi_period_xray,
    create_multi_period_profitability_chart,
    create_balance_sheet_leverage_chart,
)
from src.domain.market.heatmap import get_heatmap_dataset
from src.domain.market.screener import build_screener_universe
from src.domain.equity.earnings_surprise import analyze_earnings_surprise, create_growth_comparison_chart
from src.domain.equity.dividend import calculate_dividend_metrics, create_dividend_chart
from src.domain.macro.sensitivity import analyze_macro_sensitivity, create_sensitivity_tornado_chart
from src.core.storage import (
    load_watchlist,
    add_to_watchlist,
    remove_from_watchlist,
    load_saved_notes,
    add_saved_note,
    delete_saved_note,
    load_model_settings,
    save_model_settings,
)
from src.reporting.chat_export import (
    export_chat_history_markdown,
    export_chat_history_html,
    export_chat_history_pdf,
    resolve_export_ticker_scope,
)
from src.ui.charts import (
    build_dupont_tree_html,
    create_dupont_sankey_chart,
    create_fund_spider_chart,
    create_fund_comparison_charts,
    create_fund_net_yield_vs_macro_chart,
    detect_visualizable_fund_codes_from_text,
)
from src.ui.page_guide import render_page_header_with_guide
from src.domain.financials.trap_detector import detect_financial_traps_and_capex
from src.data_providers.fund_data import TEFAS_FUND_CATALOG, get_fund_categories, list_catalog_funds
from src.ai.agents.fund_agent import FundQuantAgent
from src.core.guardrails import validate_financial_output, validate_user_input
from src.services.observability.telemetry import (
    generate_trace_id,
    record_inference_event,
    record_user_feedback,
)

# --- CHATBOT LOGO VE AVATAR YAPILANDIRMASI ---
AVATAR_ORIGINAL_PATH = project_root / "assets" / "chatbot_avatar_source.jpg"
AVATAR_SQUARE_PATH = project_root / "assets" / "chatbot_avatar.png"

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
    initial_sidebar_state="auto"
)

# --- DEEP-LINKING (URL QUERY PARAMS DESTEĞİ - 1. ADIM) ---
query_params = st.query_params
if str(query_params.get("mode", "")).strip().lower() == "health":
    from src.ui.views.health_view import render_health_diagnostic_view

    render_health_diagnostic_view()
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

    /* Sohbet Mesajı Kutuları (Geniş Tam Ekran Okuma Alanı) */
    [data-testid="stChatMessage"] {
        background-color: #161C15 !important;
        border: 1px solid #263124 !important;
        border-radius: 14px !important;
        margin-bottom: 0.9rem !important;
        max-width: 100% !important;
        width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding: 16px 22px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.26) !important;
    }

    /* Karşılama Ekranı (Hero Empty State) */
    .claude-hero-wrapper {
        max-width: 1080px;
        margin: 1.8rem auto 1.2rem auto;
        text-align: center;
        padding: 24px 20px 12px 20px;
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

    /* Alt Composer (Mesaj Gönderme + Model Seçici) Tam Genişlik Hizalaması */
    [data-testid="stBottom"] > div {
        max-width: 100% !important;
        width: 100% !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }

    /* DPO Geri Bildirim Butonları: Faydalı (Yeşil) & Eksik (Kırmızı) */
    [class*="st-key-btn_fb_up_"] button {
        background: rgba(127, 166, 101, 0.16) !important;
        border: 1px solid #7FA665 !important;
        color: #A8D08D !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
    }
    [class*="st-key-btn_fb_up_"] button:hover:not(:disabled) {
        background: rgba(127, 166, 101, 0.28) !important;
        border-color: #9CC77E !important;
        color: #F2EFE9 !important;
    }
    [class*="st-key-btn_fb_down_"] button {
        background: rgba(217, 107, 82, 0.16) !important;
        border: 1px solid #D96B52 !important;
        color: #F29B87 !important;
        font-weight: 600 !important;
        border-radius: 10px !important;
    }
    [class*="st-key-btn_fb_down_"] button:hover:not(:disabled) {
        background: rgba(217, 107, 82, 0.28) !important;
        border-color: #E8826B !important;
        color: #F2EFE9 !important;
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
        color: #B8B4AC !important;
        border: 1px solid #20291E !important;
        border-radius: 9px !important;
        padding: 9px 14px !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        box-shadow: none !important;
        opacity: 1 !important;
        transition: all 0.18s ease-in-out !important;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p,
    [data-testid="stSidebar"] button[kind="secondary"] p {
        color: #B8B4AC !important;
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
    eng_p = project_root / "src" / "ai" / "rag" / "engine.py"
    grd_p = project_root / "src" / "ai" / "rag" / "guard.py"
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
    from src.ai.rag.engine import FinancialRAGEngine
    return FinancialRAGEngine(
        model_name=model_choice,
        provider=provider,
        base_url=base_url,
        api_key=api_key,
    )

@st.cache_resource(show_spinner=False)
def load_report_generator():
    from src.services.api.report_generator import FundamentalReportGenerator
    return FundamentalReportGenerator()


def _resolve_multiples_lazy(ticker: str, report: Optional[FundamentalReport] = None) -> tuple:
    """F/K ve PD/DD çarpanlarını ağır RAG/report_generator importu olmadan hafifçe çözer."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    pe = getattr(report.key_metrics, "pe_ratio", None) if report and report.key_metrics else None
    pb = getattr(report.key_metrics, "pb_ratio", None) if report and report.key_metrics else None
    if pe is not None and pb is not None:
        return round(float(pe), 2), round(float(pb), 2)
    from src.services.api.report_generator import resolve_valuation_multiples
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
    from src.core.llm_provider import LLMProviderHub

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


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_multi_period_xray(ticker: str) -> Dict[str, Any]:
    return build_multi_period_xray(ticker)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_earnings_surprise(ticker: str) -> Dict[str, Any]:
    return analyze_earnings_surprise(ticker)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_committee_exports(report_json: str, m_quick_json: str, fc_sig_json: str) -> tuple:
    rep = FundamentalReport.model_validate_json(report_json)
    m_quick = json.loads(m_quick_json) if m_quick_json else None
    fc_sig = json.loads(fc_sig_json) if fc_sig_json else None
    pdf_b = generate_committee_pdf_bytes(rep, market_data=m_quick, forecaster_signal=fc_sig)
    html_s = generate_committee_html_bulletin(rep, market_data=m_quick, forecaster_signal=fc_sig)
    return pdf_b, html_s


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_dividend_metrics(ticker: str) -> Dict[str, Any]:
    return calculate_dividend_metrics(ticker)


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
if not st.session_state.get("_lang_tr_injected"):
    try:
        import streamlit.components.v1 as _st_comp
        _st_comp.html("<script>try{window.parent.document.documentElement.lang='tr';}catch(e){}</script>", height=0)
        st.session_state["_lang_tr_injected"] = True
    except Exception:
        pass
with st.sidebar:
    sidebar_brand_icon = f'<img src="data:image/png;base64,{LOGO_B64}" alt="BIST Finansal Analist Asistanı Logosu" style="width: 38px; height: 38px; border-radius: 50%; object-fit: cover; border: 1.5px solid rgba(187, 113, 37, 0.45); box-shadow: 0 0 10px rgba(187, 113, 37, 0.2);">' if LOGO_B64 else '<span style="font-size: 1.5rem;"></span>'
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

    # 1. GRUPLANMIŞ KURUMSAL NAVİGASYON MENÜSÜ (4 Net Kategori · Bilişsel Yük Azaltılmış)
    MENU_GROUPS = [
        (
            "ARAŞTIRMA & ANALİZ",
            [
                "Hızlı Karar & Fırsat Özeti",
                "AI Analist Terminali",
                "Fiyat & Mum Grafiği",
                "Temel Analiz & Rapor Merkezi",
                "Çift Şirket Kıyaslama",
            ],
        ),
        (
            "PİYASA & TARAMA",
            [
                "Piyasa Haritası & Screener",
                "Canlı KAP Akışı & Radar",
                "Makro What-If Simülatörü",
            ],
        ),
        (
            "PORTFÖY & FONLAR",
            [
                "TEFAS Fon Terminali",
                "Portföy Risk Simülatörü",
            ],
        ),
        (
            "TAKİP & SİSTEM",
            [
                "İzleme Listesi & Not Defteri",
                "LLMOps & DPO Merkezi",
            ],
        ),
    ]
    MENU_OPTIONS = [item for _, grp_items in MENU_GROUPS for item in grp_items]
    if "active_module" not in st.session_state or st.session_state.active_module not in MENU_OPTIONS:
        st.session_state.active_module = "AI Analist Terminali"

    def _select_nav_module(target_mod: str) -> None:
        st.session_state.active_module = target_mod

    nav_idx = 0
    for grp_idx, (grp_title, grp_items) in enumerate(MENU_GROUPS):
        top_pad = "2px" if grp_idx == 0 else "10px"
        st.markdown(
            f"<div style='font-size:0.65rem; font-weight:700; color:#8A857C; letter-spacing:0.10em; "
            f"text-transform:uppercase; padding:{top_pad} 2px 3px 2px;'>{grp_title}</div>",
            unsafe_allow_html=True,
        )
        for nav_item in grp_items:
            is_current = (st.session_state.active_module == nav_item)
            st.button(
                nav_item,
                key=f"sidebar_nav_{nav_idx}",
                use_container_width=True,
                type="primary" if is_current else "secondary",
                on_click=_select_nav_module,
                args=(nav_item,),
            )
            nav_idx += 1

    active_module = st.session_state.active_module

    # 2. MODEL VE ÇIKARIM YÖNETİMİ (Anlık Menü Geçişi: Yalnızca AI Analist Terminali + MG LLM'de 60 sn önbellekli /health)
    from src.core.llm_provider import LLMProviderHub, MG_LLM_MODEL_ID
    if "_cached_model_cfg" not in st.session_state:
        st.session_state["_cached_model_cfg"] = load_model_settings()
    saved_model_cfg = st.session_state["_cached_model_cfg"]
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

    # Aktif Şirket / Global Hisse Senkronizasyonu (bir ekranda seçilen hisse diğer ekranlarda korunur)
    if "global_selected_ticker" not in st.session_state:
        st.session_state.global_selected_ticker = url_ticker if url_ticker else "THYAO"
    elif url_ticker and st.session_state.get("_applied_url_ticker") != url_ticker:
        st.session_state.global_selected_ticker = url_ticker
        st.session_state._applied_url_ticker = url_ticker
    active_ticker = st.session_state.global_selected_ticker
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
    main_header_icon = f'<img src="data:image/png;base64,{LOGO_B64}" alt="BIST Finansal Analist Asistanı Logosu" style="width: 44px; height: 44px; border-radius: 50%; object-fit: cover; vertical-align: middle; margin-right: 12px; border: 2px solid rgba(187, 113, 37, 0.45); box-shadow: 0 0 12px rgba(187, 113, 37, 0.25);">' if LOGO_B64 else '<span style="font-size: 2.1rem; margin-right: 8px;"></span>'
    st.markdown(f"""
    <div class="main-header" style="display: flex; align-items: center;">
        {main_header_icon}
        <div>
            <span>BIST <span class="brand-highlight">Finansal Analist</span> Terminali</span>
            <span class="version-tag">v4.0 Institutional</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- SAYFA VE MODÜL YÖNETİMİ ---
if active_module == "Hızlı Karar & Fırsat Özeti":
    from src.ui.views.quick_decision_view import render_quick_decision_view

    render_quick_decision_view(active_ticker=active_ticker)

elif active_module == "AI Analist Terminali":
    _, _ai_guide_col = st.columns([4.8, 1.0])
    with _ai_guide_col:
        from src.ui.page_guide import PAGE_GUIDES, advance_guide_step, _BULB_SVG
        _ai_steps = PAGE_GUIDES["ai_terminal"]
        _ai_tot = len(_ai_steps)
        _ai_k = "page_guide_idx_ai_terminal"
        if _ai_k not in st.session_state:
            st.session_state[_ai_k] = 0
        _ai_i = max(0, min(_ai_tot - 1, int(st.session_state[_ai_k])))
        with st.popover(f"İpucu ({_ai_i + 1}/{_ai_tot})", use_container_width=True):
            _st_t, _st_b = _ai_steps[_ai_i]
            st.markdown(
                f"<div style='min-width:280px;'><div style='display:flex;justify-content:space-between;margin-bottom:6px;'>"
                f"<span style='font-size:0.75rem;font-weight:700;color:#D68C45;'>{_BULB_SVG}Sayfa Rehberi</span>"
                f"<span style='font-size:0.74rem;color:#BCE4E5;font-weight:700;'>{_ai_i + 1} / {_ai_tot}</span></div>"
                f"<div style='font-size:0.90rem;font-weight:700;color:#F2EFE9;margin-bottom:5px;'>{html_lib.escape(_st_t)}</div>"
                f"<div style='font-size:0.82rem;color:#CFCAC0;line-height:1.5;'>{html_lib.escape(_st_b)}</div></div>",
                unsafe_allow_html=True,
            )
            _ap1, _ap2 = st.columns(2)
            _ap1.button("← Önceki", key="guide_prev_ai", disabled=(_ai_i <= 0), use_container_width=True, on_click=lambda: st.session_state.update({_ai_k: advance_guide_step(_ai_i, _ai_tot, -1)}))
            _ap2.button("Sonraki →", key="guide_next_ai", disabled=(_ai_i >= _ai_tot - 1), use_container_width=True, type="primary" if _ai_i < _ai_tot - 1 else "secondary", on_click=lambda: st.session_state.update({_ai_k: advance_guide_step(_ai_i, _ai_tot, 1)}))
    selected_quick_prompt = None
    is_empty_chat = (len(st.session_state.messages) == 0 and not st.session_state.get("pending_chat_prompt"))
    hero_slot = st.empty()

    # 1. CLAUDE & CHATGPT TARZI MERKEZİ KARŞILAMA EKRANI (HENÜZ MESAJ YOKKEN)
    if is_empty_chat:
      with hero_slot.container():
        hero_avatar_html = (
            f'<img src="data:image/png;base64,{LOGO_B64}" alt="BIST Finansal Analist Asistanı Logosu" class="claude-hero-logo">'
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
                st.session_state["pending_chat_prompt"] = None
                st.rerun()

    incoming_prompt = selected_quick_prompt if selected_quick_prompt else user_input

    # Yeni soru gönderildiği anda kalıcı pending kuyruğuna al, karşılama ekranını ANINDA sil ve temiz rerun ile yanıtı başlat
    if incoming_prompt:
        st.session_state["pending_chat_prompt"] = incoming_prompt
        st.session_state.messages.append({
            "role": "user",
            "content": incoming_prompt,
            "model_label": active_chat_model_label,
        })
        hero_slot.empty()
        st.rerun()

    prompt_to_process = st.session_state.get("pending_chat_prompt")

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
                # Asistan mesajı için sağa yaslı DPO Geri Bildirim butonları (yanıt üretilirken kilitli)
                if msg.get("role") == "assistant" and not prompt_to_process:
                    msg_trace_id = msg.get("trace_id") or f"hist-{m_idx}"
                    prev_user_q = (
                        st.session_state.messages[m_idx - 1]["content"]
                        if m_idx > 0 and st.session_state.messages[m_idx - 1].get("role") == "user"
                        else ""
                    )
                    _, fb_up_col, fb_down_col = st.columns([7.4, 1.3, 1.3])
                    voted_state = msg.get("feedback_vote")
                    with fb_up_col:
                        up_label = "Kaydedildi" if voted_state == 1 else "Faydalı"
                        if st.button(
                            up_label,
                            key=f"btn_fb_up_{m_idx}",
                            disabled=voted_state is not None,
                            use_container_width=True,
                            help="Yanıt faydalıydı (DPO eğitim havuzuna pozitif sinyal ekler)",
                        ):
                            record_user_feedback(
                                trace_id=msg_trace_id,
                                rating=1,
                                question=prev_user_q,
                                answer=msg["content"],
                                provider=msg.get("model_label", active_chat_model_label),
                                model=msg.get("model_label", active_chat_model_label),
                            )
                            msg["feedback_vote"] = 1
                            st.toast("Teşekkürler! Pozitif geri bildirim MLOps değerlendirme havuzuna kaydedildi.")
                            st.rerun()
                    with fb_down_col:
                        down_label = "Kaydedildi" if voted_state == -1 else "Eksik"
                        if st.button(
                            down_label,
                            key=f"btn_fb_down_{m_idx}",
                            disabled=voted_state is not None,
                            use_container_width=True,
                            help="Yanıtta eksiklik/hata var (DPO iyileştirme havuzuna kaydeder)",
                        ):
                            record_user_feedback(
                                trace_id=msg_trace_id,
                                rating=-1,
                                question=prev_user_q,
                                answer=msg["content"],
                                provider=msg.get("model_label", active_chat_model_label),
                                model=msg.get("model_label", active_chat_model_label),
                            )
                            msg["feedback_vote"] = -1
                            st.toast("Geri bildiriminiz model iyileştirme (DPO) kuyruğuna kaydedildi.")
                            st.rerun()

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
                st.session_state["pending_chat_prompt"] = None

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
    render_page_header_with_guide(
        "market_chart",
        "BIST Canlı Piyasa, Sektörel Z/Z'' & 3 Dönem Bilanço Analizi",
        "Gerçek zamanlı fiyatlar, tam boy SMA 200 trendi, KAP olay pinleri, DuPont çarpım ağacı, 4'lü bilanço tuzak radarı ve 3 dönem KAP röntgeni.",
    )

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
            key="chart_ticker_select",
        )
        st.session_state.global_selected_ticker = chart_ticker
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

        fb_pe, fb_pb = _resolve_multiples_lazy(chart_ticker)

        # --- 1-SAYFALIK KURUMSAL ARAŞTIRMA RAPORU (PDF) AKSİYON ŞERİDİ ---
        _comp_meta = BIST_100_COMPANIES.get(chart_ticker, {})
        _comp_name = _comp_meta.get("name", chart_ticker)
        _comp_sector = _comp_meta.get("sector", "BIST 100")
        _kap_ev_for_pdf = []
        try:
            _kap_ev_for_pdf = get_cached_kap_disclosures(ticker_filter=chart_ticker, limit=5) or []
        except Exception:
            _kap_ev_for_pdf = []
        _latest_llm_note = ""
        for _msg in reversed(st.session_state.get("messages", [])):
            if _msg.get("role") == "assistant" and chart_ticker in str(_msg.get("content", "")).upper():
                _latest_llm_note = str(_msg.get("content", "")).strip()
                break
        _rep_for_pdf = None
        _rf_pdf = REPORTS_DIR / f"{chart_ticker}_latest.json"
        if _rf_pdf.exists():
            try:
                _rep_for_pdf = FundamentalReport(**json.loads(_rf_pdf.read_text(encoding="utf-8")))
            except Exception:
                _rep_for_pdf = None
        _one_page_pdf_bytes = generate_one_page_research_pdf_bytes(
            ticker=chart_ticker,
            company_name=_comp_name,
            market_data=m_info,
            kap_events=_kap_ev_for_pdf,
            analyst_summary=_latest_llm_note or None,
            report=_rep_for_pdf,
            pe_override=fb_pe,
            pb_override=fb_pb,
        )

        bar_left, bar_right = st.columns([3.2, 1.35])
        with bar_left:
            st.markdown(
                f"""
                <div style="background:#161C15; border:1px solid #2D392A; border-left:4px solid #D68C45;
                    border-radius:10px; padding:10px 14px; display:flex; align-items:center; justify-content:space-between; gap:10px;">
                    <div>
                        <span style="font-size:1.05rem; font-weight:800; color:#F2EFE9;">{chart_ticker}</span>
                        <span style="font-size:0.86rem; color:#CFCAC0; margin-left:8px;">{_comp_name}</span>
                    </div>
                    <span style="font-size:0.74rem; font-weight:700; color:#D68C45; background:rgba(187,113,37,0.16);
                        border:1px solid rgba(187,113,37,0.45); padding:2px 10px; border-radius:999px; white-space:nowrap;">
                        {_comp_sector}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with bar_right:
            st.download_button(
                label=f"{chart_ticker} 1-Sayfa PDF Raporu",
                data=_one_page_pdf_bytes,
                file_name=f"MG_Equity_Research_{chart_ticker}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                key=f"btn_dl_one_page_research_pdf_{chart_ticker}",
                type="primary",
                use_container_width=True,
                help="Fiyat, F/K-PD/DD, 3 dönem KAP trendi, DuPont, Altman Z, son KAP bildirimleri ve MG LLM özeti — tek sayfa A4 PDF",
            )

        # C1 & M1: Tek doğruluk kaynağı F/K-PD/DD (Canlı Piyasa Değeri / KAP Master) ve USD/TL uyumlu kesilmesiz kartlar
        _usd_rate = float(macro_snap.get("usd_try") or 0.0)
        _is_usd_mode = (chart_currency == "USD ($)") and (_usd_rate > 0.0)
        _raw_px = float(m_info.get("current_price") or 0.0)
        _raw_mcap_tl = m_info.get("market_cap")

        if _is_usd_mode:
            _px_disp = f"${_raw_px / _usd_rate:.2f}"
            _delta_disp = f"{(ch_val / _usd_rate):+.2f} $ ({ch_pct:+.2f}%)"
            if isinstance(_raw_mcap_tl, (int, float)) and _raw_mcap_tl > 0:
                _mcap_usd_b = (float(_raw_mcap_tl) / _usd_rate) / 1e9
                _mcap_disp = f"${_mcap_usd_b:.2f} Mr" if _mcap_usd_b >= 1.0 else f"${_mcap_usd_b * 1000:.0f} Mn"
            else:
                _mcap_disp = "N/A"
        else:
            _px_disp = f"{_raw_px:.2f} TL"
            _delta_disp = delta_str
            if isinstance(_raw_mcap_tl, (int, float)) and _raw_mcap_tl > 0:
                _mcap_tl_b = float(_raw_mcap_tl) / 1e9
                _mcap_disp = f"{_mcap_tl_b / 1000:.2f} Trl TL" if _mcap_tl_b >= 1000.0 else f"{_mcap_tl_b:.1f} Mr TL"
            else:
                _mcap_disp = m_info.get("market_cap_str", "N/A")

        # Canlı Piyasa Değeri ÷ KAP Master TTM/Özkaynak (Çift Şirket Kıyaslama & MG LLM ile %100 aynı tek kaynak)
        _ssot_pe, _ssot_pb = None, None
        try:
            from src.domain.financials.kap_xbrl_extractor import load_master_financials as _lmf_ssot
            _m_ssot = (_lmf_ssot().get("companies") or {}).get(chart_ticker)
            if _m_ssot and isinstance(_raw_mcap_tl, (int, float)) and _raw_mcap_tl > 0:
                _mcap_m = float(_raw_mcap_tl) / 1e6
                _lp_k = _m_ssot.get("latest_period")
                _lp_d = (_m_ssot.get("periods") or {}).get(_lp_k, {}) if _lp_k else {}
                _lm_d = _lp_d.get("metrics_million_tl") or {}
                _ttm_ni = (_m_ssot.get("ttm") or {}).get("net_income_million_tl")
                if not (isinstance(_ttm_ni, (int, float)) and _ttm_ni > 0):
                    _r_ni = _lm_d.get("net_income")
                    if isinstance(_r_ni, (int, float)) and _r_ni > 0:
                        _ttm_ni = float(_r_ni) * float(_lp_d.get("annualize_factor") or 1.0)
                if isinstance(_ttm_ni, (int, float)) and _ttm_ni > 0:
                    _c_pe = _mcap_m / float(_ttm_ni)
                    if 0.5 <= _c_pe <= 250.0:
                        _ssot_pe = round(_c_pe, 2)
                _eq_m = _lm_d.get("equity") or _lm_d.get("equity_total")
                if isinstance(_eq_m, (int, float)) and _eq_m > 0:
                    _c_pb = _mcap_m / float(_eq_m)
                    if 0.1 <= _c_pb <= 50.0:
                        _ssot_pb = round(_c_pb, 2)
        except Exception:
            pass

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Son Kapanış Fiyatı" + (" ($)" if _is_usd_mode else ""), _px_disp, delta=_delta_disp)
        m_col2.metric("Piyasa Değeri" + (" ($)" if _is_usd_mode else ""), _mcap_disp, help="Şirketin güncel BIST piyasa değeri")

        _pe_final = _ssot_pe or m_info.get("pe_ratio") or fb_pe
        _pb_final = _ssot_pb or m_info.get("pb_ratio") or fb_pb
        pe_v = f"{float(_pe_final):.2f}x" if isinstance(_pe_final, (int, float)) else "N/A"
        pb_v = f"{float(_pb_final):.2f}x" if isinstance(_pb_final, (int, float)) else "N/A"
        m_col3.metric("F/K & PD/DD", f"{pe_v} / {pb_v}", help="Canlı piyasa değeri / Resmi KAP TTM & Özkaynak (Tek Doğruluk Kaynağı)")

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

        mkt_tab_chart, mkt_tab_dupont, mkt_tab_xray = st.tabs([
            "1. Fiyat & KAP Pinli Mum Grafiği",
            "2. DuPont Çarpım Ağacı, Sektörel Z/Z'' & Tuzak Radarı",
            "3. 3 Dönem KAP Röntgeni, Yatırım (CAPEX) & Temettü",
        ])

        with mkt_tab_chart:
            chart_comp_name = BIST_100_COMPANIES.get(chart_ticker, {}).get("name", chart_ticker)
            plot_df = df_hist
            plot_title_suffix = ""
            if chart_currency == "USD ($)":
                plot_df = convert_ohlcv_to_usd(df_hist, fallback_spot_usdtry=macro_snap["usd_try"])
                plot_title_suffix = " (USD Bazlı $)"
            show_kap_pins = st.toggle(
                "KAP Olay Pinlerini Göster (Üzerine gelince detay açılır)",
                value=True,
                key=f"toggle_kap_pins_{chart_ticker}",
            )
            chart_kap_events = None
            if show_kap_pins:
                try:
                    from src.data_providers.kap_feed import get_recent_kap_disclosures as _get_chart_kaps

                    chart_kap_events = _get_chart_kaps(ticker_filter=chart_ticker, limit=12) or []
                except Exception:
                    chart_kap_events = []
            fig_candle = create_candlestick_chart(
                plot_df,
                f"{chart_ticker}{plot_title_suffix}",
                chart_comp_name,
                kap_events=chart_kap_events,
            )
            render_clean_plotly_chart(fig_candle, allow_zoom=True)
    else:
        st.warning(f"{chart_ticker} için canlı fiyat verisi alınamadı veya piyasa kapalı. Lütfen daha sonra tekrar deneyiniz.")
        mkt_tab_chart, mkt_tab_dupont, mkt_tab_xray = st.tabs([
            "1. Fiyat & KAP Pinli Mum Grafiği",
            "2. DuPont Çarpım Ağacı, Sektörel Z/Z'' & Tuzak Radarı",
            "3. 3 Dönem KAP Röntgeni, Yatırım (CAPEX) & Temettü",
        ])

    with mkt_tab_dupont:
        dupont_res = calculate_dupont_model(chart_ticker, use_live_yfinance=False)
        altman_res = calculate_altman_z_score(chart_ticker, dupont_res)
        trap_res = detect_financial_traps_and_capex(
            chart_ticker,
            pe_ratio=m_info.get("pe_ratio") if df_hist is not None else None,
            pb_ratio=m_info.get("pb_ratio") if df_hist is not None else None,
            dupont_override=dupont_res,
        )

        # Kötü görünen eski Sankey yerine gerçek 2026 KAP verili Görsel DuPont Çarpım Ağacı
        st.markdown(build_dupont_tree_html(dupont_res, chart_ticker), unsafe_allow_html=True)

        col_dp1, col_dp2 = st.columns([1, 1])
        with col_dp1:
            z_mod_lbl = html_lib.escape(str(altman_res.get("model_variant") or "Altman Z-Skoru"))
            st.markdown(f"""
            <div style="background: #161C15; border: 1px solid #2D392A; border-radius: 10px; padding: 16px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;">
                    <span style="font-weight: 700; color: #F2EFE9; font-size: 0.94rem;">{z_mod_lbl}</span>
                    {altman_res['badge_html']}
                </div>
                <div style="font-size: 1.75rem; font-weight: 800; color: {altman_res['zone_color']}; margin: 6px 0;">
                    Skor = {altman_res['z_score']:.2f}
                </div>
                <p style="font-size: 0.82rem; color: #CFCAC0; margin-bottom: 12px; line-height: 1.5;">
                    {altman_res['interpretation']}
                </p>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 0.78rem; color: #9B968D; background: #111611; padding: 10px; border-radius: 8px;">
                    <div><b>X1 Likidite:</b> {altman_res['components']['Likidite (X1)']:.2f}</div>
                    <div><b>X2 Küm. Kâr:</b> {altman_res['components']['Kümülatif Kârlılık (X2)']:.2f}</div>
                    <div><b>X3 Faaliyet Get.:</b> {altman_res['components']['Faaliyet Getirisi (X3)']:.2f}</div>
                    <div><b>X4 Kaldıraç Gücü:</b> {altman_res['components']['Kaldıraç Gücü (X4)']:.2f}</div>
                    <div style="grid-column: span 2;"><b>X5 Varlık Verimi:</b> {altman_res['components']['Varlık Verimi (X5)']:.2f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_dp2:
            if trap_res["trap_count"] == 0:
                traps_html = (
                    "<div style='color:#7FA665; font-weight:700; font-size:0.86rem; margin-bottom:6px;'>"
                    "0 / 4 Tuzak — Temiz Bilanço Yapısı</div>"
                    "<div style='font-size:0.81rem; color:#CFCAC0;'>Değer tuzağı, borç şişirmesi, likidite sıkışması veya "
                    "TMS 29 faaliyet dışı parasal kâr tuzağı tespit edilmedi.</div>"
                )
                trap_border = "#7FA665"
            else:
                t_items = "".join(
                    f"<li style='margin:4px 0;'><b style='color:#E08679;'>{html_lib.escape(t['title'])}:</b> {html_lib.escape(t['detail'])}</li>"
                    for t in trap_res["traps"]
                )
                traps_html = (
                    f"<div style='color:#E08679; font-weight:700; font-size:0.86rem; margin-bottom:4px;'>"
                    f"{trap_res['trap_count']} Bilanço Uyarısı Tespit Edildi</div>"
                    f"<ul style='margin:4px 0 6px 16px; padding:0; font-size:0.80rem; color:#CFCAC0;'>{t_items}</ul>"
                )
                trap_border = "#C85A4A"

            capex_html = (
                f"<div style='margin-top:10px; padding:9px 11px; background:rgba(188,228,229,0.10); border-left:3px solid #BCE4E5; "
                f"border-radius:6px; font-size:0.80rem; color:#E5E0D7;'>{html_lib.escape(trap_res['capex_note'])}</div>"
                if trap_res["capex_expansion"] and trap_res["capex_note"]
                else ""
            )
            st.markdown(
                f"<div style='background:#161C15; border:1px solid #2D392A; border-top:3px solid {trap_border}; "
                f"border-radius:10px; padding:16px; margin-bottom:12px;'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>"
                f"<span style='font-weight:700; color:#F2EFE9; font-size:0.94rem;'>4'lü Bilanço Tuzak & Yatırım (CAPEX) Radarı</span>"
                f"<span style='font-size:0.76rem; font-weight:800; color:{trap_res['verdict_color']};'>Puan: {trap_res['decision_score']:.0f}/100</span>"
                f"</div>"
                f"{traps_html}"
                f"<div style='margin-top:8px; font-size:0.80rem; color:#9B968D;'><b>DuPont Kalite Teşhisi:</b> {html_lib.escape(dupont_res['quality_assessment'])}</div>"
                f"{capex_html}</div>",
                unsafe_allow_html=True,
            )

        fig_dupont = create_dupont_breakdown_chart(dupont_res, chart_ticker)
        render_clean_plotly_chart(fig_dupont, allow_zoom=False)

    with mkt_tab_xray:
        st.markdown(f"#### {chart_ticker} Çok Yıllı Resmi KAP Bilanço Röntgeni (2024–2026)")
        xray_data = get_cached_multi_period_xray(chart_ticker)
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
            ttm_note_txt = html_lib.escape(str(xray_data.get("ttm_status_note") or ""))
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
                    <div style="font-size:0.77rem; color:#BCE4E5; margin-top:6px;">
                        <b>TTM & Dönem Notu:</b> {ttm_note_txt}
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
                    label=f"{chart_ticker} 3 Dönemli KAP Tablosunu CSV İndir",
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

        # --- BİLANÇO & KÂR SÜRPRİZİ ANALİZÖRÜ (Doğru Ok Yönü: '-' veya '+' ile başlar) ---
        st.markdown("---")
        st.markdown(f"#### {chart_ticker} Bilanço & Kâr Sürprizi Analizörü (YoY Growth)")
        st.caption("Son dönem mali tablolarındaki net kâr ve hasılatın geçen yılın aynı dönemine göre büyüme hızı ve yatırım (CAPEX) etkisi.")

        surprise_data = get_cached_earnings_surprise(chart_ticker)

        if surprise_data.get("data_available", True):
            src_note = surprise_data.get("source")
            if src_note:
                st.caption(f"Kaynak: **{src_note}**")
            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            np_val_g = float(surprise_data["net_profit_growth_pct"])
            np_delta = f"{np_val_g:+.1f}% YoY"
            col_s1.metric("Yıllık Net Kâr Büyümesi", f"%{np_val_g:.1f}", delta=np_delta, help="Önceki yılın aynı dönemine göre Net Kâr değişimi")

            rev_val_g = float(surprise_data["revenue_growth_pct"])
            rev_delta = f"{rev_val_g:+.1f}% YoY"
            col_s2.metric("Yıllık Satış (Hasılat) Büyümesi", f"%{rev_val_g:.1f}", delta=rev_delta, help="Önceki yılın aynı dönemine göre Hasılat değişimi")

            col_s3.metric("FAVÖK Marj Trendi", surprise_data.get("margin_trend", "Dengeli"), help="Operasyonel kârlılık marjının genişleme/daralma yönü")
            col_s4.metric("Kâr Sürprizi Derecesi", surprise_data.get("surprise_category", "Nötr"), help="Bilanço kâr sürprizi kategorisi")

            col_chart_s, col_text_s = st.columns([1.2, 1])
            with col_chart_s:
                fig_surprise = create_growth_comparison_chart(surprise_data, chart_ticker)
                render_clean_plotly_chart(fig_surprise, allow_zoom=False)

            with col_text_s:
                capex_sub = ""
                _tr_sub = detect_financial_traps_and_capex(chart_ticker)
                if _tr_sub["capex_expansion"] and _tr_sub["capex_note"]:
                    capex_sub = f"<p style='font-size:0.81rem; color:#BCE4E5; margin-top:8px; margin-bottom:0;'><b>Yatırım & Özkaynak Notu:</b> {html_lib.escape(_tr_sub['capex_note'])}</p>"
                st.markdown(f"""
                <div style="background: #161C15; border-left: 4px solid {surprise_data['surprise_badge_color']}; padding: 14px 16px; border-radius: 8px; margin-top: 25px;">
                    <div style="font-size: 0.95rem; font-weight: 700; color: #F2EFE9; margin-bottom: 8px;">
                        {surprise_data['surprise_category']}
                    </div>
                    <p style="font-size: 0.85rem; color: #CFCAC0; line-height: 1.5; margin-bottom: 0;">
                        {surprise_data['analyst_takeaway']}
                    </p>
                    {capex_sub}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info(surprise_data.get("analyst_takeaway", f"{chart_ticker} için karşılaştırmalı yıllık gelir/kâr tablosu henüz bulunamadı."))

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


# --- 3. SEKME: ÇİFT / ÜÇLÜ ŞİRKET KIYASLAMA (YAN YANA HİSSE DÜELLOSU — SANZO WADA #268) ---
elif active_module == "Çift Şirket Kıyaslama":
    from src.ui.views.comparison_view import render_peer_comparison_view

    def _generate_peer_duel_summary(prompt_text: str) -> str:
        _duel_engine = load_rag_engine(
            model_choice=model_option,
            provider=provider_choice,
            base_url=custom_base_url or LLMProviderHub.resolve_mg_llm_endpoint(),
        )
        _out = ""
        for _ev in _duel_engine.ask_stream(prompt_text):
            if _ev.get("type") == "content":
                _out += str(_ev.get("content") or "")
        return _out.strip()

    render_peer_comparison_view(
        active_ticker=active_ticker,
        load_report_generator_fn=load_report_generator,
        get_cached_market_data_fn=get_cached_ticker_market_data,
        resolve_multiples_fn=_resolve_multiples_lazy,
        render_chart_fn=render_clean_plotly_chart,
        llm_summarize_fn=_generate_peer_duel_summary,
    )


# --- TEFAS YATIRIM FONLARI TERMİNALİ (AFA, AFT, AFV, GRT & TÜM TEFAS EVRENİ) ---
elif active_module == "TEFAS Fon Terminali":
    render_page_header_with_guide(
        "tefas_terminal",
        "TEFAS Yatırım Fonları Kurumsal Analiz & Kıyaslama Terminali",
        "42+ popüler fonun ve canlı TEFAS API üzerinden tüm fonların Stopaj Sonrası Gerçek Net Getirisi, PPF/TÜFE eşik kıyaslaması ve Sharpe verimliliği.",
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

                fig_net_macro = create_fund_net_yield_vs_macro_chart(valid_f)
                fig_growth, fig_dd, fig_corr = create_fund_comparison_charts(valid_f)

                fc1, fc2 = st.columns([1.05, 1.15])
                with fc1:
                    render_clean_plotly_chart(fig_net_macro, allow_zoom=False, key="tefas_net_macro_chart")
                with fc2:
                    render_clean_plotly_chart(fig_growth, allow_zoom=False, key="tefas_growth_chart")

                with st.expander("İleri Düzey Risk, 5D Radar & Korelasyon Grafikleri (Drawdown & Örtüşme Matrisi)", expanded=False):
                    fig_f_radar = create_fund_spider_chart(valid_f)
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
            min_sharpe = st.number_input("Min. Sharpe", value=-1.0, step=0.1, key="tefas_sc_sharpe")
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
        st.markdown("#### Fon Sepeti Makro 'What-If' Stres Testi & Stopaj Net Getiri Hesaplayıcı")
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
            sh_sp = st.slider("S&P 500 / NASDAQ Değişimi (%)", -35, 40, -10, key="tefas_sh_sp")
            sh_eu = st.slider("Avrupa Borsaları Değişimi (%)", -30, 35, -5, key="tefas_sh_eu")
            sh_gold = st.slider("Ons Altın Değişimi (%)", -25, 45, 15, key="tefas_sh_gold")
            sh_bist = st.slider("BIST-100 Değişimi (%)", -35, 50, 5, key="tefas_sh_bist")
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
    from src.ui.views.macro_view import render_macro_whatif_view

    render_macro_whatif_view(
        active_ticker=active_ticker,
        render_chart_fn=render_clean_plotly_chart,
        header_fn=lambda: render_page_header_with_guide(
            "macro_whatif",
            "BIST Makroekonomik 'What-If' Şok & Bilanço Stres Testi Simülatörü",
            "USD/TRY döviz kuru, TCMB politika faizi ve Brent petrol şoklarında şirketlerin Hasılat, FAVÖK, Net Kâr, ROE ve Dayanıklılık Skorunu anlık simüle edin.",
        ),
    )


# --- 4. SEKME: BİRLEŞİK PORTFÖY OPTİMİZASYON & RİSK MASASI (BIST + TEFAS) ---
elif active_module == "Portföy Risk Simülatörü":
    render_page_header_with_guide(
        "portfolio_risk",
        "Birleşik Portföy Optimizasyon & Risk Masası (BIST + TEFAS)",
        "1-tık hazır portföy şablonları, Mevcut vs Markowitz Optimal dağılım kıyaslaması, gerçek döviz/TL maruziyeti, VaR-CVaR ve stres testleri.",
    )

    ptab_unified, ptab_classic = st.tabs([
        "Birleşik BIST + TEFAS Risk & Optimizasyon Masası",
        "Klasik BIST Temel Sağlık & Kelly Simülatörü",
    ])

    with ptab_unified:
        if "unified_portfolio" not in st.session_state:
            st.session_state.unified_portfolio = load_user_portfolio()

        # 1-Tık Hazır Portföy Şablonları
        tpl_cols = st.columns(len(PORTFOLIO_TEMPLATES))
        for t_col, (tpl_name, tpl_items) in zip(tpl_cols, PORTFOLIO_TEMPLATES.items()):
            if t_col.button(f"Şablon: {tpl_name}", key=f"btn_tpl_{tpl_name}", use_container_width=True):
                st.session_state.unified_portfolio = [dict(x) for x in tpl_items]
                save_user_portfolio(st.session_state.unified_portfolio)
                st.rerun()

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
                    k1.metric("Yıllık Getiri / Sharpe", f"%{rk['annual_return_pct']:.1f}", delta=f"Sharpe: {rk['sharpe']:.2f}", delta_color="off")
                    k2.metric("Enflasyon Üstü Reel", f"%{rm_p['real_vs_cpi_pct']:+.1f}", delta=f"{rm_p['alpha_vs_ppf_pct']:+.1f}% PPF Alpha")
                    k3.metric("1G %95 VaR", f"%{rk['var_95_1d_pct']:.2f}", delta=f"-{rk['var_95_1d_tl']:,.0f} TL", delta_color="inverse")
                    k4.metric("1A %95 CVaR (Stres)", f"%{rk['cvar_95_1m_pct']:.1f}", delta=f"-{rk['cvar_95_1m_tl']:,.0f} TL", delta_color="inverse")
                    k5.metric("Max Drawdown", f"%{rk['max_drawdown_pct']:.1f}", delta=f"Vol: %{rk['annual_vol_pct']:.1f}", delta_color="off")

                    for w_msg in exp_info.get("overlap_warnings", []):
                        st.warning(w_msg)

                    uc1, uc2 = st.columns([1.15, 1.0])
                    with uc1:
                        render_clean_plotly_chart(create_current_vs_optimal_weights_chart(uni_res), allow_zoom=False, key="uni_weights_chart")
                    with uc2:
                        render_clean_plotly_chart(create_effective_exposure_chart(exp_info), allow_zoom=False, key="uni_exp_chart")

                    render_clean_plotly_chart(create_stress_test_bar_chart(rk), allow_zoom=False, key="uni_stress_chart")

                    with st.expander("Markowitz Etkin Sınır (Efficient Frontier) Nokta Bulutu Detayı", expanded=False):
                        render_clean_plotly_chart(create_efficient_frontier_chart(uni_res), allow_zoom=False, key="uni_ef_chart")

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

                    st.markdown("##### AI Portföy Doktoru (MG LLM Reçetesi)")
                    if st.button(
                        "AI Portföy Doktoru — Reçete Oluştur",
                        key="btn_ai_portfolio_doctor",
                        type="primary",
                        help="Portföyünüzdeki ağırlık, sektör yoğunlaşması, ROE, Altman Z ve PPF fırsat maliyetini aktif LLM ile yorumlar",
                    ):
                        with st.spinner("AI Portföy Doktoru portföyünüzü inceliyor..."):
                            try:
                                from src.data_providers.macro_data import get_live_macro_snapshot as _get_doc_macro

                                _doc_macro = _get_doc_macro()
                                _doc_lines = [
                                    f"Portföy Genel Sağlık Skoru: {comp_score:.1f}/100 | Sektör Sayısı: {sec_cnt} | Ağırlıklı Duygu: {res_port['weighted_sentiment']:+.2f}",
                                    f"Canlı Makro Referans: Yıllık TÜFE=%{_doc_macro.get('cpi_annual_pct', 30.6):.1f} | Risksiz PPF=%{_doc_macro.get('ppf_annual_pct', 46.1):.1f}",
                                    "Varlıklar:",
                                ]
                                for _h in res_port.get("holdings", res_port.get("holdings_breakdown", [])):
                                    _t = _h["ticker"]
                                    _w = _h.get("weight_pct", _h.get("current_weight", 0.0))
                                    _sc = _h.get("stock_avg_score", _h.get("fundamental_score", 0.0))
                                    _dup = calculate_dupont_model(_t) or {}
                                    _alt = calculate_altman_z_score(_t, _dup) or {}
                                    _doc_lines.append(
                                        f"- {_t} ({_h['sector']}): Ağırlık=%{_w:.1f} | Sağlık={_sc:.1f}/100 | "
                                        f"ROE=%{_dup.get('roe_pct', 0.0):.1f} | Altman Z={_alt.get('z_score', 0.0):.2f} ({_alt.get('zone', '-')}) | "
                                        f"Kelly Önerisi: {reb_map.get(_t, {}).get('action', 'KORU')}"
                                    )
                                _doc_prompt = (
                                    "Aşağıdaki doğrulanmış portföy özetine göre yatırımcıya 4 kısa başlıkta kurumsal Portföy Doktoru reçetesi yaz: "
                                    "(1) Genel Sağlık & PPF Fırsat Maliyeti, (2) Sektör Yoğunlaşması & Risk, "
                                    "(3) En Zayıf Halka (Bilanço/Altman Z), (4) Dengeleme Stratejisi (SPK YTD). "
                                    "Bağlamda olmayan hiçbir sayı uydurma.\n\n" + "\n".join(_doc_lines)
                                )
                                _doc_engine = load_rag_engine(
                                    model_choice=model_option,
                                    provider=provider_choice,
                                    base_url=custom_base_url or LLMProviderHub.resolve_mg_llm_endpoint(),
                                )
                                _doc_answer = ""
                                for _ev in _doc_engine.ask_stream(_doc_prompt):
                                    if _ev.get("type") == "content":
                                        _doc_answer += str(_ev.get("content") or "")
                                st.session_state["ai_portfolio_doctor_report"] = _doc_answer.strip()
                            except Exception as _doc_exc:
                                st.error(f"AI Portföy Doktoru yanıt üretemedi: {_doc_exc}")
                    if st.session_state.get("ai_portfolio_doctor_report"):
                        st.markdown(
                            f"""<div style="background:#161C15; border:1px solid #2D392A; border-left:4px solid #7FA665; border-radius:10px; padding:16px 18px; margin-top:8px;">
                            {st.session_state["ai_portfolio_doctor_report"]}
                            </div>""",
                            unsafe_allow_html=True,
                        )
            else:
                st.info("Portföy simülatörünü çalıştırmak için lütfen sol menüden en az bir hisse ekleyiniz.")


# --- 5. SEKME: PİYASA ISI HARİTASI & BIST SCREENER ---
elif active_module == "Piyasa Haritası & Screener":
    from src.ui.views.screener_view import render_market_heatmap_and_screener_view

    render_market_heatmap_and_screener_view(
        get_cached_heatmap_fn=get_cached_heatmap_dataset,
        get_cached_screener_fn=get_cached_screener_universe,
        render_chart_fn=render_clean_plotly_chart,
    )


# --- 6. SEKME: CANLI KAP BİLDİRİMLERİ ---
elif active_module == "Canlı KAP Akışı & Radar":
    from src.ui.views.kap_feed_view import render_kap_feed_view

    render_kap_feed_view(get_cached_kap_fn=get_cached_kap_disclosures)



elif active_module == "İzleme Listesi & Not Defteri":
    render_page_header_with_guide(
        "watchlist",
        "Kalıcı İzleme Listesi, Analist Not Defteri & 7/24 Telegram Alarm Merkezi",
        "Kişiselleştirilmiş hisse takip listeniz, araştırma notlarınız ve 7/24 çalışan akıllı Telegram KAP/Fiyat alarm kuralları.",
    )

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
                st.info("Kayıtlı not bulunmuyor. Yukarıdaki form ile yeni bir analiz notu ekleyebilirsiniz.")

    with wl_tab_alerts:
        tg_tok, tg_cid = get_telegram_credentials()
        from src.services.alerts.alert_engine import is_alert_cloud_sync_enabled
        from src.core.storage import (
            export_user_workspace_backup,
            import_user_workspace_backup,
            is_persistent_cloud_db_active,
        )

        tg_ready = bool(tg_tok and tg_cid)
        cloud_sync_on = is_alert_cloud_sync_enabled()
        tg_status_html = (
            "Bağlı (<code>TELEGRAM_BOT_TOKEN</code> &amp; <code>TELEGRAM_CHAT_ID</code> tanımlı)"
            if tg_ready
            else "Yapılandırma Bekliyor — GitHub Secrets / <code>.env</code> içine <code>TELEGRAM_BOT_TOKEN</code> ve <code>TELEGRAM_CHAT_ID</code> ekleyin"
        )
        sync_note_html = (
            "Ortak Bulut Senkronu: <b style='color:#A3C586;'>Upstash Redis Aktif</b> — buradan eklediğiniz kurallar 7/24 GitHub Actions botuna anında yansır."
            if cloud_sync_on
            else "Bulut Senkronu Kapalı (yerel disk): 7/24 GitHub Actions botuyla canlı senkron için <code>UPSTASH_REDIS_REST_URL</code> &amp; <code>UPSTASH_REDIS_REST_TOKEN</code> tanımlayın veya aşağıdan yedeği indirip saklayın."
        )
        tg_card_html = (
            "<div style='background:#182017; border:1px solid #2D392A; border-left:3px solid #D68C45; border-radius:10px; padding:12px 16px; margin-bottom:12px;'>"
            f"<div style='font-size:0.86rem; color:#F2EFE9;'><b>Telegram Bot Durumu:</b> {tg_status_html}</div>"
            "<div style='font-size:0.78rem; color:#9B968D; margin-top:4px;'>GitHub Actions (<code>.github/workflows/kap_price_alert_bot.yml</code>) BIST seans saatlerinde (Pzt–Cum 09:00–19:00 TR) her 30 dakikada bir ücretsiz ve 7/24 tarama yapar.</div>"
            f"<div style='font-size:0.76rem; color:#CFCAC0; margin-top:5px;'>{sync_note_html}</div>"
            "</div>"
        )
        st.markdown(tg_card_html, unsafe_allow_html=True)

        with st.expander("Çalışma Alanı Yedeği (Portföy · İzleme Listesi · Notlar · Alarmlar)", expanded=False):
            if not is_persistent_cloud_db_active():
                st.caption("Yerel SQLite modu aktif (bulut konteyneri yeniden başladığında yerel kayıtlar sıfırlanabilir; aşağıdaki JSON yedeği ile verilerinizi güvenle saklayabilirsiniz).")
            bk_c1, bk_c2 = st.columns([1.0, 1.3])
            _bk_uid = (_curr_user or {}).get("user_id")
            with bk_c1:
                st.download_button(
                    "Tüm Çalışma Alanını Yedekle (.json)",
                    data=export_user_workspace_backup(user_id=_bk_uid).encode("utf-8"),
                    file_name=f"bist_calisma_alani_yedek_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json",
                    use_container_width=True,
                    key="btn_dl_workspace_backup",
                )
            with bk_c2:
                up_bk = st.file_uploader("JSON Yedekten Geri Yükle", type=["json"], key="up_workspace_backup", label_visibility="collapsed")
                if up_bk is not None and st.button("Yedeği Geri Yükle", key="btn_restore_workspace_backup", use_container_width=True):
                    try:
                        res_imp = import_user_workspace_backup(up_bk.getvalue().decode("utf-8"), user_id=_bk_uid)
                        st.success(
                            f"Geri yüklendi: {res_imp['watchlist']} izleme · {res_imp['notes']} not · "
                            f"{res_imp['portfolio']} portföy · {res_imp['alert_rules']} alarm."
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Yedek okunamadı: {exc}")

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

            _tg_user = st.session_state.get("auth_user") or {}
            _tg_is_admin = (not _tg_user.get("is_guest", True)) and str(_tg_user.get("role", "")).lower() == "admin"
            if _tg_is_admin:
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
            else:
                st.caption("Telegram test bildirimi gönderimi güvenlik gereği yalnızca Admin oturumunda aktiftir.")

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

    render_page_header_with_guide(
        "fundamental_center",
        f"{active_ticker} Temel Analiz & Kurumsal Rapor Merkezi",
        "BIST 100 şirketlerinin yapılandırılmış temel araştırma modelleri, 5D finansal sağlık radarı ve 4 sayfalık Yatırım Komitesi PDF bülteni.",
    )
    active_ticker = st.selectbox(
        "Raporu Görüntülenecek Şirket",
        options=all_bist_tickers,
        index=def_rep_idx,
        format_func=lambda x: f"{x} - {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
        key="rep_center_active_ticker",
    )
    st.session_state.global_selected_ticker = active_ticker
    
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

                committee_pdf, committee_html = get_cached_committee_exports(
                    active_report_obj.model_dump_json(),
                    json.dumps(m_quick or {}, default=str, sort_keys=True),
                    json.dumps(fc_sig or {}, default=str, sort_keys=True),
                )
                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    st.download_button(
                        label=f"{active_ticker} Yatırım Komitesi PDF (.pdf)",
                        data=committee_pdf,
                        file_name=f"{active_ticker}_4Sayfa_Yatirim_Komitesi_Bulteni.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        help="Sayfa 1: Yönetici Özeti | Sayfa 2: 3 Dönemli KAP & DuPont | Sayfa 3: Makro Reel Getiri | Sayfa 4: Tez & Resmi KAP Kaynakları",
                    )
                with dl_c2:
                    st.download_button(
                        label=f"{active_ticker} A4 Yazdırılabilir Bülten (.html)",
                        data=committee_html,
                        file_name=f"{active_ticker}_4Sayfa_Yatirim_Komitesi_Bulteni.html",
                        mime="text/html",
                        use_container_width=True,
                        help="Tarayıcıdan yazdırılabilir 4 sayfalık A4 Yatırım Komitesi bülteni",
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
        from src.ai.tools.financial_tools import tool_get_multiyear_trend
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


# --- 9. SEKME: CANLI LLMOPS KONTROL MERKEZİ & DPO FLYWHEEL (PLAN 06 — MODÜLER VIEW) ---
elif active_module == "LLMOps & DPO Merkezi":
    from src.ui.views.llmops_view import render_llmops_dpo_view

    render_llmops_dpo_view(render_clean_plotly_chart)
