"""Çift Şirket Kıyaslama (Head-to-Head Rakip Analiz Masası) Görünümü (`src/views/comparison_view.py`)."""

from __future__ import annotations

import html as html_lib
import json
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import pandas as pd
import streamlit as st

from src.domain.equity.comparison import (
    PEER_RIVAL_PRESETS,
    build_head_to_head_scoreboard,
    create_comparison_radar_chart,
    create_dupont_comparison_bar_chart,
    create_relative_performance_chart,
    extract_company_peer_snapshot,
    generate_peer_comparison_summary,
)
from src.core.config import REPORTS_DIR
from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.domain.financials.multi_period_xray import get_standard_comparison_warning
from src.services.api.schemas import FundamentalReport


def render_peer_comparison_view(
    *,
    active_ticker: Optional[str],
    load_report_generator_fn: Callable,
    get_cached_market_data_fn: Callable,
    resolve_multiples_fn: Callable,
    render_chart_fn: Callable,
) -> None:
    """İki BIST 100 şirketini Head-to-Head, 5D radar, 6A getiri ve DuPont açısından kıyaslar."""
    st.markdown("### Rakip Kıyaslama & Head-to-Head Analiz Masası")
    st.caption(
        "İki BIST 100 şirketinin canlı piyasa performansını, anlık F/K–PD/DD değerlemesini, "
        "2026 KAP bilanço röntgenini ve 5D finansal sağlık profilini yan yana yarıştırın."
    )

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
        return load_report_generator_fn().generate_report(sym)

    rep_a, rep_b = None, None
    df_a, m_a, df_b, m_b = None, {}, None, {}
    with st.spinner(f"{ticker_a} vs {ticker_b} canlı piyasa ve KAP verileri hazırlanıyor..."):
        try:
            rep_a = _load_report_fast(ticker_a)
            rep_b = _load_report_fast(ticker_b)
            df_a, m_a = get_cached_market_data_fn(ticker_a, period="6mo")
            df_b, m_b = get_cached_market_data_fn(ticker_b, period="6mo")
        except Exception as e:
            st.error(f"Rapor yüklenirken hata: {e}")

    if not (rep_a and rep_b):
        return

    std_warn = get_standard_comparison_warning(ticker_a, ticker_b)
    if std_warn:
        st.warning(std_warn)

    fb_pe_a, fb_pb_a = resolve_multiples_fn(rep_a.ticker, rep_a)
    fb_pe_b, fb_pb_b = resolve_multiples_fn(rep_b.ticker, rep_b)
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
            render_chart_fn(fig_comp, allow_zoom=False, key=f"cmp_radar_{ticker_a}_{ticker_b}")
        with g_right:
            render_chart_fn(fig_rel, allow_zoom=False, key=f"cmp_rel_{ticker_a}_{ticker_b}")

        st.markdown(
            f"<div style='background:#1A2219; border:1px solid #2D392A; border-left:4px solid #BB7125; border-radius:9px; padding:12px 16px; margin-top:6px;'>"
            f"<div style='font-size:0.78rem; color:#D68C45; font-weight:700; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;'>Analitik Mukayese Sentezi</div>"
            f"<div style='font-size:0.88rem; color:#E5E0D7; line-height:1.55;'>{html_lib.escape(comp_summary['verdict_text'].replace('**', ''))}"
            f"&nbsp;·&nbsp; 10 kriterlik kantitatif kıyaslamada <b>{html_lib.escape(ticker_a)}</b> <b>{h2h['wins_a']}</b>, "
            f"<b>{html_lib.escape(ticker_b)}</b> <b>{h2h['wins_b']}</b> kategoride öne çıkmaktadır.</div></div>",
            unsafe_allow_html=True,
        )

    with cmp_t2:
        fig_dup_cmp = create_dupont_comparison_bar_chart(snap_a, snap_b, ticker_a, ticker_b)
        render_chart_fn(fig_dup_cmp, allow_zoom=False, key=f"cmp_dup_{ticker_a}_{ticker_b}")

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
                f"<div style='background:#182017; border:1px solid rgba(187,113,37,0.38); border-radius:10px; padding:14px 16px;'>"
                f"<div style='font-weight:700; color:#D68C45; font-size:0.92rem; margin-bottom:8px;'>{html_lib.escape(ticker_a)} — Katalizörler & Riskler</div>"
                f"<div style='font-size:0.76rem; color:#A3C586; font-weight:700; text-transform:uppercase;'>Büyüme Katalizörleri</div>"
                f"<ul style='margin:4px 0 10px 16px; padding:0; font-size:0.82rem; color:#CFCAC0;'>{cats_a}</ul>"
                f"<div style='font-size:0.76rem; color:#E08679; font-weight:700; text-transform:uppercase;'>İzlenecek Riskler</div>"
                f"<ul style='margin:4px 0 0 16px; padding:0; font-size:0.82rem; color:#CFCAC0;'>{risks_a}</ul></div>",
                unsafe_allow_html=True,
            )
        with cr_b:
            cats_b = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(c)}</li>" for c in (rep_b.catalysts or ["Operasyonel verimlilik"])[:3])
            risks_b = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(r)}</li>" for r in (rep_b.risk_factors or ["Makroekonomik dalgalanma"])[:3])
            st.markdown(
                f"<div style='background:#182017; border:1px solid rgba(188,228,229,0.34); border-radius:10px; padding:14px 16px;'>"
                f"<div style='font-weight:700; color:#BCE4E5; font-size:0.92rem; margin-bottom:8px;'>{html_lib.escape(ticker_b)} — Katalizörler & Riskler</div>"
                f"<div style='font-size:0.76rem; color:#A3C586; font-weight:700; text-transform:uppercase;'>Büyüme Katalizörleri</div>"
                f"<ul style='margin:4px 0 10px 16px; padding:0; font-size:0.82rem; color:#CFCAC0;'>{cats_b}</ul>"
                f"<div style='font-size:0.76rem; color:#E08679; font-weight:700; text-transform:uppercase;'>İzlenecek Riskler</div>"
                f"<ul style='margin:4px 0 0 16px; padding:0; font-size:0.82rem; color:#CFCAC0;'>{risks_b}</ul></div>",
                unsafe_allow_html=True,
            )

        st.download_button(
            f"Kıyaslama Matrisini İndir ({ticker_a}_vs_{ticker_b}.csv)",
            data=h2h_df.to_csv(index=False).encode("utf-8"),
            file_name=f"BIST_Kiyaslama_{ticker_a}_vs_{ticker_b}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="btn_dl_peer_csv",
        )
