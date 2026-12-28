"""Yan Yana Hisse Düellosu (2'li / 3'lü Rakip Analiz Masası & MG LLM Özeti) (`src/ui/views/comparison_view.py`)."""

from __future__ import annotations

import html as html_lib
import json
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.core.config import REPORTS_DIR
from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.domain.equity.comparison import (
    PEER_RIVAL_PRESETS,
    PEER_TRIPLE_PRESETS,
    build_head_to_head_scoreboard,
    build_peer_duel_llm_prompt,
    create_comparison_radar_chart,
    create_dupont_comparison_bar_chart,
    create_multi_relative_performance_chart,
    extract_company_peer_snapshot,
    generate_peer_comparison_summary,
)
from src.domain.financials.multi_period_xray import get_standard_comparison_warning
from src.services.api.schemas import FundamentalReport
from src.ui.page_guide import render_page_header_with_guide
from src.ui.theme import get_active_palette

_NONE_OPTION = "Yok (2'li Düello)"


def render_peer_comparison_view(
    *,
    active_ticker: Optional[str],
    load_report_generator_fn: Callable,
    get_cached_market_data_fn: Callable,
    resolve_multiples_fn: Callable,
    render_chart_fn: Callable,
    llm_summarize_fn: Optional[Callable[[str], str]] = None,
) -> None:
    """2 veya 3 BIST 100 şirketini Head-to-Head, 5D radar, 6A getiri, DuPont ve MG LLM özetiyle kıyaslar."""
    render_page_header_with_guide(
        "peer_comparison",
        "Yan Yana Hisse Düellosu & Rakip Analiz Masası",
        "2 veya 3 BIST 100 şirketinin 100 bazlı göreli getirisini, canlı F/K–PD/DD değerlemesini, "
        "TMS 29 Reel ROE / BDDK kârlılığını ve MG LLM v3.1 objektif karşılaştırma özetini tek ekranda inceleyin.",
    )

    all_tickers = sorted(list(BIST_100_COMPANIES.keys()))
    if "compare_ticker_a" not in st.session_state or st.session_state.compare_ticker_a not in all_tickers:
        comp_a_def = active_ticker if (active_ticker and active_ticker in all_tickers) else "THYAO"
        st.session_state.compare_ticker_a = comp_a_def
    if "compare_ticker_b" not in st.session_state or st.session_state.compare_ticker_b not in all_tickers:
        st.session_state.compare_ticker_b = "PGSUS" if st.session_state.compare_ticker_a != "PGSUS" else "ASELS"
    if "compare_ticker_c" not in st.session_state or (
        st.session_state.compare_ticker_c != _NONE_OPTION
        and st.session_state.compare_ticker_c not in all_tickers
    ):
        st.session_state.compare_ticker_c = _NONE_OPTION

    def _apply_peer_preset(sym_a: str, sym_b: str, sym_c: str = _NONE_OPTION) -> None:
        st.session_state.compare_ticker_a = sym_a
        st.session_state.compare_ticker_b = sym_b
        st.session_state.compare_ticker_c = sym_c
        st.session_state.pop("peer_duel_llm_summary", None)

    def _swap_peers() -> None:
        a_cur = st.session_state.compare_ticker_a
        b_cur = st.session_state.compare_ticker_b
        st.session_state.compare_ticker_a = b_cur
        st.session_state.compare_ticker_b = a_cur

    # 2'li hızlı sektör presetleri
    preset_cols = st.columns(len(PEER_RIVAL_PRESETS))
    for p_col, (p_label, p_a, p_b) in zip(preset_cols, PEER_RIVAL_PRESETS):
        is_active_pair = (
            st.session_state.compare_ticker_a == p_a
            and st.session_state.compare_ticker_b == p_b
            and st.session_state.compare_ticker_c == _NONE_OPTION
        )
        p_col.button(
            f"{p_a} vs {p_b}",
            key=f"peer_preset_{p_a}_{p_b}",
            help=f"{p_label} Sektör Kıyaslaması",
            use_container_width=True,
            type="primary" if is_active_pair else "secondary",
            on_click=_apply_peer_preset,
            args=(p_a, p_b, _NONE_OPTION),
        )

    # 3'lü hızlı sektör presetleri
    triple_cols = st.columns(len(PEER_TRIPLE_PRESETS))
    for t_col, (t_label, t_a, t_b, t_c) in zip(triple_cols, PEER_TRIPLE_PRESETS):
        is_active_triple = (
            st.session_state.compare_ticker_a == t_a
            and st.session_state.compare_ticker_b == t_b
            and st.session_state.compare_ticker_c == t_c
        )
        t_col.button(
            f"{t_label}: {t_a} · {t_b} · {t_c}",
            key=f"peer_triple_{t_a}_{t_b}_{t_c}",
            help=f"3'lü {t_label} Düellosu",
            use_container_width=True,
            type="primary" if is_active_triple else "secondary",
            on_click=_apply_peer_preset,
            args=(t_a, t_b, t_c),
        )

    col_c1, col_sw, col_c2, col_c3 = st.columns([2.0, 0.45, 2.0, 2.0])
    with col_c1:
        ticker_a = st.selectbox(
            "1. Şirket",
            options=all_tickers,
            format_func=lambda x: f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="compare_ticker_a",
        )
    with col_sw:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        st.button("⇄", key="btn_swap_peers", help="İlk iki şirketin yerini değiştir", use_container_width=True, on_click=_swap_peers)
    with col_c2:
        ticker_b = st.selectbox(
            "2. Şirket",
            options=all_tickers,
            format_func=lambda x: f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="compare_ticker_b",
        )
    with col_c3:
        ticker_c_raw = st.selectbox(
            "3. Şirket (Opsiyonel)",
            options=[_NONE_OPTION] + all_tickers,
            format_func=lambda x: x if x == _NONE_OPTION else f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
            key="compare_ticker_c",
        )
    ticker_c: Optional[str] = (
        None
        if (ticker_c_raw == _NONE_OPTION or ticker_c_raw in (ticker_a, ticker_b))
        else ticker_c_raw
    )

    def _load_report_fast(sym: str) -> Optional[FundamentalReport]:
        rf_p = REPORTS_DIR / f"{sym}_latest.json"
        if rf_p.exists():
            try:
                return FundamentalReport(**json.loads(rf_p.read_text(encoding="utf-8")))
            except Exception:
                pass
        return load_report_generator_fn().generate_report(sym)

    rep_a, rep_b, rep_c = None, None, None
    df_a, m_a, df_b, m_b, df_c, m_c = None, {}, None, {}, None, {}
    duel_title = f"{ticker_a} vs {ticker_b}" + (f" vs {ticker_c}" if ticker_c else "")
    with st.spinner(f"{duel_title} canlı piyasa ve KAP verileri hazırlanıyor..."):
        try:
            rep_a = _load_report_fast(ticker_a)
            rep_b = _load_report_fast(ticker_b)
            df_a, m_a = get_cached_market_data_fn(ticker_a, period="6mo")
            df_b, m_b = get_cached_market_data_fn(ticker_b, period="6mo")
            if ticker_c:
                rep_c = _load_report_fast(ticker_c)
                df_c, m_c = get_cached_market_data_fn(ticker_c, period="6mo")
        except Exception as e:
            st.error(f"Rapor yüklenirken hata: {e}")

    if not (rep_a and rep_b):
        return

    # Muhasebe standardı karışıklığı uyarısı (TMS 29 vs BDDK)
    warn_pairs = [(ticker_a, ticker_b)]
    if ticker_c:
        warn_pairs.extend([(ticker_a, ticker_c), (ticker_b, ticker_c)])
    shown_warns = set()
    for w1, w2 in warn_pairs:
        std_warn = get_standard_comparison_warning(w1, w2)
        if std_warn and std_warn not in shown_warns:
            st.warning(std_warn)
            shown_warns.add(std_warn)

    fb_pe_a, fb_pb_a = resolve_multiples_fn(rep_a.ticker, rep_a)
    fb_pe_b, fb_pb_b = resolve_multiples_fn(rep_b.ticker, rep_b)
    snap_a = extract_company_peer_snapshot(ticker_a, rep_a, m_a, fb_pe_a, fb_pb_a)
    snap_b = extract_company_peer_snapshot(ticker_b, rep_b, m_b, fb_pe_b, fb_pb_b)
    snap_c: Optional[Dict[str, Any]] = None
    if ticker_c and rep_c:
        fb_pe_c, fb_pb_c = resolve_multiples_fn(rep_c.ticker, rep_c)
        snap_c = extract_company_peer_snapshot(ticker_c, rep_c, m_c, fb_pe_c, fb_pb_c)

    comp_summary = generate_peer_comparison_summary(rep_a, rep_b)
    series_list = [(ticker_a, df_a), (ticker_b, df_b)]
    if ticker_c and snap_c is not None:
        series_list.append((ticker_c, df_c))
    fig_rel, ret_map = create_multi_relative_performance_chart(series_list)
    ret_6m_a = ret_map.get(ticker_a)
    ret_6m_b = ret_map.get(ticker_b)
    ret_6m_c = ret_map.get(ticker_c) if ticker_c else None

    h2h = build_head_to_head_scoreboard(
        snap_a,
        snap_b,
        ret_6m_a=ret_6m_a,
        ret_6m_b=ret_6m_b,
        snap_c=snap_c,
        ret_6m_c=ret_6m_c,
    )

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

    _pal = get_active_palette()
    _c_a = _pal["series"][0]
    _c_b = _pal["series"][1]
    _c_c = _pal["series"][2]

    def _peer_hero_card(s: Dict[str, Any], accent: str, extra_score: str) -> str:
        return (
            f"<div style='background:linear-gradient(145deg, var(--wada-surface) 0%, var(--wada-elevated) 100%); border:1px solid var(--wada-border-strong); "
            f"border-top:3px solid {accent}; border-radius:12px; padding:14px 16px; min-width:0;'>"
            "<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;'>"
            f"<span style='font-size:1.2rem; font-weight:800; color:{accent};'>{html_lib.escape(s['ticker'])}</span>"
            f"<span style='font-size:0.70rem; font-weight:700; color:var(--wada-text); background:var(--wada-bg); border:1px solid {accent}; "
            f"padding:2px 8px; border-radius:999px; white-space:nowrap; flex-shrink:0;'>{html_lib.escape(s['accounting_standard'])} · {html_lib.escape(s['latest_period'])}</span>"
            "</div>"
            f"<div style='font-size:0.82rem; color:var(--wada-text-sec); margin-bottom:9px;'>{html_lib.escape(s['company_name'])} · <span style='color:var(--wada-text-muted);'>{html_lib.escape(s['sector'])}</span></div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.84rem; color:var(--wada-text); font-weight:700; margin-bottom:4px;'>"
            f"<span>{_fmt_px(s)}</span>"
            f"<span style='white-space:nowrap;'>{html_lib.escape(s['market_cap_str'])}</span>"
            "</div>"
            "<div style='display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:0.76rem; color:var(--wada-text-muted);'>"
            f"<span>{_fmt_mult(s)}</span>"
            f"<span style='white-space:nowrap;'>{extra_score}</span>"
            "</div>"
            "</div>"
        )

    winner_txt = (
        f"ÖNE ÇIKAN: {h2h['overall_winner']}"
        if h2h["overall_winner"] != "Berabere"
        else "DENGELİ DÜELLO"
    )
    win_color = (
        _c_a
        if h2h["overall_winner"] == ticker_a
        else (_c_b if h2h["overall_winner"] == ticker_b else (_c_c if ticker_c and h2h["overall_winner"] == ticker_c else _pal["accent_tertiary"]))
    )

    score_line = (
        f"<span style='color:{_c_a};'>{h2h['wins_a']}</span>"
        "<span style='color:var(--wada-text-muted); font-size:1.05rem; margin:0 5px;'>–</span>"
        f"<span style='color:{_c_b};'>{h2h['wins_b']}</span>"
    )
    if snap_c is not None:
        score_line += (
            "<span style='color:var(--wada-text-muted); font-size:1.05rem; margin:0 5px;'>–</span>"
            f"<span style='color:{_c_c};'>{h2h['wins_c']}</span>"
        )

    card_a_html = _peer_hero_card(
        snap_a, _c_a, f"ROE: <b style='color:{_c_a};'>%{snap_a['roe_pct']:.1f}</b>"
    )
    card_b_html = _peer_hero_card(
        snap_b, _c_b, f"ROE: <b style='color:{_c_b};'>%{snap_b['roe_pct']:.1f}</b>"
    )
    score_box_html = (
        "<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-radius:12px; padding:12px 10px; "
        "display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; min-width:0;'>"
        "<div style='font-size:0.68rem; color:var(--wada-text-muted); letter-spacing:0.08em; text-transform:uppercase; margin-bottom:4px;'>10 KRİTER DÜELLO</div>"
        f"<div style='font-size:1.55rem; font-weight:800; color:var(--wada-text); letter-spacing:0.03em; margin-bottom:6px;'>{score_line}</div>"
        f"<span style='font-size:0.70rem; font-weight:700; color:{win_color}; background:var(--wada-elevated); border:1px solid {win_color}; "
        f"padding:3px 10px; border-radius:999px; white-space:nowrap;'>{html_lib.escape(winner_txt)}</span>"
        "</div>"
    )

    if snap_c is not None:
        card_c_html = _peer_hero_card(
            snap_c, _c_c, f"ROE: <b style='color:{_c_c};'>%{snap_c['roe_pct']:.1f}</b>"
        )
        hero_html = (
            "<div style='display:grid; grid-template-columns:1fr 1fr 1fr 0.72fr; gap:12px; align-items:stretch; margin:10px 0 16px 0;'>"
            + card_a_html + card_b_html + card_c_html + score_box_html
            + "</div>"
        )
    else:
        hero_html = (
            "<div style='display:grid; grid-template-columns:1.35fr 0.7fr 1.35fr; gap:14px; align-items:stretch; margin:10px 0 16px 0;'>"
            + card_a_html + score_box_html + card_b_html
            + "</div>"
        )
    st.markdown(hero_html, unsafe_allow_html=True)

    # --- MG LLM v3.1 TEK TUŞLA OBJEKTİF KARŞILAŞTIRMA ÖZETİ ---
    active_snapshots: List[Dict[str, Any]] = [snap_a, snap_b] + ([snap_c] if snap_c is not None else [])
    duel_key = "_".join(s["ticker"] for s in active_snapshots)
    if llm_summarize_fn is not None:
        llm_col_l, llm_col_r = st.columns([3.2, 1.4])
        with llm_col_l:
            st.markdown(
                "<div style='font-size:0.84rem; color:var(--wada-text-sec); padding-top:6px;'>"
                "<b style='color:var(--wada-accent-hi);'>MG LLM v3.1 Objektif Düello Özeti</b> · "
                "Tüm doğrulanmış F/K, PD/DD, TMS 29 Reel ROE, Altman Z ve 6A getiri verilerini tek tıkla kurumsal özet haline getirir."
                "</div>",
                unsafe_allow_html=True,
            )
        with llm_col_r:
            run_duel_llm = st.button(
                "MG LLM ile Düello Özeti Üret",
                key=f"btn_peer_llm_{duel_key}",
                type="primary",
                use_container_width=True,
                help="Aktif LLM (MG LLM v3.1 / Gemini) ile seçili şirketlerin objektif karşılaştırmasını üretir",
            )
        if run_duel_llm:
            duel_prompt = build_peer_duel_llm_prompt(active_snapshots, ret_map, h2h)
            with st.spinner(f"MG LLM {duel_title} verilerini kıyaslıyor..."):
                try:
                    llm_out = llm_summarize_fn(duel_prompt)
                    st.session_state["peer_duel_llm_summary"] = {
                        "key": duel_key,
                        "text": (llm_out or "").strip(),
                    }
                except Exception as exc:
                    st.error(f"MG LLM düello özeti üretilemedi: {exc}")

        saved_duel = st.session_state.get("peer_duel_llm_summary")
        if isinstance(saved_duel, dict) and saved_duel.get("key") == duel_key and saved_duel.get("text"):
            st.markdown(
                f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-left:4px solid var(--wada-pos); "
                f"border-radius:10px; padding:16px 18px; margin:6px 0 14px 0;'>"
                f"<div style='font-size:0.74rem; color:var(--wada-pos); font-weight:700; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px;'>"
                f"MG LLM Objektif Karşılaştırma Özeti ({html_lib.escape(duel_title)})</div>"
                f"{saved_duel['text']}</div>",
                unsafe_allow_html=True,
            )

    cmp_t1, cmp_t2, cmp_t3 = st.tabs([
        "5D Sağlık Radarı & 6A Göreli Getiri",
        "DuPont Kârlılık & Resmi KAP Bilanço",
        "Head-to-Head Karar Matrisi & Risk/Katalizör",
    ])

    with cmp_t1:
        g_left, g_right = st.columns([1.0, 1.15])
        with g_left:
            fig_comp = create_comparison_radar_chart(rep_a, rep_b, report3=rep_c)
            render_chart_fn(fig_comp, allow_zoom=False, key=f"cmp_radar_{duel_key}")
        with g_right:
            render_chart_fn(fig_rel, allow_zoom=False, key=f"cmp_rel_{duel_key}")

        extra_score_txt = (
            f"<b>{html_lib.escape(ticker_a)}</b> <b>{h2h['wins_a']}</b>, "
            f"<b>{html_lib.escape(ticker_b)}</b> <b>{h2h['wins_b']}</b>"
            + (f", <b>{html_lib.escape(ticker_c)}</b> <b>{h2h['wins_c']}</b>" if ticker_c else "")
        )
        st.markdown(
            f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-left:4px solid var(--wada-accent); border-radius:9px; padding:12px 16px; margin-top:6px;'>"
            f"<div style='font-size:0.78rem; color:var(--wada-accent-hi); font-weight:700; text-transform:uppercase; letter-spacing:0.04em; margin-bottom:4px;'>Analitik Mukayese Sentezi</div>"
            f"<div style='font-size:0.88rem; color:var(--wada-text); line-height:1.55;'>{html_lib.escape(comp_summary['verdict_text'].replace('**', ''))}"
            f"&nbsp;·&nbsp; 10 kriterlik kantitatif kıyaslamada {extra_score_txt} kategoride öne çıkmaktadır.</div></div>",
            unsafe_allow_html=True,
        )

    with cmp_t2:
        fig_dup_cmp = create_dupont_comparison_bar_chart(
            snap_a, snap_b, ticker_a, ticker_b, snap_c=snap_c, ticker_c=ticker_c
        )
        render_chart_fn(fig_dup_cmp, allow_zoom=False, key=f"cmp_dup_{duel_key}")

        def _kap_card_html(s: Dict[str, Any], accent: str) -> str:
            rev_s = f"{s['revenue_mlr']:.1f} Mlr TL" if isinstance(s.get("revenue_mlr"), (int, float)) else "—"
            ni_s = f"{s['net_income_mlr']:.1f} Mlr TL" if isinstance(s.get("net_income_mlr"), (int, float)) else "—"
            eq_s = f"{s['equity_mlr']:.1f} Mlr TL" if isinstance(s.get("equity_mlr"), (int, float)) else "—"
            nd_s = f"{s['net_debt_to_ebitda']:.2f}x" if isinstance(s.get("net_debt_to_ebitda"), (int, float)) else "—"
            cr_s = f"{s['current_ratio']:.2f}x" if isinstance(s.get("current_ratio"), (int, float)) else "—"
            return (
                f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-left:3px solid {accent}; "
                f"border-radius:10px; padding:14px 16px;'>"
                f"<div style='font-weight:700; color:{accent}; font-size:0.94rem; margin-bottom:10px;'>"
                f"{html_lib.escape(s['ticker'])} — Resmi KAP ({html_lib.escape(s['latest_period'])} · {html_lib.escape(s['accounting_standard'])})</div>"
                f"<div style='display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.82rem; color:var(--wada-text-sec);'>"
                f"<div>Hasılat: <b style='color:var(--wada-text);'>{rev_s}</b></div>"
                f"<div>Net Kâr: <b style='color:var(--wada-text);'>{ni_s}</b></div>"
                f"<div>Özkaynak: <b style='color:var(--wada-text);'>{eq_s}</b></div>"
                f"<div>Net Borç / FAVÖK: <b style='color:var(--wada-text);'>{nd_s}</b></div>"
                f"<div>Cari Oran: <b style='color:var(--wada-text);'>{cr_s}</b></div>"
                f"<div>Aktif Devir / Kaldıraç: <b style='color:var(--wada-text);'>{s['asset_turnover']:.2f}x / {s['equity_multiplier']:.2f}x</b></div>"
                f"</div></div>"
            )

        if snap_c is not None:
            kb1, kb2, kb3 = st.columns(3)
            kb1.markdown(_kap_card_html(snap_a, _c_a), unsafe_allow_html=True)
            kb2.markdown(_kap_card_html(snap_b, _c_b), unsafe_allow_html=True)
            kb3.markdown(_kap_card_html(snap_c, _c_c), unsafe_allow_html=True)
        else:
            kb1, kb2 = st.columns(2)
            kb1.markdown(_kap_card_html(snap_a, _c_a), unsafe_allow_html=True)
            kb2.markdown(_kap_card_html(snap_b, _c_b), unsafe_allow_html=True)

    with cmp_t3:
        h2h_df = pd.DataFrame(h2h["rows"])
        st.dataframe(h2h_df, use_container_width=True, hide_index=True)

        def _cat_risk_card(sym: str, rep: FundamentalReport, accent: str) -> str:
            cats = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(c)}</li>" for c in (rep.catalysts or ["Operasyonel verimlilik"])[:3])
            risks = "".join(f"<li style='margin:4px 0;'>{html_lib.escape(r)}</li>" for r in (rep.risk_factors or ["Makroekonomik dalgalanma"])[:3])
            return (
                f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border-strong); border-top:2.5px solid {accent}; border-radius:10px; padding:14px 16px;'>"
                f"<div style='font-weight:700; color:{accent}; font-size:0.92rem; margin-bottom:8px;'>{html_lib.escape(sym)} — Katalizörler & Riskler</div>"
                f"<div style='font-size:0.76rem; color:var(--wada-pos); font-weight:700; text-transform:uppercase;'>Büyüme Katalizörleri</div>"
                f"<ul style='margin:4px 0 10px 16px; padding:0; font-size:0.82rem; color:var(--wada-text-sec);'>{cats}</ul>"
                f"<div style='font-size:0.76rem; color:var(--wada-neg); font-weight:700; text-transform:uppercase;'>İzlenecek Riskler</div>"
                f"<ul style='margin:4px 0 0 16px; padding:0; font-size:0.82rem; color:var(--wada-text-sec);'>{risks}</ul></div>"
            )

        if rep_c is not None and ticker_c:
            cr_a, cr_b, cr_c = st.columns(3)
            cr_a.markdown(_cat_risk_card(ticker_a, rep_a, _c_a), unsafe_allow_html=True)
            cr_b.markdown(_cat_risk_card(ticker_b, rep_b, _c_b), unsafe_allow_html=True)
            cr_c.markdown(_cat_risk_card(ticker_c, rep_c, _c_c), unsafe_allow_html=True)
        else:
            cr_a, cr_b = st.columns(2)
            cr_a.markdown(_cat_risk_card(ticker_a, rep_a, _c_a), unsafe_allow_html=True)
            cr_b.markdown(_cat_risk_card(ticker_b, rep_b, _c_b), unsafe_allow_html=True)

        st.download_button(
            f"Kıyaslama Matrisini İndir ({duel_key}.csv)",
            data=h2h_df.to_csv(index=False).encode("utf-8"),
            file_name=f"BIST_Kiyaslama_{duel_key}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="btn_dl_peer_csv",
        )
