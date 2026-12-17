"""Makroekonomik 'What-If' Şok & Bilanço Stres Testi Simülatörü Görünümü (`src/views/macro_view.py`)."""

from __future__ import annotations

import html as html_lib
from typing import Callable, Optional

import pandas as pd
import streamlit as st

from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.domain.macro.simulator import (
    MACRO_REGIME_PRESETS,
    create_whatif_before_after_chart,
    create_whatif_waterfall_chart,
    simulate_macro_shock,
    simulate_sector_leaderboard_under_shock,
)


def render_macro_whatif_view(
    *,
    active_ticker: Optional[str],
    render_chart_fn: Callable,
) -> None:
    """USD/TRY, TCMB faiz ve Brent şoklarının şirket bilançosuna etkisini simüle eder."""
    st.markdown("### BIST Makroekonomik 'What-If' Şok & Bilanço Stres Testi Simülatörü")
    st.caption(
        "USD/TRY döviz kuru, TCMB politika faizi ve Brent petrol şoklarında şirketlerin Satış Hasılatı, "
        "FAVÖK, Net Dönem Kârı, DuPont ROE ve Altman Z-Skorunun nasıl değiştiğini anlık simüle edin."
    )

    all_bist_sim = sorted(list(BIST_100_COMPANIES.keys()))
    global_tk = st.session_state.get("global_selected_ticker")
    sim_default_tk = (
        global_tk
        if (global_tk in all_bist_sim)
        else (active_ticker if (active_ticker and active_ticker != "BIST" and active_ticker in all_bist_sim) else "THYAO")
    )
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
        st.session_state.global_selected_ticker = sim_ticker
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
        clean_th = html_lib.escape(sim_res["think_reasoning"].replace("<think>", "").replace("</think>", "").strip())
        st.markdown(
            f"<div style='font-size:0.84rem; color:#BCE4E5; background:rgba(26, 34, 25, 0.8); padding:12px 14px; "
            f"border-radius:8px; border-left:3px solid #D68C45; font-family:monospace; white-space:pre-wrap; line-height:1.6;'>{clean_th}</div>",
            unsafe_allow_html=True,
        )

    ch_col1, ch_col2 = st.columns([1.15, 1.0])
    with ch_col1:
        fig_wf = create_whatif_waterfall_chart(sim_res)
        render_chart_fn(fig_wf, allow_zoom=False)
    with ch_col2:
        fig_ba = create_whatif_before_after_chart(sim_res)
        render_chart_fn(fig_ba, allow_zoom=False)

    st.markdown(
        f"<div style='background:#161C15; border-left:4px solid {sim_res['badge_color']}; padding:14px 18px; border-radius:8px; margin-top:8px; margin-bottom:18px;'>"
        f"<div style='font-size:0.98rem; font-weight:700; color:#F2EFE9; margin-bottom:6px;'>{html_lib.escape(str(sim_res['resilience_badge']))} — Stratejik Bilanço Değerlendirmesi</div>"
        f"<p style='font-size:0.86rem; color:#CFCAC0; line-height:1.55; margin-bottom:8px;'>{html_lib.escape(str(sim_res['verdict']))}</p>"
        f"<div style='font-size:0.80rem; color:#9B968D; display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; background:#111611; padding:10px 12px; border-radius:6px;'>"
        f"<div><b>Kur Geçişkenliği:</b> {html_lib.escape(str(sim_res['scenarios']['usd_try']['driver']))}</div>"
        f"<div><b>Faiz Hassasiyeti:</b> {html_lib.escape(str(sim_res['scenarios']['interest_rate']['driver']))}</div>"
        f"<div><b>Emtia / Enerji:</b> {html_lib.escape(str(sim_res['scenarios']['brent_oil']['driver']))}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("##### Aynı Makro Şok Altında BIST Öncü Hisseler Dayanıklılık Ligi")
    st.caption(
        f"Seçili senaryoda (USD/TRY: {wf_fx:+.0f}%, Faiz: {wf_rate:+d} bps, Brent: {wf_oil:+.0f}%) "
        "en pozitif ayrışan ve en çok baskılanan BIST hisseleri."
    )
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
