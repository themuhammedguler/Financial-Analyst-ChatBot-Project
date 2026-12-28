"""Makroekonomik 'What-If' Şok & Bilanço Stres Testi Simülatörü Görünümü (`src/ui/views/macro_view.py`)."""

from __future__ import annotations

import html as html_lib
from typing import Any, Callable, Dict, Optional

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
    header_fn: Optional[Callable] = None,
) -> None:
    """USD/TRY, TCMB faiz ve Brent şoklarının şirket bilançosuna etkisini simüle eder."""
    if header_fn is not None:
        header_fn()
    else:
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
            format_func=lambda x: f"{x} — {BIST_100_COMPANIES.get(x, {}).get('name', x)}",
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
    st.markdown(
        f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-left:4px solid var(--wada-accent-hi); "
        f"border-radius:10px; padding:11px 15px; margin:4px 0 12px 0; font-size:0.85rem; color:var(--wada-text);'>"
        f"<b style='color:var(--wada-accent-hi);'>Aktif Senaryo:</b> {html_lib.escape(str(preset_cfg['description']))}</div>",
        unsafe_allow_html=True,
    )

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

    # Ok yönü düzeltmesi: Streamlit delta string'i '-' veya '+' ile başlamalıdır (% sonda olmalı!)
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric(
        "Simüle Net Dönem Kârı",
        f"{s_data['net_profit_billion_tl']:.2f} Mr TL",
        delta=f"{d_data['net_profit_change_pct']:+.2f}% ({d_data['net_profit_delta_billion_tl']:+.2f} Mr TL)",
        help=f"Baz Net Kâr: {b_data['net_profit_billion_tl']:.2f} Milyar TL",
    )
    mc2.metric(
        "Simüle FAVÖK (EBITDA)",
        f"{s_data['ebitda_billion_tl']:.2f} Mr TL",
        delta=f"{d_data['ebitda_change_pct']:+.2f}% ({d_data['ebitda_delta_billion_tl']:+.2f} Mr TL)",
        help=f"Baz FAVÖK: {b_data['ebitda_billion_tl']:.2f} Milyar TL",
    )
    mc3.metric(
        "Simüle DuPont ROE",
        f"%{s_data['roe_pct']:.1f}",
        delta=f"{d_data['roe_delta_pct']:+.1f} puan (Baz: %{b_data['roe_pct']:.1f})",
        help="Şok sonrası yeni Özkaynak Kârlılığı",
    )
    mc4.metric(
        "Simüle Dayanıklılık Skoru",
        f"{s_data['z_score']:.2f}",
        delta=f"{d_data['z_score_delta']:+.2f} ({s_data['zone'].split('(')[0].strip()})",
        help=f"Baz Skor: {b_data['z_score']:.2f}",
    )

    ch_col1, ch_col2 = st.columns([1.15, 1.0])
    with ch_col1:
        fig_wf = create_whatif_waterfall_chart(sim_res)
        render_chart_fn(fig_wf, allow_zoom=False)
    with ch_col2:
        fig_ba = create_whatif_before_after_chart(sim_res)
        render_chart_fn(fig_ba, allow_zoom=False)

    # 3 Temiz Kanal Etki Kartı (Ok yönü şok girdisine değil, doğrudan şirketin kâr etkisine bağlı!)
    sc_u = sim_res["scenarios"]["usd_try"]
    sc_r = sim_res["scenarios"]["interest_rate"]
    sc_o = sim_res["scenarios"]["brent_oil"]

    def _channel_card(title: str, shock_txt: str, sc_obj: Dict[str, Any]) -> str:
        imp = float(sc_obj.get("impact_pct", 0.0))
        color = "var(--wada-pos)" if imp > 0.05 else ("var(--wada-neg)" if imp < -0.05 else "var(--wada-warn)")
        dir_txt = "Pozitif Katkı" if imp > 0.05 else ("Negatif Baskı" if imp < -0.05 else "Nötr Etki")
        drv = html_lib.escape(str(sc_obj.get("driver", "")))
        return (
            f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-top:3px solid {color}; "
            f"border-radius:10px; padding:13px 15px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>"
            f"<span style='font-size:0.84rem; font-weight:700; color:var(--wada-text);'>{html_lib.escape(title)}</span>"
            f"<span style='font-size:0.72rem; color:var(--wada-text-muted);'>Şok: {html_lib.escape(shock_txt)}</span>"
            f"</div>"
            f"<div style='font-size:1.15rem; font-weight:800; color:{color}; margin-bottom:6px;'>"
            f"{imp:+.2f}% Net Kâr Etkisi <span style='font-size:0.74rem; font-weight:600;'>({dir_txt})</span></div>"
            f"<div style='font-size:0.79rem; color:var(--wada-text-sec); line-height:1.45;'>{drv}</div>"
            f"</div>"
        )

    st.markdown(
        f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-left:4px solid {sim_res['badge_color']}; "
        f"padding:13px 16px; border-radius:10px; margin:6px 0 12px 0;'>"
        f"<div style='font-size:0.94rem; font-weight:700; color:var(--wada-text); margin-bottom:4px;'>"
        f"{html_lib.escape(str(sim_res['resilience_badge']))} — Bileşik Bilanço Sonucu ({d_data['net_profit_change_pct']:+.2f}%)</div>"
        f"<div style='font-size:0.85rem; color:var(--wada-text-sec); line-height:1.5;'>{html_lib.escape(str(sim_res['verdict']))}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    cc1, cc2, cc3 = st.columns(3)
    cc1.markdown(_channel_card("Döviz Kuru Kanalı (USD/TRY)", f"{wf_fx:+.0f}%", sc_u), unsafe_allow_html=True)
    cc2.markdown(_channel_card("Faiz & Finansman Kanalı", f"{wf_rate:+d} bps", sc_r), unsafe_allow_html=True)
    cc3.markdown(_channel_card("Emtia & Enerji Kanalı (Brent)", f"{wf_oil:+.0f}%", sc_o), unsafe_allow_html=True)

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
            "Net Kâr Değişimi": f"{r['np_change_pct']:+.2f}%",
            "Baz ROE": f"%{r['base_roe_pct']:.1f}",
            "Simüle ROE": f"%{r['sim_roe_pct']:.1f}",
            "Simüle Skor": f"{r['sim_z_score']:.2f}",
            "Dayanıklılık Sınıfı": r["resilience_badge"],
        }
        for r in lb_rows
    ])
    st.dataframe(lb_df, use_container_width=True, hide_index=True)
