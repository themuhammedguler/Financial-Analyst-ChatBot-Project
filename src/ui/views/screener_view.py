"""Piyasa Haritası & BIST 100 Hisse Tarayıcı (Screener) Görünümü (`src/views/screener_view.py`)."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd
import streamlit as st

from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.domain.market.heatmap import create_bist_treemap
from src.domain.market.screener import filter_and_rank_screener
from src.ui.page_guide import render_page_header_with_guide


def _fmt_pct(val: Any) -> str:
    return f"%{float(val):.1f}" if pd.notna(val) else "—"


def _fmt_mult(val: Any) -> str:
    return f"{float(val):.2f}" if pd.notna(val) else "—"


def render_market_heatmap_and_screener_view(
    *,
    get_cached_heatmap_fn: Callable,
    get_cached_screener_fn: Callable,
    render_chart_fn: Callable,
) -> None:
    """BIST 100 Sektörel Treemap ve dürüst rasyo/temettü formatlı Screener ekranını render eder."""
    render_page_header_with_guide(
        "screener",
        "BIST 100 Sektörel Piyasa Isı Haritası & Hisse Tarayıcı",
        "Piyasa değeri ağırlıklı sektörel ısı haritası (Treemap) ve DuPont ROE, Altman Z-Skoru "
        "ile çarpanlara dayalı liderlik tarayıcısı.",
    )

    col_t_title, col_t_btn = st.columns([3, 1])
    with col_t_title:
        st.markdown("##### Canlı Sektörel Piyasa Dağılımı")
    with col_t_btn:
        refresh_heat = st.button("Haritayı Yenile", key="btn_refresh_heat", use_container_width=True)

    with st.spinner("BIST 100 sektörel piyasa haritası derleniyor..."):
        if refresh_heat:
            get_cached_heatmap_fn.clear()
        df_heatmap = get_cached_heatmap_fn()
        fig_treemap = create_bist_treemap(df_heatmap)
        render_chart_fn(fig_treemap, allow_zoom=False)

    st.divider()

    st.markdown("##### Sektörel Liderlik & Rasyo Filtreleme Tablosu (BIST Screener)")
    st.caption("DuPont Özkaynak Kârlılığı, Altman Dayanıklılık Z-Skoru, F/K Çarpanları ve Birleşik Kalite Puanına göre hisseleri filtreleyin.")

    all_sectors = ["Tümü"] + sorted(list(set(BIST_100_COMPANIES[t].get("sector", "Genel") for t in BIST_100_COMPANIES)))

    col_flt1, col_flt2, col_flt3, col_flt4 = st.columns(4)
    with col_flt1:
        scr_sector = st.selectbox("Sektör Seçimi", options=all_sectors, index=0, key="scr_sec_sel")
    with col_flt2:
        scr_min_roe = st.slider("Asgari DuPont ROE (%)", min_value=0.0, max_value=40.0, value=10.0, step=2.0, key="scr_roe_sl")
    with col_flt3:
        scr_min_z = st.slider(
            "Asgari Altman Z-Skoru",
            min_value=0.0,
            max_value=3.5,
            value=1.2,
            step=0.1,
            help="1.23 altı stres bölgesi, 2.90 üzeri güvenli bölge",
            key="scr_z_sl",
        )
    with col_flt4:
        scr_sort_by = st.selectbox(
            "Sıralama Ölçütü",
            options=["composite_score", "roe_pct", "z_score", "pe_ratio"],
            format_func=lambda x: {
                "composite_score": "Birleşik Kalite Skoru",
                "roe_pct": "DuPont ROE (%)",
                "z_score": "Altman Z-Skoru",
                "pe_ratio": "F/K Oranı (En Düşük)",
            }.get(x, x),
            key="scr_sort_sel",
        )

    sort_ascending = scr_sort_by == "pe_ratio"

    with st.spinner("BIST rasyo evreni taranıyor..."):
        df_screener_raw = get_cached_screener_fn()
        df_ranked = filter_and_rank_screener(
            df_screener_raw,
            sector=scr_sector,
            min_roe=scr_min_roe,
            min_z_score=scr_min_z,
            sort_by=scr_sort_by,
            ascending=sort_ascending,
            top_n=30,
        )

    if not df_ranked.empty:
        display_df = pd.DataFrame([
            {
                "Hisse": r["ticker"],
                "Şirket": r["company_name"],
                "Sektör": r["sector"],
                "KAP Dönem": r.get("kap_period", "-"),
                "Standart": r.get("accounting_standard", "TMS29"),
                "DuPont ROE": _fmt_pct(r.get("roe_pct")),
                "Net Marj": _fmt_pct(r.get("net_margin_pct")),
                "Temettü": _fmt_pct(r.get("dividend_yield_pct")),
                "Altman Z": _fmt_mult(r.get("z_score")),
                "Risk Bölgesi": r["zone"].split(" ")[0] if " " in str(r.get("zone", "")) else str(r.get("zone", "—")),
                "F/K": _fmt_mult(r.get("pe_ratio")),
                "PD/DD": _fmt_mult(r.get("pb_ratio")),
                "Kalite Skoru": f"{float(r['composite_score']):.1f}" if pd.notna(r.get("composite_score")) else "—",
                "Analist Kararı": r["decision"],
            }
            for _, r in df_ranked.iterrows()
        ])
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        st.caption(f"Filtrelere uyan toplam **{len(df_ranked)}** hisse listelendi. Sıralama ölçütü: **{scr_sort_by}**.")
    else:
        st.warning("Belirlenen kriterlere uyan hisse bulunamadı. Lütfen filtre parametrelerini genişletiniz.")
