"""Boş Lafsız Hızlı Karar & Fırsat Özeti Görünümü (BIST 100 Hisseleri + TEFAS Fonları · 0 sn Açılış)."""

from __future__ import annotations

import html as html_lib
from typing import Any, Callable, Dict

import pandas as pd
import streamlit as st

from src.domain.financials.trap_detector import build_quick_decision_universe
from src.ui.page_guide import render_page_header_with_guide


@st.cache_data(ttl=900, show_spinner=False)
def _get_cached_quick_universe() -> Dict[str, Any]:
    return build_quick_decision_universe()


def render_quick_decision_view(
    *,
    active_ticker: str = "THYAO",
    on_jump_to_chat_fn: Callable[[str], None] | None = None,
) -> None:
    """BIST 100 ve TEFAS fonları için 0 sn beklemeli, boş lafsız kantitatif karar özetini çizer."""
    render_page_header_with_guide(
        "quick_decision",
        "Hızlı Karar & Fırsat Özeti (BIST 100 & TEFAS)",
        "Uzun rapor okumadan 0 saniyede 0-100 Analitik Güç Puanı, 4'lü Bilanço Tuzak Taraması ve Stopaj Sonrası Net Getiri liderleri.",
    )

    uni = _get_cached_quick_universe()
    macro = uni["macro"]
    cpi_pct = macro["cpi_annual_pct"]
    ppf_pct = macro["ppf_annual_pct"]

    # 1. NEDEN BU TERMİNAL? (TradingView / Google Finance Farkı Şeridi)
    st.markdown(
        "<div style='display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:4px 0 16px 0;'>"
        "<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-top:2.5px solid var(--wada-accent-hi); border-radius:10px; padding:10px 12px;'>"
        "<div style='font-size:0.74rem; font-weight:700; color:var(--wada-accent-hi);'>TMS 29 vs BDDK Ayrımı</div>"
        "<div style='font-size:0.76rem; color:var(--wada-text-sec); margin-top:3px;'>Enflasyondan arındırılmış reel ROE ile nominal banka kârını asla karıştırmaz.</div></div>"
        "<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-top:2.5px solid var(--wada-pos); border-radius:10px; padding:10px 12px;'>"
        "<div style='font-size:0.74rem; font-weight:700; color:var(--wada-pos);'>4'lü Bilanço Tuzak Radarı</div>"
        "<div style='font-size:0.76rem; color:var(--wada-text-sec); margin-top:3px;'>Ucuz görünen değer tuzaklarını, borç şişirmesini ve kâğıt üstü parasal kârı yakalar.</div></div>"
        "<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-top:2.5px solid var(--wada-sec); border-radius:10px; padding:10px 12px;'>"
        "<div style='font-size:0.74rem; font-weight:700; color:var(--wada-sec);'>Yatırım (CAPEX) Tespiti</div>"
        "<div style='font-size:0.76rem; color:var(--wada-text-sec); margin-top:3px;'>Uçak/fabrika yatırımı nedeniyle kâr yatayken büyüyen özkaynağı cezalandırmaz.</div></div>"
        "<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-top:2.5px solid var(--wada-warn); border-radius:10px; padding:10px 12px;'>"
        f"<div style='font-size:0.74rem; font-weight:700; color:var(--wada-warn);'>Stopaj & PPF (%{ppf_pct:.1f}) Testi</div>"
        f"<div style='font-size:0.76rem; color:var(--wada-text-sec); margin-top:3px;'>Her hisse ve fonu risksiz PPF (%{ppf_pct:.1f}) ve TÜFE (%{cpi_pct:.1f}) eşiğiyle sınar.</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # 2. TEK VARLIK 3 SATIRLIK BOŞ LAFSIZ KARAR KARTI (Hisse veya TEFAS Fonu)
    stocks_map: Dict[str, Dict[str, Any]] = uni["stocks_by_ticker"]
    funds_map: Dict[str, Dict[str, Any]] = uni["funds_by_code"]

    q_col1, q_col2 = st.columns([1.0, 2.2])
    with q_col1:
        quick_kind = st.radio(
            "Hızlı Sorgu Türü",
            ["BIST 100 Hissesi", "TEFAS Yatırım Fonu"],
            horizontal=True,
            key="qd_asset_kind",
        )
    with q_col2:
        if quick_kind == "BIST 100 Hissesi":
            s_keys = sorted(stocks_map.keys())
            def_s = active_ticker if active_ticker in stocks_map else ("ASELS" if "ASELS" in stocks_map else s_keys[0])
            picked_sym = st.selectbox(
                "3 Satırlık Net Karar Özeti İçin Hisse Seçin",
                options=s_keys,
                index=s_keys.index(def_s),
                format_func=lambda k: f"{k} — {stocks_map[k]['company_name']} ({stocks_map[k]['sector']})",
                key="qd_stock_pick",
            )
            st.session_state.global_selected_ticker = picked_sym
        else:
            f_keys = sorted(funds_map.keys())
            def_f = "IIH" if "IIH" in funds_map else f_keys[0]
            picked_fund = st.selectbox(
                "3 Satırlık Net Karar Özeti İçin TEFAS Fonu Seçin",
                options=f_keys,
                index=f_keys.index(def_f),
                format_func=lambda k: f"{k} — {funds_map[k]['name']} ({funds_map[k]['category']})",
                key="qd_fund_pick",
            )

    if quick_kind == "BIST 100 Hissesi":
        item = stocks_map[picked_sym]
        trap_line = (
            "Hiçbir bilanço tuzağı tespit edilmedi (Temiz Bilanço)."
            if item["trap_count"] == 0
            else " · ".join(f"{t['title']}: {t['detail']}" for t in item["traps"])
        )
        if item["capex_expansion"] and item["capex_note"]:
            trap_line += f" | {item['capex_note']}"
        std_note = (
            f"TMS 29 Reel ROE %{item['roe_pct']:.1f} (Enflasyon üstü gerçek özkaynak büyümesi)"
            if item["accounting_standard"] == "TMS29"
            else f"{item['accounting_standard']} Nominal ROE %{item['roe_pct']:.1f} (Yıllık TÜFE %{cpi_pct:.1f} ile kıyaslanmalı)"
        )
        st.markdown(
            f"<div style='background:linear-gradient(145deg,var(--wada-surface),var(--wada-elevated)); border:1px solid {item['verdict_color']}; "
            f"border-left:5px solid {item['verdict_color']}; border-radius:12px; padding:16px 20px; margin:6px 0 18px 0;'>"
            f"<div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;'>"
            f"<div><span style='font-size:1.22rem; font-weight:800; color:var(--wada-text);'>{html_lib.escape(item['ticker'])}</span>"
            f"<span style='font-size:0.90rem; color:var(--wada-text-sec); margin-left:8px;'>{html_lib.escape(item['company_name'])} · {html_lib.escape(item['latest_period'])}</span></div>"
            f"<div style='display:flex; align-items:center; gap:10px;'>"
            f"<span style='font-size:1.15rem; font-weight:800; color:{item['verdict_color']};'>{item['decision_score']:.0f} / 100</span>"
            f"<span style='background:var(--wada-bg); color:{item['verdict_color']}; border:1px solid {item['verdict_color']}; "
            f"padding:4px 12px; border-radius:999px; font-size:0.76rem; font-weight:800;'>{html_lib.escape(item['verdict_badge'])}</span>"
            f"</div></div>"
            f"<div style='font-size:0.86rem; color:var(--wada-text); line-height:1.65;'>"
            f"<div><b>1. Kârlılık & Kalite:</b> {html_lib.escape(std_note)} · {html_lib.escape(item['growth_quality_tag'])}</div>"
            f"<div><b>2. Dayanıklılık ({html_lib.escape(item['z_model'])}):</b> Skor <b>{item['z_score']:.2f}</b> ({html_lib.escape(item['z_zone'])}) · Net Marj <b>%{item['net_margin_pct']:.1f}</b> · Kaldıraç <b>{item['leverage']:.2f}x</b></div>"
            f"<div><b>3. Tuzak & Yatırım Taraması:</b> {html_lib.escape(trap_line)}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
    else:
        f_item = funds_map[picked_fund]
        tax_txt = "%0 Stopaj Avantajlı (Vergi Kesintisiz)" if f_item["stopaj_pct"] == 0 else f"%{f_item['stopaj_pct']:.0f} Stopaj Kesintili"
        ppf_cmp = (
            f"Risksiz PPF getirisini (%{ppf_pct:.1f}) net +{f_item['ppf_spread_pct']:.1f} puan yendi."
            if f_item["beats_ppf"]
            else f"Risksiz PPF getirisinin (%{ppf_pct:.1f}) {f_item['ppf_spread_pct']:.1f} puan gerisinde kaldı."
        )
        st.markdown(
            f"<div style='background:linear-gradient(145deg,var(--wada-surface),var(--wada-elevated)); border:1px solid {f_item['verdict_color']}; "
            f"border-left:5px solid {f_item['verdict_color']}; border-radius:12px; padding:16px 20px; margin:6px 0 18px 0;'>"
            f"<div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;'>"
            f"<div><span style='font-size:1.22rem; font-weight:800; color:var(--wada-text);'>{html_lib.escape(f_item['code'])}</span>"
            f"<span style='font-size:0.90rem; color:var(--wada-text-sec); margin-left:8px;'>{html_lib.escape(f_item['name'])} ({html_lib.escape(f_item['category'])})</span></div>"
            f"<div style='display:flex; align-items:center; gap:10px;'>"
            f"<span style='font-size:1.15rem; font-weight:800; color:{f_item['verdict_color']};'>{f_item['decision_score']:.0f} / 100</span>"
            f"<span style='background:var(--wada-bg); color:{f_item['verdict_color']}; border:1px solid {f_item['verdict_color']}; "
            f"padding:4px 12px; border-radius:999px; font-size:0.76rem; font-weight:800;'>{html_lib.escape(f_item['verdict_badge'])}</span>"
            f"</div></div>"
            f"<div style='font-size:0.86rem; color:var(--wada-text); line-height:1.65;'>"
            f"<div><b>1. Stopaj Sonrası Gerçek Net Getiri (1Y):</b> <b>%{f_item['net_1y_pct']:.1f}</b> (Brüt: %{f_item['gross_1y_pct']:.1f} · {html_lib.escape(tax_txt)})</div>"
            f"<div><b>2. Risk-Ayarlı Verimlilik:</b> Sharpe <b>{f_item['sharpe']:.2f}</b> · Volatilite <b>%{f_item['volatility_pct']:.1f}</b> · Maks. Düşüş <b>%{f_item['max_drawdown_pct']:.1f}</b> (Risk: {f_item['risk_level']}/7)</div>"
            f"<div><b>3. Fırsat Maliyeti Karşılaştırması:</b> {html_lib.escape(ppf_cmp)}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    # 3. BIST 100 VE TEFAS HIZLI LİSTELERİ
    tab_bist, tab_tefas = st.tabs([
        "BIST 100 Hisseleri — En Güçlü 5 & Uzak Durulacak 5",
        "TEFAS Yatırım Fonları — En Verimli 5 & Zayıf 5",
    ])

    with tab_bist:
        c_top, c_avoid = st.columns(2)
        with c_top:
            st.markdown("##### En Güçlü 5 Tuzaksız BIST Hissesi (Reel Kâr & Bilanço Liderleri)")
            top_df = pd.DataFrame([
                {
                    "Hisse": s["ticker"],
                    "Şirket": s["company_name"][:26],
                    "Puan": f"{s['decision_score']:.0f}/100",
                    "Reel ROE": f"%{s['roe_pct']:.1f}",
                    "Net Marj": f"%{s['net_margin_pct']:.1f}",
                    "Tuzak": "0 (Temiz)",
                }
                for s in uni["top_stocks"]
            ])
            st.dataframe(top_df, use_container_width=True, hide_index=True)

        with c_avoid:
            st.markdown("##### Temkinli Yaklaşılacak / Yüksek Bilanço Riskli 5 Hisse")
            av_df = pd.DataFrame([
                {
                    "Hisse": s["ticker"],
                    "Şirket": s["company_name"][:24],
                    "Puan": f"{s['decision_score']:.0f}/100",
                    "ROE": f"%{s['roe_pct']:.1f}",
                    "Tuzak / Risk Nedeni": (s["traps"][0]["title"] if s["traps"] else "Negatif Kârlılık / Zarar"),
                }
                for s in uni["avoid_stocks"]
            ])
            st.dataframe(av_df, use_container_width=True, hide_index=True)

    with tab_tefas:
        f_top, f_avoid = st.columns(2)
        with f_top:
            st.markdown("##### Stopaj Sonrası En Verimli 5 TEFAS Fonu")
            tf_df = pd.DataFrame([
                {
                    "Fon": f["code"],
                    "Kategori": f["category"],
                    "Puan": f"{f['decision_score']:.0f}/100",
                    "Stopaj": f"%{f['stopaj_pct']:.0f}",
                    "1Y Net": f"%{f['net_1y_pct']:.1f}",
                    "Sharpe": f"{f['sharpe']:.2f}",
                }
                for f in uni["top_funds"]
            ])
            st.dataframe(tf_df, use_container_width=True, hide_index=True)

        with f_avoid:
            st.markdown(f"##### PPF (%{ppf_pct:.1f}) / Enflasyon Karşısında Zayıf Kalan 5 Fon")
            af_df = pd.DataFrame([
                {
                    "Fon": f["code"],
                    "Kategori": f["category"],
                    "Puan": f"{f['decision_score']:.0f}/100",
                    "1Y Net": f"%{f['net_1y_pct']:.1f}",
                    "PPF Farkı": f"{f['ppf_spread_pct']:+.1f} puan",
                }
                for f in uni["avoid_funds"]
            ])
            st.dataframe(af_df, use_container_width=True, hide_index=True)

    st.caption(
        "SPK Yasal Uyarısı: Bu ekrandaki puan ve sıralamalar 100/100 BIST KAP XBRL bilançoları ile TEFAS verilerinden "
        "otomatik üretilen objektif analitik göstergelerdir; kişisel al-sat yatırım tavsiyesi değildir (YTD)."
    )
