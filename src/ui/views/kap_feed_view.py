"""Canlı KAP Bildirimleri & Fırsat Radarı Görünümü (`src/views/kap_feed_view.py`)."""

from __future__ import annotations

import html as html_lib
from typing import Callable

import streamlit as st

from src.data_providers.kap_downloader import BIST_100_COMPANIES
from src.data_providers.kap_feed import get_recent_kap_disclosures
from src.ui.page_guide import render_page_header_with_guide


def render_kap_feed_view(*, get_cached_kap_fn: Callable) -> None:
    """Resmi kap.org.tr canlı bildirimlerini kapsam, tarih ve kategori filtresiyle listeler."""
    render_page_header_with_guide(
        "kap_feed",
        "Canlı KAP Bildirimleri & Fırsat Radarı",
        "Kamuyu Aydınlatma Platformu (kap.org.tr) resmi API'sinden gerçek zamanlı şirket, "
        "özel durum (ÖDA), finansal rapor ve TEFAS fon bildirimleri.",
    )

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
        get_cached_kap_fn.clear()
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
        disclosures = get_cached_kap_fn(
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
        f"<div style='font-size:0.78rem; color:var(--wada-text-muted); margin-bottom:10px;'>"
        f"<b>{src_badge}</b> &nbsp;•&nbsp; Kapsam: <b>{html_lib.escape(kap_scope)}</b> ({html_lib.escape(kap_days_label)}) "
        f"&nbsp;•&nbsp; Listelenen: <b>{len(disclosures)} bildirim</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if disclosures:
        for item in disclosures:
            btn_label = (
                f"Bildirimi KAP'ta Aç (#{item['id']}) ↗"
                if "/Bildirim/" in item.get("kap_url", "")
                else f"{item['ticker']} Resmi KAP Bildirimleri ↗"
            )
            st.markdown(
                f"<div style='background:var(--wada-surface); border:1px solid var(--wada-border); border-radius:10px; padding:14px 16px; margin-bottom:10px;'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>"
                f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
                f"<span style='font-weight:800; font-size:0.95rem; color:var(--wada-accent-hi);'>{html_lib.escape(str(item['ticker']))}</span>"
                f"<span style='color:var(--wada-text-muted); font-size:0.82rem;'>{html_lib.escape(str(item['company_name']))}</span>"
                f"<span style='background:var(--wada-sec-bg); color:var(--wada-sec); padding:2px 8px; border-radius:4px; font-size:0.72rem;'>{html_lib.escape(str(item['category']))}</span>"
                f"</div><div>{item['badge_html']}</div></div>"
                f"<div style='font-weight:600; font-size:0.88rem; color:var(--wada-text); margin-bottom:6px;'>{html_lib.escape(str(item['title']))}</div>"
                f"<div style='color:var(--wada-text-sec); font-size:0.82rem; line-height:1.5; margin-bottom:8px;'>{html_lib.escape(str(item['summary']))}</div>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; font-size:0.75rem; color:var(--wada-text-muted);'>"
                f"<span>Bildirim Tarihi: {html_lib.escape(str(item['time_str']))}</span>"
                f"<a href='{html_lib.escape(str(item['kap_url']))}' target='_blank' style='color:var(--wada-accent-hi); text-decoration:none; font-weight:600; background:var(--wada-accent-bg); padding:4px 10px; border-radius:6px; border:1px solid var(--wada-accent-border);'>{html_lib.escape(btn_label)}</a>"
                f"</div></div>",
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "Seçili tarih aralığı ve filtrelere uygun KAP bildirimi bulunamadı. "
            "Tarih aralığını genişletebilir veya kapsamı 'Tüm BIST (500+)' yapabilirsiniz."
        )
