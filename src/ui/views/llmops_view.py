"""Canlı LLMOps Kontrol Merkezi & DPO Data Flywheel Görünümü (`src/ui/views/llmops_view.py`)."""

from __future__ import annotations

import html as html_lib
import uuid
from datetime import datetime
from typing import Callable

import streamlit as st

from src.services.observability.ops_analytics import (
    create_llmops_latency_chart,
    create_provider_donut_chart,
    create_sla_buckets_chart,
    create_top_tickers_bar_chart,
    delete_curated_dpo_pair,
    export_curated_dpo_jsonl,
    get_latency_sla_buckets,
    get_latency_timeseries,
    get_llmops_kpis,
    get_low_rated_or_flagged_traces,
    get_provider_performance_breakdown,
    get_recent_traces,
    get_system_health_matrix,
    list_curated_dpo_pairs,
    save_curated_dpo_pair,
)


def _is_ops_healthy(st_text: str) -> bool:
    low_s = str(st_text or "").lower()
    if "aktif değil" in low_s or "sigorta" in low_s or "hata" in low_s:
        return False
    return any(k in low_s for k in ("aktif", "sağlıklı", "hazır", "yapılandırıldı", "canlı"))


def _is_ops_warning(st_text: str) -> bool:
    low_s = str(st_text or "").lower()
    return any(k in low_s for k in ("bekleniyor", "devre dışı", "test", "eksik", "yedek", "yeni oluşacak", "kontrol"))


def _fmt_lat(val_ms: float) -> str:
    v = float(val_ms or 0.0)
    return f"{v / 1000.0:.2f} sn" if v >= 1000.0 else f"{v:,.0f} ms"


def render_llmops_dpo_view(render_chart_fn: Callable) -> None:
    """LLMOps & DPO Merkezi ekranını 4 sekmeli kurumsal kontrol düzlemi olarak render eder."""
    from src.ui.page_guide import render_page_header_with_guide

    ops_user = st.session_state.get("auth_user") or {}
    ops_is_admin = (not ops_user.get("is_guest", True)) and str(ops_user.get("role", "")).lower() == "admin"

    render_page_header_with_guide(
        "llmops",
        "Canlı LLMOps Kontrol Merkezi & DPO Data Flywheel",
        "Gerçek zamanlı çıkarım telemetrisi (TTFT / P95), LangSmith tarzı Trace Gezgini, "
        "altyapı sağlık matrisi ve MG LLM v3 kapalı döngü DPO stüdyosu.",
    )
    _, hdr_r1, hdr_r2 = st.columns([3.2, 1.1, 0.8])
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

    healthy_cnt = sum(1 for r in health_rows if _is_ops_healthy(r["Durum"]))
    total_comp = max(1, len(health_rows))
    health_pct = round((healthy_cnt / total_comp) * 100.0)
    sla_success_pct = round(max(0.0, 100.0 - float(kpis["error_rate_pct"])), 2)
    health_color = "var(--wada-pos)" if health_pct >= 80 else ("var(--wada-warn)" if health_pct >= 55 else "var(--wada-neg)")
    role_pill = (
        "<span style='background:rgba(95,168,133,0.16); color:var(--wada-pos); border:1px solid var(--wada-pos); padding:3px 10px; border-radius:999px; font-size:0.74rem; font-weight:700;'>ADMIN YETKİSİ AKTİF</span>"
        if ops_is_admin
        else "<span style='background:var(--wada-sec-bg); color:var(--wada-text-sec); border:1px solid var(--wada-border-strong); padding:3px 10px; border-radius:999px; font-size:0.74rem; font-weight:600;'>Salt İzleme Modu</span>"
    )

    banner_html = (
        "<div style='display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; "
        "padding:14px 18px; margin:4px 0 14px 0; border-radius:12px; "
        "background:linear-gradient(135deg, var(--wada-surface), var(--wada-elevated)); "
        "border:1px solid var(--wada-accent-border);'>"
        "<div style='display:flex; align-items:center; gap:16px; flex-wrap:wrap;'>"
        f"<div><div style='font-size:0.72rem; color:var(--wada-text-muted); text-transform:uppercase; letter-spacing:0.05em;'>Sistem Sağlık Skoru</div>"
        f"<div style='font-size:1.35rem; font-weight:800; color:{health_color};'>%{health_pct} <span style='font-size:0.78rem; font-weight:600; color:var(--wada-text-sec);'>({healthy_cnt}/{total_comp} bileşen sağlıklı)</span></div></div>"
        "<div style='height:28px; width:1px; background:var(--wada-border-strong);'></div>"
        f"<div><div style='font-size:0.72rem; color:var(--wada-text-muted); text-transform:uppercase; letter-spacing:0.05em;'>SLA Başarı Oranı</div>"
        f"<div style='font-size:1.15rem; font-weight:700; color:var(--wada-accent-hi);'>%{sla_success_pct:.1f}</div></div>"
        "<div style='height:28px; width:1px; background:var(--wada-border-strong);'></div>"
        f"<div><div style='font-size:0.72rem; color:var(--wada-text-muted); text-transform:uppercase; letter-spacing:0.05em;'>DPO Flywheel Havuzu</div>"
        f"<div style='font-size:1.15rem; font-weight:700; color:var(--wada-sec);'>{kpis['curated_dpo_pairs']} Çift</div></div>"
        f"</div><div>{role_pill}</div></div>"
    )
    st.markdown(banner_html, unsafe_allow_html=True)

    ok_r1 = st.columns(3)
    ok_r1[0].metric("Toplam Sorgu", f"{kpis['total_requests']}", delta=f"Hata: {kpis['error_requests']} (%{kpis['error_rate_pct']:.1f})", delta_color="inverse")
    ok_r1[1].metric("P95 Yanıt Süresi", _fmt_lat(kpis["p95_latency_ms"]), delta=f"P50: {_fmt_lat(kpis['p50_latency_ms'])}", delta_color="off")
    ok_r1[2].metric("Ortalama TTFT", _fmt_lat(kpis["avg_ttft_ms"]), delta="İlk Token Hızı", delta_color="off")

    ok_r2 = st.columns(3)
    ok_r2[0].metric("Önbellek (Cache)", f"%{kpis['cache_hit_rate_pct']:.1f}", delta="0 ms isabet", delta_color="off")
    ok_r2[1].metric("Guard Doğrulama", f"%{kpis['guard_pass_rate_pct']:.1f}", delta=f"{kpis['guard_checked']} denetim", delta_color="off")
    ok_r2[2].metric("Memnuniyet", f"%{kpis['satisfaction_rate_pct']:.1f}", delta=f"{kpis['feedback_positive']} Olumlu / {kpis['feedback_negative']} Olumsuz", delta_color="off")

    tab_perf, tab_traces, tab_health, tab_dpo = st.tabs([
        "Performans & SLA",
        "Canlı Trace Gezgini",
        "Altyapı & Sağlık Matrisi",
        f"DPO Flywheel Stüdyosu ({kpis['curated_dpo_pairs']})",
    ])

    with tab_perf:
        ts_df = get_latency_timeseries(window_days=ops_window)
        render_chart_fn(create_llmops_latency_chart(ts_df), allow_zoom=False, key="llmops_lat_chart")

        g1, g2, g3 = st.columns([1.0, 1.15, 1.15])
        with g1:
            render_chart_fn(create_provider_donut_chart(kpis.get("by_provider") or {}), allow_zoom=False, key="llmops_prov_donut")
        with g2:
            render_chart_fn(create_top_tickers_bar_chart(kpis.get("top_tickers") or []), allow_zoom=False, key="llmops_top_tickers")
        with g3:
            sla_buckets = get_latency_sla_buckets(window_days=ops_window)
            render_chart_fn(create_sla_buckets_chart(sla_buckets), allow_zoom=False, key="llmops_sla_buckets")

        st.markdown("##### Sağlayıcı Bazlı Performans & Maliyet Kıyaslaması")
        prov_df = get_provider_performance_breakdown(window_days=ops_window)
        if not prov_df.empty:
            st.dataframe(prov_df, use_container_width=True, hide_index=True)
        else:
            st.info("Henüz sağlayıcı performans verisi oluşmadı. AI Analist Terminali'nde birkaç soru sorduktan sonra canlı kıyaslama burada görünecek.")

    with tab_traces:
        if not ops_is_admin:
            st.warning(
                "Gizlilik ve güvenlik politikası gereği **Canlı Trace Gezgini** ve **CSV dışa aktarımı** yalnızca yetkili **Admin** oturumunda görüntülenir. "
                "Sol menüden Admin hesabıyla giriş yapın."
            )
        else:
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
                    "Trace Günlüğünü İndir (.csv)",
                    data=traces_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"bist_llmops_traces_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                    key="btn_dl_traces_csv",
                )
            else:
                st.info("Seçilen filtreyle eşleşen canlı trace kaydı bulunamadı.")

    with tab_health:
        st.markdown("##### Gerçek Zamanlı Bileşen & Devre Kesici Durumu")
        hc1, hc2 = st.columns(2)
        for idx_h, h_row in enumerate(health_rows):
            status_txt = str(h_row.get("Durum", ""))
            if _is_ops_healthy(status_txt):
                border_c, pill_bg, pill_c = "var(--wada-pos)", "rgba(95, 168, 133, 0.14)", "var(--wada-pos)"
            elif _is_ops_warning(status_txt):
                border_c, pill_bg, pill_c = "var(--wada-warn)", "rgba(217, 164, 78, 0.14)", "var(--wada-warn)"
            else:
                border_c, pill_bg, pill_c = "var(--wada-neg)", "rgba(207, 96, 86, 0.15)", "var(--wada-neg)"

            detail_text = str(h_row["Detay"]) if ops_is_admin else "Altyapı yapılandırma detayı yalnızca Admin oturumunda görüntülenir."
            card_html = (
                f"<div style='padding:12px 14px; margin-bottom:10px; border-radius:10px; "
                f"background:var(--wada-surface); border:1px solid {border_c};'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:5px;'>"
                f"<span style='font-weight:700; font-size:0.86rem; color:var(--wada-text);'>{html_lib.escape(str(h_row['Bileşen']))}</span>"
                f"<span style='background:{pill_bg}; color:{pill_c}; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700; white-space:nowrap;'>{html_lib.escape(status_txt)}</span>"
                f"</div>"
                f"<div style='font-size:0.76rem; color:var(--wada-text-muted);'>{html_lib.escape(detail_text)}</div>"
                f"</div>"
            )
            with (hc1 if idx_h % 2 == 0 else hc2):
                st.markdown(card_html, unsafe_allow_html=True)

        if ops_is_admin:
            st.divider()
            st.markdown("##### Yönetici Operasyon Araçları")
            adm_c1, adm_c2, adm_c3 = st.columns(3)
            with adm_c1:
                if st.button(
                    "Modal 404 Devre Kesiciyi Sıfırla",
                    use_container_width=True,
                    help="Modal.com'u tekrar deploy ettikten sonra 404 devre kesici soğuma süresini anında sıfırlar.",
                    key="ops_reset_modal_breaker",
                ):
                    from src.core.llm_provider import LLMProviderHub

                    ep_reset = LLMProviderHub.resolve_mg_llm_endpoint()
                    LLMProviderHub.mark_modal_endpoint_online(ep_reset)
                    st.toast("Modal 404 devre kesicisi sıfırlandı!")
                    st.rerun()
            with adm_c2:
                if st.button(
                    "Dış API Devre Kesicilerini Sıfırla",
                    use_container_width=True,
                    help="Yahoo Finance, TEFAS, KAP ve TCMB devre kesicilerini sağlıklı duruma getirir.",
                    key="ops_reset_api_breakers",
                ):
                    from src.services.observability.health_contract import reset_all_circuit_breakers

                    reset_all_circuit_breakers()
                    st.toast("Tüm API devre kesicileri sıfırlandı!")
                    st.rerun()
            with adm_c3:
                if st.button(
                    "24s Hisse Önbelleğini Temizle",
                    use_container_width=True,
                    help="24 saatlik hisse bazlı niteliksel özet önbelleğini sıfırlar.",
                    key="ops_clear_qual_cache",
                ):
                    from src.ai.rag.qualitative_cache import clear_qualitative_cache

                    n_del = clear_qualitative_cache()
                    st.toast(f"{n_del} önbellek kaydı temizlendi!")
                    st.rerun()
        else:
            st.info("Devre kesici sıfırlama, önbellek temizleme ve altyapı yapılandırma detayları yalnızca yetkili Admin oturumunda erişilebilir.")

    with tab_dpo:
        if not ops_is_admin:
            st.warning(
                "Gizlilik ve veri bütünlüğü gereği **DPO Flywheel Stüdyosu** (inceleme kuyruğu, kürasyon kayıtları ve JSONL dışa aktarımı) "
                "yalnızca yetkili **Admin** oturumunda erişilebilir."
            )
            return
        jsonl_str, curated_cnt = export_curated_dpo_jsonl()
        target_pairs = 50
        prog_val = min(1.0, curated_cnt / float(target_pairs))

        dpo_top1, dpo_top2 = st.columns([2.3, 1.0])
        with dpo_top1:
            dpo_banner = (
                "<div style='padding:12px 15px; border-radius:10px; background:var(--wada-surface); "
                "border:1px solid var(--wada-border-strong); margin-bottom:8px;'>"
                f"<div style='font-weight:700; font-size:0.90rem; color:var(--wada-text); margin-bottom:3px;'>MG LLM v3 Kapalı Döngü DPO Havuzu — {curated_cnt} / {target_pairs} Hedef Çift</div>"
                "<div style='font-size:0.76rem; color:var(--wada-text-sec);'>Tüm dışa aktarımlar e-posta, telefon ve API anahtarlarını otomatik maskeler (PII-Safe) ve doğrudan <code>DPOTrainer</code> ile uyumludur.</div>"
                "</div>"
            )
            st.markdown(dpo_banner, unsafe_allow_html=True)
            st.progress(prog_val)
        with dpo_top2:
            st.download_button(
                label=f"Unsloth DPO JSONL İndir ({curated_cnt})",
                data=jsonl_str or "",
                file_name=f"mg_llm_v2_dpo_flywheel_{datetime.now().strftime('%Y%m%d')}.jsonl",
                mime="application/jsonl",
                disabled=(curated_cnt == 0),
                type="primary",
                use_container_width=True,
                key="ops_dl_dpo_jsonl",
            )
            st.caption("`scripts/training/build_mg_llm_v2_dataset.py` ile otomatik birleştirilir.")

        dpo_sub1, dpo_sub2, dpo_sub3 = st.tabs([
            "İnceleme Kuyruğu",
            "Manuel Altın Çift Ekle",
            f"Kürasyon Arşivi ({curated_cnt})",
        ])

        dpo_cats = ["live_flywheel", "tms29_math", "valuation_fix", "hallucination_fix", "style_upgrade", "tefas_fund"]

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
                            sel_cat = st.selectbox("Hata Kategorisi", dpo_cats, key=f"cat_{item['id']}", label_visibility="collapsed")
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
                st.success("Henüz olumsuz geri bildirim yok — tüm canlı yanıtlar temiz görünüyor.")

        with dpo_sub2:
            with st.form("manual_dpo_pair_form", clear_on_submit=True):
                m_cat = st.selectbox("Eğitim Kategorisi", dpo_cats, key="man_dpo_cat")
                m_prompt = st.text_area("Yatırımcı Sorusu (`prompt`)", placeholder="ör. ASELS hissesinin TMS 29 reel ROE ve F/K değerlemesini yorumla", height=75)
                mc1, mc2 = st.columns(2)
                with mc1:
                    m_chosen = st.text_area("Altın İdeal Yanıt (`chosen`)", placeholder="Doğrulanmış KAP rakamları, TMS 29 reel getiri matematiği ve net pozisyon kararı içeren ideal yanıt...", height=140)
                with mc2:
                    m_rejected = st.text_area("Hatalı / İstenmeyen Yanıt (`rejected`)", placeholder="Halüsinasyonlu sayı, bayat çarpan veya TMS 29 çifte sayımı içeren reddedilecek örnek...", height=140)
                if st.form_submit_button("Manuel DPO Çiftini Havuza Ekle", type="primary", use_container_width=True):
                    if save_curated_dpo_pair(
                        trace_id=f"manual_{uuid.uuid4().hex[:10]}",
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
                        if ops_is_admin:
                            if st.button("Bu Çifti Sil", key=f"del_dpo_{sp['id']}"):
                                delete_curated_dpo_pair(sp["id"])
                                st.toast("DPO çifti silindi.")
                                st.rerun()
            else:
                st.info("Henüz kaydedilmiş DPO çifti yok. İnceleme kuyruğundan veya 'Manuel Altın Çift Ekle' sekmesinden ilk çiftinizi oluşturabilirsiniz.")
