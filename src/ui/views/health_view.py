"""Hafif `?mode=health` ControlCenter Tanılama Görünümü (Zero-RAG, Zero-GPU-Wakeup)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.services.observability.health_contract import build_health_payload, build_observability_summary


def render_health_diagnostic_view() -> None:
    """Ağır RAG/UI yüklemeden anında ControlCenter sözleşmesini ve bileşen sağlığını render eder."""
    hc = build_health_payload(include_live_checks=False)
    obs = build_observability_summary(window_days=7)
    summary = hc["summary"]

    st.title("Financial Analyst ChatBot — ControlCenter Health & Telemetry")
    st.caption(
        f"Servis: {hc['service']} | Sürüm: {hc['version']} | "
        f"Durum: {hc['status'].upper()} | Zaman (UTC): {hc['checked_at']}"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Genel Durum", hc["status"].upper())
    c2.metric("Sağlıklı Bileşen", f"{summary['healthy']} / {summary['total']}", f"%{summary['health_score_pct']}")
    c3.metric("KAP XBRL Kapsamı", f"{int(hc['metrics'].get('kap_xbrl_companies', 0))} Şirket")
    c4.metric("7G Toplam Sorgu", f"{obs['total_requests']}", f"P95: {obs['p95_latency_ms']} ms")

    st.dataframe(pd.DataFrame(hc["components"]), use_container_width=True, hide_index=True)
    with st.expander("ControlCenter Ham JSON Sözleşmesi (/health)", expanded=True):
        st.json(hc)
    with st.expander("Zero-PII Gözlemlenebilirlik Özeti (/api/v1/observability/summary)", expanded=False):
        st.json(obs)
