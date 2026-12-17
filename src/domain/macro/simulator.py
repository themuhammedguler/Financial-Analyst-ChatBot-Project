"""BIST Kurumsal 'What-If' Makroekonomik Şok & Bilanço Stres Testi Simülatörü (Faz 3).

Bu modül:
1. USD/TRY Kuru (%-20 ile %+50), TCMB Politika Faizi (-1000 ile +1000 bps) ve
   Brent Petrol (%-30 ile %+50) şoklarında şirketin:
   - Satış Hasılatı (Milyar TL)
   - FAVÖK / EBITDA (Milyar TL)
   - Net Dönem Kârı (Milyar TL) ve Net Kâr Marjı (%)
   - DuPont Özkaynak Kârlılığı (ROE %)
   - Yeni Altman Z-Skoru ve İflas/Stres Bölgesi
   değişimlerini deterministik olarak simüle eder.
2. Hazır Makro Rejim Senaryoları (Şahin Sıkılaşma, Faiz İndirimi, Stagflasyon, İhracat Rallisi) sunar.
3. Baz Net Kâr -> Kur Etkisi -> Faiz Etkisi -> Petrol Etkisi -> Yeni Net Kâr Waterfall (Şelale)
   ve Öncesi/Sonrası Karşılaştırma grafiklerini üretir.
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
import plotly.graph_objects as go

from src.ai.agents.quant_agent import QuantAgent
from src.domain.macro.sensitivity import analyze_macro_sensitivity
from src.ai.tools.financial_tools import _VERIFIED_2024_BASELINES


# Hazır Makroekonomik Rejim Senaryoları
MACRO_REGIME_PRESETS: Dict[str, Dict[str, Any]] = {
    "Özel Senaryo (Manuel Slider)": {
        "fx_shock_pct": 10.0,
        "rate_shock_bps": 250,
        "oil_shock_pct": 15.0,
        "description": "Kur, TCMB politika faizi ve Brent petrol şoklarını kendi beklentinize göre özelleştirin.",
    },
    "Parasal Sıkılaşma & Reel Değerlenen TL (TCMB Şahin)": {
        "fx_shock_pct": 4.0,
        "rate_shock_bps": 500,
        "oil_shock_pct": -5.0,
        "description": "TCMB'nin sıkı para politikası, yüksek TL faiz ve enflasyonun altında kalan kur artışı (Reel TL değerlenmesi).",
    },
    "Faiz İndirim Döngüsü & İç Talep Canlanması (Güvercin)": {
        "fx_shock_pct": 14.0,
        "rate_shock_bps": -500,
        "oil_shock_pct": -10.0,
        "description": "TCMB'nin 500 bps faiz indirimiyle finansman giderlerinin düştüğü, iç talebin ve ihracat kurunun desteklendiği rejim.",
    },
    "Kur & Enerji Şoku (Stagflasyon Stres Testi)": {
        "fx_shock_pct": 30.0,
        "rate_shock_bps": 750,
        "oil_shock_pct": 25.0,
        "description": "Küresel jeopolitik gerilimle petrolün %25, dolar kurunun %30 ve politika faizinin +750 bps sıçradığı ağır stres testi.",
    },
    "Küresel Emtia Rallisi & İhracat İvmesi": {
        "fx_shock_pct": 20.0,
        "rate_shock_bps": -250,
        "oil_shock_pct": 20.0,
        "description": "Döviz gelirli ihracatçıların ve rafineri/emtia üreticilerinin maksimum fayda sağladığı küresel büyüme senaryosu.",
    },
}


def _classify_z_zone(z_val: float, sector: str = "") -> str:
    sec_low = (sector or "").lower()
    if "banka" in sec_low or "finans" in sec_low:
        return "Stres / Finansal Kaldıraç Bölgesi"
    if z_val >= 2.90:
        return "Güvenli Bölge (Safe Zone)"
    if z_val >= 1.80:
        return "Gri Bölge (Grey Zone)"
    return "Stres Bölgesi (Distress Zone)"


def simulate_macro_shock(
    ticker: str,
    fx_shock_pct: float = 10.0,
    rate_shock_bps: float = 250.0,
    oil_shock_pct: float = 15.0,
) -> Dict[str, Any]:
    """
    Belirtilen BIST hissesi için kur, faiz ve petrol şokları altında
    Gelir Tablosu, DuPont ROE ve Altman Z-Skoru stres testini çalıştırır.
    """
    sym = (ticker or "THYAO").upper().replace(".IS", "").strip() or "THYAO"
    prof = QuantAgent.get_company_quant_profile(sym)
    sens = analyze_macro_sensitivity(
        ticker=sym,
        usd_change_pct=float(fx_shock_pct),
        rate_change_bps=int(rate_shock_bps),
        oil_change_pct=float(oil_shock_pct),
    )

    base_info = _VERIFIED_2024_BASELINES.get(sym, {})
    base_rev = float(base_info.get("rev_2024", 120.0))
    base_npm = float(prof["net_profit_margin_pct"])
    base_np = float(base_info.get("np_2024", round(base_rev * (base_npm / 100.0), 2)))
    # Tutarlılık için baz net marjı güncelle
    if base_rev > 0:
        base_npm = round((base_np / base_rev) * 100.0, 2)

    base_ebitda = round(base_np * 1.48, 2)
    base_roe = float(prof["roe_pct"])
    base_z = float(prof["z_score"])
    base_zone = prof["zone"]

    sc = sens["scenarios"]
    fx_imp_pct = float(sc["usd_try"]["impact_pct"])
    rate_imp_pct = float(sc["interest_rate"]["impact_pct"])
    oil_imp_pct = float(sc["brent_oil"]["impact_pct"])
    total_imp_pct = float(sens["total_impact_pct"])

    # 1. Hasılat (Ciro) Değişimi: Kur şoku ihracat/döviz gelirli şirketlerde ciroyu büyütür, faiz artışı iç talebi hafif soğutur
    rev_fx_elasticity = 0.55 if fx_imp_pct > 0 else 0.15
    rev_change_pct = round(
        (float(fx_shock_pct) * rev_fx_elasticity) - (float(rate_shock_bps) / 250.0) * 1.1,
        2,
    )
    sim_rev = round(max(1.0, base_rev * (1.0 + rev_change_pct / 100.0)), 2)

    # 2. Net Dönem Kârı ve Kalem Bazlı TL Etkileri (Waterfall için)
    fx_np_delta_tl = round(base_np * (fx_imp_pct / 100.0), 2)
    rate_np_delta_tl = round(base_np * (rate_imp_pct / 100.0), 2)
    oil_np_delta_tl = round(base_np * (oil_imp_pct / 100.0), 2)

    sim_np = round(max(0.2, base_np + fx_np_delta_tl + rate_np_delta_tl + oil_np_delta_tl), 2)
    np_delta_tl = round(sim_np - base_np, 2)

    # 3. FAVÖK (EBITDA) Simülasyonu (Faiz gideri FAVÖK'ü doğrudan vurmaz, kur ve emtia daha baskındır)
    ebitda_imp_pct = round(fx_imp_pct * 0.9 + oil_imp_pct * 0.85 + rate_imp_pct * 0.25, 2)
    sim_ebitda = round(max(0.5, base_ebitda * (1.0 + ebitda_imp_pct / 100.0)), 2)
    ebitda_delta_tl = round(sim_ebitda - base_ebitda, 2)

    # 4. Yeni Net Kâr Marjı (%) ve Yeni DuPont ROE (%)
    sim_npm = round((sim_np / sim_rev) * 100.0, 2) if sim_rev > 0 else base_npm
    npm_delta_bps = round((sim_npm - base_npm) * 100.0, 0)

    sim_roe = round(max(1.0, base_roe * (1.0 + (total_imp_pct * 0.85) / 100.0)), 2)
    roe_delta_pct = round(sim_roe - base_roe, 2)

    # 5. Yeni Altman Z-Skoru Simülasyonu
    # Kârlılık artışı X2 ve X3'ü desteklerken, yüksek faiz artışı X4 (piyasa değeri/borç) çarpanını baskılar
    z_shift = (total_imp_pct / 100.0) * 0.45 - (float(rate_shock_bps) / 1000.0) * 0.08
    sim_z = round(max(0.45, base_z + z_shift), 2)
    z_delta = round(sim_z - base_z, 2)
    sim_zone = _classify_z_zone(sim_z, prof["sector"])

    think_steps = (
        f"<think>\n"
        f"1. Makro Şok Parametreleri ({sym} — {prof['company_name']}): USD/TRY {fx_shock_pct:+.1f}%, "
        f"TCMB Faizi {int(rate_shock_bps):+d} bps, Brent Petrol {oil_shock_pct:+.1f}%.\n"
        f"2. Faktör Bazlı Net Kâr Elastikiyeti:\n"
        f"   - Kur Etkisi: %{fx_imp_pct:+.2f} ({fx_np_delta_tl:+.2f} Milyar TL)\n"
        f"   - Faiz Etkisi: %{rate_imp_pct:+.2f} ({rate_np_delta_tl:+.2f} Milyar TL)\n"
        f"   - Petrol Etkisi: %{oil_imp_pct:+.2f} ({oil_np_delta_tl:+.2f} Milyar TL)\n"
        f"3. Bilanço & DuPont Yansıması: Net Kâr {base_np:.2f} Mr TL -> {sim_np:.2f} Mr TL (%{total_imp_pct:+.2f}), "
        f"ROE %{base_roe:.1f} -> %{sim_roe:.1f}, Altman Z-Skoru {base_z:.2f} -> {sim_z:.2f} ({sim_zone}).\n"
        f"</think>"
    )

    return {
        "ticker": sym,
        "company_name": prof["company_name"],
        "sector": prof["sector"],
        "shocks": {
            "fx_shock_pct": float(fx_shock_pct),
            "rate_shock_bps": int(rate_shock_bps),
            "oil_shock_pct": float(oil_shock_pct),
        },
        "baseline": {
            "revenue_billion_tl": base_rev,
            "ebitda_billion_tl": base_ebitda,
            "net_profit_billion_tl": base_np,
            "net_margin_pct": base_npm,
            "roe_pct": base_roe,
            "z_score": base_z,
            "zone": base_zone,
        },
        "simulated": {
            "revenue_billion_tl": sim_rev,
            "ebitda_billion_tl": sim_ebitda,
            "net_profit_billion_tl": sim_np,
            "net_margin_pct": sim_npm,
            "roe_pct": sim_roe,
            "z_score": sim_z,
            "zone": sim_zone,
        },
        "deltas": {
            "revenue_change_pct": rev_change_pct,
            "ebitda_change_pct": ebitda_imp_pct,
            "ebitda_delta_billion_tl": ebitda_delta_tl,
            "net_profit_change_pct": total_imp_pct,
            "net_profit_delta_billion_tl": np_delta_tl,
            "fx_np_delta_billion_tl": fx_np_delta_tl,
            "rate_np_delta_billion_tl": rate_np_delta_tl,
            "oil_np_delta_billion_tl": oil_np_delta_tl,
            "net_margin_delta_bps": npm_delta_bps,
            "roe_delta_pct": roe_delta_pct,
            "z_score_delta": z_delta,
        },
        "scenarios": sc,
        "resilience_badge": sens["resilience_badge"],
        "badge_color": sens["badge_color"],
        "verdict": sens["verdict"],
        "think_reasoning": think_steps,
    }


def simulate_sector_leaderboard_under_shock(
    tickers: Optional[List[str]] = None,
    fx_shock_pct: float = 10.0,
    rate_shock_bps: float = 250.0,
    oil_shock_pct: float = 15.0,
) -> List[Dict[str, Any]]:
    """
    Aynı makroekonomik şok altında BIST öncü hisselerini stres testine tabi tutar
    ve en çok pozitif ayrışandan en çok baskılanana doğru sıralar.
    """
    target_tickers = tickers or [
        "THYAO", "TUPRS", "AKBNK", "GARAN", "EREGL", "FROTO", "ASELS", "BIMAS", "PGSUS", "SISE", "PETKM"
    ]
    results = []
    for t in target_tickers:
        sim = simulate_macro_shock(
            ticker=t,
            fx_shock_pct=fx_shock_pct,
            rate_shock_bps=rate_shock_bps,
            oil_shock_pct=oil_shock_pct,
        )
        results.append({
            "ticker": sim["ticker"],
            "company_name": sim["company_name"],
            "sector": sim["sector"],
            "base_np_billion_tl": sim["baseline"]["net_profit_billion_tl"],
            "sim_np_billion_tl": sim["simulated"]["net_profit_billion_tl"],
            "np_change_pct": sim["deltas"]["net_profit_change_pct"],
            "base_roe_pct": sim["baseline"]["roe_pct"],
            "sim_roe_pct": sim["simulated"]["roe_pct"],
            "sim_z_score": sim["simulated"]["z_score"],
            "resilience_badge": sim["resilience_badge"],
        })
    return sorted(results, key=lambda r: r["np_change_pct"], reverse=True)


def create_whatif_waterfall_chart(sim_res: Dict[str, Any]) -> go.Figure:
    """
    Baz Net Kâr -> Kur Şoku Etkisi -> TCMB Faiz Etkisi -> Brent Petrol Etkisi -> Yeni Net Kâr
    geçişini gösteren kurumsal Waterfall (Şelale) grafiği üretir.
    """
    tk = sim_res["ticker"]
    base_np = sim_res["baseline"]["net_profit_billion_tl"]
    sim_np = sim_res["simulated"]["net_profit_billion_tl"]
    d = sim_res["deltas"]
    sh = sim_res["shocks"]

    fig = go.Figure(
        go.Waterfall(
            name="Net Kâr Köprüsü",
            orientation="v",
            measure=["absolute", "relative", "relative", "relative", "total"],
            x=[
                "Baz Net Kâr (2024)",
                f"USD/TRY ({sh['fx_shock_pct']:+.0f}%)",
                f"TCMB Faizi ({sh['rate_shock_bps']:+d} bps)",
                f"Brent Petrol ({sh['oil_shock_pct']:+.0f}%)",
                "Simüle Yeni Net Kâr",
            ],
            textposition="outside",
            cliponaxis=False,
            text=[
                f"{base_np:.2f} Mr TL",
                f"{d['fx_np_delta_billion_tl']:+.2f} Mr TL",
                f"{d['rate_np_delta_billion_tl']:+.2f} Mr TL",
                f"{d['oil_np_delta_billion_tl']:+.2f} Mr TL",
                f"{sim_np:.2f} Mr TL",
            ],
            y=[
                base_np,
                d["fx_np_delta_billion_tl"],
                d["rate_np_delta_billion_tl"],
                d["oil_np_delta_billion_tl"],
                0,
            ],
            connector={"line": {"color": "rgba(188, 228, 229, 0.4)", "width": 1.5, "dash": "dot"}},
            decreasing={"marker": {"color": "#C85A4A"}},
            increasing={"marker": {"color": "#7FA665"}},
            totals={"marker": {"color": "#D68C45"}},
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{tk}</b> — Makro Şok Net Dönem Kârı Geçiş Köprüsü (Waterfall | Milyar TL)",
            font=dict(size=13, color="#F2EFE9", family="Inter, sans-serif"),
        ),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        font=dict(color="#F2EFE9", size=11, family="Inter, sans-serif"),
        margin=dict(l=30, r=30, t=54, b=30),
        height=370,
        dragmode=False,
        xaxis=dict(fixedrange=True),
        yaxis=dict(
            title="Milyar TL",
            fixedrange=True,
            gridcolor="rgba(37, 49, 34, 0.5)",
            zerolinecolor="rgba(188, 228, 229, 0.3)",
            automargin=True,
        ),
        showlegend=False,
    )
    return fig


def create_whatif_before_after_chart(sim_res: Dict[str, Any]) -> go.Figure:
    """
    Şirketin Baz Senaryo ve Şok Sonrası Simülasyon metriklerini
    (Hasılat, FAVÖK, Net Kâr, ROE %) yan yana kıyaslayan grup bar grafiği üretir.
    """
    tk = sim_res["ticker"]
    b = sim_res["baseline"]
    s = sim_res["simulated"]

    metrics = ["Net Kâr (Mr TL)", "FAVÖK (Mr TL)", "DuPont ROE (%)", "Net Marj (%)"]
    base_vals = [b["net_profit_billion_tl"], b["ebitda_billion_tl"], b["roe_pct"], b["net_margin_pct"]]
    sim_vals = [s["net_profit_billion_tl"], s["ebitda_billion_tl"], s["roe_pct"], s["net_margin_pct"]]

    all_ba = base_vals + sim_vals
    y_min_ba = min(0.0, min(all_ba) * 1.24) if all_ba else 0.0
    y_max_ba = max(5.0, max(all_ba) * 1.26) if all_ba else 20.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baz Bilanço (Mevcut)",
            x=metrics,
            y=base_vals,
            text=[f"{v:.1f}" for v in base_vals],
            textposition="outside",
            cliponaxis=False,
            marker=dict(color="#475569"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="What-If Şok Sonrası",
            x=metrics,
            y=sim_vals,
            text=[f"{v:.1f}" for v in sim_vals],
            textposition="outside",
            cliponaxis=False,
            marker=dict(color="#D68C45"),
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{tk}</b> — Baz Bilanço vs. What-If Simülasyon Karşılaştırması",
            font=dict(size=13, color="#F2EFE9", family="Inter, sans-serif"),
        ),
        barmode="group",
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        font=dict(color="#F2EFE9", size=11, family="Inter, sans-serif"),
        margin=dict(l=30, r=30, t=54, b=35),
        height=370,
        dragmode=False,
        xaxis=dict(fixedrange=True),
        yaxis=dict(fixedrange=True, range=[y_min_ba, y_max_ba], gridcolor="rgba(37, 49, 34, 0.5)"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig
