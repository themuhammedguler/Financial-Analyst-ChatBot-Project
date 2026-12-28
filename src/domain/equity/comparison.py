"""BIST Çift Şirket Kıyaslama ve Head-to-Head Rakip Analiz Modülü.

Sanzo Wada — Combination #268 (Deep Slate Olive · Raw Sienna · Nile Blue · Light Brown Drab)
tasarım diliyle iki BIST şirketinin:
1. 5 Boyutlu Finansal Sağlık Dual Radarı (Raw Sienna vs Nile Blue)
2. 100 Bazlı Göreli Fiyat Performans Yarışı (6 Aylık Canlı Piyasa)
3. DuPont & Resmi 2026 KAP Kârlılık / Büyüme Grup Çubuk Grafiği
4. Puan-Puan "Üstün" Kararlı Head-to-Head Yatırım Komitesi Matrisi
bileşenlerini üretir.
"""

from __future__ import annotations

import math
from typing import Dict, Any, Optional, Tuple, List

import pandas as pd
import plotly.graph_objects as go

from src.services.api.schemas import FundamentalReport

# Klasik BIST Sektör Rakip Eşleşmeleri (1-Tık Hızlı Kıyaslama)
PEER_RIVAL_PRESETS: List[Tuple[str, str, str]] = [
    ("Havacılık", "THYAO", "PGSUS"),
    ("Bankacılık", "GARAN", "AKBNK"),
    ("Perakende", "BIMAS", "MGROS"),
    ("Holding", "KCHOL", "SAHOL"),
    ("Otomotiv", "FROTO", "TOASO"),
    ("Demir Çelik", "EREGL", "KRDMD"),
    ("Savunma & Enerji", "ASELS", "TUPRS"),
]

# Sanzo Wada Combination #294 Varsayılan Rakip Renkleri (Apricot Gold · Salvia Blue · Jasper Green)
COLOR_A = "#DF9E5B"
FILL_A = "rgba(200, 135, 70, 0.22)"
COLOR_B = "#88B3CE"
FILL_B = "rgba(136, 179, 206, 0.18)"
COLOR_C = "#5FA885"
FILL_C = "rgba(95, 168, 133, 0.18)"

# 3'lü Sektör Düellosu Hızlı Presetleri
PEER_TRIPLE_PRESETS: List[Tuple[str, str, str, str]] = [
    ("Perakende 3'lü", "BIMAS", "MGROS", "SOKM"),
    ("Havacılık 3'lü", "THYAO", "PGSUS", "TAVHL"),
    ("Bankacılık 3'lü", "GARAN", "AKBNK", "ISCTR"),
]


def _calculate_dimension_score(val_level: str, default: float = 60.0) -> float:
    """Metin tabanlı göstergeleri 0-100 radar skoruna dönüştürür."""
    lowered = str(val_level).lower()
    if any(w in lowered for w in ["artış", "yüksek", "güçlü", "pozitif", "düşük/yönetilebilir"]):
        return 88.0
    if any(w in lowered for w in ["orta", "dengeli", "nötr", "yatay", "yönetilebilir"]):
        return 65.0
    if any(w in lowered for w in ["azalış", "zayıf", "negatif"]):
        return 42.0
    return default


def get_5d_profile_scores(report: FundamentalReport) -> Dict[str, float]:
    """Rapor nesnesinden 5 boyutlu finansal karne skorlarını çıkarır."""
    profitability = _calculate_dimension_score(report.key_metrics.net_profit_margin_trend)

    debt_raw = report.key_metrics.debt_to_equity.lower()
    if "düşük" in debt_raw or "yönetilebilir" in debt_raw:
        financial_health = 90.0
    elif "orta" in debt_raw:
        financial_health = 68.0
    else:
        financial_health = 45.0

    cat_count = len(report.catalysts)
    growth = min(95.0, 50.0 + cat_count * 15.0)
    sentiment = max(10.0, min(95.0, (report.sentiment_score + 1.0) * 45.0 + 10.0))
    risk_count = len(report.risk_factors)
    risk_resilience = max(20.0, 95.0 - risk_count * 12.0)

    return {
        "Kârlılık": profitability,
        "Finansal Sağlık": financial_health,
        "Büyüme Katalizörleri": growth,
        "Piyasa Duygusu": sentiment,
        "Risk Dayanıklılığı": risk_resilience,
    }


def create_comparison_radar_chart(
    report1: FundamentalReport,
    report2: FundamentalReport,
    report3: Optional[FundamentalReport] = None,
) -> go.Figure:
    """
    2 veya 3 şirketin 5 boyutlu finansal profilini yüksek kontrastlı Sanzo Wada #268
    (Raw Sienna · Nile Blue · Sage Green) radarı üzerinde çakıştırır (zoom-kilitli).
    """
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal = get_active_palette()
    ca, cb, cc = pal["series"][0], pal["series"][1], pal["series"][2]
    scores1 = get_5d_profile_scores(report1)
    scores2 = get_5d_profile_scores(report2)

    categories = ["Kârlılık", "Finansal Sağlık", "Büyüme Katalizörleri", "Piyasa Duygusu", "Risk Dayanıklılığı"]
    r_cats = categories + [categories[0]]
    r_vals1 = [scores1[c] for c in categories] + [scores1[categories[0]]]
    r_vals2 = [scores2[c] for c in categories] + [scores2[categories[0]]]

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=r_vals1,
            theta=r_cats,
            fill="toself",
            fillcolor=pal["accent_soft_bg"],
            line=dict(color=ca, width=2.6),
            marker=dict(size=6.5, color=ca),
            name=f"{report1.ticker} ({report1.company_name})",
            hoveron="points",
            hovertemplate=f"<b>{report1.ticker}</b> · %{{theta}}: <b>%{{r:.0f}}/100</b><extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=r_vals2,
            theta=r_cats,
            fill="toself",
            fillcolor=pal["accent_sec_bg"],
            line=dict(color=cb, width=2.6),
            marker=dict(size=6.5, color=cb),
            name=f"{report2.ticker} ({report2.company_name})",
            hoveron="points",
            hovertemplate=f"<b>{report2.ticker}</b> · %{{theta}}: <b>%{{r:.0f}}/100</b><extra></extra>",
        )
    )

    if report3 is not None:
        scores3 = get_5d_profile_scores(report3)
        r_vals3 = [scores3[c] for c in categories] + [scores3[categories[0]]]
        fig.add_trace(
            go.Scatterpolar(
                r=r_vals3,
                theta=r_cats,
                fill="toself",
                fillcolor=FILL_C,
                line=dict(color=cc, width=2.6),
                marker=dict(size=6.5, color=cc),
                name=f"{report3.ticker} ({report3.company_name})",
                hoveron="points",
                hovertemplate=f"<b>{report3.ticker}</b> · %{{theta}}: <b>%{{r:.0f}}/100</b><extra></extra>",
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor=pal["bg_surface"],
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=True,
                ticks="",
                gridcolor=pal["grid_color"],
                linecolor=pal["border_subtle"],
                tickfont=dict(color=pal["text_muted"], size=9),
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color=pal["text_primary"], family="Inter, sans-serif"),
                gridcolor=pal["grid_color"],
                linecolor=pal["border_strong"],
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color=pal["text_primary"]),
        ),
        margin=dict(l=54, r=54, t=24, b=52),
        height=390,
        dragmode=False,
    )
    return apply_wada_plotly_theme(fig, pal)


def create_multi_relative_performance_chart(
    series_list: List[Tuple[str, Optional[pd.DataFrame]]],
) -> Tuple[go.Figure, Dict[str, Optional[float]]]:
    """
    2 veya 3 hissenin 6 aylık kapanış fiyatlarını 100 bazına normalize ederek
    göreli getiri yarışını (Raw Sienna · Nile Blue · Sage Green) çizer.
    """
    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal_r = get_active_palette()
    palette = [pal_r["series"][0], pal_r["series"][1], pal_r["series"][2]]
    fig = go.Figure()
    returns_map: Dict[str, Optional[float]] = {}
    any_plotted = False

    def _norm_series(df: Optional[pd.DataFrame]) -> Optional[pd.Series]:
        if df is None or df.empty or "Close" not in df.columns:
            return None
        s = df["Close"].dropna()
        if len(s) < 2 or float(s.iloc[0]) <= 0:
            return None
        return (s / float(s.iloc[0])) * 100.0

    for idx, (ticker, df) in enumerate(series_list[:3]):
        s = _norm_series(df)
        if s is not None:
            ret_pct = round(float(s.iloc[-1]) - 100.0, 2)
            returns_map[ticker] = ret_pct
            any_plotted = True
            fig.add_trace(
                go.Scatter(
                    x=s.index,
                    y=s.values,
                    mode="lines",
                    name=f"{ticker} (%{ret_pct:+.1f})",
                    line=dict(color=palette[idx % len(palette)], width=2.6),
                    hovertemplate=f"<b>{ticker}</b> · %{{x|%d.%m.%Y}}<br>Endeks: <b>%{{y:.1f}}</b><extra></extra>",
                )
            )
        else:
            returns_map[ticker] = None

    if any_plotted:
        fig.add_hline(y=100.0, line_dash="dot", line_color="rgba(181, 147, 146, 0.45)", line_width=1.2)
    else:
        fig.add_annotation(
            text="Canlı fiyat serisi şu an alınamadı.",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=12.5, color="#9B968D"),
        )

    fig.update_layout(
        title=dict(text="6 Aylık Göreli Getiri Yarışı (Başlangıç = 100)", font=dict(size=13, color=pal_r["text_primary"]), x=0.01, y=0.96),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_r["plot_bg"],
        height=390,
        margin=dict(l=46, r=20, t=58, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11.5, color=pal_r["text_primary"])),
        yaxis=dict(title="Endeks (100 Baz)", fixedrange=True, gridcolor=pal_r["grid_color"]),
        xaxis=dict(fixedrange=True, gridcolor=pal_r["grid_color"]),
        dragmode=False,
        hovermode="x unified",
    )
    return apply_wada_plotly_theme(fig, pal_r), returns_map


def create_relative_performance_chart(
    df_a: Optional[pd.DataFrame],
    df_b: Optional[pd.DataFrame],
    ticker_a: str,
    ticker_b: str,
) -> Tuple[go.Figure, Optional[float], Optional[float]]:
    """
    İki hissenin 6 aylık kapanış fiyatlarını 100 bazına normalize ederek
    göreli getiri yarışını (Raw Sienna vs Nile Blue) çizer.
    Dönüş: (fig, ret_a_pct, ret_b_pct)
    """
    fig, rmap = create_multi_relative_performance_chart([(ticker_a, df_a), (ticker_b, df_b)])
    return fig, rmap.get(ticker_a), rmap.get(ticker_b)


def create_dupont_comparison_bar_chart(
    snap_a: Dict[str, Any],
    snap_b: Dict[str, Any],
    ticker_a: str,
    ticker_b: str,
    snap_c: Optional[Dict[str, Any]] = None,
    ticker_c: Optional[str] = None,
) -> go.Figure:
    """DuPont ROE, Net Marj, FAVÖK Marjı ve YoY büyüme göstergelerini 2 veya 3 şirket için yan yana kıyaslar."""
    metrics = [
        ("ROE (%)", snap_a.get("roe_pct"), snap_b.get("roe_pct"), snap_c.get("roe_pct") if snap_c else None),
        ("Net Kâr Marjı (%)", snap_a.get("net_margin_pct"), snap_b.get("net_margin_pct"), snap_c.get("net_margin_pct") if snap_c else None),
        ("FAVÖK Marjı (%)", snap_a.get("ebitda_margin_pct"), snap_b.get("ebitda_margin_pct"), snap_c.get("ebitda_margin_pct") if snap_c else None),
        ("YoY Hasılat (%)", snap_a.get("yoy_rev_pct"), snap_b.get("yoy_rev_pct"), snap_c.get("yoy_rev_pct") if snap_c else None),
        ("YoY Net Kâr (%)", snap_a.get("yoy_ni_pct"), snap_b.get("yoy_ni_pct"), snap_c.get("yoy_ni_pct") if snap_c else None),
    ]
    labels, vals_a, vals_b, vals_c = [], [], [], []
    for lbl, va, vb, vc in metrics:
        if va is None and vb is None and vc is None:
            continue
        labels.append(lbl)
        vals_a.append(round(float(va), 1) if isinstance(va, (int, float)) else 0.0)
        vals_b.append(round(float(vb), 1) if isinstance(vb, (int, float)) else 0.0)
        if snap_c is not None:
            vals_c.append(round(float(vc), 1) if isinstance(vc, (int, float)) else 0.0)

    all_cmp = vals_a + vals_b + vals_c
    y_min_c = min(0.0, min(all_cmp) * 1.25) if all_cmp else 0.0
    y_max_c = max(5.0, max(all_cmp) * 1.26) if all_cmp else 20.0

    from src.ui.theme import apply_wada_plotly_theme, get_active_palette

    pal_d = get_active_palette()
    ca_d, cb_d, cc_d = pal_d["series"][0], pal_d["series"][1], pal_d["series"][2]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=ticker_a,
            x=labels,
            y=vals_a,
            marker_color=ca_d,
            text=[f"%{v:+.1f}" if "YoY" in l else f"%{v:.1f}" for l, v in zip(labels, vals_a)],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=pal_d["text_primary"], size=10.5),
            hovertemplate=f"<b>{ticker_a}</b> · %{{x}}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=ticker_b,
            x=labels,
            y=vals_b,
            marker_color=cb_d,
            text=[f"%{v:+.1f}" if "YoY" in l else f"%{v:.1f}" for l, v in zip(labels, vals_b)],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=pal_d["text_primary"], size=10.5),
            hovertemplate=f"<b>{ticker_b}</b> · %{{x}}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    if snap_c is not None and ticker_c:
        fig.add_trace(
            go.Bar(
                name=ticker_c,
                x=labels,
                y=vals_c,
                marker_color=cc_d,
                text=[f"%{v:+.1f}" if "YoY" in l else f"%{v:.1f}" for l, v in zip(labels, vals_c)],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=pal_d["text_primary"], size=10.5),
                hovertemplate=f"<b>{ticker_c}</b> · %{{x}}: <b>%{{y:.1f}}%</b><extra></extra>",
            )
        )

    fig.update_layout(
        barmode="group",
        title=dict(text="Kârlılık & Resmi KAP Büyüme Kıyaslaması (%)", font=dict(size=13, color=pal_d["text_primary"]), x=0.01, y=0.96),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_d["plot_bg"],
        height=350,
        margin=dict(l=44, r=20, t=68, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11.5, color=pal_d["text_primary"])),
        yaxis=dict(fixedrange=True, range=[y_min_c, y_max_c], ticksuffix="%", gridcolor=pal_d["grid_color"]),
        xaxis=dict(fixedrange=True),
        dragmode=False,
    )
    return apply_wada_plotly_theme(fig, pal_d)


def extract_company_peer_snapshot(
    ticker: str,
    report: FundamentalReport,
    market_info: Optional[Dict[str, Any]] = None,
    fallback_pe: Optional[float] = None,
    fallback_pb: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Bir şirket için canlı piyasa + resmi KAP master (`kap_financials_master.json`) +
    QuantAgent DuPont/Altman verilerini tek temiz sözlükte toplar; canlı F/K ve PD/DD hesaplar.
    """
    from src.ai.agents.quant_agent import QuantAgent
    from src.domain.financials.kap_xbrl_extractor import load_master_financials

    sym = (ticker or "").upper().replace(".IS", "").strip()
    mkt = market_info or {}
    qa = QuantAgent.get_company_quant_profile(sym)

    master_all = load_master_financials()
    kap = (master_all.get("companies") or {}).get(sym) if isinstance(master_all, dict) else None
    latest_key = kap.get("latest_period") if kap else None
    latest_p = (kap.get("periods") or {}).get(latest_key, {}) if (kap and latest_key) else {}
    lm = latest_p.get("metrics_million_tl") or {}
    lr = latest_p.get("ratios") or {}
    ttm = (kap.get("ttm") or {}) if kap else {}
    acct_std = str((kap or {}).get("accounting_standard") or qa.get("accounting_standard") or "TMS29").upper()

    # Canlı F/K ve PD/DD: Önce doğrudan Canlı Piyasa Değeri ÷ Resmi KAP TTM/Özkaynak
    # (Yahoo Finance'in THYAO/PGSUS gibi USD fonksiyonel şirketlerde USD defter değerini TL fiyatla bölüp
    # 19x gibi hatalı PD/DD üretmesini engeller), KAP yoksa Yahoo / Rapor fallback'e düşer.
    pe_val: Optional[float] = None
    pb_val: Optional[float] = None
    raw_mcap = mkt.get("market_cap")
    if isinstance(raw_mcap, (int, float)) and math.isfinite(float(raw_mcap)) and float(raw_mcap) > 0 and kap:
        mcap_m = float(raw_mcap) / 1e6
        ttm_ni = ttm.get("net_income_million_tl")
        if not (isinstance(ttm_ni, (int, float)) and ttm_ni > 0):
            ann_f = float(latest_p.get("annualize_factor") or 1.0)
            raw_ni = lm.get("net_income")
            if isinstance(raw_ni, (int, float)) and raw_ni > 0:
                ttm_ni = float(raw_ni) * ann_f
        if isinstance(ttm_ni, (int, float)) and ttm_ni > 0:
            c_pe = mcap_m / float(ttm_ni)
            if 0.5 <= c_pe <= 250.0:
                pe_val = round(c_pe, 2)
        eq_m = lm.get("equity") or lm.get("equity_total")
        if isinstance(eq_m, (int, float)) and eq_m > 0:
            c_pb = mcap_m / float(eq_m)
            if 0.1 <= c_pb <= 50.0:
                pb_val = round(c_pb, 2)

    if not (isinstance(pe_val, (int, float)) and pe_val > 0):
        pe_val = mkt.get("pe_ratio")
    if not (isinstance(pb_val, (int, float)) and pb_val > 0):
        pb_val = mkt.get("pb_ratio")
    if not (isinstance(pe_val, (int, float)) and pe_val > 0):
        pe_val = fallback_pe
    if not (isinstance(pb_val, (int, float)) and pb_val > 0):
        pb_val = fallback_pb

    return {
        "ticker": sym,
        "company_name": report.company_name,
        "sector": str((kap or {}).get("sector") or qa.get("sector") or "BIST 100"),
        "accounting_standard": acct_std,
        "latest_period": latest_key or "-",
        "price": mkt.get("current_price"),
        "change_pct": mkt.get("change_pct"),
        "market_cap_str": mkt.get("market_cap_str") or "Veri Yok",
        "rsi_14": mkt.get("rsi_14"),
        "pe_ratio": round(float(pe_val), 2) if isinstance(pe_val, (int, float)) else None,
        "pb_ratio": round(float(pb_val), 2) if isinstance(pb_val, (int, float)) else None,
        "roe_pct": float(qa.get("roe_pct", 0.0)),
        "net_margin_pct": float(qa.get("net_profit_margin_pct", 0.0)),
        "asset_turnover": float(qa.get("asset_turnover", 0.0)),
        "equity_multiplier": float(qa.get("equity_multiplier", 1.0)),
        "z_score": float(qa.get("z_score", 0.0)),
        "z_zone": str(qa.get("zone", "-")),
        "revenue_mlr": (float(lm["revenue"]) / 1000.0) if isinstance(lm.get("revenue"), (int, float)) else None,
        "net_income_mlr": (float(lm["net_income"]) / 1000.0) if isinstance(lm.get("net_income"), (int, float)) else None,
        "equity_mlr": (float(lm["equity"]) / 1000.0) if isinstance(lm.get("equity"), (int, float)) else None,
        "ebitda_margin_pct": lr.get("ebitda_margin_pct"),
        "net_debt_to_ebitda": lr.get("net_debt_to_ebitda"),
        "current_ratio": lr.get("current_ratio"),
        "yoy_rev_pct": lr.get("yoy_revenue_growth_pct"),
        "yoy_ni_pct": lr.get("yoy_net_income_growth_pct"),
        "sentiment_score": float(report.sentiment_score),
        "sentiment_label": report.sentiment_label,
        "margin_trend": report.key_metrics.net_profit_margin_trend,
        "debt_label": report.key_metrics.debt_to_equity,
    }


def build_head_to_head_scoreboard(
    snap_a: Dict[str, Any],
    snap_b: Dict[str, Any],
    ret_6m_a: Optional[float] = None,
    ret_6m_b: Optional[float] = None,
    snap_c: Optional[Dict[str, Any]] = None,
    ret_6m_c: Optional[float] = None,
) -> Dict[str, Any]:
    """
    2 veya 3 şirketi 10 temel & piyasa metriğinde puan-puan yarıştırır, her satır için
    'Üstün' (Kazanan) belirler ve toplam düello skorunu döner.
    """
    ta, tb = snap_a["ticker"], snap_b["ticker"]
    tc = snap_c["ticker"] if snap_c is not None else None
    wins_a, wins_b, wins_c, ties = 0, 0, 0, 0
    rows: List[Dict[str, str]] = []

    def _fmt(v: Any, suffix: str = "", prefix: str = "", signed: bool = False) -> str:
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return "—"
        num = f"{float(v):+.1f}" if signed else f"{float(v):.2f}" if suffix == "x" else f"{float(v):.1f}"
        return f"{prefix}{num}{suffix}"

    def _add_row(
        label: str,
        va: Any,
        vb: Any,
        fmt_a: str,
        fmt_b: str,
        higher_is_better: bool = True,
        tol: float = 0.01,
        vc: Any = None,
        fmt_c: str = "—",
    ) -> None:
        nonlocal wins_a, wins_b, wins_c, ties
        winner = "Eşit"
        candidates: List[Tuple[str, float]] = []
        if isinstance(va, (int, float)) and math.isfinite(float(va)):
            candidates.append((ta, float(va)))
        if isinstance(vb, (int, float)) and math.isfinite(float(vb)):
            candidates.append((tb, float(vb)))
        if tc is not None and isinstance(vc, (int, float)) and math.isfinite(float(vc)):
            candidates.append((tc, float(vc)))

        if len(candidates) >= 2:
            ordered = sorted(candidates, key=lambda x: x[1], reverse=higher_is_better)
            best_t, best_v = ordered[0]
            _, second_v = ordered[1]
            if abs(best_v - second_v) <= tol:
                winner = "Eşit"
                ties += 1
            else:
                winner = best_t
                if best_t == ta:
                    wins_a += 1
                elif best_t == tb:
                    wins_b += 1
                elif tc is not None and best_t == tc:
                    wins_c += 1

        row_dict: Dict[str, str] = {"Finansal Kriter": label, ta: fmt_a, tb: fmt_b}
        if tc is not None:
            row_dict[tc] = fmt_c
        row_dict["Üstün"] = winner
        rows.append(row_dict)

    _add_row(
        "F/K Çarpanı (Düşük = İskontolu)",
        snap_a.get("pe_ratio"), snap_b.get("pe_ratio"),
        _fmt(snap_a.get("pe_ratio"), "x"), _fmt(snap_b.get("pe_ratio"), "x"),
        higher_is_better=False, tol=0.2,
        vc=snap_c.get("pe_ratio") if snap_c else None,
        fmt_c=_fmt(snap_c.get("pe_ratio"), "x") if snap_c else "—",
    )
    _add_row(
        "PD/DD Çarpanı (Düşük = İskontolu)",
        snap_a.get("pb_ratio"), snap_b.get("pb_ratio"),
        _fmt(snap_a.get("pb_ratio"), "x"), _fmt(snap_b.get("pb_ratio"), "x"),
        higher_is_better=False, tol=0.05,
        vc=snap_c.get("pb_ratio") if snap_c else None,
        fmt_c=_fmt(snap_c.get("pb_ratio"), "x") if snap_c else "—",
    )
    _add_row(
        "DuPont Özkaynak Kârlılığı (ROE)",
        snap_a.get("roe_pct"), snap_b.get("roe_pct"),
        _fmt(snap_a.get("roe_pct"), "", "%"), _fmt(snap_b.get("roe_pct"), "", "%"),
        higher_is_better=True, tol=0.3,
        vc=snap_c.get("roe_pct") if snap_c else None,
        fmt_c=_fmt(snap_c.get("roe_pct"), "", "%") if snap_c else "—",
    )
    _add_row(
        "Net Kâr Marjı (TTM)",
        snap_a.get("net_margin_pct"), snap_b.get("net_margin_pct"),
        _fmt(snap_a.get("net_margin_pct"), "", "%"), _fmt(snap_b.get("net_margin_pct"), "", "%"),
        higher_is_better=True, tol=0.3,
        vc=snap_c.get("net_margin_pct") if snap_c else None,
        fmt_c=_fmt(snap_c.get("net_margin_pct"), "", "%") if snap_c else "—",
    )
    _add_row(
        "FAVÖK Marjı (KAP)",
        snap_a.get("ebitda_margin_pct"), snap_b.get("ebitda_margin_pct"),
        _fmt(snap_a.get("ebitda_margin_pct"), "", "%"), _fmt(snap_b.get("ebitda_margin_pct"), "", "%"),
        higher_is_better=True, tol=0.3,
        vc=snap_c.get("ebitda_margin_pct") if snap_c else None,
        fmt_c=_fmt(snap_c.get("ebitda_margin_pct"), "", "%") if snap_c else "—",
    )
    _add_row(
        "Yıllık Hasılat Büyümesi (YoY)",
        snap_a.get("yoy_rev_pct"), snap_b.get("yoy_rev_pct"),
        _fmt(snap_a.get("yoy_rev_pct"), "", "%", True), _fmt(snap_b.get("yoy_rev_pct"), "", "%", True),
        higher_is_better=True, tol=0.5,
        vc=snap_c.get("yoy_rev_pct") if snap_c else None,
        fmt_c=_fmt(snap_c.get("yoy_rev_pct"), "", "%", True) if snap_c else "—",
    )
    _add_row(
        "Yıllık Net Kâr Büyümesi (YoY)",
        snap_a.get("yoy_ni_pct"), snap_b.get("yoy_ni_pct"),
        _fmt(snap_a.get("yoy_ni_pct"), "", "%", True), _fmt(snap_b.get("yoy_ni_pct"), "", "%", True),
        higher_is_better=True, tol=0.5,
        vc=snap_c.get("yoy_ni_pct") if snap_c else None,
        fmt_c=_fmt(snap_c.get("yoy_ni_pct"), "", "%", True) if snap_c else "—",
    )
    _add_row(
        "Net Borç / FAVÖK (Düşük = Sağlam)",
        snap_a.get("net_debt_to_ebitda"), snap_b.get("net_debt_to_ebitda"),
        _fmt(snap_a.get("net_debt_to_ebitda"), "x"), _fmt(snap_b.get("net_debt_to_ebitda"), "x"),
        higher_is_better=False, tol=0.08,
        vc=snap_c.get("net_debt_to_ebitda") if snap_c else None,
        fmt_c=_fmt(snap_c.get("net_debt_to_ebitda"), "x") if snap_c else "—",
    )
    _add_row(
        "Altman Z-Skoru (Sağlamlık)",
        snap_a.get("z_score"), snap_b.get("z_score"),
        f"{snap_a['z_score']:.2f} ({snap_a['z_zone'].split('(')[0].strip()})",
        f"{snap_b['z_score']:.2f} ({snap_b['z_zone'].split('(')[0].strip()})",
        higher_is_better=True, tol=0.08,
        vc=snap_c.get("z_score") if snap_c else None,
        fmt_c=(f"{snap_c['z_score']:.2f} ({snap_c['z_zone'].split('(')[0].strip()})" if snap_c else "—"),
    )
    _add_row(
        "6 Aylık Göreli Borsa Getirisi",
        ret_6m_a, ret_6m_b,
        _fmt(ret_6m_a, "", "%", True), _fmt(ret_6m_b, "", "%", True),
        higher_is_better=True, tol=0.5,
        vc=ret_6m_c,
        fmt_c=_fmt(ret_6m_c, "", "%", True),
    )

    score_pairs = [(ta, wins_a), (tb, wins_b)]
    if tc is not None:
        score_pairs.append((tc, wins_c))
    score_pairs.sort(key=lambda x: x[1], reverse=True)
    if len(score_pairs) >= 2 and score_pairs[0][1] > score_pairs[1][1]:
        overall = score_pairs[0][0]
    else:
        overall = "Berabere"

    return {
        "wins_a": wins_a,
        "wins_b": wins_b,
        "wins_c": wins_c,
        "ties": ties,
        "overall_winner": overall,
        "rows": rows,
    }


def build_peer_duel_llm_prompt(
    snapshots: List[Dict[str, Any]],
    ret_6m_map: Dict[str, Optional[float]],
    scoreboard: Dict[str, Any],
) -> str:
    """2 veya 3 şirket için MG LLM v3.1 objektif düello özeti promptunu doğrulanmış verilerle kurar."""
    tickers = [s["ticker"] for s in snapshots]
    lines: List[str] = [
        f"Kıyaslanan Şirketler: {' vs '.join(tickers)}",
        f"10 Kriterlik Kantitatif Düello Lideri: {scoreboard.get('overall_winner', 'Berabere')}",
        "Doğrulanmış KAP & Canlı Piyasa Verileri:",
    ]
    for s in snapshots:
        tk = s["ticker"]
        pe = f"{s['pe_ratio']:.2f}x" if isinstance(s.get("pe_ratio"), (int, float)) else "N/A"
        pb = f"{s['pb_ratio']:.2f}x" if isinstance(s.get("pb_ratio"), (int, float)) else "N/A"
        r6 = f"%{ret_6m_map[tk]:+.1f}" if isinstance(ret_6m_map.get(tk), (int, float)) else "N/A"
        nd = f"{s['net_debt_to_ebitda']:.2f}x" if isinstance(s.get("net_debt_to_ebitda"), (int, float)) else "N/A"
        lines.append(
            f"- {tk} ({s.get('company_name', tk)} | {s.get('accounting_standard', 'TMS29')} | {s.get('latest_period', '-')}): "
            f"F/K={pe}, PD/DD={pb}, DuPont ROE=%{s.get('roe_pct', 0.0):.1f}, "
            f"Net Marj=%{s.get('net_margin_pct', 0.0):.1f}, Aktif Devir={s.get('asset_turnover', 0.0):.2f}x, "
            f"Kaldıraç={s.get('equity_multiplier', 1.0):.2f}x, Net Borç/FAVÖK={nd}, "
            f"Altman Z={s.get('z_score', 0.0):.2f}, 6A Getiri={r6}."
        )
    return (
        "Aşağıdaki doğrulanmış verilere dayanarak bu hisseleri 4 kısa kurumsal başlıkta objektif olarak kıyasla: "
        "(1) Değerleme İskontosu (F/K ve PD/DD), (2) Kârlılık Kalitesi (TMS 29 Reel ROE / BDDK Nominal ayrımını gözeterek), "
        "(3) Bilanço Sağlamlığı (Altman Z ve Borçluluk), (4) Yatırımcı Profili Özeti (SPK YTD — kişisel al/sat tavsiyesi vermeden). "
        "Bağlamda olmayan hiçbir sayı veya şirket uydurma; ara çarpım hesaplama.\n\n"
        + "\n".join(lines)
    )


def generate_peer_comparison_summary(
    report1: FundamentalReport,
    report2: FundamentalReport,
    metrics1: Optional[Dict[str, Any]] = None,
    metrics2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """İki şirketin karşılaştırma matrisini ve analitik sentezini üretir."""
    scores1 = get_5d_profile_scores(report1)
    scores2 = get_5d_profile_scores(report2)

    total_score1 = sum(scores1.values()) / len(scores1)
    total_score2 = sum(scores2.values()) / len(scores2)

    lead1 = [k for k in scores1 if scores1[k] > scores2[k]]
    lead2 = [k for k in scores2 if scores2[k] > scores1[k]]

    verdict_parts = []
    if lead1:
        verdict_parts.append(f"**{report1.ticker}**, {', '.join(lead1)} alanlarında daha güçlü.")
    if lead2:
        verdict_parts.append(f"**{report2.ticker}**, {', '.join(lead2)} alanlarında öne çıkıyor.")

    verdict_text = " ".join(verdict_parts) if verdict_parts else "İki şirketin genel finansal profili dengeli bir dağılım sergiliyor."

    return {
        "ticker1": report1.ticker,
        "ticker2": report2.ticker,
        "name1": report1.company_name,
        "name2": report2.company_name,
        "score1": round(total_score1, 1),
        "score2": round(total_score2, 1),
        "scores_dict1": scores1,
        "scores_dict2": scores2,
        "lead1": lead1,
        "lead2": lead2,
        "verdict_text": verdict_text,
    }
