"""BIST Bloomberg Terminali 2.0 Görselleştirme Motoru (Spider Chart & DuPont Sankey).

Bu modül:
1. 5 Eksenli Kantitatif Finansal Sağlık Radarı (Tekil, İkili Düello ve Üçlü Sektör Triadı)
2. İnteraktif DuPont 3-Aşamalı Nakit & Kârlılık Sankey Akış Şeması (Hasılat -> Net Kâr -> ROA -> ROE)
3. Sohbet yanıtlarından otomatik hisse ve kıyaslama tespit edici yardımcı fonksiyonları içerir.
"""

from __future__ import annotations

import re
from typing import List, Dict, Any, Tuple, Optional
import plotly.graph_objects as go

from src.ai.agents.quant_agent import QuantAgent
from src.core.config import TICKER_TO_COMPANY
from src.ai.tools.financial_tools import _VERIFIED_2024_BASELINES


# Sanzo Wada — Combination #268 Renk Paleti (Raw Sienna · Nile Blue · Olive Sage · Light Brown Drab)
NEON_PALETTE = [
    {"line": "#D68C45", "fill": "rgba(187, 113, 37, 0.22)"},
    {"line": "#BCE4E5", "fill": "rgba(188, 228, 229, 0.18)"},
    {"line": "#A3C586", "fill": "rgba(127, 166, 101, 0.20)"},
    {"line": "#B59392", "fill": "rgba(181, 147, 146, 0.20)"},
]


def compute_5d_quant_scores(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Şirketin deterministik QuantAgent profilini [0, 100] ölçeğinde
    5 kantitatif radar eksenine dönüştürür.
    """
    roe = float(profile.get("roe_pct", 18.0))
    npm = float(profile.get("net_profit_margin_pct", 10.0))
    ato = float(profile.get("asset_turnover", 0.85))
    em = float(profile.get("equity_multiplier", 2.2))
    z_val = float(profile.get("z_score", 2.4))
    sector = str(profile.get("sector", "")).lower()

    # 1. Özkaynak Kârlılığı (ROE %50+ -> 98 puan)
    roe_score = max(15.0, min(98.0, (roe / 52.0) * 95.0 + 10.0))

    # 2. Net Marj Gücü (Perakende için %6 yüksekken, banka/sanayi için %25 yüksek)
    if "perakende" in sector or "gıda" in sector or ato > 2.0:
        margin_score = max(20.0, min(96.0, (npm / 6.5) * 85.0 + 15.0))
    else:
        margin_score = max(20.0, min(96.0, (npm / 28.0) * 82.0 + 18.0))

    # 3. Aktif Devir Verimliliği (Bankalar için 0.13x yüksekken sanayi/perakende için 1.5x-3.5x)
    if "banka" in sector or "finans" in sector or em > 7.5:
        turnover_score = max(25.0, min(94.0, (ato / 0.15) * 80.0 + 15.0))
    else:
        turnover_score = max(25.0, min(96.0, min(1.0, ato / 2.8) * 75.0 + 22.0))

    # 4. Kaldıraç Güvenliği (Düşük/muhafazakar kaldıraç = yüksek güvenlik puanı)
    if "banka" in sector or "finans" in sector or em > 7.5:
        leverage_safety = max(25.0, min(92.0, 100.0 - ((em - 8.0) / 8.0) * 45.0))
    else:
        leverage_safety = max(20.0, min(96.0, 105.0 - (em * 18.0)))

    # 5. Altman Z Dayanıklılığı (Z >= 3.5 -> 95+ puan)
    z_score_norm = max(20.0, min(98.0, (z_val / 4.2) * 85.0 + 15.0))

    return {
        "Özkaynak Kârlılığı (ROE)": round(roe_score, 1),
        "Net Marj Gücü": round(margin_score, 1),
        "Aktif Devir Hızı": round(turnover_score, 1),
        "Kaldıraç Güvenliği": round(leverage_safety, 1),
        "Altman Z Dayanıklılığı": round(z_score_norm, 1),
    }


def create_quant_spider_chart(tickers: List[str]) -> go.Figure:
    """
    1, 2 veya 3+ BIST şirketinin 5 eksenli kantitatif finansal sağlık radarını
    (Spider Chart) neon kurumsal temayla üretir.
    """
    clean_tickers: List[str] = []
    for t in tickers:
        s = (t or "").upper().replace(".IS", "").strip()
        if s and s not in clean_tickers:
            clean_tickers.append(s)
    if not clean_tickers:
        clean_tickers = ["THYAO"]

    categories = [
        "Özkaynak Kârlılığı (ROE)",
        "Net Marj Gücü",
        "Aktif Devir Hızı",
        "Kaldıraç Güvenliği",
        "Altman Z Dayanıklılığı",
    ]
    r_cats = categories + [categories[0]]

    fig = go.Figure()

    for idx, sym in enumerate(clean_tickers[:4]):
        prof = QuantAgent.get_company_quant_profile(sym)
        scores = compute_5d_quant_scores(prof)
        r_vals = [scores[c] for c in categories] + [scores[categories[0]]]
        palette = NEON_PALETTE[idx % len(NEON_PALETTE)]

        hover_text = (
            f"<b>{sym} ({prof['company_name']})</b><br>"
            f"ROE: %{prof['roe_pct']:.1f} | Net Marj: %{prof['net_profit_margin_pct']:.1f}<br>"
            f"Devir: {prof['asset_turnover']:.2f}x | Kaldıraç: {prof['equity_multiplier']:.2f}x<br>"
            f"Altman Z: {prof['z_score']:.2f} ({prof['zone']})"
        )

        fig.add_trace(
            go.Scatterpolar(
                r=r_vals,
                theta=r_cats,
                fill="toself",
                fillcolor=palette["fill"],
                line=dict(color=palette["line"], width=2.6),
                marker=dict(size=6, color=palette["line"]),
                name=f"{sym} (ROE %{prof['roe_pct']:.1f} | Z: {prof['z_score']:.2f})",
                hoveron="points",
                hovertemplate=hover_text + "<extra></extra>",
                hoverlabel=dict(bgcolor="#1A2219", bordercolor=palette["line"], font=dict(color="#F2EFE9", size=12)),
            )
        )

    title_str = " vs ".join(clean_tickers[:4])
    fig.update_layout(
        title=dict(
            text=f"<b>{title_str}</b> — 5 Eksenli Kantitatif Finansal Sağlık Radarı",
            font=dict(size=13.5, color="#F2EFE9", family="Inter, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        polar=dict(
            bgcolor="#161C15",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=True,
                ticks="",
                gridcolor="rgba(187, 113, 37, 0.16)",
                linecolor="rgba(187, 113, 37, 0.22)",
                tickfont=dict(color="#7D7870", size=9),
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color="#E5E0D7", family="Inter, sans-serif"),
                gridcolor="rgba(187, 113, 37, 0.16)",
                linecolor="rgba(187, 113, 37, 0.25)",
            ),
        ),
        paper_bgcolor="#111611",
        plot_bgcolor="#111611",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color="#F2EFE9"),
            bgcolor="rgba(13, 20, 34, 0.7)",
            bordercolor="#2D392A",
            borderwidth=1,
        ),
        margin=dict(l=55, r=55, t=48, b=58),
        height=420,
    )
    return fig


def create_dupont_sankey_chart(ticker: str) -> go.Figure:
    """
    Şirketin Satış Hasılatından başlayarak Maliyetler, Faaliyet Kârı, Net Dönem Kârı,
    Aktif Devir Hızı ve Finansal Kaldıraç üzerinden Özkaynak Kârlılığına (ROE)
    uzanan interaktif DuPont Sankey Akış Şemasını üretir.
    """
    sym = (ticker or "THYAO").upper().replace(".IS", "").strip()
    prof = QuantAgent.get_company_quant_profile(sym)

    npm = max(2.0, float(prof["net_profit_margin_pct"]))
    ato = max(0.1, float(prof["asset_turnover"]))
    em = max(1.0, float(prof["equity_multiplier"]))
    roe = max(2.0, float(prof["roe_pct"]))
    roa = round(npm * ato, 2)

    base_info = _VERIFIED_2024_BASELINES.get(sym, {})
    rev_billion = float(base_info.get("rev_2024", 100.0))
    net_profit_billion = round(rev_billion * (npm / 100.0), 1)
    ebit_margin_pct = min(45.0, round(npm * 1.45, 1))
    ebit_billion = round(rev_billion * (ebit_margin_pct / 100.0), 1)
    cogs_opex_billion = round(max(1.0, rev_billion - ebit_billion), 1)
    tax_fin_billion = round(max(0.5, ebit_billion - net_profit_billion), 1)

    labels = [
        f"Toplam Hasılat\n({rev_billion:.1f} Mr TL | %100)",
        f"Satış Maliyeti & OpEx\n({cogs_opex_billion:.1f} Mr TL)",
        f"Esas Faaliyet Kârı (EBIT)\n({ebit_billion:.1f} Mr TL | %{ebit_margin_pct:.1f})",
        f"Finansman & Vergi\n({tax_fin_billion:.1f} Mr TL)",
        f"Net Dönem Kârı\n({net_profit_billion:.1f} Mr TL | Marj %{npm:.1f})",
        f"Aktif Karlılığı (ROA)\n(Devir {ato:.2f}x -> ROA %{roa:.1f})",
        f"Özkaynak Kârlılığı (ROE)\n(Kaldıraç {em:.2f}x -> ROE %{roe:.1f})",
    ]

    node_colors = [
        "#D68C45",  # 0: Hasılat
        "#475569",  # 1: Maliyet & OpEx
        "#BB7125",  # 2: Faaliyet Kârı
        "#7D7870",  # 3: Finansman & Vergi
        "#7FA665",  # 4: Net Kâr
        "#D49B4B",  # 5: ROA
        "#B59392",  # 6: ROE
    ]

    # Sankey akış ağırlıkları (görsel denge için yüzdesel ölçekli)
    ebit_flow = max(18.0, ebit_margin_pct)
    cogs_flow = max(25.0, 100.0 - ebit_flow)
    np_flow = max(12.0, npm * 1.2)
    tax_flow = max(6.0, ebit_flow - np_flow)
    roa_flow = max(15.0, np_flow * min(2.2, max(0.8, ato)))
    roe_flow = max(20.0, roa_flow * min(2.5, max(1.1, em / 2.0)))

    sources = [0, 0, 2, 2, 4, 5]
    targets = [1, 2, 3, 4, 5, 6]
    values = [
        round(cogs_flow, 1),
        round(ebit_flow, 1),
        round(tax_flow, 1),
        round(np_flow, 1),
        round(roa_flow, 1),
        round(roe_flow, 1),
    ]
    link_colors = [
        "rgba(100, 116, 139, 0.25)",
        "rgba(187, 113, 37, 0.38)",
        "rgba(188, 228, 229, 0.25)",
        "rgba(127, 166, 101, 0.45)",
        "rgba(212, 155, 75, 0.45)",
        "rgba(181, 147, 146, 0.50)",
    ]

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node=dict(
                    pad=18,
                    thickness=20,
                    line=dict(color="#1A2219", width=1.5),
                    label=labels,
                    color=node_colors,
                ),
                link=dict(
                    source=sources,
                    target=targets,
                    value=values,
                    color=link_colors,
                ),
            )
        ]
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{sym} ({prof['company_name']})</b> — DuPont 3-Aşamalı Gelir & ROE Akış Diyagramı (Sankey)",
            font=dict(size=13, color="#F2EFE9", family="Inter, sans-serif"),
        ),
        font=dict(size=11, color="#F2EFE9", family="Inter, sans-serif"),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        margin=dict(l=20, r=20, t=45, b=20),
        height=340,
    )
    return fig


def detect_visualizable_tickers_from_text(
    text: str,
    fallback_ticker: str = "THYAO",
) -> Tuple[List[str], bool]:
    """
    Sohbet yanıtı içinde geçen BIST hisse kodlarını ve yanıtın bir
    şirket kıyaslaması / DuPont analizi olup olmadığını tespit eder.
    Döner: (detected_tickers, should_render_visuals)
    """
    if not text or len(text) < 80:
        return [], False

    lower_txt = text.lower()
    has_fin_keywords = any(
        k in lower_txt
        for k in (
            "dupont",
            "özkaynak kârlılığı",
            "roe",
            "altman",
            "z-skoru",
            "z skoru",
            "net kâr marjı",
            "aktif devir",
            "finansal kaldıraç",
            "kıyaslama",
            "karşılaştırma",
        )
    )
    if not has_fin_keywords:
        return [], False

    found: List[str] = []
    # Önce büyük harfli tam BIST ticker eşleşmelerini bul
    for ticker in TICKER_TO_COMPANY.keys():
        if re.search(rf"\b{re.escape(ticker)}\b", text):
            if ticker not in found:
                found.append(ticker)

    # Eğer ticker kodu doğrudan geçmiyorsa şirket adına bak
    if not found:
        for ticker, comp_name in TICKER_TO_COMPANY.items():
            if comp_name.lower() in lower_txt:
                if ticker not in found:
                    found.append(ticker)

    if not found and fallback_ticker and fallback_ticker != "BIST":
        found = [fallback_ticker]

    return found[:4], len(found) >= 1


# ==============================================================================
# TEFAS YATIRIM FONLARI KURUMSAL GÖRSELLEŞTİRMELERİ
# ==============================================================================

def detect_visualizable_fund_codes_from_text(text: str) -> Tuple[List[str], bool]:
    """Sohbet yanıtında TEFAS fon kodları (AFA, AFT, AFV, GRT vb.) geçiyorsa görselleştirme tetikler."""
    if not text or len(text) < 40:
        return [], False
    from src.data_providers.fund_data import detect_fund_codes_from_text

    codes = detect_fund_codes_from_text(text)
    return codes[:5], len(codes) >= 1


_FUND_NEON_PALETTE = [
    ("#D68C45", "rgba(187, 113, 37, 0.22)"),
    ("#BCE4E5", "rgba(188, 228, 229, 0.18)"),
    ("#A3C586", "rgba(127, 166, 101, 0.20)"),
    ("#B59392", "rgba(181, 147, 146, 0.20)"),
    ("#C85A4A", "rgba(200, 90, 74, 0.18)"),
]


def create_fund_spider_chart(fund_codes: List[str]) -> go.Figure:
    """
    1 veya daha fazla TEFAS fonunu 5 kurumsal eksende karşılaştıran Radar (Spider) Grafiği:
      1. Net Getiri Gücü (Stopaj sonrası 1Y net)
      2. Sharpe Verimliliği (Risk-ayarlı getiri)
      3. Drawdown Dayanıklılığı (Maksimum düşüş koruması)
      4. Maliyet & Vergi Avantajı (Yönetim ücreti + stopaj)
      5. Çeşitlendirme Katkısı
    """
    from src.ai.agents.fund_agent import FundQuantAgent

    axes_labels = [
        "Net Getiri Gücü",
        "Sharpe Verimliliği",
        "Drawdown Dayanıklılığı",
        "Maliyet & Vergi Avantajı",
        "Çeşitlendirme Katkısı",
    ]
    closed_axes = axes_labels + [axes_labels[0]]

    fig = go.Figure()
    valid_codes: List[str] = []

    for idx, raw_code in enumerate(fund_codes[:5]):
        code = str(raw_code).upper().strip()
        if not code or code in valid_codes:
            continue
        try:
            prof = FundQuantAgent.get_fund_quant_profile(code, allow_live_tefas=False)
        except Exception:
            continue
        valid_codes.append(code)
        scores = prof.get("radar_scores", {})
        vals = [float(scores.get(ax, 50.0)) for ax in axes_labels]
        closed_vals = vals + [vals[0]]

        line_color, fill_color = _FUND_NEON_PALETTE[idx % len(_FUND_NEON_PALETTE)]
        fig.add_trace(
            go.Scatterpolar(
                r=closed_vals,
                theta=closed_axes,
                fill="toself",
                fillcolor=fill_color,
                line=dict(color=line_color, width=2.6),
                marker=dict(size=6, color=line_color),
                name=f"{code} ({prof['category']})",
                hoveron="points",
                hoverlabel=dict(bgcolor="#1A2219", bordercolor=line_color, font=dict(color="#F2EFE9", size=12)),
                hovertemplate=(
                    f"<b>{code} — {prof['name']}</b><br>"
                    "%{theta}: <b>%{r:.1f} / 100</b><br>"
                    f"1Y Net (Stopaj Sonrası): %{prof['net_after_stopaj_1y_pct']:.1f}<br>"
                    f"Sharpe: {prof['sharpe_ratio']:.2f} | MDD: %{prof['max_drawdown_pct']:.1f}"
                    "<extra></extra>"
                ),
            )
        )

    title_str = " vs ".join(valid_codes) if len(valid_codes) > 1 else (valid_codes[0] if valid_codes else "TEFAS")
    fig.update_layout(
        title=dict(
            text=f"<b>{title_str}</b> — 5 Eksenli Kurumsal TEFAS Fon Performans Radarı",
            font=dict(size=14, color="#F2EFE9", family="Inter, sans-serif"),
            x=0.02,
        ),
        polar=dict(
            bgcolor="#161C15",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[20, 40, 60, 80, 100],
                tickfont=dict(color="#7D7870", size=10),
                gridcolor="#2D392A",
                linecolor="#2D392A",
            ),
            angularaxis=dict(
                tickfont=dict(color="#CFCAC0", size=11, family="Inter, sans-serif"),
                gridcolor="#2D392A",
                linecolor="#3E4E3A",
            ),
        ),
        paper_bgcolor="#111611",
        plot_bgcolor="#111611",
        font=dict(color="#F2EFE9", family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#E5E0D7"),
            bgcolor="rgba(13, 20, 34, 0.85)",
            bordercolor="#2D392A",
            borderwidth=1,
        ),
        margin=dict(l=55, r=55, t=48, b=64),
        height=430,
    )
    return fig


def create_fund_comparison_charts(fund_codes: List[str]) -> Tuple[go.Figure, go.Figure, go.Figure]:
    """
    Seçilen TEFAS fonları için 3 kurumsal grafik üretir:
      1. Baz 100 Normalize Kümülatif Getiri Eğrisi (1 Yıl)
      2. Sualtı Maksimum Düşüş (Underwater Drawdown) Grafiği
      3. Fonlar Arası Korelasyon Matrisi Isı Haritası (Heatmap)
    """
    from src.ai.agents.fund_agent import FundQuantAgent

    comp = FundQuantAgent.compare_funds_quant(fund_codes, allow_live_tefas=False)
    valid = comp["codes"]

    fig_growth = go.Figure()
    fig_dd = go.Figure()

    for idx, code in enumerate(valid):
        prof = comp["profiles"][code]
        series = prof.get("series", [])
        if not series:
            continue
        dates = [p["date"] for p in series]
        prices = [float(p["price"]) for p in series]
        base_px = prices[0] if prices[0] > 0 else 1.0
        norm_100 = [round((px / base_px) * 100.0, 2) for px in prices]

        # Underwater Drawdown serisi (%)
        peak = prices[0]
        dd_series = []
        for px in prices:
            if px > peak:
                peak = px
            dd_series.append(round(((px - peak) / peak) * 100.0, 2))

        line_color, fill_color = _FUND_NEON_PALETTE[idx % len(_FUND_NEON_PALETTE)]
        fig_growth.add_trace(
            go.Scatter(
                x=dates,
                y=norm_100,
                mode="lines",
                name=f"{code} (1Y: +%{prof['returns_tl']['1y']:.1f})",
                line=dict(color=line_color, width=2.4),
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=dates,
                y=dd_series,
                mode="lines",
                fill="tozeroy",
                fillcolor=fill_color,
                name=f"{code} (MDD: %{prof['max_drawdown_pct']:.1f})",
                line=dict(color=line_color, width=1.8),
            )
        )

    fig_growth.update_layout(
        title=dict(text="Baz 100 Kümülatif Getiri Kıyaslaması (TL)", font=dict(size=13, color="# F8FAFC")),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        font=dict(color="#E5E0D7", size=11),
        xaxis=dict(gridcolor="#2D392A"),
        yaxis=dict(title="Baz 100 Değer", gridcolor="#2D392A"),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(l=45, r=20, t=42, b=55),
        height=360,
    )
    fig_dd.update_layout(
        title=dict(text="Sualtı Düşüş (Underwater Drawdown %) Analizi", font=dict(size=13, color="# F8FAFC")),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        font=dict(color="#E5E0D7", size=11),
        xaxis=dict(gridcolor="#2D392A"),
        yaxis=dict(title="Tepeden Düşüş (%)", gridcolor="#2D392A"),
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
        margin=dict(l=45, r=20, t=42, b=55),
        height=340,
    )

    # Korelasyon Matrisi Isı Haritası
    corr_map = comp.get("correlation_matrix", {})
    z_vals = [[corr_map.get(r, {}).get(c, 0.0) for c in valid] for r in valid]
    text_vals = [[f"{val:.2f}" for val in row] for row in z_vals]
    fig_corr = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=valid,
            y=valid,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(color="#F2EFE9", size=12),
            colorscale=[[0.0, "#0F766E"], [0.5, "#2D392A"], [0.8, "#D49B4B"], [1.0, "#C85A4A"]],
            zmin=-0.2,
            zmax=1.0,
            colorbar=dict(title="r", tickfont=dict(color="#CFCAC0")),
        )
    )
    fig_corr.update_layout(
        title=dict(text="Fonlar Arası Korelasyon & Örtüşme Matrisi (r ≥ 0.80 = Yüksek Örtüşme)", font=dict(size=13, color="# F8FAFC")),
        paper_bgcolor="#111611",
        plot_bgcolor="#161C15",
        font=dict(color="#E5E0D7", size=11),
        margin=dict(l=45, r=20, t=45, b=40),
        height=340,
    )
    return fig_growth, fig_dd, fig_corr
