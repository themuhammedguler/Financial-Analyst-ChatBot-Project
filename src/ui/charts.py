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
from src.ui.theme import apply_wada_plotly_theme, get_active_palette


# Sanzo Wada — Combination #294 Varsayılan Radar Renk Paleti (Apricot Gold · Salvia Blue · Jasper Green · Mineral Drab)
NEON_PALETTE = [
    {"line": "#DF9E5B", "fill": "rgba(200, 135, 70, 0.22)"},
    {"line": "#88B3CE", "fill": "rgba(136, 179, 206, 0.18)"},
    {"line": "#5FA885", "fill": "rgba(95, 168, 133, 0.20)"},
    {"line": "#B89B96", "fill": "rgba(184, 155, 150, 0.20)"},
]


def _get_dynamic_radar_palette() -> List[Tuple[str, str]]:
    pal = get_active_palette()
    ser = pal["series"]
    return [
        (ser[0], pal["accent_soft_bg"]),
        (ser[1], pal["accent_sec_bg"]),
        (ser[2], "rgba(95, 168, 133, 0.18)"),
        (ser[3], "rgba(184, 155, 150, 0.18)"),
        (ser[4], "rgba(217, 164, 78, 0.18)"),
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

    pal_active = get_active_palette()
    dyn_pairs = _get_dynamic_radar_palette()
    fig = go.Figure()

    for idx, sym in enumerate(clean_tickers[:4]):
        prof = QuantAgent.get_company_quant_profile(sym)
        scores = compute_5d_quant_scores(prof)
        r_vals = [scores[c] for c in categories] + [scores[categories[0]]]
        line_c, fill_c = dyn_pairs[idx % len(dyn_pairs)]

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
                fillcolor=fill_c,
                line=dict(color=line_c, width=2.6),
                marker=dict(size=6, color=line_c),
                name=f"{sym} (ROE %{prof['roe_pct']:.1f} | Z: {prof['z_score']:.2f})",
                hoveron="points",
                hovertemplate=hover_text + "<extra></extra>",
                hoverlabel=dict(bgcolor=pal_active["hover_bg"], bordercolor=line_c, font=dict(color=pal_active["text_primary"], size=12)),
            )
        )

    title_str = " vs ".join(clean_tickers[:4])
    fig.update_layout(
        title=dict(
            text=f"<b>{title_str}</b> — 5 Eksenli Kantitatif Finansal Sağlık Radarı",
            font=dict(size=13.5, color=pal_active["text_primary"], family="Inter, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        polar=dict(
            bgcolor=pal_active["bg_surface"],
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                showticklabels=True,
                ticks="",
                gridcolor=pal_active["grid_color"],
                linecolor=pal_active["border_subtle"],
                tickfont=dict(color=pal_active["text_muted"], size=9),
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color=pal_active["text_primary"], family="Inter, sans-serif"),
                gridcolor=pal_active["grid_color"],
                linecolor=pal_active["border_strong"],
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color=pal_active["text_primary"]),
            bgcolor="rgba(0,0,0,0)",
            bordercolor=pal_active["border_subtle"],
            borderwidth=1,
        ),
        margin=dict(l=55, r=55, t=48, b=58),
        height=420,
    )
    return apply_wada_plotly_theme(fig, pal_active)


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

    pal_s = get_active_palette()
    node_colors = [
        pal_s["accent_hover"],
        "#475569",
        pal_s["accent_primary"],
        pal_s["text_muted"],
        pal_s["semantic_pos"],
        pal_s["semantic_warn"],
        pal_s["accent_secondary"],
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
                    line=dict(color=pal_s["bg_surface"], width=1.5),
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
            font=dict(size=13, color=pal_s["text_primary"], family="Inter, sans-serif"),
        ),
        font=dict(size=11, color=pal_s["text_primary"], family="Inter, sans-serif"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_s["bg_surface"],
        margin=dict(l=20, r=20, t=45, b=20),
        height=340,
    )
    return apply_wada_plotly_theme(fig, pal_s)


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
    ("#DF9E5B", "rgba(200, 135, 70, 0.22)"),
    ("#88B3CE", "rgba(136, 179, 206, 0.18)"),
    ("#5FA885", "rgba(95, 168, 133, 0.20)"),
    ("#B89B96", "rgba(184, 155, 150, 0.20)"),
    ("#CF6056", "rgba(207, 96, 86, 0.18)"),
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

    pal_f = get_active_palette()
    dyn_f_pairs = _get_dynamic_radar_palette()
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

        line_color, fill_color = dyn_f_pairs[idx % len(dyn_f_pairs)]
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
                hoverlabel=dict(bgcolor=pal_f["hover_bg"], bordercolor=line_color, font=dict(color=pal_f["text_primary"], size=12)),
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
            font=dict(size=14, color=pal_f["text_primary"], family="Inter, sans-serif"),
            x=0.02,
        ),
        polar=dict(
            bgcolor=pal_f["bg_surface"],
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[20, 40, 60, 80, 100],
                tickfont=dict(color=pal_f["text_muted"], size=10),
                gridcolor=pal_f["grid_color"],
                linecolor=pal_f["border_subtle"],
            ),
            angularaxis=dict(
                tickfont=dict(color=pal_f["text_primary"], size=11, family="Inter, sans-serif"),
                gridcolor=pal_f["grid_color"],
                linecolor=pal_f["border_strong"],
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal_f["text_primary"], family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=pal_f["text_primary"]),
            bgcolor="rgba(0,0,0,0)",
            bordercolor=pal_f["border_subtle"],
            borderwidth=1,
        ),
        margin=dict(l=55, r=55, t=48, b=64),
        height=430,
    )
    return apply_wada_plotly_theme(fig, pal_f)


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

    pal_cmp = get_active_palette()
    dyn_cmp_pairs = _get_dynamic_radar_palette()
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

        line_color, fill_color = dyn_cmp_pairs[idx % len(dyn_cmp_pairs)]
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
        title=dict(text="Baz 100 Kümülatif Getiri Yarışı (TL · Başlangıç = 100)", font=dict(size=13.5, color=pal_cmp["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_cmp["plot_bg"],
        font=dict(color=pal_cmp["text_primary"], size=11),
        xaxis=dict(gridcolor=pal_cmp["grid_color"], fixedrange=True),
        yaxis=dict(title="Endeks (Baz 100)", gridcolor=pal_cmp["grid_color"], fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        margin=dict(l=45, r=20, t=58, b=38),
        height=370,
        dragmode=False,
        hovermode="x unified",
    )
    fig_dd.update_layout(
        title=dict(text="Sualtı Düşüş (Underwater Drawdown %) Analizi", font=dict(size=13.5, color=pal_cmp["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_cmp["plot_bg"],
        font=dict(color=pal_cmp["text_primary"], size=11),
        xaxis=dict(gridcolor=pal_cmp["grid_color"], fixedrange=True),
        yaxis=dict(title="Tepeden Düşüş (%)", gridcolor=pal_cmp["grid_color"], fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        margin=dict(l=45, r=20, t=58, b=38),
        height=340,
        dragmode=False,
    )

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
            textfont=dict(color="#FFFFFF" if not pal_cmp.get("is_light") else pal_cmp["text_primary"], size=12),
            colorscale=[
                [0.0, pal_cmp["bg_elevated"]],
                [0.5, pal_cmp["accent_secondary"]],
                [0.8, pal_cmp["accent_hover"]],
                [1.0, pal_cmp["semantic_neg"]],
            ],
            zmin=-0.2,
            zmax=1.0,
            colorbar=dict(title="r", tickfont=dict(color=pal_cmp["text_muted"])),
        )
    )
    fig_corr.update_layout(
        title=dict(text="Fonlar Arası Korelasyon Matrisi (r ≥ 0.80 = Yüksek Örtüşme)", font=dict(size=13.5, color=pal_cmp["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_cmp["bg_surface"],
        font=dict(color=pal_cmp["text_primary"], size=11),
        margin=dict(l=45, r=20, t=48, b=40),
        height=340,
        dragmode=False,
    )
    return (
        apply_wada_plotly_theme(fig_growth, pal_cmp),
        apply_wada_plotly_theme(fig_dd, pal_cmp),
        apply_wada_plotly_theme(fig_corr, pal_cmp),
    )


def create_fund_net_yield_vs_macro_chart(fund_codes: List[str]) -> go.Figure:
    """Seçilen TEFAS fonlarının Stopaj Sonrası 1Y Net Getirisini PPF ve Yıllık TÜFE eşikleriyle kıyaslar."""
    from src.ai.agents.fund_agent import FundQuantAgent
    from src.data_providers.macro_data import get_live_macro_snapshot

    pal_m = get_active_palette()
    comp = FundQuantAgent.compare_funds_quant(fund_codes, allow_live_tefas=False)
    valid = comp["codes"]
    macro = get_live_macro_snapshot() or {}
    cpi_pct = float(macro.get("cpi_annual_pct", 30.6))
    ppf_pct = float(macro.get("ppf_annual_yield_pct", 46.1))

    labels, net_vals, colors, hover_texts = [], [], [], []
    for code in valid:
        p = comp["profiles"][code]
        net_v = round(float(p.get("net_after_stopaj_1y_pct", 0.0)), 1)
        stopaj = int(float(p.get("stopaj_pct", 15)))
        labels.append(f"{code} (%0 Stopaj)" if stopaj == 0 else code)
        net_vals.append(net_v)
        if net_v >= ppf_pct:
            colors.append(pal_m["semantic_pos"])
        elif net_v >= cpi_pct:
            colors.append(pal_m["accent_hover"])
        else:
            colors.append(pal_m["semantic_neg"])
        hover_texts.append(
            f"<b>{code} — {p.get('name', code)}</b><br>"
            f"1Y Stopaj Sonrası Net: <b>%{net_v:.1f}</b> (Stopaj: %{stopaj})<br>"
            f"Sharpe: <b>{float(p.get('sharpe_ratio', 0.0)):.2f}</b> · Risk: {p.get('risk_level', '-')}/7"
        )

    max_y = max(net_vals + [ppf_pct, cpi_pct, 30.0]) * 1.24
    min_y = min(net_vals + [0.0]) * 1.2

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=net_vals,
                marker=dict(color=colors, line=dict(color=pal_m["bg_surface"], width=1.4)),
                text=[f"%{v:.1f}" for v in net_vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=pal_m["text_primary"], size=11.5),
                customdata=hover_texts,
                hovertemplate="%{customdata}<extra></extra>",
            )
        ]
    )
    fig.add_hline(
        y=ppf_pct,
        line_dash="dash",
        line_color=pal_m["accent_secondary"],
        line_width=1.6,
        annotation_text=f"PPF Eşiği (%{ppf_pct:.1f})",
        annotation_position="top right",
        annotation_font=dict(color=pal_m["accent_secondary"], size=10.5),
    )
    fig.add_hline(
        y=cpi_pct,
        line_dash="dot",
        line_color=pal_m["semantic_warn"],
        line_width=1.5,
        annotation_text=f"Yıllık TÜFE (%{cpi_pct:.1f})",
        annotation_position="bottom right",
        annotation_font=dict(color=pal_m["semantic_warn"], size=10.5),
    )
    fig.update_layout(
        title=dict(text="Stopaj Sonrası 1Y Net Getiri vs PPF & Enflasyon Eşiği (%)", font=dict(size=13.5, color=pal_m["text_primary"]), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=pal_m["plot_bg"],
        height=370,
        margin=dict(l=44, r=24, t=54, b=38),
        yaxis=dict(fixedrange=True, range=[min_y, max_y], ticksuffix="%", gridcolor=pal_m["grid_color"]),
        xaxis=dict(fixedrange=True),
        dragmode=False,
    )
    return apply_wada_plotly_theme(fig, pal_m)


def build_dupont_tree_html(dupont: Dict[str, Any], ticker: str) -> str:
    """Kötü görünen Sankey şeması yerine gerçek 2026 KAP verisiyle temiz Görsel DuPont Çarpım Ağacı HTML'i üretir."""
    import html as _h

    npm = float(dupont.get("net_profit_margin_pct", 0.0))
    ato = float(dupont.get("asset_turnover", 0.0))
    roa = float(dupont.get("roa_pct", round(npm * ato, 2)))
    lev = float(dupont.get("equity_multiplier", 1.0))
    roe = float(dupont.get("roe_pct", 0.0))
    op_sh = float(dupont.get("operational_share_pct", 60.0))
    lv_sh = float(dupont.get("leverage_share_pct", 40.0))
    q_tag = _h.escape(str(dupont.get("growth_quality_tag") or dupont.get("driver") or "DuPont Analizi"))
    q_col = str(dupont.get("growth_quality_color") or "var(--wada-accent-hi)")
    std = _h.escape(str(dupont.get("accounting_standard") or "TMS29"))
    per = _h.escape(str(dupont.get("kap_period") or "Güncel KAP"))

    box_style = (
        "background:var(--wada-surface); border:1px solid var(--wada-border); border-radius:10px; padding:12px 14px; "
        "text-align:center; min-width:0;"
    )
    op_style = "font-size:1.25rem; font-weight:800; color:var(--wada-accent-hi); display:flex; align-items:center; justify-content:center;"
    return (
        f"<div style='background:var(--wada-bg); border:1px solid var(--wada-border); border-radius:12px; padding:16px 18px; margin:8px 0 14px 0;'>"
        f"<div style='display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:12px;'>"
        f"<div style='font-size:0.92rem; font-weight:700; color:var(--wada-text);'>{_h.escape(ticker)} — Gerçek KAP DuPont ROE Çarpım Ağacı ({per} · {std})</div>"
        f"<span style='font-size:0.74rem; font-weight:700; color:{q_col}; background:var(--wada-surface); border:1px solid {q_col}; padding:3px 11px; border-radius:999px;'>{q_tag}</span>"
        f"</div>"
        f"<div style='display:grid; grid-template-columns:1fr 26px 1fr 26px 1.05fr 26px 1fr 26px 1.15fr; gap:6px; align-items:stretch;'>"
        f"<div style='{box_style} border-top:3px solid var(--wada-pos);'><div style='font-size:0.72rem; color:var(--wada-text-muted);'>1. Net Kâr Marjı</div><div style='font-size:1.18rem; font-weight:800; color:var(--wada-text); margin:4px 0;'>%{npm:.1f}</div><div style='font-size:0.69rem; color:var(--wada-text-muted);'>Fiyatlama Gücü</div></div>"
        f"<div style='{op_style}'>×</div>"
        f"<div style='{box_style} border-top:3px solid var(--wada-sec);'><div style='font-size:0.72rem; color:var(--wada-text-muted);'>2. Aktif Devir</div><div style='font-size:1.18rem; font-weight:800; color:var(--wada-text); margin:4px 0;'>{ato:.2f}x</div><div style='font-size:0.69rem; color:var(--wada-text-muted);'>Ciro / Varlık</div></div>"
        f"<div style='{op_style}'>=</div>"
        f"<div style='{box_style} border-top:3px solid var(--wada-warn); background:var(--wada-elevated);'><div style='font-size:0.72rem; color:var(--wada-warn); font-weight:700;'>Operasyonel ROA</div><div style='font-size:1.22rem; font-weight:800; color:var(--wada-text); margin:4px 0;'>%{roa:.1f}</div><div style='font-size:0.69rem; color:var(--wada-text-sec);'>Borçsuz Kârlılık</div></div>"
        f"<div style='{op_style}'>×</div>"
        f"<div style='{box_style} border-top:3px solid var(--wada-tert);'><div style='font-size:0.72rem; color:var(--wada-text-muted);'>3. Kaldıraç</div><div style='font-size:1.18rem; font-weight:800; color:var(--wada-text); margin:4px 0;'>{lev:.2f}x</div><div style='font-size:0.69rem; color:var(--wada-text-muted);'>Varlık / Özkaynak</div></div>"
        f"<div style='{op_style}'>=</div>"
        f"<div style='{box_style} border:1.5px solid {q_col}; background:linear-gradient(145deg,var(--wada-surface),var(--wada-elevated));'><div style='font-size:0.72rem; color:{q_col}; font-weight:700;'>Özkaynak ROE</div><div style='font-size:1.28rem; font-weight:800; color:{q_col}; margin:4px 0;'>%{roe:.1f}</div><div style='font-size:0.69rem; color:var(--wada-text);'>Op %{op_sh:.0f} · Borç %{lv_sh:.0f}</div></div>"
        f"</div>"
        f"</div>"
    )
