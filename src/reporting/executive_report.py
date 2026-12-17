"""Kurumsal Araştırma Raporu İhraç Modülü (Executive HTML / PDF Ready).

BIST şirketleri için hazırlanan RAG temel analiz raporunu, piyasa çarpanlarını,
5 boyutlu finansal karne çubuklarını, büyüme katalizörlerini ve hibrit karar
kartını antetli, yazdırılabilir (Print to PDF) şık bir HTML bültenine dönüştürür.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from src.services.api.schemas import FundamentalReport
from src.domain.equity.comparison import get_5d_profile_scores


def get_base64_logo() -> str:
    """Chatbot yuvarlak logo dosyasını base64 formatında okur."""
    logo_path = Path(__file__).resolve().parents[2] / "assets" / "chatbot_avatar.png"
    if logo_path.exists():
        try:
            with open(logo_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            return ""
    return ""


def _normalize_hybrid_signal(hybrid_signal: Any) -> Optional[Dict[str, Any]]:
    """Hem dict hem Pydantic HybridSignalResponse nesnesini güvenle sözlüğe çevirir."""
    if hybrid_signal is None:
        return None
    if isinstance(hybrid_signal, dict):
        return hybrid_signal
    if hasattr(hybrid_signal, "model_dump"):
        return hybrid_signal.model_dump()
    if hasattr(hybrid_signal, "dict"):
        return hybrid_signal.dict()
    return {
        "decision": getattr(hybrid_signal, "decision", "TAVSİYE: TUT"),
        "kelly_allocation_percent": getattr(hybrid_signal, "kelly_allocation_percent", 0.0),
    }


def generate_executive_html_report(
    report: FundamentalReport,
    market_data: Optional[Dict[str, Any]] = None,
    hybrid_signal: Optional[Any] = None
) -> str:
    """
    Şirket için tek tıkla indirilebilir, yazdırılabilir ve sunulabilir
    kurumsal yatırım araştırma notu HTML belgesi üretir.
    """
    logo_b64 = get_base64_logo()
    logo_img_tag = (
        f'<img src="data:image/png;base64,{logo_b64}" width="56" height="56" '
        f'style="border-radius: 50%; border: 2px solid #D68C45; box-shadow: 0 0 10px rgba(187, 113, 37, 0.4);">'
        if logo_b64 else '<span style="font-size: 1.5rem; font-weight: 800; color: #D68C45;">BA</span>'
    )

    scores = get_5d_profile_scores(report)
    avg_score = sum(scores.values()) / len(scores)

    # Piyasa verisi formatlama
    price_str = f"{market_data.get('current_price', 0.0):.2f} TL" if market_data and market_data.get('current_price') else "N/A"
    mcap_str = market_data.get("market_cap_str", "N/A") if market_data else "N/A"
    pe_val = market_data.get("pe_ratio") if market_data and market_data.get("pe_ratio") else report.key_metrics.pe_ratio
    pe_str = f"{pe_val:.2f}" if pe_val else "N/A"
    pb_val = market_data.get("pb_ratio") if market_data and market_data.get("pb_ratio") else report.key_metrics.pb_ratio
    pb_str = f"{pb_val:.2f}" if pb_val else "N/A"

    # Duygu rozet rengi
    sentiment_color = "#7FA665" if report.sentiment_score > 0.15 else ("#C85A4A" if report.sentiment_score < -0.15 else "#D49B4B")
    sentiment_badge = f'<span style="background: {sentiment_color}22; color: {sentiment_color}; border: 1px solid {sentiment_color}; padding: 4px 12px; border-radius: 9999px; font-weight: 700; font-size: 0.85rem;">{report.sentiment_label.upper()} ({report.sentiment_score:+.2f})</span>'

    # Hibrit Karar (Hem dict hem Pydantic HybridSignalResponse tam uyumlu)
    hs_dict = _normalize_hybrid_signal(hybrid_signal)
    decision_verdict = hs_dict.get("decision", "TAVSİYE: TUT") if hs_dict else "TAVSİYE: GÜÇLÜ ANALİZ"
    kelly_val = (
        hs_dict.get("kelly_allocation_percent")
        if hs_dict and hs_dict.get("kelly_allocation_percent") is not None
        else (hs_dict.get("kelly_pct", 0.0) if hs_dict else 12.5)
    )
    kelly_str = f"%{float(kelly_val):.1f}"

    # Katalizörler HTML
    catalysts_html = "".join(f"<li style='margin-bottom: 6px;'>{c}</li>" for c in report.catalysts)
    risks_html = "".join(f"<li style='margin-bottom: 6px;'>{r}</li>" for r in report.risk_factors)

    # Son KAP Bildirimleri HTML
    disclosures_html = ""
    if report.recent_disclosures:
        disc_rows = "".join(
            f"""<div style="background: #111A2E; border: 1px solid #2D392A; border-radius: 6px; padding: 10px 14px; margin-bottom: 8px;">
                <div style="display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 4px;">
                    <span style="color: #D68C45; font-weight: 600;">{d.Kategori}</span>
                    <span style="color: #9B968D;">{d.Tarih} | Etki: <strong style="color: {'#7FA665' if d.Etki == 'Pozitif' else ('#C85A4A' if d.Etki == 'Negatif' else '#D49B4B')};">{d.Etki}</strong></span>
                </div>
                <div style="font-size: 0.84rem; color: #E5E0D7;">{d.Başlık}</div>
            </div>"""
            for d in report.recent_disclosures
        )
        disclosures_html = f"""
        <div class="section-box" style="margin-top: 20px;">
            <div class="section-header" style="color: #D68C45;">
                <span></span> Son Dönem KAP Bildirimleri & Gelişmeler
            </div>
            {disc_rows}
        </div>
        """

    # 5 Boyutlu Karne Barları HTML
    score_bars_html = ""
    for dim_name, dim_val in scores.items():
        bar_color = "#7FA665" if dim_val >= 75 else ("#D68C45" if dim_val >= 60 else "#D49B4B")
        score_bars_html += f"""
        <div style="margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 3px; color: #CFCAC0;">
                <span>{dim_name}</span>
                <span style="font-weight: 700; color: {bar_color};">{dim_val:.0f}/100</span>
            </div>
            <div style="width: 100%; background: #2D392A; height: 7px; border-radius: 4px; overflow: hidden;">
                <div style="width: {dim_val}%; background: {bar_color}; height: 100%; border-radius: 4px;"></div>
            </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <title>{report.ticker} - BIST Finansal Araştırma Raporu</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #111611;
            color: #F2EFE9;
            margin: 0;
            padding: 30px;
            line-height: 1.55;
        }}
        .report-card {{
            max-width: 900px;
            margin: 0 auto;
            background: #161C15;
            border: 1px solid #2D392A;
            border-radius: 14px;
            padding: 36px 40px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #2D392A;
            padding-bottom: 20px;
            margin-bottom: 24px;
        }}
        .brand {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .badge-box {{
            text-align: right;
        }}
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 24px;
        }}
        .grid-4 {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 24px;
        }}
        .metric-tile {{
            background: #111A2E;
            border: 1px solid #2D392A;
            border-radius: 8px;
            padding: 12px 14px;
            text-align: center;
        }}
        .metric-title {{
            font-size: 0.73rem;
            color: #9B968D;
            font-weight: 500;
            margin-bottom: 4px;
            text-transform: uppercase;
        }}
        .metric-val {{
            font-size: 1.15rem;
            color: #F2EFE9;
            font-weight: 700;
        }}
        .section-box {{
            background: #111A2E;
            border: 1px solid #2D392A;
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 20px;
        }}
        .section-header {{
            font-size: 0.95rem;
            font-weight: 700;
            color: #D68C45;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        ul {{
            margin: 0;
            padding-left: 18px;
            color: #CFCAC0;
            font-size: 0.88rem;
        }}
        .decision-banner {{
            background: linear-gradient(135deg, #253122 0%, #253122 100%);
            border: 1px solid #D68C45;
            border-radius: 10px;
            padding: 16px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 24px;
        }}
        .footer {{
            border-top: 1px solid #2D392A;
            margin-top: 30px;
            padding-top: 16px;
            font-size: 0.72rem;
            color: #7D7870;
            text-align: center;
            line-height: 1.4;
        }}
        @media print {{
            body {{
                background-color: #FFFFFF !important;
                color: #1A2219 !important;
                padding: 0 !important;
            }}
            .report-card {{
                border: none !important;
                box-shadow: none !important;
                padding: 10px !important;
                background: #FFFFFF !important;
            }}
            .metric-tile, .section-box {{
                background: #F2EFE9 !important;
                border: 1px solid #E5E0D7 !important;
                color: #1A2219 !important;
            }}
            .metric-val, .section-header {{
                color: #1A2219 !important;
            }}
            ul, p {{
                color: #3E4E3A !important;
            }}
            .decision-banner {{
                background: #EFF6FF !important;
                border: 1px solid #BB7125 !important;
                color: #253122 !important;
            }}
        }}
    </style>
</head>
<body>
    <div class="report-card">
        <!-- Header -->
        <div class="header">
            <div class="brand">
                {logo_img_tag}
                <div>
                    <h1 style="margin:0; font-size: 1.45rem; font-weight: 800; color: #F2EFE9; letter-spacing: -0.02em;">
                        {report.company_name} ({report.ticker})
                    </h1>
                    <div style="font-size: 0.80rem; color: #D68C45; font-weight: 600;">
                        BIST Finansal Analist Araştırma Notu & RAG Değerlemesi
                    </div>
                </div>
            </div>
            <div class="badge-box">
                <div style="font-size: 0.78rem; color: #9B968D; margin-bottom: 6px;">
                    Rapor Tarihi: {report.report_date or datetime.now().strftime("%Y-%m-%d")}
                </div>
                {sentiment_badge}
            </div>
        </div>

        <!-- Metric Tiles -->
        <div class="grid-4">
            <div class="metric-tile">
                <div class="metric-title">Son Fiyat</div>
                <div class="metric-val">{price_str}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-title">Piyasa Değeri</div>
                <div class="metric-val" style="font-size: 0.98rem;">{mcap_str}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-title">F/K Oranı</div>
                <div class="metric-val">{pe_str}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-title">PD/DD Oranı</div>
                <div class="metric-val">{pb_str}</div>
            </div>
        </div>

        <!-- 2 Sütun: Yönetici Özeti & 5D Karne -->
        <div class="grid-2">
            <div class="section-box" style="margin-bottom:0;">
                <div class="section-header">
                    <span></span> Yönetici Özeti (Executive Summary)
                </div>
                <p style="margin:0; font-size: 0.88rem; color: #CFCAC0; line-height: 1.6;">
                    {report.fundamental_summary}
                </p>
                <div style="margin-top: 14px; font-size: 0.78rem; color: #9B968D;">
                    <strong>Kâr Marjı Trendi:</strong> {report.key_metrics.net_profit_margin_trend} &nbsp;|&nbsp;
                    <strong>Borçluluk:</strong> {report.key_metrics.debt_to_equity}
                </div>
            </div>

            <div class="section-box" style="margin-bottom:0;">
                <div class="section-header" style="justify-content: space-between;">
                    <span>5 Boyutlu Finansal Sağlık Profili</span>
                    <span style="font-size: 0.80rem; color: #D68C45;">Genel: {avg_score:.0f}/100</span>
                </div>
                {score_bars_html}
            </div>
        </div>

        <!-- 2 Sütun: Katalizörler ve Riskler -->
        <div class="grid-2" style="margin-top: 20px;">
            <div class="section-box" style="margin-bottom:0; border-left: 3px solid #7FA665;">
                <div class="section-header" style="color: #A3C586;">
                    <span></span> Büyüme Katalizörleri & Fırsatlar
                </div>
                <ul>
                    {catalysts_html}
                </ul>
            </div>

            <div class="section-box" style="margin-bottom:0; border-left: 3px solid #C85A4A;">
                <div class="section-header" style="color: #E08679;">
                    <span></span> Risk Faktörleri & Tehditler
                </div>
                <ul>
                    {risks_html}
                </ul>
            </div>
        </div>

        <!-- Son Dönem KAP Bildirimleri -->
        {disclosures_html}

        <!-- Decision Banner -->
        <div class="decision-banner">
            <div>
                <div style="font-size: 0.78rem; color: #BCE4E5; font-weight: 600;">HİBRİT YATIRIM KARAR MOTORU (RAG + XGBOOST)</div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #FFFFFF; margin-top: 2px;">{decision_verdict}</div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.75rem; color: #BCE4E5;">KELLY KRİTERİ TAHSİS PAYI</div>
                <div style="font-size: 1.25rem; font-weight: 800; color: #D68C45;">{kelly_str}</div>
            </div>
        </div>

        <!-- Footer -->
        <div class="footer">
            Bu araştırma raporu <strong>BIST Finansal Analist Asistanı</strong> tarafından KAP resmi faaliyet raporları, bilanço dipnotları ve kantitatif modeller harmanlanarak otomatik üretilmiştir.<br>
            SPK uyarınca yatırım danışmanlığı kapsamında olmayıp tarafsız kantitatif karar destek amaçlıdır. © {datetime.now().year} BIST Financial Analyst
        </div>
    </div>
</body>
</html>
"""
    return html


def _load_unicode_font(size: int, bold: bool = False):
    """Windows ve Linux ortamlarında Türkçe UTF-8 destekli TrueType font yükler."""
    from PIL import ImageFont
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    win_font_dir = Path("C:/Windows/Fonts")
    linux_font_dirs = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]
    for fname in candidates:
        try:
            return ImageFont.truetype(fname, size)
        except Exception:
            pass
        if (win_font_dir / fname).exists():
            try:
                return ImageFont.truetype(str(win_font_dir / fname), size)
            except Exception:
                pass
        for ldir in linux_font_dirs:
            if (ldir / fname).exists():
                try:
                    return ImageFont.truetype(str(ldir / fname), size)
                except Exception:
                    pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def generate_executive_pdf_report(
    ticker: str = "THYAO",
    messages: Optional[ list[Dict[str, Any]] ] = None,
    comparison_tickers: Optional[ list[str] ] = None,
) -> bytes:
    """
    Antetli, logolu, 5 eksenli vektör Radar çizimli, DuPont & Altman Z-Skoru tablolu
    ve analist imzalı kurumsal PDF (%PDF-1.4) araştırma bülteni üretir.
    """
    import io
    import math
    import re
    import textwrap
    from PIL import Image, ImageDraw
    from src.ai.agents.quant_agent import QuantAgent
    from src.ui.charts import compute_5d_quant_scores

    sym = (ticker or "THYAO").upper().replace(".IS", "").strip() or "THYAO"
    if sym == "BIST":
        sym = "THYAO"

    tickers_list: list[str] = []
    if comparison_tickers:
        for t in comparison_tickers:
            c_t = (t or "").upper().replace(".IS", "").strip()
            if c_t and c_t != "BIST" and c_t not in tickers_list:
                tickers_list.append(c_t)
    if not tickers_list:
        tickers_list = [sym]

    primary_prof = QuantAgent.get_company_quant_profile(tickers_list[0])

    # A4 Boyutu (150 DPI -> 1240 x 1754 piksel)
    W, H = 1240, 1754
    page = Image.new("RGB", (W, H), (8, 12, 20))
    draw = ImageDraw.Draw(page)

    f_title = _load_unicode_font(30, bold=True)
    f_sub = _load_unicode_font(17, bold=True)
    f_h2 = _load_unicode_font(21, bold=True)
    f_body_b = _load_unicode_font(16, bold=True)
    f_body = _load_unicode_font(15, bold=False)
    f_small = _load_unicode_font(13, bold=False)

    # 1. ÜST ANTET (HEADER BANNER)
    draw.rounded_rectangle([(45, 40), (W - 45, 165)], radius=14, fill=(15, 23, 42), outline=(56, 189, 248), width=2)

    logo_path = Path(__file__).resolve().parents[2] / "assets" / "chatbot_avatar.png"
    text_x = 75
    if logo_path.exists():
        try:
            logo_im = Image.open(logo_path).convert("RGB").resize((84, 84))
            page.paste(logo_im, (68, 60))
            text_x = 172
        except Exception:
            pass

    title_tickers = " vs ".join(tickers_list[:3])
    draw.text((text_x, 62), f"BIST KURUMSAL YATIRIM ARAŞTIRMA BÜLTENİ — {title_tickers}", font=f_title, fill=(248, 250, 252))
    draw.text(
        (text_x, 104),
        f"{primary_prof['company_name']} ({primary_prof['sector']}) | Deterministik DuPont & Altman Z-Skoru Raporu",
        font=f_sub,
        fill=(56, 189, 248),
    )
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")
    draw.text((W - 310, 118), f"Rapor Tarihi: {now_str}", font=f_small, fill=(148, 163, 184))

    # 2. KANTİTATİF RASYO & DUPONT TABLOSU + 5 EKSENLİ RADAR GRAFİĞİ
    draw.rounded_rectangle([(45, 190), (745, 620)], radius=12, fill=(13, 20, 34), outline=(30, 41, 59), width=2)
    draw.text((68, 210), "KANTİTATİF DUPONT 3-AŞAMA & ALTMAN Z-SKORU KARNESİ", font=f_h2, fill=(56, 189, 248))

    headers = ["Finansal Gösterge"] + [t for t in tickers_list[:3]]
    col_xs = [68, 360, 500, 625]
    for c_i, h_txt in enumerate(headers):
        draw.text((col_xs[c_i], 255), h_txt, font=f_body_b, fill=(226, 232, 240))
    draw.line([(65, 282), (725, 282)], fill=(56, 189, 248), width=1)

    profs = [QuantAgent.get_company_quant_profile(t) for t in tickers_list[:3]]
    rows_spec = [
        ("Özkaynak Kârlılığı (ROE)", [f"%{p['roe_pct']:.1f}" for p in profs]),
        ("Net Kâr Marjı", [f"%{p['net_profit_margin_pct']:.1f}" for p in profs]),
        ("Aktif Devir Hızı", [f"{p['asset_turnover']:.2f}x" for p in profs]),
        ("Finansal Kaldıraç", [f"{p['equity_multiplier']:.2f}x" for p in profs]),
        ("Altman Z-Skoru", [f"{p['z_score']:.2f}" for p in profs]),
        ("Bilanço Risk Bölgesi", [p["zone"].split("(")[0].strip()[:18] for p in profs]),
        ("Temettü Güvenlik Skoru", [f"{p['dividend_safety_score']:.0f}/100" for p in profs]),
        ("Makro Şok Bileşik Etki", [f"%{p['macro_total_impact_pct']:+.2f}" for p in profs]),
    ]

    y_row = 298
    for r_label, r_vals in rows_spec:
        draw.text((col_xs[0], y_row), r_label, font=f_body, fill=(203, 213, 225))
        for v_i, val_str in enumerate(r_vals):
            v_color = (56, 189, 248) if v_i == 0 else ((245, 158, 11) if v_i == 1 else (16, 185, 129))
            draw.text((col_xs[v_i + 1], y_row), val_str, font=f_body_b, fill=v_color)
        y_row += 37
        draw.line([(65, y_row - 8), (725, y_row - 8)], fill=(30, 41, 59), width=1)

    # Sağ Kutu: 5 Eksenli Vektör Radar / Spider Chart Çizimi
    draw.rounded_rectangle([(765, 190), (W - 45, 620)], radius=12, fill=(13, 20, 34), outline=(30, 41, 59), width=2)
    draw.text((790, 210), "5 EKSENLİ FİNANSAL SAĞLIK RADARI", font=f_h2, fill=(56, 189, 248))

    cx, cy, max_r = 980, 425, 125
    axis_labels = ["ROE", "Net Marj", "Devir Hızı", "Kaldıraç Güv.", "Altman Z"]
    num_axes = 5

    # Radar ızgara halkaları
    for ring in (0.35, 0.68, 1.0):
        ring_pts = []
        for i in range(num_axes):
            ang = -math.pi / 2 + (2 * math.pi * i / num_axes)
            ring_pts.append((cx + max_r * ring * math.cos(ang), cy + max_r * ring * math.sin(ang)))
        draw.polygon(ring_pts, outline=(45, 60, 85))

    # Radar eksen çizgileri ve etiketleri
    for i, ax_lbl in enumerate(axis_labels):
        ang = -math.pi / 2 + (2 * math.pi * i / num_axes)
        ex = cx + max_r * math.cos(ang)
        ey = cy + max_r * math.sin(ang)
        draw.line([(cx, cy), (ex, ey)], fill=(45, 60, 85), width=1)
        lx = cx + (max_r + 32) * math.cos(ang) - 28
        ly = cy + (max_r + 24) * math.sin(ang) - 8
        draw.text((lx, ly), ax_lbl, font=f_small, fill=(203, 213, 225))

    rgb_colors = [(56, 189, 248), (245, 158, 11), (16, 185, 129)]
    for p_idx, p in enumerate(profs):
        sc_map = compute_5d_quant_scores(p)
        vals = list(sc_map.values())
        poly_pts = []
        for i, v in enumerate(vals):
            ang = -math.pi / 2 + (2 * math.pi * i / num_axes)
            r_len = max_r * (max(10.0, min(100.0, v)) / 100.0)
            poly_pts.append((cx + r_len * math.cos(ang), cy + r_len * math.sin(ang)))
        col_rgb = rgb_colors[p_idx % len(rgb_colors)]
        draw.polygon(poly_pts, outline=col_rgb, width=3)
        draw.text((790 + p_idx * 130, 582), f"■ {p['ticker']}", font=f_body_b, fill=col_rgb)

    # 3. ANALİST SENTEZİ & SOHBET / MUHAKEME ÖZETİ
    draw.rounded_rectangle([(45, 645), (W - 45, 1545)], radius=12, fill=(13, 20, 34), outline=(30, 41, 59), width=2)
    draw.text((68, 668), "KIDEMLİ ANALİST DEĞERLENDİRMESİ & MUHAKEME SENTEZİ", font=f_h2, fill=(16, 185, 129))

    body_lines: list[str] = []
    if messages:
        # Son 2 soru-cevap çiftini rapora dahil et
        relevant_msgs = [m for m in messages if m.get("role") in ("user", "assistant") and len(m.get("content", "")) > 5]
        for m in relevant_msgs[-4:]:
            role = m.get("role")
            raw_txt = m.get("content", "")
            # <think> bloğunu ayıkla
            raw_txt = re.sub(r"<think>.*?</think>", "", raw_txt, flags=re.DOTALL | re.IGNORECASE).strip()
            raw_txt = re.sub(r"\*\*(.+?)\*\*", r"\1", raw_txt)
            if role == "user":
                body_lines.append(f"SORU: {raw_txt}")
                body_lines.append("")
            else:
                for paragraph in raw_txt.split("\n"):
                    p_clean = paragraph.strip()
                    if not p_clean or p_clean.startswith("| :---"):
                        continue
                    wrapped = textwrap.wrap(p_clean, width=96)
                    body_lines.extend(wrapped if wrapped else [""])
                body_lines.append("-" * 85)
    else:
        body_lines.extend([
            f"1. DUPONT KÂRLILIK SÜRÜCÜSÜ ({primary_prof['ticker']}):",
            f"   Ana İtici Güç: {primary_prof['driver']}",
            f"   Değerlendirme: {primary_prof['quality_assessment']}",
            "",
            f"2. BİLANÇO DAYANIKLILIĞI & İFLAS RİSKİ (ALTMAN Z = {primary_prof['z_score']:.2f}):",
            f"   Bölge: {primary_prof['zone']}",
            f"   Analist Notu: {primary_prof['z_interpretation']}",
            "",
            f"3. MAKROEKONOMİK ŞOK DUYARLILIĞI:",
            f"   Bileşik Net Kâr Etkisi: %{primary_prof['macro_total_impact_pct']:+.2f}",
            f"   Stratejik Görünüm: {primary_prof['macro_verdict']}",
        ])

    y_txt = 715
    for b_line in body_lines[:34]:
        if y_txt > 1505:
            break
        is_q = b_line.startswith("SORU:")
        draw.text(
            (68, y_txt),
            b_line,
            font=f_body_b if is_q else f_body,
            fill=(56, 189, 248) if is_q else (226, 232, 240),
        )
        y_txt += 24

    # 4. KURUMSAL İMZA VE YASAL UYARI KUTUSU (FOOTER)
    draw.rounded_rectangle([(45, 1570), (W - 45, 1710)], radius=10, fill=(15, 23, 42), outline=(30, 41, 59), width=1)
    draw.text(
        (68, 1588),
        "ONAY & İMZA: BIST Kurumsal Yapay Zeka Araştırma Masası (QuantAgent & Fine-Tuned QLoRA Engine)",
        font=f_body_b,
        fill=(56, 189, 248),
    )
    draw.text(
        (68, 1620),
        "YASAL UYARI (SPK): Bu araştırma bülteni Kamuyu Aydınlatma Platformu (KAP) resmi finansal raporları ve deterministik DuPont / Altman Z",
        font=f_small,
        fill=(148, 163, 184),
    )
    draw.text(
        (68, 1644),
        "modelleri kullanılarak karar destek amacıyla üretilmiştir. Burada yer alan değerlendirmeler yatırım danışmanlığı kapsamında değildir.",
        font=f_small,
        fill=(148, 163, 184),
    )

    pdf_buffer = io.BytesIO()
    page.save(pdf_buffer, format="PDF", resolution=150.0)
    return pdf_buffer.getvalue()
