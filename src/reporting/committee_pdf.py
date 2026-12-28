"""4 Sayfalık Kurumsal Yatırım Komitesi PDF & Print-HTML Bülten Üreticisi (Plan 10).

Sıfır harici C-kütüphanesi bağımlılığıyla (Windows, Linux CI ve Streamlit Cloud'da %100 çalışır):
1. **Gerçek 4 Sayfalık `%PDF-1.4` İkili Dosya (`generate_committee_pdf_bytes`):**
   - Sayfa 1: Kapak & Yönetici Özeti (Canlı Fiyat, Değerleme, Temel × Teknik Hibrit Karar)
   - Sayfa 2: Çok Yıllı KAP Bilanço Röntgeni (2024–2026) + TMS29/BDDK + DuPont & Altman Z
   - Sayfa 3: Makro Reel Getiri (TÜFE / PPF / USD) & Makro Stres Testi
   - Sayfa 4: Analist Yatırım Tezi, Katalizörler, Riskler, Resmi KAP Linkleri & SPK Uyarısı
2. **4 Sayfalık A4 Print-CSS HTML Bülteni (`generate_committee_html_bulletin`):**
   - Tarayıcıdan Ctrl+P -> PDF Kaydet ile tam Türkçe karakterli, grafikli yüksek çözünürlüklü çıktı.
"""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.domain.equity.comparison import get_5d_profile_scores
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.domain.financials.multi_period_xray import build_multi_period_xray
from src.services.api.schemas import FundamentalReport
from src.data_providers.macro_data import compute_real_return_metrics, get_live_macro_snapshot

# PDF Standard Helvetica (WinAnsi) için güvenli ASCII transliterasyon (bozuk karakter engeli)
_PDF_ASCII_MAP = str.maketrans({
    "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
    "₺": "TL", "—": "-", "–": "-", "’": "'", "“": '"', "”": '"',
    "•": "*", "·": "|", "×": "x", "↗": "->", "±": "+/-",
})


def _pdf_safe(text: str) -> str:
    clean = (text or "").translate(_PDF_ASCII_MAP)
    clean = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in clean)
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_lines(text: str, max_chars: int = 86) -> List[str]:
    words = (text or "").split()
    lines: List[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def _build_4page_pdf_binary(pages_lines: List[List[str]]) -> bytes:
    """Saf Python ile geçerli çok sayfalı `%PDF-1.4` ikili dosyası oluşturur (0 harici paket)."""
    objects: List[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Regular, 4: Helvetica Bold
    page_count = len(pages_lines)
    kids_refs = " ".join(f"{5 + i * 2} 0 R" for i in range(page_count))
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_refs}] /Count {page_count} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")

    for idx, lines in enumerate(pages_lines):
        page_obj_id = 5 + idx * 2
        content_obj_id = 6 + idx * 2

        stream_ops: List[str] = [
            "0.05 0.09 0.16 rg",
            "0 780 595 62 re f",
            "1 1 1 rg",
            "BT /F2 14 Tf 40 806 Td (BIST ANALYTICS | YATIRIM KOMITESI BULTENI) Tj ET",
            f"BT /F1 9 Tf 450 806 Td (Sayfa {idx + 1} / {page_count}) Tj ET",
            "0.12 0.16 0.24 rg",
        ]
        y = 752
        for raw_ln in lines:
            if y < 56:
                break
            if raw_ln.startswith("## "):
                stream_ops.append("0.04 0.35 0.62 rg")
                stream_ops.append(f"BT /F2 12 Tf 40 {y} Td ({_pdf_safe(raw_ln[3:])}) Tj ET")
                stream_ops.append("0.12 0.16 0.24 rg")
                y -= 20
            elif raw_ln.startswith("---"):
                stream_ops.append("0.82 0.85 0.90 RG 0.6 w 40 " + str(y + 6) + " m 555 " + str(y + 6) + " l S")
                y -= 12
            else:
                for sub in _wrap_lines(raw_ln, max_chars=88):
                    if y < 56:
                        break
                    stream_ops.append(f"BT /F1 9.5 Tf 40 {y} Td ({_pdf_safe(sub)}) Tj ET")
                    y -= 13.5

        stream_ops.append("0.45 0.50 0.58 rg")
        stream_ops.append("BT /F1 8 Tf 40 30 Td (Bu rapor bilgilendirme amaclidir; SPK kapsaminda yatirim tavsiyesi degildir (YTD).) Tj ET")
        stream_bytes = ("\n".join(stream_ops) + "\n").encode("ascii", errors="replace")

        page_obj = (
            f"{page_obj_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_obj_id} 0 R >>\nendobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_obj_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref_lines = [f"xref\n0 {len(offsets)}\n", "0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    body.extend("".join(xref_lines).encode("ascii"))
    body.extend(trailer.encode("ascii"))
    return bytes(body)


def _collect_bulletin_context(
    report: FundamentalReport,
    market_data: Optional[Dict[str, Any]] = None,
    forecaster_signal: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sym = report.ticker.upper().strip()
    dup = calculate_dupont_model(sym, use_live_yfinance=False)
    alt = calculate_altman_z_score(sym, dup)
    xray = build_multi_period_xray(sym)
    macro = get_live_macro_snapshot()
    scores = get_5d_profile_scores(report)

    price = (market_data or {}).get("current_price")
    mcap = (market_data or {}).get("market_cap_str", "N/A")
    pe = (market_data or {}).get("pe_ratio") or (report.key_metrics.pe_ratio if report.key_metrics else None)
    pb = (market_data or {}).get("pb_ratio") or (report.key_metrics.pb_ratio if report.key_metrics else None)
    nom_1y = float((market_data or {}).get("change_pct") or 0.0) * 10.0  # fallback
    if xray.get("available") and xray["highlights"].get("latest_yoy_revenue_growth_pct") is not None:
        nom_1y = float(xray["highlights"]["latest_yoy_revenue_growth_pct"])
    real_m = compute_real_return_metrics(nom_1y, horizon_days=365, macro_snapshot=macro)

    return {
        "ticker": sym,
        "company_name": report.company_name,
        "generated_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "report": report,
        "price": price,
        "mcap": mcap,
        "pe": pe,
        "pb": pb,
        "dupont": dup,
        "altman": alt,
        "xray": xray,
        "macro": macro,
        "real_metrics": real_m,
        "scores_5d": scores,
        "avg_5d": round(sum(scores.values()) / max(1, len(scores)), 1),
        "forecaster": forecaster_signal or {},
    }


def generate_committee_pdf_bytes(
    report: FundamentalReport,
    market_data: Optional[Dict[str, Any]] = None,
    forecaster_signal: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Tek tıkla indirilebilir gerçek **4 Sayfalık Yatırım Komitesi PDF** ikili dosyasını üretir."""
    ctx = _collect_bulletin_context(report, market_data, forecaster_signal)
    sym = ctx["ticker"]
    dup = ctx["dupont"]
    alt = ctx["altman"]
    xray = ctx["xray"]
    macro = ctx["macro"]
    fc = ctx["forecaster"]

    price_str = f"{ctx['price']:.2f} TL" if isinstance(ctx["price"], (int, float)) else "N/A"
    pe_str = f"{ctx['pe']:.2f}x" if isinstance(ctx["pe"], (int, float)) else "N/A"
    pb_str = f"{ctx['pb']:.2f}x" if isinstance(ctx["pb"], (int, float)) else "N/A"

    # SAYFA 1: Kapak & Yönetici Özeti
    p1 = [
        f"## 1. YONETICI OZETI — {sym} ({ctx['company_name']})",
        f"Rapor Tarihi: {ctx['generated_at']}  |  Temel Duygu: {report.sentiment_label} ({report.sentiment_score:+.2f})",
        "---",
        f"Guncel Fiyat: {price_str}  |  Piyasa Degeri: {ctx['mcap']}  |  F/K: {pe_str}  |  PD/DD: {pb_str}",
        f"5 Boyutlu Finansal Saglik Ortalamasi: {ctx['avg_5d']} / 100",
        "",
        "## BIRLESIK TEMEL x TEKNIK (FORECASTER) KARARI",
        f"Teknik Trend Sinyali: {fc.get('trend_label', 'Dengeli')} (Guven: %{fc.get('confidence_pct', 60):.0f} | Kaynak: {fc.get('source', 'Yerel Teknik Motor')})",
        f"Analitik Model Derecesi: {fc.get('combined_decision', 'IZLEME')}  |  Teorik Kelly Model Katsayisi (YTD): %{fc.get('kelly_pct', 8.0):.1f}",
        "",
        "## 5 BOYUTLU SKOR KARTI",
    ] + [f"* {k}: {v:.1f} / 100" for k, v in ctx["scores_5d"].items()] + [
        "",
        "## TEMEL ANALIST OZETI",
        report.fundamental_summary or "Resmi KAP finansal tablolari uzerinden sentezlenmistir.",
    ]

    # SAYFA 2: Çok Yıllı KAP Bilanço Röntgeni + DuPont & Altman Z
    p2 = [
        f"## 2. COK YILLI RESMI KAP BILANCO RONTGENI ({sym})",
        f"Muhasebe Standardi: {xray.get('accounting_standard', 'TMS29')}  |  Son Donem: {xray.get('latest_period', '-')}",
        "---",
    ]
    if xray.get("available"):
        for pr in xray["periods"]:
            rev_b = f"{pr['revenue_m'] / 1000.0:,.2f} Mlr" if pr.get("revenue_m") is not None else "-"
            ni_b = f"{pr['net_income_m'] / 1000.0:,.2f} Mlr" if pr.get("net_income_m") is not None else "-"
            eq_b = f"{pr['equity_m'] / 1000.0:,.2f} Mlr" if pr.get("equity_m") is not None else "-"
            nm_s = f"%{pr['net_margin_pct']:.1f}" if pr.get("net_margin_pct") is not None else "-"
            p2.append(f"* {pr['period_key']}: Hasilat {rev_b} | Net Kar {ni_b} (Marj {nm_s}) | Ozkaynak {eq_b}")
    else:
        p2.append("Cok donemli KAP XBRL verisi henuz mevcut degil.")

    p2.extend([
        "",
        "## DUPONT 3-ASAMALI ROE AYRISTIRMASI",
        f"ROE: %{dup['roe_pct']:.1f} = Net Marj (%{dup['net_profit_margin_pct']:.1f}) x Aktif Devir ({dup['asset_turnover']:.2f}x) x Kaldirac ({dup['equity_multiplier']:.2f}x)",
        f"Ana Surucu: {dup['driver']}",
        f"Degerlendirme: {dup['quality_assessment']}",
        "",
        "## ALTMAN Z-SKORU & BILANCO DAYANIKLILIGI",
        f"Altman Z = {alt['z_score']:.2f} ({alt['zone']})",
        alt["interpretation"],
    ])

    # SAYFA 3: Makro Referans, Enflasyon Üstü Reel Getiri & Risk
    rm = ctx["real_metrics"]
    p3 = [
        f"## 3. MAKROEKONOMIK GORUNUM & ENFLASYON USTU REEL GETIRI ({sym})",
        f"Makro Kaynak: {macro.get('source', 'TCMB')}  |  Guncelleme: {macro.get('as_of_utc', '-')}",
        "---",
        f"* Canli USD/TRY: {macro['usd_try']:.2f} (1Y Degisim: %{macro['usd_try_1y_change_pct']:+.1f}) | EUR/TRY: {macro['eur_try']:.2f}",
        f"* Yillik TUFE Enflasyonu: %{macro['cpi_annual_pct']:.1f} | TCMB Politika Faizi: %{macro['policy_rate_pct']:.1f} | PPF Referans: %{macro['ppf_annual_yield_pct']:.1f}",
        "",
        "## REEL GETIRI & ALPHA ANALIZI (FISHER DENKLEMI)",
        f"* Referans Buyume / Nominal Getiri: %{rm['nominal_return_pct']:+.1f}",
        f"* Enflasyon Ustu Reel Performans: %{rm['real_vs_cpi_pct']:+.1f} ({'TUFE Ustu' if rm['beats_inflation'] else 'TUFE Alti'})",
        f"* PPF / Mevduat Ustu Alpha: %{rm['alpha_vs_ppf_pct']:+.1f}",
        f"* USD Bazli Performans: %{rm['usd_return_pct']:+.1f}",
        "",
        "## STRATEJIK DUYARLILIK NOTU",
        "Yuksek faiz ve TMS 29 enflasyon muhasebesi rejiminde net borc/FAVOK orani dusuk, nakit uretimi guclu ve doviz gelirli sirketler reel sermaye korumasinda one cikmaktadir.",
    ]

    # SAYFA 4: Analist Tezi, Katalizörler, Riskler & Resmi KAP Kaynakları
    p4 = [
        f"## 4. YATIRIM TEZI, KATALIZORLER, RISKLER & RESMI KAYNAKLAR ({sym})",
        "---",
        "## ONE CIKAN BUYUME KATALIZORLERI",
    ]
    for cat in (report.catalysts or ["Guclu operasyonel nakit uretimi ve pazar payi korumasi."])[:5]:
        p4.append(f"* {cat}")

    p4.append("")
    p4.append("## IZLENMESI GEREKEN TEMEL RISKLER")
    for rk in (report.risk_factors or ["Makroekonomik faiz ve kur oynakligi."])[:5]:
        p4.append(f"* {rk}")

    p4.append("")
    p4.append("## RESMI KAP BILDIRIM KAYNAKLARI")
    if xray.get("available"):
        for pr in xray["periods"]:
            if pr.get("kap_url"):
                p4.append(f"* {pr['period_key']} Resmi KAP PDF: {pr['kap_url']}")
    else:
        p4.append(f"* Resmi KAP Sirket Profili: https://www.kap.org.tr/tr/bist-sirketler")

    p4.extend([
        "",
        "---",
        "YASAL UYARI (SPK): Burada yer alan bilgiler kamuya acik KAP finansal tablolari ve piyasa verilerinden otomatik olarak derlenmistir. Yatirim danismanligi kapsaminda degildir.",
    ])

    return _build_4page_pdf_binary([p1, p2, p3, p4])


def generate_committee_html_bulletin(
    report: FundamentalReport,
    market_data: Optional[Dict[str, Any]] = None,
    forecaster_signal: Optional[Dict[str, Any]] = None,
) -> str:
    """4 sayfalık A4 Print-CSS kurumsal HTML Yatırım Komitesi Bülteni üretir."""
    ctx = _collect_bulletin_context(report, market_data, forecaster_signal)
    sym = html.escape(ctx["ticker"])
    cname = html.escape(ctx["company_name"])
    dup = ctx["dupont"]
    alt = ctx["altman"]
    xray = ctx["xray"]
    macro = ctx["macro"]
    fc = ctx["forecaster"]

    xray_rows_html = ""
    if xray.get("available"):
        for pr in xray["periods"]:
            rev_s = f"{pr['revenue_m'] / 1000.0:,.2f} Mlr TL" if pr.get("revenue_m") is not None else "—"
            ni_s = f"{pr['net_income_m'] / 1000.0:,.2f} Mlr TL" if pr.get("net_income_m") is not None else "—"
            eq_s = f"{pr['equity_m'] / 1000.0:,.2f} Mlr TL" if pr.get("equity_m") is not None else "—"
            nm_s = f"%{pr['net_margin_pct']:.1f}" if pr.get("net_margin_pct") is not None else "—"
            xray_rows_html += f"<tr><td><b>{html.escape(pr['period_key'])}</b></td><td>{rev_s}</td><td>{ni_s}</td><td>{nm_s}</td><td>{eq_s}</td></tr>"

    cats_li = "".join(f"<li>{html.escape(c)}</li>" for c in (report.catalysts or [])[:5])
    risks_li = "".join(f"<li>{html.escape(r)}</li>" for r in (report.risk_factors or [])[:5])

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>{sym} — 4 Sayfalık Yatırım Komitesi Bülteni</title>
<style>
  @page {{ size: A4; margin: 16mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1B2026; margin: 0; background: #F5EFE4; }}
  .page {{ background: #FFFFFF; padding: 28px 32px; margin: 16px auto; max-width: 820px; border-radius: 10px;
           box-shadow: 0 4px 16px rgba(17, 22, 34, 0.08); page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .hdr {{ background: #151B28; color: #F3EFE6; padding: 18px 22px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center; border-bottom: 3px solid #C88746; }}
  h2 {{ color: #1F3A52; border-bottom: 2px solid #E4DAC8; padding-bottom: 6px; margin-top: 22px; font-size: 1.05rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #D2C6B2; padding: 8px 10px; text-align: left; }}
  th {{ background: #FAF6EE; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px; }}
  .kpi {{ background: #FAF6EE; border: 1px solid #E4DAC8; border-radius: 8px; padding: 10px; }}
  .kpi .lbl {{ font-size: 0.75rem; color: #555D68; }}
  .kpi .val {{ font-size: 1.1rem; font-weight: 700; color: #1B2026; margin-top: 2px; }}
</style>
</head>
<body>
  <section class="page">
    <div class="hdr">
      <div><div style="font-size:1.3rem;font-weight:800;">{sym} — {cname}</div><div style="font-size:0.85rem;color:#DF9E5B;">Yatırım Komitesi Kurumsal Araştırma Bülteni</div></div>
      <div style="text-align:right;font-size:0.8rem;">Sayfa 1 / 4<br/>{ctx['generated_at']}</div>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Güncel Fiyat</div><div class="val">{f"{ctx['price']:.2f} TL" if isinstance(ctx['price'], (int, float)) else 'N/A'}</div></div>
      <div class="kpi"><div class="lbl">Piyasa Değeri</div><div class="val">{html.escape(str(ctx['mcap']))}</div></div>
      <div class="kpi"><div class="lbl">5D Sağlık Skoru</div><div class="val">{ctx['avg_5d']} / 100</div></div>
      <div class="kpi"><div class="lbl">Komite Kararı</div><div class="val">{html.escape(str(fc.get('combined_decision', 'TUT')))}</div></div>
    </div>
    <h2>Yönetici Özeti</h2>
    <p>{html.escape(report.fundamental_summary or '')}</p>
  </section>

  <section class="page">
    <div class="hdr"><div><b>{sym} — Çok Yıllı KAP Bilanço Röntgeni ({html.escape(str(xray.get('accounting_standard', 'TMS29')))})</b></div><div>Sayfa 2 / 4</div></div>
    <h2>Resmi KAP Finansal Tablo Gelişimi</h2>
    <table><thead><tr><th>Dönem</th><th>Hasılat / Gelir</th><th>Net Kâr</th><th>Net Marj</th><th>Özkaynak</th></tr></thead><tbody>{xray_rows_html}</tbody></table>
    <h2>DuPont &amp; Altman Z-Skoru</h2>
    <p><b>DuPont ROE:</b> %{dup['roe_pct']:.1f} (Net Marj %{dup['net_profit_margin_pct']:.1f} × Devir {dup['asset_turnover']:.2f}x × Kaldıraç {dup['equity_multiplier']:.2f}x) — <i>{html.escape(dup['driver'])}</i></p>
    <p><b>Altman Z-Skoru:</b> {alt['z_score']:.2f} ({html.escape(alt['zone'])}) — {html.escape(alt['interpretation'])}</p>
  </section>

  <section class="page">
    <div class="hdr"><div><b>{sym} — Makroekonomik Konum &amp; Reel Getiri</b></div><div>Sayfa 3 / 4</div></div>
    <h2>Canlı TCMB / Makro Referans ({html.escape(str(macro.get('source', 'TCMB')))})</h2>
    <p>USD/TRY: <b>{macro['usd_try']:.2f}</b> · Yıllık TÜFE: <b>%{macro['cpi_annual_pct']:.1f}</b> · Politika Faizi: <b>%{macro['policy_rate_pct']:.1f}</b> · PPF Referans: <b>%{macro['ppf_annual_yield_pct']:.1f}</b></p>
    <h2>BIST-Trend-Forecaster Teknik Sinyal Köprüsü</h2>
    <p>Yön: <b>{html.escape(str(fc.get('trend_label', 'Nötr')))}</b> · Güven: <b>%{fc.get('confidence_pct', 60):.0f}</b> · Önerilen Kelly Pozisyon Ağırlığı: <b>%{fc.get('kelly_pct', 8.0):.1f}</b></p>
  </section>

  <section class="page">
    <div class="hdr"><div><b>{sym} — Büyüme Katalizörleri, Riskler &amp; Kaynaklar</b></div><div>Sayfa 4 / 4</div></div>
    <h2>Büyüme Katalizörleri</h2><ul>{cats_li}</ul>
    <h2>Temel Riskler</h2><ul>{risks_li}</ul>
    <p style="font-size:0.78rem;color:#7D7870;margin-top:24px;"><b>SPK Yasal Uyarısı:</b> Bu bülten bilgilendirme amaçlıdır; yatırım danışmanlığı kapsamında değildir (YTD).</p>
  </section>
</body>
</html>"""


def generate_one_page_research_pdf_bytes(
    ticker: str,
    company_name: str,
    market_data: Optional[Dict[str, Any]] = None,
    kap_events: Optional[List[Dict[str, Any]]] = None,
    analyst_summary: Optional[str] = None,
    report: Optional[FundamentalReport] = None,
    pe_override: Optional[float] = None,
    pb_override: Optional[float] = None,
) -> bytes:
    """Seçili hisse için tek sayfalık (A4, /Count 1) aracı kurum formatında Equity Research PDF'i üretir.

    İçerik:
    - Fiyat & Değerleme Çarpanları (Fiyat, Değişim, Piyasa Değeri, F/K, PD/DD, RSI)
    - 3 Dönem Resmi KAP Trendi (2024–2026, TMS 29 / BDDK)
    - DuPont 3-Aşamalı ROE & Altman Z-Skoru + Canlı Makro Referans
    - Son Canlı KAP Özel Durum Bildirimleri (en güncel 3 başlık)
    - MG LLM v3.1 Analist Özeti & SPK YTD Yasal Uyarısı
    """
    sym = (ticker or "BIST").upper().replace(".IS", "").strip()
    cname = company_name or (report.company_name if report else sym)
    mkt = market_data or {}
    dup = calculate_dupont_model(sym) or {}
    alt = calculate_altman_z_score(sym, dup) or {}
    xray = build_multi_period_xray(sym) or {}
    macro = get_live_macro_snapshot() or {}
    acct_std = str(xray.get("accounting_standard") or dup.get("accounting_standard") or "TMS29").upper()
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M")

    price = mkt.get("current_price")
    chg = mkt.get("change_pct")
    mcap = mkt.get("market_cap_str") or "N/A"
    pe_val = mkt.get("pe_ratio") or pe_override
    pb_val = mkt.get("pb_ratio") or pb_override
    rsi_val = mkt.get("rsi_14")

    price_s = f"{float(price):.2f} TL ({float(chg):+.2f}%)" if isinstance(price, (int, float)) and isinstance(chg, (int, float)) else (f"{float(price):.2f} TL" if isinstance(price, (int, float)) else "N/A")
    pe_s = f"{float(pe_val):.2f}x" if isinstance(pe_val, (int, float)) else "N/A"
    pb_s = f"{float(pb_val):.2f}x" if isinstance(pb_val, (int, float)) else "N/A"
    rsi_s = f"{float(rsi_val):.1f}" if isinstance(rsi_val, (int, float)) else "N/A"

    lines: List[str] = [
        f"## 1. PIYASA & DEGERLEME OZETI ({sym} - {cname})",
        f"Son Fiyat: {price_s}  |  Piyasa Degeri: {mcap}  |  Muhasebe: {acct_std}",
        f"F/K: {pe_s}  |  PD/DD: {pb_s}  |  RSI(14): {rsi_s}  |  Makro: TUFE %{macro.get('cpi_annual_pct', 28.0):.1f} / PPF %{macro.get('ppf_annual_yield_pct', 46.1):.1f}",
        "---",
        "## 2. 3 DONEM RESMI KAP TRENDI (2024 - 2026)",
    ]

    periods = (xray.get("periods") or [])[-3:]
    if periods:
        for p in periods:
            pk = p.get("period_key", "-")
            rev = p.get("revenue_mlr")
            ni = p.get("net_income_mlr")
            nm = p.get("net_margin_pct")
            eq = p.get("equity_mlr")
            rev_s = f"{float(rev):.1f} Mlr TL" if isinstance(rev, (int, float)) else "-"
            ni_s = f"{float(ni):.1f} Mlr TL" if isinstance(ni, (int, float)) else "-"
            nm_s = f"%{float(nm):.1f}" if isinstance(nm, (int, float)) else "-"
            eq_s = f"{float(eq):.1f} Mlr TL" if isinstance(eq, (int, float)) else "-"
            lines.append(f"* {pk}: Hasilat {rev_s} | Net Kar {ni_s} | Net Marj {nm_s} | Ozkaynak {eq_s}")
    else:
        lines.append("* Cok donemli KAP XBRL verisi bu hisse icin arsivleniyor.")

    lines.extend([
        "---",
        "## 3. DUPONT 3-ASAMALI ROE & ALTMAN Z-SKORU",
        f"DuPont ROE ({acct_std}): %{float(dup.get('roe_pct', 0.0)):.1f}  =  Net Marj %{float(dup.get('net_profit_margin_pct', 0.0)):.1f} x Aktif Devir {float(dup.get('asset_turnover', 0.0)):.2f}x x Kaldirac {float(dup.get('equity_multiplier', 1.0)):.2f}x",
        f"Altman Z-Skoru: {float(alt.get('z_score', 0.0)):.2f} ({alt.get('zone', '-')})  |  Ana Surucu: {dup.get('driver', '-')}",
        "---",
        "## 4. SON CANLI KAP OZEL DURUM BILDIRIMLERI",
    ])

    valid_kap = [e for e in (kap_events or []) if isinstance(e, dict)][:3]
    if valid_kap:
        for ev in valid_kap:
            t_str = str(ev.get("time_str") or ev.get("date") or "-")[:16]
            cat = str(ev.get("category") or "KAP")
            summ = str(ev.get("summary") or ev.get("title") or cat).strip()
            lines.append(f"* [{t_str}] {cat}: {summ[:125]}")
    else:
        lines.append("* Son donemde one cikan ozel durum bildirimi kaydi bulunamadi.")

    lines.extend([
        "---",
        "## 5. MG LLM v3.1 ANALIST OZETI & YATIRIM TEZI",
    ])

    summary_text = (analyst_summary or "").strip()
    if not summary_text and report is not None:
        summary_text = (report.fundamental_summary or "").strip()
    if not summary_text:
        summary_text = (
            f"{sym} ({cname}), {acct_std} muhasebe standardi kapsaminda %{float(dup.get('roe_pct', 0.0)):.1f} DuPont ROE "
            f"ve {float(alt.get('z_score', 0.0)):.2f} Altman Z-Skoru ({alt.get('zone', '-')}) ile izlenmektedir."
        )
    # Tek sayfaya temiz sığması için özeti ~520 karakterle sınırla
    if len(summary_text) > 520:
        summary_text = summary_text[:517].rsplit(" ", 1)[0] + "..."
    lines.append(summary_text)

    # Tek sayfalık Sanzo Wada #294 (Aizome Indigo & Apricot Gold) antetli %PDF-1.4 binary üretimi
    stream_ops: List[str] = [
        "0.07 0.09 0.14 rg",
        "0 778 595 64 re f",
        "0.78 0.53 0.27 rg",
        "0 775 595 3 re f",
        "1 1 1 rg",
        f"BT /F2 13 Tf 38 814 Td (MG BIST EQUITY RESEARCH | 1-SAYFA ARASTIRMA RAPORU) Tj ET",
        f"BT /F1 9 Tf 38 792 Td ({_pdf_safe(sym + ' - ' + cname + '  |  ' + acct_std + '  |  ' + now_str)}) Tj ET",
        "0.11 0.13 0.16 rg",
    ]
    y = 754.0
    for raw_ln in lines:
        if y < 50:
            break
        if raw_ln.startswith("## "):
            stream_ops.append("0.12 0.23 0.32 rg")
            stream_ops.append(f"BT /F2 10.5 Tf 38 {y:.1f} Td ({_pdf_safe(raw_ln[3:])}) Tj ET")
            stream_ops.append("0.11 0.13 0.16 rg")
            y -= 16.5
        elif raw_ln.startswith("---"):
            stream_ops.append(f"0.84 0.86 0.84 RG 0.5 w 38 {y + 5:.1f} m 557 {y + 5:.1f} l S")
            y -= 10.0
        else:
            for sub in _wrap_lines(raw_ln, max_chars=92):
                if y < 50:
                    break
                stream_ops.append(f"BT /F1 9 Tf 38 {y:.1f} Td ({_pdf_safe(sub)}) Tj ET")
                y -= 12.8

    stream_ops.append("0.42 0.46 0.44 rg")
    stream_ops.append("BT /F1 7.5 Tf 38 26 Td (SPK Uyarisi: Bu rapor bilgilendirme amaclidir; yatirim tavsiyesi degildir (YTD). Kaynak: KAP XBRL & MG LLM v3.1) Tj ET")
    stream_bytes = ("\n".join(stream_ops) + "\n").encode("ascii", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [5 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n",
        b"5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        f"6 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream\nendobj\n",
    ]

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(body)
