"""Çok Yıllı Bilanço Röntgeni (2024-12A -> 2025-12A -> 2026-9A / TTM) & TMS 29 / BDDK Ayrımı (Plan 02).

Bu modül:
1. Plan 01'in ürettiği `data/kap_financials_master.json` çok dönemli KAP verisini kronolojik
   kıyaslama tablosuna dönüştürür.
2. Elma-armut kıyaslamasını önlemek için `9A` sütunlarını açıkça `(9A)` etiketiyle işaretler ve
   aynı-dönem YoY (`2026-9A vs 2025-9A`) ile `TTM` büyümesini ayrıştırır.
3. `TMS29` (Enflasyon Muhasebesi), `BDDK` (Bankacılık — Enflasyon Muhasebesi Dışı), `SEDDK`
   (Sigortacılık) ve `USD/EUR Fonksiyonel Para Birimi` kurumsal rozet/uyarılarını üretir.
4. Kazara zoom kilitli (`fixedrange=True`) ve koyu kurumsal hover'lı Plotly grafikleri üretir.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.domain.financials.kap_xbrl_extractor import (
    MASTER_FINANCIALS_PATH,
    get_company_period_history,
)

# Standart rozet metadatası
STANDARD_META: Dict[str, Dict[str, str]] = {
    "TMS29": {
        "badge": "TMS 29 · Enflasyon Muhasebesi",
        "color": "#B59392",
        "bg": "rgba(139,92,246,0.16)",
        "note": (
            "Enflasyon muhasebesi (TMS 29) uygulanmıştır — tüm dönemler cari satın alma "
            "gücü esasına göre düzeltilmiş karşılaştırılabilir TL cinsindendir."
        ),
    },
    "BDDK": {
        "badge": "BDDK · Bankacılık (TMS 29 Dışı)",
        "color": "#D49B4B",
        "bg": "rgba(212, 155, 75,0.16)",
        "note": (
            "BDDK düzenlemesi gereği enflasyon muhasebesi (TMS 29) kapsamı dışındadır — "
            "nominal finansal tablo esas alınır; sanayi şirketleriyle kıyaslarken enflasyon farkı gözetilmelidir."
        ),
    },
    "SEDDK": {
        "badge": "SEDDK · Sigortacılık Standardı",
        "color": "#BCE4E5",
        "bg": "rgba(188,228,229,0.16)",
        "note": (
            "Sigortacılık ve Özel Emeklilik (SEDDK) tekdüzen hesap planına göre hazırlanmıştır — "
            "teknik gelir/kazanılmış prim ve özsermaye kârlılığı esas alınır."
        ),
    },
}


def get_standard_comparison_warning(ticker_a: str, ticker_b: str) -> Optional[str]:
    """
    İki şirket karşılaştırılırken muhasebe standardı farklıysa (ör. TMS 29 sanayi vs BDDK banka)
    kurumsal uyarı mesajı döner; aynıysa `None`.
    """
    ha = get_company_period_history(ticker_a)
    hb = get_company_period_history(ticker_b)
    if not ha or not hb:
        return None
    sa = ha.get("accounting_standard", "TMS29")
    sb = hb.get("accounting_standard", "TMS29")
    if sa != sb:
        return (
            f"**Muhasebe Standardı Farkı Uyarısı:****{ticker_a.upper()}**`{sa}` standardında, "
            f"**{ticker_b.upper()}** ise `{sb}` standardında raporlama yapmaktadır. "
            "Enflasyon muhasebesi (TMS 29) uygulayan sanayi şirketleri ile nominal BDDK bankaları "
            "arasında Net Kâr ve ROE kıyaslaması yapılırken bu metodoloji farkı mutlaka gözetilmelidir."
        )
    return None


def _fmt_billion(val_million: Optional[float]) -> str:
    if val_million is None:
        return "—"
    return f"{val_million / 1000.0:,.2f} Mlr TL"


def _fmt_pct(val: Optional[float], signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"%{val:+.1f}" if signed else f"%{val:.1f}"


def build_multi_period_xray(
    ticker: str,
    master_path=MASTER_FINANCIALS_PATH,
) -> Dict[str, Any]:
    """
    Şirketin 2024-12A, 2025-12A ve 2026-9A (varsa TTM) finansal tablolarını yan yana
    kıyaslayan yapılandırılmış Röntgen paketini üretir.
    """
    sym = (ticker or "").upper().replace(".IS", "").strip()
    hist = get_company_period_history(sym, path=master_path)
    if not hist or not hist.get("periods"):
        return {
            "available": False,
            "ticker": sym,
            "reason": f"{sym} için çok dönemli KAP XBRL verisi bulunamadı.",
        }

    std = hist.get("accounting_standard", "TMS29")
    std_meta = STANDARD_META.get(std, STANDARD_META["TMS29"])
    fx_func = bool(hist.get("fx_functional", False))
    periods_map: Dict[str, Dict[str, Any]] = hist["periods"]
    ordered_keys: List[str] = hist.get("available_periods") or sorted(periods_map.keys())
    ttm = hist.get("ttm")

    # Tablo ve grafik serisi oluştur
    period_rows: List[Dict[str, Any]] = []
    for pk in ordered_keys:
        rec = periods_map[pk]
        m = rec.get("metrics_million_tl", {})
        r = rec.get("ratios", {})
        is_interim = not pk.endswith("-12A")
        label = f"{pk} (Ara)" if is_interim else pk
        period_rows.append(
            {
                "period_key": pk,
                "label": label,
                "is_interim": is_interim,
                "revenue_m": m.get("revenue"),
                "gross_profit_m": m.get("gross_profit"),
                "operating_profit_m": m.get("operating_profit"),
                "ebitda_m": m.get("ebitda"),
                "net_income_m": m.get("net_income"),
                "total_assets_m": m.get("total_assets"),
                "equity_m": m.get("equity"),
                "cash_m": m.get("cash_and_equivalents"),
                "net_debt_m": m.get("net_debt"),
                "fcf_m": m.get("free_cash_flow"),
                "net_margin_pct": r.get("net_margin_pct"),
                "ebitda_margin_pct": r.get("ebitda_margin_pct"),
                "roe_pct": r.get("roe_pct"),
                "equity_multiplier": r.get("equity_multiplier"),
                "yoy_revenue_growth_pct": r.get("yoy_revenue_growth_pct"),
                "yoy_net_income_growth_pct": r.get("yoy_net_income_growth_pct"),
                "confidence": rec.get("extraction_confidence", 0.0),
                "kap_url": rec.get("kap_url", ""),
                "disclosure_index": rec.get("disclosure_index", 0),
            }
        )

    # Kullanıcı dostu dikey kıyaslama DataFrame'i (Satırlar = Finansal Kalemler, Sütunlar = Dönemler)
    metric_specs: List[Tuple[str, str, str]] = [
        ("Hasılat / Faiz Geliri" if std == "BDDK" else "Hasılat (Ciro)", "revenue_m", "bn"),
        ("FAVÖK (EBITDA)", "ebitda_m", "bn"),
        ("Net Dönem Kârı", "net_income_m", "bn"),
        ("Net Kâr Marjı", "net_margin_pct", "pct"),
        ("FAVÖK Marjı", "ebitda_margin_pct", "pct"),
        ("Toplam Varlıklar (Aktif)", "total_assets_m", "bn"),
        ("Özkaynaklar", "equity_m", "bn"),
        ("Nakit ve Benzerleri", "cash_m", "bn"),
        ("Net Borç", "net_debt_m", "bn"),
        ("Serbest Nakit Akışı (FCF)", "fcf_m", "bn"),
        ("Özkaynak Kârlılığı (ROE · Yıllık)", "roe_pct", "pct"),
        ("Aynı Dönem Ciro Büyümesi (YoY)", "yoy_revenue_growth_pct", "spct"),
        ("Aynı Dönem Net Kâr Büyümesi (YoY)", "yoy_net_income_growth_pct", "spct"),
    ]

    # Bankalarda FAVÖK/Net Borç/FCF satırlarını gizle (anlamsızdır)
    if std == "BDDK":
        metric_specs = [
            spec for spec in metric_specs
            if spec[1] not in {"ebitda_m", "ebitda_margin_pct", "net_debt_m", "fcf_m"}
        ]

    table_records: List[Dict[str, str]] = []
    for title, field, fmt in metric_specs:
        row_dict: Dict[str, str] = {"Finansal Kalem": title}
        has_any = False
        for pr in period_rows:
            val = pr.get(field)
            if val is not None:
                has_any = True
            if fmt == "bn":
                row_dict[pr["label"]] = _fmt_billion(val)
            elif fmt == "pct":
                row_dict[pr["label"]] = _fmt_pct(val, signed=False)
            else:
                row_dict[pr["label"]] = _fmt_pct(val, signed=True)

        # TTM sütunu varsa akım kalemlerini ekle; stok/YoY kalemlerinde neden TTM olmadığını açıkça belirt
        _stock_fields = {"total_assets_m", "equity_m", "cash_m", "net_debt_m"}
        _yoy_fields = {"yoy_revenue_growth_pct", "yoy_net_income_growth_pct"}
        if ttm:
            ttm_val: Optional[float] = None
            if field == "revenue_m":
                ttm_val = ttm.get("revenue_million_tl")
            elif field == "net_income_m":
                ttm_val = ttm.get("net_income_million_tl")
            elif field == "net_margin_pct":
                ttm_val = ttm.get("net_margin_pct")
            elif field == "roe_pct":
                ttm_val = ttm.get("roe_pct")
            if ttm_val is not None:
                row_dict["TTM (Son 12A)"] = _fmt_billion(ttm_val) if fmt == "bn" else _fmt_pct(ttm_val)
            elif field in _stock_fields:
                row_dict["TTM (Son 12A)"] = "Dönem Sonu Stok"
            elif field in _yoy_fields:
                row_dict["TTM (Son 12A)"] = "Baz Dönem Kıyaslı"
            else:
                row_dict["TTM (Son 12A)"] = "KAP Dipnot Bekleniyor"

        if has_any:
            table_records.append(row_dict)

    comparison_df = pd.DataFrame(table_records)

    # Özet trend kartları
    latest_row = period_rows[-1]
    prev_full = next((r for r in reversed(period_rows) if r["period_key"] == "2025-12A"), None)
    older_full = next((r for r in period_rows if r["period_key"] == "2024-12A"), None)
    equity_growth_pct: Optional[float] = None
    if len(period_rows) >= 2:
        e_now = latest_row.get("equity_m")
        e_prev = period_rows[-2].get("equity_m")
        if e_now and e_prev and e_prev > 0:
            equity_growth_pct = round(((e_now - e_prev) / e_prev) * 100.0, 1)

    lp_code = hist.get("latest_period") or latest_row["period_key"]
    next_expected = "2026-12A (Yıl Sonu)" if str(lp_code).startswith("2026-9A") else "Sonraki Çeyrek"
    ttm_status_note = (
        f"Son yayımlanan resmi KAP tablosu: {lp_code}. {next_expected} finansal raporu henüz KAP'ta yayımlanmamıştır. "
        "Bilanço stok kalemlerinde (Varlıklar, Özkaynak, Nakit, Borç) 12 aylık toplama yapılmaz ('Dönem Sonu Stok')."
    )

    return {
        "available": True,
        "ticker": sym,
        "company_name": hist.get("company_name", sym),
        "sector": hist.get("sector", "Genel"),
        "accounting_standard": std,
        "standard_meta": std_meta,
        "fx_functional": fx_func,
        "latest_period": hist.get("latest_period"),
        "ttm_status_note": ttm_status_note,
        "periods": period_rows,
        "ttm": ttm,
        "comparison_df": comparison_df,
        "highlights": {
            "latest_yoy_revenue_growth_pct": latest_row.get("yoy_revenue_growth_pct"),
            "latest_yoy_net_income_growth_pct": latest_row.get("yoy_net_income_growth_pct"),
            "latest_net_margin_pct": latest_row.get("net_margin_pct"),
            "latest_roe_pct": (ttm.get("roe_pct") if ttm and ttm.get("roe_pct") is not None else latest_row.get("roe_pct")),
            "equity_growth_vs_prev_pct": equity_growth_pct,
            "has_3_periods": len(period_rows) >= 3,
            "prev_full_period": prev_full["period_key"] if prev_full else None,
            "older_full_period": older_full["period_key"] if older_full else None,
        },
    }


def create_multi_period_profitability_chart(xray_data: Dict[str, Any]) -> go.Figure:
    """
    Çok dönemli Hasılat + Net Kâr (Milyar TL çubuk) ve Net Kâr Marjı (% çizgi) grafiği.
    Kazara zoom kilitli (`fixedrange=True`), yüksek kontrastlı (Nile Blue marj çizgisi)
    ve temiz yuvarlatılmış çift eksenlidir.
    """
    periods = xray_data.get("periods", [])
    labels = [p["label"] for p in periods]
    revs = [round(p["revenue_m"] / 1000.0, 2) if p.get("revenue_m") is not None else None for p in periods]
    nis = [round(p["net_income_m"] / 1000.0, 2) if p.get("net_income_m") is not None else None for p in periods]
    margins = [round(float(p["net_margin_pct"]), 1) if p.get("net_margin_pct") is not None else None for p in periods]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    rev_label = "Faiz Geliri (Mlr TL)" if xray_data.get("accounting_standard") == "BDDK" else "Hasılat (Mlr TL)"

    fig.add_trace(
        go.Bar(
            name=rev_label,
            x=labels,
            y=revs,
            marker=dict(color="#BB7125", line=dict(color="#D68C45", width=1)),
            opacity=0.88,
            text=[f"{v:,.1f}" if v is not None else "" for v in revs],
            textposition="outside",
            textfont=dict(color="#E5E0D7", size=10.5),
            cliponaxis=False,
            hovertemplate=f"<b>%{{x}}</b><br>{rev_label}: %{{y:,.2f}} Mlr TL<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            name="Net Kâr (Mlr TL)",
            x=labels,
            y=nis,
            marker=dict(color="#7FA665", line=dict(color="#A3C586", width=1)),
            opacity=0.92,
            text=[f"{v:,.1f}" if v is not None else "" for v in nis],
            textposition="outside",
            textfont=dict(color="#D9E6CE", size=10.5),
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Net Kâr: %{y:,.2f} Mlr TL<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            name="Net Kâr Marjı (%)",
            x=labels,
            y=margins,
            mode="lines+markers+text",
            connectgaps=False,
            text=[f"%{v:.1f}" if v is not None else "" for v in margins],
            textposition="top center",
            textfont=dict(color="#BCE4E5", size=11.5),
            line=dict(color="#BCE4E5", width=2.8),
            marker=dict(size=9, color="#BCE4E5", line=dict(color="#111611", width=1.8)),
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Net Kâr Marjı: %%{y:.1f}<extra></extra>",
        ),
        secondary_y=True,
    )

    # Sol eksen (Milyar TL): çubuk üstü etiketler kesilmesin diye %22 üst pay bırak
    bar_vals = [v for v in (revs + nis) if v is not None]
    y1_range = None
    if bar_vals:
        y1_min = min(0.0, min(bar_vals) * 1.18)
        y1_max = max(1.0, max(bar_vals) * 1.24)
        y1_range = [y1_min, y1_max]

    # Sağ eksen (Marj %): tek nokta veya dar bantta 3 ondalıklı garip eksen değerlerini önle
    valid_margins = [v for v in margins if v is not None]
    y2_range = None
    if valid_margins:
        m_min = min(valid_margins)
        m_max = max(valid_margins)
        span = max(8.0, (m_max - m_min) * 1.6)
        lo = min(0.0, m_min - span * 0.35) if m_min >= 0 else (m_min - span * 0.35)
        hi = max(m_max + span * 0.45, lo + 10.0)
        y2_range = [round(lo, 1), round(hi, 1)]

    fig.update_layout(
        title=dict(
            text=f"{xray_data.get('ticker', '')} — Çok Dönemli Kârlılık & Marj Trendi",
            font=dict(size=14, color="#E5E0D7"),
            x=0.01,
            y=0.97,
        ),
        barmode="group",
        bargap=0.28,
        bargroupgap=0.1,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25,0.35)",
        height=390,
        margin=dict(l=52, r=56, t=74, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=11)),
        dragmode=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    fig.update_xaxes(fixedrange=True, showgrid=False)
    fig.update_yaxes(
        title_text="Milyar TL",
        fixedrange=True,
        range=y1_range,
        gridcolor="rgba(188, 228, 229,0.14)",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Net Marj (%)",
        fixedrange=True,
        range=y2_range,
        ticksuffix="%",
        tickformat=".1f",
        showgrid=False,
        title_font=dict(color="#BCE4E5"),
        tickfont=dict(color="#BCE4E5"),
        secondary_y=True,
    )
    return fig


def create_balance_sheet_leverage_chart(xray_data: Dict[str, Any]) -> go.Figure:
    """
    Çok dönemli Toplam Varlıklar, Özkaynaklar ve Net Borç (Milyar TL) bilanço sağlamlık grafiği.
    """
    periods = xray_data.get("periods", [])
    labels = [p["label"] for p in periods]
    assets = [round(p["total_assets_m"] / 1000.0, 2) if p.get("total_assets_m") is not None else None for p in periods]
    equities = [round(p["equity_m"] / 1000.0, 2) if p.get("equity_m") is not None else None for p in periods]
    net_debts = [round(p["net_debt_m"] / 1000.0, 2) if p.get("net_debt_m") is not None else None for p in periods]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Toplam Varlıklar",
            x=labels,
            y=assets,
            marker_color="#B59392",
            opacity=0.85,
            hovertemplate="<b>%{x}</b><br>Toplam Varlık: %{y:,.2f} Mlr TL<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Özkaynaklar",
            x=labels,
            y=equities,
            marker_color="#7FA665",
            opacity=0.90,
            hovertemplate="<b>%{x}</b><br>Özkaynak: %{y:,.2f} Mlr TL<extra></extra>",
        )
    )
    if xray_data.get("accounting_standard") != "BDDK" and any(v is not None for v in net_debts):
        fig.add_trace(
            go.Bar(
                name="Net Borç",
                x=labels,
                y=net_debts,
                marker_color="#C85A4A",
                opacity=0.85,
                hovertemplate="<b>%{x}</b><br>Net Borç: %{y:,.2f} Mlr TL<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"{xray_data.get('ticker', '')} — Bilanço Büyüklüğü & Özkaynak Gelişimi",
            font=dict(size=14, color="#E5E0D7"),
            x=0.01,
            y=0.97,
        ),
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25,0.35)",
        height=370,
        margin=dict(l=45, r=30, t=68, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0, font=dict(size=11)),
        dragmode=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    fig.update_xaxes(fixedrange=True, showgrid=False)
    fig.update_yaxes(title_text="Milyar TL", fixedrange=True, gridcolor="rgba(188, 228, 229,0.14)")
    return fig


def build_xray_summary_for_rag(ticker: str) -> str:
    """
    AI Analist sohbet motoru için 3 dönemli doğrulanmış KAP özet satırını üretir.
    Örn: `ASELS Çok Dönemli KAP (TMS29): 2024-12A -> 2025-12A -> 2026-9A ...`
    """
    xray = build_multi_period_xray(ticker)
    if not xray.get("available"):
        return ""
    parts = []
    for p in xray["periods"]:
        rev_s = _fmt_billion(p["revenue_m"]) if p["revenue_m"] is not None else "N/A"
        ni_s = _fmt_billion(p["net_income_m"]) if p["net_income_m"] is not None else "N/A"
        eq_s = _fmt_billion(p["equity_m"]) if p["equity_m"] is not None else "N/A"
        nm_s = _fmt_pct(p["net_margin_pct"])
        parts.append(f"{p['period_key']}: Hasılat {rev_s}, Net Kâr {ni_s} (Marj {nm_s}), Özkaynak {eq_s}")

    std = xray["accounting_standard"]
    fx_tag = " | Fonksiyonel Döviz Ağırlıklı" if xray.get("fx_functional") else ""
    return f"Resmi KAP Çok Dönemli Özet ({std}{fx_tag}): " + " || ".join(parts)
