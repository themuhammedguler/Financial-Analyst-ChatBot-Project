"""BIST Bilanço & Kâr Sürprizi Analizörü (Earnings Surprise & YoY Growth).

Birincil Kaynak: Resmi KAP XBRL Master (`data/kap_financials_master.json`, 2024–2026-9A).
İkincil Yedek: Yahoo Finance (yalnızca KAP Master kaydı olmayan hisselerde).
Veri yoksa uydurma sabit rakam üretmez; şeffafça `data_available=False` döner.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import plotly.graph_objects as go

from src.core.config import REPORTS_DIR
from src.domain.financials.kap_xbrl_extractor import load_master_financials
from src.services.api.schemas import FundamentalReport
from src.core.network import ensure_ascii_ca_bundle

logger = logging.getLogger(__name__)


def _extract_from_kap_master(clean_sym: str) -> Optional[Dict[str, Any]]:
    """Resmi KAP XBRL Master dosyasından aynı dönem YoY gelir & net kâr kıyaslamasını çeker."""
    try:
        master = load_master_financials()
    except Exception:
        return None
    comp = (master.get("companies") or {}).get(clean_sym) if isinstance(master, dict) else None
    if not comp:
        return None

    periods = comp.get("periods") or {}
    latest_key = comp.get("latest_period")
    rec = periods.get(latest_key) if latest_key else None
    if not rec:
        return None

    m = rec.get("metrics_million_tl") or {}
    r = rec.get("ratios") or {}
    cur_ni = m.get("net_income")
    prev_ni = m.get("net_income_prev_same_period")
    cur_rev = m.get("revenue")
    prev_rev = m.get("revenue_prev_same_period")

    # Önceki aynı dönem alanı yoksa bir önceki tam yıl (12A) ile kıyasla (yalnızca 12A -> 12A)
    if (prev_ni is None or prev_rev is None) and str(latest_key).endswith("-12A"):
        prev_year_key = f"{int(str(latest_key)[:4]) - 1}-12A"
        prev_rec = periods.get(prev_year_key)
        if prev_rec:
            pm = prev_rec.get("metrics_million_tl") or {}
            if prev_ni is None:
                prev_ni = pm.get("net_income")
            if prev_rev is None:
                prev_rev = pm.get("revenue")

    if cur_ni is None and cur_rev is None:
        return None

    ni_growth = r.get("yoy_net_income_growth_pct")
    if ni_growth is None and cur_ni is not None and prev_ni not in (None, 0):
        ni_growth = round(((float(cur_ni) - float(prev_ni)) / abs(float(prev_ni))) * 100.0, 1)

    rev_growth = r.get("yoy_revenue_growth_pct")
    if rev_growth is None and cur_rev is not None and prev_rev not in (None, 0):
        rev_growth = round(((float(cur_rev) - float(prev_rev)) / abs(float(prev_rev))) * 100.0, 1)

    std = str(comp.get("accounting_standard") or "TMS29").upper()
    return {
        "data_available": True,
        "source": f"Resmi KAP XBRL ({latest_key} · {std})",
        "period_key": latest_key,
        "accounting_standard": std,
        "current_net_profit_million": round(float(cur_ni), 1) if cur_ni is not None else 0.0,
        "prev_net_profit_million": round(float(prev_ni), 1) if prev_ni is not None else 0.0,
        "net_profit_growth_pct": round(float(ni_growth), 1) if ni_growth is not None else 0.0,
        "current_revenue_million": round(float(cur_rev), 1) if cur_rev is not None else 0.0,
        "prev_revenue_million": round(float(prev_rev), 1) if prev_rev is not None else 0.0,
        "revenue_growth_pct": round(float(rev_growth), 1) if rev_growth is not None else 0.0,
        "ebitda_margin_pct": round(float(r["ebitda_margin_pct"]), 1) if r.get("ebitda_margin_pct") is not None else None,
    }


def analyze_earnings_surprise(ticker: str, allow_live_yfinance: bool = True) -> Dict[str, Any]:
    """
    Belirtilen hisse için resmi KAP XBRL (birincil) veya Yahoo Finance (ikincil) üzerinden
    aynı dönem yıllık kâr/gelir büyümesini ve sürpriz analizini yapar.
    """
    clean_sym = ticker.upper().replace(".IS", "").strip()
    norm_sym = f"{clean_sym}.IS"

    res: Dict[str, Any] = {
        "ticker": clean_sym,
        "data_available": False,
        "source": "Veri Yok",
        "period_key": "-",
        "accounting_standard": "TMS29",
        "current_net_profit_million": 0.0,
        "prev_net_profit_million": 0.0,
        "net_profit_growth_pct": 0.0,
        "current_revenue_million": 0.0,
        "prev_revenue_million": 0.0,
        "revenue_growth_pct": 0.0,
        "ebitda_margin_pct": None,
        "margin_trend": "Bilinmiyor",
        "surprise_category": "Veri Bekleniyor",
        "surprise_badge_color": "#9B968D",
        "analyst_takeaway": f"{clean_sym} için karşılaştırmalı yıllık gelir/kâr tablosu verisi bulunamadı.",
    }

    # 1. Birincil Kaynak: Resmi KAP XBRL Master (0 ms, %100 deterministik)
    kap_hit = _extract_from_kap_master(clean_sym)
    if kap_hit is not None:
        res.update(kap_hit)
    elif allow_live_yfinance:
        # 2. İkincil Yedek: Yahoo Finance (yalnızca KAP Master kaydı olmayan hisselerde)
        ensure_ascii_ca_bundle()
        try:
            import yfinance as yf

            t = yf.Ticker(norm_sym)
            fin = getattr(t, "financials", None)
            if fin is not None and not fin.empty and fin.shape[1] >= 2:
                cur_col, prev_col = fin.columns[0], fin.columns[1]
                cur_ni = prev_ni = cur_rev = prev_rev = None
                for ni_key in ("Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"):
                    if ni_key in fin.index:
                        cur_ni = fin.loc[ni_key, cur_col]
                        prev_ni = fin.loc[ni_key, prev_col]
                        break
                for rev_key in ("Total Revenue", "Operating Revenue"):
                    if rev_key in fin.index:
                        cur_rev = fin.loc[rev_key, cur_col]
                        prev_rev = fin.loc[rev_key, prev_col]
                        break

                got_any = False
                if cur_ni is not None and prev_ni is not None and float(prev_ni) != 0:
                    ni_growth = ((float(cur_ni) - float(prev_ni)) / abs(float(prev_ni))) * 100.0
                    res["current_net_profit_million"] = round(float(cur_ni) / 1e6, 1)
                    res["prev_net_profit_million"] = round(float(prev_ni) / 1e6, 1)
                    res["net_profit_growth_pct"] = round(float(ni_growth), 1)
                    got_any = True
                if cur_rev is not None and prev_rev is not None and float(prev_rev) != 0:
                    rev_growth = ((float(cur_rev) - float(prev_rev)) / abs(float(prev_rev))) * 100.0
                    res["current_revenue_million"] = round(float(cur_rev) / 1e6, 1)
                    res["prev_revenue_million"] = round(float(prev_rev) / 1e6, 1)
                    res["revenue_growth_pct"] = round(float(rev_growth), 1)
                    got_any = True
                if got_any:
                    res["data_available"] = True
                    res["source"] = "Yahoo Finance (Yıllık)"
        except Exception as exc:
            logger.debug("Earnings surprise yfinance fallback error (%s): %s", clean_sym, exc)

    # Rapor dosyasından marj trendi zenginleştirmesi
    rep_file = REPORTS_DIR / f"{clean_sym}_latest.json"
    if rep_file.exists():
        try:
            rep = FundamentalReport.load_from_file(rep_file)
            if rep.key_metrics and rep.key_metrics.net_profit_margin_trend:
                res["margin_trend"] = str(rep.key_metrics.net_profit_margin_trend)
        except Exception:
            pass

    if not res["data_available"]:
        return res

    # TMS 29 / BDDK uyumlu dürüst sürpriz sınıflandırması
    np_growth = float(res["net_profit_growth_pct"])
    rev_growth = float(res["revenue_growth_pct"])
    std_note = " (TMS 29 enflasyondan arındırılmış reel)" if res["accounting_standard"] == "TMS29" else ""

    if np_growth >= 25.0 and rev_growth >= 15.0:
        res["surprise_category"] = "Güçlü Pozitif Büyüme"
        res["surprise_badge_color"] = "#7FA665"
        res["analyst_takeaway"] = (
            f"Net kâr aynı dönem bazında %{np_growth:+.1f} ve hasılat %{rev_growth:+.1f} artarak{std_note} "
            "güçlü operasyonel ivme ortaya koymuştur."
        )
    elif np_growth >= 5.0:
        res["surprise_category"] = "Dengeli / Pozitif Büyüme"
        res["surprise_badge_color"] = "#D49B4B"
        res["analyst_takeaway"] = (
            f"Net kâr yıllık %{np_growth:+.1f}, hasılat %{rev_growth:+.1f} ile{std_note} "
            "dengeli büyüme ve kârlılık koruması göstermiştir."
        )
    elif np_growth >= -10.0:
        res["surprise_category"] = "Yatay / Sınırlı Baskı"
        res["surprise_badge_color"] = "#D49B4B"
        res["analyst_takeaway"] = (
            f"Net kâr değişimi (%{np_growth:+.1f}) yatay/sınırlı baskı bandındadır{std_note}; "
            "sonraki çeyrek marj seyri izlenmelidir."
        )
    else:
        res["surprise_category"] = "Kâr Daralması / Negatif Sürpriz"
        res["surprise_badge_color"] = "#C85A4A"
        res["analyst_takeaway"] = (
            f"Yıllık net kâr değişimi (%{np_growth:+.1f}) belirgin daralma göstermektedir{std_note}; "
            "maliyet baskısı veya finansman giderleri kârlılığı törpülemiştir."
        )

    return res


def create_growth_comparison_chart(data: Dict[str, Any], ticker: str) -> go.Figure:
    """Bu Dönem vs Önceki Aynı Dönem Net Kâr ve Hasılat mukayese bar grafiği (kesilme korumalı)."""
    categories = ["Net Kâr (Mlr TL)", "Hasılat (Mlr TL)"]
    prev_vals = [
        round(float(data.get("prev_net_profit_million", 0.0)) / 1000.0, 2),
        round(float(data.get("prev_revenue_million", 0.0)) / 1000.0, 2),
    ]
    cur_vals = [
        round(float(data.get("current_net_profit_million", 0.0)) / 1000.0, 2),
        round(float(data.get("current_revenue_million", 0.0)) / 1000.0, 2),
    ]

    all_v = prev_vals + cur_vals
    y_min = min(0.0, min(all_v) * 1.25) if all_v else 0.0
    y_max = max(1.0, max(all_v) * 1.28) if all_v else 10.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=categories,
            y=prev_vals,
            name="Önceki Aynı Dönem",
            marker=dict(color="#64748B", line=dict(color="#161C15", width=1.5)),
            text=[f"{v:,.1f} Mlr" for v in prev_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#CFCAC0", size=10.5),
            hovertemplate="<b>%{x}</b> (Önceki): %{y:,.2f} Mlr TL<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=categories,
            y=cur_vals,
            name=f"Güncel ({data.get('period_key', 'Son')})",
            marker=dict(color="#D68C45", line=dict(color="#161C15", width=1.5)),
            text=[f"{v:,.1f} Mlr" for v in cur_vals],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color="#F2EFE9", size=11, family="Inter, sans-serif"),
            hovertemplate="<b>%{x}</b> (Güncel): %{y:,.2f} Mlr TL<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{ticker}</b> Aynı Dönem Bilanço Büyümesi (YoY · {data.get('source', 'KAP')})",
            font=dict(size=13, color="#F2EFE9"),
            x=0.01,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26, 34, 25, 0.35)",
        barmode="group",
        bargap=0.28,
        bargroupgap=0.12,
        margin=dict(l=36, r=28, t=58, b=28),
        height=300,
        dragmode=False,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color="#CFCAC0", size=10.5),
        ),
        xaxis=dict(fixedrange=True, tickfont=dict(color="#CFCAC0", size=11)),
        yaxis=dict(
            fixedrange=True,
            range=[y_min, y_max],
            showgrid=True,
            gridcolor="rgba(188, 228, 229, 0.12)",
            tickfont=dict(color="#9B968D", size=10),
        ),
        hoverlabel=dict(bgcolor="#1A2219", bordercolor="#3E4E3A", font=dict(color="#F2EFE9", size=12)),
    )
    return fig
