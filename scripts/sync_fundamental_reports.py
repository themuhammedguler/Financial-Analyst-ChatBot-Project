"""Resmi KAP Master Verileriyle Temel Araştırma Raporlarını Senkronize Etme Betiği.

data/kap_financials_master.json (2024-12A -> 2025-12A -> 2026-9A) verilerini
kaynak gerçek (single source of truth) kabul ederek reports/{TICKER}_latest.json
dosyalarındaki çelişkili duygu skoru (sentiment_score/label), marj trendi,
borçluluk sınıfı ve çelişkili özet/risk metinlerini otomatik senkronize eder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = ROOT / "data" / "kap_financials_master.json"
REPORTS_DIR = ROOT / "reports"


def _compute_margin_trend(periods: Dict[str, Any]) -> str:
    keys = sorted(periods.keys())
    margins: List[float] = []
    for k in keys:
        m = (periods[k].get("ratios") or {}).get("net_margin_pct")
        if isinstance(m, (int, float)):
            margins.append(float(m))
    if len(margins) < 2:
        return "Yatay"
    diff = margins[-1] - margins[-2]
    if diff >= 0.8:
        return "Artış"
    if diff <= -0.8:
        return "Azalış"
    return "Yatay"


def _compute_debt_label(acct_std: str, latest_ratios: Dict[str, Any]) -> str:
    if acct_std in ("BDDK", "SEDDK"):
        return "Düşük/Yönetilebilir"
    nd_ebitda = latest_ratios.get("net_debt_to_ebitda")
    curr_r = latest_ratios.get("current_ratio")
    eq_mult = latest_ratios.get("equity_multiplier")
    if isinstance(nd_ebitda, (int, float)):
        if nd_ebitda <= 1.8 and (curr_r is None or float(curr_r) >= 1.1):
            return "Düşük/Yönetilebilir"
        if nd_ebitda <= 3.5:
            return "Orta"
        return "Yüksek"
    if isinstance(eq_mult, (int, float)):
        if eq_mult <= 2.3:
            return "Düşük/Yönetilebilir"
        if eq_mult <= 4.0:
            return "Orta"
        return "Yüksek"
    return "Orta"


def _compute_sentiment(
    acct_std: str,
    ttm: Dict[str, Any],
    latest_ratios: Dict[str, Any],
    margin_trend: str,
    debt_label: str,
) -> tuple[float, str]:
    score = 0.0
    roe = ttm.get("roe_pct") if isinstance(ttm.get("roe_pct"), (int, float)) else latest_ratios.get("roe_pct")
    npm = ttm.get("net_margin_pct") if isinstance(ttm.get("net_margin_pct"), (int, float)) else latest_ratios.get("net_margin_pct")
    yoy_rev = latest_ratios.get("yoy_revenue_growth_pct")
    yoy_ni = latest_ratios.get("yoy_net_income_growth_pct")

    if isinstance(roe, (int, float)):
        r = float(roe)
        if acct_std == "TMS29":
            if r >= 15.0:
                score += 0.38
            elif r >= 8.0:
                score += 0.25
            elif r > 0.0:
                score += 0.08
            elif r >= -5.0:
                score -= 0.15
            else:
                score -= 0.35
        else:
            if r >= 35.0:
                score += 0.38
            elif r >= 22.0:
                score += 0.22
            elif r >= 10.0:
                score += 0.05
            else:
                score -= 0.25

    if isinstance(yoy_ni, (int, float)):
        if yoy_ni >= 35.0:
            score += 0.26
        elif yoy_ni >= 10.0:
            score += 0.15
        elif yoy_ni <= -30.0:
            score -= 0.28
        elif yoy_ni <= -10.0:
            score -= 0.14

    if isinstance(yoy_rev, (int, float)):
        if yoy_rev >= 15.0:
            score += 0.14
        elif yoy_rev >= 3.0:
            score += 0.06
        elif yoy_rev <= -15.0:
            score -= 0.15

    if margin_trend == "Artış":
        score += 0.10
    elif margin_trend == "Azalış":
        score -= 0.10

    if debt_label == "Düşük/Yönetilebilir":
        score += 0.10
    elif debt_label == "Yüksek":
        score -= 0.18

    if isinstance(npm, (int, float)) and npm < 0:
        score -= 0.20

    clamped = round(max(-0.90, min(0.90, score)), 2)
    if clamped >= 0.20:
        label = "Pozitif"
    elif clamped <= -0.20:
        label = "Negatif"
    else:
        label = "Nötr"
    return clamped, label


def _build_grounded_summary(
    comp_name: str,
    ticker: str,
    acct_std: str,
    latest_key: str,
    ttm: Dict[str, Any],
    latest_metrics: Dict[str, Any],
    latest_ratios: Dict[str, Any],
    margin_trend: str,
    debt_label: str,
) -> str:
    rev = latest_metrics.get("revenue")
    ni = latest_metrics.get("net_income")
    yoy_r = latest_ratios.get("yoy_revenue_growth_pct")
    yoy_n = latest_ratios.get("yoy_net_income_growth_pct")
    ebitda_m = latest_ratios.get("ebitda_margin_pct")
    nd_ebitda = latest_ratios.get("net_debt_to_ebitda")
    curr_r = latest_ratios.get("current_ratio")
    roe = ttm.get("roe_pct") if isinstance(ttm.get("roe_pct"), (int, float)) else latest_ratios.get("roe_pct")

    s1_bits = []
    if isinstance(rev, (int, float)) and rev > 0:
        r_str = f"{rev / 1000.0:.1f} Milyar TL hasılat"
        if isinstance(yoy_r, (int, float)):
            r_str += f" (yıllık %{yoy_r:+.1f})"
        s1_bits.append(r_str)
    if isinstance(ni, (int, float)):
        n_str = f"{ni / 1000.0:.1f} Milyar TL net kâr"
        if isinstance(yoy_n, (int, float)):
            n_str += f" (yıllık %{yoy_n:+.1f})"
        s1_bits.append(n_str)

    s1 = (
        f"{comp_name} ({ticker}), resmi {latest_key} ({acct_std}) KAP finansal tablolarında "
        + (" ve ".join(s1_bits) if s1_bits else "operasyonel dengesini koruyan bir bilanço görünümü")
        + " açıkladı."
    )

    s2_bits = []
    if isinstance(roe, (int, float)):
        roe_lbl = "TMS 29 enflasyon düzeltmeli reel" if acct_std == "TMS29" else f"{acct_std} nominal"
        s2_bits.append(f"%{float(roe):.1f} {roe_lbl} özkaynak kârlılığı (ROE)")
    if isinstance(ebitda_m, (int, float)):
        s2_bits.append(f"%{float(ebitda_m):.1f} FAVÖK marjı")
    s2_bits.append(f"kâr marjı trendinde {margin_trend.lower()} eğilimi")
    s2 = "Şirket " + ", ".join(s2_bits) + " sergilemektedir."

    if acct_std in ("BDDK", "SEDDK"):
        s3 = f"Sektörel düzenlemeler çerçevesinde sermaye yapısı ve borçluluk profili '{debt_label}' bandında izlenmektedir."
    else:
        b_bits = []
        if isinstance(nd_ebitda, (int, float)):
            b_bits.append(f"{float(nd_ebitda):.2f}x Net Borç/FAVÖK")
        if isinstance(curr_r, (int, float)):
            b_bits.append(f"{float(curr_r):.2f}x Cari Oran")
        if b_bits:
            s3 = f"Bilanço tarafında {' ve '.join(b_bits)} göstergeleriyle finansal borçluluk yapısı '{debt_label}' düzeyindedir."
        else:
            s3 = f"Bilanço borçluluk profili '{debt_label}' düzeyinde değerlendirilmektedir."

    return f"{s1} {s2} {s3}"


def _clean_contradictory_risks(
    existing_risks: List[str],
    debt_label: str,
    yoy_ni: Optional[float],
    acct_std: str,
) -> List[str]:
    cleaned: List[str] = []
    for r in existing_risks:
        rl = r.lower()
        if debt_label == "Düşük/Yönetilebilir" and ("yüksek borçluluk" in rl or "temerrüt eden alacak" in rl):
            continue
        if isinstance(yoy_ni, (int, float)) and yoy_ni > 15.0 and "net dönem karında düşüş" in rl:
            continue
        cleaned.append(r)

    if len(cleaned) < 2:
        if acct_std == "TMS29":
            defaults = [
                "Yüksek TL faiz ortamı ve enflasyon muhasebesi (TMS 29) kaynaklı parasal pozisyon etkilerinin marjlar üzerindeki olası dalgalanmaları",
                "Küresel talep koşulları, döviz kuru hareketleri ve yatırım harcamalarının (CAPEX) kısa vadeli serbest nakit akışı üzerindeki etkileri",
            ]
        else:
            defaults = [
                "TCMB faiz patikası ve kredi/mevduat makasındaki değişimlerin net faiz marjı üzerindeki olası baskıları",
                "Makroekonomik yavaşlama dönemlerinde aktif kalitesi ve karşılık giderlerinin kârlılık üzerindeki etkisi",
            ]
        for d in defaults:
            if len(cleaned) >= 2:
                break
            if d not in cleaned:
                cleaned.append(d)
    return cleaned


def sync_all_reports() -> Dict[str, Any]:
    master = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    companies: Dict[str, Any] = master.get("companies") or {}
    updated = 0
    contradictions_fixed: List[str] = []

    for sym, kap in sorted(companies.items()):
        report_path = REPORTS_DIR / f"{sym}_latest.json"
        if not report_path.exists():
            continue
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        latest_key = kap.get("latest_period")
        periods = kap.get("periods") or {}
        if not latest_key or latest_key not in periods:
            continue

        latest_p = periods[latest_key]
        lm = latest_p.get("metrics_million_tl") or {}
        lr = latest_p.get("ratios") or {}
        ttm = kap.get("ttm") or {}
        acct_std = (kap.get("accounting_standard") or "TMS29").upper()

        old_label = rep.get("sentiment_label")
        old_score = rep.get("sentiment_score")

        margin_trend = _compute_margin_trend(periods)
        debt_label = _compute_debt_label(acct_std, lr)
        new_score, new_label = _compute_sentiment(acct_std, ttm, lr, margin_trend, debt_label)

        km = rep.setdefault("key_metrics", {})
        km["net_profit_margin_trend"] = margin_trend
        km["debt_to_equity"] = debt_label

        rep["sentiment_score"] = new_score
        rep["sentiment_label"] = new_label
        rep["fundamental_summary"] = _build_grounded_summary(
            comp_name=rep.get("company_name") or kap.get("company_name") or sym,
            ticker=sym,
            acct_std=acct_std,
            latest_key=latest_key,
            ttm=ttm,
            latest_metrics=lm,
            latest_ratios=lr,
            margin_trend=margin_trend,
            debt_label=debt_label,
        )
        rep["risk_factors"] = _clean_contradictory_risks(
            existing_risks=list(rep.get("risk_factors") or []),
            debt_label=debt_label,
            yoy_ni=lr.get("yoy_net_income_growth_pct"),
            acct_std=acct_std,
        )

        if old_label != new_label or abs(float(old_score or 0.0) - new_score) >= 0.35:
            contradictions_fixed.append(f"{sym}: {old_label}({old_score}) -> {new_label}({new_score})")

        report_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        updated += 1

    return {"updated": updated, "contradictions_fixed": contradictions_fixed}


if __name__ == "__main__":
    res = sync_all_reports()
    print(f"Synced {res['updated']} fundamental JSON reports.")
    print(f"Major sentiment shifts ({len(res['contradictions_fixed'])}):")
    for item in res["contradictions_fixed"][:25]:
        print("  -", item)
