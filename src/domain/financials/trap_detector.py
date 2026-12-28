"""4'lü Bilanço Tuzak Radarı, Yatırım/CAPEX (Özkaynak & Varlık Artışı) Tespiti ve Hızlı Karar Motoru.

BIST 100 şirketlerinde yatırımcıların en sık düştüğü 4 finansal tuzağı otomatik tarar:
1. Değer Tuzağı (Value Trap): Ucuz görünür ama net marj ve reel kâr erimektedir.
2. Borç Şişirmesi Tuzağı (Leverage Trap): ROE pozitif görünür ama ROA düşüktür ve borç kaldıracıyla şişirilmiştir.
3. Nakit Akışı & Likidite Tuzağı: Muhasebe kârı vardır ama FCF negatif veya cari oran kritik (<0.90x) seviyededir.
4. TMS 29 Parasal Kazanç Tuzağı: Esas faaliyet (EBIT) zayıf/zarardayken parasal kalemlerle kâğıt üstü net kâr yazılmıştır.

Ayrıca 'Net kâr yatay/azaldı ama şirket uçak/fabrika/kapasite yatırımı yaptığı için Özkaynak ve Varlıkları büyüdü'
(Sağlıklı CAPEX & Servet Birikimi) durumunu ayırt eder.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.data_providers.fund_data import TEFAS_FUND_CATALOG
from src.data_providers.macro_data import get_live_macro_snapshot
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.domain.financials.kap_xbrl_extractor import load_master_financials


def detect_financial_traps_and_capex(
    ticker: str,
    pe_ratio: Optional[float] = None,
    pb_ratio: Optional[float] = None,
    dupont_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Tek bir BIST hissesi için 4'lü Tuzak Radarı + CAPEX/Özkaynak Büyümesi + 0-100 Net Puan üretir."""
    sym = (ticker or "").upper().replace(".IS", "").strip()
    master = load_master_financials()
    comp = (master.get("companies") or {}).get(sym) or {}
    acct_std = str(comp.get("accounting_standard") or "TMS29").upper()
    is_bank = acct_std in {"BDDK", "KATILIM", "SEDDK"}

    periods_map: Dict[str, Any] = comp.get("periods") or {}
    ordered_p = comp.get("available_periods") or sorted(periods_map.keys())
    latest_key = comp.get("latest_period") or (ordered_p[-1] if ordered_p else "")
    latest_rec = periods_map.get(latest_key) or {}
    prev_rec = periods_map.get(ordered_p[-2]) if len(ordered_p) >= 2 else {}

    m = latest_rec.get("metrics_million_tl") or {}
    r = latest_rec.get("ratios") or {}
    m_prev = (prev_rec or {}).get("metrics_million_tl") or {}
    r_prev = (prev_rec or {}).get("ratios") or {}

    dup = dupont_override or calculate_dupont_model(sym, use_live_yfinance=False)
    alt = calculate_altman_z_score(sym, dup)

    roe = float(dup.get("roe_pct", 0.0))
    roa = float(dup.get("roa_pct", 0.0))
    npm = float(dup.get("net_profit_margin_pct", 0.0))
    lev = float(dup.get("equity_multiplier", 1.0))

    rev = m.get("revenue")
    ebit = m.get("operating_profit")
    ebitda = m.get("ebitda")
    ni = m.get("net_income")
    fcf = m.get("free_cash_flow")
    eq_now = m.get("equity")
    eq_prev = m_prev.get("equity")
    ta_now = m.get("total_assets")
    ta_prev = m_prev.get("total_assets")

    curr_ratio = r.get("current_ratio")
    nd_ebitda = r.get("net_debt_to_ebitda")
    yoy_ni = r.get("yoy_net_income_growth_pct")
    yoy_rev = r.get("yoy_revenue_growth_pct")
    prev_npm = r_prev.get("net_margin_pct")

    eq_growth_pct: Optional[float] = None
    if isinstance(eq_now, (int, float)) and isinstance(eq_prev, (int, float)) and eq_prev > 0:
        eq_growth_pct = round(((float(eq_now) - float(eq_prev)) / float(eq_prev)) * 100.0, 1)

    asset_growth_pct: Optional[float] = None
    if isinstance(ta_now, (int, float)) and isinstance(ta_prev, (int, float)) and ta_prev > 0:
        asset_growth_pct = round(((float(ta_now) - float(ta_prev)) / float(ta_prev)) * 100.0, 1)

    traps: List[Dict[str, str]] = []

    # 1. Değer Tuzağı (Value Trap)
    looks_cheap = (isinstance(pe_ratio, (int, float)) and 0 < pe_ratio < 7.5) or (
        isinstance(pb_ratio, (int, float)) and 0 < pb_ratio < 0.95
    )
    margin_falling = isinstance(prev_npm, (int, float)) and (npm < float(prev_npm) - 2.0)
    if (looks_cheap or roe < 4.0) and (roe < 5.0 and (margin_falling or (isinstance(yoy_ni, (int, float)) and yoy_ni < -15.0))):
        traps.append({
            "code": "VALUE_TRAP",
            "title": "Değer Tuzağı Riski",
            "detail": f"Çarpan ucuz görünse de reel ROE düşük (%{roe:.1f}) ve kâr marjı baskı altında (%{npm:.1f}).",
        })

    # 2. Borç Şişirmesi Tuzağı (Leverage Trap)
    if not is_bank and ((roe > 6.0 and roa < 4.2 and lev >= 3.3) or (isinstance(nd_ebitda, (int, float)) and nd_ebitda >= 4.0)):
        nd_txt = f", Net Borç/FAVÖK {float(nd_ebitda):.2f}x" if isinstance(nd_ebitda, (int, float)) else ""
        traps.append({
            "code": "LEVERAGE_TRAP",
            "title": "Borç Şişirmesi / Kaldıraç Tuzağı",
            "detail": f"Aktif kârlılığı düşük (ROA %{roa:.1f}) iken {lev:.2f}x kaldıraç{nd_txt} ROE'yi yapay destekliyor.",
        })

    # 3. Nakit Akışı / Likidite Tuzağı
    if not is_bank:
        weak_fcf = isinstance(ni, (int, float)) and ni > 0 and isinstance(fcf, (int, float)) and fcf < -(abs(float(ni)) * 0.35)
        weak_liq = isinstance(curr_ratio, (int, float)) and curr_ratio < 0.85
        if weak_fcf or weak_liq:
            cr_txt = f"Cari Oran {float(curr_ratio):.2f}x" if isinstance(curr_ratio, (int, float)) else "Zayıf likidite"
            traps.append({
                "code": "CASHFLOW_TRAP",
                "title": "Nakit Akışı / Likidite Baskısı",
                "detail": f"Muhasebe kârına karşın işletme sermayesi veya serbest nakit üretimi sıkışık ({cr_txt}).",
            })

    # 4. TMS 29 Parasal Kazanç / Faaliyet Dışı Kâr Tuzağı
    if acct_std == "TMS29" and isinstance(ni, (int, float)) and ni > 0 and isinstance(ebit, (int, float)):
        if ebit <= 0 or (isinstance(rev, (int, float)) and rev > 0 and (float(ebit) / float(rev)) < 0.02 and npm > 6.0):
            traps.append({
                "code": "MONETARY_GAIN_TRAP",
                "title": "TMS 29 Faaliyet Dışı / Parasal Kâr Tuzağı",
                "detail": "Esas faaliyet kârı (EBIT) zayıfken net kâr ağırlıklı olarak parasal pozisyon/finansman kaleminden geliyor.",
            })

    # CAPEX / Varlık & Özkaynak Yatırım Birikimi Tespiti (Örn. Uçak/Fabrika alımı nedeniyle net kâr hafif düşerken özkaynak artışı)
    capex_expansion = False
    capex_note = ""
    ni_soft_decline = isinstance(yoy_ni, (int, float)) and (-20.0 <= float(yoy_ni) <= 2.0)
    strong_ops = (isinstance(ebitda, (int, float)) and ebitda > 0) or roe >= 8.0
    if (
        not is_bank
        and strong_ops
        and (ni_soft_decline or (isinstance(yoy_rev, (int, float)) and yoy_rev > 10.0))
        and isinstance(eq_growth_pct, (int, float))
        and eq_growth_pct >= 5.0
        and (asset_growth_pct is None or asset_growth_pct >= 5.0)
    ):
        capex_expansion = True
        ni_s = f"%{float(yoy_ni):+.1f}" if isinstance(yoy_ni, (int, float)) else "yatay"
        ast_s = f", Toplam Varlıklar %{asset_growth_pct:+.1f}" if isinstance(asset_growth_pct, (int, float)) else ""
        capex_note = (
            f"Sağlıklı Yatırım & Servet Birikimi: Dönem net kârı ({ni_s}) yatay/hafif gerilemiş görünse de "
            f"şirketin Özkaynakları %{eq_growth_pct:+.1f}{ast_s} büyümüştür (filo/kapasite/duran varlık yatırımı etkisi)."
        )

    # 0-100 Net Analitik Karar Puanı
    base_score = 50.0
    if acct_std == "TMS29":
        base_score += max(-28.0, min(28.0, roe * 1.15))
    else:
        # BDDK nominal ROE için enflasyon (%28-30) düzeltmeli puanlama
        base_score += max(-22.0, min(24.0, (roe - 26.0) * 0.9))

    if alt["zone"].startswith("Güvenli"):
        base_score += 10.0
    elif alt["zone"].startswith("Stres"):
        base_score -= 14.0

    if isinstance(yoy_rev, (int, float)):
        base_score += max(-8.0, min(8.0, float(yoy_rev) * 0.18))
    if capex_expansion:
        base_score += 5.0
    base_score -= len(traps) * 11.0
    if npm < 0 or roe < 0:
        base_score -= 12.0

    final_score = round(max(5.0, min(98.0, base_score)), 1)

    if final_score >= 74.0 and len(traps) == 0:
        verdict_badge = "GÜÇLÜ TEMEL KALİTE"
        verdict_color = "#5FA885"
    elif final_score >= 55.0:
        verdict_badge = "DENGELİ / SEÇİCİ İZLEME"
        verdict_color = "#DF9E5B"
    elif final_score >= 38.0:
        verdict_badge = "TEMKİNLİ / TUZAK İZLE"
        verdict_color = "#D9A44E"
    else:
        verdict_badge = "YÜKSEK BİLANÇO RİSKİ"
        verdict_color = "#CF6056"

    return {
        "ticker": sym,
        "company_name": comp.get("company_name") or sym,
        "sector": comp.get("sector") or "BIST 100",
        "accounting_standard": acct_std,
        "latest_period": latest_key or "-",
        "roe_pct": roe,
        "roa_pct": roa,
        "net_margin_pct": npm,
        "leverage": lev,
        "z_score": alt["z_score"],
        "z_model": alt["model_variant"],
        "z_zone": alt["zone"],
        "equity_growth_pct": eq_growth_pct,
        "asset_growth_pct": asset_growth_pct,
        "yoy_ni_pct": yoy_ni,
        "yoy_rev_pct": yoy_rev,
        "traps": traps,
        "trap_count": len(traps),
        "is_clean": len(traps) == 0 and roe > 0,
        "capex_expansion": capex_expansion,
        "capex_note": capex_note,
        "growth_quality_tag": dup.get("growth_quality_tag", ""),
        "decision_score": final_score,
        "verdict_badge": verdict_badge,
        "verdict_color": verdict_color,
    }


def build_quick_decision_universe() -> Dict[str, Any]:
    """0 ms ağ çağrısıyla BIST 100 hisseleri ve TEFAS fonları için boş lafsız Hızlı Karar evrenini kurar."""
    master = load_master_financials()
    companies = (master.get("companies") or {}) if isinstance(master, dict) else {}
    macro = get_live_macro_snapshot() or {}
    cpi_pct = float(macro.get("cpi_annual_pct", 30.6))
    ppf_pct = float(macro.get("ppf_annual_yield_pct", 46.1))

    stocks: List[Dict[str, Any]] = []
    for sym in sorted(companies.keys()):
        try:
            item = detect_financial_traps_and_capex(sym)
            stocks.append(item)
        except Exception:
            continue

    strong_stocks = sorted(
        [s for s in stocks if s["trap_count"] == 0 and s["roe_pct"] > 8.0],
        key=lambda x: (x["decision_score"], x["roe_pct"]),
        reverse=True,
    )
    risky_stocks = sorted(
        [s for s in stocks if s["decision_score"] < 50.0 or s["trap_count"] > 0 or s["roe_pct"] < 0.0],
        key=lambda x: (x["decision_score"], -x["trap_count"], x["roe_pct"]),
    )
    top_stocks = strong_stocks[:5]
    avoid_stocks = sorted(
        stocks,
        key=lambda x: (x["decision_score"], -x["trap_count"], x["roe_pct"]),
    )[:5]

    # TEFAS Fonları (0 ms katalog + stopaj net getiri + Sharpe + PPF/TÜFE kıyaslaması)
    from src.ai.agents.fund_agent import FundQuantAgent

    funds: List[Dict[str, Any]] = []
    for fcode in sorted(TEFAS_FUND_CATALOG.keys()):
        try:
            pf = FundQuantAgent.get_fund_quant_profile(fcode, allow_live_tefas=False)
            net_1y = float(pf.get("net_after_stopaj_1y_pct", 0.0))
            sharpe = float(pf.get("sharpe_ratio", 0.0))
            stopaj = float(pf.get("stopaj_pct", 15.0))
            vol = float(pf.get("volatility_pct", 15.0))
            mdd = float(pf.get("max_drawdown_pct", -10.0))

            f_score = round(
                max(
                    5.0,
                    min(
                        98.0,
                        50.0 + (net_1y - ppf_pct) * 0.65 + sharpe * 12.0 + (6.0 if stopaj == 0 else 0.0) - max(0.0, vol - 28.0) * 0.4,
                    ),
                ),
                1,
            )
            beats_ppf = net_1y >= ppf_pct
            beats_cpi = net_1y >= cpi_pct
            if f_score >= 72.0 and beats_cpi:
                f_badge, f_color = "VERİMLİ FON SEÇİMİ", "#5FA885"
            elif beats_cpi:
                f_badge, f_color = "ENFLASYON ÜSTÜ / DENGELİ", "#DF9E5B"
            else:
                f_badge, f_color = "ENFLASYON / PPF ALTINDA", "#CF6056"

            funds.append({
                "code": fcode,
                "name": pf.get("name", fcode),
                "category": pf.get("category", "-"),
                "risk_level": pf.get("risk_level", 4),
                "stopaj_pct": stopaj,
                "net_1y_pct": round(net_1y, 1),
                "gross_1y_pct": round(float((pf.get("returns_tl") or {}).get("1y", net_1y)), 1),
                "sharpe": round(sharpe, 2),
                "volatility_pct": round(vol, 1),
                "max_drawdown_pct": round(mdd, 1),
                "beats_ppf": beats_ppf,
                "beats_cpi": beats_cpi,
                "ppf_spread_pct": round(net_1y - ppf_pct, 1),
                "decision_score": f_score,
                "verdict_badge": f_badge,
                "verdict_color": f_color,
            })
        except Exception:
            continue

    strong_funds = sorted(
        [f for f in funds if f["beats_cpi"]],
        key=lambda x: (x["decision_score"], x["sharpe"], x["net_1y_pct"]),
        reverse=True,
    )
    weak_funds = sorted(
        [f for f in funds if not f["beats_ppf"]],
        key=lambda x: (x["decision_score"], x["net_1y_pct"]),
    )
    top_funds = sorted(funds, key=lambda x: (x["decision_score"], x["sharpe"], x["net_1y_pct"]), reverse=True)[:5]
    avoid_funds = sorted(funds, key=lambda x: (x["decision_score"], x["net_1y_pct"]))[:5]

    return {
        "macro": {"cpi_annual_pct": cpi_pct, "ppf_annual_pct": ppf_pct},
        "stocks_by_ticker": {s["ticker"]: s for s in stocks},
        "top_stocks": top_stocks,
        "avoid_stocks": avoid_stocks,
        "strong_stocks": strong_stocks,
        "risky_stocks": risky_stocks,
        "funds_by_code": {f["code"]: f for f in funds},
        "top_funds": top_funds,
        "avoid_funds": avoid_funds,
        "strong_funds": strong_funds,
        "weak_funds": weak_funds,
    }
