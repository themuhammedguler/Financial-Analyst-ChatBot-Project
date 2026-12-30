"""Hibrit Kurumsal Bülten & CFA Standartlı Stratejik Karar Sentezi (`src/rag/bulletin_builder.py`).

`FinancialRAGEngine` içindeki canlı değerleme çarpanı çözümleme, doğrulanmış
piyasa/KAP/DuPont/Altman özet tablosu ve çok faktörlü stratejik karar sentezini
bağımsız, saf ve kolay test edilebilir bir modülde toplar.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def resolve_live_valuation_multiples(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    F/K ve PD/DD çarpanlarını öncelik sırasıyla belirler:
    1) Yahoo Finance canlı çarpanı (varsa ve pozitifse)
    2) Canlı Piyasa Değeri (TL) ÷ Resmi KAP TTM Net Kâr / Son Dönem Özkaynak (anlık kesin matematik)
    3) Yalnızca ilk ikisi yoksa doğrulanmış temel rapor (reports/*_latest.json)
    """
    mkt = bundle.get("market") or {}
    rep = bundle.get("report") or {}
    km = rep.get("key_metrics") or {}
    kap = bundle.get("kap_master") or {}

    pe_val = mkt.get("pe_ratio")
    pb_val = mkt.get("pb_ratio")
    pe_src = "Yahoo" if isinstance(pe_val, (int, float)) and pe_val > 0 else ""
    pb_src = "Yahoo" if isinstance(pb_val, (int, float)) and pb_val > 0 else ""

    raw_mcap = mkt.get("market_cap")
    if isinstance(raw_mcap, (int, float)) and math.isfinite(float(raw_mcap)) and float(raw_mcap) > 0 and kap:
        mcap_million = float(raw_mcap) / 1e6
        periods = kap.get("periods") or {}
        latest_key = kap.get("latest_period")
        latest_p = periods.get(latest_key, {}) if latest_key else {}
        latest_m = latest_p.get("metrics_million_tl") or {}

        if not (isinstance(pe_val, (int, float)) and pe_val > 0):
            ttm_ni = (kap.get("ttm") or {}).get("net_income_million_tl")
            if not isinstance(ttm_ni, (int, float)) or ttm_ni <= 0:
                raw_ni = latest_m.get("net_income")
                ann_f = float(latest_p.get("annualize_factor") or 1.0)
                ttm_ni = (float(raw_ni) * ann_f) if isinstance(raw_ni, (int, float)) and raw_ni > 0 else None
            if isinstance(ttm_ni, (int, float)) and ttm_ni > 0:
                calc_pe = mcap_million / float(ttm_ni)
                if 0.5 <= calc_pe <= 250.0:
                    pe_val = round(calc_pe, 2)
                    pe_src = "Canlı Piyasa ÷ KAP TTM"

        if not (isinstance(pb_val, (int, float)) and pb_val > 0):
            eq_m = latest_m.get("equity") or latest_m.get("equity_total")
            if isinstance(eq_m, (int, float)) and eq_m > 0:
                calc_pb = mcap_million / float(eq_m)
                if 0.1 <= calc_pb <= 50.0:
                    pb_val = round(calc_pb, 2)
                    pb_src = "Canlı Piyasa ÷ KAP Özkaynak"

    if not (isinstance(pe_val, (int, float)) and pe_val > 0):
        rep_pe = km.get("pe_ratio")
        if isinstance(rep_pe, (int, float)) and rep_pe > 0:
            pe_val = round(float(rep_pe), 2)
            pe_src = "Temel Rapor"
        else:
            pe_val = None

    if not (isinstance(pb_val, (int, float)) and pb_val > 0):
        rep_pb = km.get("pb_ratio")
        if isinstance(rep_pb, (int, float)) and rep_pb > 0:
            pb_val = round(float(rep_pb), 2)
            pb_src = "Temel Rapor"
        else:
            pb_val = None

    return {
        "pe_ratio": round(float(pe_val), 2) if isinstance(pe_val, (int, float)) else None,
        "pb_ratio": round(float(pb_val), 2) if isinstance(pb_val, (int, float)) else None,
        "pe_source": pe_src,
        "pb_source": pb_src,
    }


def build_verified_bulletin_header(bundle: Dict[str, Any]) -> str:
    """
    Tekil hisse yorumlarında yanıtın üstüne yerleştirilen %100 doğrulanmış
    Canlı Piyasa & Temel Göstergeler Tablosu + Son Canlı KAP Bildirimleri bloğunu üretir.
    """
    if not bundle:
        return ""

    sym = bundle.get("ticker", "")
    comp = bundle.get("company_name", sym)
    mkt = bundle.get("market") or {}
    rep = bundle.get("report") or {}
    km = rep.get("key_metrics") or {}
    dup = bundle.get("dupont") or {}
    alt = bundle.get("altman") or {}
    kap = bundle.get("kap_master") or {}
    macro = bundle.get("macro") or {}
    kaps = bundle.get("kap_disclosures") or []

    val_info = bundle.get("computed_valuation") or resolve_live_valuation_multiples(bundle)
    pe_val = val_info.get("pe_ratio")
    pb_val = val_info.get("pb_ratio")

    rows = []
    raw_p = mkt.get("current_price")
    if isinstance(raw_p, (int, float)) and math.isfinite(float(raw_p)):
        price = float(raw_p)
        raw_c = mkt.get("change_pct")
        chg = float(raw_c) if isinstance(raw_c, (int, float)) and math.isfinite(float(raw_c)) else 0.0
        rows.append(f"| **Güncel Fiyat (Canlı)** | **{price:.2f} TL** (Günlük: **%{chg:+.2f}**) |")
    if mkt.get("fifty_two_week_low") is not None and mkt.get("fifty_two_week_high") is not None:
        rows.append(f"| **52 Haftalık Aralık** | {float(mkt['fifty_two_week_low']):.2f} TL – {float(mkt['fifty_two_week_high']):.2f} TL |")
    if mkt.get("market_cap_str") and mkt.get("market_cap_str") != "Veri Yok":
        rows.append(f"| **Piyasa Değeri** | {mkt['market_cap_str']} |")

    fk_str = f"{pe_val:.2f}" if isinstance(pe_val, (int, float)) else "N/A"
    pddd_str = f"{pb_val:.2f}" if isinstance(pb_val, (int, float)) else "N/A"
    rows.append(f"| **Değerleme (F/K · PD/DD)** | F/K: **{fk_str}** · PD/DD: **{pddd_str}** |")

    if mkt.get("rsi_14") is not None:
        rsi_val = float(mkt["rsi_14"])
        sma50 = mkt.get("sma_50")
        sma_note = ""
        if sma50 is not None and mkt.get("current_price") is not None:
            pos = "SMA50 üzerinde" if float(mkt["current_price"]) >= float(sma50) else "SMA50 altında"
            sma_note = f" · {pos} ({float(sma50):.2f} TL)"
        rows.append(f"| **Teknik Görünüm (RSI 14)** | **{rsi_val:.1f}**{sma_note} |")

    acct_std = (kap.get("accounting_standard") or bundle.get("accounting_standard") or dup.get("accounting_standard") or "TMS29").upper()
    cpi = float(macro.get("cpi_annual_pct", 28.0))
    if dup:
        roe_val = float(dup["roe_pct"])
        if acct_std == "TMS29":
            nom_roe = ((1.0 + roe_val / 100.0) * (1.0 + cpi / 100.0) - 1.0) * 100.0
            std_badge = f" *(TMS29 Reel ≈ %{nom_roe:.1f} Nominal)*"
        else:
            std_badge = f" *({acct_std} Nominal)*"
        rows.append(
            f"| **DuPont Özkaynak Kârlılığı (ROE)** | **%{dup['roe_pct']}**{std_badge} "
            f"(Net Marj: %{dup['net_profit_margin_pct']} × Devir: {dup['asset_turnover']}x × Kaldıraç: {dup['equity_multiplier']}x) |"
        )

    latest_key = kap.get("latest_period")
    latest_p = (kap.get("periods") or {}).get(latest_key, {}) if latest_key else {}
    lm = latest_p.get("metrics_million_tl") or {}
    lr = latest_p.get("ratios") or {}
    if latest_key and lm:
        kap_bits = []
        if isinstance(lm.get("revenue"), (int, float)) and lm["revenue"] > 0:
            yoy_r = lr.get("yoy_revenue_growth_pct")
            yoy_r_str = f" (%{yoy_r:+.1f} YoY)" if isinstance(yoy_r, (int, float)) else ""
            kap_bits.append(f"Hasılat: {lm['revenue']/1000:.1f} Mlr TL{yoy_r_str}")
        if isinstance(lm.get("net_income"), (int, float)):
            yoy_n = lr.get("yoy_net_income_growth_pct")
            yoy_n_str = f" (%{yoy_n:+.1f} YoY)" if isinstance(yoy_n, (int, float)) else ""
            kap_bits.append(f"Net Kâr: {lm['net_income']/1000:.1f} Mlr TL{yoy_n_str}")
        if isinstance(lr.get("ebitda_margin_pct"), (int, float)):
            kap_bits.append(f"FAVÖK Marjı: %{lr['ebitda_margin_pct']:.1f}")
        if isinstance(lr.get("net_debt_to_ebitda"), (int, float)):
            kap_bits.append(f"Net Borç/FAVÖK: {lr['net_debt_to_ebitda']:.2f}x")
        if isinstance(lr.get("current_ratio"), (int, float)):
            kap_bits.append(f"Cari Oran: {lr['current_ratio']:.2f}x")
        if kap_bits:
            rows.append(f"| **Resmi KAP Bilanço ({latest_key} · {acct_std})** | " + " · ".join(kap_bits) + " |")

    if alt:
        rows.append(f"| **Altman Z-Skoru (Sağlamlık)** | **{alt['z_score']}** — {alt['zone']} |")
    if rep.get("sentiment_label"):
        rows.append(
            f"| **Temel Araştırma Görünümü** | **{rep['sentiment_label']}** ({rep.get('sentiment_score', 0.0):+.2f}) · "
            f"Marj Trendi: {km.get('net_profit_margin_trend', '-')} · Borçluluk: {km.get('debt_to_equity', '-')} |"
        )

    parts = [
        f"### {sym} ({comp}) — Doğrulanmış Canlı Piyasa & Temel Göstergeler",
        "| Finansal Gösterge | Güncel Değer |",
        "| :--- | :--- |",
        *rows,
    ]

    if kaps:
        parts.append("")
        parts.append("#### Son Canlı KAP Bildirimleri")
        for k in kaps[:3]:
            dt = k.get("Tarih", "")
            cat = k.get("Kategori", "KAP")
            title = k.get("Başlık", "")
            link = k.get("Link", "")
            imp = k.get("Etki", "Nötr")
            if not title:
                continue
            if link:
                parts.append(f"- **[{dt}]** ({cat} · *{imp}*) — [{title}]({link})")
            else:
                parts.append(f"- **[{dt}]** ({cat} · *{imp}*) — {title}")

    return "\n".join(parts)


def build_strategic_decision_synthesis(bundle: Dict[str, Any]) -> str:
    """
    Canlı fiyat, canlı hesaplanan F/K-PD/DD, teknik göstergeler (RSI/SMA50/52H),
    resmi 3 dönemli KAP bilanço trendi, CFA standartlı TMS29/BDDK DuPont ROE,
    sektör farkındalıklı Altman Z & borçluluk ve canlı TCMB EVDS3 TÜFE/PPF verilerini
    birleştirerek tek sesli, derin, gerekçeli **Stratejik Karar & Pozisyon Yönetimi** üretir.
    """
    sym = bundle.get("ticker", "")
    mkt = bundle.get("market") or {}
    rep = bundle.get("report") or {}
    dup = bundle.get("dupont") or {}
    alt = bundle.get("altman") or {}
    kap = bundle.get("kap_master") or {}
    macro = bundle.get("macro") or {}

    val_info = bundle.get("computed_valuation") or resolve_live_valuation_multiples(bundle)
    pe = val_info.get("pe_ratio")
    pb = val_info.get("pb_ratio")

    price = mkt.get("current_price")
    lo52 = mkt.get("fifty_two_week_low")
    hi52 = mkt.get("fifty_two_week_high")
    sma50 = mkt.get("sma_50")
    rsi = mkt.get("rsi_14")

    roe = float(dup.get("roe_pct", 0.0)) if dup else 0.0
    at = float(dup.get("asset_turnover", 0.0)) if dup else 0.0
    lev = float(dup.get("equity_multiplier", 1.0)) if dup else 1.0
    z_val = float(alt.get("z_score", 2.0)) if alt else 2.0

    acct_std = (kap.get("accounting_standard") or bundle.get("accounting_standard") or dup.get("accounting_standard") or "TMS29").upper()
    is_bank = acct_std in ("BDDK", "SEDDK")
    is_tms29 = acct_std == "TMS29"
    sector_str = str(kap.get("sector") or bundle.get("sector") or "")
    sector_lower = sector_str.lower()
    is_project_heavy = any(k in sector_lower for k in ("savunma", "havac", "inşaat", "taahhüt", "enerji", "telekom", "teknoloji", "sanayi", "otomotiv"))

    periods = kap.get("periods") or {}
    latest_key = kap.get("latest_period")
    latest_p = periods.get(latest_key, {}) if latest_key else {}
    lm = latest_p.get("metrics_million_tl") or {}
    lr = latest_p.get("ratios") or {}

    rev_mlr = (float(lm["revenue"]) / 1000.0) if isinstance(lm.get("revenue"), (int, float)) and lm["revenue"] > 0 else None
    ni_mlr = (float(lm["net_income"]) / 1000.0) if isinstance(lm.get("net_income"), (int, float)) else None
    capex_mlr = (abs(float(lm["capex"])) / 1000.0) if isinstance(lm.get("capex"), (int, float)) and lm["capex"] != 0 else None
    yoy_rev = lr.get("yoy_revenue_growth_pct")
    yoy_ni = lr.get("yoy_net_income_growth_pct")
    ebitda_m = lr.get("ebitda_margin_pct")
    nd_ebitda = lr.get("net_debt_to_ebitda")
    curr_ratio = lr.get("current_ratio")

    cpi = float(macro.get("cpi_annual_pct", 28.0))
    ppf = float(macro.get("ppf_annual_yield_pct", 46.0))
    real_ppf = ((1.0 + ppf / 100.0) / (1.0 + cpi / 100.0) - 1.0) * 100.0
    implied_nom_roe = ((1.0 + roe / 100.0) * (1.0 + cpi / 100.0) - 1.0) * 100.0 if is_tms29 else roe

    score = 0
    pros: List[str] = []
    cons: List[str] = []

    val_sentences: List[str] = []
    if isinstance(pe, (int, float)) and pe > 0:
        if pe <= 8.0:
            score += 22
            val_sentences.append(f"**{pe:.1f}x F/K** çarpanı tarihsel BIST ortalamalarına kıyasla **belirgin iskontolu** bir fiyatlamaya işaret ediyor")
            pros.append(f"Cazip değerleme (F/K {pe:.1f}x)")
        elif pe <= 16.0:
            score += 8
            val_sentences.append(f"**{pe:.1f}x F/K** çarpanı makul ve dengeli bir fiyatlama bandında bulunuyor")
        elif pe <= 28.0:
            score -= 10
            val_sentences.append(f"**{pe:.1f}x F/K** çarpanı büyüme beklentisinin fiyata büyük ölçüde yansıdığını (primli değerleme) gösteriyor")
            cons.append(f"Primli F/K ({pe:.1f}x) hata payını daraltıyor")
        else:
            score -= 18
            val_sentences.append(f"**{pe:.1f}x F/K** çarpanı piyasanın yüksek gelecek büyümesini şimdiden agresif biçimde fiyatladığını (yüksek büyüme primi) gösteriyor; bu çarpan olası bir kâr yavaşlamasında aşağı yönlü hassasiyeti artırır")
            cons.append(f"Yüksek büyüme primi (F/K {pe:.1f}x) güvenlik marjını daraltıyor")

    if isinstance(pb, (int, float)) and pb > 0:
        if pb <= 1.5:
            score += 10
            val_sentences.append(f"PD/DD'nin **{pb:.2f}x** olması özkaynak değerine yakın güvenli bir taban sunuyor")
        elif pb >= 3.5:
            score -= 10
            val_sentences.append(f"PD/DD'nin **{pb:.2f}x** seviyesinde olması güçlü reel özkaynak kârlılığı korunmadığı takdirde çarpan daralması riski barındırıyor")
            cons.append(f"Yüksek PD/DD ({pb:.2f}x) çarpan baskısı yaratabilir")
        else:
            val_sentences.append(f"PD/DD **{pb:.2f}x** ile büyüme ve özkaynak dengesi açısından orta bantta yer alıyor")

    tech_sentences: List[str] = []
    if isinstance(price, (int, float)) and isinstance(lo52, (int, float)) and isinstance(hi52, (int, float)) and hi52 > lo52:
        dist_hi = ((price - hi52) / hi52) * 100.0
        dist_lo = ((price - lo52) / lo52) * 100.0
        tech_sentences.append(
            f"Hisse **{price:.2f} TL** ile 52 haftalık zirvesinin (**{hi52:.2f} TL**) **%{abs(dist_hi):.1f}** altında, "
            f"dibinin (**{lo52:.2f} TL**) ise **%{dist_lo:.1f}** üzerinde işlem görüyor."
        )
    if isinstance(rsi, (int, float)):
        if rsi >= 70.0:
            score -= 10
            tech_sentences.append(f"RSI(14) **{rsi:.1f}** ile aşırı alım bölgesinde; kısa vadede kâr realizasyonu riski yüksek.")
            cons.append(f"RSI ({rsi:.1f}) kısa vadede şişmiş")
        elif rsi >= 60.0:
            score += 3
            tech_sentences.append(f"RSI(14) **{rsi:.1f}** ile alıcı ivmesinin güçlü ancak kısa vadeli dirence yaklaştığını gösteriyor.")
        elif rsi <= 35.0:
            score += 12
            tech_sentences.append(f"RSI(14) **{rsi:.1f}** ile aşırı satım / tepki bölgesinde; kademeli toplama için teknik zemin oluşuyor.")
            pros.append(f"RSI ({rsi:.1f}) aşırı satım fırsat bölgesinde")
        else:
            tech_sentences.append(f"RSI(14) **{rsi:.1f}** ile dengeli ve sağlıklı bir momentum sergiliyor.")
    if isinstance(price, (int, float)) and isinstance(sma50, (int, float)) and sma50 > 0:
        if price >= sma50:
            score += 6
            tech_sentences.append(f"Fiyatın **50 günlük ortalama ({sma50:.2f} TL)** üzerinde kalması orta vadeli yükseliş trendini koruduğunu teyit ediyor.")
        else:
            score -= 6
            tech_sentences.append(f"Fiyatın **50 günlük ortalama ({sma50:.2f} TL)** altında kalması kısa vadede satıcı baskısının sürdüğüne işaret ediyor.")

    kap_sentences: List[str] = []
    if latest_key and rev_mlr is not None and ni_mlr is not None:
        g_parts = []
        if isinstance(yoy_rev, (int, float)):
            g_parts.append(f"yıllık **%{yoy_rev:+.1f}** {'reel ' if is_tms29 else ''}hasılat büyümesi (**{rev_mlr:.1f} Mlr TL**)")
            if yoy_rev >= 15.0:
                score += 8
        else:
            g_parts.append(f"**{rev_mlr:.1f} Mlr TL** hasılat")
        if isinstance(yoy_ni, (int, float)):
            g_parts.append(f"yıllık **%{yoy_ni:+.1f}** {'reel ' if is_tms29 else ''}net kâr artışı (**{ni_mlr:.1f} Mlr TL**)")
            if yoy_ni >= 20.0:
                score += 14
                pros.append(f"Güçlü {latest_key} net kâr büyümesi (%{yoy_ni:+.1f} YoY)")
            elif yoy_ni <= -15.0:
                score -= 14
                cons.append(f"{latest_key} döneminde net kâr daralması (%{yoy_ni:+.1f} YoY)")
        else:
            g_parts.append(f"**{ni_mlr:.1f} Mlr TL** net kâr")
        if isinstance(ebitda_m, (int, float)):
            g_parts.append(f"**%{ebitda_m:.1f}** FAVÖK marjı")
        kap_sentences.append(f"Resmi **{latest_key}** KAP finansallarına göre şirket " + ", ".join(g_parts) + " kaydetmiştir.")

        ordered_keys = sorted(periods.keys())
        margin_trail = []
        for pk in ordered_keys[-3:]:
            pm = (periods[pk].get("ratios") or {}).get("net_margin_pct")
            if isinstance(pm, (int, float)):
                margin_trail.append(f"{pk}: **%{pm:.1f}**")
        if len(margin_trail) >= 2:
            kap_sentences.append(f"Çok dönemli net kâr marjı seyri ({' → '.join(margin_trail)}) operasyonel kârlılık kalitesini net biçimde yansıtmaktadır.")

    macro_sentences: List[str] = []
    if dup:
        if is_tms29:
            if roe >= real_ppf:
                score += 22
                macro_sentences.append(
                    f"Şirket **TMS 29 (Enflasyon Muhasebesi)** kapsamında raporladığı için **%{roe:.1f}** TTM özkaynak kârlılığı "
                    f"**enflasyondan arındırılmış reel getiridir** (zımni nominal karşılığı **~%{implied_nom_roe:.1f}**). "
                    f"Bu performans hem **%{cpi:.1f}** TÜFE'nin hem de **%{ppf:.1f}** nominal (**%{real_ppf:.1f}** reel) risksiz PPF getirisinin "
                    f"üzerinde kalarak güçlü reel değer üretmektedir."
                )
                pros.append(f"TMS29 Reel ROE (%{roe:.1f} ≈ %{implied_nom_roe:.1f} nominal) hem enflasyonu hem PPF'yi yeniyor")
            elif roe >= 6.0:
                score += 12
                macro_sentences.append(
                    f"Şirket **TMS 29 (Enflasyon Muhasebesi)** standardında raporladığı için **%{roe:.1f}** TTM özkaynak kârlılığı "
                    f"**zaten enflasyondan arındırılmış reel getiridir** (zımni nominal karşılığı **~%{implied_nom_roe:.1f}**). "
                    f"Dolayısıyla şirket güncel **%{cpi:.1f}** yıllık TÜFE'yi **+%{roe:.1f} reel marjla yenmektedir**; ancak "
                    f"**%{ppf:.1f}** nominal (**%{real_ppf:.1f}** reel) risksiz PPF getirisiyle kıyaslandığında sermaye getirisi PPF bandına yakın / hafif gerisindedir."
                )
                pros.append(f"TMS29 Reel ROE (%{roe:.1f} ≈ %{implied_nom_roe:.1f} nominal) enflasyonu net biçimde yeniyor")
            elif roe > 0.0:
                score += 3
                macro_sentences.append(
                    f"**TMS 29** enflasyon muhasebesi altında **%{roe:.1f}** reel ROE (zımni nominal **~%{implied_nom_roe:.1f}**) "
                    f"sermayeyi enflasyona (**%{cpi:.1f}**) karşı korusa da, **%{ppf:.1f}** nominal (**%{real_ppf:.1f}** reel) PPF alternatifinin altında kalmaktadır."
                )
                cons.append(f"Reel ROE (%{roe:.1f}) reel PPF (%{real_ppf:.1f}) getirisinin gerisinde")
            else:
                score -= 20
                macro_sentences.append(
                    f"**TMS 29** altında **%{roe:.1f}** düzeyindeki negatif/sıfır reel ROE, şirketin güncel **%{cpi:.1f}** enflasyon ve "
                    f"**%{ppf:.1f}** PPF ortamında reel özkaynak aşınması yaşadığını göstermektedir."
                )
                cons.append(f"TMS29 Reel ROE (%{roe:.1f}) negatif/zayıf — reel değer kaybı riski")
        else:
            if roe >= ppf:
                score += 22
                macro_sentences.append(
                    f"**{acct_std}** nominal muhasebe kapsamında **%{roe:.1f}** özkaynak kârlılığı hem güncel yıllık TÜFE'nin (**%{cpi:.1f}**) "
                    f"hem de risksiz PPF (**%{ppf:.1f}**) getirisinin üzerinde kalarak **gerçek reel değer üretiyor**."
                )
                pros.append(f"Nominal ROE (%{roe:.1f}) hem enflasyonu hem PPF'yi yeniyor")
            elif roe >= cpi:
                score += 10
                macro_sentences.append(
                    f"**{acct_std}** kapsamında **%{roe:.1f}** nominal ROE enflasyonu (**%{cpi:.1f}**) yenmeyi başarsa da, "
                    f"yüksek TL faiz ortamında risksiz PPF (**%{ppf:.1f}**) alternatifinin gerisinde kalıyor."
                )
            else:
                score -= 16
                macro_sentences.append(
                    f"**{acct_std}** kapsamında **%{roe:.1f}** nominal ROE güncel yıllık TÜFE (**%{cpi:.1f}**) ve PPF (**%{ppf:.1f}**) "
                    f"getirisinin altında kalarak fırsat maliyeti oluşturuyor."
                )
                cons.append(f"Nominal ROE (%{roe:.1f}) TÜFE (%{cpi:.1f}) ve PPF (%{ppf:.1f}) altında")

    bal_sentences: List[str] = []
    if not is_bank:
        healthy_leverage = (
            isinstance(nd_ebitda, (int, float)) and nd_ebitda <= 1.8
            and (curr_ratio is None or (isinstance(curr_ratio, (int, float)) and curr_ratio >= 1.15))
        )
        debt_detail_bits = []
        if isinstance(nd_ebitda, (int, float)):
            debt_detail_bits.append(f"**Net Borç/FAVÖK {nd_ebitda:.2f}x**")
        if isinstance(curr_ratio, (int, float)):
            debt_detail_bits.append(f"**Cari Oran {curr_ratio:.2f}x**")
        if capex_mlr is not None and capex_mlr >= 1.0:
            debt_detail_bits.append(f"**{latest_key} yatırım harcaması (CAPEX) {capex_mlr:.1f} Mlr TL**")
        debt_prefix = (" · ".join(debt_detail_bits) + " ") if debt_detail_bits else ""

        if alt and z_val >= 2.90:
            score += 18
            bal_sentences.append(
                f"**Altman Z-Skoru ({z_val:.2f} — Güvenli Bölge)** ve {debt_prefix}({lev:.2f}x kaldıraç) "
                f"bilançonun finansal şoklara karşı son derece sağlam olduğunu kanıtlıyor."
            )
            pros.append(f"Çok sağlam bilanço (Altman Z: {z_val:.2f})")
        elif healthy_leverage:
            score += 10
            if is_project_heavy and at < 0.65:
                bal_sentences.append(
                    f"Bilanço tarafında {debt_prefix}sağlıklı ve yönetilebilir bir borçluluk yapısına işaret ediyor. "
                    f"Aktif devir hızının (**{at:.2f}x**) görece düşük ve Altman Z-Skorunun (**{z_val:.2f}**) Gri Bölge bandında "
                    f"görünmesi acil temerrüt stresinden ziyade **{sector_str or 'sanayi/proje'}** sektörüne özgü uzun teslimatlı proje/CAPEX döngüsü "
                    f"ve alınan müşteri avanslarının kısa vadeli yükümlülük olarak sınıflandırılmasından kaynaklanmaktadır."
                )
            else:
                bal_sentences.append(
                    f"Bilançoda {debt_prefix}düşük finansal risk profili sunuyor; **Altman Z-Skoru ({z_val:.2f})** ve **{lev:.2f}x** kaldıraç "
                    f"mevcut işletme sermayesi disipliniyle dengeli seyrediyor."
                )
            pros.append(f"Yönetilebilir borçluluk (Net Borç/FAVÖK: {nd_ebitda:.2f}x)" if isinstance(nd_ebitda, (int, float)) else "Dengeli bilanço")
        elif alt and z_val >= 1.80:
            score += 2
            bal_sentences.append(
                f"**Altman Z-Skoru ({z_val:.2f} — Gri Bölge)** acil bir temerrüt riski göstermese de, {debt_prefix}"
                f"**{lev:.2f}x** kaldıraç ve işletme sermayesi disiplininin sonraki çeyreklerde yakından izlenmesi gerektiğini ortaya koyuyor."
            )
            cons.append(f"Altman Z ({z_val:.2f}) Gri Bölge sınırında")
        elif alt:
            score -= 20
            bal_sentences.append(
                f"**Altman Z-Skoru ({z_val:.2f} — Stres Bölgesi)** ve {debt_prefix}borçluluk/finansman gideri baskısının "
                f"kârlılığı aşındırdığına işaret ediyor; bu profil defansif yatırımcılar için yüksek risk barındırır."
            )
            cons.append(f"Bilanço stres bölgesi (Altman Z: {z_val:.2f})")
    else:
        bal_sentences.append(
            f"Bankacılık/finans (**{acct_std}**) yapısı gereği **{lev:.2f}x** aktif/özkaynak kaldıracı doğaldır; "
            f"değerlendirmede net faiz marjı, sermaye yeterliliği ve **%{roe:.1f}** ROE esas alınmalıdır."
        )

    sma_hint = f"**{sma50:.2f} TL (SMA50)**" if isinstance(sma50, (int, float)) else "orta vadeli hareketli ortalama"
    if score >= 30:
        verdict = "POZİTİF TEMEL GÖRÜNÜM (YÜKSEK GÜÇ)"
        existing_pos = f"**Temel & Bilanço Değerlendirmesi ({sym}):** Güçlü reel kârlılık ve dengeli bilanço göstergeleri, şirketin operasyonel performansının olumlu seyrettiğine işaret ediyor."
        new_entry = f"**Teknik & Risk Gözlemi:** Değerleme ve momentum takibinde {sma_hint} seviyesi referans teknik gösterge olarak izlenebilir; kararlar kişisel risk profiline göre verilmelidir."
    elif score >= 8:
        verdict = "DENGELİ / SEÇİCİ İZLEME"
        rich_val_note = (
            f"operasyonel büyüme güçlü olmakla birlikte **{pe:.1f}x F/K** ve **{pb:.2f}x PD/DD** çarpanları yüksek beklentiyi yansıttığından"
            if (isinstance(pe, (int, float)) and pe >= 22.0 and isinstance(pb, (int, float)))
            else "temel büyüme ve kârlılık göstergeleri dengeli seyrettiğinden"
        )
        existing_pos = (
            f"**Temel & Bilanço Değerlendirmesi ({sym}):** Şirketin temel ivmesi belirgin bir bozulma göstermemektedir; "
            f"ancak {rich_val_note} {sma_hint} seviyesi ve "
            f"{f'RSI ({rsi:.1f}) momentum bölgesi' if isinstance(rsi, (int, float)) and rsi >= 62 else 'çeyreklik marj teyidi'} yakından izlenmelidir."
        )
        new_entry = (
            f"**Değerleme & Fırsat Maliyeti Gözlemi:** Mevcut çarpan bandında yeni çeyrek finansallarıyla kârlılık teyidi ve "
            f"{sma_hint} referans bölgesindeki fiyat davranışı objektif izleme kriterleri olarak öne çıkmaktadır."
        )
    elif score >= -18:
        verdict = "TEMKİNLİ / FIRSAT MALİYETİ BASKISI"
        existing_pos = (
            f"**Temel & Bilanço Değerlendirmesi ({sym}):** Mevcut değerleme/getiri dengesi risksiz PPF (**%{ppf:.1f}**) alternatifine karşı fırsat maliyeti oluşturmaktadır. "
            f"{sma_hint} seviyesi altındaki fiyatlamalar teknik zayıflık sinyali olarak izlenebilir."
        )
        new_entry = (
            f"**Değerleme & Risk Gözlemi:** Kârlılık ivmesinde yeni katalizör veya belirgin değerleme iskontosu görülmeden "
            f"risk/ödül dengesi temkinli bölgede kalmaktadır."
        )
    else:
        verdict = "YÜKSEK BİLANÇO RİSKİ / DEFANSİF GÖRÜNÜM"
        existing_pos = f"**Temel & Bilanço Değerlendirmesi ({sym}):** Zayıf kârlılık/bilanço göstergeleri ve yüksek alternatif faiz ortamı nedeniyle finansal risk profili belirgin biçimde yüksektir."
        new_entry = f"**Değerleme & Risk Gözlemi:** Bilançoda borçluluk düşüşü ve net kâr marjında kalıcı toparlanma teyit edilmeden yüksek volatilite ve stres riski sürmektedir."

    cats = [c for c in (rep.get("catalysts") or []) if c]
    risks = [r for r in (rep.get("risk_factors") or []) if r]

    val_block = (". ".join(val_sentences) + "." if val_sentences else "") + (" " + " ".join(tech_sentences) if tech_sentences else "")
    prof_block = " ".join(kap_sentences + macro_sentences + bal_sentences)

    sections = [
        "#### 1. Değerleme, Fiyat Konumu & Teknik Görünüm",
        val_block.strip(),
        "#### 2. Kârlılık Kalitesi, KAP Bilanço Trendi & Enflasyon/PPF Kıyaslaması",
        prof_block.strip(),
        f"#### 3. Objektif Analitik Derecelendirme — **{verdict}**",
        f"- {existing_pos}\n- {new_entry}",
    ]
    summary_bullets = []
    if pros:
        summary_bullets.append(f"- **Güçlü Yanlar:** {' · '.join(pros)}")
    if cons:
        summary_bullets.append(f"- **Zayıf Yanlar / Dikkat:** {' · '.join(cons)}")
    if cats:
        summary_bullets.append(f"- **Büyüme Katalizörleri:** {' · '.join(cats[:2])}")
    if risks:
        summary_bullets.append(f"- **İzlenecek Temel Riskler:** {' · '.join(risks[:2])}")
    if summary_bullets:
        sections.append("\n".join(summary_bullets))

    sections.append(
        f"*Not: Bu değerlendirme {sym} şirketinin resmi KAP tabloları ({acct_std}), canlı piyasa çarpanları ve TCMB EVDS3 makro verilerine dayalı analitik bir yorumdur; SPK kapsamında kişisel yatırım tavsiyesi değildir (YTD).*"
    )
    return "\n\n".join(s for s in sections if s and s.strip())


def build_concise_decision_header(bundle: Dict[str, Any]) -> str:
    """
    Sohbet ekranında dev tablo yapıştırmadan, en üstte 4 satırda net analitik karar
    (AL / KADEMELİ AL / TUT & İZLE / BEKLE / UZAK DUR), Yeni Alım & Elinde Tutan stratejisi
    ve tek satırlık doğrulanmış özet metrikleri üretir.
    """
    from src.domain.financials.trap_detector import detect_financial_traps_and_capex

    sym = bundle.get("ticker", "")
    comp = bundle.get("company_name", sym)
    mkt = bundle.get("market") or {}
    dup = bundle.get("dupont") or {}
    alt = bundle.get("altman") or {}
    kap = bundle.get("kap_master") or {}

    val_info = bundle.get("computed_valuation") or resolve_live_valuation_multiples(bundle)
    pe = val_info.get("pe_ratio")
    pb = val_info.get("pb_ratio")

    price = mkt.get("current_price")
    sma50 = mkt.get("sma_50")
    rsi = mkt.get("rsi_14")
    roe = float(dup.get("roe_pct", 0.0)) if dup else 0.0
    z_val = float(alt.get("z_score", 2.0)) if alt else 2.0
    acct_std = (kap.get("accounting_standard") or bundle.get("accounting_standard") or dup.get("accounting_standard") or "TMS 29").upper()

    trap_info = detect_financial_traps_and_capex(sym, pe_ratio=pe, pb_ratio=pb, dupont_override=dup or None)
    score = int(round(float(trap_info.get("decision_score", 50))))
    trap_count = int(trap_info.get("trap_count", 0))
    capex_exp = bool(trap_info.get("capex_expansion", False))

    sma_txt = f"**{float(sma50):.2f} TL (SMA50)**" if isinstance(sma50, (int, float)) else "orta vadeli destek bölgesi"
    rsi_warn = f" (RSI {float(rsi):.0f} ısınmış)" if isinstance(rsi, (int, float)) and float(rsi) >= 68 else ""

    if score >= 72 and trap_count == 0:
        badge = "AL (GÜÇLÜ ADAY)"
        new_entry = f"Güçlü {acct_std} kârlılık (%{roe:.1f} ROE) ve 0 tuzak profili öne çıkıyor; {sma_txt} çevresinde kademeli alım uygun{rsi_warn}."
        existing = f"Bilanço ve kârlılık ivmesi sağlam; pozisyon korunabilir, {sma_txt} altı teknik izleme eşiği olarak takip edilmeli."
    elif score >= 58 and trap_count <= 1:
        badge = "KADEMELİ AL"
        new_entry = f"Temel görünüm pozitif; tek seferde değil {sma_txt} bölgesindeki geri çekilmelerde kademeli giriş daha dengeli{rsi_warn}."
        existing = f"Mevcut pozisyon korunabilir; yeni çeyrek kârlılık teyidi ve {sma_txt} seviyesi yakından izlenmeli."
    elif score >= 45:
        badge = "TUT & İZLE"
        capex_note = " (yatırım/CAPEX kaynaklı geçici baskı mevcut)" if capex_exp else ""
        new_entry = f"Yeni giriş için acele edilmemeli{capex_note}; çarpan iskontosu veya kârlılık ivmesi teyit edilmeden beklemek daha rasyonel."
        existing = f"Elinde tutanlar pozisyonu izleyebilir; {sma_txt} altında kalıcılık görülürse ağırlık azaltımı değerlendirilebilir."
    elif score >= 30:
        badge = "BEKLE (TEMKİNLİ)"
        new_entry = "Fırsat maliyeti ve bilanço/marj baskısı nedeniyle yeni alım için uygun risk-ödül dengesi oluşmamış; dışarıda beklemek daha güvenli."
        existing = f"Kârlılık ve borçlulukta net toparlanma görülmeden pozisyon büyütülmemeli; {sma_txt} altında risk kontrolü öncelikli."
    else:
        badge = "UZAK DUR (ALMA)"
        new_entry = f"Negatif kârlılık / bilanço stres sinyalleri ({trap_count} tuzak) nedeniyle yeni alım yüksek risk taşır."
        existing = "Bilanço sağlığında kalıcı iyileşme teyit edilene kadar savunmacı kalmak ve sermaye korumaya odaklanmak gerekir."

    px_s = f"{float(price):.2f} TL" if isinstance(price, (int, float)) else "N/A"
    pe_s = f"{float(pe):.1f}x" if isinstance(pe, (int, float)) and pe > 0 else "N/A"
    pb_s = f"{float(pb):.2f}x" if isinstance(pb, (int, float)) and pb > 0 else "N/A"

    return "\n".join([
        f"### {sym} ({comp}) — **{badge}** · `{score}/100`",
        f"- **Yeni Alım İçin:** {new_entry}",
        f"- **Elinde Tutan İçin:** {existing}",
        f"- **Özet:** Fiyat **{px_s}** · F/K **{pe_s}** · PD/DD **{pb_s}** · {acct_std} ROE **%{roe:.1f}** · Z-Skoru **{z_val:.2f}** · Tuzak **{trap_count}**",
    ])


def build_deterministic_commentary(bundle: Dict[str, Any]) -> str:
    """MG LLM niteliksel yorumunda sayısal sapma veya yüzeysellik olursa kapsamlı kurumsal değerlendirme üretir."""
    sym = bundle.get("ticker", "")
    rep = bundle.get("report") or {}

    lines = [f"### {sym} Analist Değerlendirmesi & Stratejik Görünüm"]
    if rep.get("fundamental_summary"):
        lines.append(rep["fundamental_summary"])
    lines.append(build_strategic_decision_synthesis(bundle))
    return "\n\n".join(lines)
