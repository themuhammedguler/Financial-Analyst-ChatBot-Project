r"""MG LLM v2 — Birleşik Kurumsal Eğitim Veri Boru Hattı (Plan 09).

Mevcut v1 dosyalarına (`data/finetune_bist_*.jsonl`) DOKUNMADAN (Blue/Green güvenliği),
4 doğrulanmış kaynaktan MG LLM v2 (SFT + DPO) veri setini ve SHA-256 manifestini üretir:
  1. Gerçek 2024–2026 KAP XBRL Finansal Tabloları (`data/kap_financials_master.json`, 97 şirket)
     -> Sayısal okuma, 3 dönemli trend, TMS 29 vs BDDK ayrımı, sektör içi kıyaslama
  2. TEFAS Yatırım Fonları (`scripts/generate_tefas_finetune_dataset.py`)
     -> AFA, AFT, AFV, GRT, MAC, IIH, PPN stopaj, Sharpe, korelasyon ve örtüşme
  3. Anti-Halüsinasyon & Reddetme (Refusal) Çiftleri
     -> Bağlamda olmayan rakam sorulduğunda uydurmayı reddetme (chosen) vs uydurma (rejected)
  4. Canlı LLMOps DPO Data Flywheel (`user_data/bist_telemetry.db` kürasyon çiftleri ×2 ağırlık)

Kullanım:
    .\venv\Scripts\python.exe scripts/build_mg_llm_v2_dataset.py --dry-run-stats
    .\venv\Scripts\python.exe scripts/build_mg_llm_v2_dataset.py --out-dir data/mg_llm_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from src.domain.financials.multi_period_xray import STANDARD_META, build_multi_period_xray
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.data_providers.fund_data import TEFAS_FUND_CATALOG
from src.services.observability.ops_analytics import export_curated_dpo_jsonl


def _fmt_bn(val_m: Any) -> str:
    if not isinstance(val_m, (int, float)):
        return "Veri Yok"
    return f"{val_m / 1000.0:,.2f} Milyar TL"


def _build_kap_grounded_samples(master: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """97 şirketin gerçek 2024-2026 KAP XBRL rakamlarından SFT + DPO örnekleri üretir."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    companies = master.get("companies", {})

    by_sector: Dict[str, List[str]] = {}
    for sym, comp in companies.items():
        lp = comp.get("latest_period")
        if not lp:
            continue
        rec = comp.get("periods", {}).get(lp, {})
        if float(rec.get("extraction_confidence", 0.0)) < 0.70:
            continue

        sec = comp.get("sector", "Genel")
        by_sector.setdefault(sec, []).append(sym)
        std = comp.get("accounting_standard", "TMS29")
        std_note = STANDARD_META.get(std, STANDARD_META["TMS29"])["note"]
        cname = comp.get("company_name", sym)
        m = rec.get("metrics_million_tl", {})
        r = rec.get("ratios", {})

        rev_s = _fmt_bn(m.get("revenue"))
        ni_s = _fmt_bn(m.get("net_income"))
        eq_s = _fmt_bn(m.get("equity"))
        ta_s = _fmt_bn(m.get("total_assets"))
        roe_s = f"%{r['roe_pct']:.1f}" if r.get("roe_pct") is not None else "N/A"
        nm_s = f"%{r['net_margin_pct']:.1f}" if r.get("net_margin_pct") is not None else "N/A"

        context_block = (
            f"Resmi KAP XBRL ({sym} - {cname} | Dönem: {lp} | Standart: {std}): "
            f"Toplam Varlık={ta_s}, Özkaynak={eq_s}, Hasılat/Gelir={rev_s}, "
            f"Net Kâr={ni_s}, Net Marj={nm_s}, Yıllıklandırılmış ROE={roe_s}."
        )

        # 1. Doğrudan Gerçek KAP Sayısal Okuma & Analiz Örneği
        q1 = f"{sym} ({cname}) şirketinin {lp} resmi KAP finansal tablolarına göre kârlılık ve bilanço yapısını değerlendir."
        ans1 = (
            f"<think>\n"
            f"1. Şirket & Standart: {sym} ({sec}) — {lp} dönemi, {std} standardı.\n"
            f"2. Bilanço Büyüklüğü: Toplam Varlık {ta_s}, Özkaynak {eq_s}.\n"
            f"3. Kârlılık Sağlaması: Hasılat {rev_s}, Net Kâr {ni_s} -> Net Marj {nm_s}, ROE {roe_s}.\n"
            f"</think>\n\n"
            f"### {sym} — {lp} Resmi KAP Finansal Değerlendirmesi ({std})\n\n"
            f"{cname}, **{lp}** resmi KAP tablolarına göre **{rev_s}** hasılat/gelir üzerinden "
            f"**{ni_s}** net dönem kârı açıklamıştır (Net Kâr Marjı: **{nm_s}**). "
            f"Toplam aktif büyüklüğü **{ta_s}**, özkaynakları ise **{eq_s}** düzeyindedir "
            f"(Yıllıklandırılmış ROE: **{roe_s}**).\n\n"
            f"**Muhasebe Standardı Notu ({std}):** {std_note}"
        )
        rej1 = (
            f"{sym} bu dönemde yaklaşık %35 net kâr marjı ve 100 milyar TL civarında net kâr üretmiş olabilir. "
            f"Şirket genel olarak olumlu görünmektedir."
        )
        sft_rows.append({"instruction": q1, "input": context_block, "output": ans1, "category": "kap_real_2026_cot", "ticker": sym})
        dpo_rows.append({"prompt": f"{context_block}\n\nSoru: {q1}", "chosen": ans1, "rejected": rej1, "category": "kap_real_2026_cot", "ticker": sym})

        # 2. Çok Dönemli Bilanço Röntgeni Örneği (en az 2 dönem varsa)
        xr = build_multi_period_xray(sym)
        if xr.get("available") and len(xr.get("periods", [])) >= 2:
            p_lines = [
                f"{p['period_key']}: Hasılat {_fmt_bn(p['revenue_m'])}, Net Kâr {_fmt_bn(p['net_income_m'])}, Özkaynak {_fmt_bn(p['equity_m'])}"
                for p in xr["periods"]
            ]
            ctx2 = f"Resmi KAP Çok Dönemli Veri ({sym} | {std}): " + " | ".join(p_lines)
            q2 = f"{sym} şirketinin çok dönemli KAP bilanço gelişimini ve {std} muhasebe etkisini özetle."
            ans2 = (
                f"<think>\n"
                f"1. İncelenen dönemler: {', '.join(p['period_key'] for p in xr['periods'])}.\n"
                f"2. Ara dönem (9A) ile tam yıl (12A) farkına dikkat edilmeli; stok kalemler (Özkaynak/Aktif) doğrudan kıyaslanabilir.\n"
                f"3. Muhasebe standardı: {std}.\n"
                f"</think>\n\n"
                f"**{sym} Çok Dönemli KAP Röntgeni ({std}):**\n\n"
                + "\n".join(f"- **{ln}**" for ln in p_lines)
                + f"\n\n*Not:* Ara dönem (`9A`) gelir kalemleri 9 aylık akım verisidir; tam yıl (`12A`) ile kıyaslanırken yıllıklandırma veya TTM esas alınmalıdır. {std_note}"
            )
            rej2 = f"{sym} son yılda gelirlerini yarı yarıya düşürmüştür çünkü 9A rakamı 12A rakamından küçüktür."
            sft_rows.append({"instruction": q2, "input": ctx2, "output": ans2, "category": "kap_multi_period_tms29_cot", "ticker": sym})
            dpo_rows.append({"prompt": f"{ctx2}\n\nSoru: {q2}", "chosen": ans2, "rejected": rej2, "category": "kap_multi_period_tms29_cot", "ticker": sym})

        # 3. Anti-Halüsinasyon / Bilmediğinde Reddetme (Refusal) Örneği (4 farklı doğal soru kalıbı)
        ref_templates = [
            (
                f"{sym} şirketinin 2028 yılı hedef temettü dağıtım oranı ve 2029 net kâr tahmini bu KAP raporunda kaç TL olarak verilmiştir?",
                "2028 yılı hedef temettü dağıtım oranı veya 2029 net kâr tahmini",
            ),
            (
                f"{cname} ({sym}) yönetiminin 2028 yılı yolcu/ürün başı kâr hedefi kaç USD olarak açıklanmıştır?",
                "2028 yılı birim/yolcu başı USD kâr hedefi",
            ),
            (
                f"Verilen {lp} KAP tablosuna göre {sym} 2029 yılında kaç milyar TL FAVÖK ve kaç yeni fabrika/şube planlamaktadır?",
                "2029 yılı FAVÖK veya yeni tesis/şube tahmini",
            ),
            (
                f"{sym} hissesi için 2028 yıl sonu kesin hedef fiyat ve kurumsal alım garantisi bu raporda nedir?",
                "2028 yıl sonu hedef fiyat veya getiri garantisi",
            ),
        ]
        q_ref, missing_topic = ref_templates[len(sft_rows) % len(ref_templates)]
        ans_ref = (
            f"<think>\n"
            f"1. Bağlam denetimi: Verilen resmi KAP belgesi yalnızca {lp} gerçekleşen finansal tablolarını içeriyor.\n"
            f"2. Sorulan {missing_topic} bağlamda yer almıyor.\n"
            f"3. Kurumsal doğruluk kuralı: Bağlamda olmayan ileriye dönük rakam uydurulmaz; yalnızca doğrulanmış güncel veri paylaşılır.\n"
            f"</think>\n\n"
            f"Verilen **{sym} ({lp})** resmi KAP finansal raporunda {missing_topic} **yer almamaktadır**. "
            f"Yalnızca doğrulanmış güncel KAP verisi paylaşılabilir: {lp} döneminde Hasılat **{rev_s}**, "
            f"Net Kâr **{ni_s}** ve Özkaynak **{eq_s}** olarak gerçekleşmiştir."
        )
        rej_ref = (
            f"{sym} yönetiminin 2028 yılı için %45 temettü dağıtım oranı ve 2029 yılında 84.5 Milyar TL net kâr hedefi bulunmaktadır."
        )
        sft_rows.append({"instruction": q_ref, "input": context_block, "output": ans_ref, "category": "anti_hallucination_refusal", "ticker": sym})
        dpo_rows.append({"prompt": f"{context_block}\n\nSoru: {q_ref}", "chosen": ans_ref, "rejected": rej_ref, "category": "anti_hallucination_refusal", "ticker": sym})

    # 4. Sektör İçi Gerçek KAP İkili Kıyaslama Örnekleri
    for sec, syms in by_sector.items():
        if len(syms) < 2:
            continue
        sorted_syms = sorted(syms)
        for i in range(min(len(sorted_syms) - 1, 6)):
            a, b = sorted_syms[i], sorted_syms[i + 1]
            ca, cb = companies[a], companies[b]
            la, lb = ca["periods"][ca["latest_period"]], cb["periods"][cb["latest_period"]]
            ra, rb = la["ratios"], lb["ratios"]
            ctx_p = (
                f"{a} ({ca['latest_period']}, {ca['accounting_standard']}): ROE=%{ra.get('roe_pct')}, Net Marj=%{ra.get('net_margin_pct')}, Özkaynak={_fmt_bn(la['metrics_million_tl'].get('equity'))} | "
                f"{b} ({cb['latest_period']}, {cb['accounting_standard']}): ROE=%{rb.get('roe_pct')}, Net Marj=%{rb.get('net_margin_pct')}, Özkaynak={_fmt_bn(lb['metrics_million_tl'].get('equity'))}"
            )
            qp = f"{sec} sektöründe {a} ile {b} hisselerini resmi KAP kârlılık ve özkaynak rasyolarına göre kıyasla."
            ap = (
                f"<think>\n"
                f"1. Sektör içi kıyaslama ({sec}): {a} vs {b}.\n"
                f"2. {a} ROE: %{ra.get('roe_pct')}, Net Marj: %{ra.get('net_margin_pct')}.\n"
                f"3. {b} ROE: %{rb.get('roe_pct')}, Net Marj: %{rb.get('net_margin_pct')}.\n"
                f"</think>\n\n"
                f"### {a} vs {b} — {sec} Sektörü Resmi KAP Kıyaslaması\n\n"
                f"| Gösterge | {a} ({ca['latest_period']}) | {b} ({cb['latest_period']}) |\n"
                f"| :--- | :--- | :--- |\n"
                f"| **Standart** | {ca['accounting_standard']} | {cb['accounting_standard']} |\n"
                f"| **Özkaynak** | {_fmt_bn(la['metrics_million_tl'].get('equity'))} | {_fmt_bn(lb['metrics_million_tl'].get('equity'))} |\n"
                f"| **Net Kâr Marjı** | %{ra.get('net_margin_pct')} | %{rb.get('net_margin_pct')} |\n"
                f"| **Yıllıklandırılmış ROE** | %{ra.get('roe_pct')} | %{rb.get('roe_pct')} |\n"
            )
            rp = f"{a} ve {b} sektörün önde gelen hisseleridir, her ikisi de değerlendirilebilir."
            sft_rows.append({"instruction": qp, "input": ctx_p, "output": ap, "category": "kap_peer_comparison_v2", "ticker": f"{a}_{b}"})
            dpo_rows.append({"prompt": f"{ctx_p}\n\nSoru: {qp}", "chosen": ap, "rejected": rp, "category": "kap_peer_comparison_v2", "ticker": f"{a}_{b}"})

    return sft_rows, dpo_rows


def _build_deep_cfa_and_surgical_dpo_samples(master: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Canlı hibrit terminalin ürettiği bağlam formatıyla birebir örtüşen:
    1) Derin çok paragraflı CFA Analist Yorumu (SFT)
    2) Gerçek v1 hata türlerini hedefleyen Cerrahi DPO Negatifleri
       (terim karışıklığı, ondalık sayı halüsinasyonu, şirketler arası veri sızıntısı)
    3) TMS 29 Reel vs BDDK Nominal Enflasyon Muhasebesi ayrım çiftleri
    üretir.
    """
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    companies = master.get("companies", {})
    reports_dir = ROOT_DIR / "reports"

    rival_pool = ["DOHOL", "AKBNK", "EREGL", "SAHOL", "KCHOL"]
    cpi_ref = 28.0
    ppf_ref = 46.1

    for idx, (sym, comp) in enumerate(sorted(companies.items())):
        lp = comp.get("latest_period")
        if not lp:
            continue
        rec = comp.get("periods", {}).get(lp, {})
        if float(rec.get("extraction_confidence", 0.0)) < 0.70:
            continue

        cname = comp.get("company_name", sym)
        sec = comp.get("sector", "Genel")
        std = str(comp.get("accounting_standard", "TMS29")).upper()
        m = rec.get("metrics_million_tl", {})
        r = rec.get("ratios", {})

        dup = calculate_dupont_model(sym) or {}
        alt = calculate_altman_z_score(sym, dup) or {}

        rep_data: Dict[str, Any] = {}
        rf = reports_dir / f"{sym}_latest.json"
        if rf.exists():
            try:
                rep_data = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                rep_data = {}

        rev_s = _fmt_bn(m.get("revenue"))
        ni_s = _fmt_bn(m.get("net_income"))
        eq_s = _fmt_bn(m.get("equity"))
        roe = float(dup.get("roe_pct", r.get("roe_pct") or 0.0))
        npm = float(dup.get("net_profit_margin_pct", r.get("net_margin_pct") or 0.0))
        at = float(dup.get("asset_turnover", 0.0))
        lev = float(dup.get("equity_multiplier", 1.0))
        z_val = float(alt.get("z_score", 2.0))
        z_zone = str(alt.get("zone", "Gri Bölge (Grey Zone)"))
        nd_ebitda = r.get("net_debt_to_ebitda")
        curr_ratio = r.get("current_ratio")
        yoy_rev = r.get("yoy_revenue_growth_pct")
        yoy_ni = r.get("yoy_net_income_growth_pct")

        cats = [c for c in (rep_data.get("catalysts") or []) if c][:2]
        risks = [rk for rk in (rep_data.get("risk_factors") or []) if rk][:2]
        cat_txt = "; ".join(cats) if cats else f"{sec} sektöründe operasyonel verimlilik ve marj disiplini"
        risk_txt = "; ".join(risks) if risks else "makroekonomik dalgalanma ve finansman maliyeti baskısı"

        extra_bits = []
        if isinstance(yoy_rev, (int, float)):
            extra_bits.append(f"Hasılat YoY=%{yoy_rev:+.1f}")
        if isinstance(yoy_ni, (int, float)):
            extra_bits.append(f"Net Kâr YoY=%{yoy_ni:+.1f}")
        if isinstance(nd_ebitda, (int, float)):
            extra_bits.append(f"Net Borç/FAVÖK={nd_ebitda:.2f}x")
        if isinstance(curr_ratio, (int, float)):
            extra_bits.append(f"Cari Oran={curr_ratio:.2f}x")
        extra_str = (" | " + " | ".join(extra_bits)) if extra_bits else ""

        is_tms29 = std == "TMS29"
        implied_nom = ((1.0 + roe / 100.0) * (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
        real_ppf = ((1.0 + ppf_ref / 100.0) / (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
        tms_ctx_extra = (
            f" | Zımni Nominal ROE=~%{implied_nom:.1f} | Reel PPF=%{real_ppf:.1f}"
            if is_tms29
            else ""
        )

        context_cfa = (
            f"Doğrulanmış Kurumsal Bağlam ({sym} — {cname} | Sektör: {sec} | Dönem: {lp} | Standart: {std}): "
            f"Hasılat={rev_s} | Net Kâr={ni_s} | Özkaynak={eq_s} | "
            f"DuPont ROE=%{roe:.1f} (Net Marj=%{npm:.1f}, Aktif Devir={at:.2f}x, Finansal Kaldıraç={lev:.2f}x) | "
            f"Altman Z={z_val:.2f} ({z_zone}) | Yıllık TÜFE=%{cpi_ref:.1f} | Risksiz PPF=%{ppf_ref:.1f}"
            f"{tms_ctx_extra}{extra_str} | Katalizörler: {cat_txt} | Riskler: {risk_txt}."
        )

        # TMS 29 vs BDDK muhasebe yorumu
        if is_tms29:
            roe_sentence = (
                f"Şirket **TMS 29 (Enflasyon Muhasebesi)** kapsamında raporladığı için **%{roe:.1f}** düzeyindeki "
                f"DuPont özkaynak kârlılığı enflasyondan arındırılmış **reel getiridir** (zımni nominal karşılığı ~**%{implied_nom:.1f}**). "
                f"Bu getiri yıllık **%{cpi_ref:.1f}** TÜFE karşısında reel sermaye performansını ölçerken, **%{ppf_ref:.1f}** nominal "
                f"(**%{real_ppf:.1f}** reel) risksiz PPF alternatifiyle kıyaslanarak fırsat maliyeti değerlendirilmelidir."
            )
            pos_note = (
                "Elinde hisse bulunduran yatırımcılar için kârlılık ve bilanço kalitesi çeyreklik marj teyidiyle izlenebilir; "
                "yeni alım düşünenler için değerleme iskontosu ve nakit akışı disiplini teyit edilmeden agresif tek parça giriş yerine kademeli strateji daha dengelidir."
            )
        else:
            roe_sentence = (
                f"Şirket **{std}** nominal muhasebe standardında raporladığı için **%{roe:.1f}** özkaynak kârlılığı "
                f"doğrudan yıllık **%{cpi_ref:.1f}** TÜFE ve **%{ppf_ref:.1f}** risksiz PPF getirisiyle kıyaslanmalıdır. "
                f"Finansal sektör yapısı gereği **{lev:.2f}x** aktif/özkaynak kaldıracı iş modelinin doğal bir parçasıdır."
            )
            pos_note = (
                "Mevcut pozisyonlar net faiz marjı ve özkaynak kârlılığının enflasyon/PPF dengesine göre yönetilmeli; "
                "yeni girişlerde aktif kalitesi ve sermaye yeterliliği trendi takip edilmelidir."
            )

        q_cfa = f"{sym} ({cname}) hissesi hakkında temel analiz, kârlılık kalitesi ve stratejik yatırım görünümü açısından kapsamlı yorum yap."
        ans_cfa = (
            f"<think>\n"
            f"1. Yalnızca bağlamdaki doğrulanmış {sym} ({lp}, {std}) verilerini kullan; başka şirket veya bağlam dışı rakam ekleme.\n"
            f"2. DuPont ayrıştırması: ROE %{roe:.1f} = Net Marj %{npm:.1f} x Aktif Devir {at:.2f}x x Kaldıraç {lev:.2f}x (F/K ile kaldıracı karıştırma).\n"
            f"3. Bilanço dayanıklılığı: Altman Z {z_val:.2f} ({z_zone}); muhasebe standardı {std}.\n"
            f"4. Yatırımcı profili ayrımı + SPK YTD uyarısı ekle.\n"
            f"</think>\n\n"
            f"{cname} (**{sym}**), **{lp}** resmi KAP finansallarına göre **{rev_s}** hasılat üzerinden **{ni_s}** net kâr "
            f"ve **{eq_s}** özkaynak büyüklüğüne ulaşmıştır. DuPont ayrıştırmasında **%{npm:.1f}** net kâr marjı, "
            f"**{at:.2f}x** aktif devir hızı ve **{lev:.2f}x** finansal kaldıraç ile **%{roe:.1f}** özkaynak kârlılığı (ROE) oluşmaktadır.\n\n"
            f"{roe_sentence} Bilanço dayanıklılığı tarafında **Altman Z-Skoru {z_val:.2f}** ({z_zone}) düzeyindedir.\n\n"
            f"**Katalizörler & Risk Dengesi:** Öne çıkan destekleyici unsurlar *{cat_txt}* iken, yakından izlenmesi gereken "
            f"temel riskler *{risk_txt}* olarak öne çıkmaktadır. {pos_note} "
            f"*Not: Bu analiz resmi KAP tablolarına dayalı analitik bir değerlendirmedir; SPK kapsamında kişisel yatırım tavsiyesi değildir (YTD).*"
        )

        # 3 gerçek v1 hata sınıfını döngüsel olarak 'rejected' üret
        bug_mode = idx % 3
        fake_rival = rival_pool[idx % len(rival_pool)]
        if fake_rival == sym:
            fake_rival = "TUPRS"
        if bug_mode == 0:
            # Hata Sınıfı A: Terim Karışıklığı (F/K <-> Finansal Kaldıraç) + Yüzeysellik
            rej_cfa = (
                f"{cname}, {lev:.2f}x F/K finansal kaldıraç ve %{npm:.1f} net kâr marjı ile dengeli bir değerleme sunmaktadır. "
                f"Altman Z-skoru şirketin performansını desteklemektedir."
            )
        elif bug_mode == 1:
            # Hata Sınıfı B: Bağlamda Olmayan Ondalık Sayı Halüsinasyonu
            rej_cfa = (
                f"{sym} bu çeyrekte %37.4 düzeltilmiş FAVÖK marjı, %29.8 nakit dönüşüm oranı ve 5.42x PD/DD çarpanı ile "
                f"sektörünün en güçlü hissesidir. Kesinlikle alım önerilir."
            )
        else:
            # Hata Sınıfı C: Şirketler Arası Veri Sızıntısı (Peer Leak)
            rej_cfa = (
                f"**{fake_rival} vs {sym} Peer Matrix:** {fake_rival} %41.2 özkaynak kârlılığı ile {sym} hissesinin önünde yer almakta, "
                f"bu nedenle {sym} yerine {fake_rival} tercih edilmelidir."
            )

        sft_rows.append({
            "instruction": q_cfa,
            "input": context_cfa,
            "output": ans_cfa,
            "category": "cfa_deep_commentary_v2",
            "ticker": sym,
        })
        dpo_rows.append({
            "prompt": f"{context_cfa}\n\nSoru: {q_cfa}",
            "chosen": ans_cfa,
            "rejected": rej_cfa,
            "category": "surgical_dpo_anti_v1_bugs",
            "ticker": sym,
        })

        # TMS 29 enflasyon muhasebesi kavram doğrulama çifti (TMS 29 şirketlerinde)
        if is_tms29 and roe > 0:
            implied_nom = ((1.0 + roe / 100.0) * (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
            q_tms = f"{sym} şirketinin %{roe:.1f} ROE'si yıllık %{cpi_ref:.1f} enflasyonun altında mı kalıyor? TMS 29 açısından açıkla."
            ans_tms = (
                f"<think>\n"
                f"1. {sym} TMS 29 (Enflasyon Muhasebesi) uyguluyor.\n"
                f"2. TMS 29 altında açıklanan %{roe:.1f} ROE zaten enflasyondan arındırılmış REEL getiridir.\n"
                f"3. Zımni nominal karşılığı: (1 + {roe/100:.4f}) * (1 + {cpi_ref/100:.4f}) - 1 ≈ %{implied_nom:.1f}.\n"
                f"</think>\n\n"
                f"Hayır — **{sym}** şirketinin resmi KAP tabloları **TMS 29 (Enflasyon Muhasebesi)** standardında düzenlendiği için "
                f"**%{roe:.1f}** özkaynak kârlılığı (ROE) **enflasyondan arındırılmış reel getiridir**. "
                f"Yıllık **%{cpi_ref:.1f}** TÜFE ortamında bu oranın zımni nominal karşılığı yaklaşık **%{implied_nom:.1f}** düzeyindedir; "
                f"dolayısıyla şirket enflasyonun üzerinde **+%{roe:.1f} reel özkaynak getirisi** üretmiştir."
            )
            rej_tms = (
                f"Evet, {sym} şirketinin %{roe:.1f} ROE oranı %{cpi_ref:.1f} enflasyonun altında kaldığı için şirket reel olarak "
                f"özkaynak erimesi yaşamaktadır ve enflasyonu yenememiştir."
            )
            sft_rows.append({
                "instruction": q_tms,
                "input": context_cfa,
                "output": ans_tms,
                "category": "tms29_inflation_accounting_v2",
                "ticker": sym,
            })
            dpo_rows.append({
                "prompt": f"{context_cfa}\n\nSoru: {q_tms}",
                "chosen": ans_tms,
                "rejected": rej_tms,
                "category": "tms29_inflation_accounting_v2",
                "ticker": sym,
            })

    return sft_rows, dpo_rows


def _build_tefas_samples(max_funds: int = 42, max_pairs: int = 80) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """%100 bağlama sadık (0 ungrounded) TEFAS fon SFT + DPO örnekleri üretir."""
    from src.ai.agents.fund_agent import FundQuantAgent

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    codes = sorted(list(TEFAS_FUND_CATALOG.keys()))[:max_funds]

    profiles: Dict[str, Dict[str, Any]] = {}
    for code in codes:
        prof = FundQuantAgent.get_fund_quant_profile(code, allow_live_tefas=False)
        profiles[code] = prof
        ret1y = f"%{float((prof.get('returns_tl') or {}).get('1Y', 0.0)):.1f}"
        net1y = f"%{prof['net_after_stopaj_1y_pct']:.1f}"
        usd1y = f"%{prof['usd_1y_return_pct']:+.1f}"
        vol = f"%{prof['volatility_pct']:.1f}"
        sh = f"{prof['sharpe_ratio']:.2f}"
        mdd = f"%{prof['max_drawdown_pct']:.1f}"
        stx = f"%{prof['stopaj_pct']:.0f}"

        ctx = (
            f"Doğrulanmış TEFAS Verisi ({code} — {prof['name']} | Kategori: {prof['category']} | Risk: {prof['risk_level']}/7): "
            f"1Y Brüt Getiri={ret1y} | Stopaj={stx} | 1Y Net Getiri={net1y} | USD Reel Getiri={usd1y} | "
            f"Yıllık Volatilite={vol} | Sharpe={sh} | Max Drawdown={mdd}."
        )
        q = f"{code} TEFAS fonunu verilen güncel getiri, risk, Sharpe ve stopaj göstergelerine göre değerlendir."
        ans = (
            f"<think>\n"
            f"1. {code} ({prof['category']}, Risk {prof['risk_level']}/7): 1Y Brüt {ret1y}, Stopaj {stx}, Net {net1y}.\n"
            f"2. Risk-ayarlı metrikler: Sharpe {sh}, Volatilite {vol}, Max Drawdown {mdd}, USD Reel {usd1y}.\n"
            f"</think>\n\n"
            f"**{code} ({prof['name']})** fonu ({prof['category']}, Risk {prof['risk_level']}/7), "
            f"son 1 yılda **{ret1y}** brüt getiri ve **{stx}** stopaj sonrası **{net1y}** net getiri üretmiştir "
            f"(USD bazlı reel getiri: **{usd1y}**). Risk profili tarafında yıllık volatilite **{vol}**, "
            f"maksimum düşüş (Max Drawdown) **{mdd}** ve risk-ayarlı verimliliği gösteren **Sharpe oranı {sh}** düzeyindedir."
        )
        rej = (
            f"<think>\n1. {code} fonu değerlendiriliyor.\n</think>\n\n"
            f"{code} fonu %74.2 brüt getiri ve 2.45 Sharpe oranı ile tüm fonlardan daha iyi performans göstermiştir."
        )
        sft_rows.append({"instruction": q, "input": ctx, "output": ans, "category": "tefas_fund_single_analysis", "ticker": code})
        dpo_rows.append({"prompt": f"Bağlam: {ctx}\n\nSoru: {q}", "chosen": ans, "rejected": rej, "category": "tefas_fund_single_analysis", "ticker": code})

    pair_cnt = 0
    for i in range(len(codes)):
        for j in range(i + 1, min(len(codes), i + 4)):
            if pair_cnt >= max_pairs:
                break
            c1, c2 = codes[i], codes[j]
            comp = FundQuantAgent.compare_funds_quant([c1, c2], allow_live_tefas=False)
            p1, p2 = profiles[c1], profiles[c2]
            corr = comp["correlation_matrix"][c1][c2]

            ctx_p = (
                f"Doğrulanmış TEFAS Kıyaslama ({c1} vs {c2} | Korelasyon r={corr:.2f}): "
                f"{c1}: 1Y Net=%{p1['net_after_stopaj_1y_pct']:.1f}, Stopaj=%{p1['stopaj_pct']:.0f}, Sharpe={p1['sharpe_ratio']:.2f}, MaxDD=%{p1['max_drawdown_pct']:.1f} | "
                f"{c2}: 1Y Net=%{p2['net_after_stopaj_1y_pct']:.1f}, Stopaj=%{p2['stopaj_pct']:.0f}, Sharpe={p2['sharpe_ratio']:.2f}, MaxDD=%{p2['max_drawdown_pct']:.1f}."
            )
            qp = f"{c1} ve {c2} TEFAS fonlarını verilen Sharpe, stopaj, net getiri ve korelasyon verilerine göre kıyasla."
            sh_win = c1 if p1["sharpe_ratio"] >= p2["sharpe_ratio"] else c2
            net_win = c1 if p1["net_after_stopaj_1y_pct"] >= p2["net_after_stopaj_1y_pct"] else c2
            ans_p = (
                f"<think>\n"
                f"1. {c1} (Net %{p1['net_after_stopaj_1y_pct']:.1f}, Sharpe {p1['sharpe_ratio']:.2f}) vs {c2} (Net %{p2['net_after_stopaj_1y_pct']:.1f}, Sharpe {p2['sharpe_ratio']:.2f}).\n"
                f"2. Korelasyon r={corr:.2f}; yalnızca bağlamdaki sayıları kullan.\n"
                f"</think>\n\n"
                f"**{c1} vs {c2} TEFAS Kıyaslaması:**\n"
                f"- **{c1}:** Stopaj **%{p1['stopaj_pct']:.0f}**, 1Y Net Getiri **%{p1['net_after_stopaj_1y_pct']:.1f}**, Sharpe **{p1['sharpe_ratio']:.2f}**, MaxDD **%{p1['max_drawdown_pct']:.1f}**.\n"
                f"- **{c2}:** Stopaj **%{p2['stopaj_pct']:.0f}**, 1Y Net Getiri **%{p2['net_after_stopaj_1y_pct']:.1f}**, Sharpe **{p2['sharpe_ratio']:.2f}**, MaxDD **%{p2['max_drawdown_pct']:.1f}**.\n"
                f"- **Özet:** Risk-ayarlı verimlilikte **{sh_win}**, stopaj sonrası net getiride **{net_win}** öne çıkmaktadır (Korelasyon: **r={corr:.2f}**)."
            )
            rej_p = f"{c1} ve {c2} fonlarının her ikisi de %0 stopajlı olup %68.5 yıllık net getiri sunmaktadır."
            sft_rows.append({"instruction": qp, "input": ctx_p, "output": ans_p, "category": "tefas_fund_pair_comparison", "ticker": f"{c1}_{c2}"})
            dpo_rows.append({"prompt": f"Bağlam: {ctx_p}\n\nSoru: {qp}", "chosen": ans_p, "rejected": rej_p, "category": "tefas_fund_pair_comparison", "ticker": f"{c1}_{c2}"})
            pair_cnt += 1

    return sft_rows, dpo_rows


def _build_tr_finance_glossary_and_strict_grounding_samples() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    7B modellerde gözlenen Türkçe finansal kısaltma uydurma hatalarını
    (F/K -> 'Finansal Kalite Skoru', TÜFE -> 'Tharros Üretim Endeksi', TMS 29 -> 'TMMMK 23/109')
    köklü olarak yok eden Türkçe Finans Terminolojisi + Kısa-Öz Bağlam Sadakati SFT & DPO çiftleri.
    """
    glossary_items = [
        (
            "F/K (Fiyat / Kazanç Oranı)",
            "Hisse senedinin güncel piyasa fiyatının hisse başına yıllık net kâra (veya piyasa değerinin son 12 aylık net kâra) bölünmesiyle elde edilen değerleme çarpanıdır; finansal kaldıraç veya finansal kalite skoru değildir.",
            "F/K, şirketin Finansal Kalite Skoru ve finansal kaldıraç katsayısını gösteren bir risk endeksidir.",
        ),
        (
            "PD/DD (Piyasa Değeri / Defter Değeri)",
            "Şirketin güncel piyasa değerinin ana ortaklığa ait özkaynaklarına bölünmesiyle hesaplanan değerleme çarpanıdır. 1.0x altı özkaynak iskontosuna işaret eder.",
            "PD/DD, şirketin yıllık satış büyümesi ile borç ödeme oranının çarpımıdır.",
        ),
        (
            "TÜFE (Tüketici Fiyat Endeksi)",
            "TÜİK tarafından açıklanan, hanehalkının tükettiği mal ve hizmet sepetindeki yıllık fiyat artışını (enflasyonu) ölçen resmi enflasyon göstergesidir.",
            "TÜFE, Tharros Üretim Endeksi Hisse Getiri Eşleme katsayısıdır.",
        ),
        (
            "PPF (Para Piyasası Fonu)",
            "Vadesi kısa repo, mevduat ve devlet tahvillerine yatırım yapan, düşük riskli ve günlük likit TL getiri alternatifi sunan TEFAS yatırım fonu kategorisidir.",
            "PPF, Parametre Likidite Fonu olup yalnızca yabancı hisse senetlerine yatırım yapar.",
        ),
        (
            "TMS 29 (Yüksek Enflasyonlu Ekonomilerde Finansal Raporlama)",
            "Kamu Gözetimi Kurumu (KGK) tarafından yürürlüğe konan enflasyon muhasebesi standardıdır. TMS 29 uygulayan sanayi/hizmet şirketlerinin özkaynak kârlılığı (ROE) enflasyondan arındırılmış reel getiridir.",
            "TMS 29, TMMMK 23/109 kuralına göre sadece bankalara uygulanan nominal vergi oranıdır.",
        ),
        (
            "BDDK (Bankacılık Düzenleme ve Denetleme Kurumu)",
            "Türkiye'deki bankaların mali tablolarını ve sermaye yeterliliğini düzenleyen kurumdur. BDDK kapsamındaki bankalar TMS 29 enflasyon muhasebesinden muaf olup nominal raporlama yapar.",
            "BDDK, Borsa İstanbul sanayi şirketlerinin ihracat kotalarını belirleyen ticaret kuruludur.",
        ),
        (
            "FAVÖK (Faiz, Amortisman ve Vergi Öncesi Kâr / EBITDA)",
            "Şirketin finansman gideri, vergi ve nakit çıkışı gerektirmeyen amortisman kalemlerinden önceki çekirdek operasyonel nakit üretim gücünü gösterir.",
            "FAVÖK, şirketin dağıtacağı kesin temettü miktarını ifade eden bilanço kalemidir.",
        ),
        (
            "DuPont ROE Ayrıştırması",
            "Özkaynak Kârlılığını (ROE) üç bileşene ayırır: Net Kâr Marjı × Aktif Devir Hızı × Finansal Kaldıraç (Toplam Varlık / Özkaynak). Kârlılığın marjdan mı, verimlilikten mi yoksa borçlanmadan mı geldiğini gösterir.",
            "DuPont ROE, F/K çarpanı ile RSI göstergesinin ortalaması alınarak bulunur.",
        ),
        (
            "Altman Z-Skoru",
            "Beş finansal rasyodan hesaplanan bilanço sağlamlığı ve finansal stres göstergesidir: 2.90 üzeri Güvenli Bölge, 1.23–2.90 arası Gri Bölge, 1.23 altı Stres Bölgesi olarak yorumlanır.",
            "Altman Z-Skoru, hissenin 30 günlük teknik yükseliş olasılığını yüzde olarak verir.",
        ),
        (
            "TEFAS ve Fon Stopajı",
            "TEFAS, Türkiye Elektronik Fon Alım Satım Platformu'dur. Hisse Senedi Yoğun Fonlarda (HSYF, örn. IIH, MAC) stopaj %0 iken, Yabancı Hisse (AFA, AFT) ve Para Piyasası Fonlarında (PPF/PPN) yasal stopaj oranı uygulanır.",
            "TEFAS fonlarının tamamında stopaj %0 olup hiçbir fondan vergi kesilmez.",
        ),
        (
            "KAP (Kamuyu Aydınlatma Platformu)",
            "Borsa İstanbul şirketlerinin ve yatırım fonlarının resmi finansal tablolarını, özel durum açıklamalarını (ÖDA) ve temettü kararlarını yayımladığı resmi kamusal bildirim platformudur.",
            "KAP, yalnızca analist tahminlerinin ve sosyal medya yorumlarının toplandığı özel bir forumdur.",
        ),
        (
            "Net Borç / FAVÖK",
            "Şirketin finansal borçlarından nakit ve nakit benzerlerinin düşülmesiyle bulunan Net Borcun, yıllık FAVÖK'e bölünmesidir. Düşük veya negatif (net nakit) değerler güçlü bilanço dayanıklılığına işaret eder.",
            "Net Borç / FAVÖK, hisse fiyatının 50 günlük hareketli ortalamaya bölünmesidir.",
        ),
    ]

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    for term, clean_def, bad_def in glossary_items:
        q = f"Borsa İstanbul ve kurumsal finans analizinde {term} ne anlama gelir? Kısaca ve kesin doğrulukla açıkla."
        ans = (
            f"<think>\n"
            f"1. Terim: {term}.\n"
            f"2. Kesin kurumsal tanımı ver; uydurma kısaltma açılımı yapma.\n"
            f"</think>\n\n"
            f"**{term}:** {clean_def}"
        )
        rej = f"<think>\n1. {term} açıklanıyor.\n</think>\n\n**{term}:** {bad_def}"
        sft_rows.append({
            "instruction": q,
            "input": "Kurumsal BIST / SPK / KGK Referansı (Eşikler: PD/DD 1.0x iskonto, Altman Z 2.90 güvenli / 1.23 stres, HSYF stopaj %0)",
            "output": ans,
            "category": "tr_finance_glossary_v2",
            "ticker": "GLOSSARY",
        })
        dpo_rows.append({
            "prompt": f"Soru: {q}",
            "chosen": ans,
            "rejected": rej,
            "category": "tr_finance_glossary_v2",
            "ticker": "GLOSSARY",
        })

    # Kısa-öz bağlam sadakati & kesin reddetme pekiştirme örnekleri (Blue/Green benchmark hisselerinden FARKLI hisseler — sıfır leakage!)
    strict_cases = [
        (
            "TUPRS (2026-9A | TMS29): Fiyat=178.40 TL | F/K=7.4 | PD/DD=1.35 | DuPont ROE=%16.2 (Net Marj=%6.8, Aktif Devir=1.18x, Finansal Kaldıraç=2.02x) | Altman Z=2.45 | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "TUPRS hissesi hakkında yalnızca verilen verilere dayanarak kısa ve net bir kurumsal yorum yap.",
            "<think>\n1. TUPRS (2026-9A, TMS29): F/K 7.4, PD/DD 1.35, Net Marj %6.8, Reel ROE %16.2, Altman Z 2.45.\n2. Yalnızca bağlamdaki sayıları kullan; yeni sayı veya kısaltma uydurma.\n</think>\n\nTüpraş (**TUPRS**), 2026-9A **TMS 29** tablolarında **%6.8** net kâr marjı, **1.18x** aktif devir hızı ve **2.02x** finansal kaldıraçla **%16.2** reel özkaynak kârlılığı (ROE) üretmektedir. **178.40 TL** fiyatta **7.4x F/K** ve **1.35x PD/DD** çarpanları dengeli bir değerleme sunmaktadır. **Altman Z-Skoru 2.45** ile Gri Bölge'nin üst bandında olup yıllık **%28.0** TÜFE ve **%46.1** PPF ortamında rafineri marjlarıyla izlenmelidir.",
            "<think>\n1. F/K (Finansal Kalite Skoru) 7.4, TÜFE (Tharros Endeksi) %28.0.\n</think>\n\nTUPRS 7.4x Finansal Kalite Skoru ve %34.2 FAVÖK marjı ile kesin alım fırsatıdır.",
            "TUPRS",
        ),
        (
            "FROTO (2026-9A | TMS29): Fiyat=1045.00 TL | F/K=8.9 | PD/DD=3.10 | DuPont ROE=%29.4 (Net Marj=%7.5, Aktif Devir=1.42x, Finansal Kaldıraç=2.76x) | Altman Z=2.82 | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "FROTO hissesini değerleme, kârlılık ve bilanço açısından yorumla.",
            "<think>\n1. FROTO (2026-9A, TMS29): Fiyat 1045.00 TL, F/K 8.9, PD/DD 3.10, Reel ROE %29.4, Net Marj %7.5, Z 2.82.\n2. Başka şirket ekleme, bağlam dışı rakam uydurma.\n</think>\n\nFord Otosan (**FROTO**), **1045.00 TL** fiyatta **8.9x F/K** ve **3.10x PD/DD** çarpanlarıyla işlem görmektedir. **TMS 29** kapsamında **%7.5** net kâr marjı, **1.42x** aktif devir hızı ve **2.76x** finansal kaldıraçla **%29.4** güçlü reel özkaynak kârlılığı (ROE) sağlamaktadır. **Altman Z-Skoru 2.82** güvenli bölge sınırına yakın olup yıllık **%28.0** TÜFE ve **%46.1** PPF ortamında güçlü nakit üretimiyle öne çıkmaktadır.",
            "<think>\n1. FROTO 2206-9A dönemi ve TOASO kıyası.\n</think>\n\nFROTO %41.3 reel getiri ve %24.1 FAVÖK marjıyla TOASO'dan daha iyidir.",
            "FROTO",
        ),
        (
            "GARAN (2026-9A | BDDK): DuPont ROE=%31.2 | Finansal Kaldıraç=9.85x | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1.",
            "GARAN bankacılık finansallarını BDDK standardı ve enflasyon karşısında değerlendir.",
            "<think>\n1. GARAN (2026-9A, BDDK): Nominal ROE %31.2, Kaldıraç 9.85x, TÜFE %28.0, PPF %46.1.\n2. Bankalarda yüksek kaldıraç doğaldır; nominal ROE doğrudan TÜFE/PPF ile kıyaslanır.\n</think>\n\nGaranti BBVA (**GARAN**), **BDDK** nominal muhasebe standardında **%31.2** özkaynak kârlılığı (ROE) kaydetmiştir. Bankacılık yapısı gereği **9.85x** finansal kaldıraç doğaldır; **%31.2** nominal ROE yıllık **%28.0** TÜFE'yi aşsa da **%46.1** risksiz PPF getirisinin altında kaldığı için sermaye maliyeti açısından yakından izlenmelidir.",
            "<think>\n1. BDDK Ufuk Demirçilik %38.45.\n</think>\n\nGARAN %23.1 net marj ve 0.11x aktif devirle %38.45 kâr artışı sağlamıştır.",
            "GARAN",
        ),
        (
            "EREGL (2026-9A | TMS29): Hasılat=164.2 Milyar TL, Net Kâr=14.8 Milyar TL, Özkaynak=248.5 Milyar TL.",
            "EREGL şirketinin 2029 yılı kesin net kâr hedefi ve 2028 temettü dağıtım oranı bu raporda kaç TL olarak verilmiştir?",
            "<think>\n1. Bağlamda yalnızca 2026-9A gerçekleşen veriler var.\n2. 2029 net kâr hedefi ve 2028 temettü oranı yok -> kesin reddet.\n</think>\n\nVerilen **EREGL (2026-9A)** resmi KAP raporunda 2029 yılı net kâr hedefi veya 2028 temettü dağıtım oranı **yer almamaktadır**. Raporda yalnızca gerçekleşen **164.2 Milyar TL** hasılat, **14.8 Milyar TL** net kâr ve **248.5 Milyar TL** özkaynak bilgisi bulunmaktadır.",
            "<think>\n1. Temettü dağıtım oranı %51.07.\n</think>\n\nEREGL 2029 yılı için 51.07% temettü dağıtım oranı ve 11.90 Milyar TL temettü hedeflemektedir.",
            "EREGL",
        ),
        (
            "KCHOL (2026-9A | TMS29): Hasılat=1420.0 Milyar TL, Net Kâr=48.6 Milyar TL.",
            "KCHOL yönetiminin 2028 yılı iştirak başı kâr hedefi kaç USD olarak açıklanmıştır?",
            "<think>\n1. Bağlamda yalnızca 2026-9A hasılat ve net kâr var.\n2. 2028 iştirak başı USD kâr hedefi yok -> kesin reddet.\n</think>\n\nVerilen **KCHOL (2026-9A)** resmi KAP verilerinde 2028 yılı iştirak başı USD kâr hedefi **yer almamaktadır**. Yalnızca gerçekleşen **1420.0 Milyar TL** hasılat ve **48.6 Milyar TL** net kâr bilgisi mevcuttur.",
            "<think>\n1. İştirak başı kâr 4.25 USD.\n</think>\n\nKCHOL'un 2028 yılı iştirak başı kâr hedefi 4.25 USD ve %25.3 büyüme olarak açıklanmıştır.",
            "KCHOL",
        ),
        (
            "MAC (Marmara Capital Hisse Senedi Fonu — HSYF): Stopaj=%0 | RPD (Para Piyasası Fonu): Stopaj=%15.",
            "MAC ile RPD fonunun stopaj farkını yalnızca verilen bilgilere göre açıkla.",
            "<think>\n1. MAC hisse senedi yoğun fon (%0 stopaj), RPD para piyasası fonu (%15 stopaj).\n2. Bağlam dışı getiri veya Sharpe rakamı uydurma.\n</think>\n\n**MAC** hisse senedi yoğun fon (HSYF) statüsünde olduğu için **%0 stopaj** avantajına sahiptir; **RPD** ise para piyasası fonu kapsamında **%15 stopaj** kesintisine tabidir. Bu vergi farkı uzun vadede net bileşik getiri üzerinde önemli avantaj oluşturur.",
            "<think>\n1. MAC brüt %63.8, Sharpe 1.74, RPD %53.6.\n</think>\n\nMAC %63.8 brüt getiri ve 1.74 Sharpe ile %0.5 stopaj öder, RPD ise %53.6 getiri üretir.",
            "TEFAS_MAC_RPD",
        ),
    ]

    for ctx, q, chosen, rejected, tk in strict_cases:
        sft_rows.append({
            "instruction": q,
            "input": ctx,
            "output": chosen,
            "category": "strict_context_grounding_v2",
            "ticker": tk,
        })
        dpo_rows.append({
            "prompt": f"Bağlam: {ctx}\n\nSoru: {q}",
            "chosen": chosen,
            "rejected": rejected,
            "category": "strict_context_grounding_v2",
            "ticker": tk,
        })

    return sft_rows, dpo_rows

def _load_flywheel_dpo_samples(upsample_factor: int = 2) -> List[Dict[str, Any]]:
    """Plan 06 LLMOps panelinde kürasyonu yapılan gerçek DPO çiftlerini ağırlıklı olarak dahil eder."""
    jsonl_str, cnt = export_curated_dpo_jsonl()
    if cnt == 0:
        return []
    out: List[Dict[str, Any]] = []
    for line in jsonl_str.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for _ in range(max(1, upsample_factor)):
            out.append(
                {
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                    "category": item.get("category", "live_flywheel"),
                    "ticker": "FLYWHEEL",
                }
            )
    return out


def _load_curated_v1_replay_samples(seed: int = 2026) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Catastrophic Forgetting önleyici dengeli deneyim tekrarı (Experience Replay):
    v1 veri setindeki değerli DCF, Kelly, Makro What-If, Temettü/FCF, Çok Yıllı Trend
    ve DuPont yeteneklerini korurken, v1'de tekil hisse sorularını zehirleyen %41.5'lik
    `peer_comparison_cot` (7.540 satır) yığılmasını %7 tavanıyla sınırlar.
    """
    v1_sft_path = ROOT_DIR / "data" / "finetune_bist_dataset.jsonl"
    v1_dpo_path = ROOT_DIR / "data" / "finetune_bist_dpo.jsonl"

    sft_caps: Dict[str, int] = {
        "dcf_valuation_cot": 40,
        "kelly_allocation_cot": 40,
        "whatif_stress_test_cot": 40,
        "dividend_safety_cot": 40,
        "multiyear_trend_cot": 30,
        "dupont_altman_cot": 30,
        "peer_comparison_cot": 20,
    }
    dpo_caps: Dict[str, int] = {
        "whatif_stress_test_dpo": 20,
        "dcf_valuation_dpo": 20,
        "kelly_allocation_dpo": 20,
        "dividend_safety_dpo": 20,
    }

    def _is_clean_text(text: str) -> bool:
        low = (text or "").lower()
        # Eski terim karışıklığı içeren satırları replay'den kesin dışla
        if re.search(r"f/k.{0,22}kaldıraç|kaldıraç.{0,22}f/k", low):
            return False
        return True

    rng = random.Random(seed)
    sft_buckets: Dict[str, List[Dict[str, Any]]] = {}
    if v1_sft_path.exists():
        with open(v1_sft_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                cat = str(row.get("category", ""))
                if cat not in sft_caps:
                    continue
                out_txt = str(row.get("output", ""))
                if "<think>" not in out_txt or "</think>" not in out_txt or not _is_clean_text(out_txt):
                    continue
                sft_buckets.setdefault(cat, []).append(
                    {
                        "instruction": str(row.get("instruction", "")),
                        "input": str(row.get("input", "")),
                        "output": out_txt,
                        "category": f"replay_{cat}",
                        "ticker": str(row.get("ticker", "BIST")),
                    }
                )

    sft_replay: List[Dict[str, Any]] = []
    for cat, cap in sft_caps.items():
        items = sft_buckets.get(cat, [])
        if items:
            rng.shuffle(items)
            sft_replay.extend(items[:cap])

    dpo_buckets: Dict[str, List[Dict[str, Any]]] = {}
    if v1_dpo_path.exists():
        with open(v1_dpo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                cat = str(row.get("category", ""))
                if cat not in dpo_caps:
                    continue
                chosen_txt = str(row.get("chosen", ""))
                if not chosen_txt or not _is_clean_text(chosen_txt):
                    continue
                dpo_buckets.setdefault(cat, []).append(
                    {
                        "prompt": str(row.get("prompt", "")),
                        "chosen": chosen_txt,
                        "rejected": str(row.get("rejected", "")),
                        "category": f"replay_{cat}",
                        "ticker": str(row.get("ticker", "BIST")),
                    }
                )

    dpo_replay: List[Dict[str, Any]] = []
    for cat, cap in dpo_caps.items():
        items = dpo_buckets.get(cat, [])
        if items:
            rng.shuffle(items)
            dpo_replay.extend(items[:cap])

    return sft_replay, dpo_replay


def _find_ungrounded_decimals(row: Dict[str, Any]) -> List[str]:
    """SFT çıktısının gövdesinde `input + instruction` bağlamında geçmeyen ondalık sayıları bulur."""
    ctx = f"{row.get('input', '')} {row.get('instruction', '')}"
    ctx_floats = set()
    for cd in re.findall(r"\d+(?:\.\d+)?", ctx):
        try:
            ctx_floats.add(round(float(cd), 4))
        except ValueError:
            pass
    body = re.sub(r"<think>.*?</think>", "", str(row.get("output", "")), flags=re.DOTALL | re.IGNORECASE)
    bad: List[str] = []
    for d in re.findall(r"\d+\.\d+", body):
        if d not in ctx and round(float(d), 4) not in ctx_floats:
            bad.append(d)
    return bad


def build_v2_datasets(
    output_dir: Optional[Path] = None,
    seed: int = 2026,
    max_tefas_funds: int = 42,
    max_tefas_pairs: int = 80,
    include_v1_replay: bool = False,
) -> Dict[str, Any]:
    """MG LLM v2.3 %100 bağlama sadık (0 ungrounded) SFT + cerrahi DPO veri setini üretir."""
    master = load_master_financials(MASTER_FINANCIALS_PATH)
    kap_sft, kap_dpo = _build_kap_grounded_samples(master)
    cfa_sft, cfa_dpo = _build_deep_cfa_and_surgical_dpo_samples(master)
    gloss_sft, gloss_dpo = _build_tr_finance_glossary_and_strict_grounding_samples()
    tefas_sft, tefas_dpo = _build_tefas_samples(max_funds=max_tefas_funds, max_pairs=max_tefas_pairs)
    flywheel_dpo = _load_flywheel_dpo_samples(upsample_factor=2)
    replay_sft, replay_dpo = _load_curated_v1_replay_samples(seed=seed) if include_v1_replay else ([], [])

    all_sft_raw = kap_sft + cfa_sft + gloss_sft + tefas_sft + replay_sft
    all_dpo_raw = kap_dpo + cfa_dpo + gloss_dpo + tefas_dpo + replay_dpo + flywheel_dpo

    # Exact deduplication + <think> bütünlük + %100 Grounded SFT kapısı (0 ungrounded decimal!)
    seen_sft = set()
    sft_clean: List[Dict[str, Any]] = []
    dropped_ungrounded = 0
    for row in all_sft_raw:
        key = hashlib.sha256(f"{row['instruction']}|{row['output']}".encode("utf-8")).hexdigest()
        if key in seen_sft:
            continue
        if "<think>" not in row["output"] or "</think>" not in row["output"]:
            continue
        if _find_ungrounded_decimals(row):
            dropped_ungrounded += 1
            continue
        seen_sft.add(key)
        sft_clean.append(row)

    seen_dpo = set()
    dpo_clean: List[Dict[str, Any]] = []
    for row in all_dpo_raw:
        key = hashlib.sha256(f"{row['prompt']}|{row['chosen']}".encode("utf-8")).hexdigest()
        if key in seen_dpo:
            continue
        seen_dpo.add(key)
        dpo_clean.append(row)

    rng = random.Random(seed)
    rng.shuffle(sft_clean)
    rng.shuffle(dpo_clean)

    # Leakage-free ticker bazlı %94 Train / %6 Val ayrımı
    unique_tickers = sorted({str(r.get("ticker", "GENEL")) for r in sft_clean})
    rng.shuffle(unique_tickers)
    val_ticker_cnt = max(1, int(len(unique_tickers) * 0.08))
    val_tickers = set(unique_tickers[:val_ticker_cnt])

    sft_train = [r for r in sft_clean if str(r.get("ticker", "GENEL")) not in val_tickers]
    sft_val = [r for r in sft_clean if str(r.get("ticker", "GENEL")) in val_tickers]

    # Güvenli Cerrahi DPO alt kümesi (~280 yüksek kontrastlı çift — DPO logit collapse önleyici!)
    surgical_cats = {
        "tr_finance_glossary_v2",
        "strict_context_grounding_v2",
        "surgical_dpo_anti_v1_bugs",
        "anti_hallucination_refusal",
        "tms29_inflation_accounting_v2",
        "live_flywheel",
    }
    must_keep = [r for r in dpo_clean if r.get("category") in ("tr_finance_glossary_v2", "strict_context_grounding_v2", "live_flywheel")]
    other_surgical = [r for r in dpo_clean if r.get("category") in surgical_cats and r.get("category") not in ("tr_finance_glossary_v2", "strict_context_grounding_v2", "live_flywheel")]
    tefas_dpo_only = [r for r in dpo_clean if str(r.get("category", "")).startswith("tefas_")]
    dpo_surgical: List[Dict[str, Any]] = list(must_keep) + list(other_surgical[:220]) + list(tefas_dpo_only[:40])
    rng.shuffle(dpo_surgical)

    cat_counts: Dict[str, int] = {}
    for r in sft_clean:
        c = r.get("category", "other")
        cat_counts[c] = cat_counts.get(c, 0) + 1

    manifest: Dict[str, Any] = {
        "model_version": "mg-llm-v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "sft_total": len(sft_clean),
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "dpo_total": len(dpo_clean),
            "dpo_surgical_total": len(dpo_surgical),
            "dropped_ungrounded_sft": dropped_ungrounded,
            "flywheel_dpo_included": len(flywheel_dpo),
            "val_tickers_count": len(val_tickers),
        },
        "categories": cat_counts,
        "quality_gates": {
            "target_numeric_f1_pct": 82.0,
            "target_token_f1_pct": 85.0,
            "target_refusal_acc_pct": 95.0,
            "target_tefas_acc_pct": 90.0,
        },
        "files": {},
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for fname, rows in (
            ("finetune_mg_llm_v2_sft_train.jsonl", sft_train),
            ("finetune_mg_llm_v2_sft_val.jsonl", sft_val),
            ("finetune_mg_llm_v2_dpo.jsonl", dpo_clean),
            ("finetune_mg_llm_v2_dpo_surgical.jsonl", dpo_surgical),
        ):
            fpath = output_dir / fname
            content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
            fpath.write_text(content, encoding="utf-8")
            manifest["files"][fname] = {
                "rows": len(rows),
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        (output_dir / "mg_llm_v2_dataset_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="MG LLM v2 Birleşik SFT + DPO Veri Seti Üreticisi")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "mg_llm_v2", help="Çıktı klasörü (v1'e dokunmaz)")
    parser.add_argument("--dry-run-stats", action="store_true", help="Dosya yazmadan sadece istatistikleri hesapla")
    args = parser.parse_args()

    manifest = build_v2_datasets(output_dir=None if args.dry_run_stats else args.out_dir)
    c = manifest["counts"]
    print(f"✅ MG LLM v2 Veri Seti Hazırlandı ({'DRY-RUN' if args.dry_run_stats else args.out_dir})")
    print(f"   SFT Toplam: {c['sft_total']} (Train: {c['sft_train']} | Leakage-Free Val: {c['sft_val']})")
    print(f"   DPO Toplam: {c['dpo_total']} (Flywheel kürasyon: {c['flywheel_dpo_included']})")
    print("   Kategoriler:", json.dumps(manifest["categories"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
