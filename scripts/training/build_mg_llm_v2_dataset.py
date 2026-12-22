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

        context_cfa = (
            f"Doğrulanmış Kurumsal Bağlam ({sym} — {cname} | Sektör: {sec} | Dönem: {lp} | Standart: {std}): "
            f"Hasılat={rev_s} | Net Kâr={ni_s} | Özkaynak={eq_s} | "
            f"DuPont ROE=%{roe:.1f} (Net Marj=%{npm:.1f}, Aktif Devir={at:.2f}x, Finansal Kaldıraç={lev:.2f}x) | "
            f"Altman Z={z_val:.2f} ({z_zone}) | Yıllık TÜFE=%{cpi_ref:.1f} | Risksiz PPF=%{ppf_ref:.1f}"
            f"{extra_str} | Katalizörler: {cat_txt} | Riskler: {risk_txt}."
        )

        # TMS 29 vs BDDK muhasebe yorumu
        is_tms29 = std == "TMS29"
        if is_tms29:
            implied_nom = ((1.0 + roe / 100.0) * (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
            real_ppf = ((1.0 + ppf_ref / 100.0) / (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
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
    """TEFAS fon veri setini (AFA, AFT, AFV, GRT, MAC, IIH, PPN...) v2 boru hattına ekler."""
    from scripts.training.generate_tefas_finetune_dataset import _build_pair_fund_sample, _build_single_fund_sample

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    codes = sorted(list(TEFAS_FUND_CATALOG.keys()))[:max_funds]

    for code in codes:
        for v_idx in range(2):
            sft, dpo = _build_single_fund_sample(code, v_idx)
            sft_rows.append(sft)
            dpo_rows.append(dpo)

    pair_cnt = 0
    for i in range(len(codes)):
        for j in range(i + 1, min(len(codes), i + 4)):
            if pair_cnt >= max_pairs:
                break
            sft, dpo = _build_pair_fund_sample(codes[i], codes[j], pair_cnt)
            sft_rows.append(sft)
            dpo_rows.append(dpo)
            pair_cnt += 1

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


def build_v2_datasets(
    output_dir: Optional[Path] = None,
    seed: int = 2026,
    max_tefas_funds: int = 42,
    max_tefas_pairs: int = 80,
    include_v1_replay: bool = True,
) -> Dict[str, Any]:
    """MG LLM v2 birleşik SFT + DPO veri setini üretir, deduplicate eder ve manifest çıkarır."""
    master = load_master_financials(MASTER_FINANCIALS_PATH)
    kap_sft, kap_dpo = _build_kap_grounded_samples(master)
    cfa_sft, cfa_dpo = _build_deep_cfa_and_surgical_dpo_samples(master)
    tefas_sft, tefas_dpo = _build_tefas_samples(max_funds=max_tefas_funds, max_pairs=max_tefas_pairs)
    flywheel_dpo = _load_flywheel_dpo_samples(upsample_factor=2)
    replay_sft, replay_dpo = _load_curated_v1_replay_samples(seed=seed) if include_v1_replay else ([], [])

    all_sft_raw = kap_sft + cfa_sft + tefas_sft + replay_sft
    all_dpo_raw = kap_dpo + cfa_dpo + tefas_dpo + replay_dpo + flywheel_dpo

    # Exact deduplication + <think> bütünlük kontrolü
    seen_sft = set()
    sft_clean: List[Dict[str, Any]] = []
    for row in all_sft_raw:
        key = hashlib.sha256(f"{row['instruction']}|{row['output']}".encode("utf-8")).hexdigest()
        if key in seen_sft:
            continue
        if "<think>" not in row["output"] or "</think>" not in row["output"]:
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

    # Güvenli Cerrahi DPO alt kümesi (~320 yüksek kontrastlı çift — DPO logit collapse önleyici!)
    surgical_cats = {
        "surgical_dpo_anti_v1_bugs",
        "anti_hallucination_refusal",
        "tms29_inflation_accounting_v2",
        "live_flywheel",
    }
    surgical_primary = [r for r in dpo_clean if r.get("category") in surgical_cats]
    tefas_dpo_only = [r for r in dpo_clean if str(r.get("category", "")).startswith("tefas_")]
    dpo_surgical: List[Dict[str, Any]] = list(surgical_primary[:260]) + list(tefas_dpo_only[:60])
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
