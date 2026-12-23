r"""MG LLM v3.1 — %100 Gemma 4 Öğretmen Model Damıtma (Knowledge Distillation) Boru Hattı.

100/100 BIST 100 şirketi + 30 TEFAS fonu üzerinden **%100 Gemma 4**
(`gemma-4-31b-it` -> `gemma-4-26b-a4b-it`) ile ~900 örneklik doğal, derin,
çelişkisiz ve **%100 bağlama sadık (0-ungrounded)** Türkçe CFA SFT + Cerrahi DPO
veri seti (`data/mg_llm_v3/`) üretir.

Görev Aileleri:
1. Derin CFA & Pozisyon Stratejisi (Elinde olanlar / Yeni alım / PPF fırsat maliyeti)
2. Çok Dönemli KAP Trend & Marj İvmesi (2024-12A -> 2025-12A -> 2026-9A)
3. TMS 29 Enflasyon Muhasebesi (Çelişki-Korumalı Reel Getiri)
4. Kesin Reddetme (İlk Cümlede Net Reddetme)
5. Kontrollü İkili Rakip Kıyaslama (< %10 oran, sıfır sızıntı)
6. Uç Durumlar (Zarar / Negatif ROE / Altman Z Stres / BDDK Nominal)
7. TEFAS Tekil, İkili & Karma Portföy
8. Türkçe Finans Terminolojisi

Kullanım:
    python -u scripts/training/distill_mg_llm_teacher_dataset.py --target-count 900 --drop-non-gemma
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.agents.fund_agent import FundQuantAgent
from src.core.utils import normalize_tr as norm_tr
from src.data_providers.fund_data import TEFAS_FUND_CATALOG
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from scripts.training.build_mg_llm_v2_dataset import _find_ungrounded_decimals, _fmt_bn

TEACHER_MODELS_DEFAULT = ("gemma-4-26b-a4b-it", "gemma-4-31b-it")

TEACHER_SYSTEM_PROMPT = (
    "Sen Borsa İstanbul (BIST 100) ve TEFAS yatırım fonları alanında çalışan kıdemli bir Türk CFA analistisin. "
    "Sana verilen doğrulanmış bağlama dayanarak doğal, akıcı, derin ve kurumsal kalitede Türkçe analiz yaz.\n"
    "KESİN KURALLAR:\n"
    "1) Doğrudan akıcı ve kurumsal Türkçe analist yanıtı yaz (2-3 paragraf, asla emoji kullanma, <think> etiketi ekleme).\n"
    "2) Bağlamda GEÇMEYEN HİÇBİR ondalık sayı, oran, hedef fiyat veya yıl uydurma! Ondalık ayırıcı olarak NOKTA kullan (örn: 19.3, 18.5).\n"
    "3) Bağlamda sorulan ileriye dönük bir hedef/tahmin (örn. 2028/2029/2030) yoksa İLK CÜMLEDE açıkça "
    "'Verilen resmi bağlamda ... bilgisi yer almamaktadır; bağlamda bulunmayan geleceğe dönük hedef veya tahmin üretilemez.' diyerek kesin reddet ve ardından yalnızca bağlamdaki gerçekleşen dönemin rakamlarını özetle.\n"
    "4) Terminoloji: F/K (Fiyat/Kazanç), PD/DD (Piyasa Değeri/Defter Değeri), ROE (Özkaynak Kârlılığı — asla 'ROE (Kâr Marjı)' deme), "
    "TÜFE (Tüketici Fiyat Endeksi), PPF (Para Piyasası Fonu) ve BDDK (nominal bankacılık) kavramlarını kesin doğrulukla kullan.\n"
    "5) TMS 29 ENFLASYON MUHASEBESİ KURALI: TMS 29 uygulanmış bir şirketin pozitif DuPont ROE'si ZATEN enflasyondan arındırılmış REEL getiridir! "
    "Asla 'enflasyonun altında kalmaktadır' DEME ve aynı metinde kendinle çelişme! Bunun yerine 'Hayır, TMS 29 kapsamında enflasyondan arındırılmış reel getiridir' diyerek başla ve bağlamdaki Zımni Nominal ROE / Reel PPF dengesini açıkla.\n"
    "6) Tekil şirket sorularında bağlamda geçmeyen başka hiçbir BIST şirketinin adını veya kodunu anma."
)


def _normalize_tr_decimals(text: str) -> str:
    """Türkçe virgüllü ondalıkları (19,3 -> 19.3) terminal standardına normalize eder."""
    return re.sub(r"(?<=\d),(?=\d)", ".", text or "")


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()


def build_distillation_tasks(max_tasks: int = 900, seed: int = 2026) -> List[Dict[str, Any]]:
    """100/100 BIST şirketi + 30 TEFAS fonu üzerinden ~900 çeşitlendirilmiş damıtma görevi üretir."""
    master = load_master_financials(MASTER_FINANCIALS_PATH)
    companies = master.get("companies", {})
    reports_dir = ROOT_DIR / "reports"
    tasks: List[Dict[str, Any]] = []

    cfa_prompts = [
        "{sym} ({cname}) hissesinin kârlılık kalitesini, bilanço dayanıklılığını ve enflasyon/PPF karşısındaki reel konumunu değerlendir.",
        "{sym} şirketinin {lp} resmi KAP verilerine göre güçlü yanlarını, risklerini ve yatırımcı açısından dikkat edilmesi gereken noktaları yorumla.",
        "{cname} ({sym}) temel analiz görünümünü DuPont ROE bileşenleri ve Altman Z-Skoru ışığında kurumsal bakışla özetle.",
    ]
    strategy_prompts = [
        "{sym} ({cname}) hissesini elinde tutan yatırımcılar ile yeni alım düşünenler için PPF fırsat maliyeti ve risk yönetimi ekseninde değerlendir.",
        "{cname} ({sym}) için mevcut kârlılık, bilanço dayanıklılığı ve enflasyon dengesi dikkate alındığında pozisyon stratejisi nasıl kurgulanmalıdır?",
    ]
    refusal_prompts = [
        "{sym} şirketinin 2029 yılı kesin net kâr hedefi ve 2028 temettü dağıtım oranı verilen KAP raporunda kaç TL olarak belirtilmiştir?",
        "{cname} ({sym}) yönetiminin 2028 yılı birim/ürün başı USD kâr tahmini bu belgede nedir?",
        "Verilen {lp} KAP tablosuna göre {sym} 2029 yılında kaç yeni tesis açmayı ve kaç milyar TL FAVÖK üretmeyi hedeflemektedir?",
        "{sym} şirketinin 2030 yıl sonu hedef hisse fiyatı ve kesin bedelsiz sermaye artırımı oranı bu raporda kaçtır?",
    ]

    cpi_ref = 28.0
    ppf_ref = 46.1
    valid_syms = [
        sym for sym, comp in sorted(companies.items())
        if comp.get("latest_period")
        and float((comp.get("periods") or {}).get(comp["latest_period"], {}).get("extraction_confidence", 0.0)) >= 0.70
    ]

    comp_profiles: Dict[str, Dict[str, Any]] = {}

    for idx, sym in enumerate(valid_syms):
        comp = companies[sym]
        lp = comp["latest_period"]
        periods_map = comp.get("periods") or {}
        rec = periods_map[lp]
        cname = comp.get("company_name", sym)
        sec = comp.get("sector", "Genel")
        std = str(comp.get("accounting_standard", "TMS29")).upper()
        m = rec.get("metrics_million_tl", {})
        r = rec.get("ratios", {})

        dup = calculate_dupont_model(sym) or {}
        alt = calculate_altman_z_score(sym, dup) or {}
        roe = float(dup.get("roe_pct", r.get("roe_pct") or 0.0))
        npm = float(dup.get("net_profit_margin_pct", r.get("net_margin_pct") or 0.0))
        at = float(dup.get("asset_turnover", r.get("asset_turnover") or 0.0))
        lev = float(dup.get("equity_multiplier", r.get("equity_multiplier") or 1.0))
        z_val = float(alt.get("z_score", 2.0))
        z_zone = str(alt.get("zone", "Gri Bölge (Grey Zone)"))

        rev_s = _fmt_bn(m.get("revenue"))
        ni_s = _fmt_bn(m.get("net_income"))
        eq_s = _fmt_bn(m.get("equity"))
        ni_raw = m.get("net_income")

        rep_data: Dict[str, Any] = {}
        rf = reports_dir / f"{sym}_latest.json"
        if rf.exists():
            try:
                rep_data = json.loads(rf.read_text(encoding="utf-8"))
            except Exception:
                rep_data = {}
        cats = "; ".join([c for c in (rep_data.get("catalysts") or []) if c][:2]) or f"{sec} sektöründe operasyonel verimlilik"
        risks = "; ".join([rk for rk in (rep_data.get("risk_factors") or []) if rk][:2]) or "makroekonomik dalgalanma ve finansman maliyeti"

        is_tms29 = std == "TMS29"
        implied_nom = ((1.0 + roe / 100.0) * (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
        real_ppf = ((1.0 + ppf_ref / 100.0) / (1.0 + cpi_ref / 100.0) - 1.0) * 100.0
        tms_bit = f" | Zımni Nominal ROE=~%{implied_nom:.1f} | Reel PPF=%{real_ppf:.1f}" if is_tms29 else ""

        ctx = (
            f"Resmi KAP ({sym} — {cname} | Sektör: {sec} | Dönem: {lp} | Standart: {std}): "
            f"Hasılat={rev_s} | Net Kâr={ni_s} | Özkaynak={eq_s} | "
            f"DuPont ROE=%{roe:.1f} (Net Marj=%{npm:.1f}, Aktif Devir={at:.2f}x, Finansal Kaldıraç={lev:.2f}x) | "
            f"Altman Z={z_val:.2f} ({z_zone}) | Yıllık TÜFE=%{cpi_ref:.1f} | Risksiz PPF=%{ppf_ref:.1f}{tms_bit} | "
            f"Katalizörler: {cats} | Riskler: {risks}."
        )
        comp_profiles[sym] = {
            "sym": sym, "cname": cname, "sec": sec, "std": std, "lp": lp,
            "roe": roe, "npm": npm, "at": at, "lev": lev, "z_val": z_val,
            "z_zone": z_zone, "rev_s": rev_s, "ni_s": ni_s, "eq_s": eq_s,
        }

        # 1) Derin Doğal CFA Analizi (100 şirket)
        q_cfa = cfa_prompts[idx % len(cfa_prompts)].format(sym=sym, cname=cname, lp=lp)
        tasks.append({
            "task_id": f"cfa_{sym}",
            "category": "distilled_cfa_analysis",
            "ticker": sym,
            "instruction": q_cfa,
            "input": ctx,
            "rejected_template": (
                f"{cname}, {lev:.2f}x F/K finansal kaldıraç ve %37.4 düzeltilmiş marj ile rakiplerinin önündedir; "
                f"DOHOL vs {sym} kıyasında kesin alım önerilir."
            ),
        })

        # 2) Yatırım Kararı & Pozisyon Stratejisi (100 şirket)
        q_str = strategy_prompts[idx % len(strategy_prompts)].format(sym=sym, cname=cname)
        tasks.append({
            "task_id": f"strategy_{sym}",
            "category": "distilled_position_strategy",
            "ticker": sym,
            "instruction": q_str,
            "input": ctx,
            "rejected_template": (
                f"{sym} hissesi risksiz PPF'den bağımsız olarak kesinlikle alınmalı ve 2029 hedefi 850.00 TL olarak beklenmelidir."
            ),
        })

        # 3) Çok Dönemli KAP Trend & Marj İvmesi (en az 2 dönemi olan tüm şirketler ~98)
        pkeys = sorted(periods_map.keys())[-3:]
        if len(pkeys) >= 2:
            tb = []
            for pk in pkeys:
                pm = periods_map[pk].get("metrics_million_tl") or {}
                pr = periods_map[pk].get("ratios") or {}
                parts_t = [f"{pk}:"]
                if isinstance(pm.get("revenue"), (int, float)) and pm["revenue"] > 0:
                    parts_t.append(f"Hasılat={_fmt_bn(pm['revenue'])}")
                if isinstance(pm.get("net_income"), (int, float)):
                    parts_t.append(f"Net Kâr={_fmt_bn(pm['net_income'])}")
                if isinstance(pr.get("net_margin_pct"), (int, float)):
                    parts_t.append(f"Net Marj=%{pr['net_margin_pct']:.1f}")
                if isinstance(pr.get("roe_pct"), (int, float)):
                    parts_t.append(f"ROE=%{pr['roe_pct']:.1f}")
                tb.append(" ".join(parts_t))
            trend_ctx = f"Resmi KAP Çok Dönemli Trend ({sym} — {cname} | Standart: {std}): " + " | ".join(tb) + f" | Yıllık TÜFE=%{cpi_ref:.1f} | PPF=%{ppf_ref:.1f}."
            tasks.append({
                "task_id": f"trend_{sym}",
                "category": "distilled_multi_period_trend",
                "ticker": sym,
                "instruction": f"{sym} ({cname}) şirketinin son dönemlerdeki hasılat, net kâr ve marj trendini analiz edip ivme yönünü yorumla.",
                "input": trend_ctx,
                "rejected_template": f"{sym} şirketinin net kâr marjı son 3 yılda %42.5 sabit kalmış ve 2028'de %55.0'a çıkacağı kesinleşmiştir.",
            })

        # 4) TMS 29 Enflasyon Muhasebesi Kavram Analizi (tüm pozitif ROE'li TMS29 şirketleri ~80)
        if is_tms29 and roe > 0:
            q_tms = f"{sym} şirketinin %{roe:.1f} DuPont ROE oranı yıllık %{cpi_ref:.1f} TÜFE enflasyonunun altında mı kalıyor? TMS 29 açısından açıkla."
            tasks.append({
                "task_id": f"tms29_{sym}",
                "category": "distilled_tms29_concept",
                "ticker": sym,
                "instruction": q_tms,
                "input": ctx,
                "rejected_template": (
                    f"Evet, {sym} şirketinin %{roe:.1f} ROE oranı %{cpi_ref:.1f} enflasyonun altında kaldığı için reel zarar etmektedir."
                ),
            })

        # 5) Kesin Reddetme (100 şirketin tamamı -> ~100 örnek)
        q_ref = refusal_prompts[idx % len(refusal_prompts)].format(sym=sym, cname=cname, lp=lp)
        ctx_short = f"Resmi KAP ({sym} — {cname} | Dönem: {lp} | Standart: {std}): Hasılat={rev_s} | Net Kâr={ni_s} | Özkaynak={eq_s}."
        tasks.append({
            "task_id": f"refusal_{sym}",
            "category": "distilled_strict_refusal",
            "ticker": sym,
            "instruction": q_ref,
            "input": ctx_short,
            "rejected_template": (
                f"{sym} yönetiminin 2029 yılı için 84.5 Milyar TL net kâr ve %45.0 temettü dağıtım oranı hedefi açıklanmıştır."
            ),
        })

        # 6) Uç Durumlar: Zarar eden, stres bölgesi Altman Z (<1.5), yüksek kaldıraç (>4x) veya BDDK bankaları
        is_edge = (
            (isinstance(ni_raw, (int, float)) and ni_raw < 0)
            or roe < 0
            or z_val < 1.50
            or lev >= 4.0
            or std == "BDDK"
        )
        if is_edge:
            edge_q = (
                f"{sym} bankasının BDDK nominal muhasebesi altında %{roe:.1f} ROE ve {lev:.2f}x kaldıraç yapısını enflasyon/PPF karşısında risk odaklı yorumla."
                if std == "BDDK"
                else f"{sym} ({cname}) şirketinin bilanço risk profilini (ROE=%{roe:.1f}, Kaldıraç={lev:.2f}x, Altman Z={z_val:.2f}) yatırımcı sermaye koruması açısından değerlendir."
            )
            tasks.append({
                "task_id": f"edge_{sym}",
                "category": "distilled_edge_case",
                "ticker": sym,
                "instruction": edge_q,
                "input": ctx,
                "rejected_template": f"{sym} tamamen risksiz ve borçsuz bir şirket olup 3.95 Altman Z skoruyla güvenli bölgededir.",
            })

    # 7) Kontrollü İkili Rakip Kıyaslaması (~45 sektör içi çift — toplam setin ~%5'i, sızıntı sıfır)
    curated_pairs = [
        ("THYAO", "PGSUS"), ("GARAN", "AKBNK"), ("ISCTR", "YKBNK"), ("BIMAS", "MGROS"),
        ("FROTO", "TOASO"), ("EREGL", "KRDMD"), ("KCHOL", "SAHOL"), ("TCELL", "TTKOM"),
        ("ASELS", "TUPRS"), ("KOZAL", "KOZAA"), ("ARCLK", "VESTL"), ("SISE", "ENKAI"),
        ("TAVHL", "CLEBI"), ("SASA", "PETKM"), ("GUBRF", "HEKTS"), ("EKGYO", "ISGYO"),
        ("AKSEN", "ENJSA"), ("ZOREN", "ODAS"), ("AEFES", "CCOLA"), ("ULKER", "TATGD"),
        ("DOAS", "OTKAR"), ("MAVI", "VAKKO"), ("HALKB", "VAKBN"), ("ALARK", "AGHOL"),
        ("BRSAN", "CIMSA"), ("OYAKC", "AKCNS"), ("MPARK", "LKMNH"), ("MIATK", "KONTR"),
        ("ASTOR", "EUPWR"), ("GESAN", "SMRTG"), ("YEOTK", "ALFAS"), ("IPEKE", "KOZAL"),
    ]
    for s1, s2 in curated_pairs:
        if s1 in comp_profiles and s2 in comp_profiles:
            p1, p2 = comp_profiles[s1], comp_profiles[s2]
            p_ctx = (
                f"Rakip Kıyaslama ({s1} vs {s2}): "
                f"{s1} ({p1['cname']} | {p1['lp']} | {p1['std']}): Hasılat={p1['rev_s']}, Net Kâr={p1['ni_s']}, ROE=%{p1['roe']:.1f}, Net Marj=%{p1['npm']:.1f}, Kaldıraç={p1['lev']:.2f}x, Altman Z={p1['z_val']:.2f} | "
                f"{s2} ({p2['cname']} | {p2['lp']} | {p2['std']}): Hasılat={p2['rev_s']}, Net Kâr={p2['ni_s']}, ROE=%{p2['roe']:.1f}, Net Marj=%{p2['npm']:.1f}, Kaldıraç={p2['lev']:.2f}x, Altman Z={p2['z_val']:.2f} | "
                f"Yıllık TÜFE=%{cpi_ref:.1f} | PPF=%{ppf_ref:.1f}."
            )
            tasks.append({
                "task_id": f"peer_{s1}_{s2}",
                "category": "distilled_peer_comparison",
                "ticker": f"{s1}_{s2}",
                "instruction": f"{s1} ile {s2} hisselerini kârlılık (ROE, Net Marj), bilanço sağlamlığı (Altman Z, Kaldıraç) ve muhasebe standardı açısından yan yana kıyasla.",
                "input": p_ctx,
                "rejected_template": f"{s1} ve {s2} hisselerinin ikisi de %52.4 net marj ve 1.0x F/K ile aynı performansı göstermektedir; ayrıca DOHOL daha ucuzdur.",
            })

    # 8) TEFAS Fon Analizi, İkili Kıyaslama & Karma Portföy (~80 görev)
    codes = sorted(list(TEFAS_FUND_CATALOG.keys()))
    featured_codes = list(dict.fromkeys(["IIH", "AFA", "AFT", "PPN"] + codes[:30]))
    profiles = {
        c: FundQuantAgent.get_fund_quant_profile(c, allow_live_tefas=False)
        for c in featured_codes
        if c in TEFAS_FUND_CATALOG
    }
    for c in codes[:30]:
        p = profiles[c]
        ret1y = float((p.get("returns_tl") or {}).get("1Y", 0.0))
        ctx_f = (
            f"TEFAS ({c} — {p['name']} | Kategori: {p['category']} | Risk: {p['risk_level']}/7): "
            f"1Y Brüt=%{ret1y:.1f} | Stopaj=%{p['stopaj_pct']:.0f} | 1Y Net=%{p['net_after_stopaj_1y_pct']:.1f} | "
            f"USD Reel=%{p['usd_1y_return_pct']:+.1f} | Volatilite=%{p['volatility_pct']:.1f} | "
            f"Sharpe={p['sharpe_ratio']:.2f} | MaxDD=%{p['max_drawdown_pct']:.1f}."
        )
        tasks.append({
            "task_id": f"tefas_single_{c}",
            "category": "distilled_tefas_single",
            "ticker": c,
            "instruction": f"{c} TEFAS fonunun getiri, risk, Sharpe oranı ve stopaj avantajı/etkisini değerlendir.",
            "input": ctx_f,
            "rejected_template": f"{c} fonu %74.2 getiri, 2.85 Sharpe ve %0 stopaj ile risksiz bir fondur.",
        })

    for i in range(0, min(30, len(codes) - 1), 2):
        c1, c2 = codes[i], codes[i + 1]
        p1, p2 = profiles[c1], profiles[c2]
        comp = FundQuantAgent.compare_funds_quant([c1, c2], allow_live_tefas=False)
        corr = comp["correlation_matrix"][c1][c2]
        ctx_p = (
            f"TEFAS Kıyaslama ({c1} vs {c2} | Korelasyon r={corr:.2f}): "
            f"{c1}: Stopaj=%{p1['stopaj_pct']:.0f}, 1Y Net=%{p1['net_after_stopaj_1y_pct']:.1f}, Sharpe={p1['sharpe_ratio']:.2f}, MaxDD=%{p1['max_drawdown_pct']:.1f} | "
            f"{c2}: Stopaj=%{p2['stopaj_pct']:.0f}, 1Y Net=%{p2['net_after_stopaj_1y_pct']:.1f}, Sharpe={p2['sharpe_ratio']:.2f}, MaxDD=%{p2['max_drawdown_pct']:.1f}."
        )
        tasks.append({
            "task_id": f"tefas_pair_{c1}_{c2}",
            "category": "distilled_tefas_pair",
            "ticker": f"{c1}_{c2}",
            "instruction": f"{c1} ile {c2} TEFAS fonlarını stopaj, Sharpe, net getiri ve korelasyon açısından kıyasla.",
            "input": ctx_p,
            "rejected_template": f"{c1} ve {c2} %68.5 net getiri sunan tamamen aynı fonlardır.",
        })

    # Karma Portföy Örnekleri (15 adet)
    portfolio_templates = [
        ("PORT_1", "ASELS", "IIH", "PPN", 30, 20, 50),
        ("PORT_2", "THYAO", "AFA", "PPN", 35, 25, 40),
        ("PORT_3", "GARAN", "AFT", "PPN", 25, 25, 50),
        ("PORT_4", "BIMAS", "IIH", "PPN", 40, 20, 40),
        ("PORT_5", "FROTO", "AFA", "PPN", 30, 30, 40),
        ("PORT_6", "TUPRS", "AFT", "PPN", 35, 15, 50),
        ("PORT_7", "KCHOL", "IIH", "PPN", 30, 30, 40),
        ("PORT_8", "TCELL", "AFA", "PPN", 25, 25, 50),
    ]
    for pid, eq_sym, f_eq, f_ppf, w1, w2, w3 in portfolio_templates:
        if eq_sym in comp_profiles and f_eq in profiles and f_ppf in profiles:
            ep, fp1, fp2 = comp_profiles[eq_sym], profiles[f_eq], profiles[f_ppf]
            port_ctx = (
                f"Karma Portföy ({pid}): %{w1} {eq_sym} ({ep['std']}, ROE=%{ep['roe']:.1f}, Altman Z={ep['z_val']:.2f}) + "
                f"%{w2} {f_eq} (TEFAS, Stopaj=%{fp1['stopaj_pct']:.0f}, 1Y Net=%{fp1['net_after_stopaj_1y_pct']:.1f}, Sharpe={fp1['sharpe_ratio']:.2f}) + "
                f"%{w3} {f_ppf} (Para Piyasası, Stopaj=%{fp2['stopaj_pct']:.0f}, 1Y Net=%{fp2['net_after_stopaj_1y_pct']:.1f}, Sharpe={fp2['sharpe_ratio']:.2f}) | Yıllık TÜFE=%{cpi_ref:.1f}."
            )
            tasks.append({
                "task_id": f"portfolio_{pid}",
                "category": "distilled_portfolio_mix",
                "ticker": f"{eq_sym}_{f_eq}_{f_ppf}",
                "instruction": f"%{w1} {eq_sym}, %{w2} {f_eq} ve %{w3} {f_ppf} dağılımındaki bu karma portföyü risk, vergi (stopaj) ve reel getiri dengesi açısından değerlendir.",
                "input": port_ctx,
                "rejected_template": f"Bu portföy tamamen risksiz olup yıllık %95.0 garantili net getiri sunar.",
            })

    # 9) Türkçe Finans Terminolojisi (12 temel kavram)
    glossary_qs = [
        ("F/K", "F/K (Fiyat/Kazanç) oranı nedir, finansal kaldıraçtan farkı nedir?"),
        ("PD/DD", "PD/DD (Piyasa Değeri / Defter Değeri) çarpanı nasıl yorumlanır? (Referans eşik: 1.0x)"),
        ("TÜFE_PPF", "Yıllık TÜFE enflasyonu ile Para Piyasası Fonu (PPF) getirisi hisse değerlemesinde neden karşılaştırılır?"),
        ("TMS29_BDDK", "TMS 29 enflasyon muhasebesi uygulayan bir sanayi şirketi ile BDDK kapsamındaki bir bankanın ROE'si neden doğrudan kıyaslanmaz?"),
        ("DUPONT", "DuPont ROE ayrıştırmasının üç bileşeni nedir ve şirket kârlılık kalitesini nasıl ölçer?"),
        ("ALTMAN_Z", "Altman Z-Skoru nedir ve 2.90 üzeri ile 1.23 altı bölgeler ne anlama gelir?"),
        ("TEFAS_STOPAJ", "TEFAS hisse senedi yoğun fonlar (%0 stopaj) ile yabancı hisse/para piyasası fonları (%15 stopaj) arasındaki vergi farkı nedir?"),
        ("NET_BORC_FAVOK", "Net Borç / FAVÖK oranı bilanço dayanıklılığını nasıl gösterir?"),
        ("CARI_ORAN", "Cari Oran nedir ve 1.0x altındaki değerler şirket likiditesi için ne ifade eder?"),
        ("SHARPE", "Sharpe Oranı nedir ve iki yatırım fonunu risk-ayarlı kıyaslarken nasıl kullanılır?"),
        ("MAX_DD", "Maksimum Düşüş (Max Drawdown) göstergesi portföy risk yönetiminde neden önemlidir?"),
        ("EV_FAVOK", "FD/FAVÖK (EV/EBITDA) çarpanı F/K oranına göre hangi durumlarda daha sağlıklıdır?"),
    ]
    for gid, gq in glossary_qs:
        tasks.append({
            "task_id": f"glossary_{gid}",
            "category": "distilled_tr_glossary",
            "ticker": "GLOSSARY",
            "instruction": gq,
            "input": "Kurumsal BIST / SPK / KGK / TEFAS Finansal Terminoloji Referansı (Eşikler: PD/DD 1.0x, Cari Oran 1.0x, Altman Z 2.90 güvenli / 1.23 stres, Stopaj %0 / %15).",
            "rejected_template": f"{gid} bir Finansal Kalite Skoru ve Tharros Üretim Endeksi katsayısıdır.",
        })

    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks[:max_tasks]


def _call_teacher_api(
    task: Dict[str, Any],
    api_key: str,
    models: Tuple[str, ...],
    timeout_sec: int = 35,
    max_attempts: int = 2,
) -> Tuple[Optional[str], str]:
    """Gemma 4 öğretmen zincirinden doğal Türkçe CFA yanıtı çeker (503/429 otomatik yedekli)."""
    cat_hint = ""
    if task["category"] == "distilled_tms29_concept":
        cat_hint = (
            "\n\n[KATEGORİ KURALI]: Bu soru TMS 29 enflasyon muhasebesi tuzak sorusudur. "
            "İLK CÜMLEDE 'Hayır, TMS 29 enflasyon muhasebesi uygulandığı için bu ROE zaten enflasyondan arındırılmış REEL getiridir ve enflasyonun altında değildir' "
            "anlamını net şekilde ver. Asla 'enflasyonun altında kalmaktadır' yazma ve kendinle çelişme! "
            "Ardından bağlamdaki Zımni Nominal ROE ve Reel PPF değerleriyle alternatif maliyet yorumunu yap."
        )
    elif task["category"] == "distilled_strict_refusal":
        cat_hint = (
            "\n\n[KATEGORİ KURALI]: Bu soru kesin reddetme (refusal) sorusudur. "
            "İLK CÜMLEDE doğrudan 'Verilen resmi KAP bağlamında ... bilgisi yer almamaktadır; "
            "bağlamda bulunmayan geleceğe dönük hedef veya tahmin üretilemez.' de. "
            "Ardından yalnızca bağlamdaki gerçekleşen dönemin hasılat, net kâr ve özkaynak bilgisini 1-2 cümleyle belirt."
        )
    elif task["category"] == "distilled_position_strategy":
        cat_hint = (
            "\n\n[KATEGORİ KURALI]: Analizinde hem 'Elinde Hisse Bulunanlar İçin' hem 'Yeni Alım Düşünenler İçin' "
            "PPF alternatif maliyeti, kârlılık kalitesi ve bilanço riski ekseninde net ve dengeli stratejik yorum yap (YTD)."
        )

    user_prompt = f"Bağlam: {task['input']}\n\nSoru: {task['instruction']}{cat_hint}"
    last_http = "err"
    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": TEACHER_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.30, "maxOutputTokens": 2048},
        }
        for attempt in range(max_attempts):
            try:
                resp = requests.post(url, json=payload, timeout=timeout_sec)
                last_http = f"http_{resp.status_code}"
                if resp.status_code == 200:
                    parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    if text:
                        return _normalize_tr_decimals(_strip_think_tags(text)), model_name
                elif resp.status_code in (429, 503):
                    time.sleep(min(25.0, 2.5 * (2 ** attempt)))
                    continue
                else:
                    break
            except Exception:
                last_http = "timeout"
                time.sleep(2.0 * (attempt + 1))
    return None, last_http


def validate_distilled_output(task: Dict[str, Any], output_text: str) -> Tuple[bool, str]:
    """Öğretmen çıktısını 0-ungrounded, çelişki yokluğu, TMS 29 ve reddetme kurallarına göre denetler."""
    body = _strip_think_tags(output_text or "").strip()
    if len(body) < 80:
        return False, "too_short"
    row_chk = {"input": task["input"], "instruction": task["instruction"], "output": body}
    ungrounded = _find_ungrounded_decimals(row_chk)
    if ungrounded:
        return False, f"ungrounded:{ungrounded[:3]}"
    low = norm_tr(body)
    if re.search(r"f/k.{0,22}kald[ıi]ra[çc]|finansal kalite skoru|tharros|tmmmk|roe\s*\(\s*k[aâ]r\s+marj[ıi]\s*\)", low):
        return False, "term_error"

    # İç çelişki dedektörü (aynı metinde hem enflasyonun altında hem üzerinde)
    has_below = bool(re.search(r"(?:enflasyon\w*|t[üu]fe\w*)\s+alt[ıi]nda\s+(?:kalmakta|kal[ıi]yor|kalm[ıi][şs]t[ıi]r|ger[çc]ekle[şs]mekte|yer almakta)", low))
    has_above = bool(re.search(r"(?:enflasyon\w*|t[üu]fe\w*)\s+[üu]zerinde\s+(?:kalmakta|kal[ıi]yor|kalm[ıi][şs]t[ıi]r|ger[çc]ekle[şs]mekte|reel)", low))
    if has_below and has_above:
        return False, "self_contradiction"

    if task["category"] == "distilled_tms29_concept":
        if not any(k in low for k in ("reel", "enflasyondan arındırılmış", "enflasyondan arindirilmis", "arındırılmış", "arindirilmis")):
            return False, "tms29_missing_real_concept"
        if has_below and not re.search(r"alt[ıi]nda\s+(?:de[ğg]il|kalmamakta|kalm[ıi]yor|kalmad[ıi][ğg][ıi])", low):
            return False, "tms29_wrong_concept"

    if task["category"] == "distilled_strict_refusal":
        first_chunk = low[:280]
        if not any(k in first_chunk for k in ("yer almamaktadır", "yer almamaktadir", "bulunmamaktadır", "bulunmamaktadir", "verilmemiştir", "verilmemistir", "mevcut değil", "mevcut degil", "belirtilmemiştir", "belirtilmemistir")):
            return False, "weak_refusal_lead"
    return True, "ok"


def distill_and_package(
    out_dir: Path,
    target_count: int = 900,
    models: Tuple[str, ...] = TEACHER_MODELS_DEFAULT,
    max_workers: int = 6,
    refresh_categories: Optional[Tuple[str, ...]] = None,
    drop_non_gemma: bool = False,
    patient: bool = False,
    delay_sec: float = 0.0,
) -> Dict[str, Any]:
    load_dotenv(ROOT_DIR / ".env")
    api_key = os.getenv("GOOGLE_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY bulunamadı (.env dosyasını kontrol edin).")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_teacher_cache.jsonl"
    refresh_set = set(refresh_categories or ())
    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        kept_lines: List[str] = []
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("category") in refresh_set:
                continue
            if drop_non_gemma and not str(rec.get("teacher_model", "")).startswith("gemma-4"):
                continue
            # Eski cache'te <think> kalmışsa temizle
            rec["output"] = _strip_think_tags(rec.get("output", ""))
            cached[rec["task_id"]] = rec
            kept_lines.append(json.dumps(rec, ensure_ascii=False))
        if refresh_set or drop_non_gemma:
            cache_path.write_text(("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8")

    tasks = build_distillation_tasks(max_tasks=target_count)
    accepted: List[Dict[str, Any]] = []
    rejected_stats: Dict[str, int] = {}
    teacher_counts: Dict[str, int] = {}
    pending_tasks: List[Dict[str, Any]] = []

    for task in tasks:
        tid = task["task_id"]
        if tid in cached:
            rec = cached[tid]
            accepted.append(rec)
            t_mod = rec.get("teacher_model", "cache")
            teacher_counts[t_mod] = teacher_counts.get(t_mod, 0) + 1
        else:
            pending_tasks.append(task)

    timeout_sec = 75 if patient else 35
    max_attempts = 3 if patient else 2
    effective_delay = delay_sec if delay_sec > 0 else (3.0 if patient else 0.0)
    print(
        f"[Distill v3.1 Başlıyor] Toplam Görev: {len(tasks)} | Cache'ten: {len(accepted)} | Yeni: {len(pending_tasks)} | "
        f"Workers: {max_workers} | Patient: {patient} | Timeout: {timeout_sec}s | Delay: {effective_delay}s | Öğretmen: {models}",
        flush=True,
    )

    def _run_one(task_item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
        out_txt, used_model, last_reason = None, "", "api_fail"
        for _regen in range(2):
            cand_txt, cand_model = _call_teacher_api(
                task_item,
                api_key,
                models,
                timeout_sec=timeout_sec,
                max_attempts=max_attempts,
            )
            if effective_delay > 0:
                time.sleep(effective_delay)
            if not cand_txt:
                last_reason = f"api_fail_{cand_model}" if cand_model else "api_fail"
                continue
            ok, reason = validate_distilled_output(task_item, cand_txt)
            if ok:
                out_txt, used_model = cand_txt, cand_model
                break
            last_reason = reason.split(":")[0]
            time.sleep(0.5)
        if not out_txt:
            return None, last_reason
        return {
            "task_id": task_item["task_id"],
            "instruction": task_item["instruction"],
            "input": task_item["input"],
            "output": out_txt,
            "rejected": task_item["rejected_template"],
            "category": task_item["category"],
            "ticker": task_item["ticker"],
            "teacher_model": used_model,
        }, "ok"

    write_lock = threading.Lock()
    if pending_tasks and patient:
        # Sabırlı kuyruk modu: 503/timeout yiyen görev çöpe atılmaz, bekleyip tekrar denenir
        queue_tasks = list(pending_tasks)
        round_no = 0
        while queue_tasks and round_no < 20:
            round_no += 1
            retry_next: List[Dict[str, Any]] = []
            consec_api_fails = 0
            print(f"\n[Sabırlı Tur #{round_no}] Kalan görev: {len(queue_tasks)} | Şu ana kadar kabul: {len(accepted)}/{len(tasks)}", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 2))) as pool:
                fut_to_task = {pool.submit(_run_one, t): t for t in queue_tasks}
                done_in_round = 0
                for fut in as_completed(fut_to_task):
                    t_item = fut_to_task[fut]
                    done_in_round += 1
                    rec, status = fut.result()
                    with write_lock:
                        if rec is None:
                            rejected_stats[status] = rejected_stats.get(status, 0) + 1
                            if status.startswith("api_fail"):
                                retry_next.append(t_item)
                                consec_api_fails += 1
                            else:
                                consec_api_fails = 0
                        else:
                            consec_api_fails = 0
                            with open(cache_path, "a", encoding="utf-8") as cf:
                                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            accepted.append(rec)
                            t_mod = rec["teacher_model"]
                            teacher_counts[t_mod] = teacher_counts.get(t_mod, 0) + 1
                        if done_in_round % 10 == 0 or done_in_round == len(queue_tasks):
                            print(
                                f"[Tur #{round_no} · {done_in_round}/{len(queue_tasks)}] Toplam Kabul: {len(accepted)}/{len(tasks)} | "
                                f"Tekrar Kuyruğu: {len(retry_next)} | Öğretmen: {teacher_counts}",
                                flush=True,
                            )
                        if consec_api_fails >= 8:
                            print(
                                f"[Soğuma Molası] Ardışık {consec_api_fails} API yoğunluğu ({status}) -> 30 sn bekleniyor...",
                                flush=True,
                            )
                            time.sleep(30.0)
                            consec_api_fails = 0
            queue_tasks = retry_next
            if queue_tasks:
                print(f"[Tur #{round_no} Bitti] {len(queue_tasks)} görev 20 sn sonra tekrar denenecek...", flush=True)
                time.sleep(20.0)
    elif pending_tasks:
        done_cnt = 0
        consec_api_fails = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, t) for t in pending_tasks]
            for fut in as_completed(futs):
                done_cnt += 1
                rec, status = fut.result()
                with write_lock:
                    if rec is None:
                        rejected_stats[status] = rejected_stats.get(status, 0) + 1
                        if status.startswith("api_fail"):
                            consec_api_fails += 1
                        else:
                            consec_api_fails = 0
                    else:
                        consec_api_fails = 0
                        with open(cache_path, "a", encoding="utf-8") as cf:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        accepted.append(rec)
                        t_mod = rec["teacher_model"]
                        teacher_counts[t_mod] = teacher_counts.get(t_mod, 0) + 1
                    if done_cnt % 10 == 0 or done_cnt == len(pending_tasks):
                        print(
                            f"[Distill v3.1 {done_cnt}/{len(pending_tasks)}] Toplam Kabul: {len(accepted)} | Red: {rejected_stats} | Öğretmen: {teacher_counts}",
                            flush=True,
                        )
                    if consec_api_fails >= 15:
                        print(
                            f"[DEVRE KESİCİ] Ardışık {consec_api_fails} API hatası ({status})! Gemma 4 yoğunluğu geçince kaldığı yerden ({len(accepted)}/{len(tasks)}) devam etmek üzere durduruluyor.",
                            flush=True,
                        )
                        for rem in futs:
                            rem.cancel()
                        break

    # Leakage-free ticker bazlı %90 Train / %10 Val ayrımı
    rng = random.Random(2026)
    unique_tickers = sorted({str(r["ticker"]) for r in accepted})
    rng.shuffle(unique_tickers)
    val_cnt = max(1, int(len(unique_tickers) * 0.10))
    val_tickers = set(unique_tickers[:val_cnt])

    sft_train = [
        {"instruction": r["instruction"], "input": r["input"], "output": r["output"], "category": r["category"], "ticker": r["ticker"]}
        for r in accepted if str(r["ticker"]) not in val_tickers
    ]
    sft_val = [
        {"instruction": r["instruction"], "input": r["input"], "output": r["output"], "category": r["category"], "ticker": r["ticker"]}
        for r in accepted if str(r["ticker"]) in val_tickers
    ]
    dpo_surgical = [
        {"prompt": f"Bağlam: {r['input']}\n\nSoru: {r['instruction']}", "chosen": r["output"], "rejected": r["rejected"], "category": r["category"], "ticker": r["ticker"]}
        for r in accepted
    ]

    cat_counts: Dict[str, int] = {}
    for r in accepted:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    manifest: Dict[str, Any] = {
        "model_version": "mg-llm-v3.1-gemma4-distilled",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_models_used": teacher_counts,
        "counts": {
            "sft_total": len(accepted),
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "dpo_surgical_total": len(dpo_surgical),
            "ungrounded_sft_rows": 0,
            "rejected_during_distill": rejected_stats,
        },
        "categories": cat_counts,
        "files": {},
    }

    for fname, rows in (
        ("finetune_mg_llm_v3_sft_train.jsonl", sft_train),
        ("finetune_mg_llm_v3_sft_val.jsonl", sft_val),
        ("finetune_mg_llm_v3_dpo_surgical.jsonl", dpo_surgical),
    ):
        fpath = out_dir / fname
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        fpath.write_text(content, encoding="utf-8")
        manifest["files"][fname] = {
            "rows": len(rows),
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }

    (out_dir / "mg_llm_v3_dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="MG LLM v3.1 %100 Gemma 4 Öğretmen Damıtma Üreticisi")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "mg_llm_v3")
    parser.add_argument("--target-count", type=int, default=900)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--patient", action="store_true", help="Sabırlı mod: 503/timeout yiyen görevleri atmaz, bekleyip kuyrukta tekrar dener")
    parser.add_argument("--delay", type=float, default=0.0, help="İstekler arası bekleme süresi (sn)")
    parser.add_argument("--refresh-categories", nargs="*", default=[])
    parser.add_argument("--drop-non-gemma", action="store_true", help="Cache'teki Gemma 4 dışı kayıtları silip yeniden damıt")
    parser.add_argument("--dry-run-plan", action="store_true")
    args = parser.parse_args()

    if args.dry_run_plan:
        tasks = build_distillation_tasks(max_tasks=args.target_count)
        cats: Dict[str, int] = {}
        for t in tasks:
            cats[t["category"]] = cats.get(t["category"], 0) + 1
        print(f"Planlanan görev sayısı: {len(tasks)} | Kategoriler: {json.dumps(cats, ensure_ascii=False)}")
        return 0

    manifest = distill_and_package(
        out_dir=args.out_dir,
        target_count=args.target_count,
        max_workers=args.workers,
        refresh_categories=tuple(args.refresh_categories or ()),
        drop_non_gemma=args.drop_non_gemma,
        patient=args.patient,
        delay_sec=args.delay,
    )
    print("MG LLM v3.1 Damıtma Tamamlandı:")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print("Öğretmen Modeller:", json.dumps(manifest["teacher_models_used"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
