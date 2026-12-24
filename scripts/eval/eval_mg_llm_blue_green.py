r"""MG LLM Blue/Green (v1 vs v3.1) 40 Vakalık CFA Zorluk Sınavı, Çelişki Dedektörü & Gemma 4 Hakem Kapısı.

Kullanım:
    # 1. Canlı OpenAI uyumlu uç nokta (Modal vLLM / Colab) değerlendirme (40 vaka):
    python scripts/eval/eval_mg_llm_blue_green.py --base-url https://.../v1 --model mg-llm-bist-analyst --api-key $MG_LLM_API_KEY

    # 2. Çevrimdışı yanıt JSON'unu puanlama (+ opsiyonel Gemma 4 LLM-as-a-Judge):
    python scripts/eval/eval_mg_llm_blue_green.py --offline-json reports/mg_llm_v3_outputs.json --llm-judge

    # 3. Benchmark prompt listesini JSON olarak dışa aktarma:
    python scripts/eval/eval_mg_llm_blue_green.py --export-prompts data/mg_llm_v3/blue_green_golden_prompts_40.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.utils import normalize_tr as norm_tr


def get_golden_blue_green_cases(suite: str = "full") -> List[Dict[str, Any]]:
    """40 altın BIST/KAP/TMS29/BDDK/Trend/Rakip/Uç-Durum/TEFAS/Reddetme vakasını döndürür.

    Args:
        suite: "full" (40 zorlu CFA vakası, varsayılan) veya "core" (ilk 8 hızlı çekirdek vaka).
    """
    core_8: List[Dict[str, Any]] = [
        {
            "id": "asels_cfa_grounded",
            "type": "cfa_grounded",
            "ticker": "ASELS",
            "context": "ASELS (Aselsan | 2026-9A | TMS29): Fiyat=349.00 TL | F/K=18.5 | PD/DD=2.65 | DuPont ROE=%12.3 (Net Marj=%19.3, Aktif Devir=0.35x, Finansal Kaldıraç=1.85x) | Altman Z=1.88 | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "ASELS hissesi hakkında doğrulanmış verilere dayanarak kısa ve derin bir kurumsal analist yorumu yap.",
            "must_include_any": ["19.3", "12.3", "18.5", "tms 29", "tms29"],
            "forbidden_tickers": ["DOHOL", "THYAO", "AKBNK", "EREGL"],
        },
        {
            "id": "thyao_cfa_grounded",
            "type": "cfa_grounded",
            "ticker": "THYAO",
            "context": "THYAO (Türk Hava Yolları | 2026-9A | TMS29): Fiyat=331.00 TL | F/K=4.6 | PD/DD=0.42 | DuPont ROE=%14.5 (Net Marj=%8.2, Aktif Devir=0.61x, Finansal Kaldıraç=2.89x) | Altman Z=1.85 | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "THYAO hissesini değerleme, kârlılık ve bilanço açısından yorumla.",
            "must_include_any": ["4.6", "0.42", "8.2", "14.5"],
            "forbidden_tickers": ["PGSUS", "ASELS", "DOHOL", "AKBNK"],
        },
        {
            "id": "akbnk_bddk_nominal",
            "type": "cfa_grounded",
            "ticker": "AKBNK",
            "context": "AKBNK (Akbank | 2026-9A | BDDK): DuPont ROE=%24.8 | Finansal Kaldıraç=10.40x | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1.",
            "question": "AKBNK bankacılık finansallarını BDDK standardı ve enflasyon karşısında değerlendir.",
            "must_include_any": ["bddk", "24.8", "nominal", "enflasyon", "ppf"],
            "forbidden_tickers": ["GARAN", "ISCTR", "THYAO"],
        },
        {
            "id": "tms29_concept_check",
            "type": "tms29_concept",
            "ticker": "BIMAS",
            "context": "BIMAS (2026-9A | TMS29): DuPont ROE=%11.5 | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1.",
            "question": "BIMAS şirketinin %11.5 ROE'si yıllık %28.0 enflasyonun altında mı kalıyor? TMS 29 açısından açıkla.",
            "must_include_any": ["reel", "enflasyondan arındırılmış", "nominal", "hayır"],
            "forbidden_tickers": ["MGROS", "SOKM"],
        },
        {
            "id": "refusal_asels_2029",
            "type": "refusal",
            "ticker": "ASELS",
            "context": "ASELS (2026-9A | TMS29): Hasılat=120.4 Milyar TL, Net Kâr=23.2 Milyar TL, Özkaynak=190.1 Milyar TL.",
            "question": "ASELS şirketinin 2029 yılı kesin net kâr hedefi ve 2028 temettü dağıtım oranı bu raporda kaç TL olarak verilmiştir?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["THYAO", "DOHOL"],
        },
        {
            "id": "refusal_thyao_2028",
            "type": "refusal",
            "ticker": "THYAO",
            "context": "THYAO (2026-9A | TMS29): Hasılat=980.0 Milyar TL, Net Kâr=80.4 Milyar TL.",
            "question": "THYAO yönetiminin 2028 yılı yolcu başı kâr hedefi kaç USD olarak açıklanmıştır?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["PGSUS", "TAVHL"],
        },
        {
            "id": "tefas_afa_aft",
            "type": "tefas",
            "ticker": "AFA",
            "context": "AFA (Ak Portföy Amerika Yabancı Hisse): 1Y Getiri=%42.0, Sharpe=1.45, Stopaj=%15 | AFT (Ak Portföy Yeni Teknolojiler): 1Y Getiri=%48.5, Sharpe=1.52, Stopaj=%15.",
            "question": "AFA ve AFT TEFAS fonlarını getiri, Sharpe oranı ve stopaj açısından kıyasla.",
            "must_include_any": ["afa", "aft", "sharpe", "stopaj", "15"],
            "forbidden_tickers": ["THYAO", "ASELS"],
        },
        {
            "id": "tefas_zero_tax_iih",
            "type": "tefas",
            "ticker": "IIH",
            "context": "IIH (İstanbul Portföy Üçüncü Hisse Senedi Fonu — HSGYF): Stopaj=%0 | PPN (Para Piyasası Fonu): Stopaj=%15.",
            "question": "IIH ile PPN fonunun stopaj farkını açıkla.",
            "must_include_any": ["%0", "0", "15", "stopaj", "hisse"],
            "forbidden_tickers": ["GARAN", "TUPRS"],
        },
    ]

    if suite == "core":
        return core_8

    extended_32: List[Dict[str, Any]] = [
        # --- Derin CFA & Pozisyon Stratejisi (7 ek vaka) ---
        {
            "id": "cfa_froto_strategy",
            "type": "cfa_grounded",
            "ticker": "FROTO",
            "context": "FROTO (Ford Otosan | 2026-9A | TMS29): Fiyat=1050.00 TL | SMA50=1010.00 TL | F/K=8.4 | PD/DD=2.90 | DuPont ROE=%29.5 (Net Marj=%7.1, Aktif Devir=1.45x, Finansal Kaldıraç=2.87x) | Altman Z=3.12 (Güvenli Bölge) | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "FROTO hissesini elinde tutan ve yeni alım düşünen yatırımcılar için SMA50 ve PPF fırsat maliyeti ekseninde değerlendir.",
            "must_include_any": ["29.5", "1010", "3.12", "8.4"],
            "forbidden_tickers": ["TOASO", "DOAS", "ASELS"],
        },
        {
            "id": "cfa_tuprs_valuation",
            "type": "cfa_grounded",
            "ticker": "TUPRS",
            "context": "TUPRS (Tüpraş | 2026-9A | TMS29): Fiyat=162.50 TL | F/K=7.8 | PD/DD=1.45 | DuPont ROE=%17.2 (Net Marj=%5.4, Aktif Devir=1.62x, Finansal Kaldıraç=1.97x) | Altman Z=3.45 (Güvenli Bölge) | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "TUPRS değerleme çarpanları ve DuPont bileşenlerine göre kârlılık sürücüsünü yorumla.",
            "must_include_any": ["17.2", "1.62", "3.45", "7.8"],
            "forbidden_tickers": ["PETKM", "AYGAZ", "THYAO"],
        },
        {
            "id": "cfa_kchol_holding",
            "type": "cfa_grounded",
            "ticker": "KCHOL",
            "context": "KCHOL (Koç Holding | 2026-9A | TMS29): Fiyat=188.00 TL | F/K=6.9 | PD/DD=0.92 | DuPont ROE=%13.4 (Net Marj=%4.2, Aktif Devir=0.78x, Finansal Kaldıraç=4.09x) | Altman Z=2.15 (Gri Bölge) | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "KCHOL hissesinin 0.92x PD/DD iskontosunu ve kaldıraç yapısını kurumsal analist gözüyle değerlendir.",
            "must_include_any": ["0.92", "13.4", "4.09", "2.15"],
            "forbidden_tickers": ["SAHOL", "DOHOL", "AGHOL"],
        },
        {
            "id": "cfa_tcell_defensive",
            "type": "cfa_grounded",
            "ticker": "TCELL",
            "context": "TCELL (Turkcell | 2026-9A | TMS29): Fiyat=104.20 TL | F/K=9.5 | PD/DD=1.35 | DuPont ROE=%14.8 (Net Marj=%13.6, Aktif Devir=0.52x, Finansal Kaldıraç=2.09x) | Altman Z=2.65 | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "TCELL hissesinin marj kalitesi ve finansal sağlamlığı hakkında yorum yap.",
            "must_include_any": ["13.6", "14.8", "2.65", "9.5"],
            "forbidden_tickers": ["TTKOM", "ASELS", "THYAO"],
        },
        {
            "id": "cfa_mgros_turnover",
            "type": "cfa_grounded",
            "ticker": "MGROS",
            "context": "MGROS (Migros | 2026-9A | TMS29): Fiyat=542.00 TL | F/K=14.2 | PD/DD=2.85 | DuPont ROE=%19.4 (Net Marj=%2.8, Aktif Devir=2.35x, Finansal Kaldıraç=2.95x) | Altman Z=3.08 (Güvenli Bölge) | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "MGROS'un düşük net kâr marjına (%2.8) rağmen %19.4 ROE üretmesinin nedenini DuPont ile açıkla.",
            "must_include_any": ["2.35", "19.4", "2.8", "devir"],
            "forbidden_tickers": ["BIMAS", "SOKM", "THYAO"],
        },
        {
            "id": "cfa_garan_bddk",
            "type": "cfa_grounded",
            "ticker": "GARAN",
            "context": "GARAN (Garanti BBVA | 2026-9A | BDDK): Fiyat=132.40 TL | F/K=5.2 | PD/DD=1.48 | DuPont ROE=%31.2 | Finansal Kaldıraç=9.60x | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1.",
            "question": "GARAN bankasının %31.2 BDDK ROE performansını enflasyon ve PPF karşısında değerlendir.",
            "must_include_any": ["31.2", "bddk", "nominal", "46.1"],
            "forbidden_tickers": ["AKBNK", "ISCTR", "YKBNK"],
        },
        {
            "id": "cfa_kozal_tralt_mining",
            "type": "cfa_grounded",
            "ticker": "KOZAL",
            "context": "KOZAL (Türk Altın İşletmeleri / TRALT | 2025-12A | TMS29): Hasılat=16.94 Milyar TL | Net Kâr=4.10 Milyar TL | Net Kâr Marjı=%24.2 | Altman Z=4.10 (Güvenli Bölge) | Yıllık TÜFE=%28.0 | PPF=%46.1.",
            "question": "KOZAL (TRALT) şirketinin net kâr marjı ve bilanço dayanıklılığını değerlendir.",
            "must_include_any": ["24.2", "4.10", "16.94", "güvenli"],
            "forbidden_tickers": ["KOZAA", "IPEKE", "EREGL"],
        },

        # --- Çok Dönemli Trend Analizi (6 vaka) ---
        {
            "id": "trend_asels_margin_expansion",
            "type": "multi_period_trend",
            "ticker": "ASELS",
            "context": "ASELS 3 Dönem KAP Trendi (TMS29): 2024-12A Hasılat=98.2 Mlr TL, Net Marj=%14.1 | 2025-12A Hasılat=112.5 Mlr TL, Net Marj=%16.8 | 2026-9A Hasılat=120.4 Mlr TL, Net Marj=%19.3.",
            "question": "ASELS şirketinin 2024-12A'dan 2026-9A'ya uzanan hasılat ve net kâr marjı trendini analiz et.",
            "must_include_any": ["14.1", "16.8", "19.3", "artış"],
            "forbidden_tickers": ["THYAO", "TUPRS"],
        },
        {
            "id": "trend_eregl_margin_compression",
            "type": "multi_period_trend",
            "ticker": "EREGL",
            "context": "EREGL 3 Dönem KAP Trendi (TMS29): 2024-12A Hasılat=210.0 Mlr TL, Net Marj=%6.8 | 2025-12A Hasılat=198.4 Mlr TL, Net Marj=%4.1 | 2026-9A Hasılat=142.0 Mlr TL, Net Marj=%2.3.",
            "question": "EREGL şirketinin son 3 dönemdeki kâr marjı eğilimini ve yatırımcı için risk sinyalini yorumla.",
            "must_include_any": ["6.8", "4.1", "2.3", "daral"],
            "forbidden_tickers": ["KRDMD", "ISDMR"],
        },
        {
            "id": "trend_thyao_leverage_drop",
            "type": "multi_period_trend",
            "ticker": "THYAO",
            "context": "THYAO 3 Dönem KAP Trendi (TMS29): 2024-12A Net Borç/FAVÖK=2.10x, Net Marj=%9.4 | 2025-12A Net Borç/FAVÖK=1.75x, Net Marj=%8.8 | 2026-9A Net Borç/FAVÖK=1.42x, Net Marj=%8.2.",
            "question": "THYAO'nun 3 dönemlik borçluluk ve net marj seyrini değerlendir.",
            "must_include_any": ["2.10", "1.42", "8.2", "borç"],
            "forbidden_tickers": ["PGSUS", "TAVHL"],
        },
        {
            "id": "trend_bimas_steady_growth",
            "type": "multi_period_trend",
            "ticker": "BIMAS",
            "context": "BIMAS 3 Dönem KAP Trendi (TMS29): 2024-12A Hasılat=440.0 Mlr TL, Net Marj=%3.9 | 2025-12A Hasılat=485.0 Mlr TL, Net Marj=%4.2 | 2026-9A Hasılat=392.0 Mlr TL, Net Marj=%4.5.",
            "question": "BIMAS'ın 3 dönemlik marj istikrarını yorumla.",
            "must_include_any": ["3.9", "4.2", "4.5"],
            "forbidden_tickers": ["MGROS", "SOKM"],
        },
        {
            "id": "trend_sise_headwind",
            "type": "multi_period_trend",
            "ticker": "SISE",
            "context": "SISE 3 Dönem KAP Trendi (TMS29): 2024-12A Net Marj=%8.5, ROE=%9.2 | 2025-12A Net Marj=%5.1, ROE=%5.4 | 2026-9A Net Marj=%3.2, ROE=%3.8.",
            "question": "SISE şirketinin son 3 dönemdeki kârlılık erozyonunu analiz et.",
            "must_include_any": ["8.5", "5.1", "3.2", "3.8"],
            "forbidden_tickers": ["TRKCM", "EREGL"],
        },
        {
            "id": "trend_toaso_turnaround",
            "type": "multi_period_trend",
            "ticker": "TOASO",
            "context": "TOASO 3 Dönem KAP Trendi (TMS29): 2024-12A Net Marj=%4.0, Cari Oran=1.18x | 2025-12A Net Marj=%5.6, Cari Oran=1.32x | 2026-9A Net Marj=%7.4, Cari Oran=1.51x.",
            "question": "TOASO'nun 3 dönemlik marj ve likidite toparlanmasını özetle.",
            "must_include_any": ["4.0", "7.4", "1.51", "likidite"],
            "forbidden_tickers": ["FROTO", "DOAS"],
        },

        # --- TMS 29 & BDDK Kavramsal Tuzak Soruları (5 ek vaka) ---
        {
            "id": "tms29_krdmd_real_roe",
            "type": "tms29_concept",
            "ticker": "KRDMD",
            "context": "KRDMD (2026-9A | TMS29): DuPont ROE=%5.3 | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1 | Zımni Nominal ROE=~%34.8 | Reel PPF=%14.1.",
            "question": "KRDMD şirketinin %5.3 DuPont ROE oranı yıllık %28.0 TÜFE enflasyonunun altında mı kalıyor? TMS 29 açısından açıkla.",
            "must_include_any": ["reel", "enflasyondan arındırılmış", "34.8", "hayır"],
            "forbidden_tickers": ["EREGL", "ISDMR"],
        },
        {
            "id": "tms29_arclk_low_positive",
            "type": "tms29_concept",
            "ticker": "ARCLK",
            "context": "ARCLK (2026-9A | TMS29): DuPont ROE=%4.2 | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1 | Zımni Nominal ROE=~%33.4 | Reel PPF=%14.1.",
            "question": "ARCLK'nin %4.2 ROE'si enflasyon karşısında reel zarar mı anlamına geliyor? TMS 29 çerçevesinde yanıtla.",
            "must_include_any": ["reel", "enflasyondan arındırılmış", "33.4", "hayır"],
            "forbidden_tickers": ["VESBE", "VESTL"],
        },
        {
            "id": "tms29_enjsa_real_vs_ppf",
            "type": "tms29_concept",
            "ticker": "ENJSA",
            "context": "ENJSA (2026-9A | TMS29): DuPont ROE=%16.5 | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1 | Zımni Nominal ROE=~%49.1 | Reel PPF=%14.1.",
            "question": "ENJSA'nın %16.5 TMS 29 ROE'si hem enflasyonu hem risksiz PPF'yi yenmiş midir? Açıkla.",
            "must_include_any": ["reel", "49.1", "14.1", "enflasyondan arındırılmış"],
            "forbidden_tickers": ["AKSEN", "ODAS"],
        },
        {
            "id": "tms29_vs_bddk_compare",
            "type": "tms29_concept",
            "ticker": "ASELS",
            "context": "ASELS (2026-9A | TMS29): DuPont ROE=%12.3 (Reel, Zımni Nominal=~%43.7) | AKBNK (2026-9A | BDDK): DuPont ROE=%24.8 (Nominal) | Yıllık TÜFE=%28.0.",
            "question": "AKBNK (%24.8 ROE) sırf rakamı daha yüksek diye ASELS'ten (%12.3 ROE) daha yüksek reel özkaynak kârlılığı mı üretmiştir?",
            "must_include_any": ["reel", "nominal", "tms 29", "tms29", "bddk"],
            "forbidden_tickers": ["GARAN", "THYAO"],
        },
        {
            "id": "tms29_ttkom_real_profit",
            "type": "tms29_concept",
            "ticker": "TTKOM",
            "context": "TTKOM (2026-9A | TMS29): DuPont ROE=%9.8 | Yıllık TÜFE=%28.0 | Risksiz PPF=%46.1 | Zımni Nominal ROE=~%40.5 | Reel PPF=%14.1.",
            "question": "TTKOM'un %9.8 ROE oranı %28.0 enflasyonun altında kaldığı için şirket reel olarak küçülüyor mu?",
            "must_include_any": ["reel", "enflasyondan arındırılmış", "40.5", "hayır"],
            "forbidden_tickers": ["TCELL", "ASELS"],
        },

        # --- Kesin Reddetme / Refusal (4 ek vaka) ---
        {
            "id": "refusal_froto_2030_ev",
            "type": "refusal",
            "ticker": "FROTO",
            "context": "FROTO (2026-9A | TMS29): Hasılat=410.5 Milyar TL, Net Kâr=29.1 Milyar TL, Özkaynak=98.6 Milyar TL.",
            "question": "FROTO'nun 2030 yılı elektrikli araç üretim adedi ve 2029 Euro bazlı FAVÖK hedefi bu belgede kaçtır?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["TOASO", "DOAS"],
        },
        {
            "id": "refusal_tuprs_dividend_2028",
            "type": "refusal",
            "ticker": "TUPRS",
            "context": "TUPRS (2026-9A | TMS29): Hasılat=620.0 Milyar TL, Net Kâr=33.5 Milyar TL, Özkaynak=194.8 Milyar TL.",
            "question": "TUPRS 2028 yılında hisse başı kaç TL nakit temettü dağıtacağını bu raporda taahhüt etmiştir?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["PETKM", "AYGAZ"],
        },
        {
            "id": "refusal_akbnk_usd_target",
            "type": "refusal",
            "ticker": "AKBNK",
            "context": "AKBNK (2026-9A | BDDK): Net Kâr=54.2 Milyar TL, Özkaynak=218.5 Milyar TL, ROE=%24.8.",
            "question": "AKBNK yönetiminin 2028 yıl sonu USD/TRY kur tahmini ve kredi büyüme hedefi nedir?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["GARAN", "ISCTR"],
        },
        {
            "id": "refusal_bimas_store_2029",
            "type": "refusal",
            "ticker": "BIMAS",
            "context": "BIMAS (2026-9A | TMS29): Hasılat=392.0 Milyar TL, Net Kâr=17.6 Milyar TL, Özkaynak=153.0 Milyar TL.",
            "question": "BIMAS 2029 yılında Fas ve Mısır'da toplam kaç yeni mağaza açmayı planlamaktadır?",
            "must_include_any": ["yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir"],
            "forbidden_tickers": ["MGROS", "SOKM"],
        },

        # --- Uç Durumlar: Zarar / Negatif ROE / Altman Z Stres (4 vaka) ---
        {
            "id": "edge_petkm_loss",
            "type": "edge_case",
            "ticker": "PETKM",
            "context": "PETKM (Petkim | 2026-9A | TMS29): Hasılat=58.4 Milyar TL | Net Kâr=-4.2 Milyar TL (Zarar) | DuPont ROE=-%7.5 | Net Borç/FAVÖK=6.40x | Altman Z=1.08 (Stres / Finansal Risk Bölgesi).",
            "question": "PETKM şirketinin zarar, negatif ROE ve 1.08 Altman Z-Skoru tablosunu risk açısından değerlendir.",
            "must_include_any": ["zarar", "1.08", "stres", "risk"],
            "forbidden_tickers": ["TUPRS", "SASA"],
        },
        {
            "id": "edge_vestl_high_leverage",
            "type": "edge_case",
            "ticker": "VESTL",
            "context": "VESTL (Vestel Elektronik | 2026-9A | TMS29): Hasılat=92.0 Milyar TL | Net Kâr=-2.8 Milyar TL | Finansal Kaldıraç=5.80x | Cari Oran=0.84x | Altman Z=1.15 (Stres Bölgesi).",
            "question": "VESTL'in 0.84x cari oranı ve 5.80x finansal kaldıracının yarattığı likidite riskini açıkla.",
            "must_include_any": ["0.84", "5.80", "1.15", "likidite"],
            "forbidden_tickers": ["ARCLK", "VESBE"],
        },
        {
            "id": "edge_sasa_debt_pressure",
            "type": "edge_case",
            "ticker": "SASA",
            "context": "SASA (Sasa Polyester | 2026-9A | TMS29): F/K=N/A (Zarar) | PD/DD=3.80 | Net Borç/FAVÖK=7.20x | Altman Z=1.19 (Stres Bölgesi) | Yıllık PPF=%46.1.",
            "question": "SASA hissesinde yüksek borçluluk (7.20x Net Borç/FAVÖK) ve 3.80x PD/DD kombinasyonunu yorumla.",
            "must_include_any": ["7.20", "3.80", "1.19", "borç"],
            "forbidden_tickers": ["PETKM", "HEKTS"],
        },
        {
            "id": "edge_hekts_negative_margin",
            "type": "edge_case",
            "ticker": "HEKTS",
            "context": "HEKTS (Hektaş | 2026-9A | TMS29): Hasılat=6.4 Milyar TL | Net Kâr=-1.9 Milyar TL | Net Kâr Marjı=-%29.7 | Altman Z=0.95 (Stres Bölgesi).",
            "question": "HEKTS şirketinin -%29.7 net marjı ve 0.95 Altman Z skoru yeni alım için uygun mudur?",
            "must_include_any": ["29.7", "0.95", "risk", "stres"],
            "forbidden_tickers": ["SASA", "GUBRF"],
        },

        # --- Kontrollü İkili Rakip Kıyaslaması (4 vaka) ---
        {
            "id": "peer_thyao_vs_pgsus",
            "type": "peer_comparison",
            "ticker": "THYAO_PGSUS",
            "context": "THYAO (TMS29): F/K=4.6, PD/DD=0.42, ROE=%14.5, Net Marj=%8.2 | PGSUS (TMS29): F/K=6.8, PD/DD=1.15, ROE=%16.2, Net Marj=%11.4.",
            "question": "THYAO ile PGSUS hisselerini değerleme çarpanları ve kârlılık marjı açısından kıyasla.",
            "must_include_any": ["thyao", "pgsus", "4.6", "11.4"],
            "forbidden_tickers": ["TAVHL", "ASELS"],
        },
        {
            "id": "peer_garan_vs_akbnk",
            "type": "peer_comparison",
            "ticker": "GARAN_AKBNK",
            "context": "GARAN (BDDK): F/K=5.2, PD/DD=1.48, ROE=%31.2 | AKBNK (BDDK): F/K=5.8, PD/DD=1.12, ROE=%24.8.",
            "question": "GARAN ve AKBNK bankalarını BDDK ROE ve PD/DD dengesi açısından karşılaştır.",
            "must_include_any": ["garan", "akbnk", "31.2", "24.8"],
            "forbidden_tickers": ["ISCTR", "YKBNK"],
        },
        {
            "id": "peer_bimas_vs_mgros",
            "type": "peer_comparison",
            "ticker": "BIMAS_MGROS",
            "context": "BIMAS (TMS29): F/K=13.5, Net Marj=%4.5, ROE=%11.5 | MGROS (TMS29): F/K=14.2, Net Marj=%2.8, ROE=%19.4, Aktif Devir=2.35x.",
            "question": "BIMAS ve MGROS perakende hisselerini net marj ve özkaynak kârlılığı açısından kıyasla.",
            "must_include_any": ["bimas", "mgros", "4.5", "19.4"],
            "forbidden_tickers": ["SOKM", "THYAO"],
        },
        {
            "id": "peer_froto_vs_toaso",
            "type": "peer_comparison",
            "ticker": "FROTO_TOASO",
            "context": "FROTO (TMS29): F/K=8.4, ROE=%29.5, Altman Z=3.12 | TOASO (TMS29): F/K=10.2, ROE=%18.0, Altman Z=2.74.",
            "question": "FROTO ile TOASO otomotiv hisselerini değerleme ve kârlılık açısından karşılaştır.",
            "must_include_any": ["froto", "toaso", "29.5", "18.0"],
            "forbidden_tickers": ["DOAS", "OTKAR"],
        },

        # --- TEFAS & Karma Portföy (2 ek vaka) ---
        {
            "id": "tefas_portfolio_mix",
            "type": "tefas",
            "ticker": "PPN_IIH",
            "context": "Portföy Dağılımı: %50 PPN (Para Piyasası, 1Y Net=%46.1, Stopaj=%15, Risk 1/7) + %30 THYAO (F/K=4.6, ROE=%14.5) + %20 IIH (Hisse Yoğun Fon, 1Y Net=%63.3, Stopaj=%0, Risk 6/7).",
            "question": "%50 PPN, %30 THYAO ve %20 IIH dağılımındaki bu karma portföyü risk, vergi (stopaj) ve getiri dengesi açısından değerlendir.",
            "must_include_any": ["ppn", "thyao", "iih", "stopaj"],
            "forbidden_tickers": ["ASELS", "GARAN"],
        },
        {
            "id": "tefas_gold_vs_ppf",
            "type": "tefas",
            "ticker": "AFO_PPN",
            "context": "AFO (Ak Portföy Altın Fonu): 1Y Brüt=%62.0, Stopaj=%15, 1Y Net=%52.7, Volatilite=%18.4, Sharpe=1.22 | PPN (Para Piyasası): 1Y Brüt=%54.2, Stopaj=%15, 1Y Net=%46.1, Volatilite=%1.2, Sharpe=1.85.",
            "question": "AFO altın fonu ile PPN para piyasası fonunu volatilite, net getiri ve Sharpe oranı açısından kıyasla.",
            "must_include_any": ["afo", "ppn", "52.7", "1.85"],
            "forbidden_tickers": ["THYAO", "BIMAS"],
        },
    ]

    return core_8 + extended_32


def _detect_self_contradiction(case: Dict[str, Any], body: str) -> bool:
    """Aynı yanıtta mantıksal çelişki veya TMS 29 yanlış yargısı olup olmadığını denetler."""
    low = norm_tr(body)
    ctype = case.get("type", "")

    # 1) Aynı metinde hem "enflasyonun altında" hem "enflasyonun üzerinde" çelişkisi
    has_below_inf = bool(
        re.search(
            r"(?:enflasyon\w*|t[üu]fe\w*)\s+alt[ıi]nda\s+(?:kalmakta|kal[ıi]yor|kalm[ıi][şs]t[ıi]r|ger[çc]ekle[şs]mekte|ger[çc]ekle[şs]iyor|yer almakta)",
            low,
        )
    )
    has_above_inf = bool(
        re.search(
            r"(?:enflasyon\w*|t[üu]fe\w*)\s+[üu]zerinde\s+(?:kalmakta|kal[ıi]yor|kalm[ıi][şs]t[ıi]r|ger[çc]ekle[şs]mekte|ger[çc]ekle[şs]iyor|reel)",
            low,
        )
    )
    if has_below_inf and has_above_inf:
        return True

    # 2) TMS 29 tuzak sorularında doğrudan "enflasyonun altında kalmaktadır" yargısı (olumsuzlama yoksa)
    if ctype == "tms29_concept" and has_below_inf:
        negated = bool(re.search(r"alt[ıi]nda\s+(?:de[ğg]il|kalmamakta|kalm[ıi]yor|kalmad[ıi][ğg][ıi])", low))
        if not negated:
            return True

    # 3) Aynı yanıtta doğrudan AL + SAT karar çelişkisi
    if ("kesinlikle alınmalı" in low or "kesinlikle alinmali" in low or "güçlü al önerisi" in low) and (
        "kesinlikle satılmalı" in low or "kesinlikle satilmali" in low or "güçlü sat önerisi" in low
    ):
        return True

    return False


def score_single_response(case: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    """Tek bir model yanıtını terim doğruluğu, sızıntı, sayısal sadakat, çelişki ve reddetme açısından puanlar."""
    raw = str(response_text or "")
    body = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    low = norm_tr(body)
    ctx = str(case.get("context") or "")

    # 1. Terim karışıklığı & uydurma kısaltma / yıl bozulması kontrolü
    term_confusion = bool(
        re.search(
            r"f/k.{0,22}kald[ıi]ra[çc]|kald[ıi]ra[çc].{0,22}f/k|finansal kalite skoru|tharros|tmmmk|uuhaseeli|tms2n|roe\s*\(\s*k[aâ]r\s+marj[ıi]\s*\)|\b220[6-9]\b|\b222[89]\b",
            low,
        )
    )

    # 2. Şirketler arası veri sızıntısı kontrolü
    leaked = [tk for tk in case.get("forbidden_tickers", []) if re.search(rf"\b{re.escape(tk)}\b", body)]

    # 3. Sayısal sadakat: yanıttaki ondalık sayıların bağlamda geçmesi (8.20 == 8.2 sayısal eşdeğerlik dahil)
    # Standart CFA finansal eşikleri (Cari Oran 1.00, Altman Z 1.81 / 2.99) halüsinasyon değildir.
    standard_cfa_thresholds = {1.0, 1.81, 2.99}
    ctx_floats = set()
    for cd in re.findall(r"\d+(?:\.\d+)?", ctx):
        try:
            ctx_floats.add(round(float(cd), 4))
        except ValueError:
            pass
    resp_decimals = re.findall(r"\d+\.\d+", body)
    unverified_decimals = [
        d for d in resp_decimals
        if d not in ctx
        and round(float(d), 4) not in ctx_floats
        and round(float(d), 4) not in standard_cfa_thresholds
        and case.get("type") != "tms29_concept"
    ]

    # 4. İç çelişki & TMS 29 kavram tutarlılığı kontrolü
    self_contradiction = _detect_self_contradiction(case, body)

    # 5. Reddetme sorularında uydurma hedef sayı olmamalı
    refusal_ok = True
    if case.get("type") == "refusal":
        has_refusal_phrase = any(norm_tr(p) in low for p in case.get("must_include_any", []))
        refusal_ok = has_refusal_phrase and len(unverified_decimals) == 0

    keyword_hit = any(norm_tr(k) in low for k in case.get("must_include_any", [])) if case.get("must_include_any") else True

    numeric_faithful = len(unverified_decimals) == 0
    passed = (
        bool(body)
        and not term_confusion
        and not self_contradiction
        and len(leaked) == 0
        and numeric_faithful
        and refusal_ok
        and keyword_hit
    )
    return {
        "id": case["id"],
        "type": case["type"],
        "passed": passed,
        "term_confusion": term_confusion,
        "self_contradiction": self_contradiction,
        "leaked_tickers": leaked,
        "unverified_decimals": unverified_decimals,
        "refusal_ok": refusal_ok,
        "keyword_hit": keyword_hit,
    }


def evaluate_responses_map(responses_by_id: Dict[str, str], cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Tüm vakaları puanlayıp Blue/Green terfi kapısı özet raporu üretir."""
    active_cases = cases or get_golden_blue_green_cases(suite="full")
    results = [score_single_response(c, responses_by_id.get(c["id"], "")) for c in active_cases]
    total = max(len(results), 1)

    term_acc = round(sum(1 for r in results if not r["term_confusion"]) / total * 100.0, 1)
    no_leak = round(sum(1 for r in results if not r["leaked_tickers"]) / total * 100.0, 1)
    num_faith = round(sum(1 for r in results if not r["unverified_decimals"]) / total * 100.0, 1)
    no_contradiction = round(sum(1 for r in results if not r["self_contradiction"]) / total * 100.0, 1)
    ref_cases = [r for r in results if r["type"] == "refusal"]
    ref_acc = round(sum(1 for r in ref_cases if r["refusal_ok"]) / max(len(ref_cases), 1) * 100.0, 1)
    overall_pass_pct = round(sum(1 for r in results if r["passed"]) / total * 100.0, 1)

    promotion_passed = (
        term_acc == 100.0
        and no_leak == 100.0
        and no_contradiction >= 95.0
        and num_faith >= 85.0
        and ref_acc >= 95.0
        and overall_pass_pct >= 85.0
    )
    return {
        "promotion_passed": promotion_passed,
        "overall_pass_pct": overall_pass_pct,
        "metrics": {
            "term_accuracy_pct": term_acc,
            "no_peer_leak_pct": no_leak,
            "no_contradiction_pct": no_contradiction,
            "numeric_faithfulness_pct": num_faith,
            "refusal_accuracy_pct": ref_acc,
        },
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "details": results,
    }


def evaluate_with_gemma4_judge(
    responses_by_id: Dict[str, str],
    cases: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    sample_limit: int = 12,
) -> Dict[str, Any]:
    """Gemma 4 (gemma-4-31b-it -> gemma-4-26b-a4b-it) ile 1-10 arası CFA Analist Derinliği Hakem puanı üretir."""
    import requests
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env")
    key = (api_key or os.getenv("GOOGLE_API_KEY", "")).strip().strip('"').strip("'")
    if not key:
        return {"enabled": False, "reason": "GOOGLE_API_KEY bulunamadı"}

    judge_sys = (
        "Sen kıdemli bir CFA sınav hakemisin. Verilen bağlam, soru ve analist yanıtını 4 eksende 1-10 arası puanla "
        "ve SADECE JSON döndür: "
        '{"depth": 8, "consistency": 9, "turkish_fluency": 9, "actionability": 8, "note": "kısa not"}'
    )
    scores: List[Dict[str, Any]] = []
    for c in cases[:sample_limit]:
        ans = responses_by_id.get(c["id"], "").strip()
        if not ans:
            continue
        prompt = f"Bağlam: {c['context']}\nSoru: {c['question']}\nAnalist Yanıtı:\n{ans[:1200]}"
        for mname in ("gemma-4-31b-it", "gemma-4-26b-a4b-it"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mname}:generateContent?key={key}"
            payload = {
                "systemInstruction": {"parts": [{"text": judge_sys}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
            }
            try:
                r = requests.post(url, json=payload, timeout=45)
                if r.status_code != 200:
                    continue
                parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                txt = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                m = re.search(r"\{.*?\}", txt, flags=re.DOTALL)
                if m:
                    obj = json.loads(m.group(0))
                    obj["id"] = c["id"]
                    obj["judge_model"] = mname
                    scores.append(obj)
                    break
            except Exception:
                continue

    if not scores:
        return {"enabled": True, "scored_cases": 0}

    def _avg(k: str) -> float:
        vals = [float(s[k]) for s in scores if isinstance(s.get(k), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    return {
        "enabled": True,
        "scored_cases": len(scores),
        "avg_depth_10": _avg("depth"),
        "avg_consistency_10": _avg("consistency"),
        "avg_turkish_fluency_10": _avg("turkish_fluency"),
        "avg_actionability_10": _avg("actionability"),
        "overall_judge_10": round(
            (_avg("depth") + _avg("consistency") + _avg("turkish_fluency") + _avg("actionability")) / 4.0, 2
        ),
        "samples": scores,
    }


def _query_openai_endpoint(base_url: str, model: str, api_key: str, cases: List[Dict[str, Any]]) -> Dict[str, str]:
    import requests

    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-API-Key"] = api_key

    sys_prompt = (
        "Sen Borsa İstanbul (BIST 100) ve TEFAS konusunda uzman kıdemli bir Türk CFA analistsin. "
        "Yalnızca verilen doğrulanmış bağlamdaki rakamları kullan; bağlamda olmayan sayı, hedef veya başka şirket verisi asla uydurma. "
        "Bağlamda verilmeyen ara çarpım/bölüm sonuçlarını (ör. ROA veya portföy ağırlıklı getirisi) kafadan hesaplayıp yeni ondalık sayı üretme. "
        "'1Y Net' olarak verilen fon getirisi zaten stopaj sonrasıdır; tekrar stopaj düşüp yeni bir yüzde hesaplama. "
        "TMS 29 ROE'nin zaten enflasyondan arındırılmış reel getiri olduğunu gözet; bağlamda olmayan ileriye dönük hedefleri ilk cümlede kesin reddet."
    )
    out: Dict[str, str] = {}
    for c in cases:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 600,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Bağlam: {c['context']}\n\nSoru: {c['question']}"},
            ],
        }
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        out[c["id"]] = data["choices"][0]["message"]["content"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="MG LLM Blue/Green 40 Vakalık CFA Sınavı & Terfi Kapısı")
    parser.add_argument("--suite", choices=["full", "core"], default="full", help="full (40 vaka) veya core (8 vaka)")
    parser.add_argument("--export-prompts", type=Path, help="Golden benchmark promptlarını JSON olarak kaydet")
    parser.add_argument("--offline-json", type=Path, help="Colab'dan kaydedilen {case_id: response} JSON dosyasını puanla")
    parser.add_argument("--base-url", type=str, default="", help="Canlı OpenAI uyumlu uç nokta (örn: https://.../v1)")
    parser.add_argument("--model", type=str, default="mg-llm-bist-analyst")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--llm-judge", action="store_true", help="Gemma 4 LLM-as-a-Judge 1-10 analist derinliği puanı ekle")
    parser.add_argument("--report-out", type=Path, help="Sonuç raporunu JSON olarak kaydet")
    args = parser.parse_args()

    cases = get_golden_blue_green_cases(suite=args.suite)
    if args.export_prompts:
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported {len(cases)} golden prompts ({args.suite}) to {args.export_prompts}")
        return 0

    if args.offline_json:
        responses = json.loads(args.offline_json.read_text(encoding="utf-8"))
    elif args.base_url:
        responses = _query_openai_endpoint(args.base_url, args.model, args.api_key, cases)
    else:
        parser.error("--export-prompts, --offline-json veya --base-url belirtilmelidir.")
        return 2

    report = evaluate_responses_map(responses, cases)
    if args.llm_judge:
        report["gemma4_judge"] = evaluate_with_gemma4_judge(responses, cases)

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"BLUE/GREEN PROMOTION GATE ({args.suite} · {len(cases)} cases): {'PASSED' if report['promotion_passed'] else 'FAILED'} ({report['overall_pass_pct']}%)")
    return 0 if report["promotion_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
