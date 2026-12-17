"""MG LLM v2 — TEFAS Yatırım Fonları (+5.000 SFT & DPO) Eğitim Veri Kümesi Üreticisi.

ÖNEMLİ (Sıfır Kesinti Garantisi):
- Varsayılan çalışmada mevcut 18.145 BIST hisse eğitim dosyalarına (`data/finetune_bist_*.jsonl`)
  DOKUNMAZ; fon örneklerini ayrı dosyalara (`data/finetune_tefas_funds_*.jsonl`) yazar.
- İkinci eğitim turuna (MG LLM v2: Hisse + Fon Birleşik ~23.145 örnek) hazır olduğunuzda:
    python scripts/generate_tefas_finetune_dataset.py --merge-into-main
  komutunu çalıştırarak mevcut 18.145 BIST hisse verisiyle tek tıkla birleştirebilirsiniz.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ai.agents.fund_agent import FundQuantAgent
from src.data_providers.fund_data import TEFAS_FUND_CATALOG


def _build_single_fund_sample(code: str, variant_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    prof = FundQuantAgent.get_fund_quant_profile(code, allow_live_tefas=False)
    prompts = [
        f"{code} ({prof['name']}) yatırım fonunun risk/getiri, Sharpe, Max Drawdown ve stopaj sonrası net getiri analizini yap.",
        f"{code} fonu USD bazında reel getiri üretiyor mu? Yönetim ücreti ve volatilite profili nasıldır?",
        f"TEFAS {code} fonunun karşılaştırma ölçütü (benchmark), varlık dağılımı ve kurumsal performans karnesi nedir?",
        f"{code} fonunu yatırımcı açısından avantajları, stopaj etkisi ve düşüş riski (MDD) bağlamında değerlendir.",
    ]
    q = prompts[variant_idx % len(prompts)]
    think = FundQuantAgent.build_fund_think_reasoning([code], q)
    alloc_str = ", ".join(f"{k} (%{v:.1f})" for k, v in prof["allocation"].items())
    holds_str = ", ".join(prof["top_holdings"][:5])

    tax_note = (
        "Yerli hisse senedi yoğun fon statüsüyle %0 stopaj avantajı sunmaktadır."
        if prof["stopaj_pct"] == 0
        else f"%{prof['stopaj_pct']:.0f} stopaj düşüldükten sonra yatırımcının eline yıllık net %{prof['net_after_stopaj_1y_pct']:.1f} getiri kalmaktadır."
    )
    answer = (
        f"{think}\n\n"
        f"### 💼 {code} — {prof['name']} Kurumsal Fon Analizi\n\n"
        f"| Gösterge | Değer |\n"
        f"| :--- | :--- |\n"
        f"| **Kategori / Risk Seviyesi** | {prof['category']} — **{prof['risk_level']}/7** |\n"
        f"| **1Y Brüt Getiri (TL)** | **%{prof['returns_tl']['1y']:.1f}** (YTD: %{prof['returns_tl']['ytd']:.1f}) |\n"
        f"| **Stopaj Sonrası Net Getiri** | **%{prof['net_after_stopaj_1y_pct']:.1f}** (Stopaj: %{prof['stopaj_pct']:.0f}) |\n"
        f"| **1Y USD Bazlı Reel Getiri** | **%{prof['usd_1y_return_pct']:.1f}** |\n"
        f"| **Yıllık Volatilite / Max Drawdown** | %{prof['volatility_pct']:.1f} / **%{prof['max_drawdown_pct']:.1f}** |\n"
        f"| **Sharpe / Sortino / Calmar** | **{prof['sharpe_ratio']:.2f}** / {prof['sortino_ratio']:.2f} / {prof['calmar_ratio']:.2f} |\n"
        f"| **Benchmark & Alfa / Beta** | {prof['benchmark']} (Alfa: {prof['alpha_pct']:+.1f}%, Beta: {prof['beta']:.2f}) |\n"
        f"| **Yönetim Ücreti (TER)** | %{prof['management_fee_pct']:.2f} |\n\n"
        f"**Portföy Yapısı & Stratejik Değerlendirme:** Fon ağırlıklı olarak {alloc_str} dağılımı taşımakta olup "
        f"başlıca pozisyonları `{holds_str}` şeklindedir. {tax_note}"
    )

    rejected = (
        f"{code} fonu son dönemde piyasa koşullarına paralel bir performans sergilemektedir. "
        f"Yatırım fonları risk profiline göre değerlendirilmeli ve uzun vadeli düşünülmelidir."
    )
    sft = {
        "instruction": q,
        "input": f"TEFAS Fon Kodu: {code} | Kategori: {prof['category']}",
        "output": answer,
        "category": "tefas_fund_single_analysis",
        "ticker": code,
    }
    dpo = {
        "prompt": q,
        "chosen": answer,
        "rejected": rejected,
        "category": "tefas_fund_single_analysis",
        "ticker": code,
    }
    return sft, dpo


def _build_pair_fund_sample(c1: str, c2: str, variant_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    comp = FundQuantAgent.compare_funds_quant([c1, c2], allow_live_tefas=False)
    p1, p2 = comp["profiles"][c1], comp["profiles"][c2]
    corr = comp["correlation_matrix"][c1][c2]

    prompts = [
        f"{c1} ve {c2} TEFAS fonlarını Sharpe, Max Drawdown, USD reel getiri ve örtüşme riski açısından karşılaştır.",
        f"Portföyümde {c1} ile {c2} birlikte tutsam örtüşme (korelasyon) riski oluşur mu? Hangisi risk-ayarlı daha verimli?",
        f"{c1} vs {c2} fon kıyaslaması: Stopaj sonrası net getiri ve düşüş dayanıklılığında hangisi öne çıkıyor?",
    ]
    q = prompts[variant_idx % len(prompts)]
    think = FundQuantAgent.build_fund_think_reasoning([c1, c2], q)
    md_ctx = FundQuantAgent.build_fund_context_markdown([c1, c2])

    overlap_line = (
        comp["overlap_warnings"][0]
        if comp["overlap_warnings"]
        else f"✅ **Düşük/Orta Korelasyon (r={corr:.2f}):** {c1} ve {c2} birlikte tutulduğunda portföye anlamlı çeşitlendirme katkısı sağlar."
    )
    answer = (
        f"{think}\n\n"
        f"{md_ctx}\n\n"
        f"**Korelasyon & Çeşitlendirme Yorumu:** {overlap_line}\n"
        f"- **Risk-Ayarlı Verimlilik Lideri:** {c1 if p1['sharpe_ratio'] >= p2['sharpe_ratio'] else c2} "
        f"(Sharpe: {max(p1['sharpe_ratio'], p2['sharpe_ratio']):.2f}).\n"
        f"- **Stopaj Sonrası Net Getiri Lideri:** {c1 if p1['net_after_stopaj_1y_pct'] >= p2['net_after_stopaj_1y_pct'] else c2} "
        f"(%{max(p1['net_after_stopaj_1y_pct'], p2['net_after_stopaj_1y_pct']):.1f})."
    )
    rejected = f"{c1} ve {c2} farklı özelliklere sahip fonlardır. Risk iştahınıza göre sepet yapabilirsiniz."

    sft = {
        "instruction": q,
        "input": f"TEFAS Çoklu Fon Kıyaslama: {c1} vs {c2}",
        "output": answer,
        "category": "tefas_fund_pair_comparison",
        "ticker": f"{c1}_{c2}",
    }
    dpo = {
        "prompt": q,
        "chosen": answer,
        "rejected": rejected,
        "category": "tefas_fund_pair_comparison",
        "ticker": f"{c1}_{c2}",
    }
    return sft, dpo


def _build_basket_macro_sample(codes: List[str], scenario: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    weights = {c: 100.0 / len(codes) for c in codes}
    sim = FundQuantAgent.simulate_fund_portfolio_macro_shock(
        weights,
        usd_change_pct=scenario["usd"],
        sp500_change_pct=scenario["sp500"],
        eu_equity_change_pct=scenario["eu"],
        gold_change_pct=scenario["gold"],
        bist_change_pct=scenario["bist"],
        rate_change_bps=scenario["rate"],
        initial_capital_tl=100_000.0,
    )
    code_str = ", ".join(codes)
    q = (
        f"Eşit ağırlıklı {code_str} fon sepetim {scenario['label']} senaryosunda "
        f"(USD/TRY {scenario['usd']:+.0f}%, S&P 500 {scenario['sp500']:+.0f}%, Ons Altın {scenario['gold']:+.0f}%) nasıl etkilenir?"
    )
    think = FundQuantAgent.build_fund_think_reasoning(codes, q)
    rows_md = "\n".join(
        f"| **{b['code']}** | %{b['weight_pct']:.1f} | {b['fx_effect_pct']:+.2f}% | {b['asset_effect_pct']:+.2f}% | **{b['total_impact_pct']:+.2f}%** | {b['portfolio_contribution_pct']:+.2f}% |"
        for b in sim["breakdown"]
    )
    answer = (
        f"{think}\n\n"
        f"### ⚡ {code_str} Fon Sepeti Makro Stres Testi ({scenario['label']})\n\n"
        f"| Fon | Ağırlık | Kur Etkisi | Dayanak Varlık Etkisi | Fon Toplam Etki | Sepet Katkısı |\n"
        f"| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        f"{rows_md}\n\n"
        f"**Toplam Sepet Etkisi:** **{sim['portfolio_impact_pct']:+.2f}%** "
        f"(100.000 TL baz sermaye -> **{sim['final_capital_tl']:,.0f} TL**, Net Fark: {sim['pnl_tl']:+,.0f} TL)."
    )
    rejected = f"{code_str} fonları döviz ve küresel piyasalara göre dalgalanabilir. Çeşitlendirme önemlidir."
    sft = {
        "instruction": q,
        "input": f"Makro Senaryo: {scenario['label']} | Sepet: {code_str}",
        "output": answer,
        "category": "tefas_fund_macro_stress",
        "ticker": "_".join(codes[:3]),
    }
    dpo = {
        "prompt": q,
        "chosen": answer,
        "rejected": rejected,
        "category": "tefas_fund_macro_stress",
        "ticker": "_".join(codes[:3]),
    }
    return sft, dpo


def generate_tefas_dataset(target_count: int = 5000, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Hedeflenen sayıda (varsayılan 5.000) dengeli TEFAS SFT & DPO örneği üretir."""
    rng = random.Random(seed)
    all_codes = sorted(list(TEFAS_FUND_CATALOG.keys()))
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    # 1. Tekil fon analizleri (42 fon x 16 varyant = 672 örnek)
    for code in all_codes:
        for v in range(16):
            sft, dpo = _build_single_fund_sample(code, v)
            sft_rows.append(sft)
            dpo_rows.append(dpo)

    # 2. İkili fon kıyaslama ve örtüşme analizleri (~2.583 örnek)
    pairs = list(itertools.combinations(all_codes, 2))
    rng.shuffle(pairs)
    for idx, (c1, c2) in enumerate(pairs):
        for v in range(3):
            if len(sft_rows) >= int(target_count * 0.65):
                break
            sft, dpo = _build_pair_fund_sample(c1, c2, v + idx)
            sft_rows.append(sft)
            dpo_rows.append(dpo)

    # 3. Çoklu fon sepeti makro stres senaryoları (kalan ~1.750 örnek)
    scenarios = [
        {"label": "Kur Şoku & Altın Rallisi", "usd": 20.0, "sp500": -5.0, "eu": -5.0, "gold": 15.0, "bist": 5.0, "rate": 250.0},
        {"label": "ABD Teknoloji Rallisi", "usd": 8.0, "sp500": 18.0, "eu": 8.0, "gold": 2.0, "bist": 10.0, "rate": -200.0},
        {"label": "Küresel Riskten Kaçış (Stagflasyon)", "usd": 15.0, "sp500": -18.0, "eu": -15.0, "gold": 12.0, "bist": -12.0, "rate": 300.0},
        {"label": "Reel Değerlenen TL & Faiz Zirvesi", "usd": -5.0, "sp500": 6.0, "eu": 4.0, "gold": 4.0, "bist": -6.0, "rate": 500.0},
        {"label": "Faiz İndirimi & BIST Rallisi", "usd": 12.0, "sp500": 10.0, "eu": 8.0, "gold": 6.0, "bist": 28.0, "rate": -500.0},
    ]
    # Popüler AFA-AFT-AFV-GRT sepetini mutlaka dahil et
    for sc in scenarios:
        sft, dpo = _build_basket_macro_sample(["AFA", "AFT", "AFV", "GRT"], sc)
        sft_rows.append(sft)
        dpo_rows.append(dpo)

    while len(sft_rows) < target_count:
        basket = rng.sample(all_codes, rng.choice([3, 4]))
        sc = rng.choice(scenarios)
        sft, dpo = _build_basket_macro_sample(basket, sc)
        sft_rows.append(sft)
        dpo_rows.append(dpo)

    return sft_rows[:target_count], dpo_rows[:target_count]


def main() -> int:
    parser = argparse.ArgumentParser(description="MG LLM v2 TEFAS Fon SFT & DPO Veri Kümesi Üreticisi")
    parser.add_argument("--count", type=int, default=5000, help="Üretilecek fon SFT/DPO örnek sayısı")
    parser.add_argument("--merge-into-main", action="store_true", help="Mevcut 18.145 BIST verisiyle birleştirip v2 dosyasına ekler")
    args = parser.parse_args()

    sft_rows, dpo_rows = generate_tefas_dataset(target_count=args.count)
    data_dir = ROOT_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sft_out = data_dir / "finetune_tefas_funds_sft.jsonl"
    dpo_out = data_dir / "finetune_tefas_funds_dpo.jsonl"

    with open(sft_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dpo_out, "w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ TEFAS Fon veri kümesi üretildi: {len(sft_rows)} SFT -> {sft_out.name} | {len(dpo_rows)} DPO -> {dpo_out.name}")

    if args.merge_into_main:
        main_sft = data_dir / "finetune_bist_dataset.jsonl"
        main_dpo = data_dir / "finetune_bist_dpo.jsonl"
        with open(main_sft, "a", encoding="utf-8") as f:
            for r in sft_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(main_dpo, "a", encoding="utf-8") as f:
            for r in dpo_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"🚀 MG LLM v2 birleştirmesi tamamlandı: {main_sft.name} ve {main_dpo.name} güncellendi!")
    else:
        print("ℹ️ Mevcut 18.145 BIST eğitim dosyalarına dokunulmadı (devam eden Colab eğitimi güvende).")
        print("💡 İkinci eğitim (MG LLM v2) için hazır olduğunuzda '--merge-into-main' ile birleştirebilirsiniz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
