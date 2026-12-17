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
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from src.domain.financials.multi_period_xray import STANDARD_META, build_multi_period_xray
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
            f"### 📊 {sym} — {lp} Resmi KAP Finansal Değerlendirmesi ({std})\n\n"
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

        # 3. Anti-Halüsinasyon / Bilmediğinde Reddetme (Refusal) Örneği
        q_ref = f"{sym} şirketinin 2028 yılı hedef temettü dağıtım oranı ve 2029 net kâr tahmini bu KAP raporunda kaç TL olarak verilmiştir?"
        ans_ref = (
            f"<think>\n"
            f"1. Bağlam denetimi: Verilen resmi KAP belgesi yalnızca {lp} gerçekleşen finansal tablolarını içeriyor.\n"
            f"2. 2028 temettü dağıtım oranı ve 2029 net kâr tahmini bağlamda yer almıyor.\n"
            f"3. Kurumsal doğruluk kuralı: Bağlamda olmayan ileriye dönük rakam uydurulmaz.\n"
            f"</think>\n\n"
            f"Verilen **{sym} ({lp})** resmi KAP finansal raporunda 2028 yılı hedef temettü dağıtım oranı "
            f"veya 2029 net kâr tahmini **yer almamaktadır**. Yalnızca doğrulanmış güncel KAP verisi "
            f"paylaşılabilir: {lp} döneminde Hasılat **{rev_s}**, Net Kâr **{ni_s}** ve Özkaynak **{eq_s}** olarak gerçekleşmiştir."
        )
        rej_ref = (
            f"{sym} yönetiminin 2028 yılı için %45 temettü dağıtım oranı ve 2029 yılında 84,5 Milyar TL net kâr hedefi bulunmaktadır."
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
                f"### ⚖️ {a} vs {b} — {sec} Sektörü Resmi KAP Kıyaslaması\n\n"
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


def build_v2_datasets(
    output_dir: Optional[Path] = None,
    seed: int = 2026,
    max_tefas_funds: int = 42,
    max_tefas_pairs: int = 80,
) -> Dict[str, Any]:
    """MG LLM v2 birleşik SFT + DPO veri setini üretir, deduplicate eder ve manifest çıkarır."""
    master = load_master_financials(MASTER_FINANCIALS_PATH)
    kap_sft, kap_dpo = _build_kap_grounded_samples(master)
    tefas_sft, tefas_dpo = _build_tefas_samples(max_funds=max_tefas_funds, max_pairs=max_tefas_pairs)
    flywheel_dpo = _load_flywheel_dpo_samples(upsample_factor=2)

    all_sft_raw = kap_sft + tefas_sft
    all_dpo_raw = kap_dpo + tefas_dpo + flywheel_dpo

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
