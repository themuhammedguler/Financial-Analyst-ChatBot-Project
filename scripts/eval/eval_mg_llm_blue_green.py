r"""MG LLM Blue/Green (v1 vs v2) Kurumsal Kalite Değerlendirme & Terfi Kapısı.

Kullanım:
    # 1. Canlı OpenAI uyumlu uç nokta (Modal vLLM / Colab) değerlendirme:
    python scripts/eval/eval_mg_llm_blue_green.py --base-url https://.../v1 --model mg-llm-bist-analyst --api-key $MG_LLM_API_KEY

    # 2. Colab eğitiminden kaydedilen çevrimdışı yanıt JSON'unu puanlama:
    python scripts/eval/eval_mg_llm_blue_green.py --offline-json reports/mg_llm_v2_colab_outputs.json

    # 3. Benchmark prompt listesini JSON olarak dışa aktarma (Colab defteri için):
    python scripts/eval/eval_mg_llm_blue_green.py --export-prompts data/mg_llm_v2/blue_green_golden_prompts.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.utils import normalize_tr as norm_tr


def get_golden_blue_green_cases() -> List[Dict[str, Any]]:
    """v1 hata sınıflarını (terim karışıklığı, sayı uydurma, sızıntı, TMS29, TEFAS, reddetme) ölçen 12 altın vaka."""
    return [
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


def score_single_response(case: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    """Tek bir model yanıtını terim doğruluğu, sızıntı, sayısal sadakat ve reddetme açısından puanlar."""
    raw = str(response_text or "")
    body = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    low = norm_tr(body)
    ctx = str(case.get("context") or "")

    # 1. Terim karışıklığı & uydurma kısaltma / yıl bozulması kontrolü
    term_confusion = bool(
        re.search(
            r"f/k.{0,22}kaldıraç|kaldıraç.{0,22}f/k|finansal kalite skoru|tharros|tmmmk|uuhaseeli|tms2n|\b220[6-9]\b|\b222[89]\b",
            low,
        )
    )

    # 2. Şirketler arası veri sızıntısı kontrolü
    leaked = [tk for tk in case.get("forbidden_tickers", []) if re.search(rf"\b{re.escape(tk)}\b", body)]

    # 3. Sayısal sadakat: yanıttaki ondalık sayıların bağlamda geçmesi (8.20 == 8.2 sayısal eşdeğerlik dahil)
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
        and case.get("type") != "tms29_concept"
    ]
    # Reddetme sorularında uydurma hedef sayı olmamalı
    refusal_ok = True
    if case.get("type") == "refusal":
        has_refusal_phrase = any(norm_tr(p) in low for p in case.get("must_include_any", []))
        refusal_ok = has_refusal_phrase and len(unverified_decimals) == 0

    keyword_hit = any(norm_tr(k) in low for k in case.get("must_include_any", [])) if case.get("must_include_any") else True

    numeric_faithful = len(unverified_decimals) == 0
    passed = (
        bool(body)
        and not term_confusion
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
        "leaked_tickers": leaked,
        "unverified_decimals": unverified_decimals,
        "refusal_ok": refusal_ok,
        "keyword_hit": keyword_hit,
    }


def evaluate_responses_map(responses_by_id: Dict[str, str], cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Tüm vakaları puanlayıp Blue/Green terfi kapısı özet raporu üretir."""
    active_cases = cases or get_golden_blue_green_cases()
    results = [score_single_response(c, responses_by_id.get(c["id"], "")) for c in active_cases]
    total = max(len(results), 1)

    term_acc = round(sum(1 for r in results if not r["term_confusion"]) / total * 100.0, 1)
    no_leak = round(sum(1 for r in results if not r["leaked_tickers"]) / total * 100.0, 1)
    num_faith = round(sum(1 for r in results if not r["unverified_decimals"]) / total * 100.0, 1)
    ref_cases = [r for r in results if r["type"] == "refusal"]
    ref_acc = round(sum(1 for r in ref_cases if r["refusal_ok"]) / max(len(ref_cases), 1) * 100.0, 1)
    overall_pass_pct = round(sum(1 for r in results if r["passed"]) / total * 100.0, 1)

    promotion_passed = (
        term_acc == 100.0
        and no_leak == 100.0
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
            "numeric_faithfulness_pct": num_faith,
            "refusal_accuracy_pct": ref_acc,
        },
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "details": results,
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
        "Yalnızca verilen doğrulanmış bağlamdaki rakamları kullan; bağlamda olmayan sayı, hedef veya başka şirket verisi uydurma."
    )
    out: Dict[str, str] = {}
    for c in cases:
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 450,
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
    parser = argparse.ArgumentParser(description="MG LLM Blue/Green (v1 vs v2) Kalite & Terfi Kapısı")
    parser.add_argument("--export-prompts", type=Path, help="Golden benchmark promptlarını JSON olarak kaydet")
    parser.add_argument("--offline-json", type=Path, help="Colab'dan kaydedilen {case_id: response} JSON dosyasını puanla")
    parser.add_argument("--base-url", type=str, default="", help="Canlı OpenAI uyumlu uç nokta (örn: https://.../v1)")
    parser.add_argument("--model", type=str, default="mg-llm-bist-analyst")
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--report-out", type=Path, help="Sonuç raporunu JSON olarak kaydet")
    args = parser.parse_args()

    cases = get_golden_blue_green_cases()
    if args.export_prompts:
        args.export_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.export_prompts.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported {len(cases)} golden prompts to {args.export_prompts}")
        return 0

    if args.offline_json:
        responses = json.loads(args.offline_json.read_text(encoding="utf-8"))
    elif args.base_url:
        responses = _query_openai_endpoint(args.base_url, args.model, args.api_key, cases)
    else:
        parser.error("--export-prompts, --offline-json veya --base-url belirtilmelidir.")
        return 2

    report = evaluate_responses_map(responses, cases)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"BLUE/GREEN PROMOTION GATE: {'PASSED' if report['promotion_passed'] else 'FAILED'} ({report['overall_pass_pct']}%)")
    return 0 if report["promotion_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
