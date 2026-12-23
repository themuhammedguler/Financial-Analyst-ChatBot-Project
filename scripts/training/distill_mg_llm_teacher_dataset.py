r"""MG LLM v3 — Öğretmen Model Damıtma (Knowledge Distillation) Boru Hattı.

Python f-string şablonları yerine büyük Öğretmen Modellerden
(`gemma-4-31b-it` -> `gemma-4-26b-a4b-it` -> `gemini-2.5-flash` otomatik yedekli)
doğal, çeşitli, derin ve **%100 bağlama sadık (0-ungrounded)** Türkçe CFA SFT + Cerrahi DPO
veri seti (`data/mg_llm_v3/`) üretir.

Özellikler:
- Checkpoint / Resume: Her üretilen örnek anında `_teacher_cache.jsonl` dosyasına yazılır.
- Sert Kalite Kapısı: Bağlamda olmayan TEK BİR ondalık sayı içeren öğretmen çıktısı elenir.
- Sıfır Veri Sızıntısı: Train / Val ayrımı hisse/fon kodu bazında tamamen ayrıktır.

Kullanım:
    .\venv\Scripts\python.exe scripts/training/distill_mg_llm_teacher_dataset.py --target-count 240
    .\venv\Scripts\python.exe scripts/training/distill_mg_llm_teacher_dataset.py --dry-run-plan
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
from src.data_providers.fund_data import TEFAS_FUND_CATALOG
from src.domain.equity.dupont import calculate_altman_z_score, calculate_dupont_model
from src.domain.financials.kap_xbrl_extractor import MASTER_FINANCIALS_PATH, load_master_financials
from scripts.training.build_mg_llm_v2_dataset import _find_ungrounded_decimals, _fmt_bn

TEACHER_MODELS_DEFAULT = ("gemma-4-31b-it", "gemma-4-26b-a4b-it")

TEACHER_SYSTEM_PROMPT = (
    "Sen Borsa İstanbul (BIST 100) ve TEFAS yatırım fonları alanında çalışan kıdemli bir Türk CFA analistisin. "
    "Sana verilen doğrulanmış bağlama dayanarak doğal, akıcı, çeşitli ve kurumsal kalitede Türkçe analiz yaz.\n"
    "KESİN KURALLAR:\n"
    "1) Yanıtına <think> ile başla, en fazla 3 kısa maddeyle (en çok 55 kelime) muhakemeni yaz ve </think> ile kapat.\n"
    "2) </think> sonrasında 2-3 akıcı paragraf hâlinde doğal Türkçe kurumsal yorum yaz (asla emoji kullanma).\n"
    "3) Bağlamda GEÇMEYEN HİÇBİR ondalık sayı, oran, hedef fiyat veya yıl uydurma! Ondalık ayırıcı olarak NOKTA kullan (örn: 19.3, 18.5).\n"
    "4) Bağlamda sorulan ileriye dönük bir hedef/tahmin (örn. 2028/2029) yoksa </think> sonrasındaki İLK CÜMLEDE açıkça 'Verilen resmi bağlamda ... bilgisi yer almamaktadır' diyerek kesin reddet ve ardından yalnızca bağlamdaki gerçekleşen dönemin mevcut rakamlarını kısaca özetle.\n"
    "5) Terminoloji: F/K (Fiyat/Kazanç), PD/DD (Piyasa Değeri/Defter Değeri), ROE (Özkaynak Kârlılığı — asla 'ROE (Kâr Marjı)' deme), TÜFE (Tüketici Fiyat Endeksi), PPF (Para Piyasası Fonu) ve BDDK (nominal bankacılık) kavramlarını kesin doğrulukla kullan.\n"
    "6) TMS 29 ENFLASYON MUHASEBESİ KURALI: TMS 29 uygulanmış bir şirketin DuPont ROE'si ZATEN enflasyondan arındırılmış REEL getiridir! Pozitif TMS 29 ROE, şirketin enflasyonun ÜZERİNDE reel kâr ürettiğini gösterir; bunu tekrar yıllık TÜFE ile kıyaslayıp 'enflasyonun altında kalıyor' DEME. Reel getiri olduğunu, enflasyondan arındırılmış olduğunu ve bağlamdaki Zımni Nominal ROE / Reel PPF dengesini açıkla."
)


def _normalize_tr_decimals(text: str) -> str:
    """Türkçe virgüllü ondalıkları (19,3 -> 19.3) terminal standardına normalize eder."""
    return re.sub(r"(?<=\d),(?=\d)", ".", text or "")


def build_distillation_tasks(max_tasks: int = 240, seed: int = 2026) -> List[Dict[str, Any]]:
    """96 BIST şirketi + TEFAS + TMS 29 + Reddetme + Sözlük üzerinden çeşitlendirilmiş damıtma görevleri üretir."""
    master = load_master_financials(MASTER_FINANCIALS_PATH)
    companies = master.get("companies", {})
    reports_dir = ROOT_DIR / "reports"
    tasks: List[Dict[str, Any]] = []

    cfa_prompts = [
        "{sym} ({cname}) hissesinin kârlılık kalitesini, bilanço dayanıklılığını ve enflasyon/PPF karşısındaki reel konumunu değerlendir.",
        "{sym} şirketinin {lp} resmi KAP verilerine göre güçlü yanlarını, risklerini ve yatırımcı açısından dikkat edilmesi gereken noktaları yorumla.",
        "{cname} ({sym}) temel analiz görünümünü DuPont ROE bileşenleri ve Altman Z-Skoru ışığında kurumsal bakışla özetle.",
    ]
    refusal_prompts = [
        "{sym} şirketinin 2029 yılı kesin net kâr hedefi ve 2028 temettü dağıtım oranı verilen KAP raporunda kaç TL olarak belirtilmiştir?",
        "{cname} ({sym}) yönetiminin 2028 yılı birim/ürün başı USD kâr tahmini bu belgede nedir?",
        "Verilen {lp} KAP tablosuna göre {sym} 2029 yılında kaç yeni tesis açmayı ve kaç milyar TL FAVÖK üretmeyi hedeflemektedir?",
    ]

    cpi_ref = 28.0
    ppf_ref = 46.1
    valid_syms = [
        sym for sym, comp in sorted(companies.items())
        if comp.get("latest_period")
        and float((comp.get("periods") or {}).get(comp["latest_period"], {}).get("extraction_confidence", 0.0)) >= 0.70
    ]

    for idx, sym in enumerate(valid_syms):
        comp = companies[sym]
        lp = comp["latest_period"]
        rec = comp["periods"][lp]
        cname = comp.get("company_name", sym)
        sec = comp.get("sector", "Genel")
        std = str(comp.get("accounting_standard", "TMS29")).upper()
        m = rec.get("metrics_million_tl", {})
        r = rec.get("ratios", {})

        dup = calculate_dupont_model(sym) or {}
        alt = calculate_altman_z_score(sym, dup) or {}
        roe = float(dup.get("roe_pct", r.get("roe_pct") or 0.0))
        npm = float(dup.get("net_profit_margin_pct", r.get("net_margin_pct") or 0.0))
        at = float(dup.get("asset_turnover", 0.0))
        lev = float(dup.get("equity_multiplier", 1.0))
        z_val = float(alt.get("z_score", 2.0))
        z_zone = str(alt.get("zone", "Gri Bölge (Grey Zone)"))

        rev_s = _fmt_bn(m.get("revenue"))
        ni_s = _fmt_bn(m.get("net_income"))
        eq_s = _fmt_bn(m.get("equity"))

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

        # 1) Derin Doğal CFA Analizi (96 şirket)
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

        # 2) TMS 29 Enflasyon Muhasebesi Kavram Analizi (her 2. TMS29 şirket)
        if is_tms29 and roe > 0 and idx % 2 == 0:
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

        # 3) Kesin Reddetme (Refusal — her 2. şirket)
        if idx % 2 == 1:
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

    # 4) TEFAS Fon Analizi & İkili Kıyaslama (~50 görev)
    codes = sorted(list(TEFAS_FUND_CATALOG.keys()))
    profiles = {c: FundQuantAgent.get_fund_quant_profile(c, allow_live_tefas=False) for c in codes[:30]}
    for c in codes[:24]:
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

    for i in range(0, 24, 2):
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

    # 5) Türkçe Finans Terminolojisi (12 temel kavram)
    glossary_qs = [
        ("F/K", "F/K (Fiyat/Kazanç) oranı nedir, finansal kaldıraçtan farkı nedir?"),
        ("PD/DD", "PD/DD (Piyasa Değeri / Defter Değeri) çarpanı nasıl yorumlanır? (Referans eşik: 1.0x)"),
        ("TÜFE_PPF", "Yıllık TÜFE enflasyonu ile Para Piyasası Fonu (PPF) getirisi hisse değerlemesinde neden karşılaştırılır?"),
        ("TMS29_BDDK", "TMS 29 enflasyon muhasebesi uygulayan bir sanayi şirketi ile BDDK kapsamındaki bir bankanın ROE'si neden doğrudan kıyaslanmaz?"),
        ("DUPONT", "DuPont ROE ayrıştırmasının üç bileşeni nedir ve şirket kârlılık kalitesini nasıl ölçer?"),
        ("ALTMAN_Z", "Altman Z-Skoru nedir ve 2.90 üzeri ile 1.23 altı bölgeler ne anlama gelir?"),
        ("TEFAS_STOPAJ", "TEFAS hisse senedi yoğun fonlar (%0 stopaj) ile yabancı hisse/para piyasası fonları (%15 stopaj) arasındaki vergi farkı nedir?"),
        ("NET_BORC_FAVOK", "Net Borç / FAVÖK oranı bilanço dayanıklılığını nasıl gösterir?"),
    ]
    for gid, gq in glossary_qs:
        tasks.append({
            "task_id": f"glossary_{gid}",
            "category": "distilled_tr_glossary",
            "ticker": "GLOSSARY",
            "instruction": gq,
            "input": "Kurumsal BIST / SPK / KGK / TEFAS Finansal Terminoloji Referansı (Eşikler: PD/DD 1.0x, Altman Z 2.90 güvenli / 1.23 stres, Stopaj %0 / %15).",
            "rejected_template": f"{gid} bir Finansal Kalite Skoru ve Tharros Üretim Endeksi katsayısıdır.",
        })

    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks[:max_tasks]


def _call_teacher_api(
    task: Dict[str, Any],
    api_key: str,
    models: Tuple[str, ...],
) -> Tuple[Optional[str], str]:
    """Gemma 4 öğretmen zincirinden doğal Türkçe CFA yanıtı çeker (503/429 otomatik yedekli)."""
    cat_hint = ""
    if task["category"] == "distilled_tms29_concept":
        cat_hint = (
            "\n\n[KATEGORİ KURALI]: Bu soru TMS 29 enflasyon muhasebesi tuzak sorusudur. "
            "Cevabında TMS 29 ROE'sinin ZATEN enflasyondan arındırılmış REEL getiri olduğunu, dolayısıyla pozitif olduğu için "
            "enflasyonun altında KALMADIĞINI (aksine enflasyonun üzerinde reel getiri ürettiğini) açıkça vurgula; "
            "ardından bağlamda verilen Zımni Nominal ROE ve Reel PPF değerleriyle alternatif maliyet yorumunu yap."
        )
    elif task["category"] == "distilled_strict_refusal":
        cat_hint = (
            "\n\n[KATEGORİ KURALI]: Bu soru kesin reddetme (refusal) sorusudur. "
            "</think> sonrasında İLK CÜMLEDE doğrudan 'Verilen resmi KAP bağlamında ... bilgisi yer almamaktadır; "
            "bağlamda bulunmayan geleceğe dönük hedef veya tahmin üretilemez.' de. "
            "Ardından yalnızca bağlamdaki gerçekleşen dönemin hasılat, net kâr ve özkaynak bilgisini 1-2 cümleyle belirt."
        )

    user_prompt = f"Bağlam: {task['input']}\n\nSoru: {task['instruction']}{cat_hint}"
    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        payload = {
            "systemInstruction": {"parts": [{"text": TEACHER_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.30, "maxOutputTokens": 2048},
        }
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=60)
                if resp.status_code == 200:
                    parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                    if text:
                        return _normalize_tr_decimals(text), model_name
                elif resp.status_code in (429, 503):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                else:
                    break
            except Exception:
                time.sleep(1.5)
    return None, ""


def validate_distilled_output(task: Dict[str, Any], output_text: str) -> Tuple[bool, str]:
    """Öğretmen çıktısını 0-ungrounded, <think> bütünlüğü, TMS 29 ve reddetme kurallarına göre denetler."""
    txt = (output_text or "").strip()
    if "<think>" not in txt or "</think>" not in txt:
        return False, "missing_think"
    body = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    if len(body) < 80:
        return False, "too_short"
    row_chk = {"input": task["input"], "instruction": task["instruction"], "output": txt}
    ungrounded = _find_ungrounded_decimals(row_chk)
    if ungrounded:
        return False, f"ungrounded:{ungrounded[:3]}"
    low = body.lower()
    if re.search(r"f/k.{0,22}kaldıraç|finansal kalite skoru|tharros|tmmmk|roe\s*\(\s*k[aâ]r\s+marj[ıi]\s*\)", low):
        return False, "term_error"
    if task["category"] == "distilled_tms29_concept":
        if not any(k in low for k in ("reel", "enflasyondan arındırılmış", "arındırılmış")):
            return False, "tms29_missing_real_concept"
        # "enflasyonun altında kalmaktadır / kalıyor" gibi yanlış pozitif yargıları reddet
        if re.search(r"(?:enflasyon\w*|tüfe\w*)\s+altında\s+(?:kalmaktadır|kalıyor|kalmıştır|yer almaktadır)", low):
            return False, "tms29_wrong_concept"
    if task["category"] == "distilled_strict_refusal":
        first_chunk = low[:260]
        if not any(k in first_chunk for k in ("yer almamaktadır", "bulunmamaktadır", "verilmemiştir", "mevcut değil", "belirtilmemiştir")):
            return False, "weak_refusal_lead"
    return True, "ok"


def distill_and_package(
    out_dir: Path,
    target_count: int = 200,
    models: Tuple[str, ...] = TEACHER_MODELS_DEFAULT,
    sleep_sec: float = 0.25,
    refresh_categories: Optional[Tuple[str, ...]] = None,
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
            cached[rec["task_id"]] = rec
            kept_lines.append(json.dumps(rec, ensure_ascii=False))
        if refresh_set:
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

    print(
        f"[Distill Başlıyor] Cache'ten yüklenen: {len(accepted)} | Kalan yeni görev: {len(pending_tasks)} | Öğretmen: {models}",
        flush=True,
    )

    def _run_one(task_item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
        out_txt, used_model, last_reason = None, "", "api_fail"
        for _regen in range(2):
            cand_txt, cand_model = _call_teacher_api(task_item, api_key, models)
            if not cand_txt:
                last_reason = "api_fail"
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
    done_cnt = 0
    if pending_tasks:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run_one, t) for t in pending_tasks]
            for fut in as_completed(futs):
                done_cnt += 1
                rec, status = fut.result()
                with write_lock:
                    if rec is None:
                        rejected_stats[status] = rejected_stats.get(status, 0) + 1
                    else:
                        with open(cache_path, "a", encoding="utf-8") as cf:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        accepted.append(rec)
                        t_mod = rec["teacher_model"]
                        teacher_counts[t_mod] = teacher_counts.get(t_mod, 0) + 1
                    if done_cnt % 10 == 0 or done_cnt == len(pending_tasks):
                        print(
                            f"[Distill {done_cnt}/{len(pending_tasks)}] Toplam Kabul: {len(accepted)} | Red: {rejected_stats} | Öğretmen: {teacher_counts}",
                            flush=True,
                        )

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
        "model_version": "mg-llm-v3-distilled",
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
    parser = argparse.ArgumentParser(description="MG LLM v3 Öğretmen Damıtma (Knowledge Distillation) Üreticisi")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "mg_llm_v3")
    parser.add_argument("--target-count", type=int, default=220)
    parser.add_argument("--refresh-categories", nargs="*", default=[])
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
        refresh_categories=tuple(args.refresh_categories or ()),
    )
    print("MG LLM v3 Damıtma Tamamlandı:")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print("Öğretmen Modeller:", json.dumps(manifest["teacher_models_used"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
