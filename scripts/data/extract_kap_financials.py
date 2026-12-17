r"""BIST 100 Resmi KAP XBRL Finansal Tablo Toplu Çıkarım & Doğrulama CLI Betiği (Plan 01).

Kullanım:
    .\venv\Scripts\python.exe scripts/extract_kap_financials.py --verify
    .\venv\Scripts\python.exe scripts/extract_kap_financials.py --update-reports --verify
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import REPORTS_DIR
from src.domain.financials.kap_xbrl_extractor import (
    FTS_DB_PATH,
    MASTER_FINANCIALS_PATH,
    extract_all_companies_financials,
)


def _update_fundamental_reports(master: dict) -> int:
    """
    `reports/*_latest.json` dosyalarına gerçek KAP dönem/standart ve kâr marjı trendi
    bilgisini mevcut yapıya zarar vermeden yansıtır (sadece güven >= 0.75 kayıtlar).
    """
    updated = 0
    for ticker, comp in master.get("companies", {}).items():
        lp = comp.get("latest_period")
        if not lp:
            continue
        rec = comp.get("periods", {}).get(lp, {})
        if float(rec.get("extraction_confidence", 0.0)) < 0.75:
            continue

        rep_path = REPORTS_DIR / f"{ticker}_latest.json"
        if not rep_path.exists():
            continue

        try:
            with open(rep_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            ratios = rec.get("ratios", {})
            yoy_ni = ratios.get("yoy_net_income_growth_pct")
            net_debt_ebitda = ratios.get("net_debt_to_ebitda")
            eq_mult = ratios.get("equity_multiplier")

            km = data.setdefault("key_metrics", {})
            if yoy_ni is not None:
                if yoy_ni >= 5.0:
                    km["net_profit_margin_trend"] = "Artış"
                elif yoy_ni <= -5.0:
                    km["net_profit_margin_trend"] = "Azalış"
                else:
                    km["net_profit_margin_trend"] = "Sabit"

            if comp.get("accounting_standard") != "BDDK":
                if net_debt_ebitda is not None:
                    if net_debt_ebitda <= 1.2:
                        km["debt_to_equity"] = "Düşük/Yönetilebilir"
                    elif net_debt_ebitda <= 3.0:
                        km["debt_to_equity"] = "Orta"
                    else:
                        km["debt_to_equity"] = "Yüksek"
                elif eq_mult is not None:
                    if eq_mult <= 2.0:
                        km["debt_to_equity"] = "Düşük/Yönetilebilir"
                    elif eq_mult <= 3.2:
                        km["debt_to_equity"] = "Orta"
                    else:
                        km["debt_to_equity"] = "Yüksek"

            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            updated += 1
        except Exception:
            continue
    return updated


def main() -> int:
    parser = argparse.ArgumentParser(description="BIST 100 KAP XBRL Finansal Tablo Çıkarıcı")
    parser.add_argument("--db", type=Path, default=FTS_DB_PATH, help="KAP FTS5 veritabanı yolu")
    parser.add_argument("--out", type=Path, default=MASTER_FINANCIALS_PATH, help="Çıktı JSON yolu")
    parser.add_argument("--verify", action="store_true", help="Örnek şirketler ve düşük güvenli kayıtları yazdır")
    parser.add_argument("--update-reports", action="store_true", help="reports/*_latest.json trend/borçluluk alanlarını güncelle")
    args = parser.parse_args()

    t0 = time.perf_counter()
    master = extract_all_companies_financials(db_path=args.db, output_path=args.out)
    elapsed = time.perf_counter() - t0
    s = master["summary"]

    print(f"✅ KAP XBRL Çıkarımı Tamamlandı ({elapsed:.2f} sn) -> {args.out}")
    print(
        f"   Toplam Şirket: {s['total_companies']} | Dönem-Şirket Kaydı: {s['total_company_periods']}\n"
        f"   Yüksek Güven (>=0.75): {s['high_confidence_companies']} | "
        f"Orta (0.55-0.74): {s['medium_confidence_companies']} | "
        f"Düşük (<0.55): {s['low_confidence_companies']}"
    )

    if args.update_reports:
        n_upd = _update_fundamental_reports(master)
        print(f"   📝 {n_upd} adet reports/*_latest.json temel metrik alanı gerçek KAP verisiyle güncellendi.")

    if args.verify:
        spot = ["ASELS", "THYAO", "AKBNK", "GARAN", "ISCTR", "TUPRS", "BIMAS", "EREGL", "TURSG", "KCHOL"]
        print("\n📊 Örnek Şirket Spot Kontrolü (Milyon TL):")
        print(f"{'Ticker':<7} {'Dönem':<8} {'Std':<6} {'Güven':<6} {'Varlık':>12} {'Özkaynak':>12} {'Hasılat':>12} {'NetKâr':>11} {'ROE%':>7} {'NM%':>7}")
        print("-" * 98)
        for t in spot:
            c = master["companies"].get(t)
            if not c or not c.get("latest_period"):
                print(f"{t:<7} YOK")
                continue
            lp = c["latest_period"]
            rec = c["periods"][lp]
            m = rec["metrics_million_tl"]
            r = rec["ratios"]
            def _f(v):
                return f"{v:,.0f}" if isinstance(v, (int, float)) else "-"
            def _p(v):
                return f"{v:.1f}%" if isinstance(v, (int, float)) else "-"
            print(
                f"{t:<7} {lp:<8} {rec['accounting_standard']:<6} {rec['extraction_confidence']:<6.2f} "
                f"{_f(m['total_assets']):>12} {_f(m['equity']):>12} {_f(m['revenue']):>12} "
                f"{_f(m['net_income']):>11} {_p(r['roe_pct']):>7} {_p(r['net_margin_pct']):>7}"
            )

        low_list = []
        for t, c in master["companies"].items():
            lp = c.get("latest_period")
            conf = c["periods"][lp]["extraction_confidence"] if lp else 0.0
            if conf < 0.75:
                low_list.append((t, lp, conf, c.get("accounting_standard")))
        if low_list:
            print(f"\n⚠️ Güven < 0.75 Olan Şirketler ({len(low_list)}):")
            for item in low_list:
                print("  ", item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
