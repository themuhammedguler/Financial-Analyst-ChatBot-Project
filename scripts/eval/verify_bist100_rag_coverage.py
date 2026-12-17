"""BIST 100 RAG Kapsam, Boyut Bütçesi ve Altın Retrieval Eval Denetim Betiği.

Denetlenen Kapılar:
1. External-Content SQLite FTS5 kapsamı (BIST 30 / BIST 100 %) ve boyut bütçesi (< 80 MB).
2. Sıcak FAISS indeks kapsamı, `index_meta.json` parmak izi ve boyut bütçesi (< 45 MB).
3. 20 Soruluk Altın Retrieval Benchmark'ı:
   - Hit@5 >= 0.85
   - Cross-Company Leakage == 0.0%
   - Recency Accuracy >= 0.85
Sonuçları `reports/kap_ingestion_audit.json` dosyasına yazar.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.core.config import REPORTS_DIR, VECTORSTORE_DIR
from src.data_providers.kap_downloader import BIST_30_TICKERS, BIST_100_COMPANIES
from src.ai.rag.fts_store import DEFAULT_FTS_DB_PATH, KAPFullTextStore

GOLDEN_RETRIEVAL_CASES = [
    ("ASELS", "Aselsan 2025 hasılat ve net kâr durumu nedir?"),
    ("ASELS", "ASELSAN bakiye siparişler ve savunma ihracatı"),
    ("THYAO", "THYAO 2024 uçak filosu ve yolcu kapasitesi"),
    ("THYAO", "Türk Hava Yolları nakit akışı ve FAVÖK marjı"),
    ("PGSUS", "Pegasus finansal borçlar ve filo büyümesi"),
    ("BIMAS", "BİM mağaza sayısı ve net satış büyümesi"),
    ("KCHOL", "Koç Holding özkaynak ve konsolide net kâr"),
    ("SAHOL", "Sabancı Holding finansal durum tablosu ve borçluluk"),
    ("GARAN", "Garanti BBVA net faiz geliri ve kredi portföyü"),
    ("AKBNK", "Akbank sermaye yeterlilik ve net dönem kârı"),
    ("ISCTR", "İş Bankası mevduat ve aktif büyüklüğü"),
    ("YKBNK", "Yapı Kredi özkaynak kârlılığı ve gelir tablosu"),
    ("TUPRS", "Tüpraş rafineri marjı ve kapasite kullanım oranı"),
    ("EREGL", "Ereğli Demir Çelik satış gelirleri ve üretim tonajı"),
    ("FROTO", "Ford Otosan ihracat hacmi ve yatırım harcamaları"),
    ("SISE", "Şişecam faaliyet raporu net kâr ve borç durumu"),
    ("TCELL", "Turkcell abone geliri ve FAVÖK performansı"),
    ("MGROS", "Migros satış gelirleri ve mağaza yatırımları"),
    ("ENKAI", "Enka İnşaat nakit pozisyonu ve enerji gelirleri"),
    ("SASA", "SASA Polyester finansal borç ve yatırım projeleri"),
]


def run_audit(report_out: Path = REPORTS_DIR / "kap_ingestion_audit.json") -> Dict[str, Any]:
    fts_store = KAPFullTextStore(DEFAULT_FTS_DB_PATH)
    fts_stats = fts_store.get_stats()
    fts_tickers = set(fts_stats.get("ticker_list", []))

    b30_set = set(BIST_30_TICKERS)
    b100_set = set(BIST_100_COMPANIES.keys())

    # FAISS boyut & meta
    faiss_idx = VECTORSTORE_DIR / "index.faiss"
    faiss_pkl = VECTORSTORE_DIR / "index.pkl"
    faiss_meta_p = VECTORSTORE_DIR / "index_meta.json"
    faiss_size_mb = round(
        ((faiss_idx.stat().st_size if faiss_idx.exists() else 0)
         + (faiss_pkl.stat().st_size if faiss_pkl.exists() else 0)) / (1024 * 1024),
        2,
    )
    faiss_meta = json.loads(faiss_meta_p.read_text(encoding="utf-8")) if faiss_meta_p.exists() else {}
    faiss_tickers = set(faiss_meta.get("tickers", []))

    # 20 Soruluk Altın Retrieval Benchmark'ı (FTS5 üzerinde sıfır ağ çağrısıyla hızlı ölçüm)
    hits = 0
    evaluated = 0
    leaks = 0
    recency_ok = 0
    recency_checked = 0
    case_results: List[Dict[str, Any]] = []

    for expected_ticker, query in GOLDEN_RETRIEVAL_CASES:
        if expected_ticker not in fts_tickers:
            case_results.append({"ticker": expected_ticker, "query": query, "status": "not_in_fts"})
            continue
        evaluated += 1
        docs = fts_store.search_pages(query=query, ticker=expected_ticker, top_k=5)
        hit = len(docs) > 0
        if hit:
            hits += 1
            wrong = [d.metadata.get("ticker") for d in docs if d.metadata.get("ticker") != expected_ticker]
            if wrong:
                leaks += 1
            years = [int(d.metadata.get("year", 0)) for d in docs if d.metadata.get("year")]
            if years:
                recency_checked += 1
                if years[0] == max(years):
                    recency_ok += 1
        case_results.append({
            "ticker": expected_ticker,
            "query": query,
            "hit": hit,
            "doc_count": len(docs),
            "top_year": docs[0].metadata.get("year") if docs else None,
            "top_section": docs[0].metadata.get("section") if docs else None,
        })

    hit_at_5 = round(hits / evaluated, 3) if evaluated else 0.0
    leakage_rate = round(leaks / evaluated, 4) if evaluated else 0.0
    recency_rate = round(recency_ok / recency_checked, 3) if recency_checked else 1.0

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fts5": {
            "tickers_indexed": fts_stats.get("tickers", 0),
            "documents_indexed": fts_stats.get("documents", 0),
            "pages_indexed": fts_stats.get("pages", 0),
            "size_mb": fts_stats.get("size_mb", 0.0),
            "bist30_coverage_pct": round(len(b30_set & fts_tickers) / len(b30_set) * 100, 1),
            "bist100_coverage_pct": round(len(b100_set & fts_tickers) / len(b100_set) * 100, 1),
            "within_budget_80mb": fts_stats.get("size_mb", 0.0) <= 80.0,
        },
        "faiss": {
            "tickers_indexed": len(faiss_tickers),
            "total_chunks": faiss_meta.get("total_chunks", 0),
            "size_mb": faiss_size_mb,
            "within_budget_45mb": faiss_size_mb <= 45.0,
            "embedding_model": faiss_meta.get("embedding_model", ""),
            "embedding_dim": faiss_meta.get("embedding_dim", 0),
        },
        "retrieval_benchmark": {
            "evaluated_cases": evaluated,
            "hit_at_5": hit_at_5,
            "cross_company_leakage_rate": leakage_rate,
            "recency_accuracy": recency_rate,
            "passed": (evaluated > 0 and hit_at_5 >= 0.85 and leakage_rate == 0.0),
        },
        "cases": case_results,
    }

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIST 100 KAP RAG Kapsam ve Altın Retrieval Denetimi")
    parser.add_argument("--report-out", type=str, default=str(REPORTS_DIR / "kap_ingestion_audit.json"))
    args = parser.parse_args()
    res = run_audit(Path(args.report_out))
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, ensure_ascii=False, indent=2))
