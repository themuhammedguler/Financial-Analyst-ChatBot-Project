"""BIST 100 (2024–2026) 3 Katmanlı İdempotent KAP PDF Hasat & İndeksleme Boru Hattı.

Aşamalar:
1. Keşif (`--discover-only`): Resmi KAP API üzerinden gerçek mali yıl (`year`) + dönem (`donem`)
   + `Konsolide > Solo` önceliğiyle tüm BIST 100 Finansal & Faaliyet Raporlarını bulur.
2. İndirme (`--download-only`): Kibar eşzamanlılık (`max_workers=2`, jitter) + atomik `.part`
   + `%PDF`/`%%EOF`/`pypdfium2` + CID-font kalite kontrolüyle OneDrive dışındaki `C:\\BIST_KAP_Arsiv`
   klasörüne indirir; bozuk CID/non-PDF eklerde otomatik `api/BildirimPdf/{id}` yedeğine düşer.
3. Tam-Metin FTS5 (`--index-fts`): İndirilen tüm PDF'lerin %100 sayfalarını External-Content
   SQLite FTS5 (`data/kap_fulltext_fts.db`) içine yazar, `optimize` + `VACUUM` uygular.
4. Sıcak FAISS (`--index-faiss`): Her şirketin en güncel finansal/faaliyet raporlarından
   sinyal puanlamalı en kritik ~20 sayfayı TPM-duyarlı `GeminiEmbeddings` ile checkpoint'li indeksler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.core.config import DATA_DIR, VECTORSTORE_PATH_STR
from src.data_providers.kap_downloader import (
    BIST_30_TICKERS,
    BIST_100_COMPANIES,
    discover_bist_financial_disclosures,
    download_pdf_atomically,
    get_default_archive_dir,
    resolve_kap_turkish_pdf_candidates,
)
from src.ai.rag.embeddings import GeminiEmbeddings, QuotaExhaustedResumable
from src.ai.rag.fts_store import DEFAULT_FTS_DB_PATH, KAPFullTextStore
from src.ai.rag.ingestion import (
    chunk_documents,
    score_and_select_financial_pages,
    upsert_company_chunks_in_vectorstore,
)
from src.ai.rag.parser import check_pdf_text_quality, parse_pdf_file

MANIFEST_PATH = DATA_DIR / "kap_ingestion_manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_manifest(path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "schema_version": "2.0",
        "updated_at": "",
        "archive_dir": str(get_default_archive_dir()),
        "summary": {},
        "entries": {},
    }


def save_manifest(manifest: Dict[str, Any], path: Path = MANIFEST_PATH) -> None:
    entries = manifest.get("entries", {})
    downloaded = [e for e in entries.values() if e.get("local_path") and Path(e["local_path"]).exists()]
    fts_ok = [e for e in entries.values() if e.get("fts_indexed")]
    faiss_ok = [e for e in entries.values() if e.get("faiss_indexed")]
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest["summary"] = {
        "total_discovered": len(entries),
        "downloaded_pdfs": len(downloaded),
        "downloaded_tickers": len({e["ticker"] for e in downloaded}),
        "fts_indexed_pdfs": len(fts_ok),
        "fts_indexed_tickers": len({e["ticker"] for e in fts_ok}),
        "faiss_indexed_pdfs": len(faiss_ok),
        "faiss_indexed_tickers": len({e["ticker"] for e in faiss_ok}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _entry_key(rec: Dict[str, Any]) -> str:
    return f"{rec['ticker']}::{rec['fiscal_year']}::{rec['period']}::{rec['doc_type']}"


def _target_pdf_path(archive_dir: Path, rec: Dict[str, Any]) -> Path:
    suffix = "Faaliyet_Raporu" if rec["doc_type"] == "faaliyet" else "Finansal_Rapor"
    fname = f"{rec['ticker']}_{rec['fiscal_year']}_{rec['period']}_{suffix}_{rec['disclosure_index']}.pdf"
    return archive_dir / rec["ticker"] / fname


def _download_single_record(rec: Dict[str, Any], archive_dir: Path) -> Dict[str, Any]:
    """Tek bir KAP kaydı için TR PDF indirir, CID font kalitesini doğrular; bozuksa BildirimPdf'e düşer."""
    target_path = _target_pdf_path(archive_dir, rec)
    disc_id = str(rec["disclosure_index"])
    result = dict(rec)

    if target_path.exists() and target_path.stat().st_size > 10 * 1024:
        result["local_path"] = str(target_path)
        result["size_mb"] = round(target_path.stat().st_size / (1024 * 1024), 2)
        result["sha256"] = _sha256_file(target_path)
        result["download_status"] = "cached"
        return result

    session = requests.Session()
    is_finansal = rec.get("doc_type") == "finansal"
    candidates = resolve_kap_turkish_pdf_candidates(
        disc_id,
        session=session,
        prefer_bildirim_pdf=is_finansal,
        skip_head=True,
    )

    for c_idx, cand_url in enumerate(candidates):
        ok = download_pdf_atomically(cand_url, target_path, session=session, timeout=50)
        if not ok:
            continue

        # İlk 5 sayfayı hızlı kalite denetiminden geçir (taranmış veya CID-bozuksa sonraki adaya/BildirimPdf'e geç)
        try:
            docs = parse_pdf_file(target_path)
            q_check = check_pdf_text_quality(docs)
            if not q_check["ok"] and c_idx < len(candidates) - 1:
                target_path.unlink(missing_ok=True)
                continue
            result["quality_status"] = q_check["status"]
            result["avg_chars_per_page"] = q_check["avg_chars"]
            result["garble_ratio"] = q_check["garble_ratio"]
            result["page_count"] = len(docs)
        except Exception:
            result["quality_status"] = "unverified"

        result["local_path"] = str(target_path)
        result["size_mb"] = round(target_path.stat().st_size / (1024 * 1024), 2)
        result["sha256"] = _sha256_file(target_path)
        result["download_url"] = cand_url
        result["download_status"] = "downloaded"
        return result

    result["download_status"] = "failed"
    return result


def run_harvest_pipeline(
    tickers: List[str],
    fiscal_years: List[int],
    archive_dir: Path,
    doc_types: Optional[List[str]] = None,
    do_discover: bool = True,
    do_download: bool = True,
    do_index_fts: bool = True,
    do_index_faiss: bool = True,
    max_pages_faiss: int = 18,
    max_workers: int = 2,
    checkpoint_every: int = 3,
    export_gz: bool = False,
    sync_qdrant: bool = False,
    manifest_path: Path = MANIFEST_PATH,
    fts_db_path: Path = DEFAULT_FTS_DB_PATH,
    vectorstore_path: str = VECTORSTORE_PATH_STR,
) -> Dict[str, Any]:
    manifest = load_manifest(manifest_path)
    manifest["archive_dir"] = str(archive_dir)
    entries = manifest.setdefault("entries", {})

    # 1. KEŞİF AŞAMASI
    if do_discover:
        print(f"\n[1/4] 🔎 KAP Resmi API Keşfi başlıyor ({len(tickers)} şirket | Mali Yıllar: {fiscal_years})...")
        discovered = discover_bist_financial_disclosures(
            tickers=tickers,
            fiscal_years=fiscal_years,
            include_latest_interim=True,
        )
        new_or_updated = 0
        for rec in discovered:
            k = _entry_key(rec)
            prev = entries.get(k)
            if prev is None or int(prev.get("disclosure_index", 0)) < int(rec["disclosure_index"]):
                rec_entry = dict(rec)
                rec_entry["fts_indexed"] = False
                rec_entry["faiss_indexed"] = False
                entries[k] = rec_entry
                new_or_updated += 1
        save_manifest(manifest, manifest_path)
        unique_t = len({e["ticker"] for e in entries.values() if e["ticker"] in set(tickers)})
        print(f"      ✅ {len(discovered)} resmi KAP raporu keşfedildi ({unique_t}/{len(tickers)} şirket | {new_or_updated} yeni/güncel kayıt).")

    target_set = set(tickers)
    allowed_doc_types = set(doc_types or ["finansal", "faaliyet"])
    scoped_keys = [
        k for k, e in entries.items()
        if e.get("ticker") in target_set
        and int(e.get("fiscal_year", 0)) in set(fiscal_years)
        and e.get("doc_type") in allowed_doc_types
    ]

    # 2. ATOMİK İNDİRME AŞAMASI (Öncelik: Finansal Raporlar + BIST 30 önce)
    if do_download:
        b30_set = set(BIST_30_TICKERS)
        to_download = [
            k for k in scoped_keys
            if not (entries[k].get("local_path") and Path(entries[k]["local_path"]).exists())
            and entries[k].get("download_status") != "failed_permanent"
        ]
        to_download.sort(
            key=lambda k: (
                0 if entries[k].get("doc_type") == "finansal" else 1,
                0 if entries[k].get("ticker") in b30_set else 1,
                -int(entries[k].get("fiscal_year", 0)),
                entries[k].get("ticker", ""),
            )
        )
        print(f"\n[2/4] 📥 Atomik KAP PDF İndirme başlıyor ({len(to_download)} indirilecek / {len(scoped_keys)} toplam) -> {archive_dir}")
        archive_dir.mkdir(parents=True, exist_ok=True)
        done_cnt = 0
        ok_cnt = 0
        fail_cnt = 0
        t0 = time.time()

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 3))) as pool:
            future_map = {
                pool.submit(_download_single_record, entries[k], archive_dir): k
                for k in to_download
            }
            for fut in as_completed(future_map):
                k = future_map[fut]
                done_cnt += 1
                try:
                    updated = fut.result()
                    entries[k].update(updated)
                    if updated.get("download_status") in ("downloaded", "cached"):
                        ok_cnt += 1
                    else:
                        fail_cnt += 1
                except Exception as exc:
                    entries[k]["download_status"] = f"error:{exc}"
                    fail_cnt += 1

                if done_cnt % 10 == 0 or done_cnt == len(to_download):
                    save_manifest(manifest, manifest_path)
                    elapsed = time.time() - t0
                    total_mb = sum(float(e.get("size_mb", 0.0)) for e in entries.values() if e.get("local_path"))
                    print(f"      ⏳ [{done_cnt}/{len(to_download)}] Başarılı: {ok_cnt} | Hata: {fail_cnt} | Toplam Arşiv: {total_mb:.1f} MB ({elapsed:.0f}s)")

        save_manifest(manifest, manifest_path)

    # 3. TAM-METİN SQLITE FTS5 İNDEKSLEME (%100 SAYFA KAPSAMI — 0 API MALİYETİ)
    if do_index_fts:
        fts_store = KAPFullTextStore(fts_db_path)
        to_fts = [
            k for k in scoped_keys
            if entries[k].get("local_path")
            and Path(entries[k]["local_path"]).exists()
            and not entries[k].get("fts_indexed")
        ]
        print(f"\n[3/4] 🗄️ External-Content SQLite FTS5 İndeksleme başlıyor ({len(to_fts)} PDF -> %100 tüm sayfalar)...")
        fts_pages_total = 0
        for idx, k in enumerate(to_fts, 1):
            ent = entries[k]
            pdf_p = Path(ent["local_path"])
            try:
                docs = parse_pdf_file(pdf_p)
                q_res = check_pdf_text_quality(docs)
                ent["quality_status"] = q_res["status"]
                ent["avg_chars_per_page"] = q_res["avg_chars"]
                ent["garble_ratio"] = q_res["garble_ratio"]
                if not docs or not q_res["ok"]:
                    ent["fts_indexed"] = False
                    continue

                doc_type_label = "Faaliyet Raporu" if ent["doc_type"] == "faaliyet" else "Finansal Tablolar ve Dipnotlar"
                for d in docs:
                    d.metadata["ticker"] = ent["ticker"]
                    d.metadata["company"] = ent["company"]
                    d.metadata["year"] = int(ent["fiscal_year"])
                    d.metadata["period"] = ent["period"]
                    d.metadata["doc_type"] = doc_type_label
                    d.metadata["disclosure_index"] = int(ent["disclosure_index"])
                    d.metadata["accounting_standard"] = ent.get("accounting_standard", "TMS29")
                    d.metadata["kap_url"] = ent.get("kap_url", "")

                n_pages = fts_store.upsert_document_pages(
                    docs=docs,
                    ticker=ent["ticker"],
                    company=ent["company"],
                    year=int(ent["fiscal_year"]),
                    period=ent["period"],
                    doc_type=doc_type_label,
                    disclosure_index=int(ent["disclosure_index"]),
                    accounting_standard=ent.get("accounting_standard", "TMS29"),
                    kap_url=ent.get("kap_url", ""),
                )
                ent["fts_indexed"] = True
                ent["fts_pages"] = n_pages
                fts_pages_total += n_pages
            except Exception as exc:
                ent["fts_error"] = str(exc)

            if idx % 20 == 0 or idx == len(to_fts):
                save_manifest(manifest, manifest_path)
                print(f"      ⏳ FTS5 [{idx}/{len(to_fts)}] | Eklenen sayfa: {fts_pages_total}")

        db_mb = fts_store.optimize_and_vacuum()
        stats = fts_store.get_stats()
        print(f"      ✅ FTS5 Optimize & VACUUM tamamlandı: {stats['tickers']} şirket, {stats['documents']} PDF, {stats['pages']} sayfa ({db_mb} MB)")
        if export_gz or db_mb > 50.0:
            gz_path, gz_mb = fts_store.export_compressed_gz()
            print(f"      📦 Sıkıştırılmış artifact üretildi: {gz_path.name} ({gz_mb} MB)")
        save_manifest(manifest, manifest_path)

    # 4. SICAK FAISS ANLAMSAL İNDEKSLEME (EN GÜNCEL RAPORLAR, TPM-DUYARLI CHECKPOINT)
    if do_index_faiss:
        # Her (ticker, doc_type) için yalnızca EN GÜNCEL dönem raporunu Sıcak FAISS'e alarak boyut/RAM bütçesini koru
        latest_for_faiss: Dict[tuple[str, str], str] = {}
        for k in scoped_keys:
            ent = entries[k]
            if not (ent.get("local_path") and Path(ent["local_path"]).exists()):
                continue
            if ent.get("quality_status") in ("scanned_ocr_needed", "cid_garbled", "empty_or_scanned"):
                continue
            slot = (ent["ticker"], ent["doc_type"])
            rank = (int(ent.get("fiscal_year", 0)), int(ent.get("donem", 0)), int(ent.get("disclosure_index", 0)))
            prev_k = latest_for_faiss.get(slot)
            if prev_k is None:
                latest_for_faiss[slot] = k
            else:
                pe = entries[prev_k]
                prev_rank = (int(pe.get("fiscal_year", 0)), int(pe.get("donem", 0)), int(pe.get("disclosure_index", 0)))
                if rank > prev_rank:
                    latest_for_faiss[slot] = k

        to_faiss = [k for k in latest_for_faiss.values() if not entries[k].get("faiss_indexed")]
        print(f"\n[4/4] 🧠 Sıcak FAISS İndeksleme başlıyor ({len(to_faiss)} güncel rapor | max {max_pages_faiss} sayfa/rapor)...")

        if to_faiss:
            emb = GeminiEmbeddings(batch_size=40, delay_between_batches=0.35, max_tokens_per_minute=180000)
            pending_chunks = []
            pending_keys: List[str] = []

            for idx, k in enumerate(to_faiss, 1):
                ent = entries[k]
                pdf_p = Path(ent["local_path"])
                try:
                    docs = parse_pdf_file(pdf_p)
                    q_res = check_pdf_text_quality(docs)
                    if not docs or not q_res["ok"]:
                        continue
                    doc_type_label = "Faaliyet Raporu" if ent["doc_type"] == "faaliyet" else "Finansal Tablolar ve Dipnotlar"
                    for d in docs:
                        d.metadata["ticker"] = ent["ticker"]
                        d.metadata["company"] = ent["company"]
                        d.metadata["year"] = int(ent["fiscal_year"])
                        d.metadata["period"] = ent["period"]
                        d.metadata["doc_type"] = doc_type_label
                        d.metadata["disclosure_index"] = int(ent["disclosure_index"])
                        d.metadata["accounting_standard"] = ent.get("accounting_standard", "TMS29")
                        d.metadata["kap_url"] = ent.get("kap_url", "")

                    selected_docs = score_and_select_financial_pages(docs, max_pages=max_pages_faiss)
                    chunks = chunk_documents(selected_docs, add_context_header=True)
                    pending_chunks.extend(chunks)
                    pending_keys.append(k)
                    ent["faiss_selected_pages"] = len(selected_docs)
                    ent["faiss_chunk_count"] = len(chunks)

                    if len(pending_keys) >= checkpoint_every or idx == len(to_faiss):
                        res = upsert_company_chunks_in_vectorstore(
                            pending_chunks,
                            vectorstore_path_str=vectorstore_path,
                            embeddings=emb,
                            sync_qdrant=sync_qdrant,
                        )
                        for pk in pending_keys:
                            entries[pk]["faiss_indexed"] = True
                        save_manifest(manifest, manifest_path)
                        print(f"      💾 Checkpoint [{idx}/{len(to_faiss)}] | +{res['added']} chunk (Toplam FAISS: {res['total']})")
                        pending_chunks = []
                        pending_keys = []
                except QuotaExhaustedResumable as q_exc:
                    print(f"      ⏸️ Embedding günlük kotasına ulaşıldı ({q_exc}). İlerleme kaydedildi — komutu tekrar çalıştırarak kaldığınız yerden devam edebilirsiniz.")
                    save_manifest(manifest, manifest_path)
                    break
                except Exception as exc:
                    ent["faiss_error"] = str(exc)
                    print(f"      ⚠️ FAISS hatası ({ent['ticker']}): {exc}")

    save_manifest(manifest, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="BIST 100 3 Katmanlı KAP PDF Hasat & FTS5/FAISS İndeksleme Boru Hattı")
    parser.add_argument("--scope", choices=["bist30", "bist100", "custom"], default="bist100")
    parser.add_argument("--tickers", nargs="+", default=None, help="Özel sembol listesi (--scope custom için)")
    parser.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--archive-dir", type=str, default=str(get_default_archive_dir()))
    parser.add_argument("--max-pages-faiss", type=int, default=18)
    parser.add_argument("--doc-types", nargs="+", choices=["finansal", "faaliyet"], default=["finansal", "faaliyet"])
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=3)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--skip-discover", action="store_true", help="Mevcut manifestteki keşfedilmiş kayıtları kullan")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--index-fts", action="store_true")
    parser.add_argument("--index-faiss", action="store_true")
    parser.add_argument("--all", action="store_true", help="Keşif + İndirme + FTS5 + Sıcak FAISS tam akış")
    parser.add_argument("--export-gz", action="store_true")
    parser.add_argument("--sync-qdrant", action="store_true")
    args = parser.parse_args()

    if args.scope == "custom" and args.tickers:
        tickers = [t.upper().strip() for t in args.tickers]
    elif args.scope == "bist30":
        tickers = list(BIST_30_TICKERS)
    else:
        tickers = sorted(BIST_100_COMPANIES.keys())

    run_all = args.all or not any((args.discover_only, args.download_only, args.index_fts, args.index_faiss))
    do_discover = (run_all or args.discover_only or args.download_only) and not args.skip_discover
    do_download = run_all or args.download_only
    do_index_fts = run_all or args.index_fts
    do_index_faiss = run_all or args.index_faiss

    manifest = run_harvest_pipeline(
        tickers=tickers,
        fiscal_years=args.years,
        archive_dir=Path(args.archive_dir),
        doc_types=args.doc_types,
        do_discover=do_discover,
        do_download=do_download,
        do_index_fts=do_index_fts,
        do_index_faiss=do_index_faiss,
        max_pages_faiss=args.max_pages_faiss,
        max_workers=args.max_workers,
        checkpoint_every=args.checkpoint_every,
        export_gz=args.export_gz,
        sync_qdrant=args.sync_qdrant,
    )
    print("\n📊 HASAT & İNDEKSLEME ÖZETİ:")
    print(json.dumps(manifest.get("summary", {}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
