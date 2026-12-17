"""KAP Raporları Vektör İndeksleme ve Gelişmiş Chunking Modülü.

Bu modül:
1. KAP PDF raporlarını sayfa sayfa okur,
2. Contextual Chunking ile her parçaya şirket, yıl, sayfa ve bölüm üstbilgisi ekler,
3. Tablo ve dipnot satırlarının parçalanmasını engelleyerek FAISS ve BM25 için optimize eder,
4. Artırımlı (incremental) indeksleme desteği sunar.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm

from langchain_core.documents import Document
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from src.core.config import (
    DATA_DIR,
    VECTORSTORE_DIR,
    VECTORSTORE_PATH_STR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
)
from src.ai.rag.parser import parse_pdf_file
from src.ai.rag.embeddings import GeminiEmbeddings


def get_all_pdf_files(data_dir: Path = DATA_DIR) -> List[Path]:
    """Tüm PDF dosyalarını data klasörü altından rekürsif olarak bulur."""
    return sorted(list(data_dir.glob("**/*.pdf")))


def load_and_parse_all_pdfs(pdf_files: List[Path]) -> List[Document]:
    """Tüm PDF'leri pypdfium2 ile hızlıca temizleyip Document nesnelerine dönüştürür."""
    all_docs = []
    print(f"\n[Ingestion] Toplam {len(pdf_files)} PDF dosyası taranıyor...")

    for idx, pdf_path in enumerate(pdf_files):
        t0 = time.time()
        docs = parse_pdf_file(pdf_path)
        all_docs.extend(docs)
        print(f"[{idx+1}/{len(pdf_files)}] {pdf_path.name[:38]:38} | {len(docs)} sayfa | {time.time()-t0:.2f}s")

    print(f"[Ingestion] Toplam {len(all_docs)} sayfa metin başarıyla yüklendi.")
    return all_docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    add_context_header: bool = True,
) -> List[Document]:
    """
    Dokümanları finansal tabloların ve paragrafların bütünlüğünü koruyarak böler.
    Her chunk'ın başına şirket, yıl, bölüm ve sayfa etiketini ekleyerek
    (Contextual Chunking) embedding doğruluğunu ve hafıza kalitesini maksimize eder.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_documents(documents)

    if not add_context_header:
        return raw_chunks

    contextual_chunks = []
    for c in raw_chunks:
        meta = c.metadata
        comp = meta.get("company", "BIST Şirketi")
        ticker = meta.get("ticker", "")
        year = meta.get("year", "")
        period = meta.get("period", "12A")
        section = meta.get("section", "Finansal Rapor")
        page = meta.get("page", 1)
        doc_type = meta.get("doc_type", "KAP Raporu")
        std = meta.get("accounting_standard", "")
        unit = meta.get("monetary_unit", "")

        # Yapışkan Bağlamsal Üstbilgi (Sticky Contextual RAG Header — Birim ve Standart Kaybını Önler)
        extra_bits = []
        if std:
            extra_bits.append(f"Standart: {std}")
        if unit:
            extra_bits.append(f"Birim: {unit}")
        extra_str = (" | " + " | ".join(extra_bits)) if extra_bits else ""
        header = f"[{comp} ({ticker}) | {year}-{period} {doc_type}{extra_str} | Bölüm: {section} | Sayfa: {page}]\n"
        enhanced_content = header + c.page_content

        contextual_chunks.append(
            Document(page_content=enhanced_content, metadata=meta)
        )

    print(f"[Ingestion] Dokümanlar {len(contextual_chunks)} adet bağlamsal parçaya (contextual chunk) dönüştürüldü.")
    return contextual_chunks


def build_vector_store(
    chunks: List[Document],
    output_dir: str = VECTORSTORE_PATH_STR,
    batch_size: int = 50,
) -> FAISS:
    """
    Chunk'ları Gemini Embeddings ile vektörleştirip FAISS veritabanına kaydeder.
    Kota aşımını önlemek için otomatik backoff ve pacing kullanır.
    """
    embeddings = GeminiEmbeddings(batch_size=batch_size, delay_between_batches=1.0)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[Ingestion] Vektör veritabanı oluşturuluyor ({len(chunks)} chunk)...")
    t0 = time.time()

    # FAISS veritabanını chunk'lardan oluştur
    db = FAISS.from_documents(chunks, embeddings)

    # Yerel olarak kaydet (Windows Türkçe karakter sorunlarına karşı güvenli path formatı)
    db.save_local(output_dir)
    print(f"[Ingestion] Vektör veritabanı başarıyla kaydedildi: {output_dir} ({time.time()-t0:.2f}s)")
    return db


def filter_high_value_financial_pages(docs: List[Document], max_pages: int = 90) -> List[Document]:
    """
    Finansal raporlarda kritik dipnotları, tabloları ve operasyonel verileri korur.
    Finansal Tablolar ve Dipnotlar PDF'lerinde hiçbir sayfa elenmez.
    """
    if not docs:
        return []

    # Eğer doküman "Finansal Tablolar ve Dipnotlar" ise TÜM SAYFALARI KORU
    doc_type = docs[0].metadata.get("doc_type", "")
    if "Finansal Tablo" in doc_type or "spk" in docs[0].metadata.get("file_name", "").lower():
        print(f"[Ingestion] Finansal Tablolar & Dipnotlar dokümanı tespit edildi: {len(docs)} sayfanın tümü korunuyor.")
        return docs

    if len(docs) <= max_pages:
        return docs

    keywords = [
        "özet finansal", "finansal göstergeler", "gelir tablosu", "bilanço",
        "nakit akış", "favök", "ebitda", "net kâr", "net kar", "temettü",
        "yönetim kurulu başkanı", "genel müdür", "faaliyet sonuçları",
        "kapasite kullanım", "satış gelirleri", "yatırımlar", "kâr dağıtım",
        "filo", "uçak", "yolcu", "rafineri", "üretim kapasitesi", "mağaza",
        "çalışan sayısı", "ihracat", "operasyonel", "bakiye sipariş",
        "finansal borç", "dönen varlık", "duran varlık", "özkaynak",
        "dipnot", "kar payı", "kredi"
    ]

    # İlk 15 sayfa (Yönetici özeti, finansal göstergeler ve genel bakış) daima dahil edilir
    selected_indices = set(range(min(15, len(docs))))

    for idx, d in enumerate(docs):
        txt = d.page_content.lower()
        if any(kw in txt for kw in keywords):
            selected_indices.add(idx)

    chosen_docs = [docs[i] for i in sorted(selected_indices)]
    print(f"[Ingestion] Akıllı Sayfa Filtresi: {len(docs)} sayfadan en kritik {len(chosen_docs)} sayfa seçildi.")
    return chosen_docs


def score_financial_page(doc: Document) -> float:
    """
    Bir KAP rapor sayfasının finansal analiz sinyal değerini deterministik olarak puanlar:
    - Temel Finansal Tablolar (Bilanço, Gelir, Nakit Akış): +10
    - FAVÖK, Özet Göstergeler, Borç/Özkaynak: +7
    - Yönetim Özeti, Sipariş/Backlog, İhracat, Kapasite, Yatırımlar: +5
    - ESG / Sürdürülebilirlik / İçindekiler / Kapak: -6
    """
    txt = (doc.page_content or "").replace("İ", "i").lower()
    sec = str(doc.metadata.get("section") or "").replace("İ", "i").lower()
    page_num = int(doc.metadata.get("page") or 999)
    score = 0.0

    # Temel finansal tablolar (+10)
    if any(k in sec for k in ("bilanço", "gelir tablosu", "nakit akış", "özkaynak")):
        score += 10.0
    if any(k in txt for k in ("finansal durum tablosu", "kâr veya zarar tablosu", "kar veya zarar tablosu", "nakit akış tablosu", "dönen varlıklar", "esas faaliyet kârı")):
        score += 8.0

    # Kritik finansal metrikler (+7)
    if any(k in txt for k in ("özet finansal", "finansal göstergeler", "favök", "ebitda", "net borç", "finansal borçlar", "ana ortaklığa ait özkaynaklar", "dönem net kârı")):
        score += 7.0

    # Operasyonel ve stratejik sürücüler (+5)
    if any(k in txt for k in ("yönetim kurulu başkanı", "genel müdür", "bakiye sipariş", "backlog", "ihracat", "kapasite kullanım", "yatırım harcamaları", "filo", "mağaza sayısı", "kâr payı dağıtım", "temettü")):
        score += 5.0

    # Sayısal tablo yoğunluğu bonusu (+3)
    if doc.metadata.get("has_table"):
        score += 3.0

    # İlk 5 sayfa (yönetici özeti) hafif bonus
    if page_num <= 5:
        score += 2.5

    # Düşük sinyalli ESG / kapak / içindekiler cezası (-6)
    if "sürdürülebilirlik" in sec or any(k in txt for k in ("karbon ayak izi", "sera gazı emisyon", "toplumsal cinsiyet", "içindekiler", "kurumsal sosyal sorumluluk", "atık yönetimi")):
        score -= 6.0

    # Çok kısa sayfaları cezalandır
    if len(txt) < 180:
        score -= 3.0

    return score


def score_and_select_financial_pages(docs: List[Document], max_pages: int = 20) -> List[Document]:
    """
    Sınıf dengesizliğini önlemek ve FAISS/RAM bütçesini korumak için her dokümandan
    en yüksek finansal sinyal puanına sahip en fazla `max_pages` sayfayı seçer.
    """
    if not docs or len(docs) <= max_pages:
        return docs

    scored: List[Tuple[float, int, Document]] = [
        (score_financial_page(d), idx, d) for idx, d in enumerate(docs)
    ]
    top_scored = sorted(scored, key=lambda x: (-x[0], x[1]))[:max_pages]
    # Okuma bütünlüğü için seçilen sayfaları orijinal sayfa sırasına geri diz
    selected = [d for _sc, _idx, d in sorted(top_scored, key=lambda x: x[1])]
    return selected


def write_index_metadata(
    output_dir: str,
    db: FAISS,
    embedding_model: str = EMBEDDING_MODEL,
    embedding_dim: int = EMBEDDING_DIM,
) -> Dict[str, Any]:
    """FAISS vektör uzayı uyumluluğunu garanti altına alan `index_meta.json` parmak izini yazar."""
    all_docs = list(db.docstore._dict.values()) if hasattr(db, "docstore") else []
    tickers = sorted({str(d.metadata.get("ticker", "")).upper() for d in all_docs if d.metadata.get("ticker")})
    meta = {
        "schema_version": "2.0",
        "embedding_model": embedding_model,
        "embedding_dim": int(embedding_dim),
        "total_chunks": len(all_docs),
        "tickers_count": len(tickers),
        "tickers": tickers,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = Path(output_dir) / "index_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _save_faiss_with_retry(db: FAISS, output_dir: str, retries: int = 3) -> None:
    """Windows dosya kilidi (Defender/Streamlit) durumunda güvenli yeniden denemeli FAISS kaydı."""
    os.makedirs(output_dir, exist_ok=True)
    for attempt in range(retries):
        try:
            db.save_local(output_dir)
            return
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
            else:
                raise


def upsert_company_chunks_in_vectorstore(
    chunks: List[Document],
    vectorstore_path_str: str = VECTORSTORE_PATH_STR,
    embeddings: Optional[Any] = None,
    sync_qdrant: bool = False,
) -> Dict[str, Any]:
    """
    Yeni bağlamsal chunk'ları mevcut FAISS veritabanına duplikasyonsuz (upsert) ekler:
    - Aynı `(ticker, year, period, doc_type)` veya `(ticker, disclosure_index)` eski parçaları siler,
    - Yeni chunk'ları vektörleştirip kaydeder ve `index_meta.json` parmak izini günceller,
    - Opsiyonel olarak Qdrant Cloud ile senkronize eder.
    """
    if not chunks:
        return {"added": 0, "deleted": 0, "total": 0}

    emb = embeddings or GeminiEmbeddings()
    idx_file = os.path.join(vectorstore_path_str, "index.faiss")

    target_slots = {
        (
            str(c.metadata.get("ticker") or "").upper(),
            int(c.metadata.get("year") or 0),
            str(c.metadata.get("period") or "12A"),
            str(c.metadata.get("doc_type") or ""),
        )
        for c in chunks
    }
    target_discs = {
        (str(c.metadata.get("ticker") or "").upper(), int(c.metadata.get("disclosure_index") or 0))
        for c in chunks
        if int(c.metadata.get("disclosure_index") or 0) > 0
    }

    deleted_count = 0
    if os.path.exists(idx_file):
        db = FAISS.load_local(vectorstore_path_str, emb, allow_dangerous_deserialization=True)
        # Eski eşleşen chunk ID'lerini tespit edip sil (duplikasyon koruması)
        ids_to_delete = []
        for doc_id, existing_doc in list(db.docstore._dict.items()):
            em = existing_doc.metadata or {}
            e_ticker = str(em.get("ticker") or "").upper()
            e_slot = (e_ticker, int(em.get("year") or 0), str(em.get("period") or "12A"), str(em.get("doc_type") or ""))
            e_disc = (e_ticker, int(em.get("disclosure_index") or 0))
            if e_slot in target_slots or (e_disc[1] > 0 and e_disc in target_discs):
                ids_to_delete.append(doc_id)
        if ids_to_delete:
            try:
                db.delete(ids_to_delete)
                deleted_count = len(ids_to_delete)
            except Exception:
                pass
        db.add_documents(chunks)
    else:
        db = FAISS.from_documents(chunks, emb)

    _save_faiss_with_retry(db, vectorstore_path_str)
    meta = write_index_metadata(
        vectorstore_path_str,
        db,
        embedding_model=getattr(emb, "model", EMBEDDING_MODEL),
        embedding_dim=getattr(emb, "dimension", EMBEDDING_DIM),
    )

    if sync_qdrant:
        try:
            from src.ai.rag.qdrant_store import QdrantFinancialVectorStore, is_qdrant_configured
            if is_qdrant_configured():
                q_store = QdrantFinancialVectorStore()
                vecs = emb.embed_documents([c.page_content for c in chunks])
                q_store.upsert_documents(chunks, vecs)
        except Exception as q_exc:
            print(f"[Ingestion] Qdrant senkronizasyon uyarısı: {q_exc}")

    return {"added": len(chunks), "deleted": deleted_count, "total": meta["total_chunks"]}


def add_single_pdf_to_vectorstore(
    pdf_path: Path,
    vectorstore_path_str: str = VECTORSTORE_PATH_STR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    smart_filter: bool = False,
) -> bool:
    """
    Yeni indirilen tek bir PDF raporunu mevcut FAISS veritabanına artırımlı (incremental) ekler.
    BIST 100 şirketlerinin raporlarını sisteme dinamik olarak dahil etmeyi sağlar.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        print(f"[Ingestion] Hata: Dosya bulunamadı -> {pdf_path}")
        return False

    print(f"[Ingestion] Yeni rapor ekleniyor: {pdf_path.name}")
    docs = parse_pdf_file(pdf_path)
    if not docs:
        print("[Ingestion] Dokümandan metin çıkarılamadı.")
        return False

    if smart_filter and len(docs) > 25:
        docs = score_and_select_financial_pages(docs, max_pages=22)

    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_context_header=True)

    try:
        res = upsert_company_chunks_in_vectorstore(chunks, vectorstore_path_str=vectorstore_path_str)
        print(f"[Ingestion] {pdf_path.name} başarıyla indekslendi ({res['added']} bağlamsal chunk, toplam: {res['total']}).")
        return True
    except Exception as e:
        print(f"[Ingestion] Vektör veritabanına eklenirken hata: {e}")
        return False


if __name__ == "__main__":
    pdf_files = get_all_pdf_files()
    if not pdf_files:
        print("Data klasöründe PDF dosyası bulunamadı!")
        sys.exit(1)

    docs = load_and_parse_all_pdfs(pdf_files)
    chunks = chunk_documents(docs)
    build_vector_store(chunks)
