"""BIST 100 %100 Tam-Metin Arşivi — External-Content SQLite FTS5 Motoru.

Bu modül:
1. 500-650+ resmi KAP PDF'inin TÜM sayfalarını çift metin kopyası olmadan
   (External-Content FTS5: `content='kap_pages', content_rowid='id'`) saklar.
2. Türkçe ek ve sözdizimi sorunlarını (`F/K`, `borç/özkaynak`, `borçlanması` vs `borçları`)
   güvenli sorgu temizleyici + finansal kök/önek genişleticiyle çözer.
3. Sıkı şirket/ticker izolasyonuyla <10 ms BM25 tam-metin araması yapar ve
   `kap_url`, `fiscal_year`, `period`, `monetary_unit`, `accounting_standard`
   bilgileriyle LangChain `Document` nesneleri döndürür.
4. Boyut kapısı için `.db.gz` sıkıştırma ve soğuk-açılış otomatik açma/indirme destekler.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import re
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

from src.core.config import DATA_DIR, TICKER_TO_COMPANY, get_ticker_for_company

logger = logging.getLogger(__name__)

DEFAULT_FTS_DB_PATH = DATA_DIR / "kap_fulltext_fts.db"
DEFAULT_FTS_GZ_PATH = DATA_DIR / "kap_fulltext_fts.db.gz"
DEFAULT_FTS_VERSION_PATH = DATA_DIR / "kap_fulltext_fts.version"
EXPECTED_FTS_RELEASE_VERSION = "v-kap-fts-2026"
DEFAULT_FTS_RELEASE_URL = (
    "https://github.com/themuhammedguler/Financial-Analyst-ChatBot-Project/"
    "releases/download/v-kap-fts-2026/kap_fulltext_fts.db.gz"
)
_FTS_BOOTSTRAP_LOCK = threading.Lock()

# Türkçe genel dolgu sözcükleri (FTS5 aramasında 0 sonuç tuzağını önler)
_TR_STOPWORDS = {
    "hisse", "hissesi", "hisseleri", "hakkinda", "yorum", "yap", "analiz",
    "incele", "degerlendir", "nasil", "nedir", "icin", "ile", "bir", "veya",
    "olan", "gore", "bana", "ver", "sirket", "sirketi", "sirketin", "durumu",
    "ne", "kadar", "bu", "su", "ve", "de", "da", "mi", "mu", "olarak", "uzere",
    "raporu", "rapor", "yil", "yili", "yilda", "donem", "son", "genel", "ozet",
    "detay", "detayli", "bilgi", "acikla", "anlat",
}

# Türkçe finansal terim -> kök/önek eşlemeleri (agglutinative morphology desteği)
_FINANCIAL_STEM_MAP = {
    "kar": "kar",
    "karliligi": "karli",
    "karlilik": "karli",
    "hasilat": "hasilat",
    "satis": "satis",
    "satislari": "satis",
    "gelir": "gelir",
    "gelirleri": "gelir",
    "borc": "borc",
    "borclari": "borc",
    "borclanma": "borc",
    "borclanmasi": "borc",
    "yukumluluk": "yukuml",
    "yukumlulukler": "yukuml",
    "ozkaynak": "ozkaynak",
    "ozkaynaklar": "ozkaynak",
    "ozsermaye": "ozsermay",
    "nakit": "nakit",
    "favok": "favok",
    "ebitda": "ebitda",
    "temettu": "temettu",
    "siparis": "siparis",
    "siparisleri": "siparis",
    "bakiye": "bakiye",
    "ihracat": "ihracat",
    "yatirim": "yatirim",
    "yatirimlar": "yatirim",
    "alacak": "alacak",
    "alacaklar": "alacak",
    "stok": "stok",
    "stoklar": "stok",
    "kredi": "kredi",
    "krediler": "kredi",
    "mevduat": "mevduat",
    "bilanco": "bilanco",
    "dipnot": "dipnot",
    "filo": "filo",
    "ucak": "ucak",
    "yolcu": "yolcu",
    "kapasite": "kapasit",
    "uretim": "uretim",
    "magaza": "magaza",
    "calisan": "calisan",
    "personel": "personel",
    "doviz": "doviz",
    "enflasyon": "enflasyon",
    "finansman": "finansman",
    "maliyet": "maliyet",
    "maliyetler": "maliyet",
}

_DEFAULT_FALLBACK_FTS_QUERY = '"hasilat"* OR "favok"* OR "ozkaynak"* OR "finansal"* OR "donem"*'


def _fold_tr_ascii(text: str) -> str:
    """Türkçe karakterleri ASCII'ye indirger (FTS5 unicode61 remove_diacritics ile tam uyum)."""
    table = str.maketrans({
        "İ": "i", "I": "i", "ı": "i",
        "Ğ": "g", "ğ": "g",
        "Ü": "u", "ü": "u",
        "Ş": "s", "ş": "s",
        "Ö": "o", "ö": "o",
        "Ç": "c", "ç": "c",
        "â": "a", "Â": "a", "î": "i", "û": "u",
    })
    return (text or "").translate(table).lower()


def build_turkish_fts_query(raw_query: str, exclude_tokens: Optional[set[str]] = None) -> str:
    """
    Ham kullanıcı sorgusunu SQLite FTS5 `MATCH` için %100 sözdizimi-güvenli,
    Türkçe ek-toleranslı (`OR` + önek jokerli) bir sorguya dönüştürür.
    Asla `sqlite3.OperationalError` üretmez.
    """
    folded = _fold_tr_ascii(raw_query)
    # Tüm FTS operatörlerini ve noktalama işaretlerini boşluğa çevir
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    ex = exclude_tokens or set()

    terms: List[str] = []
    seen = set()
    for tok in raw_tokens:
        if len(tok) < 2:
            continue
        if tok in _TR_STOPWORDS or tok in ex:
            continue
        # Yılları (2020-2026) tek başına tam-metin kelimesi olarak değil SQL WHERE ile filtreleriz
        if re.match(r"^202[0-6]$", tok):
            continue
        # Finansal kök sözlüğü varsa doğrudan kullan, yoksa uzun kelimelerde güvenli önek kes
        if tok in _FINANCIAL_STEM_MAP:
            stem = _FINANCIAL_STEM_MAP[tok]
        elif tok.isdigit():
            stem = tok
        elif len(tok) >= 7:
            stem = tok[: max(5, len(tok) - 2)]
        else:
            stem = tok

        if stem not in seen:
            seen.add(stem)
            if stem.isdigit():
                terms.append(f'"{stem}"')
            else:
                terms.append(f'"{stem}"*')
        if len(terms) >= 8:
            break

    if not terms:
        return _DEFAULT_FALLBACK_FTS_QUERY
    return " OR ".join(terms)


def ensure_fts_db_ready(db_path: Path = DEFAULT_FTS_DB_PATH) -> Path:
    """
    `kap_fulltext_fts.db` yerelde yoksa veya eski sürümse (Streamlit Cloud soğuk açılış / güncelleme):
    1. Mevcut yerel DB güncel sürümse (veya >= 100 MB tam arşivse) anında döner (0 ms),
    2. Yanındaki `.db.gz` arşivinden otomatik açar,
    3. Aksi halde `KAP_FTS_RELEASE_URL` (varsayılan: GitHub Releases `v-kap-fts-2026` CDN)
       üzerinden atomik indirip açarak Git reposunu 0 MB binary şişkinlikte tutar.
    """
    db_path = Path(db_path)
    is_default = db_path.resolve() == DEFAULT_FTS_DB_PATH.resolve()
    version_file = db_path.with_suffix(".version")

    def _is_up_to_date() -> bool:
        if not (db_path.exists() and db_path.stat().st_size > 4096):
            return False
        if not is_default:
            return True
        if version_file.exists() and version_file.read_text(encoding="utf-8").strip() == EXPECTED_FTS_RELEASE_VERSION:
            return True
        # Yerelde yeni üretilmiş tam 565-PDF arşivi (>100 MB) varsa sürüm damgasını yaz ve devam et
        if db_path.stat().st_size >= 100 * 1024 * 1024:
            try:
                version_file.write_text(EXPECTED_FTS_RELEASE_VERSION, encoding="utf-8")
            except Exception:
                pass
            return True
        return False

    if _is_up_to_date():
        return db_path

    with _FTS_BOOTSTRAP_LOCK:
        if _is_up_to_date():
            return db_path

        gz_path = db_path.with_suffix(db_path.suffix + ".gz")
        if gz_path.exists() and gz_path.stat().st_size >= 40 * 1024 * 1024:
            try:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = db_path.with_suffix(".db.part")
                with gzip.open(gz_path, "rb") as f_in, open(tmp_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
                os.replace(tmp_path, db_path)
                version_file.write_text(EXPECTED_FTS_RELEASE_VERSION, encoding="utf-8")
                logger.info(f"[FTSStore] Yerel sıkıştırılmış FTS5 arşivi açıldı: {db_path.name}")
                return db_path
            except Exception as exc:
                logger.warning(f"[FTSStore] .db.gz açma hatası: {exc}")

        if is_default:
            release_url = os.getenv("KAP_FTS_RELEASE_URL", DEFAULT_FTS_RELEASE_URL).strip()
            if release_url:
                try:
                    import requests
                    db_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_gz = db_path.with_suffix(".db.gz.part")
                    tmp_db = db_path.with_suffix(".db.part")
                    resp = requests.get(release_url, stream=True, timeout=90, allow_redirects=True)
                    if resp.status_code == 200:
                        with open(tmp_gz, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=256 * 1024):
                                if chunk:
                                    f.write(chunk)
                        if release_url.endswith(".gz"):
                            with gzip.open(tmp_gz, "rb") as f_in, open(tmp_db, "wb") as f_out:
                                shutil.copyfileobj(f_in, f_out)
                            tmp_gz.unlink(missing_ok=True)
                            os.replace(tmp_db, db_path)
                        else:
                            os.replace(tmp_gz, db_path)
                        version_file.write_text(EXPECTED_FTS_RELEASE_VERSION, encoding="utf-8")
                        logger.info(f"[FTSStore] GitHub Releases FTS5 arşivi ({EXPECTED_FTS_RELEASE_VERSION}) indirildi.")
                except Exception as exc:
                    logger.warning(f"[FTSStore] Uzak FTS5 indirme hatası: {exc}")

    return db_path


class KAPFullTextStore:
    """External-Content SQLite FTS5 tabanlı %100 sayfa kapsamlı KAP tam-metin arşivi."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_FTS_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, readonly: bool = False) -> sqlite3.Connection:
        if readonly and self.db_path.exists():
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=15.0)
        else:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        conn = self._connect(readonly=False)
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kap_pages (
                    id INTEGER PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    company TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    period TEXT NOT NULL DEFAULT '12A',
                    doc_type TEXT NOT NULL,
                    disclosure_index INTEGER NOT NULL DEFAULT 0,
                    accounting_standard TEXT NOT NULL DEFAULT 'TMS29',
                    monetary_unit TEXT NOT NULL DEFAULT '',
                    file_name TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    section TEXT NOT NULL DEFAULT 'Genel Metin',
                    kap_url TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_kap_pages_ticker_year
                    ON kap_pages(ticker, year, doc_type);
                CREATE INDEX IF NOT EXISTS idx_kap_pages_disc
                    ON kap_pages(ticker, disclosure_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS kap_pages_fts USING fts5(
                    content,
                    section,
                    content='kap_pages',
                    content_rowid='id',
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS kap_pages_ai AFTER INSERT ON kap_pages BEGIN
                    INSERT INTO kap_pages_fts(rowid, content, section)
                    VALUES (new.id, new.content, new.section);
                END;

                CREATE TRIGGER IF NOT EXISTS kap_pages_ad AFTER DELETE ON kap_pages BEGIN
                    INSERT INTO kap_pages_fts(kap_pages_fts, rowid, content, section)
                    VALUES ('delete', old.id, old.content, old.section);
                END;
                """
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_document_pages(
        self,
        docs: List[Document],
        ticker: str,
        company: str,
        year: int,
        period: str = "12A",
        doc_type: str = "Finansal Rapor",
        disclosure_index: int = 0,
        accounting_standard: str = "TMS29",
        kap_url: str = "",
    ) -> int:
        """
        Bir KAP PDF'inin tüm sayfalarını atomik olarak yazar.
        Aynı `(ticker, year, period, doc_type)` veya `(ticker, disclosure_index)` varsa
        eski satırları temizleyerek duplikasyonu sıfırlar.
        """
        if not docs:
            return 0
        sym = ticker.upper().strip()
        conn = self._connect(readonly=False)
        inserted = 0
        try:
            if disclosure_index > 0:
                conn.execute(
                    "DELETE FROM kap_pages WHERE ticker = ? AND (disclosure_index = ? OR (year = ? AND period = ? AND doc_type = ?))",
                    (sym, int(disclosure_index), int(year), period, doc_type),
                )
            else:
                conn.execute(
                    "DELETE FROM kap_pages WHERE ticker = ? AND year = ? AND period = ? AND doc_type = ?",
                    (sym, int(year), period, doc_type),
                )

            rows = []
            for d in docs:
                txt = (d.page_content or "").strip()
                if len(txt) < 30:
                    continue
                meta = d.metadata or {}
                rows.append((
                    sym,
                    company or meta.get("company", sym),
                    int(year),
                    period or meta.get("period", "12A"),
                    doc_type or meta.get("doc_type", "Finansal Rapor"),
                    int(disclosure_index or meta.get("disclosure_index") or 0),
                    accounting_standard or meta.get("accounting_standard", "TMS29"),
                    str(meta.get("monetary_unit") or ""),
                    str(meta.get("file_name") or ""),
                    int(meta.get("page") or 1),
                    str(meta.get("section") or "Genel Metin"),
                    kap_url or str(meta.get("kap_url") or ""),
                    txt,
                    hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:16],
                ))

            conn.executemany(
                """
                INSERT INTO kap_pages (
                    ticker, company, year, period, doc_type, disclosure_index,
                    accounting_standard, monetary_unit, file_name, page, section,
                    kap_url, content, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            inserted = len(rows)
            conn.commit()
        finally:
            conn.close()
        return inserted

    def optimize_and_vacuum(self) -> float:
        """FTS5 indeksini birleştirip (optimize) veritabanını sıkıştırır (VACUUM); MB boyutunu döner."""
        conn = self._connect(readonly=False)
        try:
            conn.execute("INSERT INTO kap_pages_fts(kap_pages_fts) VALUES('optimize');")
            conn.commit()
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            conn.execute("VACUUM;")
        finally:
            conn.close()
        return round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0

    def export_compressed_gz(self, gz_path: Optional[Path] = None) -> Tuple[Path, float]:
        """FTS5 veritabanını `.db.gz` olarak sıkıştırır (GitHub Releases / soğuk açılış dağıtımı)."""
        self.optimize_and_vacuum()
        target = Path(gz_path) if gz_path else self.db_path.with_suffix(self.db_path.suffix + ".gz")
        tmp_gz = target.with_suffix(target.suffix + ".part")
        with open(self.db_path, "rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.replace(tmp_gz, target)
        size_mb = round(target.stat().st_size / (1024 * 1024), 2)
        return target, size_mb

    def search_pages(
        self,
        query: str,
        ticker: Optional[str] = None,
        company: Optional[str] = None,
        year: Optional[int] = None,
        top_k: int = 6,
    ) -> List[Document]:
        """
        External-Content FTS5 BM25 araması yapar.
        - Sıkı ticker/şirket izolasyonu uygular.
        - Yıl belirtilmemişse en güncel mali yıl ve 12A yıllık raporlara hafif öncelik verir.
        """
        if not self.db_path.exists():
            return []

        eff_ticker = (ticker or "").upper().replace(".IS", "").strip()
        if not eff_ticker and company and company != "Tümü":
            cand_t = get_ticker_for_company(company)
            if cand_t and cand_t != "BIST":
                eff_ticker = cand_t

        exclude = set()
        if eff_ticker:
            exclude.add(eff_ticker.lower())
            comp_full = TICKER_TO_COMPANY.get(eff_ticker, "")
            exclude.update(re.findall(r"[a-z0-9]+", _fold_tr_ascii(comp_full)))

        fts_q = build_turkish_fts_query(query, exclude_tokens=exclude)

        where_clauses = ["kap_pages_fts MATCH ?"]
        params: List[Any] = [fts_q]

        if eff_ticker:
            where_clauses.append("p.ticker = ?")
            params.append(eff_ticker)
        if year is not None:
            where_clauses.append("p.year = ?")
            params.append(int(year))

        # SQLite FTS5 bm25() negatif döner (daha küçük = daha iyi eşleşme);
        # yıl filtresi verilmediyse güncel mali yılları (2026/2025) öne alan ağırlıklı sıralama uygula
        recency_expr = (
            "bm25(kap_pages_fts)"
            if year is not None
            else "(bm25(kap_pages_fts) * CASE WHEN p.year >= 2026 THEN 1.45 WHEN p.year = 2025 THEN 1.20 ELSE 0.85 END)"
        )
        sql = f"""
            SELECT p.*, {recency_expr} AS rank_score
            FROM kap_pages_fts
            JOIN kap_pages p ON p.id = kap_pages_fts.rowid
            WHERE {' AND '.join(where_clauses)}
            ORDER BY rank_score ASC, p.year DESC, (CASE WHEN p.period = '12A' THEN 1 ELSE 0 END) DESC
            LIMIT ?
        """
        params.append(max(int(top_k) * 2, 12))

        docs: List[Document] = []
        try:
            conn = self._connect(readonly=True)
            try:
                rows = conn.execute(sql, params).fetchall()
                # Eğer spesifik yıl filtresi boş döndüyse aynı şirketin diğer yıllarına bak
                if not rows and year is not None and eff_ticker:
                    sql_fb = """
                        SELECT p.*, bm25(kap_pages_fts) AS rank_score
                        FROM kap_pages_fts
                        JOIN kap_pages p ON p.id = kap_pages_fts.rowid
                        WHERE kap_pages_fts MATCH ? AND p.ticker = ?
                        ORDER BY rank_score ASC, p.year DESC
                        LIMIT ?
                    """
                    rows = conn.execute(sql_fb, (fts_q, eff_ticker, max(int(top_k) * 2, 12))).fetchall()
            finally:
                conn.close()

            for r in rows[:top_k]:
                unit_tag = f" | Birim: {r['monetary_unit']}" if r["monetary_unit"] else ""
                header = (
                    f"[{r['company']} ({r['ticker']}) | {r['year']}-{r['period']} {r['doc_type']}"
                    f" | Standart: {r['accounting_standard']}{unit_tag} | Bölüm: {r['section']} | Sayfa: {r['page']}]\n"
                )
                docs.append(
                    Document(
                        page_content=header + r["content"],
                        metadata={
                            "company": r["company"],
                            "ticker": r["ticker"],
                            "year": int(r["year"]),
                            "period": r["period"],
                            "doc_type": r["doc_type"],
                            "disclosure_index": int(r["disclosure_index"]),
                            "accounting_standard": r["accounting_standard"],
                            "monetary_unit": r["monetary_unit"],
                            "file_name": r["file_name"],
                            "page": int(r["page"]),
                            "section": r["section"],
                            "kap_url": r["kap_url"],
                            "retrieval_source": "sqlite_fts5",
                        },
                    )
                )
        except Exception as exc:
            logger.debug(f"[FTSStore] Arama hatası ({eff_ticker}): {exc}")

        return docs

    def get_stats(self) -> Dict[str, Any]:
        """Veritabanı kapsam ve boyut istatistiklerini döner."""
        if not self.db_path.exists():
            return {"exists": False, "tickers": 0, "documents": 0, "pages": 0, "size_mb": 0.0}
        conn = self._connect(readonly=True)
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(DISTINCT ticker) AS tickers,
                    COUNT(DISTINCT ticker || ':' || disclosure_index || ':' || file_name) AS documents,
                    COUNT(*) AS pages
                FROM kap_pages
                """
            ).fetchone()
            ticker_list = [r[0] for r in conn.execute("SELECT DISTINCT ticker FROM kap_pages ORDER BY ticker").fetchall()]
        finally:
            conn.close()
        return {
            "exists": True,
            "tickers": int(row["tickers"]),
            "documents": int(row["documents"]),
            "pages": int(row["pages"]),
            "size_mb": round(self.db_path.stat().st_size / (1024 * 1024), 2),
            "ticker_list": ticker_list,
        }


def search_fts_pages(
    query: str,
    ticker: Optional[str] = None,
    company: Optional[str] = None,
    year: Optional[int] = None,
    top_k: int = 6,
    db_path: Optional[Path] = None,
) -> List[Document]:
    """Modül seviyesi kolaylık sarmalayıcısı (soğuk açılışta gerekirse .db.gz'yi açar)."""
    resolved_path = ensure_fts_db_ready(db_path or DEFAULT_FTS_DB_PATH)
    if not resolved_path.exists():
        return []
    store = KAPFullTextStore(resolved_path)
    return store.search_pages(query=query, ticker=ticker, company=company, year=year, top_k=top_k)
