"""KAP PDF Raporları ve Finansal Tablolar Gelişmiş Ayrıştırıcı (Parser).

Bu modül:
1. pypdfium2 ile PDF sayfalarını yüksek hızda ve UTF-8 karakter doğruluğuyla çıkarır,
2. Finansal tabloların (Bilanço, Gelir Tablosu, Nakit Akış) ve Dipnotların yapısını korur,
3. Her sayfanın finansal bölümünü (section), içerdiği anahtar terimleri ve tablo varlığını tespit eder,
4. Vektör veritabanı için bağlamsal metadata (Contextual Metadata) üretir.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
import pypdfium2 as pdfium
from langchain_core.documents import Document

from src.core.config import TICKER_TO_COMPANY, COMPANIES

_PDFIUM_PARSE_LOCK = threading.Lock()


def detect_monetary_unit(text: str) -> str:
    """
    Sayfa başlığından veya finansal tablo açıklamasından parasal birimi tespit eder.
    Chunk'lar bölündüğünde birim kaybını (Bin TL vs Milyon USD) engellemek için her chunk'a yapıştırılır.
    """
    sample = (text or "")[:1200].replace("İ", "i").lower()
    if any(k in sample for k in ("milyon abd dolar", "milyon usd", "usd milyon", "milyon dolar")):
        return "Milyon USD"
    if any(k in sample for k in ("bin abd dolar", "bin usd")):
        return "Bin USD"
    if any(k in sample for k in ("milyon avro", "milyon eur", "milyon euro")):
        return "Milyon EUR"
    if any(k in sample for k in ("milyon tl", "milyon türk lirası", "milyon turk lirasi")):
        return "Milyon TL"
    if any(k in sample for k in ("bin tl", "bin türk lirası", "bin turk lirasi", "('000 tl)", "(bin tl)")):
        return "Bin TL"
    if any(k in sample for k in ("türk lirası", "turk lirasi", "(tl)")):
        return "TL"
    return ""


def check_pdf_text_quality(docs: List[Document], total_pages: Optional[int] = None) -> Dict[str, Any]:
    """
    Ayrıştırılan PDF sayfalarının metin ve Türkçe CID font kalitesini denetler:
    - Ortalama karakter/sayfa < 80 -> `scanned_ocr_needed`
    - Bozuk Unicode/CID (`\ufffd`, özel alan) oranı > %2 -> `cid_garbled`
    """
    if not docs:
        return {"ok": False, "status": "empty_or_scanned", "avg_chars": 0.0, "garble_ratio": 1.0}

    denom = max(int(total_pages or len(docs)), 1)
    full_text = "\n".join(d.page_content for d in docs)
    total_chars = len(full_text)
    avg_chars = total_chars / denom

    if avg_chars < 80.0:
        return {
            "ok": False,
            "status": "scanned_ocr_needed",
            "avg_chars": round(avg_chars, 1),
            "garble_ratio": 0.0,
        }

    # Bozuk CID/replacement karakterleri ve özel kullanım alanı (PUA) karakterlerini say
    bad_chars = sum(1 for ch in full_text if ch == "\ufffd" or (0xE000 <= ord(ch) <= 0xF8FF))
    garble_ratio = bad_chars / max(total_chars, 1)

    if garble_ratio > 0.02:
        return {
            "ok": False,
            "status": "cid_garbled",
            "avg_chars": round(avg_chars, 1),
            "garble_ratio": round(garble_ratio, 4),
        }

    return {
        "ok": True,
        "status": "ok",
        "avg_chars": round(avg_chars, 1),
        "garble_ratio": round(garble_ratio, 4),
    }


def infer_metadata_from_path(file_path: Path) -> Dict[str, Any]:
    """
    Dosya yolu ve adından şirket adı, mali yıl, dönem, borsa kodu, KAP bildirim ID
    ve doküman türünü çıkarır.
    Standart şema: `{TICKER}_{YEAR}_{PERIOD}_{DOC_TYPE}_{DISCLOSURE_ID}.pdf`
    """
    from src.data_providers.kap_downloader import get_accounting_standard

    path_str = str(file_path).replace("İ", "i").lower()
    name_str = file_path.name.replace("İ", "i").lower()

    # 1. Yıl, Dönem (12A/9A/6A/3A) ve Bildirim ID Çıkarımı
    year_match = re.search(r"(202[0-6])", name_str) or re.search(r"(202[0-6])", path_str)
    year = int(year_match.group(1)) if year_match else 2025

    period_match = re.search(r"_(12a|9a|6a|3a)_", name_str)
    period = period_match.group(1).upper() if period_match else "12A"

    disc_match = re.search(r"_(\d{6,8})\.pdf$", name_str)
    disclosure_index = int(disc_match.group(1)) if disc_match else 0
    kap_url = f"https://www.kap.org.tr/tr/Bildirim/{disclosure_index}" if disclosure_index > 0 else ""

    # 2. Şirket ve Ticker Çıkarımı
    company = "Bilinmeyen"
    ticker = "BIST"

    # Önce dosya adının başındaki kesin ticker kalıbı (ör. ASELS_2025_...)
    prefix_match = re.match(r"^([a-z0-9]{4,5})_", name_str)
    if prefix_match and prefix_match.group(1).upper() in TICKER_TO_COMPANY:
        ticker = prefix_match.group(1).upper()
        company = TICKER_TO_COMPANY[ticker]

    if company == "Bilinmeyen":
        for t_sym, full_name in TICKER_TO_COMPANY.items():
            if re.search(rf"\b{re.escape(t_sym.lower())}\b", name_str) or t_sym.lower() in name_str:
                company = full_name
                ticker = t_sym
                break

    if company == "Bilinmeyen":
        for comp_name, aliases in COMPANIES.items():
            if any(alias.replace("İ", "i").lower() in name_str for alias in aliases):
                company = comp_name
                for t_sym, full_name in TICKER_TO_COMPANY.items():
                    if full_name == comp_name:
                        ticker = t_sym
                        break
                break

    if company == "Bilinmeyen":
        if "akbank" in name_str or "akb" in name_str:
            company, ticker = "Akbank", "AKBNK"
        elif "thy" in name_str or "hava yolları" in name_str or "hava yollari" in name_str:
            company, ticker = "Türk Hava Yolları", "THYAO"
        elif "tupras" in name_str or "tüpraş" in name_str:
            company, ticker = "Tüpraş", "TUPRS"
        elif "eregli" in name_str or "erdemir" in name_str:
            company, ticker = "Ereğli Demir Çelik", "EREGL"

    # 3. Doküman Türü Çıkarımı
    if "faaliyet" in name_str or "frat" in name_str or "entegre" in name_str:
        doc_type = "Faaliyet Raporu"
    elif "finansal" in name_str or "tablo" in name_str or "spk" in name_str or "aralık" in name_str:
        doc_type = "Finansal Tablolar ve Dipnotlar"
    else:
        doc_type = "Finansal Rapor"

    return {
        "company": company,
        "ticker": ticker,
        "year": year,
        "period": period,
        "doc_type": doc_type,
        "disclosure_index": disclosure_index,
        "accounting_standard": get_accounting_standard(ticker, year),
        "kap_url": kap_url,
        "file_name": file_path.name,
        "source": str(file_path),
    }


def detect_financial_section(text: str) -> str:
    """
    Sayfa metnindeki başlıklardan finansal bölümü tespit eder:
    Bilanço, Gelir Tablosu, Nakit Akış, Finansal Dipnotlar, Yönetim Raporu vb.
    """
    t_lower = text.lower()
    
    # 1. Bilanço / Finansal Durum
    if any(k in t_lower for k in ["finansal durum tablosu", "konsolide bilanço", "varlıklar", "dönen varlıklar", "duran varlıklar", "kısa vadeli yükümlülükler"]):
        if "dipnot" not in t_lower[:120]:
            return "Bilanço (Finansal Durum Tablosu)"

    # 2. Gelir Tablosu / Kâr-Zarar
    if any(k in t_lower for k in ["kâr veya zarar tablosu", "gelir tablosu", "kapsamlı gelir tablosu", "esas faaliyet kârı", "dönem kârı (zararı)"]):
        if "dipnot" not in t_lower[:120]:
            return "Gelir Tablosu (Kâr/Zarar)"

    # 3. Nakit Akış Tablosu
    if any(k in t_lower for k in ["nakit akış tablosu", "nakit akışları", "işletme faaliyetlerinden nakit"]):
        return "Nakit Akış Tablosu"

    # 4. Özkaynak Değişim Tablosu
    if any(k in t_lower for k in ["özkaynak değişim tablosu", "özkaynaklar"]):
        if "tablo" in t_lower:
            return "Özkaynak Değişim Tablosu"

    # 5. Finansal Dipnotlar
    dipnot_match = re.search(r"(?:dipnot|not)\s*([0-9]{1,2})", t_lower)
    if dipnot_match or "dipnotlar" in t_lower or "finansal tablolara ilişkin notlar" in t_lower:
        note_num = dipnot_match.group(1) if dipnot_match else ""
        return f"Finansal Dipnotlar (Not {note_num})" if note_num else "Finansal Dipnotlar"

    # 6. Yönetim & Operasyonel Raporlama
    if any(k in t_lower for k in ["yönetim kurulu başkanı", "genel müdür mesajı", "stratejik hedefler", "operasyonel görünüm", "filo gelişimi", "rafineri marjı"]):
        return "Yönetim & Operasyonel Rapor"

    # 7. Sürdürülebilirlik & ESG
    if any(k in t_lower for k in ["sürdürülebilirlik", "emisyon", "karbon ayak izi", "çevresel"]):
        return "Sürdürülebilirlik & ESG"

    return "Finansal Genel Metin"


def extract_key_financial_terms(text: str) -> List[str]:
    """Sayfada geçen kritik finansal terimleri ve rasyoları etiketler."""
    t_lower = text.lower()
    terms = []
    
    watchlist = {
        "Net Kâr": ["net kâr", "net kar", "dönem net kârı", "dönem net karı"],
        "FAVÖK/EBITDA": ["favök", "ebitda", "faaliyet kârı"],
        "Hasılat/Satış": ["hasılat", "satış gelirleri", "net satışlar", "gelirler"],
        "Özkaynak": ["özkaynak", "özsermaye", "ödenmiş sermaye"],
        "Borç/Kaldıraç": ["finansal borç", "net borç", "kısa vadeli borç", "kredi borcu"],
        "Temettü": ["temettü", "kâr payı", "kar payı"],
        "Operasyonel": ["filo", "yolcu doluluk", "rafineri marjı", "kapasite kullanım", "üretim tonajı"],
        "Yatırımlar": ["maddi duran varlık", "yatırım harcaması", "capex", "bağlı ortaklık"],
    }
    
    for label, keywords in watchlist.items():
        if any(kw in t_lower for kw in keywords):
            terms.append(label)
            
    return terms


def clean_text_preserving_tables(text: str) -> str:
    """
    Finansal tabloların sütun yapısını ve satır bütünlüğünü bozmadan metni temizler.
    Sayısal değerlerin ve para birimlerinin birbirine yapışmasını engeller.
    """
    if not text:
        return ""
    # Sıfır genişlikli boşlukları ve kontrol karakterlerini kaldır
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    
    # Çoklu satır başlarını makul seviyeye indir (max 2 yeni satır)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    
    # Satır sonlarındaki gereksiz boşlukları temizle
    lines = [re.sub(r"[ \t]+", " ", line.strip()) for line in text.split("\n")]
    
    # Boş satırları filtrele ama paragraf yapısını koru
    cleaned_lines = []
    prev_empty = False
    for line in lines:
        if not line:
            if not prev_empty:
                cleaned_lines.append("")
                prev_empty = True
        else:
            cleaned_lines.append(line)
            prev_empty = False
            
    return "\n".join(cleaned_lines).strip()


def parse_pdf_file(file_path: Path) -> List[Document]:
    """
    Tek bir PDF dosyasını pypdfium2 ile sayfa sayfa okur.
    Her sayfa için zengin finansal metadata ve bölüm tespiti üretir.
    """
    metadata_base = infer_metadata_from_path(file_path)
    documents = []

    try:
        with _PDFIUM_PARSE_LOCK:
            doc = pdfium.PdfDocument(str(file_path))
            num_pages = len(doc)
            last_known_unit = ""

            try:
                for page_idx in range(num_pages):
                    page = doc[page_idx]
                    text_page = page.get_textpage()
                    raw_text = (
                        text_page.get_text_bounded()
                        if hasattr(text_page, "get_text_bounded")
                        else text_page.get_text_range()
                    )
                    cleaned = clean_text_preserving_tables(raw_text)

                    # Anlamsız derecede kısa (boş sayfa, sadece logo/reklam kapağı vb.) metinleri atla
                    if len(cleaned) < 40:
                        continue

                    section = detect_financial_section(cleaned)
                    key_terms = extract_key_financial_terms(cleaned)
                    unit = detect_monetary_unit(cleaned)
                    if unit:
                        last_known_unit = unit
                    elif "Tablo" in section or "Bilanço" in section or "Dipnot" in section:
                        unit = last_known_unit

                    has_table = bool(re.search(r"\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?", cleaned) and len(re.findall(r"\d+", cleaned)) > 5)

                    page_metadata = {
                        **metadata_base,
                        "page": page_idx + 1,
                        "total_pages": num_pages,
                        "section": section,
                        "monetary_unit": unit,
                        "key_terms": ", ".join(key_terms),
                        "has_table": has_table,
                    }

                    documents.append(Document(page_content=cleaned, metadata=page_metadata))
            finally:
                doc.close()

    except Exception as e:
        print(f"Hata ({file_path.name}): {e}")

    return documents
