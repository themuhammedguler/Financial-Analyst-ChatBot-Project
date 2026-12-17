"""Plan 03 — Stage-2 Reranker & KAP Finansal Tablo Markdown Hizalayıcı Testleri."""

from __future__ import annotations

from langchain_core.documents import Document

from src.ai.rag.reranker import rerank_documents
from src.ai.rag.table_aligner import align_financial_tables_in_text


def test_reranker_promotes_relevant_footnote_over_generic_cover():
    query = "ASELS 2026 ticari alacaklar ve döviz pozisyonu dipnot 6 nedir?"
    docs = [
        Document(
            page_content="ASELSAN 2026 3. 3 Aylık Bildirim Kapak Sayfası Konsolide Finansal Rapor.",
            metadata={"ticker": "ASELS", "year": 2026, "section": "Finansal Genel Metin", "doc_type": "Faaliyet Raporu"},
        ),
        Document(
            page_content="Yönetim kurulu faaliyet değerlendirmesi ve genel sürdürülebilirlik hedefleri.",
            metadata={"ticker": "ASELS", "year": 2024, "section": "Sürdürülebilirlik & ESG", "doc_type": "Faaliyet Raporu"},
        ),
        Document(
            page_content=(
                "Dipnot 6 - Ticari Alacaklar ve Döviz Pozisyonu: "
                "Ticari Alacaklar 38.859.628 (Önceki: 37.114.995). "
                "Yabancı para cinsinden net döviz pozisyonu 12.450.000 Bin TL olarak gerçekleşmiştir. "
                "Değer düşüklüğü karşılıkları 1.120.300 ve 980.100 düzeyindedir."
            ),
            metadata={"ticker": "ASELS", "year": 2026, "section": "Bilanço (Finansal Durum Tablosu)", "doc_type": "Finansal Tablolar ve Dipnotlar"},
        ),
    ]

    ranked, meta = rerank_documents(query, docs, top_k=2)
    assert len(ranked) == 2
    assert "Dipnot 6" in ranked[0].page_content
    assert meta["rerank_ms"] < 200.0
    assert meta["candidates_in"] == 3


def test_table_aligner_converts_kap_rows_and_preserves_prose():
    raw_text = (
        "Sunum Para Birimi 1.000 TL\n"
        "Şirketin dönem içi operasyonel performansı güçlü seyrini korumuştur.\n"
        "Nakit ve Nakit Benzerleri 3 31.845.162 36.159.144\n"
        "Ticari Alacaklar 6 38.859.628 37.114.995\n"
        "TOPLAM VARLIKLAR 618.870.910 536.532.103\n"
        "Bu tablo bağımsız sınırlı denetimden geçmiştir."
    )
    aligned = align_financial_tables_in_text(raw_text)

    # Anlatım satırları korunmalı
    assert "Şirketin dönem içi operasyonel performansı güçlü seyrini korumuştur." in aligned
    assert "Bu tablo bağımsız sınırlı denetimden geçmiştir." in aligned
    # Tablo Markdown'a dönüştürülmüş ve birim başlığı eklenmiş olmalı
    assert "| Finansal Kalem (1.000 TL) | Dipnot | Cari Dönem | Önceki Dönem |" in aligned
    assert "| Nakit ve Nakit Benzerleri | 3 | 31.845.162 | 36.159.144 |" in aligned
    assert "| TOPLAM VARLIKLAR | — | 618.870.910 | 536.532.103 |" in aligned


def test_table_aligner_handles_4col_9a_income_statement():
    raw_text = (
        "Sunum Para Birimi 1.000 TL\n"
        "Hasılat 14 151.486.106 117.890.283 58.062.724 42.982.813\n"
        "BRÜT KAR (ZARAR) 47.496.247 36.438.999 17.834.570 12.467.626\n"
    )
    aligned = align_financial_tables_in_text(raw_text)
    assert "| Finansal Kalem (1.000 TL) | Dipnot | Cari Dönem | Önceki Dönem | Cari 3A | Önceki 3A |" in aligned
    assert "| Hasılat | 14 | 151.486.106 | 117.890.283 | 58.062.724 | 42.982.813 |" in aligned


def test_table_aligner_ignores_plain_narrative_with_years():
    prose = "2024 ve 2025 yıllarında toplam 3 yeni tesis açılmıştır. Şirket ihracatını artırmıştır."
    assert align_financial_tables_in_text(prose) == prose
