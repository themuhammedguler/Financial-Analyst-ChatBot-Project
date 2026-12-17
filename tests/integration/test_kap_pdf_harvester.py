"""BIST 100 3 Katmanlı KAP PDF Hasat, External-Content FTS5 ve Sertleştirilmiş RAG Testleri."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document

from src.data_providers.kap_downloader import (
    _classify_fr_disclosure,
    _is_consolidated_disclosure,
    discover_bist_financial_disclosures,
    get_accounting_standard,
    resolve_kap_turkish_pdf_candidates,
)
from src.ai.rag.fts_store import KAPFullTextStore, build_turkish_fts_query
from src.ai.rag.ingestion import chunk_documents, score_and_select_financial_pages, score_financial_page
from src.ai.rag.parser import check_pdf_text_quality, detect_monetary_unit, infer_metadata_from_path


def test_kap_semantic_discovery_uses_fiscal_year_consolidated_and_excludes_oda():
    """Yayın yılı yerine gerçek mali yıl (`year`), `Konsolide > Solo` ve `FR != ODA` kuralı çalışmalıdır."""
    fake_payload = [
        {
            "disclosureBasic": {
                "title": "Sorumluluk Beyanı (Konsolide)",
                "stockCode": "ASELS",
                "disclosureClass": "FR",
                "disclosureCategory": "ODA",
                "publishDate": "24.02.2026 18:27:48",
                "disclosureIndex": 1561040,
                "year": 2025,
                "donem": 4,
                "isBlocked": False,
            },
            "disclosureDetail": {},
        },
        {
            "disclosureBasic": {
                "title": "Finansal Rapor (Solo)",
                "stockCode": "ASELS",
                "disclosureClass": "FR",
                "disclosureCategory": "FR",
                "publishDate": "24.02.2026 18:20:00",
                "disclosureIndex": 1561035,
                "year": 2025,
                "donem": 4,
                "summary": "Solo Finansal Tablolar",
                "isBlocked": False,
            },
            "disclosureDetail": {"ftNiteligi": "Solo"},
        },
        {
            "disclosureBasic": {
                "title": "Finansal Rapor",
                "stockCode": "ASELS",
                "disclosureClass": "FR",
                "disclosureCategory": "FR",
                "publishDate": "24.02.2026 18:27:36",
                "disclosureIndex": 1561039,
                "year": 2025,
                "donem": 4,
                "summary": "31 Aralık 2025 Konsolide Finansal Tabloları",
                "isBlocked": False,
            },
            "disclosureDetail": {"ftNiteligi": "Konsolide"},
        },
    ]

    fake_session = MagicMock()
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = fake_payload
    fake_session.post.return_value = fake_resp

    results = discover_bist_financial_disclosures(
        tickers=["ASELS"],
        fiscal_years=(2025,),
        windows=[("01.02.2026", "28.02.2026")],
        session=fake_session,
    )
    assert len(results) == 1
    assert results[0]["disclosure_index"] == 1561039
    assert results[0]["fiscal_year"] == 2025  # publishDate 2026 değil, gerçek mali yıl 2025!
    assert results[0]["period"] == "12A"
    assert results[0]["is_consolidated"] is True
    assert results[0]["accounting_standard"] == "TMS29"
    assert get_accounting_standard("AKBNK", 2025) == "BDDK"
    assert _classify_fr_disclosure(fake_payload[0]["disclosureBasic"]) is None
    assert _is_consolidated_disclosure(fake_payload[1]["disclosureBasic"], fake_payload[1]["disclosureDetail"]) is False


def test_resolve_kap_turkish_pdf_candidates_filters_xlsx_and_prefers_turkish():
    """Non-PDF (.xlsx/.zip) ekler elenmeli, Türkçe PDF İngilizce ekten önce gelmelidir."""
    fake_session = MagicMock()
    page_resp = MagicMock()
    page_resp.status_code = 200
    page_resp.text = (
        'href="/tr/api/file/download/aaa111" '
        'href="/tr/api/file/download/bbb222" '
        'href="/tr/api/file/download/ccc333"'
    )
    fake_session.get.return_value = page_resp

    def _head_side_effect(url, **_kw):
        r = MagicMock()
        if "aaa111" in url:
            r.headers = {"Content-Type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "Content-Disposition": 'attachment; filename="tablo.xlsx"'}
        elif "bbb222" in url:
            r.headers = {"Content-Type": "application/pdf", "Content-Disposition": 'attachment; filename="ASELS_2025_annual_report_en.pdf"'}
        else:
            r.headers = {"Content-Type": "application/pdf", "Content-Disposition": 'attachment; filename="ASELS_2025_Faaliyet_Raporu.pdf"'}
        return r

    fake_session.head.side_effect = _head_side_effect
    cands = resolve_kap_turkish_pdf_candidates("1561038", session=fake_session)
    assert all("aaa111" not in c for c in cands)
    assert "ccc333" in cands[0]
    assert "api/BildirimPdf/1561038" in cands[1]
    assert "bbb222" in cands[2]


def test_parser_monetary_unit_cid_quality_and_filename_metadata():
    """Parasal birim, CID font bozulması ve yeni dosya adı şeması doğru çözülmelidir."""
    assert detect_monetary_unit("KONSOLİDE BİLANÇO (Tutarlar aksi belirtilmedikçe Bin TL olarak ifade edilmiştir)") == "Bin TL"
    assert detect_monetary_unit("ÖZET GELİR TABLOSU (Milyon ABD Doları)") == "Milyon USD"

    meta = infer_metadata_from_path(Path(r"C:\BIST_KAP_Arsiv\ASELS\ASELS_2025_12A_Finansal_Rapor_1561039.pdf"))
    assert meta["ticker"] == "ASELS"
    assert meta["company"] == "Aselsan"
    assert meta["year"] == 2025
    assert meta["period"] == "12A"
    assert meta["disclosure_index"] == 1561039
    assert meta["accounting_standard"] == "TMS29"
    assert meta["kap_url"] == "https://www.kap.org.tr/tr/Bildirim/1561039"

    garbled_docs = [Document(page_content=("\ufffd" * 30) + ("x" * 100), metadata={"page": 1})]
    assert check_pdf_text_quality(garbled_docs)["status"] == "cid_garbled"

    scanned_docs = [Document(page_content="Kısa kapak", metadata={"page": 1})]
    assert check_pdf_text_quality(scanned_docs)["status"] == "scanned_ocr_needed"

    clean_docs = [Document(page_content="Aselsan 2025 yılı konsolide hasılatı güçlü büyüme göstermiştir. " * 4, metadata={"page": 1})]
    assert check_pdf_text_quality(clean_docs)["ok"] is True


def test_turkish_fts_query_safety_and_external_content_fts5_roundtrip(tmp_path):
    """Özel karakterli Türkçe sorgular (F/K, borç/özkaynak) çökmeden doğru sayfayı bulmalıdır."""
    # Sözdizimi güvenliği
    q1 = build_turkish_fts_query("ASELS F/K oranı - (borç/özkaynak) %15 nedir?")
    assert "/" not in q1 and "%" not in q1 and "(" not in q1
    assert '"borc"*' in q1

    q2 = build_turkish_fts_query("Aselsan hissesi hakkında yorum yap", exclude_tokens={"aselsan"})
    assert '"hasilat"*' in q2  # Genel yorum sorgusu otomatik yüksek sinyalli finansal özet sorgusuna döner

    db_file = tmp_path / "test_fts.db"
    store = KAPFullTextStore(db_file)
    docs_asels = [
        Document(
            page_content="ASELSAN 2025 Konsolide Gelir Tablosu: Hasılat 120.450.000 Bin TL, bakiye siparişler 14 Milyar USD, finansal borçlar kontrollü.",
            metadata={"file_name": "ASELS_2025_12A_Finansal_Rapor_1561039.pdf", "page": 12, "section": "Gelir Tablosu", "monetary_unit": "Bin TL"},
        ),
    ]
    docs_akbnk = [
        Document(
            page_content="AKBANK 2025 Konsolide Gelir Tablosu: Net faiz geliri 95.000.000 Bin TL.",
            metadata={"file_name": "AKBNK_2025_12A_Finansal_Rapor_1560001.pdf", "page": 8, "section": "Gelir Tablosu", "monetary_unit": "Bin TL"},
        ),
    ]
    store.upsert_document_pages(docs_asels, ticker="ASELS", company="Aselsan", year=2025, period="12A", doc_type="Finansal Rapor", disclosure_index=1561039, kap_url="https://www.kap.org.tr/tr/Bildirim/1561039")
    store.upsert_document_pages(docs_akbnk, ticker="AKBNK", company="Akbank", year=2025, period="12A", doc_type="Finansal Rapor", disclosure_index=1560001, accounting_standard="BDDK", kap_url="https://www.kap.org.tr/tr/Bildirim/1560001")

    # Sıkı şirket izolasyonu + Türkçe ek toleransı ('siparişleri' -> 'siparişler', 'borçlanması' -> 'borçlar')
    hits = store.search_pages("ASELS siparişleri ve borçlanması (F/K %15)?", ticker="ASELS", top_k=5)
    assert len(hits) == 1
    assert hits[0].metadata["ticker"] == "ASELS"
    assert hits[0].metadata["kap_url"] == "https://www.kap.org.tr/tr/Bildirim/1561039"
    assert "Birim: Bin TL" in hits[0].page_content

    # Optimize + VACUUM + .db.gz export
    mb = store.optimize_and_vacuum()
    assert mb >= 0.0
    gz_p, _gz_mb = store.export_compressed_gz()
    assert gz_p.exists()


def test_financial_page_scorer_ranks_balance_sheet_above_esg_and_keeps_sticky_unit():
    """Sinyal puanlayıcı Bilanço/Gelir sayfalarını ESG sayfalarının önüne almalı, chunk başlığı birimi korumalıdır."""
    bal_doc = Document(
        page_content="KONSOLİDE FİNANSAL DURUM TABLOSU Dönen Varlıklar 80.500.000 Finansal Borçlar 12.400.000 Özkaynaklar 55.000.000 " * 3,
        metadata={"company": "Aselsan", "ticker": "ASELS", "year": 2025, "period": "12A", "doc_type": "Finansal Rapor", "section": "Bilanço (Finansal Durum Tablosu)", "page": 10, "has_table": True, "accounting_standard": "TMS29", "monetary_unit": "Bin TL"},
    )
    esg_doc = Document(
        page_content="Sürdürülebilirlik ve karbon ayak izi sera gazı emisyon atık yönetimi kurumsal sosyal sorumluluk " * 3,
        metadata={"company": "Aselsan", "ticker": "ASELS", "year": 2025, "period": "12A", "doc_type": "Faaliyet Raporu", "section": "Sürdürülebilirlik & ESG", "page": 140, "has_table": False, "accounting_standard": "TMS29", "monetary_unit": ""},
    )
    assert score_financial_page(bal_doc) > score_financial_page(esg_doc)
    selected = score_and_select_financial_pages([esg_doc, bal_doc], max_pages=1)
    assert len(selected) == 1
    assert selected[0].metadata["page"] == 10

    chunks = chunk_documents(selected, add_context_header=True)
    assert "Birim: Bin TL" in chunks[0].page_content
    assert "Standart: TMS29" in chunks[0].page_content
    assert "2025-12A" in chunks[0].page_content
