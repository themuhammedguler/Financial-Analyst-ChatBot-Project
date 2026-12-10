"""RAG Şirket İzolasyonu, <think> Temizliği ve Boş Yanıt Koruma Testleri."""

from __future__ import annotations

from unittest.mock import MagicMock
from langchain_core.documents import Document

from src.rag.engine import FinancialRAGEngine


def _make_mock_engine_with_docs(docs: list[Document]) -> FinancialRAGEngine:
    """FAISS / ağ bağımlılığı olmadan birim testi için hafif FinancialRAGEngine kurar."""
    eng = object.__new__(FinancialRAGEngine)
    eng.provider = "mg_llm"
    eng.model_name = "mg-llm-bist-analyst"
    eng.temperature = 0.2
    eng.base_url = None
    eng.api_key = None

    fake_db = MagicMock()
    fake_db.similarity_search.return_value = docs
    fake_db.docstore._dict = {str(i): d for i, d in enumerate(docs)}
    eng._vector_db = fake_db
    eng._bm25_retriever = None
    eng.rewriter = MagicMock()
    eng.rewriter.rewrite.side_effect = lambda q, _h=None: q
    eng.guard = MagicMock()
    eng.guard.verify_claims.return_value = {"groundedness_score": 1.0, "is_safe": True}
    return eng


def test_doc_matches_company_aliases_and_strict_exclusion():
    """Ereğli/THY kısaltmalarını kabul ederken farklı şirketleri kesin olarak dışlamalıdır."""
    assert FinancialRAGEngine._doc_matches_company("Ereğli", "Ereğli Demir Çelik") is True
    assert FinancialRAGEngine._doc_matches_company("THY", "Türk Hava Yolları") is True
    assert FinancialRAGEngine._doc_matches_company("Tüpraş", "Tüpraş") is True
    assert FinancialRAGEngine._doc_matches_company("Akbank", "Aselsan") is False
    assert FinancialRAGEngine._doc_matches_company("Ereğli Demir Çelik", "Aselsan") is False
    assert FinancialRAGEngine._doc_matches_company("Türk Hava Yolları", "Aselsan") is False


def test_retrieve_documents_does_not_leak_unrelated_company_pdfs():
    """ASELSAN sorulduğunda vektör tabanında PDF yoksa Akbank/Ereğli/THY PDF'i döndürülmemelidir."""
    unrelated_docs = [
        Document(page_content="Ereğli 2024 faaliyet raporu özeti", metadata={"company": "Ereğli Demir Çelik", "year": 2024, "file_name": "EREGL.pdf", "page": 10}),
        Document(page_content="Akbank konsolide bilanço", metadata={"company": "Akbank", "year": 2024, "file_name": "AKBNK.pdf", "page": 15}),
        Document(page_content="THY 2024 gelir tablosu", metadata={"company": "Türk Hava Yolları", "year": 2024, "file_name": "THY.pdf", "page": 28}),
    ]
    eng = _make_mock_engine_with_docs(unrelated_docs)

    res = eng.retrieve_documents("ASELSAN hissesi hakkında yorum yap")
    assert res == []


def test_retrieve_documents_finds_company_in_docstore():
    """Hedef şirket docstore'da varsa yalnızca o şirkete ait dokümanlar dönmelidir."""
    mixed_docs = [
        Document(page_content="Akbank bilanço", metadata={"company": "Akbank", "year": 2024, "file_name": "AKBNK.pdf", "page": 1}),
        Document(page_content="Aselsan 2024 savunma ihracatı rekor kırdı", metadata={"company": "Aselsan", "year": 2024, "file_name": "ASELS.pdf", "page": 5}),
    ]
    eng = _make_mock_engine_with_docs(mixed_docs)

    res = eng.retrieve_documents("ASELSAN hissesi hakkında yorum yap")
    assert len(res) == 1
    assert res[0].metadata["company"] == "Aselsan"


def test_clean_local_llm_response_preserves_valid_think_and_strips_junk_xml():
    """Geçerli <think>...</think> bloğu korunmalı, bozuk sözde-XML etiketleri silinmelidir."""
    eng = _make_mock_engine_with_docs([])
    raw = (
        "<think>\n1. ASELSAN savunma sektörü marjları incelendi.\n</think>\n"
        "**ASELSAN Analizi:** <thyao_2ucak_sayisi> Net kâr marjı güçlüdür."
    )
    cleaned = eng._clean_local_llm_response(raw)
    assert "<think>" in cleaned
    assert "</think>" in cleaned
    assert "ASELSAN Analizi" in cleaned
    assert "<thyao_2ucak_sayisi>" not in cleaned


def test_build_verified_analytic_context_handles_general_aselsan_query():
    """Genel 'ASELSAN hissesi hakkında yorum yap' sorgusunda boş bağlam yerine ASELS verisi üretilmelidir."""
    eng = _make_mock_engine_with_docs([])
    ctx = eng._build_verified_analytic_context("ASELSAN hissesi hakkında yorum yap")
    assert ctx
    assert "ASELS" in ctx
    assert "DuPont" in ctx or "Temel Analiz" in ctx


def test_stream_answer_recovers_if_llm_returns_only_think_block():
    """LLM yalnızca <think> döndürüp gövdeyi boş bıraksa dahi kullanıcıya boş yanıt/aksaklık dönmemelidir."""
    eng = _make_mock_engine_with_docs([])
    fake_llm = MagicMock()
    fake_res = MagicMock()
    fake_res.content = "<think>\nSadece düşünme bloğu var, gövde boş.\n</think>"
    fake_res.response_metadata = {}
    fake_llm.invoke.return_value = fake_res
    eng.get_llm = MagicMock(return_value=fake_llm)

    events = list(eng.stream_answer("ASELSAN hissesi hakkında yorum yap"))
    content_chunks = [e["content"] for e in events if e.get("type") == "content"]
    full_text = "".join(content_chunks)
    assert full_text.strip()
    assert "ASELS" in full_text
    done_ev = [e for e in events if e.get("type") == "done"][-1]
    assert done_ev["docs"] == []
