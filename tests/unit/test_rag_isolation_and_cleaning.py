"""RAG Şirket İzolasyonu, Hibrit Canlı Bülten, Hallucination Guard ve Hot-Reload Testleri."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document

from src.ai.rag.engine import FinancialRAGEngine
from src.ai.rag.guard import HallucinationGuard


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
    eng.guard = HallucinationGuard()
    return eng


def _sample_asels_bundle() -> dict:
    return {
        "ticker": "ASELS",
        "company_name": "Aselsan",
        "market": {
            "current_price": 74.50,
            "change_pct": 1.85,
            "fifty_two_week_low": 51.20,
            "fifty_two_week_high": 82.40,
            "market_cap_str": "339.72 Milyar TL",
            "pe_ratio": 18.5,
            "pb_ratio": 2.65,
            "rsi_14": 58.4,
            "sma_50": 70.10,
        },
        "kap_disclosures": [
            {
                "Tarih": "10.12.2026 17:30",
                "Kategori": "Yeni İş İlişkisi",
                "Başlık": "58.2 Milyon USD tutarında savunma sistemleri sözleşmesi",
                "Etki": "Pozitif",
                "Link": "https://www.kap.org.tr/tr/Bildirim/1234567",
            }
        ],
        "dupont": {
            "roe_pct": 15.63,
            "net_profit_margin_pct": 19.3,
            "asset_turnover": 0.34,
            "equity_multiplier": 2.42,
            "driver": "Güçlü Net Kâr Marjı",
            "quality_assessment": "Yüksek katma değerli üretim kârlılığı destekliyor.",
        },
        "altman": {
            "z_score": 2.56,
            "zone": "Gri Bölge (Grey Zone)",
            "interpretation": "Finansal yapı dengeli.",
        },
        "report": {
            "report_date": "2026-11-09",
            "sentiment_label": "Negatif",
            "sentiment_score": -0.45,
            "key_metrics": {
                "pe_ratio": 18.5,
                "pb_ratio": 2.65,
                "net_profit_margin_trend": "Azalış",
                "debt_to_equity": "Orta",
            },
            "fundamental_summary": "Savunma ihracat projeleri uzun vadeli görünümü desteklemektedir.",
            "catalysts": ["Yeni ihracat sözleşmeleri"],
            "risk_factors": ["Artan finansman maliyetleri"],
        },
        "structured_sources": [
            {
                "type": "market_data",
                "badge": "📈 Canlı Piyasa",
                "title": "Yahoo Finance (ASELS.IS)",
                "detail": "Fiyat: 74.50 TL (%+1.85) | F/K: 18.5 | PD/DD: 2.65",
                "url": "https://finance.yahoo.com/quote/ASELS.IS",
            },
            {
                "type": "kap_live",
                "badge": "📰 Canlı KAP",
                "title": "ASELS — Yeni İş İlişkisi (10.12.2026 17:30)",
                "detail": "58.2 Milyon USD tutarında savunma sistemleri sözleşmesi",
                "url": "https://www.kap.org.tr/tr/Bildirim/1234567",
            },
        ],
        "context_text": (
            "Güncel Fiyat: 74.50 TL (%+1.85) | F/K: 18.5 | PD/DD: 2.65 | "
            "DuPont ROE: %15.63 | Net Marj: %19.3 | Devir: 0.34x | Kaldıraç: 2.42x | "
            "Altman Z: 2.56 | 58.2 Milyon USD"
        ),
    }


def test_doc_matches_company_aliases_and_strict_exclusion():
    """Ereğli/THY kısaltmalarını kabul ederken farklı şirketleri kesin olarak dışlamalıdır."""
    assert FinancialRAGEngine._doc_matches_company("Ereğli", "Ereğli Demir Çelik") is True
    assert FinancialRAGEngine._doc_matches_company("THY", "Türk Hava Yolları") is True
    assert FinancialRAGEngine._doc_matches_company("Tüpraş", "Tüpraş") is True
    assert FinancialRAGEngine._doc_matches_company("Akbank", "Aselsan") is False
    assert FinancialRAGEngine._doc_matches_company("Ereğli Demir Çelik", "Aselsan") is False
    assert FinancialRAGEngine._doc_matches_company("Türk Hava Yolları", "Aselsan") is False


def test_retrieve_documents_does_not_leak_unrelated_company_pdfs(monkeypatch):
    """Şirketin ne FAISS'te ne FTS5'te PDF'i yoksa Akbank/Ereğli/THY PDF'i döndürülmemelidir."""
    monkeypatch.setattr("src.ai.rag.fts_store.search_fts_pages", lambda **_kw: [])
    unrelated_docs = [
        Document(page_content="Ereğli 2024 faaliyet raporu özeti", metadata={"company": "Ereğli Demir Çelik", "year": 2024, "file_name": "EREGL.pdf", "page": 10}),
        Document(page_content="Akbank konsolide bilanço", metadata={"company": "Akbank", "year": 2024, "file_name": "AKBNK.pdf", "page": 15}),
        Document(page_content="THY 2024 gelir tablosu", metadata={"company": "Türk Hava Yolları", "year": 2024, "file_name": "THY.pdf", "page": 28}),
    ]
    eng = _make_mock_engine_with_docs(unrelated_docs)

    res = eng.retrieve_documents("ASELSAN hissesi hakkında yorum yap")
    assert res == []


def test_retrieve_documents_finds_company_in_docstore(monkeypatch):
    """Hedef şirket docstore'da varsa yalnızca o şirkete ait dokümanlar dönmelidir."""
    monkeypatch.setattr("src.ai.rag.fts_store.search_fts_pages", lambda **_kw: [])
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


def test_compose_hybrid_bulletin_preserves_clean_llm_commentary():
    """Temiz MG LLM yorumu, üstteki doğrulanmış canlı tablo ve canlı KAP linkleriyle birleştirilmelidir."""
    eng = _make_mock_engine_with_docs([])
    bundle = _sample_asels_bundle()
    llm_comment = (
        "<think>\n1. ASELS %19.3 net marj ve 18.5 F/K ile incelendi.\n</think>\n"
        "Aselsan, savunma elektroniği ve yeni ihracat anlaşmalarıyla güçlü fiyatlama gücünü korumaktadır. "
        "Yüksek net kâr marjı (%19.3) ve dengeli finansal yapısı, artan finansman maliyetlerine karşı tampon oluşturmaktadır."
    )
    bulletin = eng._compose_hybrid_bulletin(bundle, llm_comment, "Aselsan hissesi hakkında yorum yap")
    assert "74.50 TL" in bulletin
    assert "https://www.kap.org.tr/tr/Bildirim/1234567" in bulletin
    assert "fiyatlama gücünü korumaktadır" in bulletin
    assert "Analist Değerlendirmesi & Stratejik Görünüm" in bulletin


def test_compose_hybrid_bulletin_replaces_hallucinated_llm_commentary_keeping_live_table():
    """MG LLM bağlam dışı rakam/kıyaslama uydurursa tablo korunmalı, yalnızca yorum güvenli senteze geçmelidir."""
    eng = _make_mock_engine_with_docs([])
    bundle = _sample_asels_bundle()
    bad_llm = (
        "<think>ASELS vs DOHOL inceleniyor.</think>\n"
        "**DOHOL vs ASELS Peer Matrix:** %42.7 nakit marjı ve 9.88x kaldıraç görülmektedir."
    )
    bulletin = eng._compose_hybrid_bulletin(bundle, bad_llm, "Aselsan hissesi hakkında yorum yap")
    assert "74.50 TL" in bulletin
    assert "DOHOL" not in bulletin
    assert "42.7" not in bulletin
    assert "Savunma ihracat projeleri" in bulletin


def test_stream_answer_returns_structured_sources_and_detected_tickers(monkeypatch):
    """stream_answer done olayında structured_sources, detected_tickers ve %100 doğrulanmış rozet dönmelidir."""
    monkeypatch.setattr("src.ai.rag.fts_store.search_fts_pages", lambda **_kw: [])
    eng = _make_mock_engine_with_docs([])
    bundle = _sample_asels_bundle()
    eng._collect_live_ticker_bundle = MagicMock(return_value=bundle)

    fake_llm = MagicMock()
    fake_res = MagicMock()
    fake_res.content = (
        "<think>\n1. ASELS temel rasyolar ve canlı KAP incelendi.\n</think>\n"
        "Aselsan güçlü savunma siparişleri ve %19.3 net kâr marjıyla operasyonel verimliliğini sürdürmektedir. "
        "Yeni ihracat anlaşmaları büyümeyi desteklerken finansman maliyetleri izlenmelidir."
    )
    fake_res.response_metadata = {}
    fake_llm.invoke.return_value = fake_res
    eng.get_llm = MagicMock(return_value=fake_llm)

    events = list(eng.stream_answer("Aselsan hissesi hakkında yorum yap"))
    full_text = "".join(e["content"] for e in events if e.get("type") == "content")
    assert "74.50 TL" in full_text
    assert "operasyonel verimliliğini sürdürmektedir" in full_text

    done_ev = [e for e in events if e.get("type") == "done"][-1]
    assert done_ev["docs"] == []
    assert done_ev["detected_tickers"] == ["ASELS"]
    assert len(done_ev["structured_sources"]) == 2
    assert done_ev["guard_result"]["groundedness_score"] == 1.0
    assert "Canlı Piyasa" in done_ev["guard_result"]["status_badge"]


def test_hallucination_guard_ignores_think_block_dates_and_indicator_labels():
    """HallucinationGuard <think>, tarih ve RSI(14)/SMA50 etiketlerini yanlış pozitif saymamalıdır."""
    guard = HallucinationGuard()
    ans = (
        "<think>\nTemettü Verimi %12.00, Sermaye Koruma Puanı 32/100.\n</think>\n"
        "Tarih: 11.12.2026 | RSI(14): 58.4 | SMA50: 70.10 TL | 52H Aralık | Fiyat: 74.50 TL"
    )
    src = [Document(page_content="Fiyat: 74.50 TL | RSI(14): 58.4 | SMA50: 70.10 TL", metadata={"source": "Canlı Piyasa"})]
    res = guard.verify_claims(ans, src)
    assert res["groundedness_score"] == 1.0
    assert res["is_safe"] is True
    assert "Canlı Piyasa" in res["status_badge"]


def test_app_hot_reload_and_cache_version_guard_present():
    """app.py içinde engine.py ve guard.py mtime bazlı cache key ve hot-reload koruması bulunmalıdır."""
    app_src = Path("src/app.py").read_text(encoding="utf-8")
    assert "_reload_module_if_changed" in app_src
    assert 'project_root / "src" / "ai" / "rag" / "engine.py"' in app_src
    assert 'project_root / "src" / "ai" / "rag" / "guard.py"' in app_src
    assert "v5.0:" in app_src or "v4.3:" in app_src
