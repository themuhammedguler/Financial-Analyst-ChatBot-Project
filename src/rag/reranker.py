"""Stage-2 Çok Dilli Cross-Encoder & Türkçe Finansal Reranker (Plan 03).

Mimari (3 Kademeli Bellek-Güvenli Motor):
1. **ONNX FlashRank Cross-Encoder** (`ENABLE_NEURAL_RERANKER=true` ve `flashrank` kuruluysa):
   `ms-marco-MultiBERT-L-12` (~85 MB RAM) ile gerçek nöral çapraz kodlayıcı puanlaması.
2. **Yüksek Bellekli BGE Reranker** (`BGE_RERANKER_MODEL` tanımlı ve `sentence_transformers` kuruluysa):
   `BAAI/bge-reranker-v2-m3` (GPU/yerel sunucu opsiyonu).
3. **Sıfır-Bağımlılık Deterministik Türkçe Finansal Cross-Scorer (Her zaman aktif):**
   - Türkçe kök + ikili öbek (bigram) eşleşmesi ve sorgu kapsama oranı
   - Niyet–Bölüm eşleşmesi (ör. "nakit akışı" -> Nakit Akış Tablosu, "döviz/alacak" -> Dipnot/Bilanço)
   - Sayısal sorularda tablo/rakam yoğunluğu bonusu
   - Stage-1 RRF sıra önceliği (rank prior) + dönem tazelik koruması
   - Çalışma süresi: 18 aday için ~1–4 ms (Streamlit Cloud 1 GB RAM sınırında %100 güvenli)
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

_TR_MAP = str.maketrans({
    "İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç",
    "Â": "a", "â": "a", "Î": "i", "î": "i", "Û": "u", "û": "u",
})

_TR_STOPWORDS = {
    "ve", "veya", "ile", "için", "bir", "bu", "şu", "o", "ne", "nedir", "nasıl",
    "hakkında", "yorum", "yap", "analiz", "et", "bana", "göre", "olan", "olarak",
    "mı", "mi", "mu", "mü", "da", "de", "ta", "te", "en", "çok", "daha", "son",
    "hisse", "hissesi", "şirket", "şirketi", "rapor", "raporu",
}

# Sorgu niyeti -> KAP bölüm/içerik ağırlık eşleştirmesi
_INTENT_SECTION_BOOSTS: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = [
    (("nakit", "fcf", "serbest nakit", "capex", "yatırım harcama", "işletme faaliyet"), ("nakit akış", "işletme faaliyetlerinden", "duran varlıkların alım")),
    (("hasılat", "ciro", "satış", "brüt kâr", "brüt kar", "favök", "ebitda", "net kâr", "net kar", "marj"), ("kâr veya zarar", "kar veya zarar", "gelir tablosu", "hasılat", "brüt kar", "esas faaliyet")),
    (("borç", "kaldıraç", "likidite", "özkaynak", "aktif", "varlık", "alacak", "stok", "bilanço"), ("bilanço", "finansal durum", "yükümlülük", "özkaynak", "borçlanmalar")),
    (("döviz", "kur", "usd", "eur", "hedge", "türev", "dipnot", "karşılık", "temerrüt", "kredi riski"), ("dipnot", "yabancı para", "kur riski", "döviz pozisyon", "ticari alacak", "değer düşüklüğü")),
    (("temettü", "kâr payı", "kar payı", "sermaye", "geri alım"), ("temettü", "kâr payı", "kar payı", "özkaynak değişim", "sermaye")),
    (("beklenti", "hedef", "strateji", "kapasite", "sipariş", "bakiye", "ihracat", "filo", "ar-ge"), ("faaliyet raporu", "genel metin", "strateji", "yatırım", "ihracat", "bakiye")),
]

_QUANT_TRIGGER_WORDS = {
    "kaç", "ne kadar", "oran", "marj", "yüzde", "tutar", "milyar", "milyon",
    "hasılat", "ciro", "kâr", "kar", "borç", "nakit", "özkaynak", "favök",
    "ebitda", "roe", "aktif", "alacak", "döviz", "pozisyon", "dipnot",
}

_NEURAL_RANKER: Any = None
_NEURAL_INIT_DONE = False
_NEURAL_BACKEND = "lexical_financial"


def _norm_tr(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").translate(_TR_MAP).lower()).strip()


def _tokenize_tr(text: str) -> List[str]:
    raw = re.findall(r"[a-zçğıöşü0-9]{2,}", _norm_tr(text))
    return [t for t in raw if t not in _TR_STOPWORDS]


def _stem_prefix(token: str) -> str:
    """Türkçe sondan eklemeli kelimeler için hafif kök kırpıcı (`alacaklarındaki` -> `alacak`)."""
    if len(token) <= 5 or token.isdigit():
        return token
    for suf in ("larındaki", "lerindeki", "larından", "lerinden", "larının", "lerinin", "larına", "lerine", "ları", "leri", "ında", "inde", "undan", "ünden", "sının", "sinin", "nın", "nin", "nun", "nün", "daki", "deki", "lığı", "liği", "ması", "mesi", "ımız", "imiz"):
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token[:6] if len(token) > 7 else token


def _try_init_neural_ranker() -> Tuple[Any, str]:
    """Ortam değişkeni açık ve paket kuruluysa hafif ONNX / BGE reranker'ı tembel yükler."""
    global _NEURAL_RANKER, _NEURAL_INIT_DONE, _NEURAL_BACKEND
    if _NEURAL_INIT_DONE:
        return _NEURAL_RANKER, _NEURAL_BACKEND
    _NEURAL_INIT_DONE = True

    enable_neural = os.getenv("ENABLE_NEURAL_RERANKER", "false").strip().lower() in {"1", "true", "yes"}
    bge_model = os.getenv("BGE_RERANKER_MODEL", "").strip()

    if bge_model:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
            _NEURAL_RANKER = CrossEncoder(bge_model, max_length=512)
            _NEURAL_BACKEND = f"cross_encoder:{bge_model}"
            logger.info("[Reranker] CrossEncoder aktif: %s", bge_model)
            return _NEURAL_RANKER, _NEURAL_BACKEND
        except Exception as exc:
            logger.debug("[Reranker] CrossEncoder yüklenemedi (%s), fallback kullanılacak.", exc)

    if enable_neural:
        try:
            from flashrank import Ranker  # type: ignore
            model_name = os.getenv("FLASHRANK_MODEL", "ms-marco-MultiBERT-L-12")
            _NEURAL_RANKER = Ranker(model_name=model_name, max_length=384)
            _NEURAL_BACKEND = f"flashrank:{model_name}"
            logger.info("[Reranker] FlashRank ONNX aktif: %s", model_name)
            return _NEURAL_RANKER, _NEURAL_BACKEND
        except Exception as exc:
            logger.debug("[Reranker] FlashRank yüklenemedi (%s), deterministik finansal scorer kullanılacak.", exc)

    _NEURAL_BACKEND = "lexical_financial"
    return None, _NEURAL_BACKEND


def score_financial_candidate(
    query: str,
    doc: Document,
    stage1_rank: int,
    total_candidates: int,
) -> float:
    """
    Tek bir aday belgeyi Türkçe finansal çapraz alaka puanıyla değerlendirir.
    Yüksek skor = sorguya daha isabetli yanıt taşıyan sayfa/chunk.
    """
    q_norm = _norm_tr(query)
    q_tokens = _tokenize_tr(query)
    q_stems = [_stem_prefix(t) for t in q_tokens]
    q_bigrams = [f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)]

    content_raw = (doc.page_content or "")[:2400]
    c_norm = _norm_tr(content_raw)
    sec_norm = _norm_tr(str(doc.metadata.get("section", "")))
    doc_type_norm = _norm_tr(str(doc.metadata.get("doc_type", "")))

    # 1. Stage-1 RRF Sıra Önceliği (0.0 – 0.35 arası koruyucu baz)
    rrf_prior = 0.35 * (1.0 / (1.0 + 0.25 * stage1_rank))

    # 2. Sorgu Kelime & Kök Kapsama Oranı (0.0 – 1.0)
    if q_tokens:
        exact_hits = sum(1 for t in q_tokens if t in c_norm)
        stem_hits = sum(1 for st in q_stems if st in c_norm)
        lexical_cov = (0.65 * exact_hits + 0.35 * stem_hits) / len(q_tokens)
    else:
        lexical_cov = 0.0

    # 3. İkili Öbek (Bigram) Tam Eşleşme Bonusu (ör. "ticari alacak", "döviz pozisyonu", "net kar")
    bigram_bonus = 0.0
    if q_bigrams:
        bg_hits = sum(1 for bg in q_bigrams if bg in c_norm)
        bigram_bonus = min(0.35, (bg_hits / len(q_bigrams)) * 0.45)

    # 4. Niyet – Finansal Bölüm Eşleşme Bonusu (0.0 – 0.30)
    section_bonus = 0.0
    for q_keys, sec_keys in _INTENT_SECTION_BOOSTS:
        if any(qk in q_norm for qk in q_keys):
            if any(sk in sec_norm or sk in c_norm[:450] for sk in sec_keys):
                section_bonus += 0.16
    section_bonus = min(0.32, section_bonus)

    # 5. Sayısal Sorularda Finansal Tablo / Rakam Yoğunluğu Bonusu
    quant_bonus = 0.0
    is_quant_q = any(w in q_norm for w in _QUANT_TRIGGER_WORDS) or bool(re.search(r"\d", q_norm))
    if is_quant_q:
        num_matches = len(re.findall(r"\b\d{1,3}(?:\.\d{3})+\b", content_raw))
        if num_matches >= 6:
            quant_bonus = 0.18
        elif num_matches >= 2:
            quant_bonus = 0.09
        if "finansal tablolar" in doc_type_norm:
            quant_bonus += 0.06

    # 6. Dipnot Numarası Tam Eşleşme Bonusu (ör. "dipnot 6" / "not 20")
    note_bonus = 0.0
    note_m = re.search(r"(?:dipnot|not)\s*(\d{1,2})\b", q_norm)
    if note_m:
        note_no = note_m.group(1)
        if re.search(rf"(?:dipnot\s*{note_no}\b|\b{note_no}\.\s+[a-zçğıöşü])", c_norm):
            note_bonus = 0.28

    # 7. Kısa/boş kapak sayfası cezası
    length_penalty = -0.25 if len(content_raw.strip()) < 160 else 0.0

    # 8. Dönem Tazelik Bonusu (2026 > 2025 > 2024)
    recency_bonus = 0.0
    yr_raw = doc.metadata.get("year")
    if str(yr_raw).isdigit():
        yr = int(yr_raw)
        if yr >= 2026:
            recency_bonus = 0.12
        elif yr == 2025:
            recency_bonus = 0.07

    return round(
        rrf_prior + lexical_cov + bigram_bonus + section_bonus + quant_bonus + note_bonus + recency_bonus + length_penalty,
        4,
    )


def rerank_documents(
    query: str,
    candidates: List[Document],
    top_k: int = 6,
    max_candidates: int = 18,
) -> Tuple[List[Document], Dict[str, Any]]:
    """
    Stage-1 aday belgelerini 2. aşama reranker ile yeniden sıralayıp `top_k` belge
    ve telemetri özeti (`backend`, `rerank_ms`, `candidates_in`) döner.
    """
    t0 = time.perf_counter()
    if not candidates:
        return [], {"backend": "none", "rerank_ms": 0.0, "candidates_in": 0}
    if len(candidates) <= 1:
        return candidates[:top_k], {"backend": "passthrough", "rerank_ms": 0.0, "candidates_in": len(candidates)}

    pool = candidates[:max_candidates]
    neural_model, backend = _try_init_neural_ranker()

    # 1. Deterministik finansal çapraz puanlama (her zaman hesaplanır — hem fallback hem harmanlama için)
    lex_scores = [
        score_financial_candidate(query, doc, idx, len(pool))
        for idx, doc in enumerate(pool)
    ]

    final_scores = list(lex_scores)

    # 2. Opsiyonel Nöral Cross-Encoder harmanlaması
    if neural_model is not None:
        try:
            if backend.startswith("flashrank:"):
                from flashrank import RerankRequest  # type: ignore
                passages = [
                    {"id": i, "text": (d.page_content or "")[:1200]}
                    for i, d in enumerate(pool)
                ]
                res = neural_model.rerank(RerankRequest(query=query, passages=passages))
                neural_map = {int(item["id"]): float(item["score"]) for item in res}
                final_scores = [
                    0.65 * neural_map.get(i, 0.0) + 0.35 * lex_scores[i]
                    for i in range(len(pool))
                ]
            elif backend.startswith("cross_encoder:"):
                pairs = [(query, (d.page_content or "")[:1200]) for d in pool]
                n_scores = neural_model.predict(pairs)
                # Sigmoid / min-max normalize
                s_min = float(min(n_scores))
                s_max = float(max(n_scores))
                span = (s_max - s_min) if (s_max - s_min) > 1e-6 else 1.0
                final_scores = [
                    0.65 * ((float(n_scores[i]) - s_min) / span) + 0.35 * lex_scores[i]
                    for i in range(len(pool))
                ]
        except Exception as exc:
            logger.debug("[Reranker] Nöral puanlama hatası, deterministik finansal skora dönüldü: %s", exc)
            backend = "lexical_financial_fallback"

    ranked_indices = sorted(range(len(pool)), key=lambda i: final_scores[i], reverse=True)
    reranked_docs: List[Document] = []
    for idx in ranked_indices[:top_k]:
        doc = pool[idx]
        meta = dict(doc.metadata)
        meta["rerank_score"] = round(final_scores[idx], 4)
        reranked_docs.append(Document(page_content=doc.page_content, metadata=meta))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return reranked_docs, {
        "backend": backend,
        "rerank_ms": elapsed_ms,
        "candidates_in": len(pool),
        "returned": len(reranked_docs),
    }
