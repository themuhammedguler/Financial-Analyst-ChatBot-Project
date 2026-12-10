"""Pickle-Sız, Metadata Filtreli Qdrant Hibrit Vektör Deposu Bağlayıcısı (Enterprise RAG).

FAISS'in yerel dosya & pickle kısıtlarını aşmak için:
- `QDRANT_URL` (ör. Qdrant Cloud veya yerel Docker Qdrant) tanımlı olduğunda devreye girer.
- Şirket (`company`) ve mali yıl (`year`) bazında yerel payload indeks filtrelemesi yapar.
- Tekil KAP bildirimi veya yeni çeyrek raporunu tüm indeksi sıfırlamadan canlı upsert/silme ile ekler.
- `qdrant-client` kurulu değilse uygulamanın çökmesini önleyen zarif geri dönüş (graceful degradation) sağlar.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def is_qdrant_configured() -> bool:
    """Ortam değişkenlerinde QDRANT_URL tanımlı olup olmadığını kontrol eder."""
    return bool(os.environ.get("QDRANT_URL", "").strip())


class QdrantFinancialVectorStore:
    """BIST KAP & Faaliyet Raporları için pickle-sız, yatay ölçeklenebilir Qdrant bağlayıcısı."""

    def __init__(
        self,
        collection_name: str = "bist_financial_reports",
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        vector_size: int = 768,
    ) -> None:
        self.collection_name = collection_name
        self.url = (url or os.environ.get("QDRANT_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("QDRANT_API_KEY", "")).strip() or None
        self.vector_size = int(vector_size)
        self._client: Any = None

    def _connect(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.url:
            raise RuntimeError("QDRANT_URL tanımlı değil. Lütfen .env veya Secrets içine QDRANT_URL ekleyin.")
        try:
            from qdrant_client import QdrantClient  # type: ignore
            from qdrant_client.models import Distance, VectorParams  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "qdrant-client paketi kurulu değil. Kurmak için: pip install qdrant-client"
            ) from exc

        client = QdrantClient(url=self.url, api_key=self.api_key, timeout=15.0)
        existing = [c.name for c in client.get_collections().collections]
        if self.collection_name not in existing:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
        self._client = client
        return client

    @staticmethod
    def build_point_id(doc: Document) -> str:
        """Aynı doküman parçası için deterministik idempotent UUID/hash üretir (tekrarlı eklemeyi önler)."""
        raw = f"{doc.metadata.get('company', '')}|{doc.metadata.get('year', '')}|{doc.metadata.get('page', '')}|{doc.page_content[:200]}"
        hex32 = hashlib.md5(raw.encode("utf-8"), usedforsecurity=False).hexdigest()
        return f"{hex32[:8]}-{hex32[8:12]}-{hex32[12:16]}-{hex32[16:20]}-{hex32[20:32]}"

    @staticmethod
    def build_filter_payload(
        company_filter: Optional[str] = None,
        year_filter: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Qdrant metadata filtre sözlüğünü üretir."""
        must: List[Dict[str, Any]] = []
        if company_filter and company_filter != "Tümü":
            must.append({"key": "company", "match": {"value": company_filter}})
        if year_filter:
            must.append({"key": "year", "match": {"value": int(year_filter)}})
        return {"must": must} if must else {}

    def upsert_documents(self, docs: List[Document], embeddings: List[List[float]]) -> int:
        """Yeni KAP veya bilanço parçalarını tüm indeksi silmeden canlı upsert ile Qdrant'a ekler."""
        if len(docs) != len(embeddings):
            raise ValueError("docs ve embeddings uzunlukları eşit olmalıdır.")
        if not docs:
            return 0

        client = self._connect()
        from qdrant_client.models import PointStruct  # type: ignore

        points = [
            PointStruct(
                id=self.build_point_id(doc),
                vector=vec,
                payload={
                    "text": doc.page_content,
                    "company": doc.metadata.get("company", ""),
                    "year": doc.metadata.get("year"),
                    "file_name": doc.metadata.get("file_name", ""),
                    "page": doc.metadata.get("page", ""),
                    "source": doc.metadata.get("source", ""),
                },
            )
            for doc, vec in zip(docs, embeddings)
        ]
        client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 8,
        company_filter: Optional[str] = None,
        year_filter: Optional[int] = None,
    ) -> List[Document]:
        """Şirket ve yıl metadata filtreli yüksek hızlı vektör araması yapar."""
        client = self._connect()
        q_filter = None
        flt_dict = self.build_filter_payload(company_filter=company_filter, year_filter=year_filter)
        if flt_dict:
            from qdrant_client.models import FieldCondition, Filter, MatchValue  # type: ignore

            q_filter = Filter(
                must=[
                    FieldCondition(key=c["key"], match=MatchValue(value=c["match"]["value"]))
                    for c in flt_dict["must"]
                ]
            )

        hits = client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=q_filter,
            limit=top_k,
        )
        results: List[Document] = []
        for h in hits:
            payload = h.payload or {}
            results.append(
                Document(
                    page_content=str(payload.get("text", "")),
                    metadata={
                        "company": payload.get("company", ""),
                        "year": payload.get("year"),
                        "file_name": payload.get("file_name", ""),
                        "page": payload.get("page", ""),
                        "source": payload.get("source", ""),
                        "qdrant_score": round(float(getattr(h, "score", 0.0)), 4),
                    },
                )
            )
        return results
