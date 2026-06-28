from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from app.rag.models import CompanyDocument, SearchResult
from app.rag.text import term_counts


class LocalTfidfVectorStore:
    """Small persistent vector store based on normalized TF-IDF vectors.

    The knowledge base in the task is intentionally tiny: 5-7 company profiles.
    A local TF-IDF store is enough for deterministic RAG retrieval and keeps
    seeding/tests independent from external embedding APIs.
    """

    def __init__(self, documents: list[CompanyDocument] | None = None) -> None:
        self.documents: list[CompanyDocument] = []
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []
        if documents:
            self.build(documents)

    def build(self, documents: list[CompanyDocument]) -> None:
        if not documents:
            raise ValueError("Cannot build vector store from an empty document list.")

        self.documents = list(documents)
        counts_by_doc = [term_counts(doc.searchable_text()) for doc in self.documents]
        doc_count = len(counts_by_doc)

        document_frequency: Counter[str] = Counter()
        for counts in counts_by_doc:
            document_frequency.update(counts.keys())

        self.idf = {
            term: math.log((doc_count + 1) / (frequency + 1)) + 1
            for term, frequency in document_frequency.items()
        }
        self.vectors = [self._normalize(self._tfidf(counts)) for counts in counts_by_doc]

    def get_by_inn(self, inn: str) -> CompanyDocument | None:
        normalized_inn = inn.strip()
        for document in self.documents:
            if document.inn == normalized_inn:
                return document
        return None

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if not self.documents:
            return []
        query_vector = self._normalize(self._tfidf(term_counts(query)))
        if not query_vector:
            return []

        results = [
            SearchResult(document=document, score=self._cosine(query_vector, vector))
            for document, vector in zip(self.documents, self.vectors, strict=True)
        ]
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

    def save(self, path: str | Path) -> None:
        payload = {
            "documents": [document.to_dict() for document in self.documents],
            "idf": self.idf,
            "vectors": self.vectors,
        }
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LocalTfidfVectorStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        store.documents = [
            CompanyDocument.from_dict(document_payload)
            for document_payload in payload["documents"]
        ]
        store.idf = {str(term): float(value) for term, value in payload["idf"].items()}
        store.vectors = [
            {str(term): float(value) for term, value in vector.items()}
            for vector in payload["vectors"]
        ]
        return store

    def _tfidf(self, counts: Counter[str]) -> dict[str, float]:
        total_terms = sum(counts.values())
        if total_terms == 0:
            return {}
        return {
            term: (count / total_terms) * self.idf[term]
            for term, count in counts.items()
            if term in self.idf
        }

    @staticmethod
    def _normalize(vector: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(term, 0.0) for term, value in left.items())

