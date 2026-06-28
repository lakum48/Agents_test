from __future__ import annotations

from app.rag.models import SearchResult
from app.rag.vector_store import LocalTfidfVectorStore


class CompanyNotFoundError(ValueError):
    pass


class CompanyRetriever:
    def __init__(self, store: LocalTfidfVectorStore) -> None:
        self.store = store

    def retrieve_for_inn(self, inn: str, top_k: int = 3) -> list[SearchResult]:
        exact_company = self.store.get_by_inn(inn)
        if exact_company is None:
            fallback = self.store.search(inn, top_k=top_k)
            if not fallback:
                raise CompanyNotFoundError(f"Company with INN {inn} was not found.")
            return fallback

        similar = self.store.search(exact_company.searchable_text(), top_k=top_k + 3)
        results = [SearchResult(document=exact_company, score=1.0)]
        seen = {exact_company.inn}
        for result in similar:
            if result.document.inn in seen:
                continue
            results.append(result)
            seen.add(result.document.inn)
            if len(results) >= top_k:
                break
        return results

