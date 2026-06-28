import pytest

from app.llm.fallback import RuleBasedLLM
from app.rag.loader import load_companies
from app.rag.retriever import CompanyRetriever
from app.rag.vector_store import LocalTfidfVectorStore
from app.services.analysis import AnalysisService


def build_service() -> AnalysisService:
    documents = load_companies("app/data/companies.json")
    store = LocalTfidfVectorStore(documents)
    return AnalysisService(CompanyRetriever(store), RuleBasedLLM(), top_k=3)


def test_analyze_by_inn_returns_grounded_mode_1_answer() -> None:
    service = build_service()

    result = service.analyze_by_inn("7707083893")

    assert result["mode"] == "inn_only"
    assert result["company"]["name"] == "ПАО «Сбербанк»"
    assert result["retrieved_context"][0]["inn"] == "7707083893"
    assert "скоринг" in result["answer"].lower()
    assert "Боли" in result["answer"]


def test_analyze_idea_returns_mode_2_answer() -> None:
    service = build_service()

    result = service.analyze_idea("2309085638", "AI-прогноз спроса для магазинов")

    assert result["mode"] == "inn_and_idea"
    assert result["company"]["name"] == "ПАО «Магнит»"
    assert "Оценка актуальности" in result["answer"]
    assert "План внедрения" in result["answer"]
    assert "Метрики успеха" in result["answer"]
    assert "прогноз" in result["answer"].lower()


@pytest.mark.parametrize("bad_inn", ["", "abc", "123456789", "12345678901"])
def test_invalid_inn_rejected(bad_inn: str) -> None:
    service = build_service()

    with pytest.raises(ValueError, match="INN"):
        service.analyze_by_inn(bad_inn)
