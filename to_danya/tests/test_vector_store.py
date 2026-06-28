from app.rag.loader import load_companies
from app.rag.retriever import CompanyRetriever
from app.rag.vector_store import LocalTfidfVectorStore


def test_vector_store_searches_by_exact_inn() -> None:
    documents = load_companies("app/data/companies.json")
    store = LocalTfidfVectorStore(documents)

    results = store.search("7707083893", top_k=1)

    assert results
    assert results[0].document.inn == "7707083893"
    assert results[0].score > 0


def test_retriever_places_exact_company_first() -> None:
    documents = load_companies("app/data/companies.json")
    store = LocalTfidfVectorStore(documents)
    retriever = CompanyRetriever(store)

    context = retriever.retrieve_for_inn("8401005730", top_k=3)

    assert context[0].document.name == "ПАО «ГМК «Норильский никель»"
    assert context[0].score == 1.0
    assert len(context) == 3


def test_vector_store_roundtrip(tmp_path) -> None:
    documents = load_companies("app/data/companies.json")
    store = LocalTfidfVectorStore(documents)
    path = tmp_path / "vector_store.json"

    store.save(path)
    restored = LocalTfidfVectorStore.load(path)

    assert restored.get_by_inn("7712040126").name == "ПАО «Аэрофлот — российские авиалинии»"
    assert restored.search("рейсы экипажи пассажиры авиа", top_k=1)[0].document.inn == "7712040126"
