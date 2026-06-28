from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm import build_llm_client
from app.rag import CompanyRetriever, LocalTfidfVectorStore, load_companies
from app.rag.retriever import CompanyNotFoundError
from app.services import AnalysisService


class AnalyzeRequest(BaseModel):
    inn: str = Field(..., examples=["7701234567"])
    project_idea: str | None = Field(
        default=None,
        description="Optional project idea. If omitted, service uses mode 1.",
    )


def build_service(settings: Settings) -> AnalysisService:
    if settings.vector_store_path.exists():
        store = LocalTfidfVectorStore.load(settings.vector_store_path)
    else:
        documents = load_companies(settings.knowledge_base_path)
        store = LocalTfidfVectorStore(documents)
        store.save(settings.vector_store_path)
    return AnalysisService(
        retriever=CompanyRetriever(store),
        llm=build_llm_client(settings),
        top_k=settings.rag_top_k,
    )


def create_app(settings: Settings | None = None, service: AnalysisService | None = None) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    analysis_service = service or build_service(resolved_settings)
    app = FastAPI(
        title="AI-ассистент цифровой трансформации",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        index_path = Path(__file__).resolve().parent / "static" / "index.html"
        return index_path.read_text(encoding="utf-8")

    @app.post("/api/analyze")
    def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
        try:
            if payload.project_idea and payload.project_idea.strip():
                return analysis_service.analyze_idea(payload.inn, payload.project_idea)
            return analysis_service.analyze_by_inn(payload.inn)
        except (ValueError, CompanyNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()

