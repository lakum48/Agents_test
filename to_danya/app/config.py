from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path | str = ".env") -> None:
    """Load simple KEY=VALUE pairs from .env without adding a runtime dependency."""
    env_path = Path(path)
    if not env_path.is_absolute():
        env_path = PROJECT_ROOT / env_path
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "mock"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    knowledge_base_path: Path = PROJECT_ROOT / "app" / "data" / "companies.json"
    vector_store_path: Path = PROJECT_ROOT / "app" / "data" / "vector_store.json"
    rag_top_k: int = 3

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "mock").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            knowledge_base_path=resolve_project_path(
                os.getenv("KNOWLEDGE_BASE_PATH", "app/data/companies.json")
            ),
            vector_store_path=resolve_project_path(
                os.getenv("VECTOR_STORE_PATH", "app/data/vector_store.json")
            ),
            rag_top_k=int(os.getenv("RAG_TOP_K", "3")),
        )

