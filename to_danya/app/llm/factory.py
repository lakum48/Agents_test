from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMClient
from app.llm.fallback import RuleBasedLLM
from app.llm.openai_client import OpenAICompatibleLLM


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        return RuleBasedLLM()
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")

