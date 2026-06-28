from __future__ import annotations

import json
import re
from typing import Any

from app.llm.base import LLMClient
from app.rag.retriever import CompanyRetriever


INN_RE = re.compile(r"^\d{10}(\d{2})?$")


class AnalysisService:
    def __init__(self, retriever: CompanyRetriever, llm: LLMClient, top_k: int = 3) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def analyze_by_inn(self, inn: str) -> dict[str, Any]:
        normalized_inn = self._validate_inn(inn)
        context = self._retrieve_context(normalized_inn)
        company = context[0]
        answer = self.llm.complete(
            system_prompt=self._system_prompt(),
            user_prompt=self._mode_1_prompt(normalized_inn, context),
        )
        return {
            "mode": "inn_only",
            "company": {
                "inn": company["inn"],
                "name": company["name"],
            },
            "retrieved_context": context,
            "answer": answer,
        }

    def analyze_idea(self, inn: str, project_idea: str) -> dict[str, Any]:
        normalized_inn = self._validate_inn(inn)
        idea = project_idea.strip()
        if not idea:
            raise ValueError("Project idea must not be empty.")

        context = self._retrieve_context(normalized_inn)
        company = context[0]
        answer = self.llm.complete(
            system_prompt=self._system_prompt(),
            user_prompt=self._mode_2_prompt(normalized_inn, idea, context),
        )
        return {
            "mode": "inn_and_idea",
            "company": {
                "inn": company["inn"],
                "name": company["name"],
            },
            "project_idea": idea,
            "retrieved_context": context,
            "answer": answer,
        }

    def _retrieve_context(self, inn: str) -> list[dict[str, Any]]:
        results = self.retriever.retrieve_for_inn(inn, top_k=self.top_k)
        return [result.to_context_dict() for result in results]

    @staticmethod
    def _validate_inn(inn: str) -> str:
        normalized = inn.strip()
        if not INN_RE.match(normalized):
            raise ValueError("INN must contain 10 or 12 digits.")
        return normalized

    @staticmethod
    def _system_prompt() -> str:
        return (
            "Ты AI-ассистент цифровой трансформации. "
            "Отвечай только на основе переданного RAG-контекста. "
            "Если данных недостаточно, явно укажи допущения. "
            "Пиши конкретно: боли, проекты, шаги внедрения, эффект, риски, зависимости и метрики. "
            "Не придумывай факты о компании вне контекста."
        )

    @staticmethod
    def _mode_1_prompt(inn: str, context: list[dict[str, Any]]) -> str:
        return (
            f"INN: {inn}\n"
            "CONTEXT_JSON:\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}\n"
            "TASK:\n"
            "Режим 1: пользователь ввел только ИНН. "
            "Найди компанию в контексте и выдай:\n"
            "1) 3-5 болей компании, решаемых автоматизацией или AI-агентами;\n"
            "2) 1-3 проекта цифровой трансформации. "
            "Для каждого проекта укажи: суть, какую боль закрывает, шаги внедрения, ожидаемый эффект."
        )

    @staticmethod
    def _mode_2_prompt(inn: str, project_idea: str, context: list[dict[str, Any]]) -> str:
        return (
            f"INN: {inn}\n"
            "CONTEXT_JSON:\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}\n"
            f"PROJECT_IDEA:\n{project_idea}\n"
            "TASK:\n"
            "Режим 2: пользователь ввел ИНН и идею проекта. "
            "Проведи такой же детальный анализ, как в режиме 1, но сфокусируйся на проверке идеи. "
            "Структура ответа:\n"
            "1) Краткий вывод: оценка актуальности 1-5 и решение: реализовывать, пилотировать, доработать или не запускать;\n"
            "2) Почему идея актуальна или неактуальна для компании по RAG-контексту;\n"
            "3) Какие боли закрывает напрямую, какие частично, какие не закрывает;\n"
            "4) Реалистичность внедрения: данные, интеграции, процесс, люди, безопасность;\n"
            "5) Риски, ограничения и зависимости;\n"
            "6) План внедрения: discovery, data audit, MVP, pilot, scale;\n"
            "7) Метрики успеха;\n"
            "8) Что доработать, а если идея слабая — чем заменить."
        )
