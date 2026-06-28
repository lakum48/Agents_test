from __future__ import annotations

import json
from pathlib import Path

from app.rag.models import CompanyDocument


def load_companies(path: str | Path) -> list[CompanyDocument]:
    raw_items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("Knowledge base must be a JSON array.")

    documents: list[CompanyDocument] = []
    seen_inn: set[str] = set()
    for index, item in enumerate(raw_items, start=1):
        try:
            document = CompanyDocument.from_dict(item)
        except KeyError as exc:
            raise ValueError(f"Company item #{index} misses required field: {exc}") from exc
        if document.inn in seen_inn:
            raise ValueError(f"Duplicate INN in knowledge base: {document.inn}")
        seen_inn.add(document.inn)
        documents.append(document)

    return documents

