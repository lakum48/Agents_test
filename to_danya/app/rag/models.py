from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CompanyDocument:
    inn: str
    name: str
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.inn

    def searchable_text(self) -> str:
        metadata_text = " ".join(str(value) for value in self.metadata.values())
        return f"ИНН {self.inn}. {self.name}. {self.description}. {metadata_text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CompanyDocument":
        return cls(
            inn=str(payload["inn"]),
            name=str(payload["name"]),
            description=str(payload["description"]),
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass(frozen=True)
class SearchResult:
    document: CompanyDocument
    score: float

    def to_context_dict(self) -> dict[str, Any]:
        return {
            "inn": self.document.inn,
            "name": self.document.name,
            "description": self.document.description,
            "metadata": self.document.metadata,
            "score": round(self.score, 4),
        }

