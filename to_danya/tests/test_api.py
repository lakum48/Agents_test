import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic")

from fastapi.testclient import TestClient

from app.main import create_app


class StubService:
    def analyze_by_inn(self, inn: str):
        return {"mode": "inn_only", "company": {"inn": inn, "name": "stub"}, "answer": "ok"}

    def analyze_idea(self, inn: str, project_idea: str):
        return {
            "mode": "inn_and_idea",
            "company": {"inn": inn, "name": "stub"},
            "project_idea": project_idea,
            "answer": "ok",
        }


def test_api_selects_mode_1_without_project_idea() -> None:
    client = TestClient(create_app(service=StubService()))

    response = client.post("/api/analyze", json={"inn": "7701234567"})

    assert response.status_code == 200
    assert response.json()["mode"] == "inn_only"


def test_api_selects_mode_2_with_project_idea() -> None:
    client = TestClient(create_app(service=StubService()))

    response = client.post(
        "/api/analyze",
        json={"inn": "7701234567", "project_idea": "AI-агент для поддержки"},
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "inn_and_idea"

