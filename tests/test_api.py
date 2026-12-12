import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from screening_agent.api import app, get_graph
from screening_agent.schemas import Recommendation, ScreeningReport

LONG_JD = "We are hiring a backend engineer with Python, FastAPI and AWS experience. " * 2
LONG_RESUME = "Backend engineer with five years building FastAPI services on AWS for LLM apps. " * 2


class FakeGraph:
    def __init__(self, error=None):
        self.error = error
        self.last_state = None

    async def ainvoke(self, state):
        self.last_state = state
        if self.error:
            raise self.error
        return {
            "report": ScreeningReport(
                score=80,
                recommendation=Recommendation.ADVANCE,
                summary="ok",
                assessments=[],
                requirements=[],
                redacted_fields=0,
            )
        }


@pytest.fixture
def client_with():
    def make(graph):
        app.dependency_overrides[get_graph] = lambda: graph
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_returns_report(client_with):
    response = client_with(FakeGraph()).post(
        "/screenings", json={"job_description": LONG_JD, "resume_text": LONG_RESUME}
    )
    assert response.status_code == 200
    assert response.json()["recommendation"] == "advance"


def test_rubric_is_passed_to_graph(client_with):
    graph = FakeGraph()
    rubric = [{"id": "python", "description": "Python", "priority": "must_have"}]
    client_with(graph).post(
        "/screenings",
        json={
            "job_description": LONG_JD,
            "resume_text": LONG_RESUME,
            "requirements": rubric,
        },
    )
    assert graph.last_state["requirements"][0].id == "python"


def test_rejects_too_short_input(client_with):
    response = client_with(FakeGraph()).post(
        "/screenings", json={"job_description": "short", "resume_text": LONG_RESUME}
    )
    assert response.status_code == 422


def test_provider_failure_returns_502_without_details(client_with):
    response = client_with(FakeGraph(error=RuntimeError("secret upstream detail"))).post(
        "/screenings", json={"job_description": LONG_JD, "resume_text": LONG_RESUME}
    )
    assert response.status_code == 502
    assert "secret" not in response.text


EXAMPLES = Path(__file__).parent.parent / "examples"


def _files(resume: bytes | None = None, rubric: bytes | None = None) -> dict:
    job = (EXAMPLES / "job_description.txt").read_bytes()
    resume = resume or (EXAMPLES / "resume.pdf").read_bytes()
    files = {
        "job_description": ("job.txt", job, "text/plain"),
        "resume": ("resume.pdf", resume, "application/pdf"),
    }
    if rubric is not None:
        files["requirements"] = ("rubric.json", rubric, "application/json")
    return files


def test_upload_extracts_text_and_runs_graph(client_with):
    graph = FakeGraph()
    response = client_with(graph).post("/screenings/files", files=_files())
    assert response.status_code == 200
    assert "Northwind Labs" in graph.last_state["job_description"]
    assert "LangGraph agent" in graph.last_state["resume_text"]
    assert "requirements" not in graph.last_state


def test_upload_accepts_rubric_file(client_with):
    graph = FakeGraph()
    rubric = json.dumps([{"id": "python", "description": "Python", "priority": "must_have"}])
    response = client_with(graph).post("/screenings/files", files=_files(rubric=rubric.encode()))
    assert response.status_code == 200
    assert graph.last_state["requirements"][0].id == "python"


@pytest.mark.parametrize(
    "rubric", [b"not json", b'[{"id": "python", "priority": "required"}]']
)
def test_upload_rejects_invalid_rubric(client_with, rubric):
    response = client_with(FakeGraph()).post("/screenings/files", files=_files(rubric=rubric))
    assert response.status_code == 422


def test_upload_rejects_resume_that_is_not_pdf(client_with):
    response = client_with(FakeGraph()).post(
        "/screenings/files", files=_files(resume=b"Just a plain text resume, not a PDF.")
    )
    assert response.status_code == 415


def test_upload_requires_both_files(client_with):
    files = _files()
    del files["resume"]
    response = client_with(FakeGraph()).post("/screenings/files", files=files)
    assert response.status_code == 422
