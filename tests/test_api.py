import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from screening_agent.api import app, get_cache, get_callbacks, get_graph
from screening_agent.cache import ScreeningCache
from screening_agent.schemas import Recommendation, ScreeningReport

LONG_JD = "We are hiring a backend engineer with Python, FastAPI and AWS experience. " * 2
LONG_RESUME = "Backend engineer with five years building FastAPI services on AWS for LLM apps. " * 2


class FakeGraph:
    def __init__(self, error=None):
        self.error = error
        self.last_state = None
        self.calls = 0

    async def ainvoke(self, state, config=None):
        self.last_state = state
        self.calls += 1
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
    def make(graph, cache=None):
        # No cache unless a test asks for one, so tests never write to the real cache folder.
        app.dependency_overrides[get_graph] = lambda: graph
        app.dependency_overrides[get_cache] = lambda: cache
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


def test_same_files_are_screened_once(client_with, tmp_path):
    graph = FakeGraph()
    client = client_with(graph, ScreeningCache(tmp_path))
    first = client.post("/screenings/files", files=_files())
    second = client.post("/screenings/files", files=_files())
    assert graph.calls == 1
    assert first.headers["X-Cache"] == "MISS" and second.headers["X-Cache"] == "HIT"
    assert first.json() == second.json()


def test_cache_file_starts_with_source_file_names(client_with, tmp_path):
    client_with(FakeGraph(), ScreeningCache(tmp_path)).post("/screenings/files", files=_files())
    [path] = tmp_path.glob("*.json")
    document = json.loads(path.read_text())
    assert list(document)[:3] == ["job_description_file", "resume_file", "requirements_file"]
    assert document["job_description_file"] == "job.txt"
    assert document["resume_file"] == "resume.pdf"
    assert path.name.startswith("resume__job__")


def test_refresh_runs_again(client_with, tmp_path):
    graph = FakeGraph()
    client = client_with(graph, ScreeningCache(tmp_path))
    client.post("/screenings/files", files=_files())
    response = client.post("/screenings/files?refresh=true", files=_files())
    assert graph.calls == 2 and response.headers["X-Cache"] == "MISS"


def test_failed_screening_is_not_cached(client_with, tmp_path):
    client = client_with(FakeGraph(error=RuntimeError("boom")), ScreeningCache(tmp_path))
    client.post("/screenings/files", files=_files())
    assert list(tmp_path.glob("*.json")) == []


def test_json_endpoint_is_cached_without_file_names(client_with, tmp_path):
    graph = FakeGraph()
    client = client_with(graph, ScreeningCache(tmp_path))
    body = {"job_description": LONG_JD, "resume_text": LONG_RESUME}
    client.post("/screenings", json=body)
    client.post("/screenings", json=body)
    assert graph.calls == 1
    [path] = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["resume_file"] is None


def test_contact_details_are_redacted_before_the_graph(client_with):
    # Whatever traces the graph input (Langfuse) must never see contact details.
    graph = FakeGraph()
    resume = LONG_RESUME + " Contact: jane@example.com, +1 (555) 123-4567."
    response = client_with(graph).post(
        "/screenings", json={"job_description": LONG_JD, "resume_text": resume}
    )
    assert response.status_code == 200
    assert "jane@example.com" not in graph.last_state["resume_text"]
    assert "[EMAIL]" in graph.last_state["resume_text"]
    assert graph.last_state["redacted_fields"] == 2


def test_tracing_is_off_without_langfuse_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr("screening_agent.api.get_settings", lambda: None)  # skip .env
    get_callbacks.cache_clear()
    try:
        assert get_callbacks() == []
    finally:
        get_callbacks.cache_clear()
