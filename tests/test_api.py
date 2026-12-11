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
