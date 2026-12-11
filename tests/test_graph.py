from conftest import ScriptedLLM
from langchain_core.messages import AIMessage, ToolMessage

from screening_agent.graph import build_graph
from screening_agent.schemas import (
    AssessmentList,
    Priority,
    Recommendation,
    Requirement,
    RequirementAssessment,
    Status,
)

REQS = [
    Requirement(id="fastapi", description="FastAPI APIs", priority=Priority.MUST_HAVE),
    Requirement(id="kubernetes", description="Kubernetes", priority=Priority.NICE_TO_HAVE),
]

ASSESSMENTS = AssessmentList(
    assessments=[
        RequirementAssessment(
            requirement_id="fastapi",
            status=Status.MET,
            reasoning="ok",
            evidence_quote="Built FastAPI services for an internal LLM assistant",
        ),
        # Fabricated evidence: the resume only says the candidate wants to learn Kubernetes.
        RequirementAssessment(
            requirement_id="kubernetes",
            status=Status.MET,
            reasoning="ok",
            evidence_quote="Operated Kubernetes clusters in production",
        ),
        RequirementAssessment(
            requirement_id="invented",
            status=Status.MET,
            reasoning="ok",
            evidence_quote="Built FastAPI services",
        ),
    ]
)

TOOL_CALLS = AIMessage(
    content="",
    tool_calls=[
        {"name": "search_resume", "args": {"query": "FastAPI"}, "id": "c1"},
        {
            "name": "calculate_experience",
            "args": {"periods": [{"start": "2019-01", "end": "2021-02"}]},
            "id": "c2",
        },
    ],
)


def test_full_flow_runs_tools_verifies_and_scores(sample_resume):
    llm = ScriptedLLM(
        [TOOL_CALLS, AIMessage(content="fastapi: found. kubernetes: only interest.")],
        {AssessmentList: ASSESSMENTS},
    )
    result = build_graph(llm).invoke(
        {"job_description": "jd", "resume_text": sample_resume, "requirements": REQS}
    )

    tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert "Built FastAPI services" in tool_results[0].content  # real search ran on the resume
    assert "26 months" in tool_results[1].content  # real date math ran

    report = result["report"]
    statuses = {a.requirement_id: a.status for a in report.assessments}
    assert statuses == {
        "fastapi": Status.MET,
        "kubernetes": Status.UNVERIFIED,
    }  # "invented" dropped
    assert report.redacted_fields == 3
    assert "jane.doe@example.com" not in result["resume_text"]
    # fastapi met (weight 2) + kubernetes unverified (weight 1) = 67/100, below the 70 cutoff
    assert report.score == 66.7
    assert report.recommendation == Recommendation.HUMAN_REVIEW


def test_tool_loop_is_capped(sample_resume):
    llm = ScriptedLLM([TOOL_CALLS] * 20, {AssessmentList: ASSESSMENTS})
    result = build_graph(llm, max_tool_rounds=2).invoke(
        {"job_description": "jd", "resume_text": sample_resume, "requirements": REQS}
    )
    assert llm.agent_calls == 3  # 2 allowed tool rounds + the call that hit the cap
    assert "report" in result
