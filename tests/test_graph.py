from datetime import date

from conftest import ScriptedLLM
from langchain_core.messages import AIMessage, ToolMessage

from screening_agent.graph import build_graph
from screening_agent.schemas import (
    AssessmentList,
    LLMAssessment,
    Priority,
    Recommendation,
    Requirement,
    Status,
)

REQS = [
    Requirement(id="fastapi", description="FastAPI APIs", priority=Priority.MUST_HAVE),
    Requirement(id="kubernetes", description="Kubernetes", priority=Priority.NICE_TO_HAVE),
]

ASSESSMENTS = AssessmentList(
    assessments=[
        LLMAssessment(
            requirement_id="fastapi",
            status="met",
            reasoning="ok",
            evidence_quotes=["Built FastAPI services for an internal LLM assistant"],
        ),
        # Fabricated evidence: the resume only says the candidate wants to learn Kubernetes.
        LLMAssessment(
            requirement_id="kubernetes",
            status="met",
            reasoning="ok",
            evidence_quotes=["Operated Kubernetes clusters in production"],
        ),
        LLMAssessment(
            requirement_id="invented",
            status="met",
            reasoning="ok",
            evidence_quotes=["Built FastAPI services"],
        ),
    ]
)

TOOL_CALLS = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "search_resume",
            "args": {"query": "FastAPI", "requirement_id": "fastapi"},
            "id": "c1",
        },
        {
            "name": "calculate_experience",
            "args": {
                "periods": [{"start": "2019-01", "end": "2021-02"}],
                "requirement_id": "kubernetes",
            },
            "id": "c2",
        },
    ],
)


def _search(*ids):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "search_resume", "args": {"query": i, "requirement_id": i}, "id": f"call_{i}"}
            for i in ids
        ],
    )


def _run(llm, resume, **kwargs):
    state = {"job_description": "jd", "resume_text": resume, "requirements": REQS}
    return build_graph(llm, **kwargs).invoke(state)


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


def test_llm_steps_know_todays_date(sample_resume):
    # Without the date, the model read "Completed August 2026" as a future date.
    llm = ScriptedLLM(
        [_search("fastapi"), AIMessage(content="notes")], {AssessmentList: ASSESSMENTS}
    )
    build_graph(llm).invoke(
        {"job_description": "jd", "resume_text": sample_resume, "requirements": REQS[:1]}
    )
    gather, _, assess = llm.prompts
    for messages in (gather, assess):
        assert f"Today's date: {date.today().isoformat()}" in messages[1].content


def test_tool_loop_is_capped(sample_resume):
    llm = ScriptedLLM([TOOL_CALLS] * 20, {AssessmentList: ASSESSMENTS})
    result = build_graph(llm, max_tool_rounds=2).invoke(
        {"job_description": "jd", "resume_text": sample_resume, "requirements": REQS}
    )
    assert llm.agent_calls == 3  # 2 allowed tool rounds + the call that hit the cap
    assert "report" in result


def test_agent_is_sent_back_for_a_requirement_it_did_not_search(sample_resume):
    # What the real model did: search the must-have, then write "not found" for the other.
    llm = ScriptedLLM(
        [
            _search("fastapi"),
            AIMessage(content="kubernetes: PREMATURE, not found"),
            _search("kubernetes"),
            AIMessage(content="kubernetes: only interest"),
        ],
        {AssessmentList: ASSESSMENTS},
    )
    result = _run(llm, sample_resume)

    assert llm.agent_calls == 4
    assert "without searching for these requirements: kubernetes." in llm.prompts[2][-1].content
    notes = llm.prompts[-1][1].content
    assert "Want to learn Kubernetes" in notes and "only interest" in notes
    assert "PREMATURE" not in notes and "Never searched" not in notes
    assert "report" in result


def test_no_extra_call_when_everything_was_searched(sample_resume):
    llm = ScriptedLLM(
        [_search("fastapi", "kubernetes"), AIMessage(content="notes")],
        {AssessmentList: ASSESSMENTS},
    )
    _run(llm, sample_resume)
    assert llm.agent_calls == 2


def test_agent_is_reminded_only_once_and_the_gap_is_reported(sample_resume):
    llm = ScriptedLLM([AIMessage(content="notes")] * 5, {AssessmentList: ASSESSMENTS})
    _run(llm, sample_resume)
    assert llm.agent_calls == 2
    assert "Never searched: fastapi, kubernetes." in llm.prompts[-1][1].content


def test_reminder_respects_the_round_cap(sample_resume):
    script = [_search("fastapi"), AIMessage(content="notes")] * 5
    llm = ScriptedLLM(script, {AssessmentList: ASSESSMENTS})
    _run(llm, sample_resume, max_tool_rounds=2)
    assert llm.agent_calls == 2  # no round left for the search, so no reminder


def test_priority_is_hidden_while_searching_only(sample_resume):
    llm = ScriptedLLM(
        [_search("fastapi", "kubernetes"), AIMessage(content="notes")],
        {AssessmentList: ASSESSMENTS},
    )
    _run(llm, sample_resume)
    assert "nice_to_have" not in llm.prompts[0][1].content
    assert "nice_to_have" in llm.prompts[-1][1].content
