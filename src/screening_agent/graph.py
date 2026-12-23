"""The screening workflow as a LangGraph state graph.

    START -> redact -> [extract_requirements] -> gather_evidence <-> tools
                                                      |
                                                    assess -> verify_and_score -> END

LLM steps: extract_requirements, gather_evidence (tool-calling loop), assess.
Code steps: redact, verify_and_score. Anything that must be exact or auditable is code.
"""

import json
from datetime import date
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from screening_agent import prompts
from screening_agent.language import LANGUAGE_NAMES, Language, detect_language
from screening_agent.redaction import redact_contact_info
from screening_agent.schemas import (
    AssessmentList,
    Requirement,
    RequirementAssessment,
    RequirementList,
    ScreeningReport,
)
from screening_agent.scoring import compute_score, recommend, summarize
from screening_agent.tools import ALL_TOOLS
from screening_agent.verification import verify_assessments


class ScreeningState(TypedDict):
    # Inputs: job_description and resume_text; requirements is optional.
    # The rest is filled in by the nodes as the graph runs.
    job_description: str
    resume_text: str
    requirements: list[Requirement]
    redacted_fields: int
    language: Language  # report language, taken from the job description
    messages: Annotated[list[AnyMessage], add_messages]  # appended, not replaced
    agent_turns: int
    assessments: list[RequirementAssessment]
    report: ScreeningReport


def _requirements_json(requirements: list[Requirement]) -> str:
    return json.dumps([r.model_dump(mode="json") for r in requirements], indent=2)


def _today() -> str:
    # Without it the model assumes a "today" near its training cutoff and reads recent past
    # dates ("Completed August 2026") as the future.
    return f"Today's date: {date.today().isoformat()}"


def _evidence_notes(messages: list[AnyMessage]) -> str:
    """Flatten the tool-calling transcript into plain text for the assess step.

    Passing text instead of raw messages keeps the assess call provider-agnostic and
    valid even if the loop stopped with unanswered tool calls.
    """
    lines = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            lines.append(f"[tool {msg.name}] {msg.content}")
        elif isinstance(msg, AIMessage) and msg.content:
            lines.append(f"[analyst notes] {msg.text}")
    return "\n".join(lines) or "(no evidence gathered)"


def build_graph(llm: BaseChatModel, max_tool_rounds: int = 6):
    extractor = llm.with_structured_output(RequirementList).with_retry(stop_after_attempt=2)
    agent = llm.bind_tools(ALL_TOOLS)
    assessor = llm.with_structured_output(AssessmentList).with_retry(stop_after_attempt=2)

    def redact(state: ScreeningState) -> dict:
        text, count = redact_contact_info(state["resume_text"])
        # Overwrite the original so no later step (or the LLM) sees contact details.
        # The API redacts before invoking (so tracing never sees them); keep its count.
        return {
            "resume_text": text,
            "redacted_fields": state.get("redacted_fields", 0) + count,
            "language": detect_language(state["job_description"]),
        }

    def extract_requirements(state: ScreeningState) -> dict:
        result = extractor.invoke(
            [
                SystemMessage(prompts.EXTRACT_REQUIREMENTS),
                HumanMessage(f"<job_description>\n{state['job_description']}\n</job_description>"),
            ]
        )
        return {"requirements": result.requirements}

    def gather_evidence(state: ScreeningState) -> dict:
        history = state.get("messages", [])
        opening = (
            []
            if history
            else [
                SystemMessage(prompts.GATHER_EVIDENCE),
                HumanMessage(
                    f"{_today()}\n\n"
                    f"Requirements:\n{_requirements_json(state['requirements'])}\n\n"
                    f"<resume>\n{state['resume_text']}\n</resume>"
                ),
            ]
        )
        response = agent.invoke(history + opening)
        # add_messages appends these to the history kept in state.
        return {"messages": opening + [response], "agent_turns": state.get("agent_turns", 0) + 1}

    def route_after_agent(state: ScreeningState) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        # Hard cap on loop iterations: cost and latency stay bounded even if the model loops.
        if wants_tools and state.get("agent_turns", 0) <= max_tool_rounds:
            return "tools"
        return "assess"

    def assess(state: ScreeningState) -> dict:
        result = assessor.invoke(
            [
                SystemMessage(prompts.ASSESS),
                HumanMessage(
                    f"{_today()}\n\n"
                    f"Requirements:\n{_requirements_json(state['requirements'])}\n\n"
                    f"<resume>\n{state['resume_text']}\n</resume>\n\n"
                    f"Evidence notes:\n{_evidence_notes(state.get('messages', []))}\n\n"
                    f"Output language: {LANGUAGE_NAMES[state.get('language', 'en')]}"
                ),
            ]
        )
        known_ids = {r.id for r in state["requirements"]}
        # Drop anything the model invented; missing ids are handled by the scoring rules.
        return {
            "assessments": [
                RequirementAssessment(**a.model_dump())
                for a in result.assessments
                if a.requirement_id in known_ids
            ]
        }

    def verify_and_score(state: ScreeningState) -> dict:
        requirements = state["requirements"]
        assessments = verify_assessments(state["assessments"], state["resume_text"])
        score = compute_score(requirements, assessments)
        recommendation = recommend(requirements, assessments, score)
        report = ScreeningReport(
            score=score,
            recommendation=recommendation,
            summary=summarize(
                requirements, assessments, score, recommendation, state.get("language", "en")
            ),
            assessments=assessments,
            requirements=requirements,
            redacted_fields=state.get("redacted_fields", 0),
        )
        return {"assessments": assessments, "report": report}

    graph = StateGraph(ScreeningState)
    graph.add_node("redact", redact)
    graph.add_node("extract_requirements", extract_requirements)
    graph.add_node("gather_evidence", gather_evidence)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("assess", assess)
    graph.add_node("verify_and_score", verify_and_score)

    graph.add_edge(START, "redact")
    # Recruiters can send their own rubric; then the extraction step is skipped.
    graph.add_conditional_edges(
        "redact",
        lambda s: "gather_evidence" if s.get("requirements") else "extract_requirements",
        ["gather_evidence", "extract_requirements"],
    )
    graph.add_edge("extract_requirements", "gather_evidence")
    graph.add_conditional_edges("gather_evidence", route_after_agent, ["tools", "assess"])
    graph.add_edge("tools", "gather_evidence")
    graph.add_edge("assess", "verify_and_score")
    graph.add_edge("verify_and_score", END)
    return graph.compile()
