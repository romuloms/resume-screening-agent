"""Tools the agent can call while gathering evidence.

Each tool covers something the model is bad at or should not guess:
- search_resume: returns verbatim resume bullets, so quotes can be copied exactly.
- related_skills: company-defined skill equivalences (e.g. S3 counts as AWS).
- calculate_experience: date arithmetic across overlapping jobs.
"""

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, Field

from screening_agent.experience import total_experience_months
from screening_agent.resume_index import ResumeIndex
from screening_agent.skills import related_skills as lookup_related_skills


class ExperiencePeriod(BaseModel):
    start: str = Field(description="Start month as YYYY-MM.")
    end: str = Field(description="End month as YYYY-MM, or 'present'.")


@tool
def search_resume(query: str, state: Annotated[dict, InjectedState]) -> str:
    """Search the candidate's resume and return the most relevant verbatim bullets.

    Use short keyword queries such as "FastAPI production API" or "AWS S3".
    Copy evidence quotes exactly from these results.
    """
    # The resume comes from graph state, not from the model, so the model cannot
    # point the search at a different document.
    results = ResumeIndex(state["resume_text"]).search(query, top_k=3)
    if not results:
        return f"No resume content matches '{query}'."
    return "\n".join(f"[{chunk.section}] {chunk.text}" for chunk in results)


@tool
def related_skills(skill: str) -> str:
    """List skills and technologies that count as evidence for the given skill.

    Use it before deciding a skill is missing, then search the resume for those terms.
    """
    related = lookup_related_skills(skill)
    if not related:
        return f"No known related skills for '{skill}'. Search for the skill name itself."
    return f"Evidence for '{skill}' may appear as: " + ", ".join(related)


@tool
def calculate_experience(periods: list[ExperiencePeriod]) -> str:
    """Compute total experience from job periods, counting overlapping months once.

    Pass every relevant period from the resume. Always use this tool for
    "N+ years of experience" requirements instead of doing the math yourself.
    """
    try:
        months = total_experience_months([(p.start, p.end) for p in periods])
    except ValueError as exc:
        return f"Could not compute experience: {exc}"
    return f"Total: {months} months ({months / 12:.1f} years)."


ALL_TOOLS = [search_resume, related_skills, calculate_experience]
