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
from screening_agent.resume_index import Chunk, ResumeIndex, tokenize
from screening_agent.skills import known_skills
from screening_agent.skills import related_skills as lookup_related_skills

# The tools do not use it: the graph reads it from the calls to see what was never searched.
RequirementId = Annotated[str, Field(description="Id of the requirement this call is for.")]


class ExperiencePeriod(BaseModel):
    start: str = Field(description="Start month as YYYY-MM.")
    end: str = Field(description="End month as YYYY-MM, or 'present'.")


def _format(chunks: list[Chunk]) -> str:
    return "\n".join(f"[{chunk.section}] {chunk.text}" for chunk in chunks)


@tool
def search_resume(
    query: str, requirement_id: RequirementId, state: Annotated[dict, InjectedState]
) -> str:
    """Search the candidate's resume and return the most relevant verbatim bullets.

    Use short keyword queries such as "FastAPI production API" or "AWS S3".
    Copy evidence quotes exactly from these results.
    """
    # The resume comes from graph state, not from the model, so the model cannot
    # point the search at a different document.
    index = ResumeIndex(state["resume_text"])
    if results := index.search(query, top_k=3):
        return _format(results)
    # Look up the synonyms here: the model often skips related_skills and then reports the
    # skill as absent, and the assess step trusts that note. Only when the query names nothing
    # but known skills: for "evaluate LLM quality", lines about LLMs would pass as evaluation.
    named = {w for k in known_skills(query) for w in tokenize(k)}
    if set(tokenize(query)) <= named and (
        results := index.find_phrases(lookup_related_skills(query))
    ):
        return (
            f"Lines with terms related to '{query}'. "
            f"Judge the work they describe, not the wording:\n{_format(results)}"
        )
    return (
        f"No line shares a word with '{query}'. This is not evidence of absence: the resume may "
        "describe it in other words. Read the resume before concluding."
    )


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
def calculate_experience(periods: list[ExperiencePeriod], requirement_id: RequirementId) -> str:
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
