from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Priority(StrEnum):
    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"


class Status(StrEnum):
    MET = "met"
    PARTIAL = "partial"
    MISSING = "missing"
    # Set by code, never by the model: the model claimed evidence that is not in the resume.
    UNVERIFIED = "unverified"


class Recommendation(StrEnum):
    ADVANCE = "advance"
    HUMAN_REVIEW = "human_review"
    NOT_A_FIT = "not_a_fit"


class Requirement(BaseModel):
    id: str = Field(description="Short snake_case identifier, e.g. 'python' or 'aws'.")
    description: str = Field(description="The requirement as stated in the job description.")
    priority: Priority


class RequirementList(BaseModel):
    requirements: list[Requirement]


class LLMAssessment(BaseModel):
    """What the model is asked to fill in. Code-owned fields are deliberately absent."""

    requirement_id: str
    status: Literal["met", "partial", "missing"]
    evidence_quotes: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="Up to 4 short spans (max 25 words each) copied verbatim from the resume, "
        "each one showing this requirement on its own. Use one quote per resume line. "
        "Empty when the requirement is missing.",
    )
    reasoning: str = Field(description="One or two sentences explaining the status.")
    follow_up_question: str | None = Field(
        default=None,
        description="Interview question for every status: dig into the quoted experience when "
        "met, probe the gap when partial or missing.",
    )


class AssessmentList(BaseModel):
    assessments: list[LLMAssessment]


class RequirementAssessment(BaseModel):
    """An assessment after code checks. This is what the API returns."""

    requirement_id: str
    status: Status
    evidence_quotes: list[str] = Field(default_factory=list)
    reasoning: str
    follow_up_question: str | None = None
    grounded: bool | None = Field(
        default=None,
        description="Set by code for met/partial items: whether at least one quote exists in "
        "the resume. Quotes that do not exist are moved to rejected_quotes.",
    )
    rejected_quotes: list[str] = Field(
        default_factory=list,
        description="Set by code: quotes the model cited that are not in the resume. They are "
        "never used as evidence and are kept here for auditing.",
    )
    only_in_skills_list: bool = Field(
        default=False,
        description="Set by code: every quote comes from a skills list, with no described use, "
        "so the status is at most partial whatever the reasoning says.",
    )


class ScreeningReport(BaseModel):
    score: float = Field(description="0-100, weighted by requirement priority.")
    recommendation: Recommendation
    summary: str
    assessments: list[RequirementAssessment]
    requirements: list[Requirement]
    redacted_fields: int = Field(
        description="How many contact details were removed before the LLM saw the resume."
    )
