from screening_agent.schemas import (
    Priority,
    Recommendation,
    Requirement,
    RequirementAssessment,
    Status,
)
from screening_agent.scoring import compute_score, recommend

REQS = [
    Requirement(id="python", description="Python", priority=Priority.MUST_HAVE),
    Requirement(id="aws", description="AWS", priority=Priority.MUST_HAVE),
    Requirement(id="rag", description="RAG", priority=Priority.NICE_TO_HAVE),
]


def _a(req_id, status):
    return RequirementAssessment(requirement_id=req_id, status=status, reasoning="x")


def test_score_weights_must_haves_double():
    assessments = [_a("python", Status.MET), _a("aws", Status.PARTIAL), _a("rag", Status.MISSING)]
    # (2*1 + 2*0.5 + 1*0) / 5 = 60%
    assert compute_score(REQS, assessments) == 60.0


def test_all_met_advances():
    assessments = [_a(r.id, Status.MET) for r in REQS]
    assert recommend(REQS, assessments, compute_score(REQS, assessments)) == Recommendation.ADVANCE


def test_two_missing_must_haves_is_not_a_fit():
    assessments = [_a("python", Status.MISSING), _a("aws", Status.MISSING), _a("rag", Status.MET)]
    assert (
        recommend(REQS, assessments, compute_score(REQS, assessments)) == Recommendation.NOT_A_FIT
    )


def test_unverified_must_have_forces_human_review():
    assessments = [_a("python", Status.MET), _a("aws", Status.UNVERIFIED), _a("rag", Status.MET)]
    assert recommend(REQS, assessments, 100.0) == Recommendation.HUMAN_REVIEW


def test_missing_assessment_forces_human_review():
    assert recommend(REQS, [_a("python", Status.MET)], 100.0) == Recommendation.HUMAN_REVIEW
