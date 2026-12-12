"""Turn per-requirement statuses into a score and a recommendation.

Kept out of the LLM on purpose: the rules are explicit, testable and the same for every
candidate. The model judges each requirement; code makes the final call.
"""

from screening_agent.schemas import (
    Priority,
    Recommendation,
    Requirement,
    RequirementAssessment,
    Status,
)

PRIORITY_WEIGHT = {Priority.MUST_HAVE: 2.0, Priority.NICE_TO_HAVE: 1.0}
STATUS_CREDIT = {Status.MET: 1.0, Status.PARTIAL: 0.5, Status.MISSING: 0.0, Status.UNVERIFIED: 0.0}

ADVANCE_THRESHOLD = 70.0
NOT_A_FIT_THRESHOLD = 40.0


def compute_score(
    requirements: list[Requirement], assessments: list[RequirementAssessment]
) -> float:
    by_id = {a.requirement_id: a for a in assessments}
    total = earned = 0.0
    for req in requirements:
        weight = PRIORITY_WEIGHT[req.priority]
        total += weight
        assessment = by_id.get(req.id)
        if assessment:
            earned += weight * STATUS_CREDIT[assessment.status]
    return round(100 * earned / total, 1) if total else 0.0


def recommend(
    requirements: list[Requirement], assessments: list[RequirementAssessment], score: float
) -> Recommendation:
    by_id = {a.requirement_id: a for a in assessments}
    must_haves = [by_id.get(r.id) for r in requirements if r.priority == Priority.MUST_HAVE]

    if any(a is None or a.status == Status.UNVERIFIED for a in must_haves):
        # Missing assessment or unsupported evidence: a person has to look.
        return Recommendation.HUMAN_REVIEW
    missing = sum(a.status == Status.MISSING for a in must_haves)
    if missing >= 2 or score < NOT_A_FIT_THRESHOLD:
        return Recommendation.NOT_A_FIT
    if missing == 0 and score >= ADVANCE_THRESHOLD:
        return Recommendation.ADVANCE
    return Recommendation.HUMAN_REVIEW


_SUMMARY = {
    "en": {
        "head": "Score {score:.0f}/100, {met} of {total} must-have requirements fully met. "
        "Recommendation: {recommendation}.",
        "unverified": " {n} requirement(s) had no supporting quote found in the resume.",
        "rejected": " {n} quote(s) not found in the resume were discarded.",
        Recommendation.ADVANCE: "advance",
        Recommendation.HUMAN_REVIEW: "human review",
        Recommendation.NOT_A_FIT: "not a fit",
    },
    "pt": {
        "head": "Nota {score:.0f}/100, {met} de {total} requisitos obrigatórios totalmente "
        "atendidos. Recomendação: {recommendation}.",
        "unverified": " {n} requisito(s) sem nenhuma citação encontrada no currículo.",
        "rejected": " {n} citação(ões) não encontrada(s) no currículo foram descartadas.",
        Recommendation.ADVANCE: "avançar",
        Recommendation.HUMAN_REVIEW: "revisão humana",
        Recommendation.NOT_A_FIT: "não aderente",
    },
}


def summarize(
    requirements: list[Requirement],
    assessments: list[RequirementAssessment],
    score: float,
    recommendation: Recommendation,
    language: str = "en",
) -> str:
    words = _SUMMARY.get(language, _SUMMARY["en"])
    by_id = {a.requirement_id: a for a in assessments}
    must = [r for r in requirements if r.priority == Priority.MUST_HAVE]
    met = sum(1 for r in must if by_id.get(r.id) and by_id[r.id].status == Status.MET)
    unverified = sum(1 for a in assessments if a.status == Status.UNVERIFIED)
    rejected = sum(len(a.rejected_quotes) for a in assessments)
    text = words["head"].format(
        score=score, met=met, total=len(must), recommendation=words[recommendation]
    )
    if unverified:
        text += words["unverified"].format(n=unverified)
    if rejected:
        text += words["rejected"].format(n=rejected)
    return text
