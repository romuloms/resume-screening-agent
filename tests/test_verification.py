from screening_agent.schemas import RequirementAssessment, Status
from screening_agent.verification import quote_is_grounded, verify_assessments


def test_exact_and_slightly_different_quotes_are_grounded(sample_resume):
    assert quote_is_grounded("Built FastAPI services for an internal LLM assistant", sample_resume)
    assert quote_is_grounded("built fastapi services for an internal LLM-assistant", sample_resume)


def test_quote_with_ellipsis_checks_each_part(sample_resume):
    assert quote_is_grounded("Built FastAPI services ... used by 500 employees", sample_resume)


def test_invented_quote_is_not_grounded(sample_resume):
    assert not quote_is_grounded(
        "Led a team of 20 engineers building Kubernetes operators", sample_resume
    )


def test_unsupported_claim_becomes_unverified(sample_resume):
    claims = [
        RequirementAssessment(
            requirement_id="k8s",
            status=Status.MET,
            evidence_quotes=["5 years running Kubernetes in production"],
            reasoning="x",
        ),
        RequirementAssessment(requirement_id="go", status=Status.MISSING, reasoning="x"),
    ]
    k8s, go = verify_assessments(claims, sample_resume)
    assert k8s.status == Status.UNVERIFIED and k8s.grounded is False
    assert go.status == Status.MISSING and go.grounded is None


def test_invented_quote_is_dropped_without_cancelling_real_ones(sample_resume):
    claim = RequirementAssessment(
        requirement_id="years",
        status=Status.MET,
        evidence_quotes=["Senior Backend Engineer, Acme Corp", "Backend Engineer, Kubernetes Inc"],
        reasoning="x",
    )
    result = verify_assessments([claim], sample_resume)[0]
    assert result.status == Status.MET and result.grounded is True
    assert result.evidence_quotes == ["Senior Backend Engineer, Acme Corp"]
    assert result.rejected_quotes == ["Backend Engineer, Kubernetes Inc"]


def test_claim_with_only_invented_quotes_is_unverified(sample_resume):
    claim = RequirementAssessment(
        requirement_id="k8s",
        status=Status.PARTIAL,
        evidence_quotes=["Ran Kubernetes clusters", "Certified Kubernetes Administrator"],
        reasoning="x",
    )
    result = verify_assessments([claim], sample_resume)[0]
    assert result.status == Status.UNVERIFIED and result.grounded is False
    assert result.evidence_quotes == [] and len(result.rejected_quotes) == 2


def test_rewritten_skills_line_is_rejected():
    # Real case: the model reordered a skills line and invented its label.
    resume = "LLM: OpenAI • LangChain • Tool Calling • RAG • LLM Evaluation • Prompt Engineering"
    assert quote_is_grounded("Tool Calling • RAG • LLM Evaluation • Prompt Engineering", resume)
    assert not quote_is_grounded(
        "Skills: Tool Calling • RAG • Prompt Engineering • LLM Evaluation", resume
    )


def test_quotes_from_separate_lines_are_grounded_one_by_one(sample_resume):
    claim = RequirementAssessment(
        requirement_id="years",
        status=Status.MET,
        evidence_quotes=["Senior Backend Engineer, Acme Corp", "Backend Engineer, Beta Inc"],
        reasoning="x",
    )
    assert verify_assessments([claim], sample_resume)[0].grounded is True


LISTED = "SKILLS\nPython, LangGraph, AWS\nEnglish (fluent)\n\nEXPERIENCE\n- Built APIs in Python.\n"


def _verify_met(resume, *quotes):
    claim = RequirementAssessment(
        requirement_id="x", status=Status.MET, evidence_quotes=list(quotes), reasoning="x"
    )
    return verify_assessments([claim], resume)[0]


def test_skills_list_alone_is_at_most_partial():
    for resume in (
        LISTED,
        LISTED.replace("SKILLS", "Skills").replace("EXPERIENCE", "Experience"),
        LISTED.replace("SKILLS\n", "Skills: "),
        LISTED.replace("SKILLS", "COMPETÊNCIAS").replace("EXPERIENCE", "EXPERIÊNCIA PROFISSIONAL"),
    ):
        result = _verify_met(resume, "Python, LangGraph, AWS")
        assert result.status == Status.PARTIAL and result.only_in_skills_list


def test_described_use_next_to_the_list_keeps_met():
    for quotes in (["Python, LangGraph, AWS", "Built APIs in Python."], ["Python"]):
        result = _verify_met(LISTED, *quotes)
        assert result.status == Status.MET and not result.only_in_skills_list
    title_case = LISTED.replace("SKILLS", "Skills").replace("EXPERIENCE", "Experience")
    assert _verify_met(title_case, "Built APIs in Python.").status == Status.MET


def test_spoken_language_in_the_skills_list_keeps_met():
    assert _verify_met(LISTED, "English (fluent)").status == Status.MET
