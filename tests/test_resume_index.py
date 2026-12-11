from screening_agent.resume_index import ResumeIndex, split_into_chunks


def test_chunks_keep_section_and_bullets(sample_resume):
    chunks = split_into_chunks(sample_resume)
    fastapi = next(c for c in chunks if "FastAPI" in c.text)
    assert fastapi.section == "Experience"
    assert fastapi.text.startswith("Built FastAPI services")


def test_search_ranks_relevant_bullet_first(sample_resume):
    results = ResumeIndex(sample_resume).search("AWS S3 deploy")
    assert "AWS" in results[0].text


def test_search_returns_nothing_for_unknown_terms(sample_resume):
    assert ResumeIndex(sample_resume).search("haskell") == []
