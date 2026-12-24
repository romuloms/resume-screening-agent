from screening_agent.tools import search_resume

RESUME = """EXPERIENCE

- Indexed documents with pgvector embeddings to ground answers.
- Maintained the customer database.
"""


def _search(query):
    return search_resume.func(query=query, requirement_id="x", state={"resume_text": RESUME})


def test_search_falls_back_to_related_terms():
    result = _search("retrieval-augmented generation RAG")
    assert "pgvector embeddings" in result
    # "vector database" is a related term, but "database" alone is not evidence of it.
    assert "customer database" not in result


def test_related_terms_are_not_offered_for_part_of_a_query():
    # Only "RAG" is a known skill here: its lines would look like evidence of evaluation.
    assert "pgvector" not in _search("evaluate RAG quality")


def test_empty_search_does_not_read_as_absence():
    assert "not evidence of absence" in _search("COBOL")


def test_direct_match_does_not_add_related_terms():
    assert _search("customer database") == "[Experience] Maintained the customer database."
