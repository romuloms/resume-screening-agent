from screening_agent.skills import related_skills


def test_parent_skill_lists_children():
    assert "s3" in related_skills("AWS")


def test_child_skill_points_back_to_parent():
    assert "aws" in related_skills("S3")


def test_unknown_skill_returns_empty():
    assert related_skills("cobol") == []


def test_multi_word_input_merges_lookups():
    related = related_skills("AWS GCP Azure cloud")
    assert "amazon web services" in related and "bigquery" in related
    assert "aws" not in related  # terms already in the input are not repeated


def test_multi_word_skills_are_found_inside_a_phrase():
    for text in ("vector database", "Experience with retrieval-augmented generation (RAG)"):
        assert "embeddings" in related_skills(text)
    assert "dynamodb" in related_skills("Amazon Web Services")


def test_longest_known_skill_wins():
    assert "claude" not in related_skills("Azure OpenAI")  # not also a lookup for "openai"


def test_skills_inside_other_words_do_not_match():
    assert related_skills("storage") == []  # contains "rag"
