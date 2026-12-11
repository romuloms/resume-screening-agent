from screening_agent.skills import related_skills


def test_parent_skill_lists_children():
    assert "s3" in related_skills("AWS")


def test_child_skill_points_back_to_parent():
    assert "aws" in related_skills("S3")


def test_unknown_skill_returns_empty():
    assert related_skills("cobol") == []
