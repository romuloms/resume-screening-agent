import json
from datetime import date

from screening_agent.cache import ScreeningCache, cache_key
from screening_agent.schemas import Priority, Recommendation, Requirement, ScreeningReport

JD, RESUME = "Python engineer needed.", "Built Python services."
RUBRIC = [Requirement(id="python", description="Python", priority=Priority.MUST_HAVE)]


def _key(**changes):
    args = {
        "job_description": JD,
        "resume_text": RESUME,
        "requirements": None,
        "provider": "openai",
        "model": "gpt-4.1-mini",
    } | changes
    return cache_key(**args)


def _report(score=80.0):
    return ScreeningReport(
        score=score,
        recommendation=Recommendation.ADVANCE,
        summary="ok",
        assessments=[],
        requirements=[],
        redacted_fields=0,
    )


def _put(cache, key, resume_file="cv.pdf", job_file="job.txt", score=80.0):
    return cache.put(
        key,
        _report(score),
        job_description_file=job_file,
        resume_file=resume_file,
        requirements_file=None,
        provider="openai",
        model="gpt-4.1-mini",
    )


def test_whitespace_differences_give_the_same_key():
    assert _key() == _key(resume_text="Built   Python\r\nservices.\n")


def test_anything_that_changes_the_result_changes_the_key():
    base = _key()
    assert base != _key(resume_text="Built Go services.")
    assert base != _key(job_description="Go engineer needed.")
    assert base != _key(requirements=RUBRIC)
    assert base != _key(model="gpt-4.1")
    assert base != _key(provider="bedrock")


def test_results_expire_when_the_month_changes():
    august = _key(today=date(2026, 8, 1))
    assert august == _key(today=date(2026, 8, 31))
    assert august != _key(today=date(2026, 9, 1))


def test_round_trip(tmp_path):
    cache = ScreeningCache(tmp_path)
    key = _key()
    assert cache.get(key) is None
    _put(cache, key)
    assert cache.get(key) == _report()


def test_file_names_from_the_client_cannot_escape_the_folder(tmp_path):
    cache = ScreeningCache(tmp_path / "cache")
    path = _put(cache, _key(), resume_file="../../etc/passwd", job_file="..\\vaga final.txt")
    assert path.parent == tmp_path / "cache"
    assert "/" not in path.name and ".." not in path.name
    assert json.loads(path.read_text())["resume_file"] == "../../etc/passwd"  # kept as data


def test_same_inputs_under_new_names_keep_a_single_file(tmp_path):
    cache = ScreeningCache(tmp_path)
    key = _key()
    _put(cache, key, resume_file="cv_old.pdf")
    _put(cache, key, resume_file="cv_new.pdf", score=90.0)
    [path] = tmp_path.glob("*.json")
    assert path.name.startswith("cv_new__") and cache.get(key).score == 90.0


def test_broken_file_is_a_miss(tmp_path):
    cache = ScreeningCache(tmp_path)
    key = _key()
    (tmp_path / f"cv__job__{key}.json").write_text("{not json")
    assert cache.get(key) is None
