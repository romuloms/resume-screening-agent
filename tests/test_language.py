import pytest

from screening_agent.language import detect_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Procuramos uma pessoa engenheira com experiência em Python e APIs de IA.", "pt"),
        ("Requisitos: domínio de Python; desejável conhecimento de AWS ou Azure.", "pt"),
        ("We are looking for an engineer with experience in Python and AI APIs.", "en"),
        ("Strong Python skills and 3+ years of experience with cloud platforms.", "en"),
    ],
)
def test_detects_portuguese_and_english(text, expected):
    assert detect_language(text) == expected


def test_defaults_to_english_when_unclear():
    assert detect_language("Python, FastAPI, AWS") == "en"
