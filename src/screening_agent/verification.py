"""Grounding check: every quote the model cites must actually exist in the resume.

This is the main guard against hallucinated evidence. It runs in plain code after the
LLM step, so it works even if the model was manipulated by text inside the resume.
"""

import re
from difflib import SequenceMatcher

from screening_agent.resume_index import without_skills_section
from screening_agent.schemas import RequirementAssessment, Status

_TRANSLATE = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
_FUZZY_THRESHOLD = 0.9


def _normalize(text: str) -> str:
    text = text.translate(_TRANSLATE).lower()
    text = re.sub(r"[•▸*]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fragment_in_text(fragment: str, text: str) -> bool:
    if not fragment:
        return True
    if fragment in text:
        return True
    # Tolerate tiny differences (punctuation, a dropped word) with a sliding window.
    frag_words, words = fragment.split(), text.split()
    size = len(frag_words)
    for start in range(0, max(len(words) - size, 0) + 1):
        window = " ".join(words[start : start + size])
        if SequenceMatcher(None, fragment, window).ratio() >= _FUZZY_THRESHOLD:
            return True
    return False


def quote_is_grounded(quote: str, resume: str) -> bool:
    text = _normalize(resume)
    # Models often shorten quotes with an ellipsis: check each part separately.
    fragments = [_normalize(part) for part in re.split(r"\.\.\.|…", quote)]
    fragments = [f for f in fragments if f]
    return bool(fragments) and all(_fragment_in_text(f, text) for f in fragments)


def verify_assessments(
    assessments: list[RequirementAssessment], resume: str
) -> list[RequirementAssessment]:
    """Keep the quotes found in the resume and move the others to `rejected_quotes`.

    A rejected quote never counts as evidence, but it does not cancel the real quotes next
    to it: a claim only becomes UNVERIFIED when none of its quotes is in the resume.

    A claim whose only evidence is the skills list is capped at PARTIAL. The prompt says so
    too, but the model sometimes ignores it, and that lets keyword stuffing through.
    """
    described = without_skills_section(resume)
    verified = []
    for item in assessments:
        if item.status in (Status.MET, Status.PARTIAL):
            kept, rejected = [], []
            for quote in item.evidence_quotes:
                (kept if quote_is_grounded(quote, resume) else rejected).append(quote)
            grounded = bool(kept)
            only_listed = grounded and not any(quote_is_grounded(q, described) for q in kept)
            status = Status.PARTIAL if only_listed else item.status
            item = item.model_copy(
                update={
                    "evidence_quotes": kept,
                    "rejected_quotes": rejected,
                    "grounded": grounded,
                    "only_in_skills_list": only_listed,
                    "status": status if grounded else Status.UNVERIFIED,
                }
            )
        verified.append(item)
    return verified
