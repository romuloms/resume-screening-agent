"""Remove contact details before the resume reaches the LLM.

The model does not need an email, phone number or profile URL to judge skills, and
sending less personal data to a third-party API is the safer default.
This is intentionally simple (regex-based); it does not detect names or addresses.
"""

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[URL]", re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S+", re.IGNORECASE)),
    ("[PHONE]", re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")),
]


def redact_contact_info(text: str) -> tuple[str, int]:
    """Return the redacted text and how many values were replaced."""
    total = 0
    for placeholder, pattern in _PATTERNS:
        text, count = pattern.subn(placeholder, text)
        total += count
    return text, total
