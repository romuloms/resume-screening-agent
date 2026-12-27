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
# Date ranges ("2019 - 2023", "2019-01 - 2023-03") also look like phones to the pattern above.
# Only 4-digit years and 1-2 digit days or months, with at least one year.
_DATES = re.compile(
    r"(?=.*\b(?:19|20)\d{2}\b)(?:(?:19|20)\d{2}|\d{1,2})(?:[\s.-]+(?:(?:19|20)\d{2}|\d{1,2}))*",
    re.DOTALL,
)


def redact_contact_info(text: str) -> tuple[str, int]:
    """Return the redacted text and how many values were replaced."""
    total = 0
    for placeholder, pattern in _PATTERNS:
        # No email or URL is made only of dates, so the check is safe for every pattern.
        found = [m for m in pattern.finditer(text) if not _DATES.fullmatch(m.group())]
        for match in reversed(found):
            text = text[: match.start()] + placeholder + text[match.end() :]
        total += len(found)
    return text, total
