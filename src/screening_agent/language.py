"""Pick the report language from the job description (Portuguese or English).

A small stopword count is enough to tell these two languages apart, and it runs in code:
the same job description always gives the same language, with no extra LLM call.
"""

import re
from typing import Literal

Language = Literal["pt", "en"]

LANGUAGE_NAMES: dict[Language, str] = {"pt": "Brazilian Portuguese", "en": "English"}

# Words that are frequent in one language and rare in the other ("a", "as" and "no" are
# left out because they are common in both).
_PT = {
    "de", "da", "do", "das", "dos", "para", "com", "em", "uma", "um", "não", "que", "os",
    "na", "nas", "nos", "e", "é", "ou", "experiência", "conhecimento", "vaga", "requisitos",
    "desejável", "diferenciais", "você", "sua", "seu", "como", "mais", "por",
}  # fmt: skip
_EN = {
    "the", "and", "of", "to", "with", "in", "for", "an", "or", "is", "are", "be",
    "experience", "you", "we", "our", "will", "your", "skills", "years", "plus", "on",
}  # fmt: skip
_WORD = re.compile(r"[a-zà-ÿ]+")


def detect_language(text: str) -> Language:
    words = _WORD.findall(text.lower())
    pt = sum(word in _PT for word in words)
    en = sum(word in _EN for word in words)
    return "pt" if pt > en else "en"
