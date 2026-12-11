"""Tiny keyword search over one resume.

A resume is a few hundred words, so a vector database would be overkill. Each bullet or
paragraph becomes a chunk tagged with its section heading, and chunks are ranked with BM25.
Keyword search also suits this domain: skills are exact terms ("FastAPI", "S3"), which
embeddings tend to blur.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[\w#+.]+", re.UNICODE)
_BULLET = re.compile(r"^\s*(?:[-*•▸]|\d+[.)])\s+")


def tokenize(text: str) -> list[str]:
    return [t.strip(".").lower() for t in _TOKEN.findall(text) if t.strip(".")]


@dataclass(frozen=True)
class Chunk:
    section: str
    text: str


def _is_heading(line: str) -> bool:
    stripped = line.strip().rstrip(":")
    if not stripped or _BULLET.match(line):
        return False
    if line.lstrip().startswith("#"):
        return True
    letters = [c for c in stripped if c.isalpha()]
    short = len(stripped.split()) <= 5
    return short and (line.strip().endswith(":") or (letters and stripped.isupper()))


def split_into_chunks(resume: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "General"
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            chunks.append(Chunk(section, " ".join(paragraph)))
            paragraph.clear()

    for line in resume.splitlines():
        if not line.strip():
            flush()
        elif _is_heading(line):
            flush()
            section = line.strip().lstrip("#").strip().rstrip(":").title()
        elif _BULLET.match(line):
            flush()
            paragraph.append(_BULLET.sub("", line).strip())
        else:
            paragraph.append(line.strip())
    flush()
    return chunks


class ResumeIndex:
    def __init__(self, resume: str, k1: float = 1.5, b: float = 0.75):
        self.chunks = split_into_chunks(resume)
        self._docs = [tokenize(f"{c.section} {c.text}") for c in self.chunks]
        self._k1, self._b = k1, b
        self._avg_len = sum(map(len, self._docs)) / max(len(self._docs), 1)
        doc_freq = Counter(term for doc in self._docs for term in set(doc))
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def _score(self, query_terms: list[str], doc: list[str]) -> float:
        tf = Counter(doc)
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            freq = tf[term]
            norm = 1 - self._b + self._b * len(doc) / self._avg_len
            score += self._idf[term] * freq * (self._k1 + 1) / (freq + self._k1 * norm)
        return score

    def search(self, query: str, top_k: int = 3) -> list[Chunk]:
        terms = tokenize(query)
        scored = [(self._score(terms, doc), i) for i, doc in enumerate(self._docs)]
        ranked = sorted((s for s in scored if s[0] > 0), reverse=True)
        return [self.chunks[i] for _, i in ranked[:top_k]]
