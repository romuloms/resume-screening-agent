"""Local cache of screening results, so the same inputs never pay for the LLM twice.

The key is a hash of everything that changes the result: the job description and resume
TEXT (not the file bytes, so a renamed or re-exported file with the same text still hits),
the rubric, the provider and model, the prompts, and the current month (it decides whether a
date is past and how long a current job has lasted). Editing a prompt or switching models
therefore starts a fresh cache instead of returning stale answers. Bump CACHE_VERSION when
code outside the prompts (scoring, verification) changes what a result means.

Each result is one JSON file. The source file names come first, then the report.
"""

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import ValidationError

from screening_agent import prompts
from screening_agent.schemas import Requirement, ScreeningReport

logger = logging.getLogger("screening_agent")

CACHE_VERSION = "3"
_KEY_LENGTH = 16  # hex characters kept in the file name; collisions are negligible
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

_PROMPTS_FINGERPRINT = hashlib.sha256(
    (
        prompts.EXTRACT_REQUIREMENTS
        + prompts.GATHER_EVIDENCE
        + prompts.REMIND_UNSEARCHED
        + prompts.ASSESS
    ).encode()
).hexdigest()


def _normalize(text: str) -> str:
    # Whitespace-only differences (a trailing newline, Windows line endings) give the same key.
    return " ".join(text.split())


def cache_key(
    job_description: str,
    resume_text: str,
    requirements: list[Requirement] | None,
    provider: str,
    model: str,
    today: date | None = None,
) -> str:
    payload = {
        "version": CACHE_VERSION,
        "prompts": _PROMPTS_FINGERPRINT,
        "month": f"{today or date.today():%Y-%m}",
        "provider": provider,
        "model": model,
        "job_description": _normalize(job_description),
        "resume": _normalize(resume_text),
        "requirements": [r.model_dump(mode="json") for r in requirements or []],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:_KEY_LENGTH]


def _safe_stem(file_name: str | None) -> str:
    # Upload names come from the client: keep only the base name and safe characters, so a
    # name like "../../etc/passwd" can never choose where the file is written.
    if not file_name:
        return "text"
    stem = _UNSAFE.sub("_", Path(file_name).stem).strip("._")
    return stem[:40] or "file"


class ScreeningCache:
    def __init__(self, directory: Path):
        self.directory = directory

    def get(self, key: str) -> ScreeningReport | None:
        for path in self.directory.glob(f"*__{key}.json"):
            try:
                return ScreeningReport.model_validate(json.loads(path.read_text())["report"])
            except (OSError, KeyError, json.JSONDecodeError, ValidationError):
                # A broken or outdated file is treated as a miss and overwritten later.
                logger.warning("Ignoring unreadable cache file %s", path.name)
        return None

    def put(
        self,
        key: str,
        report: ScreeningReport,
        *,
        job_description_file: str | None,
        resume_file: str | None,
        requirements_file: str | None,
        provider: str,
        model: str,
    ) -> Path:
        document = {
            # Source file names first, as asked; None when the text was sent as JSON.
            "job_description_file": job_description_file,
            "resume_file": resume_file,
            "requirements_file": requirements_file,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "provider": provider,
            "model": model,
            "cache_key": key,
            "report": report.model_dump(mode="json"),
        }
        name = f"{_safe_stem(resume_file)}__{_safe_stem(job_description_file)}__{key}.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        for old in self.directory.glob(f"*__{key}.json"):
            old.unlink(missing_ok=True)  # same inputs under other names: keep one file
        # Write to a temporary file and rename it, so a crash never leaves half a JSON file.
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(document, f, ensure_ascii=False, indent=2)
        path = self.directory / name
        os.replace(tmp, path)
        return path
