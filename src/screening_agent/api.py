import json
import logging
import time
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from screening_agent.config import get_settings
from screening_agent.documents import (
    MAX_PDF_BYTES,
    MAX_TEXT_BYTES,
    DocumentError,
    decode_text_file,
    extract_text_from_pdf,
)
from screening_agent.graph import build_graph
from screening_agent.llm import get_chat_model
from screening_agent.schemas import Requirement, ScreeningReport

logger = logging.getLogger("screening_agent")

app = FastAPI(
    title="Resume Screening Agent",
    description="Screens a resume against a job description with grounded, auditable evidence.",
    version="0.2.0",
)

_RUBRIC = TypeAdapter(list[Requirement])


class ScreeningRequest(BaseModel):
    # Size limits bound cost and reduce the room for prompt-stuffing attacks.
    job_description: str = Field(min_length=50, max_length=20_000)
    resume_text: str = Field(min_length=50, max_length=30_000)
    requirements: list[Requirement] | None = Field(
        default=None,
        max_length=15,
        description="Optional rubric. When given, requirement extraction is skipped.",
    )


@lru_cache
def get_graph():
    settings = get_settings()
    return build_graph(get_chat_model(settings), max_tool_rounds=settings.max_tool_rounds)


async def _run_screening(request: ScreeningRequest, graph) -> ScreeningReport:
    state = {"job_description": request.job_description, "resume_text": request.resume_text}
    if request.requirements:
        state["requirements"] = request.requirements

    started = time.perf_counter()
    try:
        result = await graph.ainvoke(state)
    except Exception as exc:
        # Provider errors (auth, throttling, invalid output after retries) end up here.
        logger.exception("Screening failed")
        raise HTTPException(
            status_code=502, detail="The screening could not be completed."
        ) from exc

    report: ScreeningReport = result["report"]
    logger.info(
        "screening done in %.1fs: score=%s recommendation=%s",
        time.perf_counter() - started,
        report.score,
        report.recommendation.value,
    )
    return report


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    # Read one byte past the limit so an oversized file is detected without loading it all.
    return await upload.read(limit + 1)


def _validation_error(exc: ValidationError) -> HTTPException:
    # include_input=False: never echo the resume text back in an error message.
    errors = exc.errors(include_input=False, include_url=False)
    return HTTPException(status_code=422, detail=jsonable_encoder(errors))


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "provider": settings.llm_provider, "model": settings.llm_model}


@app.post("/screenings", response_model=ScreeningReport)
async def create_screening(
    request: ScreeningRequest, graph: Annotated[object, Depends(get_graph)]
) -> ScreeningReport:
    """Screen plain text sent as JSON (used by scripts and the evaluation suite)."""
    return await _run_screening(request, graph)


@app.post("/screenings/files", response_model=ScreeningReport)
async def create_screening_from_files(
    graph: Annotated[object, Depends(get_graph)],
    job_description: Annotated[
        UploadFile, File(description="Job description as a plain text file (.txt).")
    ],
    resume: Annotated[UploadFile, File(description="Resume as a PDF with selectable text.")],
    requirements: Annotated[
        UploadFile | None,
        File(description="Optional rubric: a JSON file with a list of requirements."),
    ] = None,
) -> ScreeningReport:
    """Screen uploaded files: the text is extracted here, then the same graph runs."""
    try:
        job_text = decode_text_file(await _read_limited(job_description, MAX_TEXT_BYTES))
        pdf_bytes = await _read_limited(resume, MAX_PDF_BYTES)
        # PDF parsing is CPU-bound: run it off the event loop so other requests keep flowing.
        resume_text = await run_in_threadpool(extract_text_from_pdf, pdf_bytes)
        rubric = None
        if requirements is not None:
            raw = await _read_limited(requirements, MAX_TEXT_BYTES)
            rubric = _RUBRIC.validate_python(json.loads(decode_text_file(raw)))
    except DocumentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="The rubric is not valid JSON.") from exc
    except ValidationError as exc:
        raise _validation_error(exc) from exc

    try:
        request = ScreeningRequest(
            job_description=job_text, resume_text=resume_text, requirements=rubric
        )
    except ValidationError as exc:
        raise _validation_error(exc) from exc
    return await _run_screening(request, graph)
