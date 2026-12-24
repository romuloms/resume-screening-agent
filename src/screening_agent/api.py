import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from langfuse.langchain import CallbackHandler
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from screening_agent.cache import ScreeningCache, cache_key
from screening_agent.config import get_settings
from screening_agent.documents import (
    MAX_PDF_BYTES,
    MAX_TEXT_BYTES,
    DocumentError,
    decode_text_file,
    extract_text_from_pdf,
)
from screening_agent.errors import (
    INVALID_OUTPUT,
    MISCONFIGURED,
    UNEXPECTED,
    ScreeningError,
    classify_failure,
)
from screening_agent.graph import build_graph
from screening_agent.llm import get_chat_model
from screening_agent.redaction import redact_contact_info
from screening_agent.schemas import Requirement, ScreeningReport

logger = logging.getLogger("screening_agent")
# Uvicorn configures only its own loggers; without a handler, INFO from ours is dropped.
# Only this logger, so libraries (httpx...) stay at their default WARNING.
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
logger.addHandler(_handler)

app = FastAPI(
    title="Resume Screening Agent",
    description="Screens a resume against a job description with grounded, auditable evidence.",
    version="0.2.0",
)

_RUBRIC = TypeAdapter(list[Requirement])


class ErrorResponse(BaseModel):
    detail: str
    code: str = Field(description="Stable identifier of the failure, for clients to act on.")


# Shown in /docs.
_FAILURES = {
    500: {"model": ErrorResponse, "description": "The AI provider is not configured correctly."},
    502: {"model": ErrorResponse, "description": "Invalid model output, or unexpected failure."},
    503: {"model": ErrorResponse, "description": "Provider out of quota, limited or down."},
    504: {"model": ErrorResponse, "description": "The AI provider timed out."},
}


@app.exception_handler(ScreeningError)
async def _screening_error(_: Request, exc: ScreeningError) -> JSONResponse:
    failure = exc.failure
    headers = {"Retry-After": str(failure.retry_after)} if failure.retry_after else None
    body = ErrorResponse(detail=failure.detail, code=failure.code)
    return JSONResponse(body.model_dump(), status_code=failure.status, headers=headers)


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
    try:
        llm = get_chat_model(settings)
    except Exception as exc:  # each provider raises its own type for a missing key or region
        logger.error("Could not create the model client: %s", exc)
        raise ScreeningError(MISCONFIGURED) from exc
    return build_graph(llm, max_tool_rounds=settings.max_tool_rounds)


@lru_cache
def get_cache() -> ScreeningCache | None:
    settings = get_settings()
    return ScreeningCache(Path(settings.cache_dir)) if settings.cache_enabled else None


@lru_cache
def get_callbacks() -> list:
    """Langfuse tracing, on only when both keys are set (the SDK reads them from the env)."""
    get_settings()  # loads .env into the environment
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        return [CallbackHandler()]
    return []


GraphDep = Annotated[object, Depends(get_graph)]
CacheDep = Annotated[ScreeningCache | None, Depends(get_cache)]
RefreshQuery = Annotated[
    bool, Query(description="Ignore a cached result and run the screening again.")
]


async def _screen_with_cache(
    request: ScreeningRequest,
    graph,
    cache: ScreeningCache | None,
    response: Response,
    *,
    refresh: bool,
    files: dict[str, str | None],
) -> ScreeningReport:
    """Return a cached report for the same inputs, or run the graph and store the result."""
    if cache is None:
        return await _run_screening(request, graph)

    settings = get_settings()
    key = cache_key(
        request.job_description,
        request.resume_text,
        request.requirements,
        settings.llm_provider,
        settings.llm_model,
    )
    if not refresh and (cached := cache.get(key)) is not None:
        response.headers["X-Cache"] = "HIT"
        logger.info("cache hit %s: no LLM call", key)
        return cached

    report = await _run_screening(request, graph)  # failures raise and are never cached
    try:
        cache.put(
            key,
            report,
            **files,
            provider=settings.llm_provider,
            model=settings.llm_model,
        )
    except OSError:
        # The screening succeeded: a full disk or a permission problem should not fail it.
        logger.exception("Could not write the cache file")
    response.headers["X-Cache"] = "MISS"
    return report


async def _run_screening(request: ScreeningRequest, graph) -> ScreeningReport:
    # Redact here, not only in the graph: a tracer records the graph input as sent.
    resume_text, redacted = redact_contact_info(request.resume_text)
    state = {
        "job_description": request.job_description,
        "resume_text": resume_text,
        "redacted_fields": redacted,
    }
    if request.requirements:
        state["requirements"] = request.requirements

    started = time.perf_counter()
    try:
        result = await graph.ainvoke(state, config={"callbacks": get_callbacks()})
    except Exception as exc:
        failure = classify_failure(exc)
        if failure is None:  # maybe a bug of ours: keep the traceback
            logger.exception("Screening failed")
            raise ScreeningError(UNEXPECTED) from exc
        # The provider message says what to fix. Invalid output may quote the resume: only its type.
        reason = type(exc).__name__ if failure is INVALID_OUTPUT else exc
        logger.error("Screening failed: %s (%s)", failure.code, reason)
        raise ScreeningError(failure) from exc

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


@app.post("/screenings", response_model=ScreeningReport, responses=_FAILURES)
async def create_screening(
    request: ScreeningRequest,
    graph: GraphDep,
    cache: CacheDep,
    response: Response,
    refresh: RefreshQuery = False,
) -> ScreeningReport:
    """Screen plain text sent as JSON."""
    no_files = {"job_description_file": None, "resume_file": None, "requirements_file": None}
    return await _screen_with_cache(
        request, graph, cache, response, refresh=refresh, files=no_files
    )


@app.post("/screenings/files", response_model=ScreeningReport, responses=_FAILURES)
async def create_screening_from_files(
    graph: GraphDep,
    cache: CacheDep,
    response: Response,
    job_description: Annotated[
        UploadFile, File(description="Job description as a plain text file (.txt).")
    ],
    resume: Annotated[UploadFile, File(description="Resume as a PDF with selectable text.")],
    requirements: Annotated[
        UploadFile | None,
        File(description="Optional rubric: a JSON file with a list of requirements."),
    ] = None,
    refresh: RefreshQuery = False,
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
    files = {
        "job_description_file": job_description.filename,
        "resume_file": resume.filename,
        "requirements_file": requirements.filename if requirements else None,
    }
    return await _screen_with_cache(request, graph, cache, response, refresh=refresh, files=files)
