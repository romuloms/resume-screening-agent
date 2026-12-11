import logging
import time
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from screening_agent.config import get_settings
from screening_agent.graph import build_graph
from screening_agent.llm import get_chat_model
from screening_agent.schemas import Requirement, ScreeningReport

logger = logging.getLogger("screening_agent")

app = FastAPI(
    title="Resume Screening Agent",
    description="Screens a resume against a job description with grounded, auditable evidence.",
    version="0.1.0",
)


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


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {"status": "ok", "provider": settings.llm_provider, "model": settings.llm_model}


@app.post("/screenings", response_model=ScreeningReport)
async def create_screening(
    request: ScreeningRequest, graph: Annotated[object, Depends(get_graph)]
) -> ScreeningReport:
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
