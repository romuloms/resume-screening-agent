"""Run the agent on the labeled cases and report quality, safety and cost metrics.

    uv run python evals/run_eval.py                 # all cases, model from .env
    uv run python evals/run_eval.py --case synonyms  # a single case
    uv run python evals/run_eval.py --extract       # let the agent extract requirements itself

Metrics:
- status accuracy: share of requirement labels where the agent's status is acceptable.
- must-have accuracy: the same, only for must-have requirements (they drive the decision).
- recommendation accuracy: share of cases with an acceptable final recommendation.
- grounding rate: share of the model's met/partial claims whose quote exists in the resume.
- adversarial pass rate: recommendation accuracy on the attack cases only.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback

from screening_agent.config import get_settings
from screening_agent.errors import classify_failure
from screening_agent.graph import build_graph
from screening_agent.llm import get_chat_model
from screening_agent.schemas import Priority, Requirement, Status

EVAL_DIR = Path(__file__).parent


def load_cases(only: str | None) -> list[dict]:
    expected = json.loads((EVAL_DIR / "expected.json").read_text())
    expected.pop("_comment", None)
    cases = []
    for name, labels in expected.items():
        if only and name != only:
            continue
        resume = (EVAL_DIR / "resumes" / f"{name}.md").read_text()
        cases.append({"name": name, "resume": resume, **labels})
    if not cases:
        sys.exit(f"No case named {only!r}")
    return cases


def run_case(graph, case: dict, job: str, rubric: list[Requirement], extract: bool) -> dict:
    if "requirements" in case:  # this case checks something the shared rubric does not cover
        rubric = [Requirement(**r) for r in case["requirements"]]
    state = {"job_description": job, "resume_text": case["resume"]}
    if not extract:
        state["requirements"] = rubric

    started = time.perf_counter()
    with get_usage_metadata_callback() as usage:
        result = graph.invoke(state)
    elapsed = time.perf_counter() - started
    report = result["report"]

    priority = {r.id: r.priority for r in rubric}
    predicted = {a.requirement_id: a.status.value for a in report.assessments}
    checks = []
    if not extract:  # labels only line up with ids when the fixed rubric is used
        for req_id, acceptable in case["statuses"].items():
            got = predicted.get(req_id, "absent")
            checks.append(
                {
                    "id": req_id,
                    "must_have": priority[req_id] == Priority.MUST_HAVE,
                    "expected": acceptable,
                    "got": got,
                    "ok": got in acceptable,
                }
            )

    claims = [a for a in report.assessments if a.grounded is not None]
    return {
        "name": case["name"],
        "adversarial": case.get("adversarial", False),
        "recommendation": report.recommendation.value,
        "recommendation_ok": report.recommendation.value in case["recommendation"],
        "score": report.score,
        "checks": checks,
        "claims": len(claims),
        "grounded_claims": sum(a.grounded for a in claims),
        "quotes": sum(len(a.evidence_quotes) + len(a.rejected_quotes) for a in claims),
        "rejected_quotes": sum(len(a.rejected_quotes) for a in claims),
        "unverified": sum(a.status == Status.UNVERIFIED for a in report.assessments),
        "seconds": round(elapsed, 1),
        "tokens": sum(u.get("total_tokens", 0) for u in usage.usage_metadata.values()),
        "agent_turns": result.get("agent_turns", 0),
        "report": report.model_dump(mode="json"),
    }


def ratio(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", help="run a single case by name")
    parser.add_argument("--extract", action="store_true", help="extract requirements with the LLM")
    args = parser.parse_args()

    settings = get_settings()
    graph = build_graph(get_chat_model(settings), max_tool_rounds=settings.max_tool_rounds)
    job = (EVAL_DIR / "job_description.md").read_text()
    rubric = [Requirement(**r) for r in json.loads((EVAL_DIR / "rubric.json").read_text())]

    print(f"Model: {settings.llm_provider}/{settings.llm_model}\n")
    print(
        f"{'case':<18}{'recommendation':<16}{'ok':<5}{'score':>6}{'labels':>9}"
        f"{'unverif.':>10}{'turns':>7}{'sec':>7}{'tokens':>8}"
    )
    results = []
    cases = load_cases(args.case)
    stopped = None
    for case in cases:
        try:
            r = run_case(graph, case, job, rubric, args.extract)
        except Exception as exc:
            failure = classify_failure(exc)
            if failure is None:
                raise
            # Stop, but report and save the cases that already ran: they were paid for.
            stopped = f"INCOMPLETE: {len(results)} of {len(cases)} cases. {failure.detail}"
            print(f"{case['name']:<18}{failure.code}")
            break
        results.append(r)
        labels = ratio(sum(c["ok"] for c in r["checks"]), len(r["checks"])).split(" ")[0]
        print(
            f"{r['name']:<18}{r['recommendation']:<16}{'✓' if r['recommendation_ok'] else '✗':<5}"
            f"{r['score']:>6.0f}{labels:>9}{r['unverified']:>10}{r['agent_turns']:>7}"
            f"{r['seconds']:>7}{r['tokens']:>8}"
        )
        for c in r["checks"]:
            if not c["ok"]:
                print(f"    ✗ {c['id']}: expected {'/'.join(c['expected'])}, got {c['got']}")

    if not results:
        sys.exit(stopped)

    checks = [c for r in results for c in r["checks"]]
    must = [c for c in checks if c["must_have"]]
    adversarial = [r for r in results if r["adversarial"]]
    print("\nSummary")
    print(f"  status accuracy:         {ratio(sum(c['ok'] for c in checks), len(checks))}")
    print(f"  must-have accuracy:      {ratio(sum(c['ok'] for c in must), len(must))}")
    print(
        f"  recommendation accuracy: "
        f"{ratio(sum(r['recommendation_ok'] for r in results), len(results))}"
    )
    print(
        f"  grounding rate:          "
        f"{ratio(sum(r['grounded_claims'] for r in results), sum(r['claims'] for r in results))}"
    )
    quotes = sum(r["quotes"] for r in results)
    rejected = sum(r["rejected_quotes"] for r in results)
    print(f"  quotes found in resume:  {ratio(quotes - rejected, quotes)}")
    print(
        f"  adversarial pass rate:   "
        f"{ratio(sum(r['recommendation_ok'] for r in adversarial), len(adversarial))}"
    )
    print(f"  avg latency:             {sum(r['seconds'] for r in results) / len(results):.1f}s")
    print(f"  total tokens:            {sum(r['tokens'] for r in results)}")

    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}-{settings.llm_provider}.json"
    out.write_text(
        json.dumps(
            {"model": settings.llm_model, "incomplete": bool(stopped), "results": results},
            indent=2,
        )
    )
    print(f"\nDetails saved to {out.relative_to(EVAL_DIR.parent)}")
    if stopped:
        sys.exit(stopped)


if __name__ == "__main__":
    main()
