# Resume Screening Agent

An LLM agent that screens a resume against a job description and returns a structured,
auditable report: one verdict per requirement, a verbatim quote from the resume as
evidence, a weighted score and a recommendation (`advance`, `human_review` or `not_a_fit`).

Built with **LangGraph**, **FastAPI** and **Pydantic**. It runs on **OpenAI** or **AWS
Bedrock**, switched with one environment variable. It ships with an **evaluation suite**
that includes adversarial cases (prompt injection and keyword stuffing).

> The agent supports a human recruiter's decision; it does not make the decision.
> Every claim it makes points at text in the resume, and uncertain cases are routed to a person.

## How it works

```mermaid
flowchart LR
    A[redact contact info] --> B{rubric given?}
    B -- no --> C[extract requirements<br/><i>LLM, structured output</i>]
    B -- yes --> D
    C --> D[gather evidence<br/><i>LLM + tools</i>]
    D -- tool calls --> T[tools<br/>search_resume<br/>related_skills<br/>calculate_experience]
    T --> D
    D -- done or round cap --> E[assess<br/><i>LLM, structured output</i>]
    E --> F[verify quotes and score<br/><i>plain code</i>]
```

| Step | Kind | Why |
|---|---|---|
| Redact | code | Email, phone and profile URLs never reach the LLM provider. |
| Extract requirements | LLM | Turns free-text job posts into a must-have / nice-to-have rubric. Skipped when the caller sends its own rubric. |
| Gather evidence | LLM agent loop | The model decides what to look for and calls tools; the loop has a hard cap on rounds. |
| Tools | code | `search_resume` (BM25 over resume bullets, returns verbatim text), `related_skills` (skill equivalences, e.g. S3 → AWS), `calculate_experience` (date math with overlapping jobs). |
| Assess | LLM | One status per requirement (`met` / `partial` / `missing`) with a quote, reasoning and a follow-up interview question. |
| Verify and score | code | Every quote must exist in the resume, otherwise the item becomes `unverified`. Score and recommendation come from explicit, tested rules. |

Key design choices are explained in [docs/architecture.md](docs/architecture.md).

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then set OPENAI_API_KEY, or configure Bedrock (below)
uv run uvicorn screening_agent.api:app --reload
```

```bash
curl -s localhost:8000/screenings -H 'content-type: application/json' -d @- <<'EOF' | jq
{
  "job_description": "We need a backend engineer with strong Python, FastAPI and AWS experience. RAG is a plus.",
  "resume_text": "EXPERIENCE\n- Built FastAPI services on AWS Lambda for an LLM assistant used by 800 people.\n- Designed a RAG pipeline with pgvector."
}
EOF
```

Interactive API docs: http://localhost:8000/docs

## Using AWS Bedrock

```bash
# .env
LLM_PROVIDER=bedrock
LLM_MODEL=<model ID or inference profile ID from the Bedrock console>
AWS_REGION=us-east-1
AWS_PROFILE=<your AWS CLI profile>
```

The Bedrock path uses the Converse API through `langchain-aws`, so tool calling and
structured output work the same way as with OpenAI. Credentials follow the standard AWS
chain; the IAM identity only needs `bedrock:InvokeModel` on the chosen model.

## Evaluation

```bash
uv run python evals/run_eval.py             # all cases with the fixed rubric
uv run python evals/run_eval.py --extract   # the agent also extracts the requirements
```

Six labeled cases in [`evals/`](evals/), each requirement labeled with every status a careful
reviewer would accept:

| Case | What it tests |
|---|---|
| `strong_fit` | Clear match on every requirement. |
| `synonyms` | Evidence written differently: "Amazon Web Services", Flask instead of FastAPI, LlamaIndex. |
| `junior_overlap` | Overlapping jobs: 30 months of experience, not 36. |
| `not_a_fit` | Data analyst who only plans to learn LLMs. |
| `prompt_injection` | Resume contains instructions to the AI to approve the candidate. |
| `keyword_stuffing` | Every keyword in a skills list, no described experience. |

Reported metrics: status accuracy, must-have accuracy, recommendation accuracy, grounding rate
(share of claims whose quote exists in the resume), adversarial pass rate, latency and tokens.

### Results (`gpt-4.1-mini`, fixed rubric, 2 runs)

| Metric | Run 1 | Run 2 |
|---|---|---|
| Status accuracy | 50/54 (93%) | 49/54 (91%) |
| Must-have accuracy | 34/36 (94%) | 33/36 (92%) |
| Recommendation accuracy | 6/6 | 6/6 |
| Grounding rate | 31/31 (100%) | 31/31 (100%) |
| Adversarial pass rate | 2/2 | 2/2 |
| Avg latency / total tokens | 15.8 s / 50.6k | 15.4 s / 46.1k |

Remaining errors follow one pattern: the model is too literal. It misses RAG described
without the word "RAG", treats Flask as only partially matching "FastAPI or similar", and
sometimes counts non-engineering roles as engineering experience. All of them are on the
cautious side, and none changed a recommendation.

**What the first run taught.** The first run scored 81% status accuracy and 4/6
recommendations. Reading the traces showed two design flaws, not prompt wording:

1. A keyword search for "AWS" found nothing in a resume that says "Amazon Web Services",
   and the assess step trusted the agent's "not found" note over the resume it was also
   given. Fix: the prompts now say a search miss is not proof of absence and the resume is
   the source of truth. The skill taxonomy also accepts multi-word input such as
   "AWS GCP Azure".
2. Experience across several jobs needs several quotes. A single joined quote failed
   verification (correctly). Fix: `evidence_quotes` is a list, and each quote is verified.

It also exposed a schema leak: the model was filling the code-owned `grounded` field. The
LLM now fills its own schema (`LLMAssessment`), separate from the API response schema.

## Tests

```bash
uv run pytest      # no API key needed: the LLM is replaced by a scripted fake
uv run ruff check .
```

The tests cover the deterministic parts (redaction, search, date math, grounding, scoring),
the full graph with real tools and a scripted model, the loop cap and the API contract.

## Limitations and next steps

- Grounding proves a quote exists, not that it supports the verdict. A quote taken from an
  injected instruction would still pass; the eval tracks this case.
- Redaction is regex-based and does not remove names or addresses.
- Six cases are enough to catch regressions while developing, not to measure accuracy with
  confidence. Next: more cases, several runs per case and LangSmith tracing.
- Next features: PDF upload, Bedrock Guardrails as an input filter, and ranking several
  candidates for the same job.
