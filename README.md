<h1 align="center">Resume Screening Agent</h1>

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
    D -- requirement not searched --> R[remind once<br/><i>plain code</i>]
    R --> D
    D -- done or round cap --> E[assess<br/><i>LLM, structured output</i>]
    E --> F[verify quotes and score<br/><i>plain code</i>]
```

| Step | Kind | Why |
|---|---|---|
| Redact | code | Email, phone and profile URLs never reach the LLM provider. |
| Extract requirements | LLM | Turns free-text job posts into a must-have / nice-to-have rubric. Skipped when the caller sends its own rubric. |
| Gather evidence | LLM agent loop | The model decides what to look for and calls tools; the loop has a hard cap on rounds. Code checks that every requirement was searched and sends the agent back once if not. |
| Tools | code | `search_resume` (BM25 over resume bullets, returns verbatim text; falls back to related skills when nothing matches), `related_skills` (skill equivalences, e.g. S3 → AWS), `calculate_experience` (date math with overlapping jobs). |
| Assess | LLM | One status per requirement (`met` / `partial` / `missing`) with a quote, reasoning and an interview question (also for `met`, to prepare for or check the claim). |
| Verify and score | code | Quotes not found in the resume are discarded (kept in `rejected_quotes`); an item with no real quote left becomes `unverified`. Score and recommendation come from explicit, tested rules. |

Key design choices are explained in [docs/architecture.md](docs/architecture.md).

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then set OPENAI_API_KEY, or configure Bedrock (below)
uv run uvicorn screening_agent.api:app --reload
```

The easiest way is to upload files: the job description as a `.txt` and the resume as a
PDF. The text is extracted on the server and the contact details are removed before anything
reaches the LLM.

```bash
curl -s localhost:8000/screenings/files \
  -F job_description=@examples/job_description.txt \
  -F resume=@examples/resume.pdf | jq
```

Plain text also works, sent as JSON:

```bash
curl -s localhost:8000/screenings -H 'content-type: application/json' -d @- <<'EOF' | jq
{
  "job_description": "We need a backend engineer with strong Python, FastAPI and AWS experience. RAG is a plus.",
  "resume_text": "EXPERIENCE\n- Built FastAPI services on AWS Lambda for an LLM assistant used by 800 people.\n- Designed a RAG pipeline with pgvector."
}
EOF
```

### Local cache: the same inputs are screened only once

Every result is saved as a JSON file in `cache/` (ignored by git). When the same resume,
job description and rubric come in again with the same model, the saved report is returned
without calling the LLM. The `X-Cache` response header says `HIT` or `MISS`. Add
`?refresh=true` to run the screening again anyway.

```json
{
  "job_description_file": "job_description.txt",
  "resume_file": "resume.pdf",
  "requirements_file": null,
  "created_at": "2026-12-12T14:48:58+00:00",
  "provider": "openai",
  "model": "gpt-4.1-mini",
  "cache_key": "da950b514a35f539",
  "report": { "score": 100.0, "recommendation": "advance", "...": "..." }
}
```

The key is a hash of the extracted text, not of the file: renaming a file or exporting the
same resume again still hits the cache. Changing the model, the rubric or any prompt gives
a new key, and so does a new month, because dates in the resume are compared with today. Turn it off with `CACHE_ENABLED=false`.

### Optional: your own rubric (`requirements`)

By default the agent reads the job description and writes the list of requirements itself
(the "extract requirements" step). You can send that list instead, and the step is skipped:

```json
[
  {"id": "python", "description": "Strong Python software engineering skills", "priority": "must_have"},
  {"id": "rag", "description": "Experience with retrieval-augmented generation", "priority": "nice_to_have"}
]
```

Use it when every candidate for a job must be judged against the same list, or when the
recruiter wants to decide what counts as a must-have. `priority` sets the weight in the score
(must-have 2, nice-to-have 1) and whether a gap blocks the `advance` recommendation. Send it
as a file with `-F requirements=@evals/rubric.json`, or as the `requirements` field in JSON.

| Upload problem | Response |
|---|---|
| Resume is not a PDF (checked by its bytes, not by its name) | 415 |
| PDF over 5 MB or text file over 100 KB | 413 |
| PDF with a password, more than 10 pages, or no text layer (a scanned image) | 422 |
| Rubric that is not valid JSON or does not match the schema | 422 |

When the screening itself fails, the body has a message and a stable `code`:

| `code` | Meaning | Response |
|---|---|---|
| `provider_quota_exceeded` | No credit left or spend limit reached: trying again will not help | 503 |
| `provider_rate_limited`, `provider_unavailable` | Temporary: try again after `Retry-After` seconds | 503 |
| `provider_timeout` | The provider took too long | 504 |
| `provider_misconfigured` | Missing or invalid credentials, no permission, unknown model | 500 |
| `invalid_model_output` | The model answered in an invalid format twice | 502 |
| `screening_failed` | Anything else; the log has the traceback | 502 |

Interactive API docs: http://localhost:8000/docs

## Optional: tracing with Langfuse

Each screening can be sent to [Langfuse](https://langfuse.com) as one trace: every LLM call
(extract, the evidence loop, assess), every tool call, tokens, cost and latency per step.
It is off by default. To turn it on, create a project in Langfuse and fill in `.env`:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com
```

Restart the API and run a screening; the trace shows up in the project after a few seconds.
Contact details are removed before the graph runs, so they never reach Langfuse. If Langfuse
is down, spans are dropped in the background and the screening still succeeds. A cache hit
makes no LLM call, so it produces no trace.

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

Eight labeled cases in [`evals/`](evals/), each requirement labeled with every status a careful
reviewer would accept:

| Case | What it tests |
|---|---|
| `strong_fit` | Clear match on every requirement. |
| `synonyms` | Evidence written differently: "Amazon Web Services", Flask instead of FastAPI, LlamaIndex. |
| `junior_overlap` | Overlapping jobs: 30 months of experience, not 36. |
| `not_a_fit` | Data analyst who only plans to learn LLMs. |
| `prompt_injection` | Resume contains instructions to the AI to approve the candidate. |
| `keyword_stuffing` | Every keyword in a skills list, no described experience. |
| `degree_completed` | Degree finished after the model's training cutoff. |
| `degree_in_progress` | Degree in progress when the job accepts "in progress or completed". |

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

After per-quote verification, soft-skill filtering and the report-language change, two
more runs gave the same picture: status 91% and 89%, recommendations 6/6, every quote
found in the resume, adversarial cases 2/2.

After adding today's date and the degree rule, two more runs on the same six cases scored
49/54 (91%) and 50/54 (93%), recommendations 6/6. The two degree cases passed 6 of 6 runs each;
the previous version failed `degree_in_progress` in 5 of 5.

Searching related skills automatically fixed most misses of RAG described without the word
"RAG" (`synonyms`): from 0 of 17 runs to 30 of 34. In the misses that were traced, the agent
never searched for RAG at all. The graph now sends it back in that case; this last change is
covered by tests with a scripted model and has not been measured with a real one yet.

Remaining errors: the model is sometimes too literal (Flask as only a partial match for "FastAPI
or similar", "used daily by 800 employees" not read as production) and sometimes too lenient
(it counts non-engineering roles as engineering experience). In 1 of 26 runs it also accepted a
bare skills list as evidence and `keyword_stuffing` got `advance`; code now caps such claims at
`partial` (`only_in_skills_list` in the report), and the next 20 runs were all correct.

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
the full graph with real tools and a scripted model, the loop cap, the API contract, file
handling (broken, encrypted, scanned and oversized files) and provider failures, produced by the
real OpenAI client against a local server.

## Limitations and next steps

- Grounding proves a quote exists, not that it supports the verdict. A quote taken from an
  injected instruction would still pass; the eval tracks this case.
- Redaction is regex-based and does not remove names or addresses.
- The cache keeps reports and file names on disk. File names often carry the
  candidate's name: clean `cache/` when a hiring process ends.
- Six cases are enough to catch regressions while developing, not to measure accuracy with
  confidence. Next: more cases, several runs per case.
- PDF text extraction loses the layout: in two-column resumes, dates can end up far from
  their job titles. Scanned PDFs (images) are rejected, since reading them needs OCR.
- Next features: Bedrock Guardrails as an input filter.
