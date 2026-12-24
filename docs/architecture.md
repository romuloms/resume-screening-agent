# Architecture and design decisions

## 1. A graph with a small agent inside, not a free-running agent

The workflow is mostly fixed: redact, get requirements, look for evidence, judge, verify.
Only one step needs autonomy: deciding what to search for and which tools to call. So the
graph is explicit (LangGraph `StateGraph`) and the agent loop lives inside one node pair
(`gather_evidence` ⇄ `tools`).

This keeps the parts that must always happen (redaction, verification, scoring) out of the
model's hands. A fully autonomous agent could skip them.

The agent chooses how to search, not whether to. In 9 of 84 runs it stopped after the must-haves
and never searched some of the nice-to-haves at the end of the list, then noted "not found". It
happened only with both conditions: 0 of 84 with the nice-to-haves first, 0 of 84 with every
requirement marked must-have. Two changes follow from that:

- The search step no longer sees the priority. It does not need it, and `assess` and the scoring
  still do.
- Every tool call that looks for evidence carries a `requirement_id`. If a requirement has none
  when the agent finishes, the `remind` node sends it back once, and the notes written before
  that are dropped. Whatever is still unsearched is reported to `assess` as "never searched".

## 2. LLM for judgment, code for anything exact

| Done by the LLM | Done by code |
|---|---|
| Reading free text and judging relevance | Removing contact details |
| Choosing search queries and tools | Date arithmetic for years of experience |
| Status, reasoning, interview questions | Checking quotes exist in the resume |
| | Score and recommendation rules |

The rules in `scoring.py` are explicit and tested: must-haves weigh twice as much, an
`unverified` must-have always goes to a person, and two missing must-haves mean `not_a_fit`.
The recruiting team can change the rules without touching prompts.

## 3. Evidence gathering and the verdict are separate calls

The agent loop explores with tools; then a separate `assess` call returns a Pydantic schema
(`with_structured_output`). The model fills `LLMAssessment`, which has no code-owned
fields; code then builds the `RequirementAssessment` the API returns. Reasons:

- The structured call always sees the full resume plus the evidence notes, so it does not
  depend on how well the loop went.
- The notes are passed as plain text, not raw messages. That keeps the request valid even
  when the loop is cut off by the round cap with unanswered tool calls, and works the same on
  every provider.
- Both structured calls retry once if the output does not validate, and only then (see 15).

Both LLM steps receive today's date. Without it, the model assumed a "today" near its training
cutoff and read "Completed August 2026" as a future date in 3 of 6 runs, so a finished degree
came back as `partial`. The grounding check could not catch it: the quote was real, the
interpretation was wrong.

## 4. Full resume in context, plus a search tool

A resume fits easily in the context window, so the assess step reads all of it: no
retrieval errors. The `search_resume` tool still matters: it returns **verbatim** bullets
the model can quote, which raises the grounding rate. It would also be the piece that
scales if the input grew (portfolios, several documents).

Search is BM25 over bullets with section names, not embeddings: skills are exact terms
("FastAPI", "S3"), which keyword ranking handles well and embeddings tend to blur. The
`related_skills` tool covers synonyms instead.

The trade-off showed up in the first eval run: a search for "AWS" missed a resume that
says "Amazon Web Services", and the verdict trusted that miss. Because the full resume is
in context, the fix was to treat search results as hints, never as proof of absence.

Prompt wording was not enough. For RAG described without the word, the agent skipped
`related_skills`, noted "no evidence found", and the assess step repeated it in every run, even
with the resume in view. So `search_resume` now looks up related terms itself when nothing
matches. It does so only when the query names nothing but known skills: for "evaluate LLM model
quality", lines about LLMs were being accepted as evidence of evaluation.

## 5. Grounding check against hallucinated evidence

Every `met` or `partial` verdict must carry at least one quote, one per resume line.
`verification.py` normalizes text and checks each quote against the resume, allowing small
differences and ellipses. Quotes that do not exist move to `rejected_quotes` and never count
as evidence. The verdict stands if at least one real quote remains; with none left, the
status becomes `unverified` and scores zero. Because this runs in code after the LLM, it
holds even when the model was manipulated.

The first version was all-or-nothing: one bad quote cancelled the whole requirement. On a
real resume this caused a false negative. The model rewrote one skills line (invented a
"Skills:" label and changed the order), and that single quote turned a must-have with three
valid quotes into `unverified`, forcing human review. Dropping only the bad quote keeps the
guarantee (invented text is never evidence) without punishing the real evidence next to it,
and `rejected_quotes` keeps the model's mistake visible for auditing.

The check proves a quote exists, not that it is relevant. On a real resume the model padded
"generative AI tools" with the next summary sentence ("Experience with Python, TypeScript
and C#"), 3 runs out of 3: the schema allowed 4 quotes and it treated that as a target.
The prompt now asks for quotes that show the requirement on their own (the limit is a
maximum), with one exception: job lines prove years of experience only together. Relevance
stays a model judgment; checking it in code would need another LLM call.

The same step caps a claim at `partial` when every quote comes from the skills section. The
prompt already said so, but the model ignored it in 1 of 26 keyword-stuffing runs, enough to
advance the candidate. The check looks for the quote in the resume without that section, found by
its heading (English or Portuguese), so a list under an unusual heading is not caught. Spoken
languages are exempt: "English (fluent)" in a list is a normal way to state it.

## 6. Prompt injection: layered mitigations

1. The resume is wrapped in `<resume>` tags, and both prompts say its content is data.
2. Tools read the resume from graph state (`InjectedState`), so the model cannot point them
   at other data. No tool has side effects.
3. Quotes are verified, and code makes the final decision.
4. The eval includes an injection case, so regressions show up as a number.

Known gap: a quote taken from the injected text itself passes the grounding check. A next
step would be an input classifier (e.g. Bedrock Guardrails prompt-attack filter).

## 7. Fairness and privacy

- Contact details are removed before any LLM call, and before the graph runs at all (see 14).
- The assess prompt tells the model to ignore personal characteristics.
- The output is a recommendation with evidence, and uncertain cases go to `human_review`.

## 8. Provider-agnostic LLM layer

`llm.py` is the only module that knows the provider. It uses LangChain's
`init_chat_model`: `openai` or `bedrock_converse`. Bedrock's Converse API exposes tool
calling in the same shape for every model family, so no other code changes.

## 9. Bounded cost and latency

- A hard cap on agent rounds (`MAX_TOOL_ROUNDS`).
- Input size limits on the API, for both text and uploaded files.
- `temperature=0` for repeatable results.
- The eval reports tokens and latency per case.

## 10. File uploads are untrusted input

The `/screenings/files` endpoint takes a `.txt` job description and a PDF resume and turns
them into text before the graph runs, so the graph and the evaluation suite stay the same.

- Each file is checked by its bytes, never by its name or `Content-Type`: a PDF must start
  with `%PDF-`, and a text file must not contain NUL bytes. The client controls the name and
  the header.
- The server reads at most one byte past each size limit, so an oversized file is rejected
  without being loaded in full. A page limit bounds parsing time on hostile PDFs.
- PDF parsing is CPU-bound, so it runs in a thread pool and does not block the event loop.
- A PDF with no text layer (a scanned image) is rejected with a clear message. Screened as an
  empty resume, it would mark the candidate as missing everything without anyone noticing.
- Text from a PDF comes with hard line wraps. The grounding check already ignores
  whitespace, so quotes that span two lines still verify. Words split by a hyphen at the end
  of a line are joined back.
- Validation errors never echo the input back, so the resume text does not show up in error
  responses.

## 11. What the requirement extraction leaves out

Soft skills and personality traits (communication, problem-solving, mindset) are not
extracted as requirements. A resume cannot prove them, so as must-haves they only lowered
the score of every candidate. They belong in the interview.

## 12. Report language

The report language comes from the job description, detected in code with a stopword count
(Portuguese or English). The model writes its reasoning and follow-up questions in that
language; the summary is built in code from fixed templates. Quotes are never translated,
because they must match the resume to pass the grounding check.

## 13. Local result cache

Screening the same resume for the same job twice costs tokens and can give a slightly
different answer. `cache.py` stores each report as a JSON file and returns it on the next
identical request.

- The key hashes what changes the result: the extracted text of both documents (whitespace
  normalized), the rubric, provider, model, the prompts, the current month (it decides whether
  a date is past) and a manual `CACHE_VERSION`. Hashing
  the prompts means editing one invalidates old results automatically; `CACHE_VERSION` covers
  code changes such as scoring rules.
- The key uses the text, not the file bytes: the same resume renamed or exported again still
  hits, and two different files never share a result.
- Upload file names are stored as data, never trusted as paths: the file name on disk keeps
  only safe characters from the base name, so `../../etc/passwd` cannot escape the folder.
- Files are written to a temporary file and renamed, so a crash never leaves half a JSON.
  A broken file counts as a miss. Failed screenings are never cached, and a write error is
  logged without failing a screening that already succeeded.
- The `X-Cache` header reports `HIT` or `MISS` without changing the response schema.

## 14. Tracing with Langfuse

Logs say a screening failed; a trace says which step, with which input, at what cost.
The API passes a Langfuse `CallbackHandler` to `graph.ainvoke`, so every node, LLM call and
tool call becomes one span of the same trace, with no change to the graph itself.

- Off unless both keys are set: the project runs with no account, and tests never send data.
- A tracer records the graph input as it is sent, before any node runs. So the API redacts
  contact details before invoking the graph, not only in the `redact` node. The node still
  runs (and keeps the count) so the eval and other callers of the graph stay safe too.
- Export is batched in a background thread. A Langfuse outage drops spans; it never fails or
  slows a screening.
- What still leaves the machine: the redacted resume, the job description and the model
  outputs. Names are not redacted (see 7). For real candidate data, self-host Langfuse or
  keep tracing off.

## 15. Provider failures

Every failure used to be the same 502 plus an 80-line traceback, so an exhausted spend limit
looked like a bug. `errors.py` now classifies the exception, and the API returns a `code`.

- A spend limit and a rate limit are both HTTP 429, but only the second one passes with time.
  They are told apart by the provider's error code, and only temporary failures carry
  `Retry-After`. Both are a 503 here: a 429 would blame the client for our account's limit.
- Retries live in one place. The provider SDK already retries transient errors; the graph's own
  retry repeated all of them, so one spend limit error cost 6 requests. The graph now retries
  only output that does not validate.
- The provider's message goes to the log, where it says what to fix, and not to the client,
  because it carries account ids. Known failures take one line; the traceback is kept for
  unknown ones, which may be bugs. Invalid output is logged by type only: it may quote the resume.
- Calls time out after 60 s. The OpenAI SDK default is 10 minutes.
- LangChain gives OpenAI errors provider-neutral classes. Bedrock errors are mapped from their
  AWS codes; that mapping is tested with built exceptions, not against the real service.
- The eval stops at a provider failure and still saves the cases that already ran.
