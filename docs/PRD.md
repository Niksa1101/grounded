# PRD — Grounded

> **Grounded** (working name) — a question-answering service over the FastAPI documentation that returns
> strictly typed, cited answers and proves its quality with a measurable evaluation harness gated in CI.

| | |
|---|---|
| Status | Phases 0–5 done. **The MVP is complete (2026-10-12):** the demo is live at `https://grounded-alpha.vercel.app` (another Vercel account since 2026-10-23, §12), and all four exit criteria of Phase 5 pass ([closeout](runbooks/mvp-closeout.md)). **Phase 6 done (2026-10-14):** `hybrid_rerank` rows are in both baselines, the lift is reported (nDCG@5 0.665 to 0.807, n = 25) and the degradation path is tested; rerank stays off in the demo ([§9](#phase-6--re-ranking-with-measured-lift), [§12](#12-assumptions-and-open-items)). **Phase 7 done (2026-10-15):** `/v1/ask` generates through the provider router, so a simulated 429 on Gemini is answered by Groq and the breaker skips Gemini until its reset, and the fallback rate is in `request_logs` and in the log lines. Nothing has been measured against live Groq or a real Gemini 429; the deployed demo has the fallback configured since 2026-10-23 ([§9](#phase-7--multi-provider-fallback--circuit-breaker), [§12](#12-assumptions-and-open-items)). **Phase 8 done (2026-12-01):** the public metrics dashboard is live, it shows p50/p95 per stage and shadow cost per 1k questions, and the calibration table is in the README; the live numbers come from one small manual session and include undiagnosed errors ([§9](#phase-8--observability-dashboard-cost-calibration), [§12](#12-assumptions-and-open-items)) |
| Owner / Author | probniprobic4@gmail.com |
| Last updated | 2026-12-01 |
| Related | [Tech.md](Tech.md) · [DB.md](DB.md) · [../AGENTS.md](../AGENTS.md) · [../README.md](../README.md) |

---

## 1. Summary

Grounded answers developer questions about FastAPI using Retrieval-Augmented Generation (RAG) over a
frozen snapshot of the official FastAPI docs. Every answer is a validated Pydantic object with per-claim
citations that link to the exact docs section, a status (`answered | partial | insufficient_context`) and
per-claim confidence. Quality is measured with a golden set, retrieval metrics (Recall@k, MRR, nDCG) and
generation metrics (faithfulness, correctness, refusal accuracy). Regressions are blocked in CI.

The whole system runs on free tiers (Neon, Vercel, Gemini, Groq, Cohere trial).
Cost is reported as *shadow cost* (what it would cost at paid list prices).

## 2. Problem & motivation

**For users (FastAPI developers):** keyword search on docs sites misses questions phrased differently
from the docs. Generic chatbots answer from stale memory with no sources. Developers need short,
correct answers with code and a link to the exact section they can verify.

**For the Author (primary driver):** learning and portfolio. The project must demonstrate, in a way a
recruiter or interviewer can verify in minutes:

1. RAG done properly (hybrid retrieval, fusion, re-ranking, measured lift).
2. Structured outputs (schema-enforced generation, validation, retries, citation integrity).
3. Evals as system design (golden set, metrics, LLM-as-judge with measured agreement, CI quality gate).
4. Production thinking on a zero budget (fallbacks, rate limits, caching, observability, cost, privacy).

The architecture must not block a later path to real users (auth, paid tiers, more corpora).

## 3. Goals and non-goals

### Goals
- G1. Cited, schema-valid answers to FastAPI questions via a public web demo.
- G2. A reproducible eval table with at least 3 metrics and real numbers, comparing no-RAG vs retrieval variants.
- G3. A CI gate that blocks a PR on a measured quality regression.
- G4. Honest engineering documentation: architecture, cost, latency, failure modes, limitations.
- G5. The Author can explain and defend every core component in an interview.

### Non-goals (for this project)
- Multi-turn conversation (single question → single answer; the UI may *display* history only).
- Streaming responses.
- Multiple corpora or multiple FastAPI versions at once.
- User accounts, login, or billing.
- Non-English questions or answers.
- Agentic tool use, web search, or code execution.
- Using LangChain, LlamaIndex, LiteLLM, or Instructor (the mechanics are the point of the project).

## 4. Users and use cases

| Persona | Need | Primary surface |
|---|---|---|
| FastAPI developer | "How do I do X?" answered correctly with code and a link | `/` ask page |
| Recruiter / interviewer | See in < 5 min that it works, is measured and is engineered | README, live demo, `/metrics`, PR history |
| Author (operator) | Change prompts or retrieval safely; see quality/cost/latency impact | CI eval comments, dashboard, logs |

### Core use cases
- UC1. Ask a how-to question ("How do I add a background task after returning a response?") → answer with code + citations.
- UC2. Ask a factual question ("What status code does `HTTPException` default to?") → short answer + citation.
- UC3. Ask a question spanning multiple sections (dependencies + security) → answer citing several sections.
- UC4. Ask something the docs do not cover ("How do I configure Django middleware?") → explicit `insufficient_context`, no invented answer.
- UC5. Open a citation → land on the exact section of fastapi.tiangolo.com.
- UC6. Author opens a PR changing the prompt → CI posts an eval diff table and blocks the merge if quality regressed.

## 5. Corpus definition

| Property | Value |
|---|---|
| Source | `fastapi/fastapi` GitHub repo, `docs/en/docs/**/*.md` |
| Version | One pinned git tag (latest stable release at Phase 1 start); SHA stored per index version |
| Code examples | `docs_src/` include directives are resolved to real code (one preferred variant, e.g. the newest Python version) |
| Excluded | Translations (`docs/*/` other than `en`), release notes page, sponsor/external-links pages (final list in Tech.md) |
| License | MIT (FastAPI). Attribution in README |
| Expected size | ~150–200 pages, ~2–4k chunks |

Updating the corpus is a deliberate action (new tag → new index version → golden set re-check → new baseline).
It never happens silently.

## 6. Functional requirements

IDs are referenced from Tech.md, tests and PRs.

### Ingestion
- **FR-1** A CLI command builds an index from a given FastAPI git ref: clone/checkout, parse Markdown, resolve code includes, chunk, embed, store.
- **FR-2** Chunking is header-aware (H2/H3 sections) with a max token size and overlap for long sections. Code blocks are never split. Each chunk carries its heading breadcrumb.
- **FR-3** Ingestion is idempotent: unchanged chunks (same content hash) reuse cached embeddings.
- **FR-4** Every build is recorded as an *index version* (git ref/SHA, embedding model + dim, chunking config, counts). Exactly one version is active at a time.

### Retrieval
- **FR-5** Hybrid retrieval: dense (pgvector cosine) top-20 + lexical (Postgres full-text) top-20, fused with Reciprocal Rank Fusion.
- **FR-6** Optional re-ranking (Cohere) behind a feature flag. It degrades gracefully to RRF order on error or quota exhaustion.
- **FR-7** The top 5 chunks go into the prompt. All K values are configuration, not constants in code.

### Answering
- **FR-8** `POST /v1/ask` accepts a question (max 500 chars) and returns a validated `AskResponse`.
- **FR-9** Generation uses the provider's native structured output (JSON schema). The output is always validated with Pydantic. On validation failure: one retry with error feedback, then fallback provider.
- **FR-10** Answers are decomposed into *claims*. Each claim cites chunk labels (`c1..c5`). The server rejects labels not in the retrieved set and maps valid ones to URL + anchor, title, breadcrumb and snippet. The LLM never produces URLs.
- **FR-11** Status is one of `answered | partial | insufficient_context`. For out-of-corpus questions the service refuses rather than answering from general knowledge.
- **FR-12** Per-claim confidence is computed server-side by a documented heuristic from retrieval signals, citation validity and LLM self-report. Its calibration is measured.
- **FR-13** Answers are Markdown with code blocks allowed. Target length ≤ ~250 words.
- **FR-14** Every response includes `meta`: provider, model, fallback used, cache hit, prompt version, index version, stage latencies, tokens and shadow cost.

### Resilience and protection
- **FR-15** Primary LLM is Gemini Flash, fallback is Groq. Fallback triggers on 429, 5xx or timeout, with a circuit breaker honoring `Retry-After`. Fallback is disabled in eval mode.
- **FR-16** Rate limit per client (IP hash): per-minute and per-day. There is also a global daily LLM-call budget; when exceeded, the demo returns a friendly "demo budget reached" state.
- **FR-17** Answer cache keyed by normalized question + prompt version + index version + retrieval config.
- **FR-18** The backend accepts `/v1/*` traffic only from the frontend proxy (shared secret). The real client IP is forwarded by the proxy.

### Evaluation
- **FR-19** Golden set of ~30 questions (≈25 answerable + ≈5 unanswerable). Each item has a reference answer, section-level relevance labels (graded 2/1) and a type.
- **FR-20** Retrieval eval (Python, deterministic, cached): Recall@k, MRR, nDCG@k for configs `dense`, `fts`, `hybrid`, `hybrid_rerank`.
- **FR-21** Generation eval (promptfoo with a Python provider running the real pipeline): faithfulness (per claim), answer correctness, citation precision, refusal accuracy, schema first-try validity, latency and shadow cost. Includes a `no_rag` baseline.
- **FR-22** The LLM judge runs on a different provider than the generator, with a pinned model, temperature 0 and a written rubric. Judge-vs-human agreement is measured on ≥10 verdicts and published.
- **FR-23** CI gate in two tiers. Every PR gets unit/integration tests and the retrieval eval. PRs labeled `run-eval` and pushes to `main` get the full generation eval. Quota/429-dominated runs end as **inconclusive**, not as failures. *(Since #88, 2026-10-10: the check `eval` is reported on every PR and is a required check of `main`; on a PR without the label its job is skipped, which counts as a success.)*
- **FR-24** CI posts (and updates) a PR comment with a metrics table vs baseline, Δ and ✅/❌ per threshold, and links the promptfoo report artifact.
- **FR-25** Baselines are committed files. They change only through an explicit PR.

### UI and dashboard
- **FR-26** Ask page: answer with inline citation markers `[1]`, source cards (breadcrumb, snippet, link), status badge, low-confidence hint, a collapsible debug row (latency per stage, tokens, provider, shadow cost), a privacy notice and a cold-start "waking up" state.
- **FR-27** Public `/metrics` dashboard with aggregates only: p50/p95 latency per stage, shadow cost per 1k questions, cache hit rate, fallback rate, validation failure rate, and the latest eval table. It never shows question text.

## 7. Non-functional requirements

| ID | Area | Requirement |
|---|---|---|
| NFR-1 | Latency | Warm p95 end-to-end ≤ 8 s, p50 ≤ 4 s (initial targets; cold starts excluded but measured and documented) |
| NFR-2 | Availability | Best-effort on free tiers. The backend is kept warm by a daily ping. Degraded modes (no rerank, fallback LLM, budget reached) are explicit in the UI |
| NFR-3 | Cost | $0 infrastructure. Shadow cost is computed from a dated pricing file |
| NFR-4 | Privacy | Privacy notice in UI. No raw IPs stored (HMAC hash). Question text retained ≤ 30 days. No question text on public surfaces |
| NFR-5 | Reproducibility | Pinned corpus SHA, pinned models, versioned prompts, versioned golden set, committed baselines |
| NFR-6 | Testability | Tests never call real LLM/embedding/rerank APIs. Integration tests use a real pgvector in Docker |
| NFR-7 | Security | Secrets only in env/CI secrets. Backend protected by proxy secret. No raw HTML rendering of model output |
| NFR-8 | Maintainability | Typed Python (pyright), ruff, small modules, docs updated in the same PR as behavior changes |
| NFR-9 | Accessibility | UI keyboard-navigable, sufficient contrast, citations reachable without hover |

## 8. Success metrics

Initial targets. They are confirmed or adjusted after the first baselines (Phase 1 and Phase 4) and recorded in the
baseline files. Note the granularity: with ~25 answerable questions, one question ≈ 4 percentage points.

| Metric | Definition (details in Tech.md §15) | Initial target |
|---|---|---|
| Recall@5 (hybrid) | share of grade-2 sections found in top-5 | ≥ 0.80 |
| MRR (hybrid) | 1 / rank of first grade-2 section | ≥ 0.60 |
| nDCG@5 | graded gain, section-level | ≥ 0.65 |
| Rerank lift | nDCG@5(hybrid_rerank) − nDCG@5(hybrid) | > 0, reported whatever it is |
| Faithfulness | supported claims / all claims | ≥ 0.90 |
| Answer correctness | judge vs reference answer, 0 / 0.5 / 1 | ≥ 0.75 |
| Refusal accuracy | correct refuse / not-refuse decisions | ≥ 0.90 |
| Schema first-try validity | valid on first attempt | ≥ 0.97 |
| Judge–human agreement | on ≥10 manually reviewed verdicts | reported (≥ 0.8 desired) |
| RAG value | correctness(hybrid) − correctness(no_rag) | > 0, reported |

Portfolio success means the README shows a real eval table, a live URL that works from cold, a demonstrated
blocked PR and a failure-modes section based on observed data.

## 9. Delivery phases

Phases run strictly in order. A phase is done only when its **exit criteria** are met. Each step inside a phase is a
small PR that states its eval impact.

**Ownership legend.** **A** = Author writes the code (Agent gives guidance, interfaces and test cases, and reviews).
**G** = Agent writes the code and explains it (Author reviews). See AGENTS.md §3.

Timeline: Phases 0–5 = MVP (~2 weeks). Phases 6–8 = "wow" features (week 3). Phase 9 = buffer and polish.

---

### Phase 0 — Foundations
**Goal:** a working skeleton where every later piece has a home and CI runs from day one.

| Task | Owner |
|---|---|
| Accounts & keys checklist: GitHub repo, Neon project, Google AI Studio (Gemini) key, Groq key, Cohere trial key, Vercel account | A |
| `git init`, monorepo layout (`backend/`, `frontend/`, `eval/`, `infra/`, `docs/`), `.gitignore`, `.env.example` | G |
| Backend: uv project (Python 3.12), ruff, pyright, pytest, pydantic-settings config, FastAPI app factory with lifespan, `/healthz`, `/readyz` | G |
| `infra/docker-compose.yml` with `pgvector/pgvector:0.8.6-pg17-trixie` (tag pinned) | G |
| SQL migration runner + `0001_init.sql` (full schema from DB.md) | G |
| Typer CLI entry point `grounded` (`migrate` command) | G |
| Frontend: Next.js (App Router, TypeScript strict, Tailwind, shadcn/ui) scaffold | G |
| `ci.yml`: ruff, pyright, pytest with a pgvector service container, frontend lint/typecheck/build | G |

**Exit criteria**
- `docker compose up -d db` → `uv run grounded migrate` → `uv run pytest` passes locally.
- `/readyz` returns OK against the local DB.
- CI is green on the first PR.
- All accounts exist and keys are stored in a local `.env` and GitHub secrets. They are never committed.

---

### Phase 1 — Ingestion, golden set, dense baseline
**Goal:** a real index and a way to measure retrieval before anything is optimized.

| Task | Owner |
|---|---|
| Corpus fetch: clone FastAPI at pinned tag into `.cache/corpus`, record SHA | G |
| Markdown parsing + `docs_src` include resolution (both include syntaxes, preferred variant, strip highlight params) | G |
| **Header-aware chunker** (breadcrumbs, anchors, max tokens, overlap, never split code) | **A** (delegated to G by the Author, 2026-09-26; the keep-with-next fix, review item #5, delegated again on 2026-09-29) |
| Gemini embeddings adapter (batching, `task_type`, 768 dims, L2 normalization, backoff) + SQLite embedding cache | G |
| Ingest pipeline writing `index_versions`, `documents`, `chunks`; activation | G |
| Golden set v1: Agent drafts ~50 candidate questions from random sections → Author selects, rewrites and labels 30 | A (curation) / G (drafts) |
| **Retrieval metrics** (Recall@k, MRR, nDCG@k with section matching rules) | **A** (delegated to G by the Author, 2026-09-26) |
| Retrieval eval runner + `dense` config + results JSON | G |

**Exit criteria**
- Index built from the pinned tag. Chunk count and token stats recorded in `index_versions`.
- `eval/golden/golden_set.v1.jsonl` has 30 reviewed items (≈25 answerable, ≈5 unanswerable) with types balanced.
- Unit tests for chunker and metrics (hand-computed expected values).
- `dense` baseline committed to `eval/baselines/retrieval.json`.

---

### Phase 2 — Hybrid retrieval
**Goal:** measurable lift from lexical + dense fusion. The CI retrieval gate goes live.

| Task | Owner |
|---|---|
| Lexical retrieval query (FTS with OR-semantics tsquery, `ts_rank_cd`) | **A** |
| **Hybrid SQL with RRF** (single query / CTEs, k=60, configurable K) | **A** |
| Retrieval config object + config hash | G |
| Ablation runs: `dense`, `fts`, `hybrid` | G |
| **Retrieval gate logic** (`evaluate_gate`: thresholds, tolerance, setup mismatch) | **A** |
| CI: retrieval eval job (corpus + embedding caches restored, ingest into service DB, gate vs baseline) | G |
| Gate demonstration: a deliberately bad PR (e.g. broken fusion) is blocked. Keep the screenshot | A |

**Exit criteria**
- Ablation rows `dense / fts / hybrid` in `eval/baselines/retrieval.json`.
- Hybrid ≥ dense on Recall@5 and MRR, or the reason is documented.
- The retrieval gate blocks a regression in CI (demonstrated).

---

### Phase 3 — `/ask` with structured output
**Goal:** the core product behavior end-to-end, without UI.

| Task | Owner |
|---|---|
| `LLMProvider` protocol + `GeminiProvider` (native JSON schema, usage, thinking budget config) + `FakeLLMProvider` | G |
| Pydantic schemas: `LLMAnswer`, `AskRequest`, `AskResponse` | G (Author reviews closely) |
| Prompt files (`answer_v1`) + prompt loader with version/hash | G |
| Context builder (`c1..c5` labels, source blocks) | G |
| Validation + one retry with error feedback | G |
| Citation mapping/validation and marker rewriting (`[c3]` → `[n]`) | G |
| **Confidence heuristic** (per claim, components, cap for uncited claims) | **A** |
| Refusal handling (`insufficient_context` rules) | G |
| `no_rag` mode (same schema, no context) for the baseline | G |
| Request logging (stage timers, tokens), shadow cost from `pricing.toml` | G |
| Answer cache (Postgres) | G |
| `POST /v1/ask` route + error model | G |

**Exit criteria**
- All golden-set questions return schema-valid `AskResponse` locally.
- Tests with `FakeLLMProvider` cover: invalid JSON → retry, invalid citation removal, zero valid citations → retry, refusal path, cache hit.
- Every request writes a `request_logs` row with stage latencies and shadow cost.

---

### Phase 4 — Generation eval + CI quality gate
**Goal:** the eval harness that justifies the project.

| Task | Owner |
|---|---|
| `GroqProvider` adapter (also used as judge) | G |
| Judge rubrics: faithfulness per claim, correctness vs reference (prompt files) | A + G together |
| promptfoo config: Python provider calling the pipeline in-process; configs `no_rag`, `hybrid` | G |
| Assertions: faithfulness (Python, per claim), correctness (custom Python grader through the judge module, D50), citation precision, refusal, schema validity | G |
| **Metric aggregation + generation gate logic** (thresholds, tolerance, inconclusive rule; the retrieval part is Phase 2) | **A** (delegated to G by the Author, 2026-10-08: "write it", explained line by line in the 4.08 PR) |
| `grounded eval baseline` (baseline rows written from a results file, never typed) and `grounded eval report` (the README tables from the committed baselines) | G |
| Eval mode: fallback off, temperature 0, LLM response cache (SQLite, keyed by full prompt and the adapter settings), concurrency 1, backoff on a 429 and a bounded retry of a transient 5xx | G |
| `eval.yml`: label `run-eval` + push to `main` (+ `workflow_dispatch`); PR comment with diff table; promptfoo HTML report artifact; the `eval_runs` insert on `main` ships disabled (`EVAL_RECORD_RUNS`); the check `eval` is reported on every PR and required (since #88) | G |
| Judge–human agreement tooling: a blind sample drawn from a real run with synthetic negative controls, exact agreement and Cohen's kappa | G |
| Judge–human agreement: the Author labels the sheet (20 items); agreement recorded | A |

**Exit criteria**
- Full eval runs locally and in CI. Baseline committed to `eval/baselines/generation.json` (rows `no_rag`, `hybrid`).
- A deliberately degraded prompt is blocked by the gate (demonstrated).
- A quota-limited run ends as `inconclusive` (demonstrated, or simulated with the fake provider).
- Judge agreement number recorded.

**Closed on 2026-10-10** (report with the evidence and the caveats: [4.12](../tickets/phase-4/4.12-closeout.md#closeout-report)).
All four pass. (1) The baseline is `eval/baselines/generation.json` (PR #76) and the full eval passed in CI (run
37906313627), but 8 of the 10 CI eval runs that reached a verdict were `inconclusive` on free-tier quota. (2) PR #86, a
one-line prompt/schema format mismatch, was failed by the gate, and since #88 and a branch-protection change (also
2026-10-10, with the Author's approval) that red check blocks the merge button; weakening the instructions instead did not
trip the gate, and the block depends on the `run-eval` label being added (open items below). (3) Two real CI runs ended `inconclusive` with exit
0, and fixture tests pin the rule. (4) The agreement is recorded on 20 items; correctness alone is below 0.8.

---

### Phase 5 — UI, protection, deploy (= MVP complete)
**Goal:** a public, protected, working demo with an honest README.

| Task | Owner |
|---|---|
| Rate limiter (Postgres fixed-window counters, per IP hash; D31), daily budget (Postgres atomic counter), input limits | G |
| Proxy secret check + trusted client-IP header | G |
| Next.js ask page: markers, source cards, status badge, low-confidence hint, debug row, privacy notice, cold-start state | G |
| Route Handler proxy `/api/ask` (secret header, client IP, timeout) | G |
| Backend Vercel project config (root `backend/`, FastAPI entrypoint, function region, production-only secrets) | G |
| Neon production: migrate, ingest via `workflow_dispatch` | G (run by A) |
| Vercel projects (frontend root `frontend/`, backend root `backend/`), env vars | A |
| `housekeeping.yml`: daily retention SQL (`grounded housekeeping`) and the keep-warm ping; the schedule ships off until the Author sets `HOUSEKEEPING_ENABLED` | G |
| README v1: architecture, real eval table, cost/latency method, failure modes v1, live URL | G draft, A final |

**Exit criteria (MVP definition of done)**
- Live URL answers a question after the backend was idle (cold start measured and documented).
- Rate limit and budget verified manually.
- README numbers are copied from committed eval results, never typed by hand.
- All CI workflows green on `main`.

---

### Phase 6 — Re-ranking with measured lift
| Task | Owner |
|---|---|
| Cohere rerank adapter (`rerank-v4.0-pro`, `RERANK_TIMEOUT_S` 3 s, `top_n`) behind `RERANK_PROVIDER` flag | G |
| Rerank cache (SQLite, dev/eval; manual runs only, D55) + daily rerank cap (30) + graceful degradation | G |
| `hybrid_rerank` config in retrieval + generation evals (run by hand, never in CI; ungated baseline rows, D55) | G |
| Lift analysis (nDCG/MRR, per-question wins/losses) in README | A |

**Exit:** `hybrid_rerank` rows in both baselines. Lift reported honestly (including "no lift" if so). Degradation path tested.

**Status (2026-10-14): done.** 6.01 to 6.04a and the tooling of 6.05 were merged on 2026-10-12; the Author ran the real
evals of 6.04b by hand on 2026-10-13 (the runbook, 30 of the 150 Cohere calls), and the baseline PR added the rows, the
lift analysis and this check. All three exit criteria are met.

| # | Exit criterion | Status | Evidence |
|---|---|---|---|
| 1 | `hybrid_rerank` rows in both baselines | **Met** | `eval/baselines/retrieval.json` and `generation.json` each gained one `hybrid_rerank` row (no thresholds, ungated), written by `--write-baseline` and `grounded eval baseline` from the runs of 2026-10-13; `git diff` of the baseline PR shows only added lines. Neither run degraded or was `inconclusive` |
| 2 | Lift reported honestly (including "no lift") | **Met** | README, "Re-ranking: what it bought": nDCG@5 0.665 to 0.807 and MRR 0.657 to 0.833 (n = 25), 13 wins, 3 losses, 9 ties, the generation rows with their limits (one run per config), the cost ($1.6855 to $4.2144 per 1,000 questions) and the live latency (p50 578 / p95 906 ms, n = 24), from `grounded eval report` and `grounded eval diff`. The reading was written by the Agent at the Author's request and reviewed by the Author in the baseline PR |
| 3 | Degradation path tested | **Met** | `tests/integration/test_rerank_path.py` (25 tests, a real Postgres, `FakeReranker`) and `test_rerank_cap.py` (7): each of the five error codes (`rate_limited`, `timeout`, `unavailable`, `rejected`, `bad_output`) leaves a request that succeeds, with the prompt of a request that never reranked; `cap_reached` and a cap of 0 make no call; a hung reranker degrades at the stage timeout; a cancelled rerank is **not** swallowed as a degradation (`CancelledError` propagates); a failing cap reserve is fail-closed; the log carries the code and the exception type, never the question or the provider's text; an answer-cache hit skips rerank and a degraded answer is not cached; rerank off changes nothing; eval mode has no cap but keeps the stage timeout. The adapter's error mapping is tested over a mock transport (`tests/unit/test_cohere_reranker.py`, 53), the pacing and metering in `test_rerank_pacing.py` (17), the retrieval eval's stop on a reranker error in `test_retrieval_rerank_eval.py` (17), the generation side in `test_promptfoo_rerank.py` (14), and the baseline writer's refusal of a degraded row in `test_rerank_baseline_rows.py` (22). 215 tests in these nine files pass (2026-10-12; the two not named above are `test_rerank.py`, 49, and `test_rerank_wiring.py`, 11) |

What stays open after Phase 6 is under "Phase 6 closed" in §12.

### Phase 7 — Multi-provider fallback + circuit breaker
| Task | Owner |
|---|---|
| **Provider router with circuit breaker** (closed/open/half-open, `Retry-After`, quota detection, all-open → 503) | **A** |
| Tests with fake providers simulating 429 / 5xx / timeout / invalid JSON | A + G |
| Fallback metrics in logs and response `meta` | G |

**Exit:** simulated 429 on Gemini → Groq answers, breaker skips Gemini until reset. Fallback rate visible in logs.

**Status (2026-10-15): done.** 7.01 decided the breaker's state and timings (D57); 7.02 wrote the router's contract and its
spec tests and 7.03 implemented it (the Author-owned module `router.py`, written at the Author's "write it"); 7.04a wired it
into the pipeline (#127) and 7.04b added the local demo and this check. Both exit criteria are met by tests that use fake
providers: **no real call to Groq or to a real Gemini 429 was made in Phase 7**, so what a live fallback does is not measured
(the list of what stays open is "Phase 7 closed" in §12).

| # | Exit criterion | Status | Evidence |
|---|---|---|---|
| 1 | A simulated 429 on Gemini → Groq answers, and the breaker skips Gemini until reset | **Met** (simulated, as the criterion says) | Through the real app and a real Postgres, with a scripted fake `gemini` and `groq` and a hand-moved clock (`tests/integration/test_fallback.py`, 20 tests): `test_a_429_on_the_primary_is_answered_by_the_fallback_and_logged` (the 429 is answered by Groq, `meta.provider` is `groq` and `meta.fallback_used` true, the row has Groq's provider and model, the budget reserved a unit for each call); `test_the_next_request_skips_an_open_breaker_and_a_trial_closes_it` (while the breaker is open the primary gets **zero** calls and Groq answers; after the open time one trial goes to Gemini, which answers again with `fallback_used` false; the next request is a normal Gemini call); `test_every_breaker_open_is_a_503_with_the_remaining_wait` (every provider open: 503 `provider_unavailable` with `Retry-After`); the bad-output, cache, budget, deadline and startup cases beside them. The router in isolation: `tests/unit/test_router.py::test_a_429_breaker_skips_the_provider_then_goes_half_open_and_recovers` and the 230 other tests of the three router files (`test_router.py` 150, `test_router_robustness.py` 33, `test_router_review.py` 48: every row of the Tech §10 table, the D57 timings, concurrency, cancellation, the clock). `grounded demo-fallback` shows it with no test runner (`docs/runbooks/fallback-demo.md`, run on 2026-10-15: request 1 `provider=groq fallback_used=true`, request 2 `provider=groq` with the Gemini call count still 1 and the log line `provider skipped` (`breaker_open`, 25 s left), request 3 `provider=gemini fallback_used=false`; `PASS`, exit 0). Test run of the Phase 7 files: `329 passed in 6.85s` (the router files 231, `test_fallback.py` 20, `test_demo_fallback.py` 12, `test_fallback_demo_guard.py` 29, `test_pipeline_router.py` 18, `test_runtime_providers.py` 12, `test_request_trace.py` 7); the whole suite (`uv run pytest`, integration tests included): `3153 passed in 141.06s`, no failures, skips or xfails |
| 2 | Fallback rate visible in logs | **Met** | The same first test asserts all three places: `request_logs.fallback_used`, `provider` and `model` of the row (Groq's); the stdout summary line `request completed` with `provider` and `fallback_used`; and the router's own lines (`breaker opened` with its reason and how the time was derived, `provider attempt failed`, `provider skipped`), which all carry the request's `request_id`, with no question text in any log line. `test_the_next_request_skips_an_open_breaker_and_a_trial_closes_it` then counts the fallback rate with the expression of the dashboard view (DB §8): `count(*) FILTER (WHERE fallback_used)` is 2 of 4 requests. A failed request that tried the fallback counts too (`test_every_breaker_open_is_a_503_with_the_remaining_wait`). The Phase 8 dashboard (`v_request_stats_daily`, `/v1/metrics/summary`) is not built yet: today the rate is a SQL query on `request_logs` and a field in the logs |

What is **not** verified and so not claimed: that a real Gemini 429 has the body the adapter reads (every committed
Gemini 429 is hand-built), that Groq's real daily 429 carries a usable `retry-after`, how many function instances a burst
creates (the breaker is per instance and in memory), and that the deployed demo falls back on a real failure (its
`GROQ_API_KEY` and `GROQ_MODEL` are set since 2026-10-23 and the startup line lists `["gemini", "groq"]`, but no production
request has been answered by Groq yet). *Superseded on 2026-12-01:* the first live session shows at least 5 answers from
Groq (README, "Production snapshot").

What stays open after Phase 7 is under "Phase 7 closed" in §12.

### Phase 8 — Observability dashboard, cost, calibration
| Task | Owner |
|---|---|
| SQL views for daily stats and percentiles | G |
| `GET /v1/metrics/summary` + Next.js `/metrics` page (aggregates only) | G |
| Latest eval table on dashboard (from `eval_runs`) | G |
| Confidence calibration report (buckets vs judge-supported rate) | A |
| README cost/latency section with real numbers | A |

**Exit:** public dashboard live. p50/p95 per stage and shadow cost per 1k questions shown. Calibration table in README.

**Status (2026-12-01): done.** 8.01 (#132, migration `0005` applied to Neon production the same day), 8.02 (#133), 8.03
(#134, #135), 8.04 (#136) and 8.05 (this closeout). 8.04 and 8.05 are marked Author-owned in their tickets and were written
by the Agent at the Author's delegation (2026-10-26).

| # | Exit criterion | Status | Evidence |
|---|---|---|---|
| 1 | Public dashboard live | **Met** | `https://grounded-alpha.vercel.app/metrics/30d` loaded on 2026-12-01 with request counts, rates, latency, cost and the latest eval rows |
| 2 | p50/p95 per stage and shadow cost per 1k questions shown | **Met**, on a small sample | The same page (its timestamp: 2026-12-01 13:10 UTC; the same values as the 13:09 API response in the README): total 2,898 / 13,914 ms, embedding 189 / 306, retrieval 19 / 38, LLM 2,623 / 13,286 (n = 20); re-ranking has no data because it is off; $3.05 per 1,000 questions (16 served answers). All of it is one manual session of the Author's (README, "Production snapshot") |
| 3 | Calibration table in the README | **Met** | README "Confidence calibration" (8.04), which a test compares with `eval/calibration/v1.md`. The check is weak: all 53 judged claims were supported and none fell in the low bucket |

The backend p95 is above the 8 s of NFR-1 (which is an end-to-end target, so these figures cannot show it met) and the
session had errors; see "Phase 8 closed" in §12.

### Phase 9 — Hardening and polish (buffer)
- Failure-mode analysis from real logs and eval failures (taxonomy + examples) → README.
- README final pass (problem → architecture → eval → cost → failure modes → limitations), demo GIF.
- Optional: chunking strategy comparison (fixed 500/50 vs header-aware), PII masking, Langfuse tracing, HNSW index experiment.

## 10. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Free-tier quotas (Gemini RPD/RPM, Groq TPM, Cohere ~1k/month) | Demo down, eval inconclusive | Caches everywhere, budget caps, fallback, concurrency 1, `inconclusive` outcome, rerank cap |
| Cold starts (serverless function, Neon scale-to-zero) | Bad first impression | UI "waking up" state, cold start measured in README |
| GitHub disables scheduled workflows after 60 days of repo inactivity | Keepalive silently stops | Documented. Periodic commits or manual re-enable. Check in Phase 9 |
| Vercel function time limit on free plan | Proxy times out on slow answers | Set `maxDuration`, backend deadline < proxy timeout, verify current plan limits (done in 5.02, D53) |
| LLM judge bias/noise | Misleading metrics | Different provider than generator, pinned model, temp 0, rubric, measured human agreement |
| Small golden set (~30) | Coarse, noisy metrics | Report n and granularity. Tolerances ≥ one question. Grow the set in Phase 9 |
| Gemini free tier may use prompts for model improvement | Privacy | UI notice, minimal logging, README "production: paid tier" note |
| Cohere trial is non-production | Can't serve real users with it | Flagged optional. The deployed demo keeps `RERANK_PROVIDER=none` (D55). Documented path: paid key or local cross-encoder |
| Postgres FTS ≠ true BM25 | Weaker lexical ranking | Stated honestly. Ablation shows actual contribution |
| Embedding model change | Full re-index | Model + dim stored per index version. Embedding cache keyed by model |
| Scope creep | MVP slips | Strict phase order and exit criteria. "Wow" features only after Phase 5 |

## 11. Decision log (condensed)

Source: planning Q&A, 2026-09-24. Changing any of these requires an explicit decision by the Author and an update here.

| # | Topic | Decision |
|---|---|---|
| D1 | Goal | Learning + portfolio first; keep a path open to real users |
| D2 | Corpus | FastAPI docs (English), frozen git tag |
| D3 | Language | English everywhere in product and repo |
| D4 | Source | Clone repo, parse `docs/en/*.md`; URLs derived from path + heading anchors |
| D5 | Chunking | Header-aware (H2/H3), ~400–500 token max, overlap, breadcrumbs |
| D6 | Code | Resolve `docs_src` includes; never split code blocks |
| D7 | Embeddings | Gemini embedding, 768 dims, model stored per index version |
| D8 | Database | Neon Postgres + pgvector (Supabase slots unavailable); local pgvector Docker for dev/CI |
| D9 | Lexical | Postgres full-text search (documented as not true BM25) |
| D10 | Fusion | Reciprocal Rank Fusion |
| D11 | Rerank | Cohere behind flag, cached, degrades to RRF |
| D12 | LLM | Gemini Flash primary, Groq fallback, via own adapters over official SDKs |
| D13 | Structured output | Native JSON schema + Pydantic validation + 1 retry, then fallback |
| D14 | Schema | Claims with citation IDs and per-claim confidence |
| D15 | Confidence | Server-side heuristic from retrieval signals (+ self-report), calibration measured |
| D16 | Citations | Chunk labels only; server validates and maps to URLs |
| D17 | Unanswerable | Explicit `insufficient_context` status; refusal accuracy metric |
| D18 | Interaction | Single-turn, no streaming |
| D19 | Protection | Per-IP rate limit, global daily budget, answer cache, input limits |
| D20 | Golden set | LLM-drafted, Author-curated, ~30 items, section-level graded labels |
| D21 | Metrics/tools | Retrieval metrics in Python; generation metrics in promptfoo |
| D22 | Judge | Different provider (Groq), pinned, temp 0, agreement measured |
| D23 | CI gate | Two tiers (always / `run-eval` label + main); quota → inconclusive. Since #88 (2026-10-10, the Author's approval): `eval` is reported on every PR and is a required check of `main`, skipped (a success) without the label |
| D24 | Hosting | Backend on Vercel Functions (FastAPI, Fluid compute) as its own Vercel project; frontend on Vercel. Changed 2026-09-24: HF Docker Spaces now require a paid PRO plan |
| D25 | FE↔BE | Next.js Route Handler proxy with shared secret |
| D26 | Observability | Own `request_logs` table + public aggregate dashboard |
| D27 | Cost | Shadow cost from dated pricing file |
| D28 | Top-K | 20 dense + 20 FTS → RRF → rerank → 5 |
| D29 | DB access | psycopg 3 async + plain SQL; plain SQL migrations |
| D30 | Fallback policy | 429/5xx/timeout + circuit breaker; disabled in eval |
| D31 | State (amended 2026-10-11, 5.01) | Rate limit, answer cache and daily budget all live in Postgres. The per-IP rate limiter is a fixed-window counter keyed by `ip_hash` (a minute window and a UTC-day window, one atomic upsert each), not in-memory: on Vercel Fluid compute the number of instances a burst creates is not documented, so a per-instance counter would multiply the limit by an unknown number. Cost accepted: one extra DB round trip per request and a new table (migration `0003`, written in 5.04). Numbers for the demo: `RATE_LIMIT_PER_MIN=5`, `RATE_LIMIT_PER_DAY=20`, `DAILY_LLM_BUDGET=300` of the 500 requests per day of `gemini-3.5-flash-lite`. `DAILY_LLM_BUDGET` is required when `APP_ENV=prod`, and an advisory budget check runs before the embed stage so an exhausted day costs no query embedding. Memo and sources in the 5.01 PR; facts below in §12 |
| D32 | Privacy | UI notice; IP HMAC hash; question text ≤ 30 days |
| D33 | Prompts | Files in repo; version logged per request and per eval |
| D34 | Eval report | PR comment with diff table + artifact |
| D35 | Ingest ops | Local/`workflow_dispatch` CLI, idempotent, index versions |
| D36 | Answer format | Markdown + code, ~250 words, max output tokens capped |
| D37 | UI | Inline markers + source panel + status + debug row |
| D38 | Dashboard | Public, aggregates only |
| D39 | Tooling | Monorepo, uv, ruff, pyright, pytest |
| D40 | Tests | Unit + fake LLM + pgvector integration; no real APIs |
| D41 | Order | Eval-first vertical slices (this document's phases) |
| D42 | Collaboration | Author writes core modules; Agent writes boilerplate and reviews |
| D43 | Baselines | no_rag + dense + fts + hybrid + hybrid_rerank |
| D44 | MVP | Phases 0–5 in ~2 weeks |
| D45 | CI cache seeding (2026-10-01) | The CI `.cache/` is seeded by a `workflow_dispatch` "warm-cache" workflow on `main`, which embeds the misses and saves the cache even when the daily embedding quota stops it (run on two consecutive days; the same workflow is the re-seed runbook after a 7-day eviction). Only `main` and that workflow save a cache; PR jobs restore only. A cache miss that hits the quota (or has no `GEMINI_API_KEY`) fails the job as an **infra** error, never as a quality fail and never as a pass. Two caches: corpus by ref, embeddings content-addressed. The only CI secret for this is `GEMINI_API_KEY` |
| D46 | Gemini generator (2026-10-06) | Primary generator is `gemini-3.5-flash-lite` (stable ID, no shutdown date announced), with thinking level `minimal` (its default). Gemini 3.x is controlled by `thinking_level`, so `GEMINI_THINKING_BUDGET` becomes `GEMINI_THINKING_LEVEL` (ticket 3.08). Native structured output is used for the schema parts Gemini documents (`enum`, `minItems`/`maxItems`, `minimum`/`maximum`, `anyOf`); lengths and patterns stay with Pydantic. **Why Flash-Lite and not `gemini-3.6-flash`:** the Author's AI Studio dashboard (project `grounded`, free tier, 2026-10-06) shows 20 requests/day for 3.6 Flash and 500 for 3.5 Flash-Lite. 20 per day cannot run the 30-question golden set or leave a usable `DAILY_LLM_BUDGET`. `gemini-3.8-flash` and `gemini-3.7-flash` were rejected earlier: `minimal` is an error there. Quality of Flash-Lite is unmeasured until the Phase 4 eval; if it is too weak, moving to `gemini-3.6-flash` is a config change plus a new baseline, but needs a bigger quota (paid tier). Memo and sources in the 3.01 PR |
| D47 | Phase 3 review follow-ups (2026-10-07) | From the Phase 3 code review, decided by the Author: (1) the answer-cache key also includes a `generation_config_hash` (provider, temperature, max output tokens, thinking level), so changing a generation parameter is a miss and not 30 days of stale answers; (2) a `Settings` validator checks the worst-case bound of confidence invariant 4 (the self-report share), since the weights are relative and a cap on `w_self` alone guarantees nothing; (3) the retry feedback is compact (no input values, no Pydantic links) and names a cut at the token limit, with the same `max_output_tokens`; (4) links and URLs in `answer_markdown` are removed server-side and counted in the stdout summary line, so AGENTS.md §6.3 is enforced, not only asked for. Tickets R.10–R.15 |
| D48 | Groq model and judge (2026-10-08) | `GROQ_MODEL` (the Phase 7 fallback generator) and `JUDGE_MODEL` are both `openai/gpt-oss-120b`. Checked on 2026-10-08 in Groq's docs: listed under *Production Models* (`console.groq.com/docs/models`), no deprecation entry (`console.groq.com/docs/deprecations` names it only as the replacement for retired models), 131,072 context tokens, 65,536 max completion tokens, `response_format` `json_schema` with `strict: true` (constrained decoding), list price $0.15 / $0.60 per 1M input / output tokens (the model page; `groq.com/pricing` now redirects to the home page). The judge's provider (Groq) differs from the eval generator's (Gemini), as D22 and AGENTS.md §6.5 require. **Why not the others:** `openai/gpt-oss-20b` has the same limits but is the smaller model, and the judge is the part of the eval that needs reasoning quality; `llama-3.3-70b-versatile` is deprecated for free and developer tiers (shutdown 2026-08-16, already past); `qwen/qwen3.8-27b` is a *Preview* model that Groq says "may be discontinued at short notice". **The limits are tight:** the Free Plan tab of Groq's public rate-limit table lists 30 RPM, 1K RPD, 8K TPM and 200K TPD for it (the Developer Plan tab: 1K RPM, 500K RPD, 250K TPM, no TPD). Which plan the Author's account is on is unverified (the console Limits page needs a login). A full eval run makes one correctness call per answer and one faithfulness call per claim, so it is paced by concurrency 1 and `Retry-After`, and a daily stop ends as `inconclusive` (D23). Memo and sources in the 4.01 PR |
| D49 | promptfoo version and test loading (2026-10-08) | promptfoo is pinned at `0.123.1` (a stable release of 2026-09-18; npm `engines.node` is `>=22.22.0`, which the local Node 24.15.0 and CI's Node 24 satisfy) and run as `npx promptfoo@0.123.1`. `0.124.0` (2026-10-06) is newer, but it was two days old at decision time and lists eight breaking changes (SDKs become opt-in installs, a provider is removed); nothing in it is needed. Tests are loaded by promptfoo's own Python test generator, `tests: file://tests_loader.py:generate_tests` (read in the 0.123.1 source: the function is run and must return a list), so the `tests.generated.yaml` pre-step is **not** used. The Python side runs in the backend's uv environment through `PROMPTFOO_PYTHON` (the one variable that reaches the provider, the assertions and the test generator). promptfoo's own result cache is off (`--no-cache`): the cache key of a Python provider does not include the backend's prompt files, so a changed prompt would be served stale results and the gate would not see it. Details in Tech §15.3 |
| D50 | Correctness judge (2026-10-08) | Answer correctness is a custom Python grader (`asserts.py`), not `llm-rubric`: it calls `evals/judge.py`, which goes through the Groq adapter and the eval LLM cache and returns `{pass, score, reason}` with 0 / 0.5 / 1. **Why:** promptfoo's built-in Groq grading provider would bypass our adapter, the typed provider errors that feed the `inconclusive` rule, the cache and the pinned, hashed rubric prompt; `llm-rubric` with our own provider as the grader still sends promptfoo's rubric prompt, not ours. **Cost accepted:** we write and maintain the grader and its rubric (`judge_correctness_v1.md`). Faithfulness was already a custom Python assertion |
| D51 | CI model IDs (2026-10-08) | `eval.yml` sets `GEMINI_MODEL`, `GROQ_MODEL` and `JUDGE_MODEL` as literals in its `env:` block, not as repository variables or secrets. A model ID is not a secret, a change is then a reviewed diff on a PR that has to carry the `run-eval` label anyway, and no hidden variable can change what a baseline means. (The embedding model and the FastAPI ref stay `Settings` defaults, D45.) |
| D52 | Judge verdict labels and failed judge calls (2026-10-10) | The judge returns a label, never a number: faithfulness `SUPPORTED \| NOT_SUPPORTED`, correctness `CORRECT \| PARTIALLY_CORRECT \| INCORRECT`, which the code maps to 1 / 0.5 / 0 (`CORRECTNESS_SCORES`). A claim with no usable cited source is `NOT_SUPPORTED`, decided locally without a call (rubric rule 6, 4.04). A judge call that fails (invalid output after its one retry, or a provider error) is `errored`, not scored: it is left out of the mean and of `n`, and never counted as 0. **Why:** a number written by a model is not calibrated and would move with its wording; a claim with no source cannot be supported, and asking the model would only spend quota on a fixed answer; a call that failed says nothing about the answer, so scoring it 0 would blame the generator for the judge's quota (a provider-side error makes the run `inconclusive`, D23, and a judge bad output is reported in its own column). Built in 4.04 and 4.06, written down here at the Phase 4 closeout. Details: Tech §15.4 |
| D53 | Deployment parameters (2026-10-11) | Both Vercel projects run in `cle1` (Cleveland, AWS us-east-2: the same AWS region as Neon; Hobby allows one function region per project). The timeout chain, in seconds: stage timeouts (embed 3, retrieval 2, rerank 3, each LLM attempt 12) < `REQUEST_DEADLINE_S` 25 < backend `maxDuration` 30 < proxy fetch timeout 35 < frontend ask route `maxDuration` 40. Hobby caps `maxDuration` at 300 s, so these are choices and not platform limits. **Why:** the backend deadline answers with our own 504 `deadline_exceeded` (JSON, `request_id`) before the platform's `FUNCTION_INVOCATION_TIMEOUT`, and 30 s keeps a stuck request from holding an instance for the 300 s default. Only the function start happens before the handler's deadline starts, so the 10 s between the deadline (25) and the proxy timeout (35) is the budget for it; the Neon wake and the active-index load run inside the deadline, and the failure write-up after a deadline is covered by the platform's `maxDuration` (rationale corrected in R.25, Tech §18; the values do not change); 5.10 measures it, and if it does not fit the UI shows its retry state (Tech §19). `REQUEST_DEADLINE_S` is enforced by the `/v1/ask` route since 5.08 (Tech §6); the 2 s retrieval stage timeout was not yet, pending a decision on a `Settings` field: decided in D54a and enforced since R.21 (`RETRIEVAL_TIMEOUT_S`). Facts, sources and the unverified items are in Tech §18 and PRD §12 |
| D54 | Phase 5 review follow-ups (2026-10-12) | From the Phase 5 code review, decided by the Author. **(a) Retrieval stage timeout:** a new `Settings` field `RETRIEVAL_TIMEOUT_S` (default 2.0 s, `gt=0`) bounds the search block of the pipeline; it is off in eval mode like the deadline, a timeout answers 504 `deadline_exceeded`, and the cold retrieval latency is checked against it on the first deployment (Vercel runbook step 9, V17). *Why:* without it a slow query was bounded only by the 25 s deadline, and D53's chain assumed a 2 s stage. **(b) Deadline outcome:** migration `0004` adds `'deadline_exceeded'` to the `request_logs.outcome` CHECK; deadline and retrieval-timeout rows both use it. It ships before the first production `grounded migrate`, so nothing needs a backfill. *Why:* an `internal_error` outcome mixed timeouts with bugs in every error-rate view. **(c) `/readyz` requires the proxy secret** (`X-Proxy-Secret`, the same check as `/v1`); without it the route answers 401 and queries nothing, `/healthz` stays public, and keep-warm and `measure-cold-start` send the secret. An HTTP contract change (Tech §13). *Why:* a public route that wakes Neon lets anyone keep the database awake; a ping every 4 minutes is about 180 CU-hours a month against Neon Free's 100. **(d) The Gemini adapter stays eager:** built in the lifespan, so a missing key or model fails the start at the smoke test; this supersedes "providers created lazily" of ticket 5.08. *Why:* lazy construction would not shorten the cold start (`google.genai` is imported anyway) and would turn a deploy mistake into a failure of every request. **(e) Requests without a client IP share one rate-limit bucket** whenever `IP_HASH_SECRET` is set and the request has neither `X-Client-IP` nor a socket peer: the key is `hash_ip("unknown", key)`. Without `IP_HASH_SECRET` (dev and test only) nothing changes. *Why:* strict, never unlimited. **(f) Workflow:** the tickets live in the repo (R.18–R.25, as R.09 did for Phase 3), one PR per ticket on `phase-5/<topic>`, and the Agent squash-merges after green CI; secrets, GitHub settings and production stay the Author's |
| D55 | Cohere rerank: model, limits, cap, CI policy (2026-10-12) | Ticket 6.01, **delegated by the Author to the Agent** (the Author was away) within fixed bounds: cap 30, timeout 3 s, an exact pinned model ID, no CI use of rerank, the `cohere` SDK with an httpx fallback. The Author can confirm or veto it. Facts read from Cohere's own pages on 2026-10-12 (Tech §8). **(a) Model: `rerank-v4.0-pro`**, pinned in `RERANK_MODEL`, no alias. It is Cohere's best-quality reranker (32,768-token context; the docs call it the one "better suited for state-of-the-art quality"), at $2.50 per 1K searches against $2.00 for `rerank-v4.0-fast`. The gap is $0.0005 a request and Phase 6 exists to measure the lift, so quality wins. Fallback: `rerank-v4.0-fast`, if the trial key rejects the ID or the 3 s timeout degrades the stage (both prices are in `pricing.toml`). `rerank-v3.5` and the 3.0 models were left out: the pricing page lists no pay-as-you-go price for them, so a shadow cost could not be verified. **Not verified:** that the trial key accepts the ID (no key in `.env` that day; the first real call settles it). **(b) Cap and timeout:** `RERANK_DAILY_CAP=30` (at most 930 calls a month against the trial's 1,000, a key that development and evals share; the Author set 150 real calls for all of Phase 6), and a new `Settings` field `RERANK_TIMEOUT_S` (default 3.0, `gt=0`, added with the adapter in 6.02): one attempt, no retry, no sleeping (AGENTS §6.4). **(c) Trial terms (verified):** 1,000 API calls a month, 10 Rerank requests a minute, and "not permitted to be used for production or commercial purposes". So **the deployed demo keeps `RERANK_PROVIDER=none`**: rerank is built, tested with fakes and measured by manual runs, and switched on in a hosted environment only with a paid key, which is the Author's call. Path to real users, documented and not built: a paid Production key ($2.50 per 1K searches) or a local cross-encoder. **(d) CI policy:** `hybrid_rerank` runs by hand only. It joins neither `ci.yml` nor `eval.yml` (their configs and quota use stay as today), and its rows in both baselines carry no thresholds, so `evals/gate.py` is unchanged and both gates pass with the extra rows (a baseline row without thresholds that the run lacks is skipped). *Why:* a PR run must not be able to spend the trial's 1,000 monthly calls, and a rerank cache that GitHub evicts after 7 days would make a required check flaky. The rows are added by the baseline PR of 6.04. **(e) SDK:** `cohere` 7.2.0 (PyPI, 2026-09-28), its `AsyncClientV2`, built with `max_retries=0` and the timeout. Approved; the httpx fallback is not needed. It adds 13 distributions and 27.0 MB to the runtime install (61.5 to 88.5 MB, Windows wheels, measured on a scratch copy of the lock; the Vercel function is 44.89 MB against a 500 MB limit) and about 0.65 s of import time, which the adapter pays only when rerank is on (lazy import) |
| D56 | Phase 5 second review follow-ups (2026-10-12) | From the second review of Phase 5, decided by the Author. **(a) Retention boundary:** question text and `ip_hash` are deleted when older than **29 days**, and the cache rule also deletes by `created_at`; `ANSWER_CACHE_TTL_DAYS` is at most 29 (default 29). "At most 30 days" (NFR-4, D32) stays the promise and now holds with a daily job. *Why:* the job removed text only once it was older than 30 days, so a row written just after one run was cleaned by the run 31 days later: the text lived up to about 31 days while the UI and the README said "at most 30". A late or disabled GitHub cron can still lengthen the period, and the README says so. **(b) `/api/ask` wakes Neon on every request, by design** (the rate limiter and the request log are database writes, and a 422 or 429 writes a row too). D54c removed only the extra `/readyz` path, so it does not close the risk that someone keeps Neon awake by sending requests. The residual risk is accepted; a Vercel Firewall rate-limit rule on `/api/ask` is an optional step for the Author (runbook), and the open item is in §12. **(c) Workflow:** the tickets live in the repo (R.26–R.30), one PR per ticket on `phase-5/<topic>`, and the Agent squash-merges after green CI. R.27 waits for the Author's confirmation that `ANSWER_CACHE_TTL_DAYS` is not set in Vercel: a merge deploys the backend, and `le=29` would refuse a value of 30. Secrets, GitHub settings and production stay the Author's |
| D57 | Provider router: breaker state, timings, fallback caching and unbuildable fallback (2026-10-14) | Ticket 7.01. The Author decided (a) to (d) on 2026-10-14 and **delegated the research and the wording to the Agent** (as for D55); the Author can confirm or veto them, and the cap in (b), which the Agent chose. Facts read from the providers' and Vercel's docs on 2026-10-14 (memo in the 7.01 PR, rules in Tech §10). **(a) Breaker state: per instance, in memory, no migration.** One breaker per provider inside the router, as Tech §10 already assumed. The state is lost on a cold start and instances do not share it, so a burst can send each instance one call (up to three for timeouts and 5xx) to a failing provider before that instance's breaker opens; no answer is wrong because of it. Fluid compute lets several invocations share one instance and its global state and gives priority to existing idle capacity before it starts another (`vercel.com/docs/fluid-compute` [2026-08-24], `vercel.com/docs/fundamentals/what-is-compute` [2026-08-11]); how many instances a burst creates, how long an idle one lives and whether the two projects have Fluid compute on (V13, not checked) are unverified. *Why:* the demo makes at most 300 LLM calls a day (D31), so one warm instance serves nearly all of them, and a Postgres breaker costs a migration, a read before every LLM call and an atomic lease for the half-open trial to save a few calls a day. **(b) Timings** are the Tech §10 defaults, as `Settings` fields (durations `gt=0`, the threshold `ge=1`): `BREAKER_RATE_LIMIT_OPEN_S` 60 (a per-minute 429 without Retry-After), `BREAKER_QUOTA_OPEN_S` 900 (a daily-quota 429 whose reset cannot be derived), and `BREAKER_FAILURE_THRESHOLD` 3 consecutive timeout or unavailable failures within `BREAKER_FAILURE_WINDOW_S` 60 open it for `BREAKER_FAILURE_OPEN_S` 30; after any open time it is half-open with one trial. **The cap (the Agent's choice):** `BREAKER_MAX_RETRY_AFTER_S` 3600 cuts a provider-supplied wait (`Retry-After`, `retryDelay`). A per-minute limit cannot ask for more than its 60 s window, so a longer wait is a daily limit or a bad header, and the half-open trial after an hour is one request that finds out whether the provider is back. It does not apply to the two defaults above or to a reset the router derives itself. **Reset of a daily quota:** Gemini opens until the next midnight in `America/Los_Angeles` (quotas "reset at midnight Pacific time" and apply "per project, not per API key": `ai.google.dev/gemini-api/docs/rate-limits`, updated 2026-10-13). Groq's docs state no daily reset time; its one observed daily 429 (tokens per day, Limit 200,000, Used 199,219, Requested 1,418, "try again in 4m35.18s", 2026-10-09, in the Author's local, uncommitted run output) waits exactly for the 637 missing tokens at 200,000 per 86,400 s, so Groq's daily limit refills continuously and its reset is the 429's own `retry-after` (documented as seconds, set on a 429 only; its value on a daily 429 was not recorded). With no derivable reset: 900 s. **(c) A fallback answer is not stored in the answer cache.** The key and the schema do not change. The key holds the configured primary's model and generation parameters, so a Groq answer stored under it would be served as Gemini's for up to 29 days; keying on the provider that answered needs a new key part and the move of the adapter parameters, which nothing else needs. It is the rule already used for a degraded-rerank answer (Tech §11). The price: a repeated question pays a fallback call again during an outage, while answers cached earlier keep being served. Moving `thinking_level` and `GROQ_REASONING_EFFORT` into the providers stays open (§12). **(d) A fallback provider that cannot be built** (`GROQ_API_KEY` or `GROQ_MODEL` missing) is **skipped with a logged WARNING**; startup fails only when the first entry of `GENERATOR_PROVIDERS` cannot be built. Eval mode is unchanged (one provider, `groq` refused, Tech §15.6). *Why:* a missing Groq key must take away the safety net, loudly, not the demo. **Unverified, listed in §12:** the Gemini 429 payload (every committed Gemini 429 body is hand-built), Groq's `retry-after` on a daily 429, and whether `max_completion_tokens` counts against TPM before the call. **Risk (verified from the repo's own runs):** the Groq free plan's 8K tokens a minute is small next to a prompt (30-question runs, Gemini token counts: input p50 2,676, p95 3,887, max 5,511 for the deployed configuration), so the fallback takes about 2 to 3 questions a minute and about 65 to 80 a day, and the judge shares the Groq organization's daily tokens (a full eval run took about 145K of 200K, 4.09b). On such a day the fallback can be exhausted too, which is the all-open 503 of Tech §10 |
| D58 | Metrics API: `rejected` requests (2026-12-01) | 2026-12-01: `rejected` split out of `errors` in `/v1/metrics/summary` (R.32, Author-approved API change). `requests.rejected` counts `bad_request` (input refused before the pipeline, the client's error); `requests.errors` counts only the service's own failures, and `answered + partial + insufficient_context + throttled + rejected + errors = total`. The rates and their denominators do not change. **Why:** the public page's "Errors" blamed the service for a client's invalid input. Details in Tech §13 |

## 12. Assumptions and open items

- Golden set composition: ~8 factual, ~8 how-to, ~5 code-centric, ~4 multi-section, ~5 unanswerable (adjust while curating).
- Public GitHub repo, MIT license, FastAPI docs attributed.
- Neon project is in AWS US East 2 (Ohio). Resolved in 5.02 (D53, read from Vercel's docs on 2026-10-11): Vercel's `cle1` (Cleveland) is AWS `us-east-2` (`vercel.com/docs/regions`), so both Vercel projects use `cle1`; the default `iad1` is `us-east-1`. The latency gain over `iad1` is not measured (5.10 can compare). Hobby allows a single function region per project, and `functionFailoverRegions` is Enterprise only (`vercel.com/docs/functions/configuring-functions/region`); the docs list an outage rerouting order only for the default `iad1` (`cle1` is its first fallback), so what happens to a project pinned to `cle1` in a `cle1` outage is unverified.
- Serverless backend (D24): in-process state is per function instance. The rate limiter moved to Postgres counters (D31, decided in 5.01, see the item on Vercel instances below). **The circuit breaker (Phase 7) stays in memory, per instance and per provider: accepted in D57a (7.01, 2026-10-14).** What that costs, and what stays unverified about instances, is in the item "Phase 7 decision (7.01)" below.
- **Vercel instances and the rate limiter (5.01, read 2026-10-11 from Vercel's docs).** Fluid compute lets several invocations share one function instance ("optimized concurrency", Node.js and Python), and Vercel "prioritize[s] existing idle resources before allocating new ones" (`vercel.com/docs/fluid-compute`, updated 2026-08-24). Functions scale to at most 30,000 concurrent executions on Hobby, with a burst limit of 1,000 concurrent executions per 10 seconds per region; above it the platform answers `503 FUNCTION_THROTTLED` (`vercel.com/docs/functions/concurrency-scaling`, updated 2026-08-11). **What the docs do not say (unverified):** how many instances a given burst creates, how many requests one Python instance takes at once, and how long an idle instance lives. Module-level state therefore survives between requests on a warm instance, but is neither shared across instances nor guaranteed to live long, which is why the counters are in Postgres. Neon Free (`neon.com/docs/introduction/plans`, 2026-10-11): 100 CU-hours per project per month, 1 GB storage, scale to zero after 5 minutes; no limit on the number of queries is listed. The limiter's write per request goes to a compute the answer-cache lookup already wakes, and the table stays tiny (rows older than 2 days are deleted). The added latency of the round trip is unmeasured; 5.10 measures the request path.
- **Budget and shared quota (5.01).** Gemini's rate limits "are applied per project, not per API key" and reset at midnight Pacific time (`ai.google.dev/gemini-api/docs/rate-limits`, 2026-10-11; the page lists no per-model free-tier numbers and points to the AI Studio dashboard). The 500 requests per day of `gemini-3.5-flash-lite` below was read from the dashboard on 2026-10-06 and **confirmed on 2026-10-11 from a screenshot of the Author's AI Studio rate-limit page** (project `grounded`): `gemini-3.5-flash-lite` 15 RPM, 250K TPM and 500 RPD (the RPM and TPM are now printed figures, not the chart midpoints of 2026-10-06), `gemini-embedding-001` ("Gemini Embedding 1") 100 RPM, 30K TPM and 1K RPD. The same screenshot showed 265 of 500 generator requests already used that day, and the embedding quota at 1.05K of 1K, so the quotas are in real use by development and evals, which is the sharing this item describes. CI `eval.yml` (labeled PRs, every push to `main`, `workflow_dispatch`) uses the same `GEMINI_API_KEY` secret, and a local `grounded ask --golden` uses the local key, so evals and the demo **share the quota if they share the Google project** (the Author's project `grounded` is the only one on record). One cold full run made about 54 live generator calls (4.09b), and a day can have several runs (each labeled PR push, each merge) plus 503 retries and a local golden run of about 30. About 200 requests per day are kept for them, so `DAILY_LLM_BUDGET=300`. A separate Google project and key for production would give the demo its own 500 and could justify 400, but a new project is an external-account decision (AGENTS.md §5) and was not taken. The budget counts every reserved LLM call, retries included, and a Groq fallback call counts too (Phase 7), which is conservative since Groq's own limits are higher (1K requests per day, below).
- **Per-IP numbers (5.01).** One question is one to two LLM calls (the validation retry is the second), and a refusal also needs a call (Tech §9.7, no short-circuit). At 20 questions per day one IP can use at most 40 of the 300 calls (13%); the earlier default of 30 allowed 60 (20%). 20 questions is plenty for someone trying the demo, and five IPs at the limit would still not exhaust the budget. Five per minute stays as the burst guard. These are the demo's values (Vercel env); the `Settings` default of `RATE_LIMIT_PER_DAY` moved from 30 to 20 in 5.04.
- **Query embeddings and the budget (5.01).** Every uncached question embeds its text (`gemini-embedding-001`, 1K texts per day, shared with ingest and the evals, Tech §5.6) before it reaches the budget reserve. Without a check earlier in the path, an exhausted day would still spend one embedding per refused request. The advisory check before the embed stage (Tech §12) closes that, so the embedding quota is spent only on requests that can reach the LLM: at most 300 per day against 1K.
- **Verified on the first deployment (5.10), answered 2026-10-12.** The items that earlier tickets marked "unverified until the first deployment" are the checklist of `docs/runbooks/vercel-deploy.md` (V1 to V17), now answered in its "Results": no client address in Vercel's runtime logs, one address per visitor, uv and `uv.lock` in the build, a 44.89 MB function, `prepare_threshold` fine against Neon's pooler, `/readyz` 200 with Neon asleep, both functions in `cle1`, a cold retrieval at 22% of its timeout. Still open: Fluid compute not checked (V13) and `cle1` against `iad1` not measured (V16, optional).
- **First rollout findings (2026-10-12).** (1) The first Neon project had been created in AWS US East 1 with Postgres 18, against D53's region and CI's 17; it was replaced while empty, and the runbook now checks the region first. (2) The smoke-test answer needed its one validation retry (`validation_retries` 1); one occurrence, not a pattern yet (Phase 9 failure analysis). (3) Vercel had a build and Git-integration incident during the rollout; one preview failed before building and one redeploy hung, and both recovered. (4) The runbooks assumed Git Bash; their PowerShell forms and the Windows pitfalls are in #110.
- **Open after 5.08, resolved by D54 (2026-10-12).** (1) The 2 s retrieval stage timeout: the `Settings` field `RETRIEVAL_TIMEOUT_S` (D54a, ticket [R.21](../tickets/phase-5/R.21-retrieval-timeout.md), done). (2) The outcome of a deadline row: migration `0004` adds `deadline_exceeded` (D54b, [R.20](../tickets/phase-5/R.20-deadline-outcome.md), done). (3) The Gemini adapter stays eager (D54d, no ticket: nothing changes).
- **Open after the second Phase 5 review (2026-10-13, D56b).** (1) *Neon wake.* `/api/ask` wakes Neon on every request, by design: the rate limiter and the request log are database writes, and a 422 or 429 writes a row too. Neon Free scales to zero after 5 minutes (Tech §18), so one request every 4 minutes keeps the compute awake, about 180 CU-hours a month against the 100 of the plan. No per-IP limit prevents that (one request per 4 minutes passes any of them), and D54c closed only the extra `/readyz` path. The risk is accepted. Watch the compute hours in the Neon console; what Neon does at the limit (expected: the compute is suspended until the month resets, with no data lost) was not checked. An optional Vercel Firewall rate-limit rule caps the volume of a flood, not this slow keep-awake; its steps and Hobby limits are in the Vercel runbook ("Firewall rate-limit rule for `/api/ask`"). (2) *IPv6 `/64`.* The deployment serves no IPv6 on 2026-10-12 (no AAAA record), so `_canonical_ip` keeps one bucket per address. If that changes, a visitor holding a whole `/64` could take one bucket per address and `_canonical_ip` should group IPv6 addresses by their `/64`.
- Vercel Hobby is non-commercial only: no ads or paid features on the demo.
- **Vercel Hobby fair use and the account move (2026-10-23).** Hobby includes 4 hours of Fluid Active CPU a month, and
  the allowance (like Fluid Provisioned Memory, 360 GB-hours) belongs to the **team**, not to a project. The team that
  hosted the demo went over it with another project of the Author's (its usage page showed 3 h 28 min of 4 h when it was
  read; how much each project used was not read), and Vercel paused **every** project of the team from 2026-10-16 to the
  end of the window, 2026-11-14 ("Upgrade to resume service" was the only way out). Both URLs answered
  `402 DEPLOYMENT_DISABLED` (a manual pause is `503 DEPLOYMENT_PAUSED`), and the daily keep-warm failed from 2026-10-16.
  The Author moved the demo to a new Vercel account (Hobby) with the same recipe (Vercel runbook, steps 1 to 6): backend
  `grounded-api` at `https://grounded-tan.vercel.app`, frontend `grounded-web` at `https://grounded-alpha.vercel.app`, both
  in `cle1`, deployed from `main`; new `PROXY_SHARED_SECRET` and `IP_HASH_SECRET`, the same Neon database and keys; the old
  projects were deleted. The architecture and the platform do not change (D24, D53). Checked on 2026-10-23: `/healthz`
  200, `/readyz` 200 with index `0.141.1@4949e8a3`, `/v1/ask` without the secret 401, one uncached question answered by
  `gemini-3.5-flash-lite` (2.7 s, no retry, no fallback), and a manual `housekeeping` run green (keep-warm `HTTP 200`).
  Observed while moving: the same GitHub user can be the Login Connection of only one Vercel account at a time; connecting
  it to the new account succeeded without an error and left it disconnected on the old one. **Risks that stay:** the new
  account has the same 4-hour allowance, so nothing else may be deployed in it; Vercel's fair-use guidelines treat
  circumventing a limit as a violation and say nothing about several accounts, which the Author accepts; the cold-start and
  V1 to V17 results of the Vercel runbook were measured on the first account and were not repeated.
- **MVP closeout (5.12, 2026-10-12).** The four exit criteria of Phase 5 were checked in [runbooks/mvp-closeout.md](runbooks/mvp-closeout.md), first with two pending and then, after the Author's rollout the same day, all passing: (1) live URL and cold start measured; (2) rate limit and budget verified manually on the live site; (3) README numbers from committed output or a dated measurement; (4) all five workflows green on `main`. What is deferred, with its source, is the last section of that file.
- **Ask page, open items (5.07).** (1) The page has no jsdom or testing-library, so focus moving to a source card, the ticking countdown and the collapsible are checked by a manual keyboard walkthrough, not a test; a component-test setup needs the Author's approval as a new dev dependency. (2) Claim confidence is shown in a list next to the prose, not on the prose itself: `answer_markdown` is not split per claim, so a `[n]` marker cannot carry its claim's confidence. (3) The page is light-theme only (the `.dark` tokens exist but nothing switches them on); a dark theme would need the code-highlight palette in `app/globals.css` redone for contrast.
- Exact model IDs (Gemini Flash, Groq model, judge model, Cohere rerank model) are pinned in config at implementation time after checking current availability and free-tier limits. They are never assumed from memory. The embedding model is the exception: it was verified on 2026-09-26 (Phase 1) and is a default in `Settings`, since it is tied to the index. The Gemini generator was pinned in 3.01 (D46, 2026-10-06); the Groq model and the judge in 4.01 (D48, 2026-10-08); the Cohere rerank model in 6.01 (D55, 2026-10-12).
- **Phase 6 decision (6.01, 2026-10-12), what stays open.** (1) **Resolved 2026-10-13: the Trial key accepts
  `rerank-v4.0-pro`** (the first real call returned 200). Before that it was unverified: `COHERE_API_KEY` was not in
  `.env`, so 6.01 made no real call. The first real call settles it; if the
  key rejects the ID, switch `RERANK_MODEL` to `rerank-v4.0-fast` (already priced) and say so in that PR. (2) Cohere's
  pages do not say what a monthly-limit 429 looks like (the API reference has only "Too many requests", a `message` and
  an `id`), whether a 429 carries `Retry-After`, whether the 1,000-call month is a calendar month, or whether it is one
  pool for all endpoints. The adapter treats `Retry-After` as optional. (3) Rerank latency for 40 documents of up to
  about 450 tokens is not published (a third-party leaderboard shows about 1 s per call for both v4 models on another
  workload; not relied on). 6.04 records the stage's p50 and p95; a 3 s timeout that is too tight shows up as degraded
  rows, which are never written to a baseline. (4) The trial's 10 requests a minute means one manual pass of the 30
  golden questions takes at least 3 minutes and must pace its uncached calls (6.04). The 1,000 calls a month are shared
  with development: 31 days at the cap of 30 is 930 of them. (5) NFR-2 says degraded modes are explicit in the
  UI, but nothing shows a rerank degradation: the collapsed debug row has "Rerank used", and the reason lives in
  `request_logs.rerank_error` and the logs only. A visible notice needs a new field in `meta`, an API contract change
  (AGENTS §5), so it is not built in Phase 6 and is moot while the deployed demo has rerank off. (6) `relevance_score` is
  documented as normalized to `[0, 1]`, but Cohere says 0.9 is not "2x more relevant" than 0.45 and nothing says it is
  comparable across queries. That matters before `CONFIDENCE_W_RERANK` goes above 0 (see the guard item below). (7) At
  list price one rerank call ($2.50 per 1K) costs more than the whole shadow cost of a `hybrid` request in the committed
  baseline ($1.69 per 1K requests, `n` = 30), so the lift analysis of 6.05 should state what the lift costs.
- **Phase 6 adapter (6.02, 2026-10-12), what stays open.** (1) The adapter's tests run the real `cohere` 7.2.0 client over
  a mock transport on fixtures that follow the documented response shape: **none is recorded**, because no real call has
  been made (no key in `.env`; the tally stays at 0). The first real call (6.04) should be compared with
  `tests/fixtures/cohere/rerank_success.json` and the fixture replaced by a recording if the shape differs (a `Retry-After`
  on a 429 stays hypothetical until one is seen). (2) The SDK has no public `close`; the adapter ends its client with
  `__aexit__`, the context-manager exit the SDK documents for this. Re-check on an SDK upgrade. (3) The check that
  `RERANK_PROVIDER=cohere` has a key and a model lives in `runtime.build_reranker`, like Gemini's in `open_runtime`:
  `Settings` accepts the combination; 6.03 wired the builder into `open_runtime`.
- **Phase 6 request path (6.03, 2026-10-12), what stays open.** Nothing is switched on anywhere: the default
  `RERANK_PROVIDER=none` leaves a request exactly as it was, and tests use `FakeReranker` only. Decisions taken by the
  Agent for the Author to veto: (1) a **failing cap reserve** (a database error) is fail-closed and logged as
  `rerank_error = unavailable`, the nearest of the six codes of Tech §8; a seventh code would only need the Author's
  word (the column is free text, no migration). (2) An answer whose rerank **degraded is not stored** in the answer
  cache, so a reranked key never serves an RRF-order answer; the price is that, while the cap is reached, repeats of a
  question are not cached either (moot while the deployed demo has rerank off). (3) The cap applies in every
  environment but `APP_ENV=eval`, the local dev database included: a `grounded ask --golden` run with
  `RERANK_PROVIDER=cohere` outside eval mode degrades after `RERANK_DAILY_CAP` questions, and the manual rerank evals
  must run with `APP_ENV=eval` (Tech §15.6). (4) The shadow cost charges a call answered by the dev/eval rerank cache
  as a call, like the query embedding (Tech §14). (5) An answer-cache **hit** reports `meta.rerank_used = false`
  (this request did no rerank) although the stored answer may have been reranked; the collapsed debug row shows the
  hit through `cache_hit`. (6) `confidence.py` was read against a reranked request and needed no change: the `rerank`
  component is the maximum score of the cited chunks, `0.0` when degraded, and with `CONFIDENCE_W_RERANK = 0` it does
  not move the number (tested). The guard item about the weight above 0 (below) is unchanged. (7) `trace.retrieved_section_ids`
  stays the RRF candidates in RRF order, the context shows the reranked selection; 6.04 decides how the retrieval
  eval reports the full reranked list.
- **Phase 6 evals (6.04a, 2026-10-12), what stays open.** The code, the second promptfoo config and the runbook
  ([runbooks/rerank-eval.md](runbooks/rerank-eval.md)) are built; **no real call was made** (no key in `.env`, tally 0
  of 150), so the real runs, the answer to "does the Trial key accept `rerank-v4.0-pro`" and both baseline rows are
  **pending-Author** (ticket 6.04b): the keys in `.env`, then the runbook steps 3 to 7. Decisions taken by the Agent
  for the Author to veto: (1) the pacer sits **between the rerank cache and the adapter**, not in front of the cache: the
  cache is the only layer that knows a call will miss, so a hit is neither delayed nor counted (Tech §8). (2) The
  pacer's wait happens inside `rerank()`, so the pipeline's stage scope is `RERANK_TIMEOUT_S` plus the pacer's
  allowance (0 for every request-path reranker); the adapter's own timeout still bounds the call. A consequence the
  Author may dislike: in the promptfoo run the `rerank` stage time, and with it `latency_ms.total` of a
  `hybrid_rerank` case, can include a wait (the retrieval eval's rerank latency cannot). (3) The rerank latency and
  call counts are in the **gitignored results file** (as the ticket says), not in the baseline row, which must keep
  every committed byte: 6.04b copies them into the baseline PR description, and 6.05 cites that. (4) A plain mode of
  the retrieval eval is scored without rerank fields even with `RERANK_PROVIDER=cohere` in `.env`, so its
  `retrieval_config_hash` stays that of the committed row. (5) A `hybrid_rerank` generation row is refused when a case
  has `rerank_used` false or a `rerank_error`; a case that does not say (null, a file from before 6.03) is not refused
  on that rule. (6) `--write-baseline` of the retrieval eval now writes a row without thresholds without a
  `thresholds` key, as the committed ones are: before, adding any row would have added `"thresholds": {}` to `dense`
  and `fts` and broken the rule that existing rows stay byte-identical. (7) `grounded ask --golden` got no new mode: it
  reranks whenever `RERANK_PROVIDER=cohere`; its summary counts `rerank_used` and the degraded questions. (8) Two
  existing tests pinned `hybrid_rerank` as an unknown mode and were changed with the feature (`mode_of` and the CLI's
  list of configs). (9) The generation gate is not run on a rerank-only results file: it fails closed without the
  gated `hybrid` config in the run; the check is `grounded eval baseline`.
- **Phase 6 closed (6.04b, 2026-10-14).** The Author ran the runbook by hand on 2026-10-13: the first call (the Trial key
  accepts `rerank-v4.0-pro`), the retrieval comparison (24 live calls, latency p50 578 / p95 906 ms), `grounded eval diff`,
  and the generation run. Its smoke run failed three times that afternoon on Gemini `503 high demand` and 40 s timeouts
  (Google's side; nothing was written) and passed that evening; the one full run had 0 errors and no degraded case.
  Cohere tally: **30 of 150** (1 + 24 + 1 + 4, counted from the rerank cache), as the runbook expected. What stays open:
  (1) q003 (install FastAPI without the Cloud CLI) loses nDCG@5 under rerank because the reranker puts
  `index.md#without-fastapi-cloud-cli` first, a section that answers the question but is not among its labels: a candidate
  for golden set `v2` (`v1` is not edited, it is referenced by the baselines); (2) `hybrid_rerank` schema first-try validity
  is 0.967 (one retry in 30), not attributed to rerank, ungated; (3) switching rerank on in the demo needs a paid Cohere key
  and the Author's decision (D55 keeps it off); (4) the items under "Still open" below.
- **Phase 6 closeout (6.05, 2026-10-12): code complete, not closed (historical: done by 6.04b, the item above). Pending-Author list.** The exit criteria are checked in
  §9 (degradation tested; rows and lift report missing). No real call was made in Phase 6 (tally 0 of 150), no number
  of the lift exists, and none is written anywhere. What the Author does, in order (the commands are in
  [runbooks/rerank-eval.md](runbooks/rerank-eval.md), which says which are copy and which are typed):
  (1) put `COHERE_API_KEY`, `GEMINI_API_KEY` and `GROQ_API_KEY` in the root `.env` (never in a chat, a PR or another file),
  with `RERANK_PROVIDER=cohere`, `RERANK_MODEL=rerank-v4.0-pro`, `GEMINI_MODEL`, `GROQ_MODEL` and `JUDGE_MODEL` (step 1);
  (2) the first real call, which settles whether the **Trial key accepts `rerank-v4.0-pro`**: if not, `rerank-v4.0-fast`
  and a line in the PR (D55) (step 3); (3) the retrieval comparison run (`hybrid` next to `hybrid_rerank`, up to 24 live
  calls, about 3 minutes), keep the file with the live latency, then `grounded eval diff` (steps 4 and 5);
  (4) the generation run, smoke first, then the one authorized full run (step 6); (5) the baseline PR
  `eval: update baseline (add hybrid_rerank rows)` on the conditions the Author set: only added rows, every existing row and
  threshold byte-identical (`git diff`), numbers from `--write-baseline` and `grounded eval baseline` only, never an
  `inconclusive` or degraded run, no thresholds on the new rows, the `run-eval` label, the Author's approval of the rows
  (step 7); the README eval block is re-pasted in the same PR (a test fails until it is), and
  `tests/unit/test_rerank_readme.py` then also fails until the draft line "Lift: not yet measured" is replaced,
  so the PR stays red until (6) is done in it (R.31); (6) in the same PR, fill the empty `rerank-lift` block of the README section "Re-ranking: what it bought" from `grounded eval report` and
  `grounded eval diff`, write the reading (nDCG@5 and MRR lift with `n`, notable wins and losses, the cost against the lift,
  a recommendation; "no lift" is valid), fix the rerank latency cells of "Cost and latency", then mark Phase 6 done in the
  README roadmap, the PRD status line, `tickets/README.md` (6.04, 6.05) and here; (7) set `RERANK_PROVIDER=none` in `.env`
  again after the runs (the first promptfoo config needs it off).
  Still open and not part of the runs: whether to confirm or veto D55 (model, cap 30, timeout 3 s), which the Agent decided
  while the Author was away; the later decision to give `CONFIDENCE_W_RERANK` a weight above 0 (Author-owned
  `confidence.py` and the guard of R.17, after the lift is known and after the rerank score's comparability is read, see the
  6.01 item 6); the visible "rerank degraded" notice (a `meta` field, an API contract change, moot while the demo has rerank
  off); serving rerank to real users (a paid Cohere key set only in the hosted environment, or a local cross-encoder:
  documented in Tech §8, not built); replacing the documented-shape fixture `tests/fixtures/cohere/rerank_success.json` with a
  recording if the first real call differs; and what Cohere's pages do not say (the 429 body and `Retry-After`, whether the
  1,000 calls are a calendar month and one pool).
  Decisions taken by the Agent in 6.05, for the Author to veto: (a) `grounded eval diff` takes the grade of each label from
  the golden-set file (a results file does not keep it) and refuses a file whose sha256 is not the one the run recorded;
  (b) the refusal rules are listed in Tech §15.2; (c) a tie is a difference of at most 1e-9 in nDCG@5, wins and losses are
  counted by nDCG@5 only, and the per-question table puts losses first; (d) the tool accepts any two configs of a results
  file, and applies the extra checks only to `hybrid` against `hybrid_rerank`; (e) the README roadmap got a 🟡 state, "code
  complete, not closed", instead of ✅ or ⬜; (f) `test_rerank_readme.py` makes the baseline PR of 6.04b fail until the README
  draft line is replaced, so a stale "not measured" cannot survive a merge of the rows.
- Free-tier limits of `gemini-3.5-flash-lite` (read from the Author's AI Studio rate-limit page, project `grounded`, 2026-10-06; the docs only point to that dashboard): **500 requests per day** (the Limit line sits on the labelled 500 tick). RPM (15) and TPM (250K) are read off the chart as the midpoint of the axis, they are not printed, so treat them as approximate. For comparison `gemini-3.6-flash` showed 5 RPM, 20 RPD and ~250K TPM. The daily quota resets at midnight Pacific time. Ticket 5.01 set `DAILY_LLM_BUDGET` to 300, below 500, and every retry counts as a request.
- The current list price of `gemini-embedding-001`: the pricing page now lists only `gemini-embedding-2` ($0.20 per 1M text tokens). `pricing.toml` uses $0.15 per 1M input tokens from Google's general-availability post (2025-07-14), a dated announcement and not a row of today's page. Re-check it if the page lists the model again.
- `gemini-embedding-001` is still served (shutdown date 2028-05-14, Google's deprecations page, 2026-10-06), but Google's recommended replacement is `gemini-embedding-2`. Moving to it is a new index version (new vectors, new baselines) and is not planned in this project's phases.
- `gemini-3.5-flash-lite` has a single list price ($0.30 / $2.50 per 1M input / output tokens). The 3.6, 3.7 and 3.8 Flash prices double on 2027-01-01 (from $0.75 / $3.75 to $1.50 / $7.50), which matters only if the project moves to one of them.
- Limits of `openai/gpt-oss-120b` on Groq (`console.groq.com/docs/rate-limits`, read 2026-10-08; the page has a Free Plan tab and a Developer Plan tab): Free **30 RPM, 1K RPD, 8K TPM, 200K TPD**; Developer 1K RPM, 500K RPD, 250K TPM, no TPD listed. The page calls the table a summary with possible exceptions and sends the reader to the account's Limits page, which needs a login, so the Author's own numbers were unverified until the first real call in 4.02 (2026-10-08): the response headers `x-ratelimit-limit-requests: 1000` (requests per day) and `x-ratelimit-limit-tokens: 8000` (tokens per minute) are the Free Plan numbers, so the account is on the Free Plan. Cached tokens do not count. The docs do not say whether a request's `max_completion_tokens` is reserved against TPM (still unverified). Reasoning tokens count inside `max_completion_tokens` and inside `usage.completion_tokens` (4.02, Tech §9.1). A 429 carries `retry-after` in seconds (set only on a 429). Ticket 4.09 reads the Limits page before the first full run. A TPD stop ends a run as `inconclusive`, and the eval cache keeps what was already paid for.
- Groq `reasoning_effort` for `openai/gpt-oss-120b` accepts `low`, `medium` and `high` (default `medium`), and Groq's reasoning page says the reasoning chains "are part of the token output". With 8K TPM, `low` saves a lot of tokens per judge call but may change verdict quality. Decided in 4.02: the `Settings` field `GROQ_REASONING_EFFORT`, default `low`. The judge agreement (4.11) was to show whether the choice hurt; 4.11b could not settle it (no run at a higher effort to compare with, see the correctness-rubric item at the end of this section).
- Rate-limit and budget numbers are set below current free-tier limits: decided in 5.01 (2026-10-11), see D31 and the items above. `RATE_LIMIT_PER_MIN=5`, `RATE_LIMIT_PER_DAY=20`, `DAILY_LLM_BUDGET=300`.
- **Judge budget of a full run (4.06, for 4.09).** The 4.06 run on 3 questions made 10 judge calls: a faithfulness call whose claim cites three chunks took about 1.9K input tokens, a correctness call about 1.3K. Extrapolated to the 30 golden questions (about 25 answered `hybrid` answers with 2-3 claims each, and 60 correctness calls), a full run needs roughly 180K tokens against the free plan's 200K per day. That is an estimate from two answers, not a measurement, and it leaves no room for retries or a second attempt: 4.09 should read the account's Limits page first, expect a TPD stop to be possible, and rely on the eval cache to finish on the next day. (Superseded by the measured run below, which came to about 145K.)
- **Judge budget of the first full run, measured (4.09b, 2026-10-08).** One full run (30 questions, both configs, `-j 1`,
  Groq Free Plan) made 103 live judge calls (the eval cache replayed 10 more from earlier tickets), about 144.6K Groq
  tokens (133,436 input + 11,144 output, 4,943 of the output reasoning tokens), below the 180K estimate above and
  inside the 200K per day. It waited out 68 per-minute 429s (457 s of `Retry-After`) and took 12 min 55 s; the Gemini
  generator made 54 live calls (about 110K tokens) with no 429 and no timeout. These come from the run's log and eval
  cache (gitignored), not from a committed file. The day's headroom was small (earlier tickets had already spent part of
  it), so a second full run with a changed prompt on the same day is not safe; re-running the identical command is free.
- **Generation baseline tooling (4.09a), open items.** (1) A generation baseline row's `git_sha` is the repository's HEAD
  when `grounded eval baseline` runs, not when promptfoo ran (promptfoo's file does not record it), so the baseline PR
  must write it from the checkout that ran the eval, before any other commit. A check of the results file's date
  against HEAD's commit date would catch a mistake; not built. (2) The first `hybrid` thresholds are the table of Tech
  §15.5 as a constant (`evals/generation_baseline.py:INITIAL_THRESHOLDS`), copied once into the baseline file, which the
  Author approves in the baseline PR. A floor above what the first run measures (faithfulness 0.85) makes the new
  baseline fail its own gate: the command says so and the Author decides. *Resolved in #76:* the Author approved the
  numbers and the thresholds as they are, and the baseline passed its own gate. (3) The PRD §8 targets are constants in
  `evals/report.py` too (`met` / `not met` in the README); a change to PRD §8 must change both. The Groq daily budget of
  the first full run is the item above ("Judge budget of a full run").
- **`eval_runs` insert on `main` (4.10c), waiting for the Author's go.** The step and `grounded eval record` are in `eval.yml`
  but disabled: it writes to the production Neon `eval_runs` with the owner role, which AGENTS.md §5 and the ticket
  reserve for the Author. To enable it, set the repository variable `EVAL_RECORD_RUNS` to `true`; the first row appears
  after the next push to `main` whose eval got a verdict. Open points the Author may want to decide first: `status` is
  the run's verdict on every row, `no_rag` stores `none` as `index_config_hash`, and a CI re-run adds rows (DB.md §4).
  **Status at the Phase 4 closeout (2026-10-10):** the variable is not set (`gh variable list` is empty), and the step
  writes to a production `eval_runs` table that exists only once Neon production is migrated (5.09, still `todo`). So
  the Author sets `EVAL_RECORD_RUNS=true` after 5.09, not before; Phase 4 closes with the step shipped and disabled.
  **Enabled on 2026-10-26** (Phase 8, set by the Agent at the Author's authorization); rows reach the dashboard.
- ~~The generation gate says `fail`, not `inconclusive`, when every generator call of a gated config failed (found in
  4.10c).~~ Fixed in #80: a config with no answered case has no index to compare (Tech §15.5, "As built in 4.08",
  item 7), so a total outage is `inconclusive`.
- **CI eval cache scope (4.10b), open item.** The eval LLM cache of a PR run is visible to that PR only (GitHub scopes a
  cache to the ref that saved it; `main` cannot read a PR's), so after a merge that changed a prompt, a model or retrieval,
  the first `main` run pays for the changed calls once more (about 145K Groq tokens for a full judge run, against a
  200K daily quota). `eval.yml` runs on every push to `main`, but a merge that changed nothing the eval sees replays
  from `main`'s cache. Not built: handing the PR's cache file to the `main` run through an artifact, or running the
  `main` eval only when `backend/prompts`, retrieval or the eval config changed. Revisit after the first merges that
  change quality-affecting code.
- **Transient 5xx in the eval path (found in the first `push`-to-`main` run, GitHub Actions run 37817266433).** Gemini
  answered most `generateContent` calls of that run with `503` "high demand", 25 of 30 `hybrid` and 21 of 30 `no_rag`
  cases were lost, and the run ended `inconclusive` (the 20% rule, Tech §15.5). The eval wrapper now waits out a
  `ProviderUnavailable` with a doubling backoff inside the same bounded total as the 429 (Tech §15.6,
  `EVAL_UNAVAILABLE_RETRIES`, `EVAL_UNAVAILABLE_WAIT_S`). Not verified against the real API (no real call was made for
  the fix; the tests use scripted providers), and a spell of 503s longer than the 75 s of waits still costs the case:
  whether 4 retries are enough is for the next real `main` run to show, and the two settings are the knobs.
  **Status at the Phase 4 closeout:** five real runs have used the fix (`main` pushes 37820274623, 37843958678,
  37844464091, 37906313627 and the demo PR run 38044085266). None shows a generator `ProviderUnavailable` in its
  errors-by-kind line (37820274623 has one `ProviderTimeout`), so the fix has not met a 503 spell since; whether it
  would have saved 37817266433 is unknown. Still open until a spell happens again.
- The judge assertions (4.06) pay about a second of imports per judged assertion call, two per row, because `grounded.runtime`, where `open_judge` lives, imports the Gemini SDK. A module that builds the judge without it would cut that; not done, since it is small next to the 8K tokens-per-minute pacing.
- A missing `GROQ_API_KEY` or `JUDGE_MODEL` is found by the first judged assertion of a real run (every judge component of the run is then `errored` with `ProviderConfigError`, and the run stops asking), after generator calls were spent. A check in the test generator, which runs first, would find it before any quota is used; the generator calls are cached, so the cost of the late discovery is one re-run, not lost quota.
- ~~The answer cache (3.13) stores a finished answer, and its key did not include the confidence weights.~~ Closed in
  3.13: the key now includes a hash of the confidence config (Tech §11), so a change of `CONFIDENCE_*` is a cache miss.
  The alternative, computing confidence on read, would have needed the retrieval signals stored next to the answer.
- The question normalization of the cache key and `question_hash` lowercases the text (Tech §11), so `Path` and
  `path`, `Body` and `body` are one key, although in the FastAPI docs a class and a concept can differ. Accepted for
  now (Phase 3 review #9); revisit if Phase 4 or the logs show a wrong cached answer for a case-only difference.
  Phase 4 could not show one: eval mode runs with the answer cache off (Tech §15.6), so the question stays open for the
  logs of Phase 5 and later.
- A client disconnect cancels the request (`CancelledError`, a `BaseException`), and no `request_logs` row is written
  (Phase 3 review #10). Not handled by the request deadline of 5.08, which only covers its own expiry: a disconnect
  is a cancellation from outside, still open.
- Hybrid retrieval was below dense in the first ablation (ticket 2.07, README "Retrieval ablation"). Not tried, because
  tuning against the golden set needs an explicit decision (AGENTS.md §13): a lexical query closer to BM25 (AND-first,
  or weighting rare terms), a smaller weight or a shorter list (`K_FTS`) for the lexical side, `RRF_K`. Any of them
  would be a separate PR that says it was tuned on the golden set. Phase 4 adds a generation-side symptom of the same
  weakness: the baseline's two false refusals (q016 and q026, the only `refusal_correctness` errors of `hybrid`) are
  retrieval failures, the same two questions the README's retrieval reading names (the reading is in the 4.09b PR
  description, #76). A retrieval fix or the Phase 6 rerank should therefore show in the generation table too, not only
  in Recall.
- ~~The answer-cache key is built before generation, with the configured generator's `generator_model` and generation
  parameters, so an answer from a fallback provider would be stored under the primary's key and served as the primary's
  for up to 30 days.~~ Resolved by D57c (7.01, 2026-10-14): **an answer from a fallback provider is not stored** in the
  answer cache. The key and the schema do not change, and the rule is the one already used for a degraded-rerank answer
  (Tech §11). 7.04 applies it where the pipeline stores an answer and tests it.
- `thinking_level` is read twice: by the Gemini adapter (`runtime.py`) and by `GenerationParams` for the cache key, and
  it is hashed whatever the provider. The plan was to move it to the provider in Phase 4, when Groq arrives: each
  adapter exposes the parameters that change its answer, and the key hashes those (R.16, Author's decision of
  2026-10-07). **Not done in Phase 4:** Groq arrived only as the judge, never as a generator, so nothing forced the move.
  `GROQ_REASONING_EFFORT` (4.02) is another such parameter: it is not in the answer-cache key, so the move to the
  provider has to include it. The eval LLM cache (4.03) already hashes both, per provider and only the knob that
  provider uses, through `generation/params.py:adapter_params(settings, provider)`: a second reading of `Settings`,
  the one the move replaces. **Still open after Phase 7's decision (D57c, 2026-10-14), and not needed now:** no
  fallback answer is ever stored under a key, so the key never has to say which provider's settings made an answer, and
  every stored answer comes from the first entry of `GENERATOR_PROVIDERS` (Gemini in the deployment), whose
  `thinking_level` is already in the key. The move becomes necessary in two cases: (1) fallback answers are ever
  cached; (2) `groq` can be the **first** entry outside eval mode (`Settings` allows `GENERATOR_PROVIDERS=groq,gemini`,
  and `build_provider` refused it only until the router existed): its answers would be stored under a key without the
  reasoning effort. **7.04 refused it (2026-10-15, the Agent's choice for the Author to revisit):** `build_provider`
  refuses a first entry that is not `gemini` (or `fake`) at startup, with an error that names the reason (Tech §4,
  §10); Groq stays the fallback and the judge. The other way out, moving `thinking_level` and `GROQ_REASONING_EFFORT`
  into the providers and the key (so `groq` could be first), is **still the Author's decision** and nothing needs it
  today: the refusal costs only the ability to run Groq as the primary in the deployment, which no phase asks for.
- **Phase 7 decision (7.01, 2026-10-14, D57), what stays open.** (1) *Instances.* The docs give no number for the
  instances a burst creates or for how long an idle one lives, and whether the backend project has Fluid compute on
  (V13 of the Vercel runbook) was not checked. At the demo's cap of 300 LLM calls a day one warm instance serves most
  requests, so the per-instance breaker (D57a) costs, per cold instance, one failed call to a provider whose breaker
  is open elsewhere. Not measured. (2) *The Gemini 429 payload.* The adapter reads a `QuotaFailure` whose quota ID
  contains `PerDay` (daily quota) and a `RetryInfo.retryDelay`, else a `Retry-After` header. Every committed
  Gemini 429 body is hand-built (the two `generate_429_*.json` fixtures are marked `"_synthetic": true`, the embedder's
  test payloads are written by hand), and Google's pages do not describe the `generateContent`
  429 body: `ai.google.dev/gemini-api/docs/api-errors` (2026-09-20) lists `rate_limit_exceeded` and `quota_exceeded`
  but says it applies to the Interactions API. If the real body differs, `is_quota` is false, a daily 429 opens the
  breaker for 60 s and each instance re-probes it every minute (one wasted call a minute, no wrong answer). Replace
  the fixtures with recordings when a real 429 is seen; the router logs every open with its reason and duration so the
  first real one shows what was derived. (3) *Groq.* The daily reset time is not documented; the `retry-after` of a
  daily 429 was not recorded (the one observation kept only the message), and the adapter's `is_quota` guess reads the
  message (`(TPD)`, `(RPD)`, "per day"), which the one real `(TPD)` message matched. The 68 per-minute 429s of the
  4.09b run advertised `retry-after` waits of 1 to 20 s. What the API answers to one request larger than the TPM, and whether
  `max_completion_tokens` counts against TPM before the call, are not in Groq's docs (its error page calls a 413 only
  "request body too large"; community reports of a 413 "Request too large ... on tokens per minute" exist, and the
  thread could not be read): unverified. (4) *Fallback capacity.* Groq's free plan is 8K tokens a minute and 200K a day,
  for the whole organization, which the CI judge shares (a full eval run took about 145K, 4.09b). The local result
  files of the two real 30-question runs (2026-10-08 `hybrid`, 2026-10-13 `hybrid_rerank`; Gemini token counts, not
  Groq's) show an input of 2,676 (p50), 3,887 (p95) and 5,511 (max) tokens for the deployed configuration, 2,213, 3,567
  and 7,880 with rerank, and an output of about 300 (p50) to 650 (p95): about 2 to 3 questions a minute and 65 to 80 a
  day at the median, one request of 7,880 plus 1,266 tokens would not fit a window, and five maximum-size chunks (1,356
  tokens, Tech §5.5) would make about 7.4K tokens of input. All unmeasured on Groq itself. On a day with evals the
  fallback can be exhausted as well: Tech §10's all-open 503. (5) *Gemini SDK retries.* Google's troubleshooting page
  (2026-10-13) says the official SDKs retry a 429 or 5xx up to four times; `google-genai` 2.25.0 as `runtime.py`
  builds the client has `retry_options=None` (checked 2026-10-14: no retry), so a 429 reaches the adapter. A retry
  inside the SDK would sleep in the request path and turn a 429 into a timeout, so 7.04 pins one attempt explicitly
  instead of relying on the default (done: `runtime.gemini_http_options()`, `HttpRetryOptions(attempts=1)`, pinned by
  `tests/unit/test_runtime_providers.py`). (6) *The deadline.* One LLM attempt may take 12 s and the request deadline is 25 s
  (D53), so of a Gemini attempt, its validation retry and a Groq attempt at their timeouts only two fit; the router (or
  the pipeline) must look at the time left before it starts an attempt. D53 is not changed here. **7.02 designed the
  rule (the Author reviews it):** the router reads a `time_left` hook before every call and starts a call only if the
  time left holds its whole timeout; otherwise it raises `RouterDeadlineError`, which 7.04 maps to the 504, and it never
  shortens the timeout (Tech §10, "Contract (7.02)"). Not measured: how often the third attempt is refused in practice.
  *Phase 7 review (2026-10-26):* the second attempt is refused too when the first one **timed out**. A timed-out
  Gemini call used its whole 12 s, so Groq starts only if the request reached the LLM stage within 1 s
  (`REQUEST_DEADLINE_S − 2 × LLM_TIMEOUT_S`), which embedding plus retrieval usually exceed. In practice a Gemini
  timeout is then a 504, not a fallback (FR-15, D30), until `BREAKER_FAILURE_THRESHOLD` timeouts open Gemini's breaker
  and later requests go straight to Groq; a 429 or a 5xx is unaffected. Pinned by a test as it is (Tech §10, "The
  deadline rule"). **Open, the Author's call (D53):** keep it, or give the primary a shorter timeout than the fallback
  so `REQUEST_DEADLINE_S − before_llm − T_primary ≥ T_fallback`. Not measured yet: how long requests take before the
  LLM stage, and how often a Gemini attempt times out (`request_logs.latency_llm_ms` of the 504 rows).
  (7) *Time zones.* The midnight-Pacific reset needs `zoneinfo`. `tzdata` is locked for Windows only (a psycopg
  dependency, `uv.lock`); Linux uses the system database, which Vercel's Python runtime may or may not have
  (unverified). If the zone cannot be loaded, the reset counts as not derivable (900 s) and the router logs a warning;
  a new dependency would be the Author's call. (8) *Monotonic time on an idle instance (7.03 review).* The breaker's
  durations count on the monotonic clock (`RouterClock.monotonic`). How that clock behaves while a Vercel instance is
  frozen is not documented (unverified): if it stood still, a daily-quota open (Gemini: until midnight Pacific, up to
  about 24 h) could outlast the real reset on that instance until it is recycled. The direction is fail-safe (the
  provider is skipped longer, never hammered, and the other one answers). A cheap mitigation is not done: for a
  `QUOTA_RESET` open, also keep the wall-clock reset instant and treat the breaker as elapsed once the wall clock
  passes it. It would change `CircuitBreaker.open_for`, which would take that instant as a parameter.
- **Phase 7 closed (7.04b, 2026-10-15).** The router is in the request path (7.04a, #127), both exit criteria pass by
  tests (§9) and `grounded demo-fallback` shows the fallback, the breaker skip and the trial with fakes only. **Nothing in
  Phase 7 touched a real provider** (the Author's rule): no real Gemini 429, no real Groq call. What stays open, all
  pending-Author unless noted: (1) *The 7.02 router cases.* The Author's review (and extension) of the router's scenarios
  in `tests/unit/test_router.py` was agreed to come after the phase, in a follow-up PR; it is the open criterion of 7.02.
  The review sheet (every case by Tech §10 row, candidate extra cases, the decisions to confirm, what to tick) is
  `tickets/phase-7/7.02-case-review.md`.
  (2) *Groq as the first entry and the cache key.* `build_provider` refuses it (7.04a); the other way out, moving
  `thinking_level` and `GROQ_REASONING_EFFORT` into the providers and the answer-cache key, is the Author's decision and
  nothing needs it today (see the `thinking_level` item above). (3) *Real recordings.* The Gemini 429 fixtures
  (`generate_429_*.json`) and the Groq 429 and 5xx fixtures are hand-made (the Gemini ones are marked `_synthetic`); replace them with recordings
  when a real Gemini 429 (per-minute and per-day body) and a Groq daily 429 (its `retry-after`) are seen. The tools are
  ready (PR #129): `record_generate_fixture.py` of both providers has a `--burst N` option (default 1, hard cap 40) for
  the per-minute 429 (`error 429_per_minute` for Gemini, `429_per_minute` for Groq) and Groq has the modes
  `429_per_minute` and `429_daily_quota`; a daily 429 is never provoked, it is recorded right after a real one happened.
  The recorded body is scrubbed (the `org_...` id of a Groq daily 429, request ids, key shapes). The router logs
  every open with its reason and how the time was derived (`breaker opened`: `reason`, `open_s`, `derived`), so the first
  real one shows what was read. (4) *Instances and the clock.* How many Vercel function instances a burst creates, whether
  Fluid compute is on (V13) and how the monotonic clock behaves while an instance is frozen are unverified (items (1) and
  (8) of the Phase 7 decision above). (5) *The Vercel environment.* Setting `GROQ_API_KEY` and `GROQ_MODEL` on the backend
  project is the Author's step; Phase 7 set nothing in Vercel, Neon or GitHub. **Done on 2026-10-23** in the new Vercel
  account (see the item on the account move): the startup line `generator providers ready` lists `["gemini", "groq"]`,
  `primary_only` false, and there is no `fallback provider skipped` WARNING. No production request has used Groq yet
  (*superseded on 2026-12-01*, see "Phase 8 closed").
  **The runbook discrepancy is settled (PR #129):** the Vercel runbook told the Author **not** to set `GROQ_API_KEY`,
  true while Groq was only the eval judge. It now documents the pair as the **optional** step 3.2a (the two
  `vercel env add` commands, the key typed at the prompt, the redeploy, and a check: the startup line
  `generator providers ready` lists `gemini` and `groq` and there is no `fallback provider skipped` WARNING). Setting
  it stays the Author's action and decision, because the Groq free plan (8K tokens a minute, about 65 to 80 questions a
  day at the median size) is shared with the CI judge and `DAILY_LLM_BUDGET` counts Groq calls too; nothing in
  production changed. (6) *A docstring of the Author-owned `router.py`.* It words
  `breakers_enabled=False` as "eval mode and nothing else" and says `Settings` enforces the single provider; since 7.04a
  `grounded ask` (single question and `--golden`) also builds the router primary only, without breakers or fallbacks, so
  its golden batch keeps waiting out a 429 and stopping at a daily quota on the provider's own errors (Tech §10, "Wired
  in 7.04"). The sentence needs updating by the Author; the Agent did not edit the file. (7) *Draft text.* The README's
  "Resilience" section and the Phase 7 roadmap line are drafts for the Author's final edit.
- `strip_urls` (Tech §9.6) is a regex, not a Markdown parser: a URL between escaped backticks, or after a "fence" with
  four spaces of indentation, or a bare e-mail address (GFM makes it a `mailto:` link) passes it. Reference
  definitions and `<scheme:…>` autolinks are removed since R.17. The guarantee is planned for the frontend (Phase 5):
  `react-markdown` with `a` and `img` disallowed (`unwrapDisallowed`), and claims and follow-up questions rendered as
  plain text (R.16).
- Confidence invariant 4 and its `Settings` guard (`self_carry_worst_case`) assume rerank off: the weakest support has
  no rerank score. When Phase 6 sets `CONFIDENCE_W_RERANK` above 0, decide what "weakest support" means for a chunk
  that retrieval found weakly but the reranker scores high, and extend the guard and its equality test (R.17).
- Judge–human agreement (4.11) was measured on 20 items, one rater (the Author, who wrote the rubrics), and the real
  baseline run has no `NOT_SUPPORTED` verdict, so the sample has four synthetic controls and cannot show whether the judge
  catches a borderline unsupported *real* claim. The degraded-prompt run of the gate demonstration (4.12) was expected to
  produce real `NOT_SUPPORTED` verdicts; a second sheet drawn from it (the same tool, another seed and results file) would measure that,
  if the agreement number is thin or low. **Status after 4.11b** (the result is in README Evaluation and
  `eval/judge_agreement/README.md`): the number is thin in exactly that respect. Faithfulness agreed on all 10 items, but
  only 6 are real claims, all `SUPPORTED`, and 4 are easy synthetic controls, so the faithfulness baseline of 1.000 is
  not validated for a subtly unsupported claim. Open: draw the second sheet from a run that has real `NOT_SUPPORTED`
  verdicts and label it, and ideally have a second rater who did not write the rubrics. **Status after 4.12:** the demo
  run (#86) is not such a run: only 8 of its 30 `hybrid` cases produced an answer, one of them was scored for
  faithfulness (n = 1, 1.000), so it has no real `NOT_SUPPORTED` verdict. A degraded prompt that produces *answers*
  with unsupported claims is needed, and the six instruction edits of the finding below did not move faithfulness
  either, on this model.
- **Correctness rubric boundary (from the 4.11b disagreements).** Correctness agreed on 7 of 10 grades (kappa below the
  0.8 target), and the three misses (a07, a09, a16) sit on the rubric's own boundaries: *main point* against *an
  important part left out*, and *a wrong detail that does not reverse the main point*. Three items cannot say whether
  the rubric or the judge is the outlier. Open for the Author: whether to write `judge_correctness_v2` with sharper
  boundaries, which means a new judge prompt version, a re-run of the generation eval, a new baseline in its own PR
  (AGENTS.md §7) and a new agreement sheet. Not decided and not part of 4.11. The Groq reasoning-effort question above
  is not settled either: no run at a higher effort exists to compare with.
- **What the 0.8 of §8 means.** §8 says "reported (≥ 0.8 desired)" for judge-human agreement without saying whether it
  is exact agreement or Cohen's kappa, nor over which items. The 4.11b numbers show the choice matters: pooled over all 20
  items both measures meet 0.8, over the 16 real items only exact agreement does, and for correctness alone neither does
  (`eval/judge_agreement/v1.agreement.md`). Open for the Author: state the measure and the scope in §8 (for example kappa,
  per kind, on real items); `grounded eval agreement` prints all of them.
- **What the generation gate can see (found in the 4.12 demonstration).** The ticket suggested degrading `answer_v1` by
  weakening an instruction. Six such edits were tried locally on `gemini-3.5-flash-lite`, each followed by a gate run:
  deleting the "cite every claim" rule, allowing outside knowledge, narrowing the refusal rule, requiring "full explicit"
  answers, and a 15-word and an 8-word answer limit. None moved a gated metric: the output section and the schema keep
  the model citing and refusing, and the length limit only shortened the prose. The outputs were not kept
  (`eval/results/` is gitignored), so this is an account, not an artifact. The edit that did trip the gate is a
  prompt/schema **format mismatch**: PR #86 changed the `citation_ids` example from `["c1", "c3"]` to `["[c1]", "[c3]"]`,
  which the schema (`^c[1-9]$`) rejects; `schema_first_try` fell to 0.233 against the floor of 0.950 (n = 30), 22 of 30
  generator calls were `ProviderBadOutput` after their retry, and correctness and refusal accuracy (both n = 8) fell
  below their thresholds too. **What this implies:** the gate is sensitive to schema and format regressions, and (by how
  `refusal_correctness` is computed) to refusals that retrieval induces, which the baseline's q016 and q026 show but
  this closeout did not demonstrate by a run; it is insensitive, on this model, to instruction-wording regressions that
  the structured output hides. One demonstration is one data point, and another model may behave differently.
  **Consequence for the process:** a PR that changes a prompt needs a human look at the diff as well as the `run-eval`
  gate; AGENTS.md §7's label is necessary, not sufficient. Not built: a set of prompt mutations the gate must fail
  (a canary), which would turn this account into a test at the cost of a full run per mutation.
- ~~The `eval` check is not a required check, so a red gate does not block the merge button.~~ **Resolved by #88 and
  branch protection on 2026-10-10, with the Author's approval.** Found in 4.12: on the demo PR (#86) GitHub reported
  `mergeable: MERGEABLE`, `mergeStateStatus: UNSTABLE`, because `eval` was not required and, with `labeled` and
  `synchronize` as the only triggers, a PR without the label had no `eval` status at all. #88 starts the workflow on
  `opened`, `reopened`, `synchronize` and `labeled`, and the job `eval` runs whenever the PR carries `run-eval` and is
  skipped otherwise (GitHub reports a job skipped by its own `if` as successful for a required check). The orchestrator
  then added `eval` to the required status checks of `main`, a repository setting changed on the Author's explicit
  approval in chat, not a file in the repository: the list is now `backend`, `frontend`, `retrieval-eval`, `eval`,
  strict off, nothing else in the protection changed. #86 now reports `BLOCKED`. `inconclusive` still succeeds with a
  warning (consistent with D23, and not a pass). **Edge cases that remain, from #88 (Tech §17):** removing the
  `run-eval` label starts nothing, and a red status stays until the next push, which is then skipped, so removing the
  label is a human bypass; an unrelated label on a labeled PR re-runs the eval (cheap through the PR's cache, but a
  provider error is never cached); a PR created with `--label run-eval` fires `opened` and `labeled`, and the second
  cancels the first; a cancelled run superseded by a newer run of the same name does not block. **What still is not
  enforced:** the label itself. A quality-affecting PR that is not labeled is not evaluated, so AGENTS.md §7 and the
  review remain the control for adding it; making the label automatic (a path filter on `backend/prompts`, retrieval,
  chunking and the eval config) is possible and not built.
- **Free-tier headroom of the CI eval (found in the first real runs, 2026-10-08 to 2026-10-10).** Of the 10 `eval.yml`
  runs that reached a gate verdict, 1 passed (37906313627, 2026-10-09), 1 failed on purpose (the demo, 38044085266) and
  8 were `inconclusive`, all on 2026-10-08. The causes read in their logs: the Groq daily quota (the judge:
  `ProviderRateLimited (daily quota)`, 24 to 74 calls per run, in six of the runs) and Gemini 503 spells (generator
  `ProviderUnavailable`, up to 28 calls in one run). The numbers behind it: a full uncached run needs about 145K Groq
  tokens against the Free Plan's 200K a day, so one full run a day fits and two do not, and a local baseline run spends
  the same quota as CI. How the daily limit resets is **not documented** (the rate-limits page says nothing about it,
  read 2026-10-10); that it refills continuously, about 139 tokens a minute (200K over 1,440 minutes), is the Author's
  observation and unverified. Every push to `main` starts a real eval; a merge that changed nothing the eval sees
  replays from `main`'s cache and costs no call, so the cost is the quality-affecting merges and re-runs (see the cache
  scope item above). Not built, options only: run the `main` eval only when `backend/prompts`, retrieval or the eval
  config changed; schedule it; hand a PR's cache to `main`; a paid tier. Until then, expect `inconclusive` on a day that
  already spent the quota, and do not re-run hoping for another result.
- **`warm-cache.yml` still has its own copy of the setup steps** that the composite actions `eval-index` and
  `save-embeddings` hold for `ci.yml` and `eval.yml` (Tech §17, "Shared setup"). They must be kept in step by hand; moving
  `warm-cache.yml` onto the actions is small, but it is the workflow that seeds the embeddings cache, so it was left
  alone in Phase 4.
- **`ubuntu-latest` is about to point at Ubuntu 26.** All three workflows run on `ubuntu-latest` (`ci.yml`,
  `eval.yml`, `warm-cache.yml`). GitHub's annotation on the CI runs of 2026-10-10 says: "The ubuntu-latest label will
  migrate to Ubuntu 26 beginning October 19, 2026" (https://github.com/actions/runner-images/issues/14748); the
  runner-images README lists `ubuntu-latest` as Ubuntu 24.04 today, with an `ubuntu-26.04` label available, and says a
  `-latest` migration is gradual, over one to two months. The risk is a workflow that fails on the new image (Python and
  Node toolchains, the `pgvector` service, cache keys that include the OS), including the two quota-limited workflows.
  A separate task already exists; nothing was changed here.
- **The branch `phase-4/gate-demo` is kept** (PR #86 is closed unmerged right after the closeout PR merges), so the evidence of the demonstration can be
  re-run or inspected. Deleting a branch needs the Author's go (AGENTS.md §5); the Phase 2 demo branch was deleted by
  the ticket.
- Golden set v2 ideas (from the Phase 0–1 review, item #4): write questions without looking at the documentation
  (so they aren't lexical paraphrases of a section), and report metrics separately for items with `source_section`
  null and not null. Tracked in ticket 9.06.
- **Phase 8 closed (8.05, 2026-12-01).** The exit criteria pass (§9). What stays open, none of it fixed here: (1) *Live
  errors.* 4 of 22 requests failed in the first measured session; the Author saw `503 provider_unavailable`. Not diagnosed:
  `request_logs` (`outcome`, `error_code`, `provider`, the stage latencies) holds the rows of 2026-12-01, and Vercel's
  runtime logs are kept for one hour on Hobby. (2) *Fallback and retry rates.* 9 of 20 generated requests used the
  fallback and 6 of 20 needed a validation retry; the cause was not analysed. Both belong to the failure-mode analysis
  (ticket 9.01). (3) *Latency.* The backend p95 was 13,914 ms, above the 8 s of the end-to-end target NFR-1 (n = 20, failed
  requests included). (4) *Dashboard.* The row "Total (end to end)" is backend request time, without the proxy hop or the
  browser's network; and on a quiet site the first visit shows an older cached copy. (5) *Sample.* One manual session,
  no request ended as a refusal; the numbers say little about real use.
