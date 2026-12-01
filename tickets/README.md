# Tickets — Phase 2 → Phase 9

Delivery tickets that break [docs/PRD.md §9](../docs/PRD.md) into small, ordered, verifiable units of work.
Each ticket is **one file** and **one PR** on its own branch. Hand an agent a single ticket file, e.g.
"Do `tickets/phase-2/2.01-retrieval-config.md`". Phases 0 and 1 are not covered here: Phase 0 is done and Phase 1
is closed outside these tickets (see [Preconditions](#preconditions)).

**Sources of truth win over the tickets.** The order is [AGENTS.md](../AGENTS.md) → [PRD](../docs/PRD.md) →
[Tech](../docs/Tech.md) → [DB](../docs/DB.md). If a ticket contradicts them, stop, tell the Author and fix the ticket
in the same PR. A ticket never overrides a documented decision.

References like "Tech §9.5" point to sections of those documents. Module paths follow the layout in Tech §3.

## Layout

```
tickets/
├── README.md              ← this file: rules, ticket types, checks, preconditions, index
└── phase-N/
    ├── README.md          ← phase goal, exit criteria, phase-wide notes, ticket list
    └── N.NN-<topic>.md    ← one ticket (the <topic> is also its branch name: phase-N/<topic>)
```

## Phases

- [Phase 2 — Hybrid retrieval](phase-2/README.md)
- [Phase 3 — `/ask` with structured output](phase-3/README.md)
- [Phase 4 — Generation eval + CI quality gate](phase-4/README.md)
- [Phase 5 — UI, protection, deploy (MVP)](phase-5/README.md)
- [Phase 6 — Re-ranking with measured lift](phase-6/README.md)
- [Phase 7 — Multi-provider fallback + circuit breaker](phase-7/README.md)
- [Phase 8 — Observability dashboard, cost, calibration](phase-8/README.md)
- [Phase 9 — Hardening and polish](phase-9/README.md)

---

## How to work a ticket

1. **Pick the frontier.** Tickets run **strictly in order**, one at a time. The frontier is the first ticket in the
   [index](#ticket-index) that isn't `done`. Don't skip ahead, and don't start a ticket owned by the Author.
2. **Read first.** Read AGENTS.md, this README, the phase README, then every section in the ticket's
   *Read first* list, then the code named in
   *Builds on*. Tickets list the facts that are easy to get wrong. Contracts live in the docs, and the docs win.
3. **Branch.** Use the branch named in the ticket (`phase-<N>/<topic>`), cut from an up-to-date `main`.
4. **Build.** Stay inside the ticket's scope. Put any idea outside it in PRD §12 "Assumptions and open items",
   not in the code. **Size:** a PR should be readable in one sitting, at most about 400 added lines of non-test
   code. A larger ticket is split into stacked PRs, each green on its own.
5. **Check.** Run the [standard checks](#standard-checks) and the ticket's *Verify* steps. Report the actual output.
6. **PR.** Use the AGENTS.md §11 template: **What / Why / How tested / Eval impact / Docs updated**. Add the
   `run-eval` label when the ticket says *Eval impact: yes*.
7. **Close.** In the same PR, set the ticket's status in the [index](#ticket-index) to `done` and add the PR
   link. Tick its acceptance criteria in the ticket file. After the merge, the next ticket becomes the frontier.
8. **Explain.** For code the Agent wrote, the PR description or the final message explains the non-obvious parts
   (AGENTS.md §3). The Author must be able to defend every line.

**Status values:** `todo` · `in-progress` · `blocked` (waiting on something outside these tickets, with the reason
next to it) · `done`.

## Ticket types

| Type | Who writes the code | Standard rules (apply to every ticket of this type) |
|---|---|---|
| **Build** | Agent (G) | Normal boilerplate work (AGENTS.md §3 "Agent-owned"). Ships with tests in the same PR. |
| **Spec** | Agent (G) | Prepares an **Author-owned module**. It creates the file with types, signatures, a contract docstring and `raise NotImplementedError`, plus the **spec tests** (failing until the Author implements), and wires the module where it is called if that can land green. It never contains the implementation, and the tests must not give it away either (no oracle that *is* the solution). Expected failures are marked `xfail(strict=True)` with a reason that names the Author ticket, so CI stays green and the marker fails loudly once the code passes. |
| **Author** | Author (A) | The Author writes the implementation. The Agent may explain concepts, give hints of increasing detail when asked (concept → approach → pseudocode), and review thoroughly (correctness, edge cases, performance, readability). The Agent **must not** write the implementation unless the Author says "write it" for this module (then explain it line by line afterwards). The Author removes the `xfail` markers. |
| **Decision** | Author decides, Agent prepares | The Agent researches and writes a short options memo in the PR description: the question, 2–4 options, trade-offs, facts **verified today from official docs with links and the date**, and a recommendation. The Author decides. The PR records the decision in PRD §11 (a new or amended `D` row with the date), updates Tech/DB/`.env.example` where affected, and changes no behavior code. Unverifiable facts are written as "unverified", never guessed. |
| **Baseline** | Agent runs, Author approves | Changes a file under `eval/baselines/`. The PR title is `eval: update baseline (<reason>)`, the description has a before/after table with `n`, and the numbers come only from a committed-tool run (`--write-baseline`), never typed. It needs the Author's explicit approval (AGENTS.md §5, §7). |
| **Closeout** | Agent (G) + Author | The last ticket of a phase. It checks every exit criterion one by one (pass/fail with evidence), updates the README roadmap and the PRD status line, and lists anything deferred. A failed criterion is reported, never hidden. |

## Standard checks

Run from `backend/` unless noted. Integration tests need Docker running (`docker compose -f infra/docker-compose.yml up -d db`).

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

```bash
uv run pytest
```

Frontend tickets also run (from `frontend/`):

```bash
npm run lint && npm run typecheck && npm run build
```

## Preconditions

Phase 2 starts only after **Phase 1 is closed** (handled outside these tickets):

- The index is built from the pinned tag and active. Counts and token stats are recorded in `index_versions`.
- The `dense` row is committed to `eval/baselines/retrieval.json` through its own baseline PR.
- `golden_set.v1.jsonl` has 30 reviewed items and `grounded golden validate … --against-index` passes.
- README roadmap and the PRD status line say Phase 1 is done.

Phase 1 is closed, but the code review of Phases 0 and 1 left follow-ups (R.00–R.08, B.01 in the index). Ticket 2.01
waited for R.07 (the chunker fix changes the index), and the baseline is regenerated once, in B.01.

Phase 3 is closed too; its code review left follow-ups R.09–R.17 ([phase 3 README](phase-3/README.md#review-follow-ups)).
Ticket 4.01 waits for R.17.

Phase 5's code review left follow-ups R.18–R.25 ([phase 5 README](phase-5/README.md#review-follow-ups)), to be done
before the Author runs the production runbooks. A second review after the rollout left R.26–R.30
([phase 5 README](phase-5/README.md#second-review-follow-ups-2026-10-12)); they do not block Phase 6 or 7.

## Cross-cutting rules (short form)

These come from AGENTS.md §6–§9 and apply to every ticket. They are repeated here because they are the ones most
often broken:

- **No real network calls in pytest.** Use `FakeLLMProvider`, fake embedder/reranker and recorded JSON fixtures.
  The socket-blocking fixture enforces this. Integration tests use the local pgvector container, never Neon.
- **Config, not literals.** Every K, threshold, weight, limit, timeout and model ID is a `Settings` field. Add it
  to `.env.example` (the sync test checks it). Only `grounded.settings` reads the environment.
- **Model IDs, limits and prices are verified at implementation time** from provider docs, with a date. Never from
  memory, never a floating alias.
- **SQL:** bound parameters only (vectors included), and a deterministic `ORDER BY` with a tie-breaker on every
  ranked query. Changes go in a new numbered migration, never an edit to an applied one.
- **Async all the way** in the request path. No blocking I/O inside `async def`, no sleeping in the request path.
- **Privacy:** no raw IPs anywhere, no question text in stdout logs. Public surfaces show aggregates only.
- **Stop and ask** before: a new dependency or external service, a schema/migration, a change to
  `LLMAnswer`/`AskResponse`/the HTTP API, a golden set, threshold or baseline edit, a prompt wording change,
  secrets, production, deletions, force-push (AGENTS.md §5).
- **Docs in the same PR** when behavior, schema, config or commands change: PRD/Tech/DB/README/AGENTS (including
  the AGENTS.md §10 command list).
- **Eval discipline:** numbers come from committed eval output, reported with `n`. An `inconclusive` result is not a pass.

---

## Ticket index

Owner: **G** = Agent, **A** = Author, **A+G** = together, **D** = Author decides (Agent prepares).

| # | Ticket | Type | Owner | Status | PR |
|---|---|---|---|---|---|
| **2** | **[Hybrid retrieval](phase-2/README.md)** | | | | |
| **R** | **Review follow-ups** (before 2.01; [details](phase-2/README.md#review-follow-ups)) | | | | |
| [R.00](phase-2/README.md#review-follow-ups) | Tickets in the repo, review process guideline (#15) | Build | G | done | [#12](https://github.com/Niksa1101/grounded/pull/12) |
| [R.01](phase-2/R.01-settings-defaults.md) | Defaults for the corpus tag and the embedding model | Build | G | done | [#13](https://github.com/Niksa1101/grounded/pull/13) |
| [R.02](phase-2/R.02-eval-tooling-fixes.md) | Eval tooling fixes: dirty-tree check, lazy embedder | Build | G | done | [#14](https://github.com/Niksa1101/grounded/pull/14) |
| [R.03](phase-2/R.03-baseline-integrity.md) | Baseline integrity: golden-set hash, refuse mixing | Build | G | done | [#15](https://github.com/Niksa1101/grounded/pull/15) |
| [R.04](phase-2/R.04-ingest-guards.md) | Ingest guards and documentation drift | Build | G | done | [#16](https://github.com/Niksa1101/grounded/pull/16) |
| [R.05](phase-2/R.05-index-integrity-migration.md) | Migration `0002`: index integrity | Build | G | done | [#17](https://github.com/Niksa1101/grounded/pull/17) |
| [R.06](phase-2/R.06-ci-hardening.md) | CI hardening: pinned actions, one tokenizer source | Build | G | done | [#18](https://github.com/Niksa1101/grounded/pull/18) |
| [R.07](phase-2/R.07-chunker-keep-with-next.md) | Chunker: keep a heading with the block after it | Build | G (delegated) | done | [#19](https://github.com/Niksa1101/grounded/pull/19) |
| [R.08](phase-2/R.08-golden-label-check.md) | Manual check of golden labels, explain-back | Author | A (+G worksheet) | done | [#24](https://github.com/Niksa1101/grounded/pull/24) |
| [2.01](phase-2/2.01-retrieval-config.md) | `RetrievalConfig` and its hash | Build | G | done | [#20](https://github.com/Niksa1101/grounded/pull/20) |
| [B.01](phase-2/B.01-baseline-refresh.md) | Baseline refresh: index v2, golden-set hash, config hash | Baseline | G runs, A approves | done | [#25](https://github.com/Niksa1101/grounded/pull/25) |
| [2.02](phase-2/2.02-lexical-spec.md) | Lexical FTS search — spec | Spec | G | done | [#21](https://github.com/Niksa1101/grounded/pull/21) |
| [2.03](phase-2/2.03-lexical.md) | Lexical FTS search — implementation | Author | A | done | [#22](https://github.com/Niksa1101/grounded/pull/22) |
| [2.04](phase-2/2.04-eval-fts.md) | `fts` mode in the retrieval eval | Build | G | done | [#26](https://github.com/Niksa1101/grounded/pull/26) |
| [2.05](phase-2/2.05-hybrid-spec.md) | Hybrid RRF search — spec | Spec | G | done | [#27](https://github.com/Niksa1101/grounded/pull/27) |
| [2.06](phase-2/2.06-hybrid-rrf.md) | Hybrid RRF search — implementation | Author | A | done | [#28](https://github.com/Niksa1101/grounded/pull/28) |
| [2.07](phase-2/2.07-ablation.md) | `hybrid` mode, ablation run and baseline rows | Build + Baseline | G | done | [#29](https://github.com/Niksa1101/grounded/pull/29), [#31](https://github.com/Niksa1101/grounded/pull/31) |
| [2.08](phase-2/2.08-decision-ci-cache.md) | Decision: seeding the CI corpus and embedding caches | Decision | D | done | [#32](https://github.com/Niksa1101/grounded/pull/32) |
| [2.09](phase-2/2.09-gate-spec.md) | Retrieval gate — spec | Spec | G | done | [#33](https://github.com/Niksa1101/grounded/pull/33) |
| [2.10](phase-2/2.10-gate.md) | Retrieval gate — implementation | Author | A | done | [#34](https://github.com/Niksa1101/grounded/pull/34) |
| [2.11](phase-2/2.11-ci-retrieval-eval.md) | CI `retrieval-eval` job | Build | G | done | [#36](https://github.com/Niksa1101/grounded/pull/36) |
| [2.12](phase-2/2.12-closeout.md) | Gate demonstration and Phase 2 closeout | Closeout | A+G | done | [#37](https://github.com/Niksa1101/grounded/pull/37) (demo), closeout PR |
| **3** | **[`/ask` with structured output](phase-3/README.md)** | | | | |
| [3.01](phase-3/3.01-decision-gemini.md) | Decision: Gemini generator model, structured output, thinking budget, prices | Decision | D | done | [#40](https://github.com/Niksa1101/grounded/pull/40) |
| [3.02](phase-3/3.02-provider-contract.md) | `LLMProvider` protocol, `FakeLLMProvider` and `LLMAnswer` | Build | G | done | [#41](https://github.com/Niksa1101/grounded/pull/41) |
| [3.03](phase-3/3.03-prompts.md) | `answer_v1` prompt and the versioned prompt loader | Build | G | done | [#42](https://github.com/Niksa1101/grounded/pull/42) |
| [3.04](phase-3/3.04-context.md) | Context builder (`c1..cK` source blocks) | Build | G | done | [#43](https://github.com/Niksa1101/grounded/pull/43) |
| [3.05](phase-3/3.05-ask-tracer.md) | Tracer bullet: `POST /v1/ask` end to end with the fake provider | Build | G | done | [#44](https://github.com/Niksa1101/grounded/pull/44) |
| [3.06](phase-3/3.06-citations.md) | Citation validation, mapping and marker rewriting | Build | G | done | [#45](https://github.com/Niksa1101/grounded/pull/45) |
| [3.07](phase-3/3.07-validation-retry.md) | Output validation with one retry and error feedback | Build | G | done | [#46](https://github.com/Niksa1101/grounded/pull/46) |
| [3.08](phase-3/3.08-gemini-provider.md) | `GeminiProvider` adapter | Build | G | done | [#47](https://github.com/Niksa1101/grounded/pull/47) |
| [3.09](phase-3/3.09-confidence-spec.md) | Confidence heuristic — spec | Spec | G | done | [#48](https://github.com/Niksa1101/grounded/pull/48) |
| [3.10](phase-3/3.10-confidence.md) | Confidence heuristic — implementation and wiring | Author | A (+G wiring) | done | [#49](https://github.com/Niksa1101/grounded/pull/49) |
| [3.11](phase-3/3.11-refusal-no-rag.md) | Refusal handling and `no_rag` mode | Build | G | done | [#50](https://github.com/Niksa1101/grounded/pull/50) |
| [3.12](phase-3/3.12-request-logs.md) | Request logging, stage timing and shadow cost | Build | G (delegated) | done | [#51](https://github.com/Niksa1101/grounded/pull/51), [#52](https://github.com/Niksa1101/grounded/pull/52) |
| [3.13](phase-3/3.13-answer-cache.md) | Answer cache (Postgres) | Build | G (delegated) | done | [#53](https://github.com/Niksa1101/grounded/pull/53) |
| [3.14](phase-3/3.14-closeout.md) | Phase 3 closeout: the golden set through `/ask` | Closeout | A+G | done | [#54](https://github.com/Niksa1101/grounded/pull/54) |
| [R.09](phase-3/README.md#review-follow-ups) | Phase 3 review follow-ups: tickets and decisions (D47) | Build | G | done | [#57](https://github.com/Niksa1101/grounded/pull/57) |
| [R.10](phase-3/R.10-query-embed-fail-fast.md) | Request-path query embedding fails fast | Build | G | done | [#58](https://github.com/Niksa1101/grounded/pull/58) |
| [R.11](phase-3/R.11-answer-cache-fixes.md) | Answer cache: replace a stale row, key on the generation parameters | Build | G | done | [#59](https://github.com/Niksa1101/grounded/pull/59) |
| [R.12](phase-3/R.12-confidence-weight-guard.md) | Settings guard for confidence invariant 4 | Build | G (A reviews) | done | [#60](https://github.com/Niksa1101/grounded/pull/60) |
| [R.13](phase-3/R.13-retry-feedback.md) | Compact retry feedback and the tokens of failed attempts | Build | G | done | [#61](https://github.com/Niksa1101/grounded/pull/61) |
| [R.14](phase-3/R.14-answer-text-safety.md) | URLs in the answer, and the question escaped in the prompt | Build | G | done | [#62](https://github.com/Niksa1101/grounded/pull/62) |
| [R.15](phase-3/R.15-review-polish.md) | Small hardening and documentation drift | Build | G | done | [#63](https://github.com/Niksa1101/grounded/pull/63) |
| [R.16](phase-3/R.16-review-follow-up-fixes.md) | Fixes from the review of R.10–R.15 | Build | G | done | [#64](https://github.com/Niksa1101/grounded/pull/64) |
| [R.17](phase-3/R.17-reference-links.md) | Reference links, link leftovers and doc wording | Build | G | done | [#65](https://github.com/Niksa1101/grounded/pull/65) |
| **4** | **[Generation eval + CI quality gate](phase-4/README.md)** | | | | |
| [4.01](phase-4/4.01-decision-groq-promptfoo.md) | Decision: Groq and judge models, promptfoo version and test loading | Decision | D | done | [#66](https://github.com/Niksa1101/grounded/pull/66) |
| [4.02](phase-4/4.02-groq-provider.md) | `GroqProvider` adapter | Build | G | done | [#67](https://github.com/Niksa1101/grounded/pull/67) |
| [4.03](phase-4/4.03-eval-mode.md) | Eval mode (`APP_ENV=eval`) and the eval LLM cache | Build | G | done | [#68](https://github.com/Niksa1101/grounded/pull/68) |
| [4.04](phase-4/4.04-judge.md) | Judge rubrics and the judge module | Build | A+G | done | [#69](https://github.com/Niksa1101/grounded/pull/69) |
| [4.05](phase-4/4.05-promptfoo-tracer.md) | Tracer bullet: promptfoo harness with deterministic assertions | Build | G | done | [#70](https://github.com/Niksa1101/grounded/pull/70) |
| [4.06](phase-4/4.06-judge-asserts.md) | Judge-based assertions: faithfulness and correctness | Build | G | done | [#71](https://github.com/Niksa1101/grounded/pull/71) |
| [4.07](phase-4/4.07-gate-generation-spec.md) | Generation gate and inconclusive rule — spec | Spec | G | done | [#72](https://github.com/Niksa1101/grounded/pull/72), [#73](https://github.com/Niksa1101/grounded/pull/73) |
| [4.08](phase-4/4.08-gate-generation.md) | Generation gate and inconclusive rule — implementation | Author | G (delegated) | done | [#74](https://github.com/Niksa1101/grounded/pull/74) |
| [4.09](phase-4/4.09-generation-baseline.md) | First generation baseline and the eval report | Build + Baseline | G | done | [#75](https://github.com/Niksa1101/grounded/pull/75) (4.09a), [#76](https://github.com/Niksa1101/grounded/pull/76) (4.09b) |
| [4.10](phase-4/4.10-eval-workflow.md) | `eval.yml` workflow with the PR comment | Build | G | done | [#77](https://github.com/Niksa1101/grounded/pull/77) (4.10a), [#78](https://github.com/Niksa1101/grounded/pull/78) (4.10b), [#79](https://github.com/Niksa1101/grounded/pull/79) (4.10c; the `eval_runs` insert ships disabled) |
| [4.11](phase-4/4.11-judge-agreement.md) | Judge–human agreement | Build | A+G | done | [#82](https://github.com/Niksa1101/grounded/pull/82), [#83](https://github.com/Niksa1101/grounded/pull/83), [#84](https://github.com/Niksa1101/grounded/pull/84) (4.11a, tooling in three stacked PRs), [#85](https://github.com/Niksa1101/grounded/pull/85) (4.11b, the labels and the measured agreement) |
| [4.12](phase-4/4.12-closeout.md) | Gate demonstrations and Phase 4 closeout | Closeout | A+G | done | [#86](https://github.com/Niksa1101/grounded/pull/86) (demo, closed unmerged), [#87](https://github.com/Niksa1101/grounded/pull/87) (closeout) |
| **5** | **[UI, protection, deploy (MVP)](phase-5/README.md)** | | | | |
| [5.01](phase-5/5.01-decision-rate-limit.md) | Decision: rate limiter on serverless, limit and budget numbers | Decision | D | done | [#89](https://github.com/Niksa1101/grounded/pull/89) |
| [5.02](phase-5/5.02-decision-deploy.md) | Decision: deployment parameters (region, durations, timeouts) | Decision | D | done | [#90](https://github.com/Niksa1101/grounded/pull/90) |
| [5.03](phase-5/5.03-proxy-auth.md) | Proxy secret, trusted client IP and IP hashing | Build | G | done | [#91](https://github.com/Niksa1101/grounded/pull/91) |
| [5.04](phase-5/5.04-rate-limit.md) | Input limits and the rate limiter | Build | G | done | [#92](https://github.com/Niksa1101/grounded/pull/92) |
| [5.05](phase-5/5.05-budget.md) | Global daily LLM budget | Build | G | done | [#93](https://github.com/Niksa1101/grounded/pull/93) |
| [5.06](phase-5/5.06-frontend-tracer.md) | Tracer bullet: frontend proxy, generated types, minimal ask page | Build | G | done | [#94](https://github.com/Niksa1101/grounded/pull/94) |
| [5.07](phase-5/5.07-ask-page.md) | Complete ask page | Build | G | done | [#95](https://github.com/Niksa1101/grounded/pull/95), [#96](https://github.com/Niksa1101/grounded/pull/96) (stacked) |
| [5.08](phase-5/5.08-backend-vercel.md) | Backend Vercel configuration | Build | G | done | [#97](https://github.com/Niksa1101/grounded/pull/97) |
| [5.09](phase-5/5.09-neon-prod.md) | Neon production: migrate, `app` role, `ingest.yml` | Build | G (A runs) | done | [#98](https://github.com/Niksa1101/grounded/pull/98) |
| [5.10](phase-5/5.10-deploy.md) | Vercel projects, env vars, first deploy, cold start | Build | A (+G checklist) | done | [#99](https://github.com/Niksa1101/grounded/pull/99) |
| [5.11](phase-5/5.11-housekeeping.md) | `housekeeping.yml`: retention and daily keep-warm ping | Build | G | done | [#100](https://github.com/Niksa1101/grounded/pull/100) |
| [5.12](phase-5/5.12-readme-v1.md) | README v1 and MVP closeout | Closeout | G draft, A final | done | [#101](https://github.com/Niksa1101/grounded/pull/101) |
| [R.18](phase-5/README.md#review-follow-ups) | Phase 5 review follow-ups: tickets and decisions (D54) | Build | G | done | [#102](https://github.com/Niksa1101/grounded/pull/102) |
| [R.19](phase-5/R.19-neon-role-password.md) | Neon runbook: set the `app` password in plain text from a psql variable | Build | G | done | [#103](https://github.com/Niksa1101/grounded/pull/103) |
| [R.20](phase-5/R.20-deadline-outcome.md) | Migration `0004`: the `deadline_exceeded` outcome | Build | G | done | [#104](https://github.com/Niksa1101/grounded/pull/104) |
| [R.21](phase-5/R.21-retrieval-timeout.md) | `RETRIEVAL_TIMEOUT_S`: the retrieval stage timeout | Build | G | done | [#105](https://github.com/Niksa1101/grounded/pull/105) |
| [R.22](phase-5/R.22-readyz-secret.md) | `/readyz` requires the proxy secret | Build | G | done | [#106](https://github.com/Niksa1101/grounded/pull/106) |
| [R.23](phase-5/R.23-cold-start-questions.md) | Cold-start measurement: distinct questions, cold cache hits, cold retrieval | Build | G | done | [#107](https://github.com/Niksa1101/grounded/pull/107) |
| [R.24](phase-5/R.24-deterministic-deadline-tests.md) | Deterministic deadline tests and env isolation in tests | Build | G | done | [#108](https://github.com/Niksa1101/grounded/pull/108) |
| [R.25](phase-5/R.25-review-polish.md) | Small hardening and documentation drift | Build | G | done | [#109](https://github.com/Niksa1101/grounded/pull/109) |
| [R.26](phase-5/README.md#second-review-follow-ups-2026-10-12) | Second review follow-ups: tickets and decision (D56) | Build | G | done | [#117](https://github.com/Niksa1101/grounded/pull/117) |
| [R.27](phase-5/R.27-retention-boundary.md) | Retention boundary: delete user text at 29 days | Build | G | done | [#118](https://github.com/Niksa1101/grounded/pull/118) |
| [R.28](phase-5/R.28-surrogate-bad-request.md) | A lone surrogate is a 422, not a 500 | Build | G | done | [#119](https://github.com/Niksa1101/grounded/pull/119) |
| [R.29](phase-5/R.29-neon-wake-and-polish.md) | Neon wake rationale, optional firewall step and small items | Build | G | done | [#120](https://github.com/Niksa1101/grounded/pull/120) |
| [R.30](phase-5/R.30-test-db-lock.md) | A test database that survives parallel runs | Build | G | done | [#121](https://github.com/Niksa1101/grounded/pull/121) |
| **6** | **[Re-ranking with measured lift](phase-6/README.md)** | | | | |
| [6.01](phase-6/6.01-decision-cohere.md) | Decision: Cohere rerank model, trial limits, cap, price | Decision | D (delegated to G, D55) | done | [#112](https://github.com/Niksa1101/grounded/pull/112) |
| [6.02](phase-6/6.02-rerank-adapter.md) | Cohere rerank adapter and rerank cache | Build | G | done | [#113](https://github.com/Niksa1101/grounded/pull/113) |
| [6.03](phase-6/6.03-rerank-path.md) | Rerank in the request path with graceful degradation | Build | G | done | [#114](https://github.com/Niksa1101/grounded/pull/114) |
| [6.04](phase-6/6.04-eval-rerank.md) | `hybrid_rerank` in both evals and baseline rows | Build + Baseline | G | done | [#115](https://github.com/Niksa1101/grounded/pull/115) (6.04a); 6.04b: the Author's runs (2026-10-13) and the baseline PR |
| [6.05](phase-6/6.05-lift-analysis.md) | Lift analysis and Phase 6 closeout | Closeout | A (+G tooling) | done (the reading delegated to G by the Author, 2026-10-14) | [#116](https://github.com/Niksa1101/grounded/pull/116); the baseline PR |
| [R.31](phase-6/R.31-review-followups.md) | Phase 6 review follow-ups: rerank degrade status, pacing margin, runbook gaps | Build | G | done | [#122](https://github.com/Niksa1101/grounded/pull/122) |
| **7** | **[Multi-provider fallback + circuit breaker](phase-7/README.md)** | | | | |
| [7.01](phase-7/7.01-decision-breaker.md) | Decision: breaker state on serverless, quota reset, breaker timings | Decision | D (research and wording delegated to G, D57) | done | [#124](https://github.com/Niksa1101/grounded/pull/124) |
| [7.02](phase-7/7.02-router-spec.md) | Provider router — spec | Spec | A+G | done (the Author's review of the cases comes after the phase, in a follow-up PR, agreed 2026-10-14) | [#125](https://github.com/Niksa1101/grounded/pull/125) |
| [7.03](phase-7/7.03-router.md) | Provider router — implementation | Author | A (written by G at the Author's "write it", 2026-10-14) | done | [#126](https://github.com/Niksa1101/grounded/pull/126) |
| [7.04](phase-7/7.04-router-wiring.md) | Router in the pipeline, fallback metrics, demo and Phase 7 closeout | Build + Closeout | G | done | [#127](https://github.com/Niksa1101/grounded/pull/127) (7.04a: the wiring, errors, logs and service tests), [#128](https://github.com/Niksa1101/grounded/pull/128) (7.04b: the local demo and the Phase 7 closeout) |
| **8** | **[Observability dashboard, cost, calibration](phase-8/README.md)** | | | | |
| [8.01](phase-8/8.01-dashboard-views.md) | Dashboard views migration | Build | G | done | [#132](https://github.com/Niksa1101/grounded/pull/132) |
| [8.02](phase-8/8.02-metrics-api.md) | `GET /v1/metrics/summary` | Build | G | done | [#133](https://github.com/Niksa1101/grounded/pull/133) |
| [8.03](phase-8/8.03-metrics-page.md) | Next.js `/metrics` page and `/api/metrics` proxy | Build | G | done | [#134](https://github.com/Niksa1101/grounded/pull/134), [#135](https://github.com/Niksa1101/grounded/pull/135) |
| [8.04](phase-8/8.04-calibration.md) | Confidence calibration report | Author | A (delegated to G, 2026-10-26) | done | [#136](https://github.com/Niksa1101/grounded/pull/136) |
| [8.05](phase-8/8.05-closeout.md) | Cost and latency in README, Phase 8 closeout | Closeout | A (delegated to G, 2026-10-26) | done | [#137](https://github.com/Niksa1101/grounded/pull/137) |
| [R.32](phase-8/R.32-review-followups.md) | Phase 8 review follow-ups: daily cutoff, rejected count, eval-row resilience | Build | G | done | [#138](https://github.com/Niksa1101/grounded/pull/138) |
| [R.33](phase-8/R.33-metrics-build-skew.md) | A new metrics API field must not break the frontend build | Build | G | done | [#139](https://github.com/Niksa1101/grounded/pull/139) |
| **9** | **[Hardening and polish](phase-9/README.md)** | | | | |
| [9.01](phase-9/9.01-failure-modes.md) | Failure-mode analysis from real data | Build | A+G | todo | |
| [9.02](phase-9/9.02-workflow-liveness.md) | Scheduled-workflow liveness check | Build | G | todo | |
| [9.03](phase-9/9.03-index-prune.md) | `grounded index prune` | Build | G | todo | |
| [9.04](phase-9/9.04-readme-final.md) | README final pass, demo GIF, project closeout | Closeout | G draft, A final | todo | |
| [9.05](phase-9/9.05-chunking-comparison.md) | *Optional:* chunking strategy comparison | Build + Baseline | G | todo | |
| [9.06](phase-9/9.06-golden-v2.md) | *Optional:* golden set v2 (grow the set) | Build + Baseline | A+G | todo | |
| [9.07](phase-9/9.07-hnsw-experiment.md) | *Optional:* HNSW index experiment | Build | G | todo | |
| [9.08](phase-9/9.08-pii-masking.md) | *Optional:* PII masking before storage | Build | G | todo | |
| [9.09](phase-9/9.09-tracing.md) | *Optional:* Langfuse tracing | Decision + Build | D, G | todo | |
