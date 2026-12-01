# R.32 — Phase 8 review follow-ups

> **Before you start:** read [AGENTS.md](../../AGENTS.md), the rules in [tickets/README.md](../README.md) (how to work a ticket, ticket types, [standard checks](../README.md#standard-checks)) and the phase notes in [README.md](README.md#review-follow-ups-2026-12-01). Work only on this ticket.

> **Owner:** G · **Type:** Build · **Branch:** `phase-8/review-followups` · **Blocked by:** — ·
> **Builds on:** `observability/metrics_summary.py`, `schemas/metrics.py` (8.02), the `/metrics` page (8.03)

**What to build:** the findings of the Phase 8 code review (#132–#137). The review found no blocker. It found one bug
(the start of the `daily` series is wrong when the database session is not in UTC; confirmed on a local Postgres),
one malformed `eval_runs` row answering 500 for the whole endpoint, "Errors" on the public page counting a client's
`bad_request`, comments and docs that understate how old the `/api/metrics` JSON can be, and a local `uv run pytest`
that fails without a tiktoken cache, which AGENTS.md did not mention. Decisions of the Author (2026-12-01):
`RequestCounts` gets a new field `rejected` (an HTTP API contract change, **approved**, AGENTS §5); an invalid eval
row is skipped with a WARNING; the views get documentation only; one ticket, one PR; the Author merges.

**Read first:** Tech §13 (`GET /v1/metrics/summary`), §14, §19 (the metrics loader); DB.md §8.

**Scope notes**
- **1. The `daily` cutoff.** `_DAILY_SQL` applied `AT TIME ZONE 'utc'` to a `date`, which Postgres first casts to
  `timestamptz` in the session's zone: with `America/New_York` the rows of the first hours of the first day were
  dropped. The cutoff casts to `timestamp` first, so it is the UTC midnight in every session. Test first (AGENTS §8).
- **2. An invalid `eval_runs` row** (a `metrics` JSON of another shape) is left out and logged as
  `eval run skipped: invalid row` with `suite`, `config`, `git_sha` and the error locations, never the message or a
  value. `DISTINCT ON` picks the newest row: when that one is invalid, its (suite, config) disappears from the table.
  No fallback to an older valid row (the simpler behaviour).
- **3. `rejected`.** `bad_request` moves out of `errors` into `rejected`, so `errors` counts only the requests that
  failed on our side. The rates and their denominators do not change. Frontend: a new row and a clearer "Errors"
  label; `lib/openapi.json` and `lib/api-types.ts` regenerated. The two Vercel projects deploy separately: a page
  regenerated against the old backend fails to render and ISR keeps the previous page until the backend is out.
  **Correction (R.33):** that holds for a background regeneration, not at build time. The build has no previous
  page, prerendered against the old backend and failed; [R.33](R.33-metrics-build-skew.md) fixes it.
- **4. JSON freshness (text only).** The Data Cache (60 s) and the CDN (`s-maxage=60`) stack, so the JSON of
  `/api/metrics` can be up to about two minutes old. The comments and Tech §19 say so; `s-maxage` stays (it saves
  function invocations). The page's "refreshes at most once a minute" is about how often it is rebuilt, not about the
  age of its data, and stays.
- **5. Local pytest and tiktoken (docs only).** `ingest/tokens.py` downloads the encoding on first use, the tests
  block the network and tiktoken caches in a temp folder by default. AGENTS.md §10 gets the one-time warm-up command
  and the `TIKTOKEN_CACHE_DIR` note.
- **Checked, no change: the views.** Why the daily percentiles do not come from `v_request_stats_daily` is already
  explained in DB.md §8 ("The view stays for SQL users"), Tech §14 and the comment above `_DAILY_SQL`.
- **Out of scope:** a calibration with no `NOT_SUPPORTED` claim (needs a new eval run); the live errors, the 45%
  fallback rate and the 13.9 s p95 (ticket 9.01). No migration, no view change, no new dependency, no Author-owned
  module, baseline, golden set or prompt, no real provider call, nothing against Neon.

**Acceptance criteria**
- [x] An integration test, parametrized over `UTC` and `America/New_York`, counts a row at 00:30 UTC of the first
      day; the `America/New_York` case fails without the fix.
- [x] An invalid `eval_runs` row is left out, logged without its values, and the valid rows are returned.
- [x] `answered + partial + insufficient_context + throttled + rejected + errors == total`; the committed OpenAPI
      schema and types are current; the page shows both rows.
- [x] No comment or doc says the CDN keeps the JSON "for the same minute".
- [x] AGENTS.md §10 says how to fill the tiktoken cache.

**Verify:** standard checks (backend and frontend); `/metrics?fake=full` and `/metrics?fake=empty` by hand.

**Eval impact:** none: no quality-affecting change (a dashboard query, the metrics API and page, docs).

**Docs to update:** Tech §13 (counts, `daily`, `evals`), §19 (the JSON's age); PRD §11 (D58); AGENTS.md §10.
