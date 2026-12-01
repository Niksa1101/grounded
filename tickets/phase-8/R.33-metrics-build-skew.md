# R.33 — A new metrics API field must not break the frontend build

> **Before you start:** read [AGENTS.md](../../AGENTS.md), the rules in [tickets/README.md](../README.md) (how to work a ticket, ticket types, [standard checks](../README.md#standard-checks)) and the phase notes in [README.md](README.md#review-follow-ups-2026-12-01). Work only on this ticket.

> **Owner:** G · **Type:** Build · **Branch:** `phase-8/metrics-build-skew` · **Blocked by:** — ·
> **Builds on:** the `/metrics` page and loader (8.03), `requests.rejected` (R.32)

**What to build:** R.32 added `requests.rejected`. One merge deploys both Vercel projects, and on 2026-12-01 the
`grounded-web` build (failed 13:54:30 UTC) ran before `grounded-api` was ready (13:54:55 UTC, merge at 13:54:05). It
prerendered `/metrics/7d` against the old backend and `formatCount(undefined)` threw
(`TypeError: Cannot read properties of undefined (reading 'toLocaleString')`, `lib/metrics.ts`), so the deploy
failed. The Author redeployed it (success 14:09 UTC). This ticket is prevention only.

**Read first:** Tech §19 (the metrics loader, empty and stale states).

**Scope notes**
- **The check follows the schema.** `isMetricsSummary` requires every field the committed OpenAPI schema marks
  required, at every depth; extra fields are allowed. A skewed body takes the existing "backend not available" path:
  the build passes, a regeneration keeps the previous page. A guard in `formatCount` alone was rejected: a missing
  nested object (for example a new latency stage) would still break the build.
- **A module of its own** (`lib/metrics-shape.ts`, `server-only`): a client component imports `lib/metrics.ts`, and
  the schema file must not reach the browser.
- **Correcting the record.** [PR #138](https://github.com/Niksa1101/grounded/pull/138) and R.32 scope note 3 said
  version skew resolves itself through ISR. That is true for a background regeneration, not for `next build`.
- **The Data Cache outlives a deployment**, so a build can read an old-shaped body even after the backend is out
  (`/api/metrics` served pre-deploy entries until requests revalidated them). Next 16.3.6 waits for a fresh answer
  when an entry is stale during static generation (read in `next/dist/server/lib/patch-fetch.js`, not tried); an entry
  younger than 60 s is served as it is. Either way the check applies to what the page receives.
- **Costs.** After a skewed build the page says "not available" until a visit regenerates it. While the versions
  differ, `/api/metrics` answers 502 where it used to pass the older body on.
- **Known limit:** the types of leaf values are not checked, so a field that changes its type or stops being
  nullable can still break a build.
- **Out of scope:** ticket 9.01 (live errors, fallback rate, p95). No backend, API contract, schema or dependency
  change.

**Acceptance criteria**
- [x] A summary that lacks any one required field, at any depth, is `upstream_unavailable`; the tests fail without
      the fix.
- [x] Extra fields and the schema's nulls are accepted.
- [x] `next build` succeeds against a stub of the pre-R.32 backend (it exited 1 before the fix) and renders the
      "not available" state; against the current local backend it renders the tables.

**Verify:** standard checks (frontend); `next build` against the stub and against the local backend.

**Eval impact:** none: no quality-affecting change.

**Docs to update:** Tech §19; the R.32 scope note.
