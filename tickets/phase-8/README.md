# Phase 8 — Observability dashboard, cost, calibration

**Goal:** a public, aggregates-only dashboard with latency, cost and quality, plus a calibration check of the
confidence heuristic (PRD §9, Phase 8; FR-27, D26, D38).

**Exit criteria (checked in 8.05)**
- The public dashboard is live.
- p50/p95 per stage and shadow cost per 1k questions are shown.
- The calibration table is in the README.

## Tickets (in order)

- [8.01 — Dashboard views migration](8.01-dashboard-views.md)
- [8.02 — `GET /v1/metrics/summary`](8.02-metrics-api.md)
- [8.03 — Next.js `/metrics` page and `/api/metrics` proxy](8.03-metrics-page.md)
- [8.04 — Confidence calibration report](8.04-calibration.md)
- [8.05 — Cost and latency in README, Phase 8 closeout](8.05-closeout.md)

## Review follow-ups (2026-12-01)

A code review of 8.01–8.05 (#132–#137) found no blocker, but found a bug (the first day of the `daily` series lost
rows when the database session was not in UTC), an invalid `eval_runs` row failing the whole summary, `bad_request`
counted among the public "Errors", an understated age of the `/api/metrics` JSON and an undocumented local pytest
prerequisite. Decisions of the Author (2026-12-01): `requests` gets the field `rejected` (an approved API change); an
invalid eval row is skipped with a WARNING; the views get documentation only; one ticket, one PR.

- [R.32 — Phase 8 review follow-ups](R.32-review-followups.md)
- [R.33 — A new metrics API field must not break the frontend build](R.33-metrics-build-skew.md): the web build
  failed after R.32 merged, because it prerendered against the backend that was still old (2026-12-01).

Rules for working a ticket: [../README.md](../README.md).
