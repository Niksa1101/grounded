# Evaluation

The eval harness that gates quality-affecting PRs (see [docs/Tech.md](../docs/Tech.md) and AGENTS.md §7).

| Path | Contents | Arrives in |
|---|---|---|
| `golden/` | versioned golden set (`golden_set.vN.jsonl`), the drafts it was curated from (`candidates.v1.jsonl`) and the labeling guide | Phase 1 |
| `baselines/` | committed baseline metrics; changed only by an `eval: update baseline (<reason>)` PR | Phase 1 (retrieval), Phase 4 (generation) |
| `promptfoo/` | generation eval: `promptfooconfig.yaml` (what CI runs), `promptfooconfig.rerank.yaml` (`hybrid_rerank`, by hand only) and three thin shims (`provider.py`, `asserts.py`, `tests_loader.py`) over `backend/src/grounded/evals/promptfoo_*.py`, which is where the code is linted, type-checked and tested | Phase 4 (4.05, 4.06), Phase 6 (6.04) |
| `judge_agreement/` | the judge-human agreement sheet (the Author's labels) and how it was drawn | Phase 4 (4.11) |
| `calibration/` | generated confidence calibration report (`v1.md`, written by `grounded eval calibration`) | Phase 8 (8.04) |
| `results/` | run outputs, **gitignored** | — |

Metric numbers in the README, PRs and baselines come only from committed eval output. Never edit them by hand.

## Running the generation eval (promptfoo)

It runs the real pipeline in-process for the `no_rag` and `hybrid` configs over the golden set and scores the
deterministic metrics (schema first-try validity, citation validity, refusal correctness, citation precision) and the two
judge metrics (faithfulness per claim, correctness against the reference answer). From the repository root, after
`uv sync` in `backend/`, in Git Bash (Linux and macOS are the same):

```bash
export PROMPTFOO_PYTHON="$(uv run --project backend python -c 'import sys; print(sys.executable)')"
PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 \
  npx promptfoo@0.123.1 eval -c eval/promptfoo/promptfooconfig.yaml -j 1 --no-cache -o eval/results/<name>.json
```

PowerShell, the CI form, the flags, what each variable is for and the result format: [docs/Tech.md §15.3](../docs/Tech.md).

- **It uses quota.** The real run makes up to 2 generator calls per golden question (one per config, plus a retry on
  invalid output) and the judge calls: one correctness call per answer and one faithfulness call per claim of a `hybrid`
  answer, on Groq's free plan (8K tokens per minute, 200K per day), so a run waits out 429s. It needs `GROQ_API_KEY`,
  `GROQ_MODEL` and `JUDGE_MODEL` (`openai/gpt-oss-120b`) next to the Gemini ones. Check the provider's remaining daily
  quota first, and never loop on it. After a daily quota or a rejected request the provider stops calling and answers the
  rest of the run with the same tagged error; the judge does the same (its assertions answer "skipped"), and everything
  already judged stays in the eval cache for the next run.
- **A few questions:** `EVAL_QUESTION_IDS=q003,q045,q036` in front of the command runs only those (an unknown id is an
  error).
- **No network:** `GENERATOR_PROVIDERS=fake GEMINI_API_KEY=` runs the whole harness with the canned stub provider and a
  canned stub judge. A question whose embedding is not in `.cache/embeddings.sqlite` then fails as a tagged
  `EmbedderUnavailableError` instead of calling the API. The stub's answers and verdicts are not an eval result.
- **The result file** (`-o <name>.json`; `.html` for the viewer) is promptfoo's own. How to read a row, the error tags, the
  not-applicable marker and the errored judge components are in Tech §15.3, and recorded samples are in
  `backend/tests/fixtures/promptfoo/`. A judge component that is `errored` has no score (the judge could not grade the
  case): leave it out of every mean, like a not-applicable one.
- The golden set is never edited by this run; `tests_loader.py` only reads it.

## Running `hybrid_rerank` (by hand, Phase 6)

The reranked configuration is never run in CI: it spends the Cohere Trial key (1,000 calls a month, 10 Rerank
requests a minute, 150 calls for the whole phase) and its baseline rows have no thresholds (PRD D55). The retrieval
eval takes `--config hybrid_rerank` next to `hybrid` (Tech §15.2), and the generation eval has its own config file,
`eval/promptfoo/promptfooconfig.rerank.yaml`, with the same tests and assertions, run with the command above and
`-c eval/promptfoo/promptfooconfig.rerank.yaml` (Tech §15.3). Both need `RERANK_PROVIDER=cohere`, `COHERE_API_KEY`
and `RERANK_MODEL` in `.env`; the first promptfoo config needs `RERANK_PROVIDER` to be `none`. Live Cohere calls are
paced `EVAL_RERANK_MIN_INTERVAL_S` apart and cached in `.cache/rerank.sqlite`; a reranker error ends the retrieval
run (exit 3, nothing written) and makes `grounded eval baseline` refuse the row. The steps, in order, with what to
type and what to do when it fails: [docs/runbooks/rerank-eval.md](../docs/runbooks/rerank-eval.md).

## In CI (`eval.yml`)

A PR runs the generation eval when it carries the `run-eval` label (adding the label, a push, reopening or adding another
label all start it) and its job `eval` is skipped otherwise; since #88 `eval` is reported on every PR and is a required
check of `main`, so a labeled PR whose gate fails cannot be merged (removing the label is a bypass: nothing re-runs, and
the next push is skipped). A push to `main` and a manual run (`workflow_dispatch`) run it too. The job sets up the same database and caches as
`retrieval-eval`, runs the command above with the pinned model IDs, and lets `grounded eval gate` decide: pass and
**inconclusive** succeed (inconclusive is labeled as such and is not a pass), a quality fail and a gate that could not
run fail the job. The result is in the job summary, in one PR comment (found by `<!-- grounded-eval -->`, updated on
every push) and in the `generation-eval-report` artifact (promptfoo HTML and JSON, the gate's Markdown, the log).

On `main` the run can also be recorded in `eval_runs` (`grounded eval record`, a dry run unless `--write`); that step is
disabled until the Author sets the repository variable `EVAL_RECORD_RUNS` to `true`.

The eval LLM cache is saved by PR runs too (key `llm-eval-pr-<number>-…`, with `main`'s cache as the fallback), so a
second push to the same PR replays what the first one paid for. Quota: one full judge run is about 145K of the 200K
Groq tokens of a day, so check the day's headroom before adding the label and never re-run a stopped run hoping for a
different result. Details: [docs/Tech.md §17](../docs/Tech.md).

## Baselines and the report

Baseline rows are copied from a run by a tool, never typed (AGENTS.md §7), and only a PR titled
`eval: update baseline (<reason>)` changes them. Retrieval rows: `grounded eval retrieval ... --write-baseline`.
Generation rows come from promptfoo's results file, in a second step (from the repository root or `backend/`):

```bash
uv run grounded eval baseline --suite generation --results eval/results/<name>.json
```

It reads the file with the gate's parser and the repo's git state, keeps the rows of the configs the run does not
have, and **refuses** (exit 1, the file untouched) a run that is `inconclusive`, has a provider or judge error, comes
from a different setup than the kept rows (golden set, index, generator, judge), or has no git state: re-run the eval
(the eval cache makes that cheap) and write again. A new `hybrid` row gets the initial thresholds of Tech §15.5,
which the Author approves in the baseline PR. It then prints the gate's verdict on the new rows against the same
run. Details: [docs/Tech.md §15.7](../docs/Tech.md).

`uv run grounded eval report` prints the README's tables (retrieval ablation, generation, the PRD §8 targets met /
not met, the RAG value) from `baselines/*.json` only. The README block between its
`<!-- eval-report:start -->` and `<!-- eval-report:end -->` markers is that output, pasted; a test fails when they
differ, so a baseline PR re-pastes it.

`grounded eval retrieval --write-baseline` refuses to put rows from different setups (golden-set version or bytes, index config) into one baseline file. To add or refresh a config after such a change, run every config together, e.g. `--config dense --config fts --write-baseline`.

## Judge agreement

PRD FR-22 asks for the judge's agreement with a human, measured on at least 10 verdicts. The sample is drawn once from a
results file of a real run (the baseline's, ticket 4.09), from `backend/`:

```bash
APP_ENV=eval GENERATOR_PROVIDERS=gemini GROQ_MODEL=openai/gpt-oss-120b JUDGE_MODEL=openai/gpt-oss-120b \
  uv run grounded eval export-verdicts --results ../eval/results/<name>.json --git-sha <commit of the run>
```

It writes the blind `judge_agreement/v1.csv` and `v1.md` (the evidence of 20 items, no verdict anywhere) and the key
(`eval/results/judge-agreement-v1.key.json`, gitignored while the labels are made: what each `item_id` is and what the judge said). Four of the
faithfulness items are synthetic controls (a real claim with the sources of another question) and need one real judge call
each, on Groq's quota; a quota error stops it, and running it again completes the key. How the items were chosen, the source
run and what the number can and cannot say: [judge_agreement/README.md](judge_agreement/README.md).

The Author labels the sheet (`human_label` column) without seeing any verdict; the key is then copied next to the labels
(`judge_agreement/v1.key.json`, committed) and:

```bash
uv run grounded eval agreement --labels ../eval/judge_agreement/v1.csv --key ../eval/judge_agreement/v1.key.json
```

It prints exact agreement and Cohen's kappa (overall, per kind, real items only, controls only), the confusion matrices,
the disagreements and the PRD §8 target (0.8) as Markdown with `n` in every row. It refuses, listing every item, a sheet
with a missing or invalid label. Details: [docs/Tech.md §15.4](../docs/Tech.md).

**Done for `v1` (ticket 4.11b).** The labeled sheet, the key and the command's output ([judge_agreement/v1.agreement.md](judge_agreement/v1.agreement.md))
are committed, and the output is pasted in the README between its `<!-- agreement-report:start -->` and
`<!-- agreement-report:end -->` markers; a test fails when the output file or the README block differs from what the
command prints for the committed labels and key. The reading, with every disagreement: [judge_agreement/README.md](judge_agreement/README.md#result).
A new sheet (another seed or results file) would be `v2.*` next to these, never an edit of the `v1` labels.
