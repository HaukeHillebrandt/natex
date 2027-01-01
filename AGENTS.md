# AGENTS.md — using natex from any coding agent

natex is a Python toolkit for automated discovery of natural experiments in
tabular data. `natex sweep` searches any table for causal evidence without being
told a treatment, an outcome or a cutoff, and reports each finding figure first.
Around it stand the single methods: the LoRD3 scan finds regression-discontinuity
candidates, SuDDDS finds difference-in-differences events, DEE debiases
observational predictions with the discovered quasi-experiments, a Belloni-style
search selects instruments and synthetic-control donors, and user-specified
sharp/fuzzy regression-kink and difference-in-kinks designs are evaluated at known
policy cutoffs. Every discovered candidate passes a validation battery before it may
be called a finding. The implementation follows the corrections in
`docs/math_audit_final.md`, and three guarantees hold everywhere: the scans for a
treatment (LoRD3, SuDDDS, DEE) never read a declared outcome (`--outcome`, or
`column_roles` in the prep plan; an undeclared one is searched like any other column),
and in the sweep, which reads every column, the column that located a break is never the
evidence for what else changed there; every stochastic step is driven by one
seeded `numpy.random.Generator` (identical seed, identical output); and a
failed or underpowered computation is reported as `null`/`NaN`, never as 0.

This file is the contract for **any** coding agent (Claude Code, Codex,
Cursor, aider, …) that drives natex. Claude Code users can also install the
step-by-step skills in `skills/` (see "Where things live").

## Install

Requires Python >= 3.11. Into an existing uv project:

```bash
uv add git+https://github.com/HaukeHillebrandt/natex
```

Or work from a clone (dev extra brings pytest + ruff):

```bash
git clone https://github.com/HaukeHillebrandt/natex
cd natex
uv sync --extra dev
```

Core dependencies are exactly numpy/scipy/pandas/scikit-learn/typer/pydantic;
everything else is an optional extra: `plot` (matplotlib figures), `report`
(jinja2 LaTeX paper), `paperbanana` (diagram generation), `ml` (econml causal
forest), `gp` (torch/gpytorch/botorch surfaces for `natex.dee` on large data), `llm` (anthropic +
google-genai API backends). All features degrade gracefully when an extra is
missing.

## CLI surface

Run any command as `uv run natex <command> --help` for the full option list.

| Command | Purpose | Key inputs | Output files |
| --- | --- | --- | --- |
| `datasets` | Registry status: one line per benchmark dataset — found/missing, rows, ok, fetch source. Informational only, always exits 0. | `--root` (default: env `NATEX_DATA`) | stdout only |
| `fetch-data` | Download a dataset with a public direct URL into the data root (atomic rename + verify). Login-gated datasets print instructions and exit 1. | `NAME`, `--root`, `--force` | dataset file under the data root |
| `sweep` | The exhaustive search: every column against every date and measured variable, for all rows and each group, with every design (regression discontinuity and kink, interrupted time series, difference-in-differences, dates from which an amount matters more or less, policies that units adopt or end, amounts that units change in steps, comparisons of two periods, limits that hold in one group or only for rows below or above a value of a second column, units that change together, changes that last only for a while, bunching, arrivals, feasts whose date moves). Needs no roles. Best first command for any table. | `TABLES...` (files, folders or a plan), `--about`, `--rows`, `--units` (what every column is, in tables like `Year, Ohio, Iowa, ...`), `--ignore COL`, `--outcome COL`, `--group COL` (only this treatment: a yes/no column, `COL = VALUE`, `COL < VALUE`, or an amount such as a minimum wage), `--at COL=VALUE[=LABEL]` (a column's name as label: this is the treatment; `COL=FIRST..LAST[=LABEL]` for something that ended), `--assigned COL` (set by lot or on purpose), `--design`, `--fdr`, `--workers`, `--seed`, `--out` (default `out/sweep`) | `OUT/report.html`, `OUT/report.md`, `OUT/<table>/` with `findings.json`, `tests.csv`, `figures/` |
| `study` | Stage-0 analyst pass: profile -> understand -> prep plan -> search plan. Fully offline with the default `--backend null`. | `CSV`, `--context`, `--backend null\|agent\|anthropic\|gemini`, `--workdir` (default `OUT/guidance`), `--seed`, `--out` | `out/intake_report.json`, `out/prep_plan.json`, `out/guidance_log.jsonl` |
| `discover` | Where does a treatment you know switch? Its cutoffs along every number, every pair of up to ten of them, and all together (`rdd`, with the verdict of `survey`), the group and date at which a policy starts (`did`, SuDDDS), or the scan of the LoRD3 paper (`lord3`), which checks and measures every place that stands out. `--plan` consumes an intake report and tries every treatment. | `CSV` + `--treatment` (or `--plan intake_report.json`, optionally `--prep-plan prep_plan.json`), `--outcome`, `--forcing`, `--design rdd\|did\|lord3`, `--time`/`--unit`, `--k`, `--q`, `--degree` (default 1, and 0 for a yes/no treatment in `did`), `--seed`, `--out` | `out/results.json`; for `rdd` and with `--plan` also `out/discover_report.json` and `.md` |
| `survey` | The search of `sweep` for one CSV, plus a verdict from each of the seven method families (rdd, did, kink, iv, sc, bunching, dee): credible / design / null / inconclusive / skipped / needs_input / failed. `design` = a usable natural experiment without a clear effect; `inconclusive` = could not be tested properly, never a negative finding. Failed families are a recorded outcome, not a CLI failure. | `CSV`, `--context`, `--backend null\|agent\|anthropic\|gemini`, `--time`/`--unit`, `--cutoff COL=VALUE`/`--instrument COL`/`--threshold COL=VALUE` (repeatable), `--treatment`/`--outcome`, `--k`, `--q`, `--workers`, `--seed`, `--out` (default `out/survey`) | `OUT/report.html`, `OUT/report.md`, `OUT/survey.json`, `OUT/families/`, `OUT/figures/`, `OUT/intake/` |
| `kink` | Known-cutoff sharp/fuzzy RKD or difference-in-kinks local-polynomial estimation with HC1/CR1 and Fieller inference. | `CSV`, `--design rkd\|dik`, `--outcome`, `--running`, `--bandwidth`, plus `--treatment` or a known policy kink | `out/kink.json` |
| `debias` | Corrects the plain comparison of treated and untreated rows by the jumps at the cutoffs that `discover` finds. Tests every place and every whole cutoff (did rows choose their side, does another column jump), prints the effect at each, and gives a reason instead of an answer when fewer than three places are left. Any of `--k`, `--degree`, `--m-prime`, `--q-null`, `--k-prime`, `--t-side` takes the places from the scan of the DEE paper instead. | `CSV`, `--treatment`, `--outcome`, `--forcing` (where to look for cutoffs), `--covariates` (columns to keep), `--map` (columns on which the effect may depend), `--grid`, `--seed`, `--out` | `out/dee_result.json` |
| `instruments` | Belloni-style instrument selection plus honest 2SLS/J/AR estimation block. | `CSV`, `--treatment`, `--pool`, `--controls`, `--outcome` | `out/instruments.json` |
| `donors` | Synthetic-control donor selection, ATT and in-space placebo inference. | `CSV`, `--outcome`, `--unit`, `--time`, `--treated-unit`, `--t0` | `out/donors.json` |
| `paper` | Render the AI-draft paper from a results bundle (markdown always works; latex compiles when tectonic is on PATH). | `--bundle`, `--format md\|latex`, `--out` | `BUNDLE/paper/paper.md` or `.tex`/`.pdf` |
| `brief` | Write the deep-research handoff brief from a results bundle. | `--bundle`, `--out` | `research-brief.md` |

## Plan files for `natex sweep`

What the data cannot say about themselves goes into a plan: a JSON list with one entry per
table, run with `uv run natex sweep plan.json`. Only `file` is required. Where a list is needed, a
single name or a single cutoff will do.

```json
[
 {"file": "pay.csv",
  "name": "Pay",
  "about": "Exam scores and later pay of 900 former students of one school.",
  "rows": "students",
  "ignore": ["student_id", "pay_rank"],
  "at": [["hired", "2019-04-01", "the new pay scale starts"], ["score", 60]]}
]
```

- `file`: path relative to the plan (CSV, TSV, .txt with separators, Stata; Parquet and Excel need
  `natex-discovery[files]`). `name`: title in the report.
- `about`: one sentence on the data; the first paragraph of the report opens with it.
- `rows`: what one row is, in the plural; it is used in every sentence.
- `ignore`: ids, and columns computed from other columns (ranks, sums, copies in other units).
- `at`: cutoffs and dates known in advance, `[column, value]` or `[column, value, label]`.
  They are tested as named, which is more sensitive than a search. Name only what was known
  before anyone looked at the data. What began and ended again has a first and a last day:
  `["date", ["2020-03-16", "2020-05-31"], "first lockdown"]`.
- `assigned`: columns that somebody set, by lot or on purpose: `["arm"]`, or
  `["effort within model"]` for models that were run at several settings (`--assigned` on the
  command line). No table shows this. Their effect on every other column is then measured as in
  an experiment, so name only what really was assigned: people who chose a course are no trial.
- `units`: for tables with one column per state, firm or person: what the columns are
  (`"units": "state"`). Tables with one column per year, month, week or day are recognised
  without it.
- `targets`: the outcomes, when they are known (`--outcome` on the command line). Fewer
  questions are asked then, so weaker effects can be seen.
- `groups`: look only into these rows and compare them with the others (`--group` on the command
  line): `["member"]`, `["town = Ash"]`, or a side of a value, `["income < 20000"]`. A treatment,
  `["law"]`, is asked about in the same way, and breaks of other columns are left out. With `at` this
  asks about a limit that has two conditions, such as help from 65 on for low incomes.
- `running`, `designs`: restrict the search further; leave them out by default.

Reading the result: `strong` and `moderate` findings are breaks that survived the checks;
`weak` ones are listed under "Did not hold up". Findings with `about_the_table` say that a column
is filled in from some date on: no evidence about the world, but perhaps somebody stopped to tell
something. They stand in a section of their own. A break at a value that nothing in the table
explains is `moderate` at best: look for the law, limit or price list that names this value,
then run again with `at`. Before you tell anyone that a finding is causal, ask what else
happened at that point, whether the outcome is partly computed from the running variable, and
whether the way rows enter the table changed there.

## The AgentBackend file protocol (normative)

With `--backend agent`, natex asks its guidance questions **by writing files**
and blocking until you answer. You — the coding agent — are the LLM backend.

- **Request path.** natex writes `WORKDIR/requests/{seq:04d}_{task}.json`
  (e.g. `0000_understand.json`). `WORKDIR` is `--workdir`, defaulting to
  `OUT/guidance` — so with `--out out/` you watch `out/guidance/requests/`.
- **Request shape.** Every request file is a JSON object with exactly five
  keys: `task` — one of `understand`, `prepare`, `search_plan`,
  `interpret_discovery`, `audit_assumptions`, `review_control_group`,
  `method_applicability`;
  `payload` — the profile or discovery summary to reason over; `schema_hint`
  — the JSON schema the answer must satisfy; `instructions` — what to do for
  this task; `respond_to` — the absolute path to write the answer to.
- **Response path.** Write a single JSON object to `respond_to`, which always
  equals `WORKDIR/responses/<same filename>` (i.e. `out/guidance/responses/…`).
  Either the bare content object or a wrapper `{"content": {...}}` is
  accepted; a complete non-object (e.g. a bare list) is an error. Write the
  full object in one write — a partial file is simply re-polled.
- **Polling and timeout.** natex polls every 0.5 s and raises a `TimeoutError`
  naming both paths after 600 s (default) — write the response and re-run, or
  fall back to `--backend null` (deterministic offline heuristics).
- **Restart-safe sequencing.** The sequence number continues after any request
  files already on disk, so a re-run never overwrites earlier questions.
- **Logging.** Every request and response is appended to
  `OUT/guidance_log.jsonl` for reproducibility.
- **Advisory-only contract.** Your answers choose what is tested and may veto (a
  veto is recorded as a flag only), but they never compute or change a statistic:
  the same test gives the same numbers with and without guidance. Never invent columns
  that are not in the payload; never substitute a number for a `null`.

Worked example — natex writes `out/guidance/requests/0000_understand.json`
(`schema_hint` abbreviated; the real file carries the full JSON schema):

```json
{
 "task": "understand",
 "payload": {
  "profile": {
   "n_rows": 4632,
   "columns": [
    {"name": "test_score", "dtype": "float64", "n_unique": 3187, "missing_frac": 0.0,
     "is_numeric": true, "is_binary": false, "is_time_like": false},
    {"name": "scholarship", "dtype": "int64", "n_unique": 2, "missing_frac": 0.0,
     "is_numeric": true, "is_binary": true, "is_time_like": false}
   ],
   "panel_candidates": [],
   "forcing_candidates": ["test_score"],
   "treatment_candidates": ["scholarship"]
  },
  "context": "2012 college entrance exam administrative extract"
 },
 "schema_hint": {
  "title": "Understanding",
  "type": "object",
  "properties": {
   "shape": {"enum": ["cross-section", "time-series", "panel", "aggregated-cells"]},
   "unit_of_observation": {"type": "string"},
   "treatments": {"type": "array"},
   "outcomes": {"type": "array"},
   "forcing": {"type": "array"},
   "did_structures": {"type": "array"},
   "quirks": {"type": "array"},
   "notes": {"type": "string"}
  },
  "required": ["shape"]
 },
 "instructions": "You are given a column-level profile of a tabular dataset plus any user-supplied context. Describe what each column most likely measures and which columns could serve as treatment, outcome, forcing (running) variable, time, or unit identifiers. Answer as JSON matching the provided schema; do not invent columns.",
 "respond_to": "/abs/path/to/out/guidance/responses/0000_understand.json"
}
```

You answer by writing `out/guidance/responses/0000_understand.json`:

```json
{
 "shape": "cross-section",
 "unit_of_observation": "student",
 "treatments": [
  {"column": "scholarship",
   "reason": "binary award indicator; plausibly assigned at a test_score cutoff"}
 ],
 "outcomes": [],
 "forcing": [
  {"column": "test_score",
   "reason": "continuous entrance-exam score; classic running variable"}
 ],
 "did_structures": [],
 "quirks": [],
 "notes": "Two-column extract with no outcome column; downstream effect estimates will need an outcome merged in."
}
```

A typical guided session:

```bash
uv run natex study data.csv --context "..." --backend agent --seed 0 --out out/
# (answer the request files while study blocks)
uv run natex discover --plan out/intake_report.json --seed 0 --out out/
```

## Where things live

- `docs/method_cards/sweep.md` — the exhaustive search: what is asked, how p-values are made, checks, grades, error rates.
- `docs/method_cards/lord3.md` — where a treatment switches: the search of `natex discover`, its
  checks, effects and error rates, and the scan of the LoRD3 paper.
- `docs/method_cards/suddds.md` — SuDDDS DiD discovery: GESS control-group expansion, event effects.
- `docs/method_cards/dee.md` — DEE: disjoint places, local 2SLS, two GP surfaces mixed by stacking.
- `docs/method_cards/iv_sc.md` — instrument selection (Belloni/AR) and synthetic-control donors.
- `docs/method_cards/kink.md` — known-cutoff sharp/fuzzy RKD and DiK estimands, assumptions, inference, and fuzzy-composition caveat.
- `docs/method_cards/llm_analyst.md` — the analyst pass and guidance backends (null/agent/API).
- `docs/math_audit_final.md` — the governing math audit; **it wins any conflict** with other docs or comments.
- `skills/` — Claude Code agent skills (`natex-sweep`, `natex-survey`, `discover-natural-experiments`, `natex-write-paper`, `natex-lit-review`), symlink-installable into `.claude/skills/`.
- `docs/status/` — run-of-record numbers per phase (test counts, backtest results).
- `docs/plans/` — implementation history (the executed phase plans).

## Testing conventions

- `uv run pytest -q` runs the full offline suite, on all cores with `-n auto --dist loadfile`
  (about a quarter of the time); backtests are deselected via
  `addopts = -m 'not backtest'` in `pyproject.toml`.
- `uv run pytest tests/backtests -m backtest -q` runs the real-data backtests
  and requires the `NATEX_DATA` environment variable to point at the local
  benchmark data root (see `natex datasets` for what is present).
- Datasets are **never** committed to the repository — `natex fetch-data`
  reconstructs the data root; never commit anything under it or under `out/`.
- `uv run ruff check src tests` must be clean (line-length 100).
- CI runs Python 3.11–3.14; optional-extra tests skip gracefully when the
  extra is not installed.
