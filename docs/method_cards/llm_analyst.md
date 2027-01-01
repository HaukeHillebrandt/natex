# Method card — LLM analyst pass (Stage 0) + scan guidance backends

**Source:** design spec §6 (6a Stage-0 analyst pass, 6b targeted-first-exhaustive-still,
6c in-scan guidance hooks + backends) and §4 (`natex.study` / `natex.discover` API contract);
spec §10 risk "LLM guidance could bias discovery" governs every guarantee below.
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — this layer adds NO
new inference code; all statistics are reused verbatim from the scan/validate/estimate
modules (audit item 1 lineage: +1-rank Monte-Carlo p-values, honest framing).
**Modules:** `natex.data.*` (parse, levels, units, spec: how a table is read),
`natex.intake.*` (profiler, prep, plans, analyst), `natex.llm.*` (backends, agent, api, log),
`natex.discover`, `natex.guidance_eval`.
**Eval scaffold:** `benchmarks/guidance_eval.py` (blind-vs-informed rank of the true design;
CI slice in `tests/test_guidance_eval.py`). **Run of record:**
[docs/status/phase-llm-analyst.md](../status/phase-llm-analyst.md).

## What it does

An optional LLM sits BESIDE the pipeline as an analyst, never inside the statistics:

1. **Stage 0 — `natex.study(csv_or_df, context, guidance, rng, out)`**: read and profile the
   table (next section), ask the backend to **understand** it (column roles, dataset shape,
   quirks), propose a declarative **PrepPlan** (drops, filters, encodings, discretization,
   optional seeded subsample — executed ONLY by natex code; the LLM never emits code), and
   rank design candidates into a **SearchPlan** (RDD running variables, DiD unit x time
   panels). Filters name values as the file writes them (`"2010-01-01"`, `"Yes"`); the saved
   plan shows them as natex reads them (2010.0, 1). A plan that leaves no row is refused.
   Returns a serializable `IntakeReport`; `report.prepare()` yields a `Dataset` ready for
   discovery.
2. **`natex.discover(data, design, guidance, search_plan, rng, budget, out)`**: scans
   ranked plan candidates first at full resolution, then the exhaustive remainder derived
   from the bound dataset spec, within budget — and ALWAYS reports what was and wasn't
   searched (spec 6b).
3. **In-scan hooks (spec 6c)**: after each scanned config's validation block the backend may
   `interpret_discovery` and `audit_assumptions`; on the DiD GESS effects path it may
   `review_control_group`. All ADVISORY — responses land in `ConfigRecord.advisory` and the
   guidance log, never in a statistic.

Everything works with no LLM at all: the default `NullBackend` applies fixed rules to the
profile, so `natex study` / `natex discover` run offline with no API key. Only a language
model can read the free text of `context`. Without one, `guidance_errors` notes that it was
not used and which options of `natex survey` say the same (`--treatment`, `--outcome`,
`--time`, `--unit`, `--cutoff`, `--threshold`, `--instrument`).

## How a table is read

All commands read a table the same way (`natex.data.parse.typed_frame`), and the profile
says what each column could be used for (`natex.intake.profiler.profile`). Nothing here looks
at how a column goes together with a possible outcome.

| what | rule |
|---|---|
| files | CSV and other text files, whatever separates the cells (comma, semicolon, tab, bar, or blanks as R writes them) and however they are encoded, also compressed; Stata (`.dta`, words behind the numbers are kept); with `natex-discovery[files]` also Excel (`.xlsx`) and Parquet. Titles and sources above the header are skipped. Of an Excel file the first sheet that holds a table is read, and a note of the search names the others. |
| dates | Every ordinary spelling (`2020-01-31`, `31.01.2020`, `Jan 2020`, `2020Q1`, `202001`, `20200131`) becomes a decimal year, 2020.5 being July 2020. A season (`2010/11`) or a period (`2001-2003`) counts as its first year. One column has one order of day and month. A date that somebody names (`--at`, `--group`, `--cutoff`) is read as the cells of its column are: `05/10/2016` is 5 October beside `25/10/2016`, and `2010/11` is a season among seasons. The run prints how it understood such a date. |
| numbers | `$1,200`, `45%`, `1.234,5`, `1 200`, `(1,200)` for minus 1,200, `36 months` and `€1.2M` next to `€500K` are numbers. `1.231` is 1,231 in a file whose other columns have decimal commas (`9,6`); if the file does not tell, it is 1.231, and the search says so. `<5` and `85+` count as 5 and 85, and notes behind a number do not count (`12.3[1]`, `2019 (est.)`, `5*`). `14:35`, `2:35 PM` and `3:59:58` are hours: 14.58 and 4. |
| no value | Empty cells, marks (`..`, `:`, `-`, `*`), `n.a.`, `missing` and infinite numbers (growth from zero). Also up to five words such as `unknown`, beside more than five different dates or years, and beside other numbers if at most half of the cells are words. `read_as` names them. Signs that are the answers stay, such as `+` and `-`. |
| numbers for "no answer" | Missing too: 99, 999, 9999 and the like (98, 88, 77, 99.9, -99), if they lie far outside all other numbers, that is by three times their range, or by half of it for 9999 and more. Below 0, where no other number is, -99 is always far enough. -1 to -9 and 7 to 9 are missing only if they cannot belong to the answers: 9 beside 1 and 2, -9 beside 0 to 10, -1 if it is five times as frequent as the usual number from 1 to 9. What one column leaves open the whole table can settle: a rare -1 that is the only number below 0 in many columns (five, and a tenth of those with numbers) is missing in all of them, also beside 0 and 1, if it stands beside 1 and 2, without a 0, in a quarter of them. The same holds for a rare 99 or 999 far above all others. Votes of -1, 0 and 1 and scales from -2 to 2 stay. Dates: 9999-12-31, 0000-00-00 or 0, and 1900-01-01, 1970-01-01 or 2099-12-31 away from all others. `read_as` names these as well. |
| spelling | `OHIO`, `Ohio ` and `ohio` are one word, written as most rows write it; `read_as` names the others. `AA`, `Aa` and `aa` stay three genotypes. |
| yes/no | Yes/No, true/false and two different numbers (1/2, or 4.25/5.05) become 1/0. `read_as` keeps what counts as 1. |
| clocks | Name and values must agree. The name is read as whole words (`week`, `survey_wave`, `days_since_launch`), and the values must count on or lie in the calendar. A plural (`years`, `weeks`) also needs values that are all frequent, or it is a length of time, such as the years somebody played in a league. So `benefit_days`, `hours_last_week`, `income_last_year` and `sentiment` are measurements, and `sales_month` is one unless it runs from 1 to 12. Years from 1900 to 2035 that come up again and again are a clock under any name. A year column and one for the month, the quarter or the week also give one clock, `year + month`. A date of birth, and the year a house was built or a firm was founded (`birth_year`, `dob`, `yr_built`), is a clock for cohorts in states. It is also a running variable, since it tells how old somebody is and not when they were observed. |
| periods in words | `Wave 2`, `3rd round`, `T1`, `Week -4` and `6 months` are numbers in a column that is named after time, `March` is 3, and `baseline` is 0. Of three or more, `pre`, `post` and `follow-up` are 0, 1 and 2, as are `baseline`, `midline` and `endline`. Two values that say before and after (`pre` and `post`, `baseline` and `endline`) become the clock `period = after`, 0 and then 1. `Fall 2010` is a date, the first day of the last quarter. The order of other words is not known, so `--time` refuses them. A yes/no column tells two periods apart if its name does: 1 is the later one for `post`, `after_2010`, `pre_post` and `wave_2`, and the earlier one for `pre` and `baseline` (only the search uses these; for the survey write 1 for after). `part_time` and `after_school` are traits. |
| dates of a start | A date that each unit keeps while time goes on says when something starts there: `first.treat` is 2004 in all rows of a county that is treated from 2004 on, and 0, 9999, `never` (or up to five other words) or empty in the others. Where others say 0 or `never`, an empty cell is unknown, and so is the policy there. It becomes the yes/no column `first.treat = reached`, a treatment. The date itself is no running variable, no outcome and no unit. Most units have to be seen before their date and after it, so the first and the last year of a firm do not count. Nor do dates of birth and the year of a `peak`. Where time counts from 1, the name has to say it as well (`first`, `start`, `treated`, `policy`, `cohort`), since 3 may be the number of children. |
| codes | Whole numbers named after things or kinds (`person_id`, `zip`, `state`, `occupation`) and row numbers name rows. They are categories: no running variable and no outcome. What is measured comes first in `income_household` or `beds_hospital`, so these are numbers, and `period_id` is a clock. |
| categories | Frequent values become yes/no columns, `tier = gold`: one for a column with two values (the rarer one, unless it says no, control, refused, uninsured or before; of group 1 and 2 it is 2), else the 5 most frequent ones that have at least 5% of the rows (and 20) on each side, at most 20 per table. |
| cut from a number | An age group only spells the age: each of its three or more values covers a stretch of its own (too neatly for chance, 1 in 1,000). It changes at 65 by definition, so its values are no treatments unless somebody declares one (`--treatment "tier = gold"` when points decide the tier). `cut_from` in the profile names the number. |
| running variables | Numbers with at least 6 different values, and dates of birth, but no other clock: before and after are no two groups of comparable rows. The numbers of a panel's units (plot 1 to 24) are none, since plot 7 is no more than plot 6; an age is one even where each row is an age in a year. In a panel, a number that only rises (or only falls) from each time to the next is time once more: a trend, a price level that is the same for all, the number of the row. |
| shared on a date | Columns with one value per date for all rows (`by_date` in the profile names the clock): the unemployment of the whole country in a table of its states, an alarm, a column for one year such as `y96`. They can tell when everybody is treated and never who is. A discontinuity search therefore pairs them only with each other, and a date is then one observation. For any other treatment they are no outcomes. |
| treatments and outcomes | Yes/no columns are candidates for both. Values of longer categories are tried as treatments after them. Of columns that split the rows into the same two groups (granted, its label, rejected) only the first counts. Every measured number is an outcome too, except one that numbers the rows (1, 2, 3 from the first row to the last). A category named as the outcome is set aside with all its values, since they would explain each other. The same holds for one category that is spread over yes/no columns, such as one per region or per arm: no row has two of them. Exactly one is 1 in every row, or their names differ only at the end (`arm_b`, `arm_c`), or a third column excludes both. Two columns alone may also be a ban and what it ended, and that is an effect. |
| panels | A unit seen at several times, whatever it is called. A plain number is one only if no name or code is, so the number of fines in a state is no unit. People in states over years are a panel once each state and year is averaged: such pairs are in `cells_to_average`, and their rows are not independent. |
| not used | `not_scanned` names every column that is not used, or only in part, with the reason. |

**Rows.** No column and no row is dropped because of gaps. A search uses the rows that are
complete for its treatment, its running variables, time and unit. A search for a treated group
in a panel also needs the covariates that define groups. `Dataset.nan_dropped_by_column`
counts the rows lost to each column. The background model (`Dataset.X`) fills gaps of the
other covariates with the average of the column. It leaves out names, ids, free text and
categories with many values, since one column per row would explain any treatment, the
treatment told once more (its label, its amount, `rejected` beside `granted`, the other arms), and
columns that only one treatment group reports (the dose of a drug). `Dataset.excluded` lists them
with the reason.

**Nothing to search.** A table without a yes/no column, or without a number to jump along and
without a panel, gives a sentence in `guidance_errors` that names the closest column.
`natex sweep` needs no treatment.

## Task vocabulary

Seven task literals in `natex.llm.backends.TASKS`: `understand`, `prepare`, `search_plan`
(Stage 0, in this fixed order — the MockBackend contract), `interpret_discovery`,
`audit_assumptions`, `review_control_group` (in-scan, in this order per scanned config),
`method_applicability` (`natex survey`; a cutoff or threshold may be written like a cell of the
table, `"2005-03"` or `"$3,000"`).
The spec's mid-run `propose_forcing_variables` / `propose_candidate_events` hooks (6c rows
1–2) are satisfied by the Stage-0 SearchPlan in this phase; the two extra task literals are
NOT in `TASKS` until a phase needs mid-run refinement.

## NullBackend heuristics (the no-LLM degradation path, spec 6a)

Deterministic, derived from the request payload alone — NO rng, NO data access, NO network.
Identical payload ⇒ identical content and bitwise-identical `raw_text`
(`json.dumps(content, sort_keys=True)`). Constants are module-level in
`natex/llm/backends.py`. NullBackend NEVER vetoes.

| task | payload contract | heuristic content |
|---|---|---|
| `understand` | `{"profile": <IntakeProfile dict>, "context": str\|None}` | `shape`: `"panel"` if `panel_candidates` else `"aggregated-cells"` if `n_rows < _AGG_MAX_ROWS (5000)` and some column name matches `^(n\|count\|n_obs\|weight\|wt\|pop\|population\|cells?)$` (case-insensitive) else `"time-series"` if some time-like column has `n_unique == n_rows` else `"cross-section"`. `unit_of_observation`: first panel candidate's unit column else `"row"`. `treatments`: columns with two values, then values of longer categories. `outcomes`: numbers (no clocks, codes or row numbers), then the columns with two values. `forcing`: numbers with 6 different values or more, except clocks. `did_structures`: the panels with one row per unit and time, only without any of these the groups in `cells_to_average`. `quirks`: `"<col>: constant column"` for `n_unique <= 1`; `"<col>: {pct}% missing"` for `missing_frac > _QUIRK_MISSING (0.2)`. `notes` names the backend: `"NullBackend heuristics (no LLM)"`. |
| `prepare` | `{"profile": ..., "understanding": ..., "seed": int, "context": ...}` | PrepPlan dict: `drop_cols` = empty and constant columns; `subsample = {"n": _SUB_N (200,000), "seed": payload["seed"]}` only for a table with more than `_SUB_MAX (500,000)` rows that is no panel; everything else empty. |
| `search_plan` | `{"profile": <post-prep profile dict>, "understanding": ..., "context": ...}` | One `rdd` candidate per treatment: outcome = the first outcome guess that leaves a number to jump along, forcing = all other running variables. Then one `did` candidate per two-valued treatment and panel. `priority` = running index. The plan only sets the order: `discover` tries every combination. `budget` stays empty. After any backend, `study()` adds what nobody thought of: each value of a longer category (`tier = gold`) as a treatment along all running variables, in last place. |
| `interpret_discovery` | `{"candidate": ..., "summary": <summary block WITHOUT effects>, "context": None}` | `{"summary": "<deterministic sentence naming design, dominant forcing column (max abs influence) and location>", "matched_policies": [], "confounded_risk": "unknown", "note": "NullBackend: no domain knowledge applied"}` |
| `audit_assumptions` | `{"candidate": ..., "validation": {p_value, placebo/composition fields}}` | `{"excludability": "unreviewed", "monotonicity": "unreviewed", "sutva": "unreviewed", "veto": false, "caveats": ["NullBackend: assumption audit requires a human or LLM reviewer"]}` |
| `review_control_group` | GESS expansion dict (profile, expansions, mse_trace, subset_values, n_control, n_tau) | `{"face_valid": null, "veto": false, "reason": "NullBackend performs no substantive review; n_expansions=<len(expansions)>"}` — NullBackend NEVER vetoes. |

The `seed` in the `prepare` payload is drawn from the pipeline's single
`numpy.random.Generator` by `study()` and stored IN the plan, so a serialized plan replays
bitwise without the original rng.

## Backend matrix

All backends satisfy the `GuidanceBackend` protocol (`name: str`,
`complete(GuidanceRequest) -> GuidanceResponse`) and are importable from `natex.llm`.

| backend | `name` | transport | determinism | install | CI testing |
|---|---|---|---|---|---|
| `NullBackend` | `null` | none (pure function of the payload) | bitwise | core | full unit tests (`tests/test_llm_null.py`) |
| `MockBackend` | `mock` | none (canned response list, records every request) | as canned | core (tests) | it IS the CI backend for study/discover/hook/eval tests |
| `AgentBackend` | `agent` | file-based request/response under a workdir (subscription mode, zero API cost) | as the answering agent | core | thread-answered round trips (`tests/test_llm_agent.py`); manual smoke in the status doc |
| `AnthropicBackend` | `anthropic` | Anthropic Messages API, structured `output_config` json_schema output | non-deterministic | `[llm]` extra | fake injected client (`_client=`) pins kwargs; real-SDK constructor smoke skips without the extra; NEVER a live call in CI |
| `GeminiBackend` | `gemini` | google-genai `generate_content`, `response_mime_type` + `response_json_schema` (one-shot TypeError fallback to schema-free JSON on older SDKs) | non-deterministic | `[llm]` extra | same fake-client policy |

Install line for the API backends (SDKs imported lazily; a missing SDK raises ImportError
with exactly this remedy):

```bash
pip install 'natex-discovery[llm]'      # anthropic>=0.40, google-genai>=1.0
```

Both API backends send one user message (`TASK_INSTRUCTIONS[task]` + sorted-JSON payload +
"Respond with a single JSON object.") and, when the request carries a `schema_hint`, a
strictified schema (`_strict_schema`: every object node gets `additionalProperties: false`
and `required = all properties`; numeric/length/pattern constraint keys are stripped —
which is why pydantic models destined for schema hints validate ranges in
`field_validator`s, never `gt=`/`le=` field constraints).

### AgentBackend file protocol

`AgentBackend(workdir)` creates `workdir/requests/` and `workdir/responses/`. Each
`complete()` writes `requests/{seq:04d}_{task}.json`, echoes one instruction line
(`natex guidance request (<task>): answer by writing JSON matching schema_hint to
<response_path>`), and polls `responses/{seq:04d}_{task}.json` (default every 0.5 s,
timeout 600 s). `seq` continues after existing request files, so restarts are safe and
monotone. Empty or partially-written response files are tolerated (the poll just
continues); a parsed non-dict is a `ValueError`; the timeout error names the exact response
path to write. The answering agent may reply with either the bare content object or a
`{"content": {...}, ...}` envelope.

Example request (`out/guidance/requests/0000_understand.json`, abridged):

```json
{
 "task": "understand",
 "payload": {
  "profile": {
   "n_rows": 300,
   "columns": [
    {"name": "x0", "dtype": "float64", "n_unique": 300, "missing_frac": 0.0,
     "is_numeric": true, "is_binary": false, "is_time_like": false},
    {"name": "T", "dtype": "float64", "n_unique": 2, "missing_frac": 0.0,
     "is_numeric": true, "is_binary": true, "is_time_like": false}
   ],
   "panel_candidates": [], "cells_to_average": [],
   "forcing_candidates": ["x0", "x1", "x2", "y"],
   "treatment_candidates": ["T"], "level_candidates": [], "not_scanned": {}
  },
  "context": null
 },
 "schema_hint": { "...": "Understanding.model_json_schema()" },
 "instructions": "You are given a column-level profile of a tabular dataset ...",
 "respond_to": ".../out/guidance/responses/0000_understand.json"
}
```

Example hand-written response (`out/guidance/responses/0000_understand.json`):

```json
{
 "shape": "cross-section",
 "unit_of_observation": "row",
 "treatments": [{"column": "T", "reason": "binary 0/1 indicator"}],
 "outcomes": [{"column": "y", "reason": "continuous response variable"}],
 "forcing": [{"column": "x0", "reason": "plausible running variable"},
             {"column": "x1", "reason": "plausible running variable"}],
 "did_structures": [],
 "quirks": [],
 "notes": "answered by the calling coding agent"
}
```

## Guarantees (spec 6b/6c — how guidance cannot bias discovery)

- **Coverage is always reported (6b).** A SearchPlan ORDERS the scan, it never truncates
  it: every enumerated configuration becomes a `ConfigRecord` with `status` in
  `scanned / skipped_budget / failed / invalid`, and `DiscoverReport.searched` carries
  `n_total / n_scanned / n_skipped_budget / n_failed / n_invalid`, the effective budget
  dict, and the plan-vs-exhaustive candidate split. Budget cuts are listed as
  `skipped_budget`, never dropped; invalid plan candidates are recorded with the reason,
  never silently discarded.
- **Guidance decides what is looked at, never how it is tested.** A backend can change the
  roles of columns, the order of the search, the preparation (dropped columns and rows,
  encodings, a subsample), the cutoffs, thresholds and instruments to test, and which
  families run. So a run with guidance can give other results than one without. It cannot
  change `k`, `q`, the coarse grid or any limit of a verdict: these are natex's own
  (`plans.own_settings`), and `study()` notes a suggestion in `guidance_errors` without
  using it. Settings given by the user (`budget=`, `--k`, `--q`) always win.
- **Hooks never gate statistics (6c).** Hooks fire only when a backend was passed, are
  advisory-only, and are mutation-tested: the same data + seed with `guidance=None` and
  with an always-vetoing MockBackend produce bitwise-identical statistical output once the
  `advisory` / `advisory_veto` / `vetoed_by_guidance` keys are stripped
  (`tests/test_discover.py`).
- **A veto is only ever a flag.** `audit_assumptions` veto sets `advisory["vetoed"]` and
  `summary["advisory_veto"]`; `review_control_group` veto sets
  `effects["gess"]["vetoed_by_guidance"]`. τ̂/se/p are computed and reported regardless.
- **The scans for a treatment (LoRD3, SuDDDS, DEE) never read a declared outcome.** An undeclared
  one is searched like any other column. The sweep reads every column; there the column that located
  a break is never the evidence for what else changed.
- **Hooks do not see the data.** Hook payloads carry no raw data arrays and no
  outcome values (asserted in tests); Stage-0 prep filters that touch a surviving
  candidate's outcome column are flagged in `guidance_errors` as a data-snooping warning
  (audit item 1 lineage) — warning only, never a hard failure.
- **Failures never fabricate numbers.** A failed config gets `status="failed"` with
  `llr`/`p_value` = `None` (NaN serializes to null, never 0.0); a failed hook becomes
  `advisory[<hook>] = {"error": ...}` with the config's statistics untouched; a failed
  Stage-0 guidance step falls back to the NullBackend rules, recorded by name in
  `guidance_errors` (or re-raised under `study(strict=True)`).
- **One rng.** `study()` and `discover()` require an explicit `numpy.random.Generator`;
  hooks consume no randomness; identical seed ⇒ identical report JSON.

## Reproducibility: guidance log + MockBackend replay

Every request+response — for EVERY backend, including Null — is appended to an append-only
JSONL guidance log (`guidance_log.jsonl` next to the outputs whenever `out=` is given):
one line per call with `seq`, `ts`, `task`, `backend`, the full `request`
(task/payload/schema_hint) and `response` (content/raw_text/backend). API backends are
inherently non-deterministic; a run is replayed by feeding the logged response contents, in
logged order, back through `MockBackend([...])` — the Stage-0 task order
(understand → prepare → search_plan) and the per-config hook order
(interpret_discovery → audit_assumptions → review_control_group on the GESS path) are
documented contracts, so the canned list lines up.

## Evaluation scaffold

`natex.guidance_eval.run_guidance_eval(make_backend, ...)` buries a known true design among
decoys per `EvalCase` and reports the rank of the truth in the resulting SearchPlan, blind
(`guidance=None` ⇒ Null heuristics) vs informed (the provided backend). The gate question:
does the informed plan hit the true config at a lower rank? CI proves the discrimination
with MockBackend only (informed rank 0 vs blind rank ≥ 1 on the decoy-first rdd cases);
API arms are manual-only via `benchmarks/guidance_eval.py`.

## Boundaries (deliberate v1 scope)

- The spec's sandboxed-pandas escape hatch (6a.3) is OUT of scope — prep is declarative
  plans only, validated against the real dataframe and executed by natex code.
- `propose_forcing_variables` / `propose_candidate_events` are not separate mid-run tasks
  (see Task vocabulary above).
- API-backend live calls are never tested in CI; SDK call shape is pinned by fake-client
  kwarg assertions and the manual smoke recorded in the status doc.
- `natex study` always applies at least NullBackend heuristics; CLI `--backend null` passes
  `guidance=None` to `discover`, keeping the null case hook-free.
