---
name: discover-natural-experiments
description: Run natex to find and validate natural experiments (RDDs, DiDs, IVs, synthetic-control donors) in a tabular dataset, serving natex's file-based guidance protocol yourself as the LLM backend. Use when the user says things like "find natural experiments in this dataset", "discover RDDs", "is there a discontinuity in this data", "run natex on this CSV", or "what quasi-experiments are hiding in here". Covers install, the natex study analyst pass, answering guidance request files, natex discover --plan, and honest interpretation of results.json.
---

# Discover natural experiments with natex

## 1. What natex is

natex is a Python toolkit that scans a tabular dataset for natural experiments —
regression discontinuities (RDD), difference-in-differences (DiD) events, instruments,
and synthetic-control donor pools — and puts every candidate through a validation
battery before it may be called a finding. Three hard guarantees hold everywhere:

- **The scans for a treatment never read a declared outcome** — search runs on treatment and
  covariates only, so discovered designs are not fit to the outcome. So declare it (`--outcome`, or
  `column_roles` in the prep plan): an undeclared one is searched like any other column.
  (`natex sweep` reads every column. There the column that located a break is never the evidence
  for what else changed.)
- **Guidance is advisory only.** Your answers choose which columns play which role, how
  they are prepared and what is tested first. They never compute or change a statistic: the
  same test gives the same numbers with and without guidance, and a veto is recorded as a
  flag only.
- **`null`/`NaN` means failed or underpowered, never zero.** natex never replaces a
  failed computation with a number, and neither may you.

## 2. Install

Requires Python >= 3.11. Into the user's existing uv project:

```bash
uv add git+https://github.com/HaukeHillebrandt/natex
```

Or work from a clone:

```bash
git clone https://github.com/HaukeHillebrandt/natex
cd natex
uv sync
```

Verify the install prints the command table:

```bash
uv run natex --help
```

## 3. Run the analyst pass

```bash
uv run natex study data.csv --context "<where the data came from, one sentence>" --backend agent --seed 0 --out out/
```

This profiles the CSV (column types, candidate treatments, forcing variables, panel
structures) and then asks guidance questions **by writing files** — with
`--backend agent` the command BLOCKS on each question (default 600 s per question)
until an answer file appears. Run it in the background or a second terminal, then
serve the protocol below while it waits. Pass `--context` whenever the user told you
anything about the data's origin; it is forwarded verbatim into every question.

## 4. Serve the AgentBackend protocol (you ARE the LLM backend)

While `natex study` runs, watch `out/guidance/requests/` for new `*.json` files
(poll the directory; files are named `{seq:04d}_{task}.json`, e.g.
`0000_understand.json`). Answer each one by writing a JSON file with the **same
filename** into `out/guidance/responses/`.

Every request file contains exactly five keys:

- `task` — one of `understand`, `prepare`, `search_plan`, `interpret_discovery`,
  `audit_assumptions`, `review_control_group`, `method_applicability`.
- `payload` — the data profile or discovery summary you must reason over.
- `schema_hint` — the JSON schema your answer must satisfy.
- `instructions` — what to do for this task.
- `respond_to` — the exact absolute path to write your answer to.

**Compose the answer JSON yourself** — you are the intelligence here. Read the
payload, think, and produce a single JSON object matching `schema_hint`. Never invent
columns that are not in the payload; never fabricate statistics or numbers; you may
flag concerns or veto (e.g. in `audit_assumptions`), and the veto is recorded as an
advisory flag only — no statistic is dropped or changed because of it.

Write the full, valid JSON object in **one write** to the `respond_to` path (which
equals `out/guidance/responses/<same filename>`). A partial file is simply re-polled;
a complete non-object (e.g. a bare list) is an error. Either the bare content object
or a wrapper `{"content": {...}}` is accepted.

Worked example — request file `out/guidance/requests/0000_understand.json`
(`schema_hint` abbreviated here; the real file carries the full JSON schema):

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

Your answer, written to `out/guidance/responses/0000_understand.json`:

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

Fallback: if you miss the timeout, the run aborts with a TimeoutError that names both
the request and response paths — write the response and re-run. Passing
`--backend null` instead re-runs fully offline with deterministic heuristics
(no files to serve).

When every question is answered, `natex study` finishes and writes
`out/intake_report.json` (profile, understanding, prep plan, ranked search plan) and
`out/guidance_log.jsonl` (every request and response, for reproducibility).

## 5. Run discovery

```bash
uv run natex discover --plan out/intake_report.json --seed 0 --out out/
```

Add `--backend agent` here too if you want to answer the discovery-time guidance
questions (`interpret_discovery`, `audit_assumptions`, `review_control_group`) — the
same file-serving protocol applies. Ranked plan candidates are scanned first, then
the exhaustive remainder within budget; coverage counts (scanned / skipped_budget /
failed / invalid) are always recorded, never silently dropped.

## 6. Interpret the results for the user

`out/discover_report.json` (and `.md`, the same in words) holds the answer; `out/results.json`
is what `natex paper` and `natex brief` read. Report to the user, in this order:

- **The verdict**, `status` with its `reason`, one plain sentence with the place, the share of
  treated rows on both sides, and the change of the outcome. `credible`: the treatment jumps
  there, no check speaks against it, and an outcome jumps too. `design`: the same without a
  clear effect. `null`: no such place. `inconclusive`: it could not be tested properly, which
  is never a negative finding.
- **The places found**, `designs`: treatment, `running`, `cutoff` with the range in which it
  must lie, `treated_below` and `treated_above`, `p_corrected` (for every place tried), the
  `checks` (did rows choose their side? could the running variable be a result of the
  treatment? do things that were fixed before jump as well?), and `also_changes`, the other
  columns that jump at the same place and could be the real reason.
- **The effects**, `designs[i].outcomes`, one entry for every candidate outcome: `estimate`
  with `low` and `high` is the jump of the outcome, `per_treated` the same for each row that
  takes up the treatment because of the cutoff. Say which outcomes jump and which do not. In
  `configs`, `summary.effects_by_outcome` holds the same.
- **What was covered**: `searched.role_space` (every treatment with every running variable,
  and every panel), `searched.excluded` (columns left out, each with its reason) and the
  counts scanned / skipped_budget / failed / invalid.

Inference notes. State these ONCE, in a closing paragraph, not after every number:

- `p_corrected` counts every place and every variable that was tried. The scan of the paper
  (`--design lord3`) gets its p-value from a **fitted-null Monte Carlo** (a parametric bootstrap).
  The panel search (`--design did`) gets it from tables in which every unit keeps its own history,
  but at other dates (`null_kind` = `shifted`), or in which single people trade what is unusual
  about them (`rows`). All use the **+1-rank** correction; a panel search that stops its draws
  early divides ten by the number drawn. They are **not exact** and must not be described as exact.
  Only a policy that switches once per unit has an exact p-value (`order`).
- The panel search can name a group whose change its test cannot judge: one unit alone, a few
  units, or units that changed at different dates. Then `summary.not_tested` of its entry in
  `configs` says why (`did.scan.not_tested` in the `results.json` of `--design did`). Report the
  group as named, not tested, with that reason, and never as a null result.
- `searched.notes` says what was not searched in full, such as pairs of columns or a part of the
  rows. A panel search that was not complete has `summary.search_complete` = false and the reason
  in `summary.search_notes` (`did.searched.complete` and `did.searched.notes` with `--design did`).
  Tell the user what was not searched.
- The size of an effect is measured on the rows that also located the cutoff, so just above
  the detection limit it is too large on average. For a headline number prefer an **honest
  split**: discovery in one half of the rows, estimation in the other.
- `per_treated` needs a clear jump of the treatment. Always surface `weak_instrument` and
  `first_stage_t`, and report an interval exactly as given: Anderson-Rubin and Fieller sets
  may be disjoint, unbounded or empty, and natex never coerces them into a tidy interval.
- A passed check does not prove the design. The count of rows at the cutoff is a falsification
  check, and nothing in a table can rule out that another rule starts at the same place. Look
  for the law, the age limit or the grant that explains the cutoff before you call it causal.
- `null`/`NaN`/"—" in any field means the computation **failed or was underpowered**.
  Report it as such and NEVER substitute a number.
- Guidance (including everything you wrote in step 4) is advisory only.
- A treatment that switches once for everybody, at one date, has no comparison: there is no
  row from the same time without it. `natex sweep` looks for the break of the outcome at that
  date and grades it as what it is, a series before and after.

## 7. Known-cutoff kink designs

Discovery is for *unknown* designs. When the user already knows a policy cutoff where a
schedule changes **slope** (a kink, not a jump) — e.g. a benefit formula, tax bracket, or
subsidy taper — skip the scan and evaluate the design directly:

```bash
uv run natex kink data.csv --design rkd --outcome y --running score \
  --policy-kink -0.4 --cutoff 0 --bandwidth 1500 --out out/
```

`--design dik` (difference-in-kinks) additionally needs `--time`/`--t0`; fuzzy variants
take `--treatment` instead of the known `--policy-kink` / `--policy-kink-change`. A
bandwidth is always required — there is no automatic selector. Estimands, identifying
assumptions, and the required sensitivity analysis (bandwidths, donuts, placebo cutoffs)
are documented in `docs/method_cards/kink.md`; report `out/kink.json` fields as-is,
including `weak_first_stage` and Fieller set kinds, and treat `null` as failed, never zero.

## 8. Warnings

- **Never fabricate** statistics, p-values, or columns — every number you report must
  come from natex's output files or from a payload you were given.
- Every discovery needs the full **validation battery** (randomization, placebo,
  density) before you call it a finding; a high LLR alone is not a finding.
- Anything drafted downstream of these results is **AI-generated** and must be
  verified by a human before circulation.
