---
name: natex-survey
description: Run the natex one-command survey on one table: an exhaustive search for causal evidence, reported figure first, plus a reasoned verdict from each of the seven quasi-experimental method families (rdd, did, kink, iv, sc, bunching, dee). Use when the user says things like "survey this dataset for natural experiments", "run natex against this dataset", "which quasi-experimental designs apply to this data", or "one-command natex report". Covers the natex survey CLI, serving the method_applicability guidance task as the analyst backend, declared-input flags for offline runs, and honest presentation of report.html.
---

# Survey a dataset with natex — one command, one report

## 1. The one-command flow

```bash
uv run natex survey data.csv --context "<where the data came from, one sentence>" --seed 0 --out out/survey
```

This does two things and writes one report. First it runs the search of `natex sweep`:
every column against every date and measured column, for all rows and each group. Its
findings open the report, figure first, or what one of the families found when the search found
nothing (the natex-sweep skill says how to refute and present them; use that skill alone when
nobody asked about particular methods or there are several tables). Then it tries ALL seven
method families, in a fixed order, and gives a verdict for each, including reasoned SKIPs. The
seven families:

- **rdd** — regression discontinuity: finds places where a yes/no column jumps along a
  measured one, then checks each place and measures how far every outcome jumps there.
- **did** — difference-in-differences: every policy that some units took up and others did
  not, against every outcome. Without a policy column it looks for a group that left the
  path of the others.
- **kink** — what changes at a cutoff or date you name: a jump or a bend in any outcome.
- **iv** — every treatment and outcome seen through the instruments you name.
- **sc** — synthetic control: every unit that took up a policy against a mix of others that
  moved like it before.
- **bunching** — do rows pile up at a threshold you name?
- **dee** — no finding of its own: it checks, after a usable rdd result, how far the plain
  comparison of treated and untreated rows is off.

What lands under `--out out/survey`:

- `survey.json` — machine-readable verdicts: per-family status (`credible`, `design`, `null`,
  `inconclusive`, `skipped`, `needs_input`, `failed`), reason, key numbers, coverage counts
  (for rdd/did: the role space scanned and the columns excluded, with reasons).
- `report.html` (one self-contained page) and `report.md` — the report.
- `families/<name>.json` — full per-family detail.
- `figures/` — per-family PNGs (with the `[plot]` extra); a missing figure is
  recorded as `no figure: <reason>`, never silently absent.
- `intake/` — the stage-0 analyst artifacts (profile, understanding, prep plan,
  search plan) plus `intake/guidance_log.jsonl`, the reproducibility log of every
  guidance request and response.

A failed family is a recorded outcome, not a crash: the command exits 0 whenever
`survey.json` was written.

## 2. Serve the guidance protocol as the analyst (`--backend agent`)

Add `--backend agent` and the run BLOCKS on guidance questions written as files.
Watch `out/survey/guidance/requests/` (poll it; files are named
`{seq:04d}_{task}.json`). A survey asks the three study tasks first —
`0000_understand.json`, `0001_prepare.json`, `0002_search_plan.json`, served exactly
as in the discover-natural-experiments skill — then ONE
`0003_method_applicability.json`. Answer each by writing a single JSON object
matching the request's `schema_hint` to `out/survey/guidance/responses/<same
filename>` (the request's `respond_to` path) in one write.

The `method_applicability` payload carries the column profile, your `--context`, the
declared inputs, per-family requirement checklists with met/unmet flags, and the
heuristic verdicts. You decide per family: `run` true/false, a reason, and optional
`config_hints`. Rules:

- You may override the heuristics BOTH ways; every override is recorded in
  `survey.json` (`heuristic_said` vs `analyst_said` plus your reason). A family you
  turn off shows as `skipped` with your reason — never silently absent.
- Hints choose **questions, never statistics**: cutoffs, instruments, thresholds,
  treated unit and t0 say what is tested; no number is computed, changed or dropped because
  of your answer. More tests mean a stricter correction, so name only what you can justify.
- Never invent columns not in the payload and never fabricate numbers. Hints naming
  unknown or non-numeric columns are dropped and the drop is recorded.
- Explicit user declarations (the CLI flags in section 4) always win over hints.
- Families your reply omits keep their heuristic decision.

Worked example: the profile shows a firm-year panel and the context says wage
subsidies taper above a statutory 30-employee threshold. The heuristics left kink
and bunching at `needs_input` (no declared cutoff or threshold) — the statutory
threshold is exactly the input they need, so hint it and turn them on, and confirm
did on the panel. Response written to
`out/survey/guidance/responses/0003_method_applicability.json` (three decisions
shown; omitted families keep their heuristic verdicts):

```json
{
 "families": [
  {"family": "kink", "run": true,
   "reason": "context names a statutory 30-employee threshold where the subsidy schedule changes slope",
   "config_hints": {"cutoffs": [{"column": "n_employees", "value": 30}],
                    "instruments": [], "thresholds": [],
                    "treated_unit": null, "t0": null}},
  {"family": "bunching", "run": true,
   "reason": "firms have an incentive to stay just below the statutory threshold",
   "config_hints": {"cutoffs": [], "instruments": [],
                    "thresholds": [{"column": "n_employees", "value": 30}],
                    "treated_unit": null, "t0": null}},
  {"family": "did", "run": true,
   "reason": "firm-year panel in which firms took up the subsidy in different years"}
 ]
}
```

Backend or parse failures fall back to the heuristic verdicts per family with the
error recorded — never a crash. The default `--backend null` runs fully offline
with deterministic heuristics: no files to serve.

## 3. Present report.html to the user — with the caveats

- Keep the line under the title: **Automated search — verify before citing**. Never drop it
  when summarizing, quoting, or converting the report. What you write about the report is
  **AI-generated**: verify every number in it against `survey.json`.
- Lead with the first finding of the search: show its figure, then its paragraph. The
  verdicts of the methods come after the findings, as on the page.
- State each family's caveat line ONCE, in a short "Inference notes" paragraph at the
  end of your summary — not inside every sentence about that family. The report
  already carries the caveats verbatim; your job is the findings.
- `credible` means a natural experiment that passed the validation battery of its family,
  and in which an outcome clearly moved. `design`
  means the natural experiment is there, but no measured outcome moved: say what jumps and
  where, and that no effect was seen.
- `inconclusive` means the design could NOT be tested properly (too few units, a slope that
  may be a cutoff, a running variable that may be a result of the treatment). Report it as
  "not testable here" with the reason; never as a null result and never as evidence for
  either side.
- Skipped families are reasoned decisions listed in the verdict table (heuristic or
  analyst reason, with any override, recorded) — present the reason, keep the row.
- NEVER call a `null` or `needs_input` family a negative finding: `null` means no usable
  design surfaced (small tables often miss large effects), and `needs_input` means a declared
  input is missing. A "—" in any field means the computation failed: report it as such and
  never substitute a number.
- A change at a date in a single series is a comparison of before and after. Say which other
  events fall on that date before you call it an effect.

## 4. Declared-input flags for non-LLM runs

With the default `--backend null` there is no analyst to propose config, so declare
inputs yourself to unlock the declared-input families:

```bash
uv run natex survey data.csv --seed 0 --out out/survey \
  --time year --unit firm_id \
  --cutoff n_employees=30 \
  --threshold n_employees=30 \
  --instrument distance_to_office
```

- `--time` / `--unit` name the panel columns (did and sc).
- `--cutoff COL=VALUE` (repeatable) names a cutoff or a date for the kink family and for
  the search.
- `--treatment` / `--outcome` name the policy and the outcomes instead of trying every
  candidate. Declared outcomes are measured and never used to find a design.
- `--instrument COL` (repeatable) declares candidate instruments for the iv screen.
- `--threshold COL=VALUE` (repeatable) declares a bunching threshold.

Budget knobs mirror discover: `--k`, `--q`,
`--max-configs` — anything cut by the budget is listed as `skipped_budget`,
never dropped.
