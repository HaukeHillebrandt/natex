# natex

Point natex at any table and it looks everywhere for causal evidence. You name no
treatment, no outcome and no cutoff. The report opens with the figure of the clearest
finding, followed by one short paragraph: what the data are, what changed, by how much, and
what has to be true for the change to be causal.

```bash
uv run natex sweep data/              # every table in a folder, or just data.csv
open out/sweep/report.html
```

| Question asked of every pair of columns | Design |
|---|---|
| Does a column jump or bend at some value of another one, for everybody, in one group only, or only among the rows below or above some value of a third column? | regression discontinuity, regression kink |
| Does it jump or bend at some date, or is it different only for a while (a strike, an outage)? | interrupted time series |
| Does one group leave the path of the others at some date, for good or for a while, or several units that nobody named? | difference-in-differences, subset scan |
| Does an outcome depend more, or less, on an amount from some date on (pay on the share of low wages)? | difference-in-differences with an amount in place of a group (exposure design) |
| Does an outcome move when units adopt or end a policy, each at its own date, or for a while? | difference-in-differences with staggered adoption |
| Does it move with every dollar or point by which units change an amount: a minimum wage, a tax, a price? | difference-in-differences with stayers, per unit of the treatment |
| Do rows pile up at a value, or start to arrive at a date, or come in a rush before a deadline? | bunching and arrival breaks |
| Does something happen at feasts whose date moves every year (Easter, Ramadan, Diwali, Chinese New Year)? | the same days of other years, without the feast |

Every p-value accounts for having tried every position, and the share of false alarms among
all reported breaks is held at 5%. Each break is then attacked: against a steep but smooth
curve, with other windows, at places where nothing should happen, in held-out halves of the
data, without any single group, and for rows that could choose their side. What does not
survive this is listed under "Did not hold up". That a column is filled in from some date on is
news about the table and stands in a section of its own. No test can prove the last step, so every
paragraph ends with the assumption that makes the finding causal. How it works and how often
it errs: [docs/method_cards/sweep.md](docs/method_cards/sweep.md).

`natex survey` adds to this search a verdict from seven method families for one table, among
them the methods natex started from (Herlands, McFowland, Wilson and Neill, KDD 2018;
Herlands, PhD thesis, CMU 2020; Jakubowski et al., JMLR 2023): the LoRD3 scan for places where
a treatment jumps, the SuDDDS scan for difference-in-differences, and DEE.

It is not a port. A mathematical audit of the source papers and their released code
([docs/math_audit_final.md](docs/math_audit_final.md)) found design-level errors, and natex
implements the corrected versions throughout (see
[Corrections vs the papers](#corrections-vs-the-papers)). Three rules hold everywhere: where
a treatment is named, the search for its cutoff never reads a declared outcome (in the sweep, the
column that located a break is never the evidence for what else changed there), every
stochastic step consumes one explicit `numpy.random.Generator`, and a failed computation
returns `NaN`, never `0.0`.

## What changed in v0.4.0

A review asked whether natex goes through any table and finds the causal evidence in it.
Version 0.3 did not ([the review](docs/status/pipeline-review.md),
[release notes](docs/release_notes/v0.4.0.md)).

- **It searches everything.** Version 0.3 looked for a jump of a clean 0/1 column. The new
  `natex sweep` also finds jumps and bends in any outcome, breaks in time series, groups that
  leave the others, piles of rows, and columns that stop being reported.
- **It charges for every question.** Judging the best of many tests as if it were the only
  one made 58% of small tables of coin flips "credible".
- **It shows the finding first**: a figure with a raincloud of the data behind it, then one
  short paragraph.
- **Every method was repaired.** Among other things, a larger effect no longer makes a design less
  credible, a textbook difference in differences is no longer always `null`, and column names no
  longer decide verdicts, nor does their order decide what is searched.

## Papers

Collection index (HTML and PDF): <https://haukehillebrandt.github.io/natex/>

**Methods paper: natex 0.3.0: Methods for Automated Natural-Experiment Discovery and
Calibrated Inference in Tabular Data**
([HTML](https://haukehillebrandt.github.io/natex/natex-methods/),
[PDF](papers/natex-methods/main.pdf), source in
[`papers/natex-methods/`](papers/natex-methods/)). The methods of record: estimands,
the inference behind every verdict, the audit corrections, the verdict vocabulary, the
six blind backtests, and the placebo rejection rates of the nominal kink test on eight AI
series.

**Flagship: Placebo-Calibrated Kink Tests of Four Claimed Trend Breaks in Epoch AI Data**
([HTML](https://haukehillebrandt.github.io/natex/paper/),
[PDF](https://haukehillebrandt.github.io/natex/main.pdf), source in [`paper/`](paper/),
numbers of record in [docs/case_studies/epoch-kinks.md](docs/case_studies/epoch-kinks.md)).
Rewritten in October 2026 under the 0.3.0 inference rule. The point estimates are the
July ones; two verdicts changed.

| Series | Cutoff | Verdict under placebo calibration |
|---|---|---|
| GPQA-Diamond logit score | o1-preview, Sept 2024 | dated bend: most extreme of 49 placebo dates, p 0.02 |
| METR 50% time horizon | o1-preview | era bend, not dated: p 0.28 |
| Epoch Capabilities Index | o1-preview | null: p 0.78 |
| China legal chip stock vs US hyperscalers | export controls, Oct 2023 | sign-robust but inconclusive: quarterly data hold only 7 placebo positions |

The sixteen companion notes and the capstone survey under [`papers/`](papers/) were
written in July 2026 on v0.2.0 with seven-placebo grids and nominal inference. They have
not been re-run. Read their "credible" verdicts against the flagship's table above: a
calendar-time result that rests on a seven-placebo grid has a calibrated floor of 0.125
and is not a 5% finding. Layout and build: [papers/README.md](papers/README.md). The
HTML is rendered by [LaTeXML](https://math.nist.gov/~BMiller/LaTeXML/) on every push that
touches `paper/**` or `papers/**`.

## Install

From GitHub:

```bash
uv add git+https://github.com/HaukeHillebrandt/natex
```

From source:

```bash
git clone https://github.com/HaukeHillebrandt/natex
cd natex
uv sync --extra dev
```

Python 3.11 or later. Core dependencies: numpy, scipy, pandas, scikit-learn, typer,
pydantic. The import name is `natex`; the distribution is `natex-discovery` (not on PyPI
yet). Optional extras, all of which degrade gracefully when missing:
`natex-discovery[files]` (Excel and Parquet files), `natex-discovery[plot]` (figures),
`natex-discovery[report]` (jinja2 paper templates),
`natex-discovery[paperbanana]` (methodology diagrams, own provider key),
`natex-discovery[ml]` (econml causal forest for DEE), `natex-discovery[gp]`
(GPyTorch backend), `natex-discovery[llm]` (Anthropic and Gemini guidance backends).

## Quickstart

### Search tables

```bash
uv run natex sweep pay.csv --rows employees \
  --about "Exam scores and later pay of 900 former students." \
  --at hired=2019-04-01="new pay scale" --ignore employee_id
```

Nothing after the file name is required. `--rows` and `--about` are used in the sentences, `--at`
names a cutoff or date you know in advance (tested as such, without the price of a search),
`--group "income < 20000"` looks only into these rows and compares them with the others,
`--assigned arm` names a column that was drawn by lot or set by an experimenter (its effect on
every other column is measured; no table shows that by itself), `--outcome` asks only about the
outcomes you care about, `--ignore` leaves out ids and columns computed from others, and
`--units state` reads a table with one column per state (one column per year, month, week or day
is understood without it). CSV, TSV and Stata files are read, .txt files with as many cells in one
line as in the next, and with `natex-discovery[files]` also Excel (.xlsx) and Parquet; dates,
"$1,200", Yes/No and lists in a cell are understood. `natex sweep data/` searches every table in a
folder, except what natex wrote there, and says which files it left out. One that cannot be used
is named in the report and stops nothing. `--ignore`, `--at` and `--assigned` count in the tables
that have the column, and a table without the column of `--outcome` or `--group` is left out. For
several tables with different settings, write a plan
([format](AGENTS.md#plan-files-for-natex-sweep)). What is found in one table is asked again in the
others that have the same columns; where it is missing in a table as large, it is weak.
`out/sweep/` holds `report.html` (one self-contained file), `report.md`, and per table the
figures, `findings.json` and `tests.csv` with every question that was asked and its answer.

```python
import numpy as np, pandas as pd
from natex import sweep
from natex.sweep.report import write_report

result = sweep(pd.read_csv("pay.csv"), rng=np.random.default_rng(0), rows="employees")
for f in result.findings:
    print(f.grade, f.headline, f.effect.estimate, f.effect.ci)
write_report(result, "out/")
```

### One-command survey

`natex survey` takes one table, runs the same search, and adds a verdict from each of seven
method families (rdd, did, kink, iv, sc, bunching, dee), including reasoned skips:

```bash
uv run natex survey mydata.csv --seed 0
uv run natex survey mydata.csv --seed 0 --context "Cigarette sales in 39 states, 1970-2000." \
  --cutoff score=215 --instrument rainfall --threshold income=85000 --out out/survey
open out/survey/report.html    # report.md is always written alongside
```

The report opens with the findings of the search, figure first, under the line "Automated
search — verify before citing". When only one of the families finds something, that opens
it. A table with one verdict and one reason per family follows, with figures, numbers and
caveats one click away. `credible` means a usable natural experiment and an outcome that
clearly moved; `design` a usable natural experiment in which no measured outcome clearly
moved; `null` tested, and nothing usable found; `inconclusive` could not be tested properly,
so it says nothing either way. Families that have to be told where to look (kink cutoffs,
instruments, bunching thresholds) say `needs_input`. Details:
[docs/method_cards/survey.md](docs/method_cards/survey.md) and the
[natex-survey skill](skills/natex-survey/SKILL.md).

### CLI

If you know the treatment and only want its cutoffs, use `natex discover`:

```bash
uv run natex discover data.csv --treatment T --outcome y --seed 0 --out out/
```

It looks along every number, every pair of up to ten of them, and all together, for places where the
treatment switches, and gives the same verdict as the survey. `--forcing score,age` limits
where it looks. `--design did` searches a panel for the group and the date at which a policy
starts (SuDDDS), and `--design lord3` runs the scan of the original paper, with one window
size `--k`. There every place that stands out is checked and measured by itself, and those that
pass are averaged; `--coarse` makes it fast on large tables.

`out/discover_report.md` lists every place found with its verdict, `discover_report.json`
the same with all numbers (treated share on both sides, checks, the effect on every outcome,
and per person treated), and `results.json` is what `natex paper` and `natex brief` read.

If you do not know the treatment column, run the analyst pass first
([method card](docs/method_cards/llm_analyst.md)):

```bash
uv run natex study data.csv --context "county-level school funding, 2004-2012" \
  --backend null --seed 0 --out out/
uv run natex discover --plan out/intake_report.json --seed 0 --out out/
```

`natex study` profiles the data, infers column roles, applies a declarative prep plan
(editable at `out/prep_plan.json`, passed back with `--prep-plan`) and ranks candidate
designs. `natex discover --plan` scans the ranked candidates first and then the full role
space from the profile, within budget. The report records every configuration as
`scanned`, `skipped_budget`, `failed` or `invalid`, the enumerated roles in `role_space`,
and the excluded columns with reasons. Plan mode also writes the results bundle that
`natex paper` and `natex brief` read.

`--backend null` is deterministic and offline. `--backend agent` writes each question as
a JSON file under `out/guidance/requests/` and waits for the answer file, so a coding agent
can serve as the analyst at no API cost. `--backend anthropic|gemini` use the APIs. Guidance
chooses and orders what is tested and comments on results; it never computes or changes a
statistic.

`natex datasets [--root PATH]` (default `NATEX_DATA`) lists the registered benchmark
datasets with found/missing status and fetch instructions.

### A 30-second seeded demo

```bash
mkdir -p /tmp/natex-demo
uv run python - <<'EOF'
import numpy as np
from natex.data.synthetic import make_synthetic

ds, _ = make_synthetic(n=500, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
ds.df.to_csv("/tmp/natex-demo/synth.csv", index=False)
EOF
uv run natex discover /tmp/natex-demo/synth.csv --treatment T --outcome y \
  --seed 0 --out /tmp/natex-demo/out
```

Output of a real run on v0.4.0 (paths shortened):

```console
scanned 3/3 configs (0 skipped by budget)
best: rdd treatment=T forcing=x1  llr=23.63  p=1.4e-10  corrected p=9.9e-10
credible: T jumps at x1 = 0.5 (1% just below, 70% just above); y is 1.6 higher just above (95% interval 0.77 to 3.1)
report: …/natex-demo/out/discover_report.json
results: …/natex-demo/out/results.json
```

The planted effect of the treatment is 2. The search finds the place where the treatment
starts. Only some rows there take it up, so the outcome rises by less than 2; per treated
row, `discover_report.json` says 2.2 (95% interval 1.3 to 3.2).

### Python API

```python
import numpy as np

from natex import Dataset, lord3_scan
from natex.estimate.local2sls import local_2sls
from natex.validate.randomization import randomization_test

ds = Dataset.from_csv("data.csv", treatment="T", outcome="y", forcing=["score", "age"])
rng = np.random.default_rng(0)
ds = ds.spread_ties(rng)                            # whole numbers, such as marks or years of age

res = lord3_scan(ds, k=50, rng=rng)                 # discovery: uses only (x, z, T)
rep = randomization_test(ds, res, Q=99, rng=rng,    # fitted-null Monte Carlo, +1-rank p
                         scan_kwargs={"k": 50})
print(rep.p_value)

top = res.discoveries[0]
side1 = top.members[top.group1]                     # global row indices, distance >= 0 side
side0 = top.members[~top.group1]                    # group1 is a mask over members
est = local_2sls(ds, top)                           # frozen-side 2SLS, HC1 errors
print(est.tau, est.ci, est.first_stage_t, est.weak_instrument)
```

Also available: `natex.validate.placebo.placebo_tests`,
`natex.validate.density.density_test`, `natex.validate.honest.honest_split`,
`natex.estimate.local2sls.wald_estimate`, and `natex.discover` with `profile=` for the
exhaustive role-space scan and per-outcome effects.

### Known-cutoff kink designs

For a policy with a known cutoff and a slope kink, use the RKD and DiK evaluator
([docs/method_cards/kink.md](docs/method_cards/kink.md)). A sharp design supplies the
policy-slope contrast; a fuzzy design supplies the observed policy variable. A bandwidth is
always required:

```bash
uv run natex kink data.csv --design rkd --outcome y --running score \
  --policy-kink -0.4 --cutoff 0 --bandwidth 1500 --out out/

uv run natex kink panel.csv --design dik --outcome y --running score \
  --treatment policy --time year --t0 2011 --bandwidth 1500 \
  --cluster person_id --out out/
```

For sharp DiK replace `--treatment policy` with `--policy-kink-change VALUE`; for a
treated-vs-control contrast at one date use `--group COL`. Kinks are right minus left;
DiK is post minus pre or group 1 minus group 0. `out/kink.json` carries cell slopes, HC1,
CR1 or HAC inference, first-stage strength and a Fieller set for fuzzy ratios.

```python
from natex import difference_in_kinks, regression_kink
from natex.kink import placebo_kinks, placebo_calibrated_p

rkd = regression_kink(y, running, policy_kink=-0.4, bandwidth=1500)
dik = difference_in_kinks(y, running, post=year >= 2011, treatment=policy,
                          bandwidth=1500, clusters=person_id)
grid = placebo_kinks(y, running, shifted_cutoffs, bandwidth=1500, true_cutoff=0)
print(rkd.tau, dik.tau, placebo_calibrated_p(rkd, grid), grid.min_attainable_p)
```

When the running variable is calendar time, the placebo-calibrated p is the inference of
record and needs at least 19 placebo positions; the survey applies this rule automatically.
A worked application is the [Epoch kinks case study](docs/case_studies/epoch-kinks.md).

### DEE, IV and synthetic control

Correct the plain comparison of treated and untreated rows by what happens at the cutoffs of the
treatment ([docs/method_cards/dee.md](docs/method_cards/dee.md)):

```bash
uv run natex debias data.csv --treatment T --outcome y --out out/
```

Belloni-style instrument search with an honest discovery/estimation split and
Anderson-Rubin inference ([docs/method_cards/iv_sc.md](docs/method_cards/iv_sc.md)):

```bash
uv run natex instruments data.csv --treatment T --outcome y \
  --pool z1,z2,z3,z4,z5 --controls x1,x2 --seed 0 --out out/
```

Synthetic-control donor selection with in-space placebo inference:

```bash
uv run natex donors smoking.csv --outcome cigsale --unit state --time year \
  --treated-unit California --t0 1989 --out out/
```

Python equivalents: `natex.dee_debias`, `natex.iv.pipeline.discover_instruments`,
`natex.iv.donors.select_donors` and `sc_placebo_test`.

## From discovery to paper

The reporting layer turns a finished run into a results bundle, figures and an AI-drafted
paper skeleton:

```bash
natex study data.csv --context "where the data came from" --out out
natex discover data.csv --plan out/intake_report.json --out out
natex paper --bundle out --format md     # or --format latex (compiles when tectonic is installed)
natex brief --bundle out                 # deep-research handoff (out/research-brief.md)
```

`natex paper --bundle` accepts a saved bundle directory, a `natex discover --out`
directory, or a single-scan `results.json`. `--format md` always works; `--format latex`
writes `paper/paper.tex` and compiles it when [tectonic](https://tectonic-typesetting.github.io)
is on `PATH`, leaving the `.tex` in place otherwise. Rendering needs the `report` extra,
figures the `plot` extra, and the optional method diagram the `paperbanana` extra:

```bash
uv add 'natex-discovery[report]'
uv add 'natex-discovery[plot]'
uv add 'natex-discovery[paperbanana]'
```

Python API:

```python
from natex import discover, lord3_scan
from natex.discover import best_dataset
from natex.report import ResultsBundle, render_paper, research_brief
from natex.report.figures import rdd_figures  # or did_figures

report = discover(ds, rng=rng)               # ds and rng as above
bundle = ResultsBundle.from_discover(report, "out/", dataset=ds, seed=0)
bundle.save()                                # out/results.json + figures/ + paper/
best = best_dataset(ds, report)              # the columns of the design that won
figs = rdd_figures(bundle, best, lord3_scan(best, k=50, rng=rng))  # PNG and PDF per figure
draft = render_paper(bundle, format="md")    # out/paper/paper.md
brief = research_brief(bundle, "out/")       # out/research-brief.md
```

`results.json` records the natex version, seed, parameters, full search coverage, the
guidance-log path and the figure manifest; every number in the draft comes from it.
Missing numbers render as "—", never as `nan`.

`natex brief` writes `research-brief.md`, a self-contained brief (data context, designs,
effects, validation status, numbered literature questions) to paste into a deep-research
agent. natex performs no research calls itself; what comes back is for you to vet.

natex does **not** integrate the Google Docs API. Render markdown and paste
`paper/paper.md` into a Google Doc, or upload it to Google Drive and open it with Google
Docs.

Every rendered draft opens with the banner "AI-generated draft — verify all claims before
circulation". Check every number against `results.json`, and apply the writing rules in the
[natex-write-paper skill](skills/natex-write-paper/SKILL.md): a calendar-time design is a
finding only if its placebo-calibrated p clears 5%, `inconclusive` verdicts are neither
findings nor nulls, caveats are stated once, and titles describe rather than sell.

## Agent skills

Five Claude Code skills ship in [skills/](skills/):

- [natex-sweep](skills/natex-sweep/SKILL.md): search any table or folder for causal evidence,
  try to refute every finding, and present what is left figure first.
- [discover-natural-experiments](skills/discover-natural-experiments/SKILL.md): find and
  validate natural experiments in a CSV, serving natex's file-based guidance protocol as the
  analyst.
- [natex-survey](skills/natex-survey/SKILL.md): run `natex survey` on a CSV, serve its
  applicability task as the analyst, and present the report.
- [natex-write-paper](skills/natex-write-paper/SKILL.md): render the draft, verify every
  number, and keep to the style contract.
- [natex-lit-review](skills/natex-lit-review/SKILL.md): generate the research brief, hand it
  to deep-research tooling, vet the citations.

Install into Claude Code by symlinking (or copying) the skill directories into
`~/.claude/skills`:

```bash
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skills/"*/ ~/.claude/skills/
```

[AGENTS.md](AGENTS.md) documents the same surface for other agents.

## Backtests on real data

Unit and synthetic tests run by default. Real-data backtests are marked `backtest`,
deselected by default, and need `NATEX_DATA` pointing at a local data directory:

```bash
export NATEX_DATA="/path/to/RDD/data"
uv run natex datasets
uv run pytest tests/backtests -m backtest -q
```

With all six archives in place the check prints one line per registered dataset (paths
shortened):

```console
$ uv run natex datasets
test_score_2012  found  rows=2767  ok=True  path=…/data/test_score_2012/RDD_Guide_Dataset_0.csv
academic_probation  found  rows=44362  ok=True  path=…/data/AcademicProbation_LSO_2010/data_orig.csv
ed_visits  found  rows=161  ok=True  path=…/data/ED_visits/P03_ED_Analysis_File.csv
inpatient_visits  found  rows=73  ok=True  path=…/data/Inpatient_visits/P10_Inpatient_CSV_File.csv
egger_koethenbuerger  found  rows=43175  ok=True  path=…/data/EggerKoethenbuerger_AEJ_Data (1).csv
prop99  found  rows=1209  ok=True  path=…/data/prop99/smoking_data.csv
```

For anything missing it prints the expected layout and fetch instructions; the registry in
`natex.data.registry` is the source of truth. The MDRC file is a public download; the
others are login-gated openICPSR archives. What each backtest asserts is tabulated under
[Project status](#project-status); outcomes and timings are in
[docs/status/phase-2.md](docs/status/phase-2.md).

## Benchmarks

Does it work on tables whose answer is known? Three scripts say how often:

| Script | Question | Result |
|---|---|---|
| `run_published.py` | 150 tables from textbooks, searched blind: are the effects from the literature among the findings? | 6 of 13 found, two of them graded strong; [table](benchmarks/README.md) |
| `run_review_cases.py` | 42 small tables on which version 0.3 failed: what does each version say? | [before and after](docs/status/pipeline-review.md) |
| `run_sweep_calibration.py` | 24 kinds of made-up tables: how many false alarms, how many planted breaks found? | [error rates](docs/method_cards/sweep.md) |

Older ones follow the KDD-2018 evaluation protocol for the LoRD3 scan (power against
discontinuity strength across polynomial orders, estimator convergence, Bernoulli against
Normal on binary treatment). The paper flips treatment labels in two real data sets;
`--label-noise` repeats the idea on synthetic tables:

```bash
uv run python benchmarks/run_nig_curve.py --kind real
uv run python benchmarks/run_nig_curve.py --kind both --label-noise
```

Outputs land in `benchmarks/out/` (gitignored); small seeded slices run in CI. Protocol
and expected shapes: [benchmarks/README.md](benchmarks/README.md).

## Corrections vs the papers

natex deviates from the published LoRD3 papers and their released code wherever the audit
found errors. [docs/math_audit_final.md](docs/math_audit_final.md) governs every conflict.

- **Randomization test stated as what it is**: a fitted-null parametric bootstrap with
  add-one Monte Carlo p-values. `natex discover` searches and measures on the same rows, as the
  paper does; `natex.validate.honest` splits them for whoever wants that.
- **Bernoulli null replicas** are drawn as `Bernoulli(p̂)`; the legacy thresholded-Gaussian
  draw has the wrong success probability.
- **Placebo tests** are local intercept-continuity contrasts with Holm correction, without the
  running variables. The paper tests every column, also the running variable, which differs
  between the sides by construction, so every valid design fails. With plain averages (Eq 5.13)
  46% of valid designs also fail on a column with a trend; with 2SLS they do not (4.5%).
- **Effect estimation** takes the frozen side of the cutoff as the instrument. The group
  instrument for numeric treatments (Eq 5.14) is inconsistent. The one for yes/no treatments
  (Eq 5.15) does not have this fault, but its effect is too large when the smooth background has
  swallowed part of the jump. natex uses neither. First-stage diagnostics are always on.
- **Variance estimation** uses each point's own neighbourhood residuals with a data-scaled
  floor; the legacy code indexed reverse neighbours with an absolute floor.
- **Sharp splits** are scored by boundary likelihood suprema instead of dropped.
- **Hyperplane ties**: signed distance at or above zero is group 1, the centre included.
- **Density falsification**: as in the paper, rows are counted across the boundary and can only
  speak against a design. New are the test itself, its interval and the answer "cannot tell".

Legacy scan outputs are not ground truth in parity tests.

## Project status

Version 0.4.0 (December 2026). Run of record: `uv run pytest -q` collects 6066
offline tests across Python 3.11 to 3.14 in CI, `uv run pytest -m backtest` collects 32
real-data backtests, and `uv run ruff check src tests` is clean.

| Phase | Scope |
|---|---|
| 1 | **Done**: corrected LoRD3 scan, validation battery, frozen-side 2SLS, profiler, CLI, first backtest |
| 2 | **Done**: remaining RDD backtests and synthetic benchmarks ([status](docs/status/phase-2.md)) |
| 3 | **Done**: SuDDDS difference-in-differences discovery and the Prop 99 backtest ([status](docs/status/phase-3.md)) |
| 4 | **Done**: DEE debiasing layer ([status](docs/status/phase-4.md)) |
| 5 | **Done**: instrument search, honest 2SLS, synthetic-control donors ([status](docs/status/phase-5.md)) |
| 6 | **Done**: analyst pass and guidance backends ([status](docs/status/phase-llm-analyst.md)) |
| 7 | **Done**: results bundle, figures, paper and brief rendering ([status](docs/status/phase-report-paper.md)) |
| 8 | **Done**: agent skills, AGENTS.md, v0.1.0 ([status](docs/status/phase-skills-docs.md)) |
| Kinks | **Done**: sharp and fuzzy RKD and DiK, HC1, CR1, HAC and Fieller inference, `natex kink` ([status](docs/status/phase-kinks.md)) |
| Survey | **Done**: `natex survey` over seven families with one report ([method card](docs/method_cards/survey.md)) |
| v0.3.0 | **Done**: exhaustive role-space scan, `inconclusive` verdicts, placebo-calibrated calendar-time kinks ([status](docs/status/phase-exhaustive-scan.md)) |
| v0.4.0 | **Done**: review of the whole pipeline, `natex sweep`, all seven families repaired, raincloud plots ([review](docs/status/pipeline-review.md)) |

What each real-data backtest recovers. natex is never told the cutoff, the treated unit or
the timing; details are in the linked status files.

| Dataset | Design | Result |
|---|---|---|
| `test_score_2012` (MDRC RDD practice set, 2,767 rows) | sharp RDD | pretest-215 cutoff recovered; the known effect of about 10 lies inside the 2SLS interval |
| `academic_probation` (Lindo, Sanders and Oreopoulos 2010; 44,362 rows) | fuzzy RDD | `dist_from_cut = 0` ranked first of four forcing candidates through the coarse-to-fine scan |
| `ed_visits` (Anderson, Dobkin and Gross 2012; 161 cells) | fuzzy RDD | insurance-loss cutoffs at ages 19 and 23 among the top clusters |
| `inpatient_visits` (ADG 2012 companion; 73 cells) | fuzzy RDD | age-23 cutoff recovered on 73 aggregated cells |
| `egger_koethenbuerger` (Egger and Koethenbuerger 2010; 43,175 rows) | multi-cutoff RDD | at least two statutory council-size thresholds on `log_pop` (four of five observed) |
| `prop99` (Abadie, Diamond and Hainmueller; 1,209 rows) | DiD and synthetic control | SuDDDS recovers (California, 1989); donors put weight 0.955 on the ADH five, ATT about -19.5 |

## Development

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -q -n auto --dist loadfile    # on all cores; excludes backtests by default
```

## License

MIT; see [LICENSE](LICENSE).
