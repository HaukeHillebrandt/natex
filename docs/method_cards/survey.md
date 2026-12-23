# Method card — one-command survey (`natex survey`)

**Modules:** `natex.survey.registry` / `natex.survey.applicability` / `natex.survey.runner` /
`natex.survey.figures`; report renderers in `natex.report.survey_html`.
**CLI:** `natex survey CSV [--context ...] [--backend ...] [--seed N] [--cutoff COL=VALUE ...]
[--instrument COL ...] [--threshold COL=VALUE ...] [--bunching-window COL=WIDTH ...]
[--time COL --unit COL] [--did-degree N] [--out DIR]`.
**Skill:** [skills/natex-survey](../../skills/natex-survey/SKILL.md).
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — the audit wins every
conflict. **Plan of record:** [docs/plans/phase-survey.md](../plans/phase-survey.md).

Fixed family order: `rdd, did, kink, iv, sc, bunching, dee`

## What it does

ONE command runs a dataset systematically against ALL seven natex method families and writes
one visual report with an applicability verdict per family — including reasoned skips. The
survey layer adds NO new inference code: every statistic comes from the existing per-family
modules (`natex.discover` for rdd and did; `regression_kink` + `sensitivity_grid`;
`discover_instruments`; `select_donors` + `sc_placebo_test`; `binned_poisson_jump`;
`lord3_scan` + `dee_debias`).

## Flow

```
CSV (or DataFrame)
   │
   ▼
profile + study-style understanding    natex.intake.analyst.study — column roles, prep plan,
   │                                   ranked candidates; NullBackend heuristics offline, or
   │                                   an agent/LLM guidance backend
   ▼
applicability                          registry predicates over the profile and declared
   │                                   inputs only; optional analyst override, every
   │                                   override recorded
   ▼
per-family pipelines                   FAMILY_ORDER: rdd → did → kink → iv → sc → bunching
   │                                   → dee; each family isolated — a failure is recorded
   │                                   and the survey continues
   ▼
figures                                presentation-only glue over natex.report.figures;
   │                                   needs the plot extra
   ▼
report                                 survey.json → report.md (always) + report.html
                                       (report extra; self-contained, base64 figures)
```

Determinism: `survey()` raises ValueError without an explicit `numpy.random.Generator`; the
first stochastic act is ONE upfront `rng.spawn(7)` in registry order, so a skipped family
never shifts another family's random stream. Same seed ⇒ same `survey.json` (the `created`
timestamp is the single nondeterministic field).

## Applicability verdicts

Heuristic verdicts come from declarative requirements registered per family
(`natex.survey.registry`): predicates over the intake profile, an optional declared
`DatasetSpec`, and user-declared inputs ONLY — never over dataset content. No predicate
accepts a DataFrame, and a recording-stub test proves the profile attributes they may touch.
All requirements met ⇒ `applicable`; every unmet requirement user-suppliable (kink cutoffs,
iv instruments, bunching thresholds) ⇒ `needs_input`; otherwise ⇒ `inapplicable`.

The optional `method_applicability` guidance task lets the analyst override heuristics BOTH
ways. Every override is recorded (`heuristic_said` vs `analyst_said` plus the analyst's
reason) — a report reader can always see who decided what. Hint hygiene: proposed cutoff,
instrument, and threshold columns must exist in the profile and be numeric; invalid hints
are dropped and recorded, and explicit user declarations always win. Analyst proposals feed
config (cutoffs, instruments, thresholds, treated unit, t0) — never statistics: the
statistics are bitwise identical with and without guidance.

**Which columns count as calendar time.** A column is time-like when it holds dates, when its
values are whole numbers between 1800 and 2100, or when its name contains a date or
calendar-unit word as a whole word (`release_date`, `days_since_o1`, `quarter_idx`; names split
at punctuation, spaces and capitals). A compound in one word counts when all its parts are
calendar words or their usual companions (`yearmon`, `startdate`, `monthindex`). `t` and
`time` count only as the full name or in the name of a clock (`time_index`, `event_time`,
`time_to_treatment`, `time_since_launch`). `monthly_income`, `candidate_votes`, `sentiment`,
`time_to_work` and `Training time (hours)` are not time. Names that the rule misses (`hour`,
`tick`) are declared with `--time COL`; a declared column is time-like everywhere: never a
forcing column or an outcome, gated on the placebo-calibrated p in the kink family, and a
panel time candidate.

## Status semantics

| status | meaning |
|---|---|
| `credible` | the family ran and its design-specific gate passed (see below) |
| `null` | the family ran, the design was testable, and no credible design surfaced — a real, reported outcome |
| `inconclusive` | the family ran but the design could not be validly tested: a refused placebo test (too few placebos), a configuration that could not be scanned, a mechanical rediscovery of a constructed time step, a did check that could not be computed, a degenerate kink/density fit or DEE ensemble, a bunching threshold without a declared window, a calendar-time kink with fewer than 19 placebo positions (floor above alpha), or declared instruments that contradict each other. Never a negative finding |
| `skipped` | the family did not run: heuristics said inapplicable, the analyst said skip, or a runtime gate held it back (dee without a credible rdd) |
| `needs_input` | requirements unmet that only the user can supply — declare them and re-run |
| `failed` | the family raised; the verbatim error is recorded and other families are unaffected |

Design-specific `credible` gates (ALPHA = 0.05 unless stated):

In the rdd and did gates, "scan p" is the corrected p of the best configuration
(`p_corrected`). Each of the m scanned configurations (`n_configs_scanned`) has its own p.
The smallest of them (`p_value`) is often below ALPHA in pure noise, so it is multiplied by
m (Bonferroni). The q = 99 null replicas are too few for that: with m above 5 the product
can never get down to ALPHA. So the best configuration alone is calibrated again with
m (q + 1) − 1 fresh replicas (`p_rerun`, `q_rerun`), unless its own p is already above
ALPHA. That is about as many replicas as the scan itself used, at most 9,999 (`q_rerun_max`
in the Python `budget`). Above 500 configurations even 9,999 cannot reach ALPHA, and the
verdict is `inconclusive`. The same holds for fewer than 19 replicas (`--q`): no p can then
reach ALPHA. The correction covers the configurations of one family, not the seven families
together.

- **rdd** — scan p ≤ ALPHA, placebo battery passed, density p > ALPHA. A failed placebo
  battery demotes with the audit-3 phrasing "descriptive only — placebo battery failed".
  A scan in which tied running values kept more than 10% of the neighborhoods from being
  cut is `inconclusive` whatever its p, and so is a small scan p when rows with the same
  running value share their treatment, because they are not separate cases (see `lord3.md`).
  When only a joint scan over several columns is significant, the `credible` reason says so:
  a smooth hump looks the same.
  A treatment that is a global deterministic step in a time column is a mechanical
  rediscovery of the design's own adoption boundary (issue #52) and is `inconclusive`
  whatever its scan p.
- **did** — scan p ≤ ALPHA plus the composition and anticipation checks passed. A check that
  was computed and failed gives `null`. A check that could not be computed gives
  `inconclusive` with the reason. A clean policy that starts on one date gets no further than
  that: no unit's treatment changes before the start, so there is no early change to test for.
  A search that returned the side that did not adopt is `inconclusive` too: its checks say
  nothing about the side that did. So is every file without a column that groups the units:
  the search then only sees the whole panel, before and after. Add such a column: a region, or
  a copy of the unit column under another name. That needs more than a few units that adopt: in
  a panel of 24 units and 16 years, 4 adopters were found and 3 were not. For a few, use the
  verdict of synthetic control. `inconclusive` is also the verdict on a policy that some
  units start on one date when no group stands out, for example one state of 30 and only the
  columns `area` and `gdp`: the reason counts these units. Groups are searched without a
  time trend when a yes/no policy starts on one date (`--did-degree` overrides this), and for
  every yes/no policy the columns with one value per date are left out. A before/after dummy
  that switches for everybody is `invalid`: no comparison group.
- **kink** — min Holm-adjusted kink p across the tested cutoffs ≤ ALPHA, where the
  per-cutoff p is the nominal HC1 p for a cross-sectional running variable and the
  **placebo-calibrated p** for a calendar-time (time-like) running variable: the same
  estimator at up to 49 shifted placebo cutoffs (distinct running values in the central
  80% of the support, a quarter-bandwidth away from the declared cutoff), add-one rank of
  the headline |z| among them. With N placebo positions the floor is 1/(N+1), so fewer
  than 19 positions cannot reach ALPHA and the cutoff is `inconclusive`. Two tested dates
  need 39 positions each and three need 59, which is more than the survey uses, so with
  three or more tested calendar dates the verdict is `inconclusive`: declare at most two.
  When the data start or end inside the bandwidth, the date must also stand out among
  equally short placebo windows, by |z| and by the size of the slope change
  (`placebo_p_by_z` and `placebo_p_by_size` beside `placebo_p_full_windows`). The largest p
  counts. If a rank among the short windows passes but not all three do, the verdict is
  `inconclusive`. Declared cutoffs that could not be tested are named with the reason and
  not counted. The nominal p,
  N, the floor (`min_attainable_p`) and the placebo rejection rate (empirical size of
  the nominal test at non-event dates) are reported beside the verdict.
- **iv** — instruments selected AND a strong first stage on BOTH halves of the honest
  split; a weak half demotes to `null` (audit 10). On the estimation half the instruments
  must also agree: the verdict is `inconclusive`, with the reason in words, when the
  over-identification (Hansen J) p is ≤ ALPHA or the Anderson–Rubin set is not a finite
  interval. By construction J calls about 5% of valid multi-instrument designs
  `inconclusive`; J cannot see a fault that all instruments share, and with one instrument
  there is no J at all. A selected instrument with one value per unit or per date (`--unit`
  and `--time`, or a recognized panel) in a file with several rows for each is
  `inconclusive` too: every row counts as a separate case, so 20 states over 30 years look
  like 600 (see `iv_sc.md`). A few units with two rows do not matter (`MAX_ROWS_PER_CASE`).
  The treatment is the first guess that is not a declared instrument; if none is left, the
  verdict is `needs_input`. It is so too when the first yes/no column is an instrument and
  more than one other column can be the treatment (a yes/no column, or a number beside the
  outcome). Treatment and outcome are guesses; the reason names both.
- **sc** — in-space +1-rank RMSPE-ratio placebo p ≤ SC_ALPHA = 0.10. The coarser gate is a
  granularity rationale, not a lower bar: the +1-rank p has granularity 1/(n_used+1), so
  with few usable placebo donors 0.05 is often unattainable by construction. Fewer than 5
  usable placebos is a refusal (p = NaN) and the verdict is `inconclusive`.
  When the policy column marks several units, the effect is that of their average, but the p
  is not: an average is quieter than one unit. Ranked among single donors it passed in a
  third of the policies without any effect (panels of 22 units; nearly always with 60 units).
  Each treated unit is therefore ranked on its own (`sc_rank_sum_p`, see `iv_sc.md`). That p
  is not coarse, so its gate is ALPHA. `p_value_of_the_average` keeps the old number.
  A treated unit without an outcome before or after the start is left out, and the reason
  says so: it has no rank, and in the average its own level would look like an effect.
  The policy column is the first yes/no column that some, but not all, units switch on after
  the first date; the reason names it. When an analyst gives only the treated unit or only
  the date, it has to fit: that unit has the policy, or it starts on that date. Without such
  a column the first yes/no column gives the other half.
- **bunching** — min Holm-adjusted binned-Poisson p at the declared thresholds ≤ ALPHA. The
  test uses only values within `--bunching-window COL=WIDTH` of the threshold (Python:
  `bunching_window=`, one number or a column → number mapping). The density model is
  log-linear on each side, so over the full range the ordinary curvature of a smooth density
  (incomes, test scores) reads as a jump; a threshold without a declared window is therefore
  not tested, and if none has one the verdict is `inconclusive`. Choose a width inside which
  the density is close to a straight line, and check that half and twice the width agree.
  Values that many rows share (employees, ages, marks) cannot fill the 20 bins evenly, which
  also reads as a jump: with more rows per value than half the square root of the rows per
  bin (and more than 2) the threshold is not tested.
  The reason states the direction: theta > 0 is excess mass just above the threshold (or
  missing mass just below), theta < 0 the reverse.
- **dee** — a documented status-semantics stretch: dee is a surface fit, not a hypothesis
  test. `credible` means the debiased CATE surface was fitted over a usable ensemble of
  discovered experiments; a degenerate ensemble is `inconclusive`, with the diagnostic reason.

## Coverage: the role space scanned by rdd and did

The search plan (null-backend heuristics or an LLM analyst) ORDERS the scan; it never
bounds it. The rdd and did families pass the intake profile into `natex.discover`, which
enumerates the full role space (`enumerate_role_configs`): every profiled binary
treatment candidate x every single non-time-like forcing column, plus the joint
all-forcing candidate per treatment, and every treatment x profiled `(unit, time)` panel
for did. The LoRD3 scan inside each configuration is itself exhaustive (every point's
k-neighborhood, every hyperplane through its center). Coverage is always recorded in the
family's `searched` block: `role_space` (the treatments, forcing columns and panels
enumerated), `excluded` (columns left out, each with its reason: time-like forcing
columns, row numbers, declared outcome columns, mechanical time-step treatments), and the usual
`n_scanned / n_skipped_budget / n_failed / n_invalid` counts. `--max-configs` bounds the
scan attempts and lists the remainder as `skipped_budget`.

A row number is a column that goes up by exactly 1 per row, in file order, from 0 or more. In
a file sorted by treatment it switches at one point, even for a coin flip, so the rdd family
uses it neither as a running variable nor as a covariate. A file with one row per rank, mark
or age looks the same. So when a treatment follows the order of the rows (it switches once, or
its correlation with the place in the file is above 0.5), rdd is `inconclusive` instead of
`null`, and its reason names the column in any case: test it with `natex discover --forcing`,
or let the search plan name it. A column without a name (`Unnamed: 0`, the index that pandas
saves) is not mentioned. A column with values below 0, such as the distance to a cutoff, is
never a row number.

A search-plan candidate's outcome is a guess, not a declaration: it stays in the forcing
space and is estimated as an outcome wherever it is not a role. Only prep-plan-declared
outcome roles are reserved from forcing (issue #7). Every scanned rdd boundary is
estimated against every candidate outcome (`summary.effects_by_outcome`; the scan never
reads any of them), and the family's `effects_by_outcome` diagnostic — rendered as its
own table in the report — gives, per outcome, the highest-LLR boundary that could
estimate it. The family's headline configuration is ranked by fitted-null scan p before
raw LLR: LLRs are not comparable across forcing dimensions. The verdict then uses its
corrected p (see the gates above); the `scan p` in the effects table is not corrected.

## Defaults that carry NO optimality claim

- **kink bandwidth** — the median absolute distance |running − cutoff| (about half the
  sample in-window), with a 0.5× / 1× / 2× sensitivity grid recorded per cutoff. A survey
  convenience; the dedicated `natex kink` command requires an explicit bandwidth for a
  reason.
- **dee query lattice** — 8 points per forcing dimension (the `natex debias` default is
  15): breadth over surface resolution for a survey pass. The lattice has 8^d points for d
  running variables and is capped at 1,000,000 points (d ≤ 6); see the grid-size gate below.
- **ALPHA = 0.05 and SC_ALPHA = 0.10** — conventional reporting gates for the verdict
  table, not tuned decision thresholds; the underlying p-values are always reported
  alongside.

## dee gates

dee carries three gates on top of the shared row/column requirements:

- **gp-extra applicability gate** — dee is `inapplicable` unless torch + gpytorch are
  installed (`pip install "natex-discovery[gp]"`). This is an environment predicate (still
  content-blind) marking an explicit opt-in to the heaviest family. The GP the survey run
  actually fits is the CORE numpy `HeteroskedasticGP` — the gp extra's GPyTorch backend
  exists only for scale and is not exercised by the survey.
- **runtime gate** — dee runs only after a `credible` rdd family result: it debiases a
  VALIDATED discovery, and without one it is `skipped` with the reason "no validated rdd
  discovery to debias". It debiases the validated treatment, named in the dee section with
  its outcome and running variables. When the reported configuration uses the guessed outcome
  as a running variable, a configuration of the same treatment that passed the same checks
  stands in (a caveat says so). The checks include its own corrected p, from as many fresh
  replicas as the winner had. Without such a configuration the verdict is `inconclusive`.
- **grid-size gate** — with seven or more running variables the query lattice would pass its
  cap; dee is then `skipped` with the size as the reason, and every other family keeps its
  result. `natex debias` with fewer `--forcing` columns or a lower `--grid` still works.

## Report anatomy

- **Header** — title with the dataset source; the banner "**AI-generated — verify before
  citing**"; dataset shape; time column and range; natex version, seed, and created
  timestamp; the free-text context when given.
- **Verdict table** — one row per family: name, status badge, one-sentence reason. Badges
  use the Okabe–Ito palette (✓ credible, ○ null, – skipped, ⚠ needs input, ✗ failed).
- **Per-family sections** — the registry's plain-language description verbatim; the verdict
  and reason; the applicability line (heuristic status and whether the family ran); any
  recorded analyst override; a key-numbers table; embedded figures (base64 in the HTML,
  relative paths in the markdown) or the recorded no-figure reason; diagnostics; the
  verbatim error for failed families; and the family's honest-inference caveat lines.
- Missing or non-finite numbers render as the em dash "—" at every depth — a literal
  missing-value token never reaches a rendered page.

## Extras degradation matrix

The survey degrades gracefully: `survey.json`, per-family `families/<name>.json`, and
`report.md` are ALWAYS written on a core-only install, and a degraded artifact is a
recorded outcome, never a crash (`natex survey` exits 0 whenever `survey.json` was
written).

| extras installed | figures | report.html | report.md + survey.json |
|---|---|---|---|
| core only | per-family reason: `no figure: matplotlib not installed (pip install "natex-discovery[plot]")` | absent; install note recorded under coverage notes and echoed by the CLI | always |
| `plot` | rendered (PNG + PDF under `figures/`) | absent; install note recorded and echoed | always |
| `report` | per-family no-figure reason as above | rendered; figure slots show the no-figure reason | always |
| `plot` + `report` | rendered | rendered, self-contained with base64-embedded PNGs | always |

The `gp` extra gates dee applicability (above); the `llm` extra enables the
anthropic/gemini guidance backends (`--backend agent` and the default `--backend null` work
without it).

## Audit corrections that bind the survey

Verbatim from the phase plan (audit numbers refer to `docs/math_audit_final.md`):

| Audit item | Obligation here |
|---|---|
| 1 (+1-rank fitted-null MC, never exact) | every scan p in the report carries the caveat "fitted-null Monte Carlo p-value, not exact"; wording in registry caveat lines |
| 3 (placebo redefinition) | rdd family verdict `null` when placebo fails uses the "descriptive only — placebo battery failed" phrasing |
| 5 (two-sided studentized τ̂ / SC ratio test) | sc key numbers report the +1-rank RMSPE-ratio p verbatim from `sc_placebo_test`; never recomputed |
| 6 (density test valid only for frozen geometry) | density caveat kept for rdd; bunching at DECLARED thresholds states "declared threshold — not searched, so no selection correction is needed; binned-Poisson approximation" |
| 10 (first-stage relevance not implied) | iv family surfaces `weak` flags from both halves; weak ⇒ verdict `null` with reason |
| 18 (calendar-time McCrary information-free; composition/anticipation instead) | bunching on a time-like column attaches the audit-18 caveat; kink on a time-like running variable attaches the calendar-time RKD caveat (docs/method_cards/kink.md, e077462) |
| 19 (dose normalization; model matching) | did effects rows show `dose`; no new estimand math |
| NaN policy (item 8 / spec 5.8) | failed families: `status="failed"`, key_numbers absent — never fabricated zeros |

## Isolation and failure policy

Each family runs inside a documented isolation boundary: an exception is caught and
recorded (`status="failed"`, verbatim error, traceback in the family's JSON) and the survey
moves on — KeyboardInterrupt and SystemExit still propagate. Figure rendering has its own
narrower isolation (a named exception list): a rendering failure records `figure rendering
failed: ...` and never changes a family's statistical verdict. Discovery never reads the
outcome column (delegated to the reused modules), and failed statistics propagate as
missing values — never fabricated zeros.
