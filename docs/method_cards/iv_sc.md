# Method card — IV/SC discovery (instrument search + synthetic-control donor selection)

**Sources:** Belloni, Chen, Chernozhukov & Hansen (2012, Econometrica) for Lasso instrument
selection ("BCCH"); Abadie, Diamond & Hainmueller (2010, JASA) for synthetic-control donor
selection and in-space placebo inference ("ADH"). The Chen et al. (2026) Springer-roadmap chapter
that motivates this phase is **conceptual only** (its own notes warn it "cannot adjudicate
implementation details") — see [Out of scope](#out-of-scope-springer-roadmap-and-deviations).
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — the audit wins every
conflict. **Modules:** `natex.iv.*` (assignment, search, pipeline, study, donors),
`natex.estimate.iv2sls`, `natex.estimate.simplex` (shared with `did/controls`),
`natex.survey.families.iv`, `natex.survey.families.sc`, `natex.data.synthetic_iv`,
`natex.data.synthetic_sc`. **Benchmark:** `benchmarks/run_iv_selection.py` (CI-small slices in
`tests/test_iv_benchmarks_small.py`). **Backtest:** `tests/backtests/test_prop99_donors.py` (run
of record in [docs/status/phase-5.md](../status/phase-5.md)).

## What it does

An instrument pushes people into a treatment and touches the outcome in no other way: a lottery
for places in a program. If the lottery moves enrolment, and winners later earn more, the program
is the only explanation left.

1. **Who drew it** (`iv.assignment.find_assignment`): reads off the table which rows share one
   draw of the instrument, because rows that share a draw are one observation.
2. **Instrument search** (`iv.search.select_instruments`): Belloni-style iterated plug-in
   Lasso first-stage selection over a candidate instrument pool, post-Lasso OLS first stage,
   first-stage F / partial R² / `weak` flag. Selection reads only `(T, pool, controls)` —
   the signature cannot even receive an outcome (the phase's discovery-honesty analog).
   **2SLS** (`estimate.iv2sls.iv_2sls`): the effect, Hansen J, and the Anderson–Rubin set, for
   independent rows or for groups of rows (`cluster=`); also wired additively into
   `estimate.local2sls.local_2sls` (`ar_ci`/`ar_kind` on `EffectEstimate`) at discovered RD
   cutoffs.
3. **Pipeline** (`iv.pipeline.discover_instruments`) for one treatment and one outcome: picks
   among several instruments on one half of the draws, estimates on the other; takes a single
   instrument as it is and uses all rows. **Study** (`iv.study.study_instruments`) for the survey:
   every treatment and every outcome in the table, plus every other column as a check.
4. **Synthetic control for one named unit and date** (`iv.donors.select_donors`,
   `sc_placebo_test`): unit×time outcome matrix, per-donor pre-trend scores, top-k pool, simplex
   weights, counterfactual + post-period ATT, and ADH in-space RMSPE-ratio placebo inference with
   +1-rank p-values.
5. **Synthetic controls for every policy and outcome of a table**
   (`iv.donors.SyntheticControls`, the survey family `sc`): any number of treated units, each with
   its own date and its own mix.

CLI: `natex instruments` (3), `natex donors` (4), and the `iv` (3) and `sc` (5) families of
`natex survey`.

## Who drew the instrument

Fifty states with one policy value each are fifty draws, however many people live in them, and
each draw comes with everything else that is special about the state. Counting the people instead
called a pure-noise instrument credible in up to 0.50 of simulated tables (20 states with 250
people), with a "treatment effect" five times the true one. `find_assignment` takes the reading
with the fewest groups among

* a column within which the instrument never varies (county or state: the coarser one);
* a column within which it only varies over time — a policy by state and year is grouped by state;
* repeated exact values: 25 rainfall figures in a table of 5,000 people are 25 draws, also when no
  column names the county;
* a figure that each group has one of. A law by state is grouped by the states' crime rates if
  nothing names the states. Two states may share a rate: where most rates go with one value of the
  law, one that goes with two is taken for two states. (Rates leave gaps; hours and points, which
  are counted person by person, fill their range and need a perfect match.) Before, a table whose
  outcome was such a rate counted its 4,000 rows and was credible without an effect 85% of the time;
* the panel unit, always.

An instrument with one value per date (a world price, a national law) is drawn by date, for however
many people and countries the table lists. The dates that several rows share decide whether it is
one: that nobody else has my birthday does not make it the date of my draw. Dates that repeat their
neighbours do not count in full either: when each correlates with the next by `r`, `T` dates count
as `T (1 − r) / (1 + r)` stretches. A law in force from some year on is then one event, and a price
that creeps up is few; both used to be called credible in 92 to 100% of tables in which treatment
and outcome merely had a trend.

A column that only says the instrument over again ("offered" and "control" for 1 and 0; the
counselor that winners got, with "none" for everybody else) does not count as a group, nor does a
declared treatment or outcome with fewer than ten values (the dose that belongs to an arm), or a
column with the same name but for a word like id or label (arm and arm_id). Where a label and a
group cannot be told apart — three schools with three programmes, or three arms with another
name — the groups count. That costs precision or an answer, never honesty, and the reason says what
settles it: leaving the other name out of the table, or declaring the whole arm (`arm`) instead of
one of its values (`arm_call`).

With fewer than 10 draws, or fewer than 3 that differ from the most common value, the instrument
is refused: nothing tells it apart from whatever else sets the groups apart.

**Several instruments** share one analysis when one grouping keeps the draws of all of them whole:
counties hold the draws of rain by county and of a lottery by person. Rain by county and a price by
year cut across each other; then the reading that suits most of them is kept, and the reason says
which instrument has to be declared on its own.

**Within the same date.** Years differ in more than the weather. Where the table has a clock and the
instrument varies between rows of the same date, only those are compared (each date has its own
mean). Rain that is partly the same everywhere, in a table with national ups and downs, was credible
in 5 to 18% of tables without an effect, and its interval contained the truth in 75 to 78%.

**Neighbours.** Counties of one region share the rain of a year, and often its unrest. From ten
dates on, rows of the same date may therefore move together as well as rows of the same draw: an
effect also has to be clear with the covariance by county plus by year minus by county and year
(Cameron, Gelbach and Miller 2011), and the fewer of the two are counted. With sixty counties in
ten regions that share most of both, 32% of tables without an effect were credible, and the
interval covered the truth in 0.68 (now 2% and 0.98). Where counties share nothing, the interval
is 10% wider, and an effect that was found in 78% of tables is found in 72%. States differ in rain
only if they do so year after year; before, a column for the state made all of these tables
inconclusive. With fewer than ten dates this is not possible (4 to 8 years: 18 to 30% false alarms
if neighbours share most of their rain); the caveats of the result say so. With one row per county
nothing shows what neighbours share.

**Gaps.** A column can name the draws when half of the rows report it, whatever the value of the
instrument (a counselor whom only winners have names nothing). Of two names for the same groups the
one with fewer gaps counts. Rows that do not say their state, or their year where years are compared
within, are left out, and the reason gives their share. Before, rows without a year were compared
with each other across all years: with a quarter of the years missing, rain that is partly national
was credible without an effect in 10 of 20 tables (now 1), and its interval covered the truth in
0.50 (now 0.95). With 15 to 30% of the states missing every row counted as a draw, and the interval
of a law by state covered the truth in 0.45 (now 0.94 to 0.95).

Leaving rows out must not favour one side. When who names the state goes with the law (a correlation
of 0.1 or more, about 70 against 80%), the result is inconclusive: where the poor withheld it only
without a law, 16 of 16 tables without an effect were credible (now 0 of 24). And a date is no basis
for comparison when the instrument decides who has one: only the enrolled have a year of enrolment,
and compared within it they had nobody to be compared with. All rows are then used, and the reason
says why.

The instrument can have gaps too. A lottery number that was written down when people enrolled is on
record for all who did and for few of the others; the losers among them are those who got in without
luck. With one in ten of the others on record, 18 of 24 tables without an effect were credible (now
none). The result is inconclusive when the shares on record differ by half or more, and the reason
says what to do if the instrument was drawn only for some, as judges are for those who go to court:
search a table with only them. It is also inconclusive when one instrument decides who reports
another one. Other gaps only cost rows.

**Categories become columns** (`iv.assignment.encode`). A category with fewer than 10 levels (the
arm of a trial) becomes one yes/no column per level. One with more levels (the judge who got the
case) becomes one number, the mean of the treatment among the *other* rows of that category, and
the category itself is the group. Leaving out the row itself keeps its own reasons for treatment
out of the instrument. Whole numbers are read the same way when the number does not move the
treatment but the groups it names do (judge 17). In 200 tables with 25, 60 or 100 judges who do not
differ, none passed the first stage; with judges who differ, the 95% interval covered the truth in
0.94 to 0.98 of tables.

**Inference by group** (`iv2sls.grouped_fit`). First stage and reduced form are one joint
regression whose covariance is the jackknife over groups (over rows, where every row is a draw of
its own, so that some rows may scatter more than others); tests use the F distribution with
*effective* groups − 1 degrees of freedom, where a group counts by its share of the instrument's
variation (fifty states of which two have the policy count as about two). The usual cluster formula
called noise "significant at 5%" in up to 24% of simulated tables with 10 to 50 groups; this one
stays below 7%. From 2,000 groups on the usual formula takes over, being as good and faster. A test
also has to pass with the textbook covariance of independent rows with equal spread. When 3% win a
lottery and 2% have a rare illness, often no winner is ill; the winners then have no spread of
their own, and the difference looked certain in 16 to 41% of tables without any effect. The F of the
first stage stays the robust one by convention, but a first stage also needs p ≤ .01 with both.

## What the survey concludes

Treatments are the declared one, or else every yes/no and measured column; outcomes likewise. Up to
three declared instruments are used as they are, with all rows; the arms of one trial count as one,
also when they are spread over yes/no columns. Among more, the useful ones are picked in one half of
the draws and tested in the other, which costs half of the evidence and needs at least 20 draws. For
each pair whose treatment the instruments clearly move (F ≥ 10, and p ≤ .01 after
Benjamini–Hochberg over all columns that were tried as the treatment):

| verdict | when |
|---------|------|
| `credible` | the Anderson–Rubin test finds an effect at 5% after Benjamini–Hochberg over all pairs, and no check speaks against it |
| `design` | the checks pass, but no outcome clearly moved; the interval says which effects remain possible |
| `null` | a check speaks against the instruments: they contradict each other (Hansen J ≤ .05 after Benjamini–Hochberg over all pairs, or an empty Anderson–Rubin set), or a yes/no treatment would have to move the outcome by more than its whole range |
| `inconclusive` | the instruments move no treatment clearly; too few draws; no outcome in the table; the instruments also move another column; or every compatible effect is larger than all the variation of the outcome |

*Many outcomes.* The verdict quotes the most striking of `m` pairs. Its interval therefore has the
level 1 − 0.05 · max(R, 1) / m, where R pairs pass the corrected test (Benjamini and Yekutieli
2005). It leaves out "no effect" exactly where the corrected p-value is at most .05. With the plain
95% interval, the closest of twelve outcomes without an effect seemed to move in 43% of tables.
Whether several instruments agree is asked for every pair as well: uncorrected, two good ones
"contradicted each other" about one of twelve outcomes in 40% of tables (now 2%).

*Instruments that disagree* do not support one effect, and the verdict is `null`. That does not
prove that one of them reaches the outcome without the treatment. In a sound trial in which a letter
moves the old and a call the young, for whom a course does 0.5 and 1.5, the two contradicted each
other in 13 of 20 tables with 1,500 rows and in all with 6,000; the reason names both explanations.

*Whose effect.* The estimate is the average effect for those whose treatment changes with the
instrument (the local average treatment effect). A lottery says nothing about people who would have
attended without winning, or not even then; a caveat says so with every estimate.

*Unusually large effects* are a question, not a refutation. A second way from the instrument to the
outcome produces them, but so does a treatment that goes to the worst cases, or a price that strong
demand has raised: a true demand elasticity of −2.5 was refuted in 96% of tables.

*The other columns.* Every column of the table is tested against the instrument along a straight
line and value by value (the best odds may go to the youngest and the oldest, or differ from
village to village), and so is whether a column is reported at all; the tests of a pair are
corrected together (Benjamini–Hochberg). A lottery that is related to the parents' education was
not drawn blindly. The verdict names the column and adds the estimate among rows that share its
value. If the column is a consequence of the treatment, declaring it as an outcome resolves it.
Columns that restate the treatment or the outcome (other units, a logarithm, passed for a score)
are nothing else that moved. A column that is known for too few rows is named as unchecked. One
that follows from a handful of arms in every row cannot be tested either and is named too: it may
be the arm in other words, or a second law that came into force in the same states. If one arm of
several is declared, the others move against it, and the reason asks for all of them.

*A second treatment.* What nobody has together with the treatment cannot be its consequence. An
offer that raises training and also counselling, of which people take only one, has a second way
to the outcome, and the effect of training alone came out twice as large as it was. The verdict is
then `inconclusive`, even if counselling was declared as an outcome. If counselling falls where
training rises, the offer moves people from one to the other; the verdict stands and names the
alternative.

*Undeclared roles.* Without a declared treatment, a yes/no column counts as the treatment of a
measured one, and between two of a kind the treatment is the one that moves more. If the outcome
moves more than the treatment, the verdict asks for the treatment instead of guessing. Without
declared outcomes exactly one other column may move; with two, the verdict asks which of them were
measured after the treatment. The order of the columns never matters. Of many columns one moves
with any lottery by chance: in tables with 20, 50, 100 and 300 columns that have nothing to do
with it, one reached F = 10 in 2, 7, 16 and 39% of the tables, and was then called the way in
which the lottery raised the outcome. Corrected for all columns that were tried it is 1%
everywhere. A treatment that is declared is the only one that is tried, and needs no correction.

*What no table can show* is that the treatment is the only way from the instrument to the outcome.
Every verdict about an effect says so, and a credible one states the direct effect that would be
enough to explain the result away: the lower end of the 95% interval of the instrument's effect on
the outcome (`direct_effect_to_explain`, and `direct_effect_to_explain_sd` in standard deviations).
It is quoted for a yes instead of a no, for the arm with the most of the treatment instead of the
arm with the least, or for one standard deviation more of a measured instrument.

**Measured rates** (150 to 400 tables each, 800 to 5,000 rows; "before" is the family before its
repair, which called every instrument with a clear first stage credible; the interval is the one the
verdict quotes):

| table | credible before | credible | design | null or inconclusive | interval holds |
|-------|----------------:|---------:|-------:|---------------------:|---------------:|
| *no effect; share called credible should stay near 0.05* | | | | | |
| valid instrument | 1.00 | 0.07 | 0.88 | 0.05 | 0.93 |
| … nothing declared but the instrument | | 0.06 | 0.94 | 0.00 | 0.94 |
| … the closest of twelve outcomes | | 0.03 | 0.97 | 0.00 | 0.97 |
| 30 judges who differ | | 0.01 | 0.99 | 0.00 | 0.99 |
| rain by county, 60 × 50 | | 0.03 | 0.97 | 0.00 | 0.97 |
| rain that is partly the same everywhere, 50 counties × 20 years | | 0.04 | 0.96 | 0.00 | 0.96 |
| laws of 40 states in different years, 20 years | | 0.04 | 0.91 | 0.05 | 0.96 |
| *no instrument at all, no effect* | | | | | |
| noise by state, 20 × 250 | 0.50 | 0.01 | 0.00 | 0.99 | |
| judges who do not differ | | 0.00 | 0.00 | 1.00 | |
| a law from some year on, a price that creeps up, yearly noise; 40 countries × 30 years | | 0.00 | 0.00 | 1.00 | |
| *an instrument with a second way to the outcome, no effect* | | | | | |
| shares the confounder, which is on record | 1.00 | 0.00 | 0.00 | 1.00 | |
| shares the confounder, nothing but the instrument declared | 1.00 | 0.00 | 0.00 | 1.00 | |
| lottery with unequal odds by group | 1.00 | 0.00 | 0.00 | 1.00 | |
| lottery beside an invalid distance | 1.00 | 0.00 | 0.00 | 1.00 | |
| two instruments, one with a direct effect of 0.1 / 0.2 / 0.4 sd | 1.00 | 0.14 / 0 / 0 | 0.10 / 0 / 0 | 0.76 / 1 / 1 | |
| **shares the confounder, treatment and outcome declared, no other column** | 1.00 | **0.95** | 0.00 | 0.05 | 0.00 |
| *with an effect* | | | | | |
| valid instrument, effect of half a standard deviation | 1.00 | 0.89 | 0.06 | 0.05 | 0.93 |
| 30 judges who differ | | 0.87 | 0.13 | 0.00 | 0.99 |
| rain by county, 60 × 50 | | 0.39 | 0.61 | 0.00 | 0.97 |
| rain that is partly the same everywhere | | 1.00 | 0.00 | 0.00 | 0.96 |
| laws of 40 states in different years | | 0.76 | 0.19 | 0.05 | 0.96 |

The row in bold is the limit of the method: with one instrument and no other column there is nothing
to check, and the verdict rests on the word of whoever declared the instrument.

## Instrument selection — pinned BCCH plug-in formulas

With `d` = treatment and the pool `Z` both residualized on `[1, controls]` by OLS
(Frisch–Waugh), the weighted Lasso solves

```
min_pi (1/n) ||d − Z pi||²  +  (lam/n) Σ_j psi_j |pi_j|
```

* **Penalty (pinned):** `lam = 2 c √n Φ⁻¹(1 − gamma/(2p))` with `c = 1.1` and
  `gamma = 0.1 / log(max(n, p))` (documented natex choice of BCCH's admissible range;
  `p` is the pool size *after* the zero-variance drop below, and `n` the finite-row count).
* **Loadings (pinned):** heteroskedasticity-robust `psi_j = sqrt((1/n) Σ_i z_ij² eps_i²)`; for
  rows that share a draw, `sqrt((1/n) Σ_g (Σ_{i∈g} z_ij eps_i)²)`, which lets a useless county-level
  instrument through in 0 instead of 11% of tables.
* **Iteration (pinned):** `eps⁰` = residual of `d` on the 5 pool columns most correlated
  with it (BCCH-style init; plain partialled `d` when p < 5); after each Lasso fit `eps` is
  refreshed from the **post-Lasso** residual on the current support; stop when the support
  repeats or after `max_iter = 15`. If a perfect post-Lasso fit drives any loading to 0 the
  last valid fit is kept (`extras["loading_degenerate"]`).
* **Exact sklearn mapping (pinned):** with `u_j = z_j / psi_j` and `b_j = psi_j pi_j` the
  objective equals `2 [(1/2n)||d − U b||² + (lam/2n)||b||₁]`, i.e.
  `sklearn.linear_model.Lasso(alpha = lam/(2n), fit_intercept=False)` on the partialled
  (hence centered) data; recover `pi_j = b_j / psi_j`. Verified against an analytic
  soft-threshold pin in `tests/test_iv_search.py`.
* **Zero-variance columns** (including columns exactly collinear with the controls) get
  `psi = ∞` semantics: structural up-front exclusion with a diagnostic, never a
  divide-by-zero. The threshold is **scale-relative** — `col_ss ≤ raw_ss (n·eps_machine)²`
  (audit item 24: no absolute floors; partialling a constant leaves an ~1e-32 relative
  remnant).
* **`lam="cv"` caveat (documented):** `LassoCV` (rng-seeded 5-fold shuffling) chooses only
  the lambda — the iterated-loading fit is then identical to an explicit float — but a CV
  lambda **voids the plug-in sparsity guarantee**; the plug-in is the default. "plugin" and
  float lambdas are RNG-free and bitwise deterministic.

**Post-Lasso rationale.** The Lasso point estimate is shrinkage-biased; BCCH's IV estimator
refits **OLS on the selected support** (post-Lasso) and uses those instruments in 2SLS. natex
reports both (`pi_lasso`, `pi_post`) and computes all first-stage diagnostics from the
post-Lasso selected block. An **empty selection is reported honestly** — `selected = []`,
`first_stage_F = NaN`, `partial_r2 = NaN`, `weak = True` — never a fabricated 0.0. On the
BCCH DGP at μ² = 8 the plug-in penalty *refuses* selection in 17/20 seeds: refusal is the
designed behavior in a weak first stage, not a failure.

## First-stage strength — the F < 10 heuristic (audit item 10)

Selection (or a significant scan LLR) never implies relevance: the robust Wald F of the selected
block in `T ~ [1, controls, instruments]` and the instruments' partial R² after
controls are **always computed**, and `weak = F < 10 or F = NaN`. The 10 is documented as the
**Staiger–Stock rule-of-thumb convention, not a Stock–Yogo critical value** (those are
homoskedastic, k-dependent, and calibrated to 2SLS bias/size targets) and not the
Montiel Olea–Pflueger effective F (out of scope, below). The honest pipeline re-checks F on
the estimation half — discovery-half selection never implies estimation-half relevance. Weak
does not gate estimation; it gates *trust*, and the AR set is the weak-robust answer. With few
groups the F is corrected for its estimated covariance, and the survey also asks for p ≤ .01.

## 2SLS (audit item 4)

2SLS is the **only** estimator family — the papers' printed group-instrument form
(Eq 5.14, `W = T − μ`) is inconsistent and is never implemented. `iv_2sls` is 2SLS with intercept +
controls in both stages. Its standard error, F, J and Anderson–Rubin set all come from the one
covariance of `grouped_fit`: the jackknife over groups, or over rows without groups, and from 2,000
on the usual cluster formula, which for rows is HC1. Rows with a gap are left out and counted in
`extras["n_dropped"]`. Every degenerate path returns **NaN, never 0.0**, with
`extras["reason"]`.

**Units and redundant controls.** Which columns say something of their own is judged in standard
deviations of each column, and the controls enter as orthonormal columns that span the same space
(`control_basis`). So it does not matter whether a control counts persons or millions, and controls
that follow from others (a yes/no column for *every* region, a total next to its parts) are left out
and counted in `extras["redundant_controls"]`. Before, a control in persons gave an effect of 0.000
with a standard error of 0.000 and "weak: False", and redundant controls gave no effect at all.
Instruments that say the same after the controls count once (`rank_deficient`, `k_effective`).

## Hansen J — scope statement (audit item 3 lineage)

**Exclusion is untestable.** The Hansen J statistic (df = k − 1 with one endogenous
regressor) tests **only the overidentifying restrictions, given at least one valid
instrument**: it can detect mutually inconsistent instruments, and it can never certify
exclusion itself — a full set of instruments sharing the same violation passes J. natex never
claims more. When the model is just-identified (k = 1), `j_stat`/`j_p` are `None` — never a
fabricated 1.0 — and `j_df = 0`. J is the smallest Wald statistic that any effect can reach,
compared with F(k − 1, effective groups − k + 1). Read off at the 2SLS effect instead, which is not
where the statistic is smallest, it called two valid instruments contradictory in 38% of 400 tables
in which one group scatters five times as much as the others (now 4%).

## Anderson–Rubin / Fieller confidence sets (audit §3 adopted)

An effect tau belongs to the set unless the joint Wald test of `grouped_fit` finds that the
instruments move `y − tau T`. The set is read off a grid over the whole line and refined at its ends
(coverage 0.94 to 0.98 with 12 to 3,000 groups). `ar_p` is the test of no effect. Rows may scatter
differently: with an offer to a fifth of the rows, whose outcomes scatter three times as much, the
set holds the true effect in 92 to 95% of tables (400 each with 200, 1,000 and 3,000 rows). The
textbook form below takes the noise for equal and held it in 74 to 78%, and at a cutoff with a fifth
of the rows above it (`local_2sls`) in 70 to 75%. Both used it before for rows without groups.

**With equal noise there is a closed form** (`ar_confidence_set`), against which the tests compare.
With intercept + controls partialled out of `(y, T, Z)` and `P` the projection onto the
partialled instruments, the level-α set is

```
{tau : r' A r ≤ 0},   r = y~ − tau T~,   A = P − c_k (I − P),
c_k = k F_crit(k, n − q − k; 1 − alpha) / (n − q − k)
```

a **quadratic in tau** `a·tau² + b·tau + c ≤ 0` with `a = T~'A T~`, `b = −2 y~'A T~`,
`c = y~'A y~`, each moment expanded as `(1 + c_k) m'Pm − c_k m'm` (closed form, no grid).
`k = 1` is exactly the Fieller construction.

**The four set kinds, reported as found — never coerced to a finite interval:**

| kind | quadratic geometry | meaning |
|------|--------------------|---------|
| `interval` | a > 0, disc > 0 | bounded CI `[r1, r2]` |
| `disjoint` | a < 0, disc > 0 | two rays `(−∞, r1] ∪ [r2, ∞)` — weak identification |
| `unbounded` | a < 0, disc ≤ 0 (or degenerate a ≈ 0) | whole line / half-line — no identification at level α |
| `empty` | a > 0, disc ≤ 0 | model rejected at every tau; reachable only when k ≥ 2 |

**Boundedness ⇔ first-stage-F identity:** `a > 0` iff the **homoskedastic** first-stage F,
`(T~'P T~ / k) / ((T~'T~ − T~'P T~) / (n − q − k))`, exceeds `F_crit` — the AR set is bounded
exactly when the classical first-stage F clears the AR critical value (regression-tested in
`tests/test_ar_ci.py::test_boundedness_iff_first_stage_f_exceeds_crit` across a strength
sweep straddling the threshold). Note the identity is in the *homoskedastic* F; the reported
diagnostic F is robust, so the two can disagree near the boundary.

**Why it exists (the honesty gap):** the Wald CI `tau ± z·se` is finite even when the first
stage carries no information — it never admits weakness. Calibration (n = 250, μ² ≈ 4,
endogeneity 0.95, 200 reps; `tests/test_ar_ci.py`): Wald covers 170–185/200 vs AR 187–195/200
(nominal 190/200); Wald undercoverage needs *high* endogeneity — at 0.6 it covers 189/200. AR
set kinds at μ² ≈ 4 split ≈ 50% interval / 30% disjoint / 20% unbounded (implementation-time
calibration); at zero first-stage strength every calibrated seed lands unbounded/disjoint.
Full-sample AR is bounded whenever the homoskedastic F > F_crit ≈ 2 (n = 500, k ≥ 5), so on
the benchmark DGP the AR-vs-Wald gap shows on the **honest estimation half** (F halves there):
at explicit lam = 60 on μ² = 8, `honest_ar_kind` is unbounded/disjoint in 17/20 seeds while
every Wald CI (full and half) stays finite. `iv_2sls` reports `ar_ci` (interval kind) and
`ar_kind` always; `local_2sls` carries the same fields at discovered RD cutoffs.

## Honest discovery/estimation split (audit item 1 lineage)

With several instruments `discover_instruments` deals out the *groups* that drew them with
`validate.honest.honest_split`: `select_instruments` sees **only** the discovery half; `iv_2sls`
(2SLS + J + AR on the selected columns) sees **only** the estimation half. Because no group is on
both sides, the selection event is a function of the discovery half alone and is independent of the
estimation noise — the estimation-half J/AR/Wald p-values retain their nominal distributions
with **no post-selection correction**. `honest=False` selects and estimates on the full
sample and sets an explicit caveat string in `extras` (and the CLI payload): the same noise
that picked the instruments enters the p-values, which are optimistic to an uncontrolled
degree. `outcome=None` runs selection only — discovery never reads the outcome.

**Named instruments are not split.** A single instrument, and in the survey up to three, are not
selected from anything, so all rows serve both steps. The split used to make the verdict a matter
of the seed: with a full-sample F of 23 to 34 the same table was credible for 45 to 88% of seeds.
And with 30 states and two instruments it left 15 states to each half: a real effect was found in
0% of tables, now in 72%.

## Synthetic control for one named unit (`natex donors`, ADH 2010)

On a unit×time outcome matrix (`unit_time_matrix`: duplicate cells mean-aggregate, empty
cells are NaN — never 0):

1. **Donor rule:** candidates are units observed at the pre-`t0` times where the treated unit is
   observed. A few holes (a tenth of the periods, rounded up; none with fewer than five periods)
   are bridged along the average path of the complete units, using nothing from after `t0`, and
   counted in `extras["n_bridged"]`. Units with more holes are dropped and counted in
   `extras["n_dropped_incomplete"]`. With 5% of the cells missing, 20 to 22 of 22 donors stay;
   asking for complete series left 10 to 14.
2. **Pre-only scoring:** every remaining candidate is scored against the treated
   pre-trajectory over the common pre times — RMSE (default) or Pearson correlation
   (NaN when < 3 common points, never fabricated). Scoring, ranking, and weight fitting read
   **only pre-`t0` columns**; the post period is the estimation target. This inherent SC use
   of pre-period outcomes is a documented method property, enforced by mutation tests
   (multiplying every post outcome by 10 leaves scores/donors/weights bitwise unchanged).
3. **Simplex fit:** the top `n_donors` (default: all candidates) get weights `w ≥ 0`, `Σw = 1`
   from `estimate.simplex.fit_simplex_weights`, the fitter shared with `did/controls.py`:
   non-negative least squares after the donors' average of each period has been subtracted from
   target and donors. Because the weights add up to one, that changes nothing in the problem, and
   neither units nor the common level can stall the solver any more. (The earlier SLSQP fit
   stopped at equal weights when levels were large: squared error 53 instead of 3.4 at a level of
   10,000.) Counterfactuals keep the `MISSING_W_TOL = 0.1` convention (missing-donor weight mass
   ≤ 0.1 → renormalize; beyond → NaN, never a silently zeroed time).
4. **Effect:** counterfactual over all times, gap `y_treated − y0_hat`, pre/post RMSPE and
   post-period mean ATT. Failure paths: no usable candidate / treated unobserved pre-`t0`
   → `att_post = NaN`, `pre_rmspe = +inf` (never 0), reason in `extras["failure"]`; no
   defined post period → NaN ATT, `post_rmspe = +inf`.
5. **In-space placebo (`sc_placebo_test`):** every usable donor candidate is refit as
   pseudo-treated under the **identical selection rule** (same `n_donors`, same scoring —
   audit item 5 matched shapes), with the treated unit's row deleted from every placebo panel
   so its real post-period effect never contaminates a placebo counterfactual. The statistic
   is the post/pre RMSPE **ratio** — sign-agnostic, hence two-sided by construction — and

   ```
   p = (1 + #{placebo ratio ≥ treated ratio}) / (n_used + 1)
   ```

   the +1-rank Monte Carlo form (audit item 1 lineage). Undefined ratios are **skipped,
   never a fake 0.0**: a failed fit is NaN; a perfect pre fit (`pre_rmspe == 0`, post > 0)
   is +inf; `post/inf` would fabricate 0.0 so failed fits never enter. `exclude_poor_fit = m`
   drops placebos with pre-RMSPE > m× the treated unit's (ADH's poor-pre-fit exclusion;
   default `None` — on small panels extreme-but-honest donors trip it too, so exclusion is
   opt-in and every dropped unit is listed in `extras["poor_fit_units"]`). Fewer than 5
   usable placebos — or an undefined treated ratio — gives `p = NaN`, never a fake 1.0.
   The whole donor path is deterministic: no rng anywhere.

Here the mix must match the treated unit's *level* as well as its movements, as in ADH.

## Synthetic controls for a whole table (`natex survey`, family `sc`)

The policies are read as in the [difference-in-differences family](suddds.md): who took up what,
and when. If no column records one, a column that says who was treated and the date of a change for
everybody stand in for it (`treated` and `after`). The advice of an analyst (`guidance`) can also
name a `treated_unit` and a date `t0`. Together they are a treatment of their own. One alone chooses
among the policies of the table: those this unit takes up, or those that start then. A unit without
a policy gets its date from a column that changes for everybody (`post`), and a date without one its
units from a fixed group (`treated`). What does not fit the table is left aside, and a caveat says
so.

1. **One mix per treated unit.** Averaging several treated states into one series that starts
   with the first of them mixes dates and makes an unusually smooth series. Every treated unit
   gets its own mix of the 60 most similar units without the policy. It needs at least five
   periods before its start and one after it; units with fewer are left out and counted in a
   caveat. Of more than 30 that qualify, 30 are drawn at random.
2. **Levels are removed.** Every unit is measured from its own mean before the start, so the
   answer does not depend on offsets: it is the same at a level of 0 and of 100,000.
3. **Effect**: the average gap after each unit's own start; units count by their periods after it.
4. **p-value.** The same dates are handed to other sets of as many units, treated and untreated
   alike, and everything is fitted again with all remaining units as donors. A unit that stands
   in for a treated one is looked at over the same span of periods, so a programme of one year is
   judged by single years. If the policy did nothing, the real set is just one of these, so the
   size is right for any number of treated units. The statistic is

   ```
   |average gap after| / sqrt(mean squared gap before + squared typical noise)
   ```

   where the typical noise is the median gap of single untreated units. All other sets are tried
   when there are few, else 99 to 299 random ones (at most 10,000 fits per policy).

   An outcome in which most units repeat each other gets no p-value. A table of counties often
   carries series of their states; a mix of counties from the same state copies those exactly,
   which says nothing about how far a unit strays by chance. Donors with the same series share
   their weight.

   If the policy is much more common in some values of a coarser column than in others (counties
   of some states, states of one region), the mix of a treated unit holds units of the same value
   only, and dates are only handed to those (`SyntheticControls(place=)`). Otherwise a boom in
   the whole region is taken for the effect: with eight of the twelve states of one region
   treated and lasting shocks to regions, p was ≤ .10 in 9 of 24 tables without an effect, now
   in 1. An effect of 1.2 standard deviations is still found in 17 of 24 (18 before). A treated
   unit with fewer than two such others gets no mix, and a caveat says how many there are.
5. **Corrections.** The statistic has no unit, so each outcome is compared with the largest value
   a placebo set reaches in *any* outcome; policies are then corrected with Benjamini-Hochberg.
   The threshold is .10, because with 20 units nothing smaller than 1/20 exists; the interval
   covers 90% for the same reason.
6. **Checks**, each passed, failed, or not computable:
   * *followed before*: the mix misses the treated units before the start by no more than twice
     what is usual among the units of the table, or by less than a quarter of the effect;
   * *drift continued*: the drift of the gap before the start, measured on early periods left out
     of the fit, explains at most 40% of the effect if it goes on;
   * *nothing at an earlier date*: pretending an earlier start finds nothing;
   * *no single donor* and *no single treated unit*: half of the effect stays without the most
     important one.

| Verdict | When |
|---|---|
| credible | corrected p ≤ .10 and none of the first four checks failed |
| design | the mix follows the treated units before the start, but no outcome clearly left it |
| null | an outcome left its path but a check speaks against it, or no mix follows the treated units |
| inconclusive | too few units for a p-value of .10, fewer than five placebos, no unit with five periods before its start, or only two groups behind the policy (forty shops in two states) |

**How well does it work?** Share of simulated tables without an effect at p ≤ .10 (22 units × 24
periods, 300 to 600 tables each): .10 for one treated unit, .12 if the units wander, .11 for three
treated units, .11 for eight; staggered dates .10 and .11. The family it replaces gave .09, .31
and .61 for one, three and eight. The verdict "credible" adds the checks: .05 for one or three
treated units, .08 for eight (20 to 26 units × 16 periods). In the same tables (every unit follows
two common movements in its own way, plus noise with standard deviation .5) an effect of 2 in one
unit is called credible in .69, of 3 in .83, and of 2 in three units in .86. The weak spot is a
slow drift of the treated units that has nothing to do with the policy: .13 to .17 of such tables
still pass with one treated unit.

**For figures**: `artifacts["leads"]` as in the [did family](suddds.md), plus `placebo_gaps` (one
row per other set of units), `statistic` and `placebo_statistics`, `donors` with their average
weights, and `misfit_before` per unit in `unit_effects`.

## Hyperparameters and defaults

| Parameter | Default | Notes |
|-----------|---------|-------|
| `c` (plug-in) | 1.1 | BCCH's slack constant. |
| `gamma` (plug-in) | `0.1 / log(max(n, p))` | Documented choice; `p` after the zero-variance drop. |
| `max_iter` (loadings) | 15 | Stops earlier on a stable support. |
| `lam` | `"plugin"` | `"cv"` (rng-seeded; voids the sparsity guarantee) or explicit float. |
| weak-F threshold | 10.0 | Heuristic convention, not Stock–Yogo (see above). |
| `alpha` (2SLS/AR) | 0.05 | One α for Wald CI, J, and the AR set. |
| `frac_discovery` | 0.5 | Honest split fraction (of groups; pools of two or more). |
| `AS_DECLARED` | 3 | Survey: up to this many instruments are used without a split. |
| `MIN_GROUPS` | 10 | Independent draws below which an instrument is refused. |
| `MANY_VALUES` | 10 | Repeated values, or levels of a category, from which on they name groups. |
| `MAX_TREATMENTS` | 10 | Undeclared treatments followed up, the most moved first. |
| `n_donors` | `None` (all candidates) | Top-k by pre-trend score otherwise. |
| `scoring` | `"rmse"` | `"corr"` available; NaN keys rank last. |
| `exclude_poor_fit` | `None` | Opt-in ADH poor-pre-fit exclusion multiplier. |
| min usable placebos | 5 | Below it `p = NaN` (phase-3 policy). |
| `MISSING_W_TOL` | 0.1 | Counterfactual missing-mass renormalization tolerance. |
| `MIN_BEFORE`, `MAX_MISSING` | 5 periods, 0.1 | Early periods needed for a mix; share of holes a donor may have. |
| `MAX_DONORS`, `MAX_TREATED` | 60, 30 | Survey family: donors per mix, treated units that get one. |
| `LEVEL`, `MAX_DRIFT` | 0.90, 0.4 | Survey family: interval, share of the effect a continued drift may explain. |

## Out of scope (Springer roadmap) and deviations

Documented, never silently dropped:

1. **Deep IV / GAN (DeepMatch-style) / text-based instrument matching** — the Springer
   chapter's forward-looking material: heavy optional deps (torch), no benchmark row, and the
   chapter is conceptual only. Candidates for a later phase behind optional extras.
2. **Sup-score weak-identification-robust *selection*** (BCCH §4) not implemented; the
   weak-IV-robust piece natex ships is AR/Fieller **inference** on the estimation half, plus
   the plug-in penalty's honest refusal to select at weak concentration.
3. **Montiel Olea–Pflueger effective F** not implemented — the robust Wald F with the F < 10
   convention is documented as a heuristic instead.
4. **No covariate V-weights in SC** (same deviation as phase 3): outcome-only pre fit. On
   Prop 99 the fit still concentrates on ADH's published donors (below), but the placebo
   ranking differs from ADH's figure (below).
5. **Matrix-completion / elastic-net SC variants** — out of scope. Staggered adoption is handled
   by the survey family: every treated unit has its own date and mix.
6. **`lam="cv"`** is provided but caveated (voids the plug-in sparsity guarantee).

## Prop 99 backtest — reconciliation notes (2026-07-11)

Run of record: `tests/backtests/test_prop99_donors.py` (39 states × 31 years, treated =
California, t0 = 1989, scoring = "rmse", deterministic).

* **Pre-trend ranks vs the simplex fit:** the top-8 pre-RMSE ranks are Montana(1), Idaho(2),
  West Virginia(3), Iowa(4), Colorado(5), Nebraska(6), Connecticut(7), Wisconsin(8) — exactly
  3 of ADH's five {Colorado, Connecticut, Montana, Nevada, Utah}. Nevada (~190 packs) and
  Utah (~65) match California's *shape* but not its *level*, so raw pre-RMSE screens them
  out; the **simplex fit, which can mix levels, recovers them**: full-pool nonzero weights
  Utah .394, Montana .232, Nevada .205, Connecticut .109, New Hampshire .045, Colorado .015 —
  summed weight on the ADH five = 0.955. Screening and weighting answer different questions; use
  `n_donors=None` when the pool is small enough to fit whole.
* **Effect:** `att_post = −19.51` (full pool; −22.65 at n_donors = 8), matching the canonical
  ADH average gap through 2000 (~−19). The −8.96 of the thesis (Table 6.1) would fit an effect over
  about five years after the law; the thesis does not say which years it used (see
  [the SuDDDS card](suddds.md)).
* **The survey's family on the same table** (measured 2026-12-30) removes levels first and gets
  −11.1 packs (90% interval −26 to 4; p = .21): a design, but no clear effect on sales, and the
  drift from before 1989 would explain half of it. Matching the level or only the movements is a
  choice, and on this panel it matters. Over all five outcomes the price of cigarettes stands
  out: +33 cents (18 to 49, corrected p = .026); the law itself raised the tax by 25 cents.
* **Placebo:** all 38 placebos usable, 0 skipped; California's RMSPE ratio ranks 3/39 in both
  variants → p = 3/39 ≈ 0.077, vs ADH's 1/39. The gap is our protocol's `exclude_poor_fit =
  None` plus the outcome-only fit: Missouri (ratio 23.9) and Virginia (19.8) out-rank CA
  here, while ADH's figure discards poor-pre-fit placebos before ranking. Pinned as a
  regression, not "fixed" — the exclusion stays opt-in.
* **Egger stretch finding (documented, xfail-pinned):** on the Bavarian council-size data,
  in-sample `rcsize` is *exactly* the statutory step function of population (zero residual),
  so the plug-in loadings `psi_j = sqrt(mean(z_j² eps²))` collapse toward 0 on iteration, the
  penalty vanishes, and the final Lasso support balloons to all 10 dummies — the strict
  "decoy-free support" claim fails in this zero-noise degenerate first stage. What holds (and
  is pinned as a passing regression): plug-in coefficients put ~4 orders of magnitude more
  mass on statutory dummies than decoys, and post-Lasso OLS recovers the statutory jumps
  (4, 2, 2, 4, 4) with decoy coefficients ≈ 0. Lesson: the plug-in penalty assumes a noisy
  first stage; deterministic assignment rules are LoRD3/RDD territory, not BCCH territory.
