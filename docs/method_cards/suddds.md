# Method card — SuDDDS (Subset DD Discovery System)

**Source:** thesis ch. 6 (Herlands 2020; DD stands for difference-in-differences). The thesis
names no other publication of this chapter, and we know of no other public implementation.
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — the
audit wins every conflict with the printed chapter. **Modules:** `natex.did.*` (adoption, panel,
background, statistics, mdss, suddds, controls, effects, metrics), `natex.validate.panel`,
`natex.survey.families.did`, `natex.data.synthetic_did`. **Benchmark:**
`tests/backtests/test_prop99.py` (first run of record in
[docs/status/phase-3.md](../status/phase-3.md); current values below).

## Which tool answers which question

| What the table records | What natex does |
|---|---|
| Who took up a policy and when (`law` = 1 from 2004 on in six states) | No search. The dates are read from the column and every outcome is compared with the units that do not have the policy (yet). See [the survey's did family](#the-surveys-did-family). |
| Only take-up: some people or places use something more from some date on, but neither the group nor the date is known | **SuDDDS**, this card's main subject: it names the group and the date. |
| No policy at all | A search for a group whose *outcome* left the path of all others at some date (`natex.sweep.did.group_break`), or for several units that change together (`natex.sweep.subset`). |

`natex survey` chooses by itself; `natex discover --design did` always runs the SuDDDS scan. If
it tries several treatments or panels, `p_corrected` counts them all (Benjamini-Hochberg).

## What the scan does

Given panel records `(x_i, t_i, theta_i, y_i)` with lasting attributes `x`, time `t`,
treatment `theta` and outcome `y`, SuDDDS

1. **discovers** a treated group `s_tau` and a date `T0` at which `theta` jumped in that group
   **more than in everybody else** — reading only `(x, t, theta)`, never `y`. A group is named by
   attributes that never change (region = north) or unit by unit (state = California). Columns
   that change over time cannot name a group: a second outcome or a value from after the policy
   would leak into the choice. Columns that are left out are named with the reason: by the
   command, in `results.json` (`did.searched.left_out`), in `CategoricalPanel.left_out` and, where
   they name units or places, among the caveats of the survey;
2. **validates** the discovery (Monte Carlo calibration of the scan; composition and anticipation
   checks; whether it is clear that this group changed, and not all the others; in tables without
   units a placebo for every column that does not describe the group);
3. **identifies a control** (difference in differences, synthetic control, or GESS) and
   **estimates** the effect `tau_hat` on the outcome, with a p-value from handing the policy to
   other units.

A change that everybody shares is no discovery, and a group without a comparison group cannot
win. "No discovery" is a possible answer.

## Corrected math

### Window convention

All scan kernels restrict to `[T0 - W, T0)` (pre, `g0`) / `[T0, T0 + W)` (post, `g1`).
Records outside the window carry `c = b = 0`, so subset sums restrict automatically.

### Double-beta model (Eqs 6.6–6.12)

Residuals `r_i = theta_i - f(unit_i, t_i)` from the background fit; `H1` gives the window
sides separate means `beta_g0, beta_g1`. Sufficient statistics use **sigma-squared** weights —
`c_i = r_i / sigma_i^2`, `b_i = 1 / sigma_i^2`, as printed on page 108 of the thesis (audit §1).
Eq 6.9:

```
LLR(s, g) = C1^2/(2 B1) + C2^2/(2 B2) − (C1 + C2)^2 / (2 (B1 + B2))
```

with `C1, B1` the post-side and `C2, B2` the pre-side sums over `s`. Eq 6.10's **prose** swaps
`q1/q2 ↔ beta_g0/beta_g1`; the equations are right (audit item 17) — in this implementation
`q1 = C1/B1` is the **post**-side mean. The `q1 − q2` priority suffers a Simpson's-paradox
problem; remedies are the greedy ordering and weighted convex combinations (`rho·q1 +
(1−rho)·(−q2)`, `n_rho` draws), both heuristic, **not exact** (audit item 16).

### Corrected single-Delta model (Eqs 6.13–6.16, audit item 15)

The printed statistic estimates the per-profile means `mu_i` as if there were no jump and keeps
these values when there is one. `B_i` sums over all records and not only over the window. The
repair **profiles `mu_i` out under both hypotheses** and **restricts to the window**: with
side signs `d_j = +1` (post) / `−1` (pre), per profile `p` the precision-weighted correction
gives the corrected sufficient statistics

```
C-tilde_p = sum_j d_j c_j  −  delta-bar_p * sum_j d_j b_j,
B-tilde_p = sum_j b_j (d_j − delta-bar_p)^2,   delta-bar_p = (sum_j d_j b_j) / (sum_j b_j)
```

with `C = sum_p C-tilde_p`, `B = sum_p B-tilde_p` and the MLE `Delta_hat = C / B`. This is the
fast path (`method="single_delta"`, the default); it requires the normal model.

**Against the rest.** The printed statistic `C^2 / (2 B)` asks whether the group jumped at all.
A trend or a change that everybody shares then counts as evidence, and on staggered or trending
panels the scan returned the *untreated* units. natex scores the difference between the group's
jump and that of all other units (`statistics.split_llr`):

```
LLR = (Delta_group − Delta_rest)^2 / (2 (1/B_group + 1/B_rest)),   Delta = C / B
```

It is 0 without a comparison group. Both signs of a shift are scanned. A group and its complement
score the same. Reported is the side whose policy moved more by itself within `W` of the date
(`suddds.Sides`). The drift that both sides share is taken out first: the smaller of their two
slopes, each fitted beside a step at the date. With fewer than four periods the median step of all
units stands for it. `side_test` (`side_passed`) says when ups and downs that all units share
could have made the difference between the sides, so that it may be the others that changed.

**Naming cost.** Among 39 states there are 39 groups of one but 82,251 groups of four. A group of
`k` out of `n` values pays `log C(n, k)`, and the reported `llr` is net of it, so ten units picked
one by one need more evidence than one region. Where several columns could describe the group, it
also pays for the choice of its `c` out of `m` columns, `log C(m, c)`, and for how many values it
takes in each of them but the one with the most values, `log(n − 1)`. Where nothing happens, the
best groups of one, two and three columns then score alike (medians 2.2, 2.0 and 2.1 in 60 tables
of 200 units and 10 periods with three columns of four values). Without this cost chance groups of
several columns hid single units that did change. A group scores what its cheapest name gives.
What it is called is another matter: attributes that describe it are its name, unless its units
are fewer than the values this takes. So California is called California, and not a class of its
sales in 1975 and another one in 1980.

### Bernoulli variant (audit item 19)

The model class must match `theta`'s type. For binary `theta` the window contrast is scored
with **exact Bernoulli log-odds offsets** on `eta_i = logit(p_hat_i)` (reusing the phase-2
masked-offset machinery), never a Normal approximation; `model="auto"` selects it iff `theta`
is binary in {0, 1}, and `model="normal"` stays forceable (the thesis-parity path — the thesis
ran Normal-residual models on Prop 99's binary treatment). Working residuals
`(theta − p_hat) / sqrt(p_hat (1 − p_hat))` are used **only to order MDSS priorities**; every
LLR evaluation is exact-Bernoulli. Null replicas draw `theta* ~ Bernoulli(p_hat)` directly
(audit item 2 — the released generator's clipped-Normal indicator has the wrong success
probability). `discover` and the survey use the normal model with `single_delta`, whose search
tries every group up to the limits below and says so when it could not; the Bernoulli scan stays
available. A **Poisson variant for count treatments**
(traffic-stop replication) is documented future work.

## Algorithms 6–9 with the audit repairs

| Alg | Role | Repairs |
|-----|------|---------|
| 6 | Search over `(s_tau, T0)` and a `W` grid | With `single_delta` the best of all groups that the columns can describe is looked for at every date and window, without random starts. Up to 4,096 groups of several columns are scored one by one. Otherwise, and for lists of units, the values of the largest column are put in the order of their own jump and taken from either end, together with every set of values of the other columns. Before the naming cost is subtracted this misses no better group. Once it is subtracted, one is rarely missed (1,500 searches with 9 units: the best list was missed in 0 to 3.2%, by at most 1.15, and the right group was found equally often). That is done for up to 8 million scored groups over all dates and windows. Above that, all groups that fewer columns describe are tried and random starts look for the rest. Then the command, the results (`did.searched.complete` and `notes`), the survey and the reports say "search not complete". The other methods alternate between group and date from several starts. **Item 11**: one global incumbent `(s*, T0*, W*, llr*)` is kept across ALL windows and starts; every optimum with a comparison group is recorded, deduped on `(mask, t0)`, ranked by LLR — `discoveries[0]` is the global incumbent, never the last window's best. |
| 7 | Exhaustive `T0` over in-subset times | **Item 12**: a cutoff candidate qualifies only with `>= min_side` in-subset records on EACH side inside the window; no qualifying candidate → the caller keeps its incumbent (an empty side is never scored). |
| 8 | MDSS subset optimization per dimension | **Item 13**: the printed algorithm is deletion-only; repair = relax dimension `j`, slice over ALL its values, retain the incumbent explicitly. **Item 16** (`greedy` and `wcc`; for `single_delta` see algorithm 6): when a dimension has `k_j <= exhaustive_max_values` values, all `2^k − 1` value subsets are enumerated — exact for the printed statistic; the `rho`-priority scan is a documented heuristic beyond that. |
| 9 | GESS control expansion | **Item 14**: line 6 is **argmin** over candidate control MSEs (the printed argmax is a typo); the incumbent MSE initializes at `+inf` via the empty control of `s_sup = s_tau`, so the first nonempty expansion always wins. Single-value and whole-dimension (`full_dimension=True`, Eq 6.21 intent) expansion modes. A group that is a list of units grows by whole units; with more than 60 others to try at every step the control stays empty and `extras["failure"]` says so. |

Background model: one level per unit plus one polynomial in standardized time for all units. The
thesis uses a polynomial in the columns and time (6.3.1), and for the traffic stops a level and a
time term per state (6.4.4). It also lets in columns that do not describe the group (6.3.1); natex
does not. Eq 6.4, whose full set of dummies is rank-deficient (audit typo list), is the regression
for the outcome. A table that names no units and has fewer than about three rows for each
combination of its columns gets another background: a level for every value of every column and for
every period, drawn to zero where it has few rows. Searched there are only groups that few columns
describe, so few that most of their combinations are seen in more than one period, and the notes
say "search not complete". In all other tables natex
subtracts each unit's mean, which is the same fit as one dummy per unit without a matrix of
records times units, and solves for the powers of time by least squares. Per-profile residual
variances are shrunk toward the global variance with a count-based weight and a **data-scaled**
floor `1e-12 · s2_global` — no absolute variance floor (audit item 24).

A **yes/no policy gets no polynomial** (`degree = 0`). Its only movement over time is the jump
that is being looked for; a fitted trend absorbs part of it and hands the rest to every other
unit. That is the default of `natex.discover`, the survey and `natex discover --design did` alike;
`--degree` sets another. Before the group was named by its own movement, `degree = 1` named the
wrong group in six of nine simulated designs. Now both degrees name the right one equally often (40
of 60, 60 of 60 and 7 of 60 tables in three simulated designs).

### Controls and standard errors

* **dd** — with a unit column the missing outcome is imputed: one level per unit and one per
  period, fitted on untreated records only (Borusyak, Jaravel and Spiess). On a balanced panel
  this is Eq 6.18, the comparison of four means. A unit that enters late or leaves early no longer
  shifts the estimate (three unbalanced panels with an effect of 3 gave 1.5, 4.5 and −5.6
  before), and a comparison unit stops serving once its own policy starts.
* **synthetic** — weights on units, fitted to *movements*: every unit is measured from its own
  mean before `T0`.
* **gess** — Algorithm 9.
* **Standard error** — one number per unit, its change from before to after, compared across
  units. Periods of one unit resemble each other; counting them as separate evidence gave
  "95%" intervals that covered the truth in .22 to .82 of simulated tables. Now it is .91 to .99.
* A dose, or a yes/no policy that only part of the group followed, gives the effect per unit of
  dose (audit item 19): the same contrast applied to `theta` divides the result. Where a policy
  ends the dose is −1, so the effect is that of having it, with or without a stray cell.

### Printed-equation typos absorbed (audit typo list)

* **Eq 6.18 / 6.20** — denominators must count the records **actually summed** (the printed
  `1/|D \ s_tau|` and `1/(T0 |·|)` assume a balanced panel); `T0` doubling as "number of pre
  periods" is replaced by explicit pre-record counts. A time with no control records gives a
  NaN counterfactual, never 0. (Also `s → s_tau` subscript.)
* **Eq 6.19** — synthetic-control weights live on **units**, not records.
* **Eq 6.21** — ill-typed as printed; implemented as the whole-dimension relaxation mode of
  GESS.
* **Eqs 6.24–6.25** (synthetic DGP) — dimensionally invalid as printed; the corrected DGP is
  in `natex.data.synthetic_did` (docstrings give the exact form).
* **Eq 6.27** — creates heteroskedasticity (time-scaled noise), not correlation; implemented
  as printed-intent with the docstring stating what it actually does.
* **Eq 6.28** — set notation corrected (`s_g = s_tau ∪ s_c`, `s_c ⊆ D \ s_tau`).
* **Thesis xref 6.26 → 5.22** — the thesis's chapter-5 results text ("the data
  generating process of y in Eq. (6.26)") cites this chapter's outcome DGP where
  Eq. (5.22) is meant; the KDD parallel passage correctly cites Eq. (22).

## Validation battery (audit items 1, 2, 5, 18)

* **`panel_randomization_test`** — how often would the scan find something this strong if no
  group had been treated? The replicas are made from the data, so this is a Monte Carlo
  calibration, **not an exact randomization test** (audit item 1): every replica refits its own
  background and reruns the full scan, and the p-value is the rank `(1 + number at least as
  strong) / (Q + 1)`. Once ten replicas have reached the observation the draws stop and the
  p-value is ten over the number drawn (Besag and Clifford 1991), equally valid and much cheaper
  where nothing happened. What the replicas keep (`null_kind`):
  * `shifted` (default): every unit keeps its own history. Its level stays in place, and so do its
    trend and what changed for everybody, as far as they exceed what noise alone makes of them (for
    the trend, half of that). The rest starts at another date, turns back where it ends, and is
    upside down half of the time. A volatile unit stays volatile and a slow swing stays slow (audit
    item 18). Only the coincidence of several units changing together is lost, which is what the
    scan looks for. Share of tables without any policy at p ≤ .05: .01 to .07 in 2,000 simulated
    tables each of 35 shapes, with independent, autocorrelated, wandering, drifting and heavy-tailed
    units, 4 to 30 of them, and 2 to 24 periods. The previous default, one AR(1) process fitted to
    all units, reached .43 for wandering and .68 for drifting units.
  * `rows` (default in a table without units that has fewer than about three rows for each
    combination of its columns): nobody is seen twice, so there is no history to move. Every row
    keeps what is usual for its values and its period and takes the deviation of another row; a
    yes/no policy is drawn at its usual rate. Rows count as independent of each other.
  * `order` (exact, no draws): a clean policy that switches once per unit is not a noisy series.
    In random order a unit's `m` ones among `T` periods all come last with probability
    `1 / C(T, m)`; units multiply, and a factor 2 allows for either direction.
  * `bernoulli`: direct `Bernoulli(p_hat)` draws (audit item 2) for scans with that model. They
    do not keep serial dependence; the `shifted` test on the normal model is the cross-check.
  * `iid`: for comparison only.
* **Checks answer yes, no, or "cannot tell".** `passed` is true, false, or empty when the data
  cannot answer, and `note` says why.
* **Composition + anticipation checks replace McCrary-in-time** (audit item 18): McCrary on calendar
  time is information-free when record times are design-determined. Composition: chi-square
  independence of unit counts before and after, inside the group and the window; a group of one unit
  seen on both sides passes. Anticipation: did the group move away from the other units before `T0`?
  Its mean over the last 1, 2, 3 and 5 periods before the date is compared with all earlier ones, as
  a difference to the same comparison in the other units, so that what hits everybody cancels; Holm
  across the four. The yardstick is how far such differences stray among the others. With fewer than
  four others the group's own units count as well, and a group that is clearly more restless is
  judged by its own ups and downs. A policy that is constant before `T0` leaves nobody room to move
  early and passes. A group without others gets no answer. Of groups that kept still .93 to .99 pass
  (300 simulated tables each, 4 of 16 units treated), also when shocks hit everybody; with only four
  units outside and slow swings .89 to .93. A rise by half of the jump is missed in .59 to .61 of
  the tables if it came one period early, in .28 if two, in .14 to .17 if three and in .07 to .09 if
  five, and more often with few units or if only a part of the group moved early. A pass is weak
  evidence there, so the note of a passed check names the largest early move that it cannot rule out
  (`possible`, the far end of a 95% interval over the looks) beside the move at the date (`change`).
  In 200 tables each of 22 shapes the true early move lay within that bound in .96 to 1.00. In the
  plain table the bound is .6 of the change, with a single treated unit 1.4 times the change.
* **`side_test`**: is it clear that this group changed, and not all the others the other way round?
  The scan statistic is the same for both. The check fails when ups and downs that all units share
  could have made the difference between how far the two sides moved. It is careful: where shocks or
  a season hit all units it also doubts most of the groups that are right (.55 to 1.00 of 60
  simulated tables each). A failed check says that the table cannot tell, not that the group is
  wrong.
* **`tau_randomization_test`** (audit item 5): two-sided **studentized** statistic `|tau_p / se_p|`.
  With a unit column the policy is handed to other sets of as many units, drawn from **all** units,
  treated and untreated alike. If the policy did nothing, every such set was equally likely, so the
  rank of the real one is exact for any number of treated units; drawing from the untreated alone is
  not, and leaves nothing to draw when most units are treated. Without a unit column, placebo groups
  are **matched in shape**: the same number of covariate profiles without `s_tau` records, the same
  `T0`, the same constrained dimensions, `s_tau` records removed. Where the group has several
  profiles, the placebos are widened by the ratio of a t-quantile (degrees of freedom: the number of
  other profiles less one) to a normal one, because how far such sets stray is only known from the
  few others. Without an effect p ≤ .05 then came out in .035 to .050 of 200 simulated tables each
  of five shapes (.045 to .070 without the widening). Exact zero movement (`tau = 0` and `se = 0`)
  maps to statistic 0.0, the least extreme outcome; any other undefined case stays NaN. Fewer than 5
  usable placebos is a refusal (`p = NaN`, reason in `extras["refusal"]`), never a fake p.
* **Opt-in fallback inference** (issue #55; `fallback="permutation"` /
  `--fallback-inference permutation`): when the matched placebo pool refuses, the treated
  profile set is label-permuted over ALL profiles on the FULL panel (`s_tau` records kept),
  same studentized statistic and +1-rank rule. The result replaces `p` and is stamped in
  `extras["fallback_inference"]` (method, why the pool was unusable, mode, q) and surfaced
  in `results.json` beside `p_refusal`. Two honest limits, both recorded: it is valid only
  under the SHARP null (no effect for any unit — weaker than placebo-in-space), and its
  power degrades as the treated share of profiles grows, because overlapping permutations
  carry the true effect. When even the permutation space lacks 5 usable draws, the fallback
  refuses too, with its own reason. The default remains refusal.
* **Per-dimension composition placebos**: for each dimension not defining `s_tau`, the modal
  one-hot share replaces the outcome, the tested dimension is removed from the profile
  definition (matched shapes again), Holm across dimensions. `natex.discover` and
  `natex discover --design did` run them when the table names no units; where it does, what
  describes a unit never changes. With too few other groups to compare with, the answer is "could
  not be computed", not "passed".

### The precise conditional statement (replacing "independence of the two tests")

The thesis claims the LLR discovery test and the `tau_hat` placebo test are independent
because the scan never touches `y`. The correct statement: *the scan statistic is a function
of `(x, t, theta)` only, so **conditional on the discovered `(s_tau, T0)`** the `tau_hat` test
uses `y` information that selection never used; placebo profiles are treated as exchangeable
with `s_tau` under `H0` — an assumption, not a theorem.* No unconditional independence is
claimed anywhere in natex.

## Hyperparameters and defaults

The thesis does not report the number of random draws, the window widths, the number of starts and
the number of rho draws (spec §10 unreported-hyperparameter risk). It does report four bins for
Proposition 99, and that the first start is often the whole table. Every other default below is a
natex decision, documented here and in docstrings.

| Parameter | Default | Notes |
|-----------|---------|-------|
| `windows` (W grid) | `default_windows(t)`: `(span/8, span/4, span/2)` snapped up to multiples of the median time step, each `>= 2` steps | Prop 99 backtest pins `(5, 8, 10)` years (plan-fixed). |
| `restarts` | 8 | Only for `greedy` and `wcc`, and where `single_delta` cannot try every group. Restart 0 initializes `s = D` (thesis practice), with `single_delta` the best group that fewer columns describe; later restarts draw per-dimension Bernoulli(1/2) value masks. |
| `dims` | lasting attributes + the unit | Attributes that change within a unit are never used, and the notes name them. Names of single units are searched by themselves, not together with other attributes. Without a unit column: every covariate but those with one value per date (`post`, `era`), which name a period. Covariates that natex chooses itself leave out row numbers and names of single rows. |
| `bins` | 4 | Quantile bins per numeric covariate; 4 matches the thesis's Prop 99 setup. |
| `min_side` | 3 | Audit-12 minimum two-sided in-window support per cutoff candidate. |
| `n_rho` | 10 | WCC rho draws, U(0,1). |
| `exhaustive_max_values` | 12 | Per-dimension exact enumeration threshold (audit 16), for `greedy` and `wcc` only. |
| `degree` | 1 for a dose; 0 for a yes/no policy in `discover`, the survey and the command | Background polynomial order in standardized time. For a yes/no policy any polynomial absorbs part of the jump (see above). `suddds_scan` called directly keeps 1: pass `degree=0` for a yes/no policy. |
| `shrink` | count-based `10/(10+n_prof)` | Variance shrinkage toward global; data-scaled floor (audit 24). |
| `Q` (scan calibration) | 99 in `discover`; in the survey `max(99, columns / 0.05)` | More take-up columns need smaller p-values after the correction, hence more replicas. Stops early (see above). |
| `Q` (tau placebos) | `"auto"`: every other set of units when there are <= 200 of them, else 199 random ones | With one treated unit this is Abadie's placebo-in-space. |

## Deviations (documented, never silent)

1. **Prop 99 covariate aggregation**: the thesis quantizes "the covariates" into 4 bins but
   subsets are covariate profiles across ALL time points; natex derives **state-level,
   time-invariant summaries** (means of lnincome/retprice/age15to24/beer over available years
   + lagged cigsale 1975/1980/1988) so profiles select whole state trajectories. The thesis
   does not state its aggregation. With bins=4 all 39 states have distinct profiles.
2. **Composition/anticipation replace McCrary-in-time** (audit 18, above).
3. **Synthetic control is outcome-only**: weights are fitted to the outcome before `T0` as
   non-negative least squares; Abadie et al.'s covariate V-weight nesting is not implemented. The
   average level of the donors is removed first, because in raw levels the solver stopped at
   equal weights when levels were large next to the movements (squared error 53 instead of 3.4 at
   a level of 10,000).
4. **Poisson count-treatment variant deferred** (audit 19 notes it; Bernoulli covers the
   binary case in scope).
5. **The null keeps each unit's own history** instead of a fitted parametric process (see the
   battery above). It costs power where take-up is fuzzy and few units are treated: in 60 simulated
   tables each of 20 units and 16 periods a rise of 1.5 standard deviations in 5 units is found in
   .42, 3 standard deviations in 2 units in .75, in 4 of 12 units over ten periods in .78, and
   take-up by people within states (15 a year in each of 14 states over ten years, up from .3 to .5
   in four of them) in .22. The draws keep every change of the data and only move it to another
   date. A group beside others that changed at other dates can therefore hardly stand out, however
   large its change, and the p-value of one unit alone would judge the date and not the change (the
   same jump got .025 in the middle of a table and .4 elsewhere). If the draws hardly ever reach the
   find once the units that clearly changed have lost their step (and a single unit moves as the
   others do), natex says "named, not tested" with the reason and gives no p-value: for one unit
   always, for a group if its p-value is above .05.
6. **Estimation uses the full pre/post split** at `T0` (`t < T0` / `t >= T0`), not the scan
   window — Eq 6.17/6.18 as printed. See the Prop 99 magnitude reconciliation below.
7. **Staggered adoption** is handled where policies are recorded: by imputation, one effect per
   treated unit and period, averaged (survey family below, `natex.sweep.did.adoption_effect`). A
   SuDDDS discovery still has one date per group; other adopters leave its comparison group once
   their own policy starts.

## Prop 99 backtest (measured 2026-12-30)

`tests/backtests/test_prop99.py`: windows (5, 8, 10), bins 4, restarts 8, degree 0, seed 0; 39
states × 31 years.

* **Recovery**: greedy, wcc, single_delta and the Bernoulli variant all return `state =
  California`, 1989, as the top discovery (net LLR 10.16, Bernoulli 10.20; before the naming cost
  of log 39 it is 13.8). Thesis §6.4.3 parity: perfect rediscovery.
* **Is the discovery more than chance?** Yes: nineteen zeros followed by twelve ones come up in
  random order with probability `2 / C(31, 12)`, and the Bernoulli scan beats all replicas drawn
  from its fitted null.
* **Effects** (packs per head and year; printed Table 6.1: DD −10.94, SC −8.96, GESS −6.67):
  **dd −27.4** (standard error 17.3), **synthetic −11.1**, **gess −13.7** with Montana, Colorado,
  Nevada and Connecticut as control, four of the five donors ADH publish. Synthetic control and
  GESS follow the *movements* of sales. A synthetic control that must also match the *level*, as
  in ADH, gives −19.5 (`natex donors`, [the IV/SC card](iv_sc.md)). On this panel the answer
  depends on that choice, and an honest report says so. The gap grows over the years, so fewer
  years give a smaller effect: 1989 to 1993 alone −18.8 for dd and −12.3 for the synthetic
  control that matches the level. The thesis values are smaller still. The thesis speaks of 30
  states and names no years for the effect, so its numbers are not directly comparable.
* **Is the effect more than chance?** Not at 5%. Handing the law to each of the 38 other states
  gives a statistic as large in 3 of them for dd (p = 4/39), 9 for the synthetic control and 5
  for gess. With natex's two-sided rank over single states, 5% needs California to be the most
  extreme state of all. The thesis used random untreated groups and does not say how large or how
  many.
* **Checks**: composition and anticipation pass (one state, seen every year; the policy is 0
  everywhere before 1988). The seven attributes that do not define the group cannot change over
  time: Holm p = 1.
* **y-blindness**: the scan without an outcome equals the scan with it bit by bit.

## The survey's did family

`natex survey` (family `did`, `natex.survey.families.did`) answers the question people usually
have: *some places introduced something, did anything change there?*

### 1. Reading who took up what, and when

`natex.did.adoption.read_policies` reads every column, without looking at an outcome, and says
in `diagnostics["columns"]` what it took it for. It understands

* a yes/no column that switches on once per unit, at one date or at several (staggered), or off
  (`end of exempt`); a **dose** that steps once and is set by rule (`higher min_wage`, with the
  effect per unit of dose); an **amount** that some units get for a while (`any grant`), which
  must stay the same for at least two periods unless it is declared as the treatment; a share
  for the part of the first year in which a law was in force;
* a fixed group plus a before/after column, or the same without unit names; two waves plus a
  group that is declared or called treated. Both sides must be there from the start: being
  covered by a law is no lasting trait;
* years, months and any other counter as the time. More than 60 different days are put together to
  months, quarters or years of the calendar; a table with one date per month keeps its months. A
  month next to a year is a part of the date and no place where something happened;
* programmes that end (the time after their end is left out, and a caveat says so), single wrong
  cells (left out and counted), units that go back and forth or had the policy from the start
  (left out and counted).

**Who decided?** The number of independent decisions sets how sure anybody can be. So a policy is
read at the coarsest level at which units start together. A law that all counties, age groups or
interviewed people of a state get at once was decided by the state, even if the state is only
given by a number (`fips = 7, 22`). That column must be known for nearly all rows, some of its
values must hold several treated units, and it must not just repeat the policy: the start date, or
how much of it there was (0 where it never came). In a panel it must also be constant within the
units that are followed; in interviews with new people every year any whole number may have
decided, an age as well as a state. If the law covers only the young of each state, from that
state's own year on, "state and young" is the unit. If no column says who is covered, those with
the law are "part of state" and the others "rest of" it. A declared unit is kept, and a caveat
names the column that decided.

**Compared with whom?** Often every county decides for itself, but most of them have the policy in
some states and few in others. Whatever else happens to these states then looks like its effect.
So if some values of a lasting column have the policy more often than chance allows (chi-squared
test at the 1% level), a unit is only compared with others of the same value, and start dates are
only exchanged among them. Of several such columns the one with the smallest p-value counts, and
then a finer one if its groups differ inside those as well (states of the same region). The same
holds for eight treated states in one of four regions: a boom in the whole South is not the law of
some of its states. Values in which all or none of the units have the policy are left out and
counted, and those with little to compare count less. Measured on 6 states of 30 counties without
any effect, where a state's good and bad years move its counties by half of their own noise and a
state's share of counties with the policy is anything from 0 to 1: p was ≤ .05 in .35 of the
tables, now in none of 30. The price is precision, a standard error about a quarter larger when
states have no years of their own.

**Interviews with new people every year.** Nobody is followed, so a yes/no answer ("mother",
"has work") can be three things, and all three are tried: a group for the date of a change for
everybody (mothers since the tax credit), an outcome (having work), and take-up that may have
changed in some states. Only an answer that somebody could give from the start names a group.

What is **no** policy of its own:

* dummies for years, months, weekdays, states, or a region in one year; "education in 1984, else
  0", as a multiple of education or as one of several such columns for different years; flags for
  how a value was recorded;
* lags, leads and changes of another policy, also the full set around the start (an event study);
* a change for everybody at once, also in the middle of a year: nobody to compare with. That the
  months from July on had it in the first year does not make them a treated group.

Columns that exclude each other, such as branches of industry, are answers to one question: a rise
in one is no effect on another.

Take-up that differs between the rows of one unit and period, or goes on and off, is searched
with the SuDDDS scan: at most 20 columns, Holm-corrected, by the finest unit that somebody else
can have treated. People who switch by themselves are not listed as a "treated group" (their
state or village is searched instead), unless the column is declared as the treatment. A group that
is named but not tested becomes no policy; a caveat says what was found.

### 2. Every policy against every outcome

* **Estimate**: what would the treated units have done without the policy, judging by units
  without it (yet)? Imputation, so different dates are no problem and an early adopter never
  serves as an untreated comparison.
* **p-value**: whole adoption histories are handed to other units, up to 299 times (every other
  unit when one is treated). A history includes how long its unit was seen before and after the
  start: a programme that ran for one year is judged by single years elsewhere, since one year
  moves more than the mean of ten. (With all of their years, every third table without an effect
  would be "significant" at 5%.) A small state also moves more than a large one. If the treated
  units were clearly more restless than the rest before the start, their own past sets the scale,
  or, in two waves, how differently they changed. Without that, treated units that move three
  times as much as the others were "significant" at 5% in .46, .27 and .15 of the tables without
  an effect (1, 3 and 8 of 26 units); now it is .10, .03 and .05. With so few units that chance
  alone cannot reach 5%, or with only two groups behind the policy, the gap between them has to
  jump by more than it usually moves in other periods (from ten periods on by a search over the
  whole curve, and for two groups from four periods on by a t-test).
* **Correction**: Benjamini-Hochberg over all pairs of policy and outcome. A tax reform for
  everybody turns every trait into a candidate ("women since the reform", "the married since the
  reform"). Those are corrected on their own, or a policy that the table records would be lost
  among them; each side then gets half of the 5%.
* **Kept apart**: rows in which another policy is in force are left out as long as half of the
  treated units and half of the others keep their before and after; otherwise a caveat names the
  policy that cannot be separated. What reached both sides alike stays in, because it explains no
  difference between them: "women since the tax reform" are half of the people in every state.
  Units that enter the table only after the policy has started somewhere are left out when they
  would make re-assignment impossible.
* **Outcomes** must move by themselves where no policy is in force. A state's area, age, or
  "years since the law" cannot show an effect, nor can a trend made for a regression (a straight
  line in one state, zero elsewhere).

### 3. Checks and verdict

Parallel before (drift of the gap), placebo assignments, no single unit behind it, quiet before,
and whether the drift before, continued, would explain half of the effect. If every unit adopts
sooner or later, nobody is left to drift away from, and a drift that all share does no harm. Then
the question is whether early adopters drift away from late ones. Three answers each: passed,
failed, not computable. Whether a drift is more than chance is judged by re-assigning the policy
in data from which its estimated effect was removed. Without a drift the check speaks up in 3 to 7
of 100 tables, however large the effect.

| Verdict | When |
|---|---|
| credible | a policy (or a group that left the path of the others) and an outcome that moved, corrected p ≤ .05, neither drifting before nor explained by a continued drift |
| design | the comparison works, but no outcome clearly moved |
| null | tested, and a check speaks against it, or a finished search without a find |
| inconclusive | too few units or periods for any p-value below .05, only two groups in two or three periods, a change for everybody, or a gap between two waves with nothing that says anybody was treated |

**Two groups.** Sixty shops in New Jersey and Pennsylvania are two decisions, not sixty: whatever
else happened to one of two states moved all of its shops. It does not matter whether the state is
written as text or as a yes/no column (`nj`, `urban`). In two or three periods the family gives the
textbook number with the interval that single shops or rows imply, and "inconclusive". From four
periods on, the gap between the two groups is judged by how much it moves from period to period,
before and after (a t-test with two degrees of freedom fewer than periods; Donald and Lang 2007),
and the exchange of single shops has to agree. Counting the shops made .23 of the tables without an
effect credible when a state moved from visit to visit by .3 of what a single shop does, and .43 at
.6. Now p is ≤ .05 in 0 to .03 of the tables with four visits and in .03 to .07 with eight (40
each). An effect of 1.5 times a shop's own noise is found in 18 and 36 of 40 tables if the states
move by .3, one of 1.0 in 27 and 37 of 40 if they do not. If the second state gets the law as well,
only the time before that is compared, and a caveat says so. A few shops that differ from their
state change nothing. A column that only says who was treated (`treated`, or up to five values such
as "drug", "high dose" and "placebo", or the declared treatment) names no places: then every patient
counts, and patients are compared across the arms of the trial.

### 4. Without any recorded policy

A column that only changes for everybody (a recession, one column per year) does not count as one.
Tables with ten or more periods get the sweep's search for a group that left the path of the others;
in shorter ones every group is tried from every date on. A group that broke away in 2004 looks
different from 2003 on as well, so of its dates only the one counts at which a step explains most of
the gap; the correction still counts all of them. And the step has to describe the gap clearly
better than a straight line from the first period to the last does (by the factor that BIC asks for
one more number, the date), or every group that drifts along would get a date.

Groups are the values of every category, given by a name or by a number (`statefips = 36`), up to 60
per column, and the single units if there are at most 200 of them. What happened there is for the
reader to find out, and the reason says so. A find needs a check of the trend before. If all others
moved at the same moment as well, it is not credible: a state may just feel more, or less, of what
hit everybody. The search has **low power**: a jump of four standard deviations in one of 24 states
over 17 years is found in 10 to 18% of tables, one of eight in 33 of 40.

In short tables a region counts as one group, however many states it has, because they share its
good and bad years. The gap to the others has to jump by more than it moves from period to period
anyway (a t-test, as for two groups above). Only for a column that says who was treated do the
single states count. If even a jump of ten standard errors would stay above 5% after the
correction, as with four periods, the answer is "inconclusive" and not that nothing happened.

Measured with eight periods and 48 states, eight of them in the region that breaks away or ten with
the same trait (40 tables each): two standard deviations of what a single state does were called
credible in 67 of 80 tables, always with the right year, and one standard deviation in 23, once with
a wrong year. When every date and every state counted on its own, 16 of 80 finds had a wrong year.
Without a break none of 80 tables was credible, and 1 of 80 if a region has good and bad years of
its own (half as large as those of a state) instead of 31. A drift of .3 standard deviations a year
passed as a break in 9 of 80 tables instead of 42. The price is that a change which takes three
years to unfold is called credible in fewer than half of the tables, mostly dated in its middle.

### 5. How well does it work?

Simulated panels (26 units × 16 periods, noise with standard deviation .8) at a nominal 5%, share
of tables called credible **without** an effect: .02 to .03 for 1, 3 or 8 treated units, .03 to
.04 with autocorrelation .7 or staggered dates, 0 to .03 for wandering units. **With** an effect:
2.0 in one unit .84, 1.5 in three units .91, .8 in eight units .78, 1.0 in eight staggered units
.98 (100 tables each). The weak spot is a slow drift of the treated units that has nothing to do
with the policy. A drift of .1 per period passes as credible in .10 of the tables with eight
treated units and in .20 with three, one of .05 in .20, and one of .3 in none of 60.

States given only by a number (30 states × 16 years, eight rows per state and year that share the
state's good and bad years): p ≤ .05 in .06 of 180 tables without an effect; counting the eight
age groups of a state one by one gave .40. Credible without an effect: .05, and .03 when eight new
people are interviewed every year. A true effect of one standard deviation of the noise, in eight
of the states, was found in .83 of 60 tables.

### 6. What the report gets

`artifacts["leads"]` holds one entry per examined pair, the reported one first: `row`, `headline`,
`sentence`, `outcome`, `outcome_scale`, `time`, `unit`, `effect`, `ci`, `checks`; the paths
`times`, `treated`, `expected` (without the policy) and `comparison` (weighted as it was compared,
so that it runs parallel to `expected`); `dates`; the gap by time since the start (`event_time`,
`gap`, `gap_n`); `reassigned_effects` (for two groups how far their gap is from its average in
each period, empty where it takes more periods to tell); and `unit_effects` with the change of
every single unit, treated or not. `artifacts["pairs"]` and `diagnostics["pairs"]` list
the pairs, smallest p-value first (at most 200; `n_pairs` counts all).

What was **not** tested is listed too, in `diagnostics["searched"]`: laws that
`changed_for_everybody`, take-up columns `not_scanned`, and per policy the outcomes it was
`not_compared` with, each with the reason.
