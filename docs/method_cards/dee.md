# Method card — DEE (Discover-Estimate-Extrapolate)

**Source:** Jakubowski, Somanchi, McFowland III and Neill, "Exploiting Discovered Regression
Discontinuities to Debias Conditioned-on-observable Estimators" (JMLR 2023) and its released
R/Python repo.
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — the audit wins every
conflict with the printed paper. **Modules:** `natex.dee.*` (cutoffs, checks, vknn, gp, noise, bma,
observational, debias; optional `forest`, `gp_torch`), `natex.survey.families.dee`,
`natex.data.synthetic_dee`.
**Benchmark:** `benchmarks/run_dee_sim.py` (scaled simulation-1 replication; run of record in
[docs/status/phase-4.md](../status/phase-4.md)); CI-small slice in
`tests/test_dee_benchmarks_small.py`.

## What it does

People with a grant earn more than people like them without one. That can be the grant, or
something nobody recorded, such as ambition. Where a rule makes the grant jump, say at a score of
50, ambition does not jump, so the jump in income shows the effect of the grant alone. The gap
between the two answers is the error of the plain comparison at that place. With several such
places DEE draws a smooth surface through the errors and subtracts it from the comparison
everywhere else.

1. **Places** where treatment jumps. The survey takes every clear cutoff of its discontinuity
   result, `natex debias` those of the same search, and both cut the rows around each of them into
   groups along a second column: the score of 50 among the young, the middle-aged, the old. With one
   of the options `--k`, `--degree`, `--m-prime`, `--q-null`, `--k-prime` or `--t-side` the command
   finds its places with the LoRD3 scan of the paper instead and makes them disjoint (Voronoi–KNN,
   Algorithm 1). Neither reads `y`.
2. **Measure** the effect at each place from the jumps: `tau_hat_u` by frozen-side 2SLS, HC1.
3. **Compare** with what a learner reads off rows that are alike in the other columns, fitted
   without the rows of the place: `bias_u = cate_obs_u − tau_hat_u`.
4. **Carry over**: one Gaussian-process surface through the errors ("debias": the comparison minus
   its error) and one through the effects themselves ("direct"), mixed by how well each predicts
   places it has not seen. At a cutoff the error may jump, because other people are treated on its
   two sides; every row is then corrected by the error of its own side.

In `natex survey` this is a check of a discontinuity result, not evidence of its own: it uses the
same jumps.

## Pipeline

```
natex survey                                    natex debias
  the designs of the discontinuity family         the designs of natex discover
      └──────────────────────┬──────────────────────────┘
  pool: every clear cutoff of the treatment; each row serves the nearest; one row per person
  places_along: up to 8 groups along a second column, around every cutoff
  strong_experiments: treatment clearly jumps (t² ≥ 10)
      │                                           check_places: neither the number of rows nor
      │                                             any other column jumps there (Holm), nor
      │                                             along the whole cutoff
      │                                           with --m-prime, --q-null, ...: instead one row
      │                                             per person and the places of
      │                                             honest_experiments (lord3_scan, select_m_prime,
      │                                             voronoi_knn_repair); check_places counts all
      │                                             rows along the column in which the treatment
      │                                             changes, and tests the places that passed once
      │                                             more together
      └──────────────────────┬──────────────────────────┘   up to here y at most sets the width
                             ▼
experiment_effects: frozen-side 2SLS, HC1 ──► tau_hat_u, SE_u
experiment_crossfit_cate (audit 9): leave-experiment-out comparison, averaged over the
      │   rows of the place ──► bias_u = cate_obs_u − tau_hat_u   (pinned sign convention)
      ▼
smooth_noise (stage 1): chi-square model of SE², plus the luck in the jump of treatment
      ▼
HeteroskedasticGP × 2: bias surface (model A) + direct surface (model B)
model weights: buffered predictive stacking (default) | LOO | MLL softmax
      ▼
query points: cate_raw − bias_gp = cate_debiased;  direct GP;  audit-8 mixture, variances only
average_effect(): the mixture averaged over the rows with a counterpart, with its interval
```

One caller-supplied `numpy.random.Generator` drives every stochastic step (the halves, the row kept
of each person, cross-fit folds, estimator seeds, GP restarts, stacking folds); identical seed ⇒
identical output. Failures propagate NaN, never 0.0.

## The places of the survey

The check used to search for places of its own, with neighbourhoods of 50 rows in one half of the
table. That finds only jumps that 50 rows can show: with 3,000 rows and a share treated that jumps
by 0.61 it answered 14% of tables, with 0.47 none, and with five or more columns none at all, since
the 50 nearest rows along five columns lie far apart. The discontinuity family has found the cutoff
already, with all rows. A cutoff is one number on which all rows agree, so the rows at a place
along it were not picked for a lucky jump, and halves are not needed.

* **Which cutoffs.** Those of all usable designs of the same treatment, whatever column they lie in.
  A row measures at the cutoff to which it is nearest (in standard deviations), so no row counts
  twice. A cutoff in the score shows the effect at one score only; a cutoff in the age crosses all
  scores and shows it at the others. In 40 tables of 6,000 rows with an effect that rises along the
  column of the best cutoff (average 0.93), that cutoff alone gave 1.47 and was right in 12 of 38
  tables; together with a cutoff in a second column the answer was 1.05, and right in 36 of 38. A
  rule in several columns (score + need of at least 100) is found around one point of its line; here
  it is followed along the whole line, because the treatment has to jump anew at every place. A line
  that runs across one of its columns alone is a cutoff in that column, pooled with the others
  there: two cutoffs in a column hide each other, and the search then sees one of them only beside a
  second column.
* **Which not.** The page names every usable cutoff that is left out, and why: its column itself
  changes at another cutoff, or the other way round; its column goes along with that of another one
  (correlation above 0.9); more than a tenth of the rows do not report it; rows with the same value
  are one observation there, like the pupils of a school at a cutoff in the size of the school; or
  it is only just clear (p above 0.001 after the correction) and no clear one lies in its column (if
  none is clear, the best is used). The search lets one in twenty of the places it names be chance,
  and at such a place the effect looks like the plain comparison. Of 22 tables with ten columns 2
  had one; without it their answers go from 1.38 (0.51 to 2.25) and 1.08 (0.31 to 1.85) to 1.07
  (0.82 to 1.32) and 0.83 (0.55 to 1.10), where the truth is 1.
* **Which second column.** Of the running variables that the treatment leaves alone, the one that
  tells most about who is treated beyond the score. There the plain comparison may go wrong in
  different ways, which is what the places are to show. Rows with a gap in it are lost. A column
  that nine in ten rows report comes first, then one that half of them report. With three in ten
  gaps in the only such column the check now answers 0.92 to 1.00 of tables instead of none, right
  on average also when the gaps depend on the grant or the outcome (12 tables each).
* **How many places.** At most eight of equal size, more than three only with 200 rows each, and no
  more than the jump of the treatment can carry (`t²` of 20 per place). In smaller groups a jump
  shows only where luck makes it large, and the same luck is in the outcome.
* **How wide.** Only as far as the outcome follows straight lines: 0.7 of the widest window without
  a visible bend (`natex.sweep.local.pick_bandwidth`, the window of the discontinuity estimates).
  Straight lines through all rows made −1.3 of a true effect of 1 when the outcome rose with the
  cube of the score.
* **One row per person.** Five visits of a patient whose treatment never changes are one
  observation. Otherwise the comparison "without the rows of the place" has seen the same people,
  and the interval contained the truth in 40% of tables. People are recognised by the declared unit,
  by a finely measured score that repeats to the last digit, or by an id, in whatever order the rows
  are listed. Scores of which most lie one step apart (points, months of birth, incomes in round
  sums and their logarithms) repeat among strangers, who stay different people. The page and the
  command say how many rows are left. The scan route of `natex debias` keeps one row per person,
  too.
* **In what rows are alike.** In every column on record, not only the running variables, so that
  the plain comparison is as good as the table allows. Left out, and named in the reason, are the
  columns that jump at the cutoff as well: they may be effects of the treatment. If one is not, it
  may be what moves the outcome, and the page says that, too. Left out as well is a column that only
  tells on which side of the cutoff a row lies, like "eligible": nothing can be compared in it, and
  the page names it, because it may stand for a second benefit from the same point on. Names, ids
  and whatever is computed from the running variable are left out silently. The discontinuity family
  has tested every column there with all rows, and refutes the design when something jumps that was
  declared as settled before; DEE then does not run. `natex debias` is stricter: it uses no cutoff
  along which another column jumps, until `--covariates` leaves that column out.
* **Do separate cutoffs agree?** The page and the command list the effect at every place and at
  every cutoff, and test whether they differ by more than chance (Cochran's Q). With a single effect
  the test between cutoffs called them different in 5 of 122 tables. A difference means that the
  effect depends on where a row lies, or that something else changes at one of the cutoffs. The test
  is weak: cutoffs whose effects differ by 0.6 were told apart in 10 of 28 tables. With a single
  cutoff its places are compared: they were called different in 37 of 691 tables with one effect,
  and in 44 of 48 where the effect rises by half per standard deviation of the second column.

## Halves, for places that a scan has found

The scan keeps, of thousands of splits, those where treatment happens to differ most. For the rows
that made this choice, luck is part of the jump. People who break the rule do so for a reason, so
the same luck is in the outcome, and the local effect drifts back to the plain comparison it is
meant to correct: measured in the rows that found it, it kept 25 to 45% of the confounding in
simulations; measured in fresh rows, 5%. `honest_experiments` therefore finds places in one half of
the rows and measures them in the other, and the other way round, so every row still measures once.
Each half finds much the same places, so a place counts once (`VKNNResult.n_places`: the larger
number of the two halves). `select_m_prime` (`--q-null`) keeps the places whose score is above what
the best score reaches in 95% of scans of tables without any jump.

Discoveries can be handed to `dee_debias` as they are (the paper's procedure, used in
`benchmarks/run_dee_sim.py`); they keep this error.

## The interval

Three things were missing, and each made the interval too narrow:

* **The level of a surface is estimated.** The posterior took the fitted constant mean as known, so
  with flat surfaces its standard deviation was close to zero: with 6 places and a constant truth
  the 95% interval covered it in 0.37 of tables. Now the uncertainty of the mean is part of every
  variance (ordinary kriging), and it covers in 0.97.
* **Luck in the first stage looks like precision.** A treatment jump that is large by chance pulls
  the effect to the plain comparison and makes its standard error small. The noise model counts this
  (`4/t²`, see item 9), which halved the error that was left after measuring in fresh rows.
* **A handful of places says little about how much places differ.** `average_effect()` uses the t
  distribution with one degree of freedom less than there are experiments.

The average is taken over at most 500 observed rows **with a counterpart** (`comparable_rows`: a
tree on one half of the rows forms groups that are alike in the columns; a group has counterparts
when 2% to 98% of its rows in the other half are treated). Where the columns settle who is treated,
nobody is left to compare with, but a learner answers all the same. A lattice of 8 points per column
was 32,768 points for five columns, and their covariance matrix 8.6 GB. Only variances are computed;
`HeteroskedasticGP.average` gives the variance of an average without storing the matrix.

What the interval leaves out: the error of the learner itself, and whether the correction holds far
from the places. Only a second cutoff in another column can test the latter. When all places lie
along one cutoff, nothing shows whether the effect, or the error of the plain comparison, depends on
the running variable itself, and the page and the command say so. With a cutoff one standard
deviation off the middle, the interval was right in 23 of 30 tables when the effect rises by 0.6 per
standard deviation, and in 14 of 24 when the confounding grows by half of its size per standard
deviation.

**The error may jump at the cutoff.** Below it only those are treated who break the rule, above it
only those are untreated who break it, so the plain comparison may be wrong by different amounts on
the two sides. A smooth surface of errors cannot follow that. The learner is therefore told on which
side a row lies, the surface goes through the middle between the two errors, and every row is
corrected by the error of its own side. In 30 tables each, of 12,000 rows and with a true effect of
1, this turned 1.27 (right in 22) into 1.01 (right in all) and 0.89 (right in 24) into 1.04 (right
in all); in 30 other tables each the intervals were right in 25 of 29 and 28 of 28. The page names
both errors where a regression shows that they clearly differ (in all 127 such tables, and in 6 of
835 others), and none for a side on which nobody, or everybody, is treated. A scan of the paper
knows no whole cutoff, so there both sides still share one error, and the command says so.

**Whose effect.** A jump shows the effect for those who follow the rule. The paper assumes that it
is the same for everybody alike in the columns (its Assumption 4). Where half decline and those
who gain most accept, the two differ: the interval contained the effect for those who follow the
rule (1.33 on average) in 14 of 15 tables, and the effect for all (1.00) in 9. Part of the gap to
the plain comparison is then a gain of those who took the treatment, not another cause.

## What the survey concludes

| verdict | when |
|---------|------|
| `design` | the check could be computed. The reason gives the plain difference, the corrected effect with its interval, and what follows for the plain comparison. It is never `credible`: it reuses the jumps of the discontinuity result |
| `inconclusive` | the treatment clearly jumps at fewer than 3 places; it is not on or off; fewer than a third of the rows have a counterpart (a rule without exceptions); no outcome in the table |
| `skipped` | the discontinuity family found nothing usable |

The family takes the designs of the discontinuity result (`artifacts["rdd"]`: `ds`, `designs`) and
searches nothing itself. Every outcome is answered, with intervals that hold for all of them
together; with more than 10, those that move most clearly at the cutoff. Tables beyond 20,000 rows
are sampled. The computation needs numpy only, and 1 to 2 seconds for an outcome.

**Measured rates.** Up to 90 tables each, 2,000 rows unless said. Treatment starts at a cutoff in
one of two columns; 7% on either side break the rule, and an unrecorded trait drives both this and
the outcome, so that the plain difference is 2.7 where the effect is 1, and 1.7 where it is 0.
"Before" is the number the survey reported originally: the debiasing model alone, whatever its
weight. Of the 16 tables with an effect of 1 that got no answer now, 8 lost the cutoff because the
number of rows jumps there by chance, and 8 the second column because that jumps there by chance; in
all 1,071 sound tables that were measured, these two tests cost 4% and 5% of the answers.

| table | answered | average answer | intervals that contain the truth |
|-------|---------:|---------------:|---------------------------------:|
| effect 1, before (20 tables) | 1.00 | 1.89 | 0.00 |
| effect 0, before (12 tables) | 1.00 | 1.00 | 0.00 |
| effect 1 | 74 of 90 | 1.03 | 71 of 74 |
| effect 0 | 72 of 88 | 0.02 | 69 of 72 |
| effect 0, 1,000 rows | 50 of 60 | 0.02 | 49 of 50 |
| the share treated jumps by 0.61 instead of 0.86, 3,000 rows | 14 of 14 | 1.00 | 14 of 14 |
| … by 0.47 | 36 of 41 | 1.03 | 36 of 36 |
| ten columns | 22 of 22 | 1.00 | 22 of 22 |
| five rows per person, 1,200 people | 31 of 33 | 0.97 | 31 of 31 |
| points from 0 to 100 and ages in whole years, some missing, and a town, 3,000 rows | 88 of 90 | 1.01 | 86 of 88 |
| three cutoffs in the score, 3,000 rows | 53 of 55 | 1.02 | 49 of 53 |
| the rule holds in one half of the table only | 15 of 27 | 1.06 | 15 of 15 |
| the outcome swings along the score and bends along the distance, 4,000 rows | 83 of 90 | 1.03 | 82 of 83 |
| the effect differs along the second column | 48 of 60 | 1.03 | 47 of 48 |
| the confounding differs along the second column | 47 of 60 | 1.02 | 45 of 47 |
| a rule in two columns (score + distance) | 26 of 27 | 1.00 | 26 of 26 |
| no cutoff, five rows per person, 1,200 people | 0 of 60 | | |
| cutoffs in two columns, 6,000 rows; the effect rises along the first column (0.93 on average) | 68 of 70 | 1.03 | 65 of 68 |
| a rule in two columns and a cutoff in a third, 6,000 rows | 53 of 54 | 1.05 | 50 of 53 |
| the plain comparison is wrong by 3.1 just below the cutoff and right just above it, 12,000 rows | 69 of 70 | 1.04 | 65 of 69 |
| the same, and the cutoff lies below the middle of the score | 58 of 60 | 1.01 | 58 of 58 |

**When it stays silent.** One cutoff in one column is one place, so a table with a single running
variable needs three cutoffs. A second column that by chance jumps at the cutoff as well (5% of
them) cannot be used either. And three places have to be clear: a jump of 0.86 in the share treated
is from about 600 rows on (93% of tables), one of 0.25 to 0.4 not even with 1,500.

**`natex debias`** takes its places from the calibrated search of `natex discover`. The scan of the
paper with a fixed number of candidates, its default before, took steep smooth rises for jumps
and answered all of 66 tables without any cutoff. At every place the command tests whether the
number of rows jumps and whether another column jumps, leaves out the places that fail, counts them
and those that could not be tested, and gives a reason instead of an answer when fewer than three
are left. A column is compared only as far from the cutoff as it follows straight lines, because one
that bends seems to jump otherwise. A cutoff counts for nothing when most of its places fail, or
when another column jumps along the whole of it: a small jump is missed at single places. If that
column is a result of the treatment, `--covariates` leaves it out.

In tables of 3,000 rows with an effect of 1 and a plain comparison of 3.5 to 3.8 it answered 28 of
36 tables when the share treated jumps by 0.47 (right in all), 35 of 40 at 0.61 (right in all) and
38 of 40 at 0.77 (right in all). It answered none of 120 smooth tables, none of 80 in which 40% or
80% of the rows just below the cutoff had moved above it, none of 40 in which another trait jumps by
1.5 standard deviations, 3 of 40 at half a standard deviation, and 16 of 40 at 0.3: so small a jump
is often missed, and the answer was then 0.3 too high.

Any option of the scan (`--k`, `--degree`, `--m-prime`, `--q-null`, `--k-prime`, `--t-side`) takes
the places from the scan instead: one half of the rows finds them for the other (50 rows, degree 1,
19 replicas; the paper takes 200 rows and degree 4). It answered none of 40 smooth tables either
(`--m-prime 25`). It follows borders with bends and corners, but it is weaker. Its places hold few
rows, so luck in who is treated is a good part of the jump that is measured, and draws the answer
towards the plain comparison: in 45 sound tables with a jump of 0.77 and `--m-prime 25` it answered
39, 0.35 too high where the plain comparison was 2.8 too high, and the interval was right in 37.
Small places also miss other columns that jump, so those that passed are tested once more together.
And they miss a jump in the number of rows, so all rows of the table are counted along the column in
which the treatment of the place changes. Without that the scan route answered 26 of 45 tables in
which 80% of the rows just below the cutoff had moved above it, 1.5 too high, and now none. A rule
in two columns at once is not counted along one of them; there the command says that it could not
tell. The scan cuts between rows, so equal values of a running variable, like the age in years, are
first moved apart by less than half a step (`Dataset.spread_ties`; see the LoRD3 card).

## Algorithm 1 as printed (Voronoi–KNN repair)

Forward-stepwise over LLR-ranked candidates: tentatively add a candidate, reassign every
accepted center's members to its k′-NN ball ∩ Voronoi cell (over accepted centers only,
distances in Z_std), accept iff **every** accepted center keeps ≥ `t_side` members on both
sides of its frozen hyperplane. Two real code fixes vs the paper's repo (audit §3; repo
risks 1–3):

- **the first candidate is thresholded like every other** — the repo installed it unchecked;
- **all inputs are explicit** (`dataset, discoveries, m_prime, k_prime, t_side`) — the repo's
  `get_voroni_knn_...` ignored its `train_data` argument and read a global `df`.

Also: the projected centroid is the **direct orthogonal projection**
`centroid − ((centroid − Z_std[center])·n̂)n̂` — deterministic, replacing the repo's unseeded
random Gram–Schmidt basis (the rotation was mathematically basis-independent but consumed
unseeded RNG). Ties: signed distance ≥ 0 ⇒ group 1 (audit 23, same as the scan); Voronoi
ownership ties go to the earlier-accepted center. The audit's "recompute index sets after
recentering" suggestion was **rejected** — the projection leaves the separating hyperplane
unchanged, so index sets are invariant. Index sets are computed **once** and passed by object
to every later stage (repo risk 4: the repo's step 4 re-ran VKNN and silently truncated on row
mismatch).

## Pinned sign convention (Codex #30)

The main text and Appendix D of the paper use opposite signs for the bias. natex pins that of
Appendix D, with a regression test (`test_sign_convention_regression`):

```
bias_u           = cate_obs_u − tau_hat_u        (cate_obs_u: averaged over the rows of place u)
cate_debiased(x) = cate_raw(x) − bias_gp_mean(x)
```

A +3 confound therefore yields bias observations near +3 and a debiased surface near the true
CATE; a flipped convention fails loudly.

## Audit corrections implemented

### Item 7 — Theorem 1 / Lemmas 1–2 (why the neighbours of a left-out place are left out, too)

Theorem 1 explains why the neighbours of a left-out place must be left out too when the two surfaces
are compared. One step of Lemma 2 (`Z₁ ≤ E[q]`) is false but can be repaired (`E[q²] ≤ 2ρ²`), and
the best buffer is √2 times the printed one. Lemma 1 is exact for evenly spread places. The theorem
says nothing about the error of an effect; the radii that natex reports
(`DEEResult.diagnostics["radii"]`) only describe how large the places are. Neither the paper nor
natex takes its buffer from the formula: the paper takes it from the distances of rows to their
nearest place, natex from the distances between neighbouring places (their median).

### Item 8 — mixture posterior

The rural-roads code drew an independent model indicator per prediction point, destroying
between-model covariance (aggregate CIs far too narrow). natex (`dee/bma.py`):

- analytic mixture covariance `w Σ_a + (1−w) Σ_b + w(1−w)(μ_a−μ_b)(μ_a−μ_b)ᵀ`; the pipeline needs
  its diagonal only, and `average_effect()` applies the same formula to the two models' averages;
- sampling draws **one Bernoulli(w) model label per posterior draw**, then the whole draw from
  that component.

Model A's posterior is the bias posterior shifted by `cate_raw` — the observational
estimator's own uncertainty is not modeled (paper behavior, documented).

### Item 9 — same-data correlation and estimated noise

Fitting the observational estimator on the rows that produced the local-IV effects correlates
the two stages and contaminates the bias observations. Repairs:

- **experiment-level cross-fitting** (`experiment_crossfit_cate`): experiments are rng-assigned
  to folds; each experiment's effect is predicted by a model whose training rows exclude
  every fold-mate experiment's members — in particular its own (poisoned-member leak test). The
  prediction is averaged over the rows of the experiment. The center lies on the boundary, where a
  smooth learner is at its worst: read there, a fifth of the confounding stayed in the corrected
  surface; read over the rows, a tenth.
- **SE² are estimated, never known**: the 2SLS SEs are HC1 (the repo used classical iid vcov —
  repo risk 7) and enter the GPs only through the stage-1 **chi-square measurement model**
  (`smooth_noise`: `log SE²` debiased by `ψ(df/2) − log(df/2)` with known variance `ψ₁(df/2)`,
  smoothed by the exact GP, back-transformed with a data-scaled floor). Audit §3 adopted this
  hierarchical form — a Normal likelihood plus a measurement model on SE², not both a t
  likelihood and a latent variance.
- **the luck in the treatment jump is part of the measurement model** (an extension of the audit's
  form): the effect is a ratio of two jumps, so `log SE²` moves by `−2 log jump`, and a jump with
  the t statistic `t` adds the variance `4/t²` (delta method) to `ψ₁(df/2)`. Places with `t² < 10`,
  where this approximation fails, take no part in the smoothing and keep their own SE².

### Item 10 — first-stage relevance after repair

Every experiment carries `first_stage_t` / `weak_instrument` diagnostics. `dee_debias` **keeps**
weak experiments, whose large SE² downweights them in the heteroskedastic GP. The survey and
`natex debias` leave them out beforehand (`strong_experiments`): in the old survey runs 52 to 58% of
the experiments were weak in the harder simulated tables, and together they pulled the answer to the
plain comparison.

## Model weighting: buffered stacking replaces softmax-PLP

The paper scores each surface by itself, by its marginal likelihood or by how well it predicts
left-out places, and turns the scores into weights (softmax). With a buffer around the left-out
place it has two such scores: a quick one with one random buffer per place (1-MC), and an exact
one, which it uses for the road data. The released code draws the random buffer without a seed
(repo risk 8), so the published 1-MC numbers are not reproducible. natex:

- **default = buffered predictive stacking** (audit §3 adopted): both GPs' hyperparameters are
  refit within spatially buffered folds (train centers within `buffer` of any held-out center
  are excluded; buffer defaults to the median NN distance), and the mixture weight maximizes
  the summed held-out log mixture density on a deterministic 101-point grid over [0, 1] — a
  proper 1-D optimization, not softmax-PLP;
- MLL and closed-form-LOO softmax weights are kept as comparison strategies
  (`weighting="mll" | "loo"`);
- the two buffered scores of the paper are **not reimplemented**: buffered stacking takes their
  place;
- a NaN stacking weight (fewer than 3 usable centers, or no jointly-scored fold) falls back to
  `loo_weights`, with the stacking detail preserved under `detail["stacking_fallback"]`.

The number reported is the one the weights choose, `w · debiased + (1 − w) · direct`; both parts
are listed next to it. The survey used to report the debiasing model alone, also when its weight
was near zero.

## Conventions

- **Features = Z_std**: the scan, the VKNN geometry, the GP inputs and, with a `query`, the
  observational estimator (causal-forest features included) live in the space of the standardized
  forcing columns; query points arrive in raw forcing units and are standardized once via
  `Dataset.standardize` (bitwise consistent with `Z_std`). Without a `query`, as for the average
  effect in the survey and in `natex debias`, the estimator learns from all covariates
  (`Dataset.X`).
* **Columns of the effect map.** Both surfaces depend on all forcing columns, in the survey and by
  default in `natex debias` on the columns of the cutoffs and those that tell the places apart. The
  paper maps roads by longitude and latitude only and assumes that the effect does not depend on the
  population that decided about them (Assumption 5). `natex debias --map COLUMNS`
  (`dee_debias(over=...)`) does the same for the effect and for the error of the plain comparison,
  and prints the assumption. Where it holds, the interval is narrower (by 12% in 30 tables); where
  it is wrong, the average is off and nothing in the table shows it.
- Aggregation across experiments assumes **disjointness by construction** (VKNN). The audit's
  alternative — influence-function-based aggregation that tolerates overlap — was considered
  and **deferred**: disjointness is the simple default and the repair already enforces it.
- Discovery (scan + VKNN + strength and balance filter) never reads `y`; a permuted outcome leaves
  the repaired experiments bitwise identical (`test_discovery_stages_are_y_blind`), and so do the
  places along a cutoff (`test_places_lie_side_by_side_along_the_cutoff`). How far a place reaches
  in the survey does depend on how the outcome bends, as every discontinuity window does.
- Degenerate pipelines (< 3 usable experiments) return NaN GP-derived outputs with
  `diagnostics["reason"]` — never 0.0.

## Observational estimator layer

`ObservationalEstimator` is a 2-method protocol (`fit(X, T, y)`, `predict_cate(Xq)`):

| Estimator | Deps | Treatments | Notes |
|-----------|------|-----------|-------|
| `TLearner` (default) | core (sklearn) | binary only | two HistGradientBoostingRegressors, CATE = μ̂₁ − μ̂₀; estimates the conditional contrast; as accurate as the exact boosting used before, 0.5 s instead of 7.7 s for 20,000 rows |
| `CausalForestEstimator` (`natex.dee.forest`) | `natex[ml]` (econml) | binary + continuous | `CausalForestDML`; serial by default for bitwise determinism (`n_jobs=-1` opt-in); `n_estimators` must be divisible by econml's `subforest_size` (4) |

**Estimand caveat** (documented deviation, calibrated in `tests/test_dee_optional.py`): the
DML forest estimates an orthogonalized residual-on-residual functional, not the conditional
contrast. On the synthetic constant-bias scenario its debiased error plateaus ≈ 1.25, because the
DML functional varies with the region propensities and a smooth bias GP cannot fully absorb it.
That was measured in July 2026, before the scan scored both orientations of a plane. The T-learner
had 0.49 then and 1.18 right after (`tests/test_dee_debias.py`). Both tests ask for an error below
1.5. The one for the forest also asks for an error at least 40% below that of the plain comparison.

## GP backends

The pipeline, the survey and the CLI use the exact numpy/scipy `HeteroskedasticGP` (`dee/gp.py`)
— DEE surfaces live on tens of centers, so O(|U|³) is trivial (spec §10 small-N defaults) — and
need no extra. Its bounds, restarts and jitter are relative to the spread of the data, so the units
of the outcome do not matter. For your own use at scale, `natex[gp]` adds
`TorchHeteroskedasticGP` (`dee/gp_torch.py`) with the identical
`fit/posterior/log_marginal_likelihood` surface for scale: FixedNoiseGaussianLikelihood + RBF,
fit via **`fit_gpytorch_mll`** — the maintained API, not the removed `fit_gpytorch_model` that
broke the paper's repo on modern stacks (repo risk 9). `fit_gpytorch_mll` is a **botorch** API,
so the `gp` extra includes botorch. Posterior parity with the numpy backend at fixed shared
hyperparameters is analytic (tested at atol 1e-3; observed ~1e-8, float64). It takes the fitted mean
as known, so its intervals are too narrow in the way described under "The interval".

## Deviations from the paper / repo (investigated, not silently dropped)

1. **Scale**: the simulation-1 replication runs at n = 4000, k = 100, degree 1, 40 candidates,
   k′ = 400, t_side = 25 and 20 seeds, with surfaces of variance 1, noise .5 and cutoffs 1/3 and
   2/3. The paper has n = 20,000, k = 200, degree 4, 400 candidates, k′ = 1,000, t = 30 and 50
   repetitions, with variance 5, noise 1 and cutoffs .25 and .65. In the run of record the mixture
   beats the plain comparison in all four settings, and each surface alone in three of them. In the
   paper, whose plain comparison is a causal forest, both surfaces and all mixtures do so in all
   four (its Figure 3).
2. **Exact conditional-bias DGP**: the paper prints group shifts (Appendix D.1) that make the bias
   exactly `beta(x)` for its own group shares. `make_dee_synthetic` uses another formula, which
   holds for any shares: it constructs the confound `c` so that the
   conditional-on-observables contrast is exactly `tau(X) + beta(X)` (closed form from the
   complier-type probabilities), making the sampled bias surface the observational bias by
   construction. GP surfaces are one exact anchor-lattice draw kriged to the data points
   (documented in the module).
3. **Default group shares**: the paper has .1/.4/.4/.1, and the benchmark uses them. The default
   of `make_dee_synthetic` is (0.25,)⁴. It leaves the local 2SLS too weak at the scaled-down n
   (see `tests/test_dee_debias.py`).
4. **No Cattaneo/Kallus R benchmarks**: the paper's comparison arms need rdrobust/rdmulti/grf —
   treated as paper artifacts, not natex features.
5. **Rural-roads application not repeated yet**: the replication data of Asher and Novosad are on
   OpenICPSR, like the data of several natex backtests.
6. **M and M′**: in the paper M counts the candidates and M′ the places left after the repair.
   natex's `m_prime` is the paper's M, either fixed or chosen by `select_m_prime` (count of
   per-center max-LLRs strictly above the fitted-null 95% quantile — the paper's rule for the
   road data).
7. **One weight for the mixture**: the paper scores each surface by itself and turns the scores
   into weights. natex looks for the weight with which the mixture predicts left-out places best.
   The printed sum of the weighted BLOOCV has its weights; only its upper limit is a slip (M − 1
   for M′ − 1).
8. **Places**: the paper finds and measures places in the same rows. The survey and `natex debias`
   use places along cutoffs that the calibrated search has found with all rows; the scan route of
   `natex debias` uses halves (see above). The paper tests every neighbourhood for a jump in the
   number of rows or in the covariates before it measures; natex tests the whole cutoff, and the
   command every place as well.
   Places of a scan belong to no cutoff, so those that passed are taken together instead, and the
   rows are counted along one column of the whole table. The benchmark replicates the paper and
   keeps its procedure.
9. **One number for the table**: the paper reports surfaces and, for the road data, averages with
   intervals. natex leads with the average, taken over the observed rows with a counterpart,
   because a reader wants to know whether the plain comparison can be trusted, and a surface from
   six places does not say more than that.

### Paper typos absorbed (audit typo list, no code impact)

* **LOOCV σᵢ prose (Codex #31)** — the paper's Gaussian log predictive density uses σᵢ as an
  SD while the prose calls it the predictive variance; natex's noise model states its variance
  scale explicitly (`natex/dee/noise.py` works on log SE², i.e. log variances).
* **Algorithm 2 return type (Codex #34)** — Algorithm 2 inserts `(s_{i,k}, v_{i,k}, LLR)`
  into the candidate list, but Algorithm 1 needs the CENTER `x_i` to form `K[x]` and `V[x]`;
  natex candidates carry both the center index and the member set (`Discovery`).
* **Assumption 4 (Codex #35)** — the assumption itself is stated correctly, as conditional mean
  independence of the compliance type G: `E[Y(1)−Y(0) | X, G] = E[Y(1)−Y(0) | X]`. Only the
  shorthand in the sentence after it and in Section 6.1, `E[Y(1)−Y(0)] ⊥ T | X`, is ill-typed
  (the left-hand side is an unconditional scalar). It means
  `E[Y(1)−Y(0) | X, T] = E[Y(1)−Y(0) | X]`, which the bias derivation relies on.
* **Appendix F.2 α_Y → α_B (Codex #36)** — the balance regression for a baseline covariate B
  prints the outcome intercept `α_Y`; it should be `α_B` (or a generic intercept).
