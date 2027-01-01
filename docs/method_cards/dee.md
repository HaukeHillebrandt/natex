# Method card — DEE (Debiased Effect Estimation)

**Source:** Jakubowski, Chattopadhyay et al., "Exploiting Discovered Regression Discontinuities
to Debias Conditioned-on-observable Estimators" (JMLR 2023) and its released R/Python repo.
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md) — the audit wins every
conflict with the printed paper. **Modules:** `natex.dee.*` (vknn, gp, noise, bma,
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

1. **Places** where treatment jumps. The survey takes the cutoff of its discontinuity result and
   cuts the rows around it into groups along a second column: the score of 50 among the young, the
   middle-aged, the old. `natex debias` knows no cutoff; it finds places with the LoRD3 scan and
   makes them disjoint (Voronoi–KNN, Algorithm 1). Neither reads `y`.
2. **Measure** the effect at each place from the jumps: `tau_hat_u` by frozen-side 2SLS, HC1.
3. **Compare** with what a learner reads off rows that are alike in the other columns, fitted
   without the rows of the place: `bias_u = cate_obs_u − tau_hat_u`.
4. **Carry over**: one Gaussian-process surface through the errors ("debias": the comparison minus
   its error) and one through the effects themselves ("direct"), mixed by how well each predicts
   places it has not seen.

In `natex survey` this is a check of a discontinuity result, not evidence of its own: it uses the
same jumps.

## Pipeline

```
natex survey                                    natex debias
  the designs of the discontinuity family         honest_experiments: one half of the rows
  one row per person                                finds, the other measures, both ways
  places_along: up to 8 groups along a              lord3_scan (at most 1,000 centers per half)
      second column, around every cutoff            --m-prime best scores, or select_m_prime
  strong_experiments: treatment clearly             voronoi_knn_repair (k′-NN ∩ Voronoi cell)
      jumps (t² ≥ 10)                             balance_filter: no covariate jumps (Holm)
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

* **Which cutoffs.** That of the best design, and every other usable one of the same treatment
  along the same running variable. A rule in several columns (score + need of at least 100) is
  found around one point of its line; here it is followed along the whole line, because the
  treatment has to jump anew at every place.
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
  by a finely measured score that repeats to the last digit, or by an id. Scores of which most lie
  one step apart (points, months of birth, incomes in round sums) repeat among strangers, who stay
  different people.
* **In what rows are alike.** In every column on record, not only the running variables, so that
  the plain comparison is as good as the table allows. Left out, and named in the reason, are the
  columns that jump at the cutoff as well: they may be effects of the treatment. The discontinuity
  family has tested every column there with all rows, and refutes the design when something jumps
  that was declared as settled before; DEE then does not run.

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
from the places. The latter is an assumption no table can test.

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

**Measured rates.** 60 tables each, 2,000 rows unless said. Treatment starts at a cutoff in one of
two columns; 7% on either side break the rule, and an unrecorded trait drives both this and the
outcome, so that the plain difference is 2.7 where the effect is 1, and 1.7 where it is 0. "Before"
is the number the survey reported originally: the debiasing model alone, whatever its weight.

| table | answered | average answer | intervals that contain the truth |
|-------|---------:|---------------:|---------------------------------:|
| effect 1, before (20 tables) | 1.00 | 1.89 | 0.00 |
| effect 0, before (12 tables) | 1.00 | 1.00 | 0.00 |
| effect 1 | 1.00 | 1.05 | 0.97 |
| effect 0 | 0.97 | 0.02 | 1.00 |
| effect 0, 1,000 rows | 0.95 | 0.08 | 1.00 |
| the share treated jumps by 0.61 instead of 0.86, 3,000 rows | 1.00 | 1.02 | 0.98 |
| … by 0.47 | 0.92 | 1.04 | 1.00 |
| ten columns | 0.97 | 1.02 | 0.98 |
| five rows per person, 1,200 people | 0.97 | 1.00 | 1.00 |
| whole-number score | 1.00 | 0.99 | 0.98 |
| three cutoffs in the score | 1.00 | 1.06 | 0.97 |
| the rule holds in one half of the table only | 0.82 | 1.04 | 0.98 |
| the outcome bends along the score (exponential, square, cube, wave; 40 tables each) | 0.95–0.97 | 0.98–1.13 | 0.95–1.00 |
| the effect differs along the second column | 0.98 | 1.05 | 0.98 |
| the confounding differs along the second column | 0.98 | 1.03 | 1.00 |
| a rule in two columns (score + distance; 40 tables) | 1.00 | 0.97 | 1.00 |
| no cutoff, five rows per person, 1,200 people | 0.00 | | |

**When it stays silent.** One cutoff in one column is one place, so a table with a single running
variable needs three cutoffs. A second column that by chance jumps at the cutoff as well (5% of
them) cannot be used either. And three places have to be clear: a jump of 0.86 in the share treated
is from about 600 rows on (93% of tables), one of 0.25 to 0.4 not even with 1,500.

`natex debias` runs with a fixed number of candidates per half (`--m-prime`) unless `--q-null` is
given. It leaves out places where a covariate jumps too, keeps those with a weak jump of the
treatment, counts the clear ones, and warns below three. Its scan cuts between rows, so equal
values of a running variable, like the age in years, are first moved apart by less than half a
step (`Dataset.spread_ties`; see the LoRD3 card). Without that a table of whole numbers had no
place at all.

## Corrected Algorithm 1 (Voronoi–KNN repair)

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

The paper's appendices drift on the bias sign. natex pins, with a regression test
(`test_sign_convention_regression`):

```
bias_u           = cate_obs_u − tau_hat_u        (cate_obs_u: averaged over the rows of place u)
cate_debiased(x) = cate_raw(x) − bias_gp_mean(x)
```

A +3 confound therefore yields bias observations near +3 and a debiased surface near the true
CATE; a flipped convention fails loudly.

## Audit corrections implemented

### Item 7 — Theorem 1 / Lemmas 1–2 (identification-error bound)

The printed Lemma 1 misses cross terms and Lemma 2's step `Z₁ ≤ E[q]` is false. The repaired
route (sphere geometry) gives `E[q²] ≤ 2ρ²`, so the implication carries a **√2 factor** and
holds only along **fixed-shape scaling** of the experiment. natex therefore **never computes
the paper's printed bound**: `experiment_radius` reports each experiment's Z_std radius ρ as a
diagnostic (`DEEResult.diagnostics["radii"]`), and any bound a user forms from it must carry
the √2 factor and the fixed-shape caveat.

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
weak experiments, whose large SE² downweights them in the heteroskedastic GP. The survey leaves
them out beforehand (`strong_experiments`): in the old survey runs 52 to 58% of the experiments were
weak in the harder simulated tables, and together they pulled the answer to the plain comparison.

## Model weighting: buffered stacking replaces softmax-PLP

The paper combines models by softmax of posterior-log-prob scores, including an **unseeded
1-MC "random dist" buffered-LOOCV strategy** (repo risk 8: `np.random.choice` with no seed —
the published 1-MC numbers are not reproducible). natex:

- **default = buffered predictive stacking** (audit §3 adopted): both GPs' hyperparameters are
  refit within spatially buffered folds (train centers within `buffer` of any held-out center
  are excluded; buffer defaults to the median NN distance), and the mixture weight maximizes
  the summed held-out log mixture density on a deterministic 101-point grid over [0, 1] — a
  proper 1-D optimization, not softmax-PLP;
- MLL and closed-form-LOO softmax weights are kept as comparison strategies
  (`weighting="mll" | "loo"`);
- the 1-MC strategy is **not reimplemented** (superseded; a seeded version would still be a
  1-sample estimate of the stacking objective);
- a NaN stacking weight (fewer than 3 usable centers, or no jointly-scored fold) falls back to
  `loo_weights`, with the stacking detail preserved under `detail["stacking_fallback"]`.

The number reported is the one the weights choose, `w · debiased + (1 − w) · direct`; both parts
are listed next to it. The survey used to report the debiasing model alone, also when its weight
was near zero.

## Conventions

- **Features = Z_std**: the scan, the VKNN geometry, the GP inputs and, with a `query`, the
  observational estimator (causal-forest features included) live in the space of the standardized
  forcing columns; query points arrive in raw forcing units and are standardized once via
  `Dataset.standardize` (bitwise consistent with `Z_std`). Without a `query`, as in the survey, the
  estimator learns from all covariates (`Dataset.X`).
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
contrast. On the synthetic constant-bias scenario its debiased error plateaus ≈ 1.25 (vs the
T-learner's 0.49) because the DML functional varies with the region propensities and a smooth
bias GP cannot fully absorb it; the optional-extra test gates on ≥ 40% error reduction rather
than the T-learner's absolute band.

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

1. **Scale**: the simulation-1 replication runs at n = 4000, k = 100, M′ = 40, k′ = 400,
   t_side = 25, 20 seeds (the paper: n = 20,000, k = 200 NN, 200 replications) — CI-viable
   while reproducing the qualitative claim; the harness exposes every knob.
2. **Exact conditional-bias DGP**: the paper's complier-shift calibration is repo code, not
   printed math; `make_dee_synthetic` instead constructs the confound `c` so that the
   conditional-on-observables contrast is exactly `tau(X) + beta(X)` (closed form from the
   complier-type probabilities), making the sampled bias surface the observational bias by
   construction. GP surfaces are one exact anchor-lattice draw kriged to the data points
   (documented in the module).
3. **type_probs default (0.1, 0.4, 0.4, 0.1)** in the benchmark harness: the paper-uniform
   (0.25,)⁴ leaves the local 2SLS too weak at the scaled-down n (calibration table in
   `tests/test_dee_debias.py`); the knob accepts the uniform mix.
4. **No Cattaneo/Kallus R benchmarks**: the paper's comparison arms need rdrobust/rdmulti/grf —
   treated as paper artifacts, not natex features.
5. **Rural-roads application deferred**: no local data (PMGSY microdata is access-controlled);
   candidate future backtest per the phase-3 follow-up style.
6. **M vs M′ notation**: the paper uses both for the candidate count; natex uses `m_prime`
   everywhere, selected either fixed or by `select_m_prime` (count of per-center max-LLRs
   strictly above the fitted-null 95% quantile — the paper's rural-roads rule).
7. **Weighted-BLOOCV mixture weights**: the paper's weighted-BLOOCV scoring drops the mixture
   weights from the predictive density; natex's stacking objective scores the full two-model
   mixture density directly.
8. **Places**: the paper finds and measures places in the same rows. `natex debias` uses halves,
   and the survey places along a cutoff that is known (see above). The benchmark replicates the
   paper and keeps its procedure.
9. **One number for the table**: the paper reports surfaces; natex adds the average over the
   observed rows with a counterpart, because a reader wants to know whether the plain comparison
   can be trusted, and a surface from six places does not say more than that.

### Paper typos absorbed (audit typo list, no code impact)

* **LOOCV σᵢ prose (Codex #31)** — the paper's Gaussian log predictive density uses σᵢ as an
  SD while the prose calls it the predictive variance; natex's noise model states its variance
  scale explicitly (`natex/dee/noise.py` works on log SE², i.e. log variances).
* **Algorithm 2 return type (Codex #34)** — Algorithm 2 inserts `(s_{i,k}, v_{i,k}, LLR)`
  into the candidate list, but Algorithm 1 needs the CENTER `x_i` to form `K[x]` and `V[x]`;
  natex candidates carry both the center index and the member set (`Discovery`).
* **Assumption 4 (Codex #35)** — the printed `E[Y(1)−Y(0)] ⊥ T | X` is ill-typed (the
  left-hand side is an unconditional scalar); the intended assumption is conditional mean
  independence, `E[Y(1)−Y(0) | X, T] = E[Y(1)−Y(0) | X]`, which the bias derivation relies on.
* **Appendix F.2 α_Y → α_B (Codex #36)** — the balance regression for a baseline covariate B
  prints the outcome intercept `α_Y`; it should be `α_B` (or a generic intercept).
