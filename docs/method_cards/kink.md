# Method card — known-cutoff kinks, difference-in-kinks and bunching

## What it does

Three tools look at a point that you name. This card describes all three.

| You ask | You run | You get |
|---|---|---|
| How strong is the effect of a policy whose schedule bends at a known cutoff? | `natex.kink`, `natex kink` | the estimate for one outcome, one cutoff and one bandwidth |
| What changes at this cutoff or date? | `natex survey --cutoff COL=VALUE` | every outcome tested there for a jump and for a bend, with a verdict |
| Do people pile up at this threshold? | `natex survey --threshold COL=VALUE`, `natex.estimate.bunching.excess_mass` | how many rows too many sit there, and whether that is luck |

When you cannot name the point, `natex sweep` searches every column for jumps, bends and piles
and corrects for the search.

`natex.kink` estimates a marginal causal response at a **known cutoff** from a change in
the slope of a policy schedule. It supports sharp and fuzzy regression kink designs (RKD)
and sharp and fuzzy difference-in-kinks designs (DiK). The DiK estimand follows Böckerman,
Jysmä, and Kanninen, *Difference-in-Kinks Design*, IZA DP 18313 (2025):
[paper](https://docs.iza.org/dp18313.pdf). The analyst must supply the policy cutoff, a
bandwidth, and either a known policy-slope contrast (sharp) or the observed policy variable
(fuzzy).

## Estimands and orientation

Let `x = running - cutoff`. For variable `Z`, period `t`, and side `s`, let
`m[Z,t,s]` denote the one-sided derivative of `E[Z | x]` at zero. natex always defines a
kink as **right-minus-left**:

```text
kappa[Z,t] = m[Z,t,right] - m[Z,t,left]
```

The paper's `+`/`-` superscripts are inconsistent across sections, so the implementation
uses side names everywhere. Reversing both numerator and denominator would not change the
ratio, but it would reverse the reported reduced-form and first-stage signs.

| Design | natex estimand |
|---|---|
| Sharp RKD | `kappa[Y] / known_policy_kink` |
| Fuzzy RKD | `kappa[Y] / kappa[policy]` |
| Sharp DiK | `(kappa[Y,post] - kappa[Y,pre]) / known_policy_kink_change` |
| Fuzzy DiK | `(kappa[Y,post] - kappa[Y,pre]) / (kappa[policy,post] - kappa[policy,pre])` |
| Group DiK | as DiK with `group1`/`group0` (a binary group) in place of `post`/`pre` |

**Group DiK** (`group=` / `--group`) is the treated-vs-control variant: the same stacked
estimator contrasts the 1-coded group's kink against the 0-coded group's at one time,
with neutral cell labels `group0_left ... group1_right` and
`extras["dik_contrast"] = "group1_minus_group0"`. It is numerically identical to aliasing
the group indicator as the DiK time variable — the labels, recorded contrast, and caveat
text are what change: a group DiK is a **cross-group contrast**, so identification needs
parallel non-policy slope kinks *across groups* and a *group-stable* marginal response,
not a time-stable one.

The RKD ratio is the marginal average causal response at the cutoff. Under the fuzzy DiK
conditions below, the ratio is a kink-change-weighted marginal response: latent policy types
with larger individual kink changes receive more weight.

## Local-polynomial fit

Within `|x| <= bandwidth`, each side (and each pre/post side for DiK) gets its own
polynomial intercept and coefficients. The weighted objective is the paper's Equation 8:

```text
sum_i K(x_i / bandwidth) * (Z_i - polynomial_cell(x_i))^2
```

The same degree, bandwidth, kernel, donut, rows, and adjustment covariates are used for the
outcome and fuzzy first stage. Internal powers use `x / bandwidth` for conditioning; all
reported slopes are transformed back to the original running-variable units.

- Default degree: local linear (`degree=1`); higher degrees are explicit sensitivity choices.
- Default kernel: triangular; `uniform` and `epanechnikov` are also available.
- Optional `donut` excludes observations closest to the cutoff.
- Numeric covariates enter additively after scaling; constant covariates are dropped and
  counted. Side/period polynomial coefficients remain fully saturated.
- Optional per-observation weights (`weights=` / `--weights`) are multiplied into the
  kernel weights for every fit (outcome, first stage, combined influence). Use
  `1/sigma_i^2` when the outcome carries published standard errors or CIs
  (precision-weighted kink). Weights are fixed known constants: zero-weight rows are
  excluded and counted like zero kernel weights, non-finite weights drop the row, negative
  weights are rejected, and the HC1 `n − k` degrees-of-freedom correction keeps counting
  rows, not effective sample size — rescaling all weights by a constant changes nothing.
- Non-finite rows are dropped only when the requested fit uses that variable. Counts are
  returned in `n_used`, `n_by_cell`, and `extras`.

There is **no automatic DiK bandwidth selector** in the paper, so `bandwidth` is required.
Report estimates over a defensible bandwidth grid, donut sizes, and shifted placebo cutoffs.

## Inference and weak first stages

The paper gives point estimators but does not specify its covariance or weak-denominator
procedure. The following are natex choices:

- HC1 sandwich covariance by default; `hc="hc2"|"hc3"` / `--hc` switches to the
  MacKinnon-White leverage-corrected variants (squared residuals divided by `(1-h)` or
  `(1-h)^2`, unit small-sample factor) on the plain HC path. An observation with leverage
  ~1 makes them undefined and refuses with a reason, never an infinite variance. Critical
  values are `t(n − k)`: rows in the window minus coefficients.
- **Use `hc="hc3"` when the window holds fewer than about 200 rows.** On a straight line
  without a kink, a nominal 5% test rejected (1,500 draws each):

  | Rows | HC1, normal (before) | HC1, t (default now) | HC3, t |
  |---|---|---|---|
  | 60 | 9.9% | 8.1% | 4.3% |
  | 100 | 6.6% | 6.1% | 3.8% |
  | 200 | 7.7% | 7.4% | 6.2% |
  | 400 | 5.5% | 5.3% | 4.6% |

- CR1 cluster-robust covariance when `clusters=` / `--cluster` is supplied, with
  `t(G-1)` critical values. Every local side/period cell must contain at least two clusters.
- HAC (Newey-West/Driscoll-Kraay) covariance when `hac_lags=` / `--hac-lags` is supplied,
  for serially correlated series where the running variable is time: scores are pooled by
  distinct running value (ascending), the meat adds Bartlett-weighted lag cross-products
  over that sequence (a lag is one step in the sorted distinct values, so gaps count as
  adjacent), and critical values are `t(n_time_points - 1)`. `hac_lags=0` reduces exactly
  to CR1 clustered by distinct running value. Mutually exclusive with `clusters=`.
- Every estimate reports `extras["residual_lag1_autocorr"]` (per-cell lag-1
  autocorrelation of per-distinct-running-value mean residuals) and, when it reaches 0.25
  without `hac_lags`, an `extras["autocorrelation_warning"]`.
- Joint outcome-policy sandwich covariance in the fuzzy delta-method standard error,
  evaluated through the combined outcome-minus-ratio-times-policy influence score to avoid
  numerical cancellation.
- First-stage slope contrast, standard error, Wald F, and `weak_first_stage` (`F < 10`, a
  heuristic rather than a design-specific critical value).
- A Fieller confidence set for fuzzy ratios. Its honest shape can be `interval`, `disjoint`,
  `unbounded`, or `empty`; it is never coerced to a finite interval.
- Zero or unidentified denominators produce `NaN`/JSON `null`, never a fabricated `0.0`.
- Cells without residual degrees of freedom fail explicitly instead of returning a zero
  standard error.

The ordinary Wald interval is conventional local-polynomial inference and may retain
**smoothing bias**. Robust bias correction is not implemented; polynomial and bandwidth
sensitivity is part of the required analysis.

**Tiny cells overstate HC1 precision** (issue #56). With 2-3 points in a cell,
leverage near 1 mechanically shrinks squared residuals and HC1's global `n/(n-k)` cannot
compensate: on a 12-point field series with a 3-point right cell, the HC1 z was overstated
~30-50% against independent replications, and the DiK z was heavy-tailed under its own
fitted null (parametric MC `P(|z| >= 3.63) = 0.080` vs the nominal 3.6e-4). Every estimate
therefore warns via `extras["small_cell_warning"]` when any cell has `<= degree+2` points.
House guidance for tiny-n designs: estimate with `hc="hc3"`, and treat a **fixed-cutoff
parametric Monte Carlo** — per-cell fitted linear nulls, re-computing the natex statistic
per replica — as the inference of record, mirroring the placebo-grid rule below.

**HAC is a mitigation, not a certificate.** On short, strongly persistent windows even a
correctly specified HAC covariance stays oversized, because the side-specific local fits
absorb the low-frequency noise before the residual scores ever see it. Null calibration on
AR(1) noise with `rho = 0.75` over 64 time points measured empirical size at nominal 0.05
of ~0.48 for HC1 and still ~0.34 for Newey-West across lags 4-20 (VAR(1) prewhitening:
~0.19). On such series the honest headline inference is the placebo-cutoff calibration
below (`placebo_calibrated_p`), with `hac_lags` as the better-behaved nominal covariance,
or the tests of `natex sweep` and `natex survey`, which model the autocorrelation.

### SE convention

natex applies the HC1 degrees-of-freedom correction **jointly across all cells**: `n − k`
counts every observation and coefficient in the stacked side/period regression, not each
side separately. Cross-checks that fit each side on its own and apply per-side `n − k` will
report SEs roughly 5% larger at n ≈ 50 while matching the point estimate exactly. In the
METR time-horizon cross-validation (uniform kernel, bw = 720), natex and an independent
per-side OLS fit agreed on the kink to 10 decimals (both 0.0067291763) while the SEs were
0.0023236 (joint-cell dof) vs 0.0024334 (per-side dof). This is a convention difference,
not an error; the gap shrinks as cell sizes grow.

## Identification assumptions

### Sharp RKD

1. The non-policy outcome derivative has no kink at the known cutoff.
2. The marginal response to the policy is continuous at the cutoff.
3. The known policy schedule has a nonzero slope kink.

The first condition covers both direct running-variable effects and selection/composition.

### Sharp DiK

1. The post-minus-pre change in the non-policy slope kink is zero (parallel kink trends).
2. The marginal response is continuous across the cutoff and **time-stable**.
3. The known policy kink changes over time. Both policy slopes may change; DiK does not
   require one clean, fixed-slope side.

A stable nuisance kink or level jump is allowed and is the central advantage over a
cross-sectional RKD. Multiple pre-period estimates are a pseudo-test of parallel trends,
not proof of the assumption.

### Fuzzy designs

Fuzzy designs require the analogous conditions within latent policy-schedule types and a
same-sign/monotonicity restriction on individual kink changes. For fuzzy DiK, natex states
an additional **composition-stability** condition: the latent schedule-type distribution at
the cutoff must be stable across periods, or observations must be validly reweighted to a
common distribution.

This extra condition closes a gap in the paper's Proposition 2 proof. The setup permits a
period-specific latent distribution, but the proof takes one expectation of a within-type
post-minus-pre contrast. Interchanging derivatives and expectations separately by period
does not make those two measures equal. Without composition stability, the claimed
same-sign positive weights need not result. The software records this caveat but cannot test
the assumption.

### Time as the running variable

Calendar-time RKD — "did the trend bend at this dated event?" — is a legitimate use of the
estimator but **not** a manipulable-running-variable design: no unit sorts itself across a
date, so density/manipulation arguments give no protection. Identification reduces to a
single untestable assumption: *no co-located slope-changing event* — nothing else may bend
the outcome's expected slope at that exact date. Two practices are therefore mandatory,
not optional:

- **Always run the placebo-kink grid** (`placebo_kinks`), and turn it into the headline
  p with `placebo_calibrated_p(estimate, grid)` — the add-one share of placebo cutoffs at
  least as extreme as the candidate on the `|z|` (or `|estimate|`) scale. Aggregate series
  are serially correlated, HC1/CR1 p-values are oversized there (see the calibration
  numbers above), and the estimator warns via `extras["autocorrelation_warning"]`; pass
  the same `hac_lags` to the grid as to the headline so both use one covariance recipe.
  Name the true cutoff (`placebo_kinks(..., true_cutoff=...)`): a placebo window that
  contains the true kink sees that kink. With a bend of 0.3 standard deviations per step in
  120 steps, 25% of the placebo dates "rejected"; 9% did once every window kept to its own
  side, the same share as without any bend.
  A date near the start or end of the data also needs its name there. It has few readings on
  one side, so its `z` is far noisier than at a date with a full window: in 240 months of
  pure noise 44, 24 and 12% of the series passed at 5% with 4, 8 and 24 months from the date
  on. The grid then holds the placebo dates a second time with no more readings on a side
  than the true cutoff has there (`grid.short`), and `placebo_calibrated_p` returns the
  larger of the two p-values: 4 to 5% passed. The rank only asks whether the date stands out
  from the others, and in a smooth curve one date is always bent the most: of 40 series that
  grow by 22% a year, 39 passed with a date five years before the end, but only one in logs.
  `natex survey --cutoff` also asks whether the series bends there at all (below).
  **Use at least 19 placebo positions**: with N evaluable
  placebos the calibrated p cannot go below `min_attainable_p = 1/(N+1)`, so a 7-placebo
  grid bottoms out at 0.125 and "0 of 7 reject" is the floor of the test, not evidence
  at the 5% level. When several series, dates or bandwidths are tried, correct the
  calibrated p-values for that as well. Read the grid as separating **bend existence** from **date
  attribution**: a significant kink at the true cutoff plus significant kinks at shifted
  cutoffs means the series bends over an era, not at the event. In the Epoch field pass,
  the METR time-horizon kink was positive in 8/8 bandwidth-donut cells, yet pre-side
  placebos at −270/−180/−90 days also rejected: an era bend, reported as "reasoning-era
  slope doubling", not "o1-preview caused it". GPQA-diamond had 0/7 placebo rejections,
  which under this rule is a calibrated p of 0.125 — not date-localized at the 5% level.
- **Placebo rejections are a size diagnostic, not a power certificate.** The share of
  shifted cutoffs at which the nominal test rejects (`empirical_size`) measures how often
  HC1/CR1 rejects where nothing happened on this series; it is NOT evidence that the test
  would have detected a bend at the candidate date. A series that rejects at 4 of 7
  shifted cutoffs and reads null at the event is telling you the nominal inference is
  oversized there — the same fact the capex pre-period placebos revealed — not that the
  null at the event is well powered. Argue power from the minimum detectable kink at the
  cutoff (about 1.96 x the headline standard error against the slope change the claim
  implies), never from rejections elsewhere.
- **Run a sibling-series falsification** only as a composition check: an aggregate or
  related series that should NOT bend if the candidate bend is specific to the claimed
  mechanism, read on the same placebo-calibrated footing as the headline.

With a dummy unit denominator (`--policy-kink 1.0`), tau is a descriptive slope change in
outcome units per day, not a marginal causal response to a measured policy variable; label
it as such. A worked example of all of the above is the Epoch case study:
[docs/case_studies/epoch-kinks.md](../case_studies/epoch-kinks.md).

## What the survey asks at a named cutoff

The kink family of `natex survey` does not fit two straight lines and trust the angle
between them. For every cutoff you name it asks the calibrated tests of `natex sweep`: does
the **level** of an outcome jump there, and does its **trend** bend there? A policy date in a
time series is answered by the same two questions (an interrupted time series).

- **Every outcome counts**, 0/1 columns included, whatever the order of the columns.
- **A month may be written as a number.** 2012.5 means July 2012 and begins with the reading of
  July, although 1 July is 2012.4973.
- **Amounts that spread over many sizes** are compared as logarithms, and the reason then says
  "on a log scale". If they scatter by the same amount where they are low and where they are
  high, they stay in units: a level that rises from 3 to 30 has no reason to be a logarithm.
- **The background may be curved.** A smooth curve has no bend, so growth that levels off is
  not called a kink.
- **Neighbouring readings resemble each other.** Along time the test models that. Evenly
  spaced readings count as time even when the column is called `index` or `fy`.
- **Many rows of one unit are not many units.** Rows are clustered by the panel unit. With
  fewer than 20 units the family says `inconclusive`.
- **One correction** (Benjamini-Hochberg) covers all outcomes, cutoffs and both questions.
- **Several cutoffs in one column** are told apart: each is judged on the rows between its
  neighbours.
- **Small tables need a clearer change.** With fewer than 50 rows, or fewer than 20 different
  values of a measured running variable, chance alone gets below 5% in up to 10% of tables.
  There a change takes a corrected p of 0.01, and what lies between is `inconclusive`.
- **Tiny tables cannot tell.** A series needs 20 readings, 10 on either side, and any other table
  40 rows; below that the verdict is `inconclusive`. Fewer than 20 rows are not tested at all.

A clear change at the point becomes `credible` only if none of this speaks against it:

| Check | Verdict when it fails |
|---|---|
| The outcome does not break more clearly somewhere else (1.5% of the range is close enough, for two bends one reading) | `null`, with the place of the clearer break. `inconclusive` if that place describes the outcome hardly better than the named point (by less than 6 in BIC): then nobody can tell which of the two it was |
| A bend is not just the shadow of a jump at the same point, or the reverse | `null` |
| The number of rows does not jump at the cutoff, neither for good nor because rows close to it moved to the other side (measured variables only) | `null`: rows may have chosen their side. With too few rows to notice, the reason says so |
| The change is not one at a date: whatever grows over the years passes every value at some date, so a reform moves the outcome along prices or incomes too | `null`, with the date |
| No column that is neither outcome nor policy changes there and takes the change with it | `null`, with its name |
| A bend stands out from the rest of the curve: at 95% of the other points, on both sides, the trend changes by at most half of it. Where a rise turns into a fall, or the reverse, by at most a fifth, because every smooth hump is sharpest at its top. Where a policy column bends at the same point, half is enough for a turn too | `inconclusive`: nothing ties it to that value or date |
| The interval of a bend excludes zero | `inconclusive` |
| The trend clearly differs on the two sides, but the test of a bend does not pass | `inconclusive`: bend or curve, these rows cannot tell. The reason says how often a smooth curve looks like that. `null` if more often than not, as for growth that speeds up smoothly. The two slopes in the reason, and the lines in the figure, are then those of straight lines through all rows on either side |
| The checks of the sweep (other bandwidths, placebo cutoffs, held-out half, and more) | `null` when two or more fail; one failure is reported with the verdict |

**The size of a bend.** Two straight lines next to the cutoff measure it badly: a background too
gently curved to notice moves their slopes by more than their own error. The family (like
`natex sweep`) takes the size from the smooth curve with a bend that describes the data best. The
interval holds every size that leaves an ordinary smooth curve once that bend is taken out. It
held the true size in 96 of 100 cases on average over 24 settings (rows, months, autocorrelated
months, ten rows per person, ages, shares; straight and curved), in 76 in the worst, shares on a
curved background. The interval of two straight lines held it in 3 to 65 of 100 on curved ones.

**The policy variable.** A column that follows the running variable exactly (a benefit
schedule, an age limit) is the policy itself and never an outcome: in at most ten steps, or along
at most ten straight lines. Both columns may be rounded, also after the benefit was computed.
Along time a rule must fit to the last digit, because with one reading per date a few lines
describe any smooth series, population say, once it is rounded. There all months count as equally
long, so a fee that rises by 10 every month is a straight line. What an exact rule does at the
cutoff is read off, not estimated. It may change a little beside it, because a limit of 60 can
mean "above 60". Then the reason says where, if rows are on the wrong side. If only recipients
have an amount, what counts is who has one.

The change of the policy at the cutoff is the first stage. When policy and outcome both bend,
the effect of one unit of the policy is the bend of the outcome over the bend of the policy, the
ratio of the RKD above, but with both bends measured as just described and in units of the
running variable. For an exact rule its interval is that of the outcome's bend, divided; for a
noisy policy it is a Fieller interval. In 320 tables of benefits with a cap (straight and
curved, exact and noisy) it was reported 209 times and held the true effect in 203 of them.
When the policy bends but no outcome clearly moves, the verdict is `design`. When the column
declared as treatment shows no change at the cutoff, nothing says that the change in the outcome
is its effect, and the verdict is `null`. When a noisy policy bends there hardly more than
elsewhere (a dose that rises and falls smoothly), the verdict is `inconclusive`.

**What is held fixed.** Never the policy: that the change is gone among people with the same
benefit speaks for the benefit, not against it. Another outcome that takes the change with it
is named but does not count as a failed check, because the policy may have caused both. When
you declare outcomes, every column that you do not declare counts as a description of the
rows. Declare all results of the policy as outcomes.

The family tests all rows together. If the policy applies to one group only, use
`natex kink --design dik --group COL`.

How often is it wrong? Of tables in which nothing happens at the named point, `credible` came out
in (before, up to 100%)

- 2 of 1,140 tables of 19 kinds: straight, curved, saturating and exponential relations, wages by
  experience, autocorrelated series, random walks and panels, 60 each;
- 3 of 450 tables of 15 more kinds, 30 each: seasons, weekdays, ages, shares, counts, ratings,
  heavy tails, gaps, panels with common shocks;
- 9 of 840 series that grow smoothly from near zero, at most 2 of 30 in one of 28 settings;
- 0 of 160 series whose level jumps 6 or 12 months before or after the named date;
- 0 to 4% where the named point is the top of a hump (25 each);
- 0 to 5% of series of 24 to 60 readings, and 3 to 7% if they rise like an S and are steepest
  exactly at the named date (60 to 100 each);
- 0 to 1% with 10 to 16 different values, and 0.5 to 2.5% in surveys of 12 to 18 years that each
  have a shock of their own (80 and 200 each).

How often does it find a real change? (60 tables each unless noted)

| Planted change | `credible` |
|---|---|
| Jump of 1 standard deviation, 1,000 people | 100% |
| Jump of 2 standard deviations, 40 / 100 people | 42 / 75% |
| Jump of 3 standard deviations, 24 / 30 / 40 / 60 readings in a series | 57 / 80 / 60 / 87% |
| Jump of 5 standard deviations, 24 / 30 / 40 / 60 / 120 readings | 93 / 100 / 95 / 98 / 100% |
| Bend of 1 standard deviation per reading, 24 / 30 / 40 / 60 readings (200 each) / 120 readings | 6 / 11 / 52 / 89 / 100% |
| Bend of 0.3 standard deviations per month, 60 (200) / 120 months | 26 / 98% |
| Bend of 0.06 standard deviations per unit over a range of 100, 1,000 people | 48% |
| Claims bend where the benefit is capped: 1.3 standard deviations per 10% of the wage range, 2,000 people (40 tables) | 95% |
| The same with realistic wages: 1.6 standard deviations per 1,000 of wage, 1,500 people (40 tables) | 45%, and 50% `design` |

Small bends need many rows, and a short series rarely proves one, because a smooth curve can
imitate it. Most of what is missed is then `inconclusive`, not `null`: 80% of the bends in 24
readings, 73% of those in 30 readings, 64% of the small ones in 60 months, 48% of the small ones
among 1,000 people. The straight lines used before found more of the bends in short series (66%
at 40 months), but they also called smooth growth a kink in 31 to 53% of series.

## Bunching: do people pile up at a threshold?

People who gain from staying on one side of a threshold move there, and too many rows sit at
or next to it (Saez 2010; Chetty, Friedman, Olsen and Pistaferri 2011; Kleven and Waseem
2013). `excess_mass(values, threshold, rng)` counts them.

1. **Bins** start at the threshold, so none mixes both sides. They are whole multiples of
   the measuring unit, so none holds more ages or round amounts than another. Where many
   prices end in .99, the unit is the one in which that ending repeats.
2. **The counts** `c` are turned into `z = 2 sqrt(c + 3/8)`, which chance moves by about one
   everywhere.
3. **A smooth curve** is fitted to the bins outside a window around the threshold: at most 20
   bins on either side, complexity chosen by BIC. The extra rows must stand out both when the
   curve may step at the threshold and when it may not, so a lasting drop is no pile.
4. **The excess** is the number of rows in the window minus the number on the curve,
   `B = sum(c - c_curve)`. It is looked for on both sides, below, and above; in narrow and
   wide windows; with narrow and wide bins. The p-value comes from 499 histograms without a
   pile and a repetition of that whole search in each, times two for the two bin widths. They
   are drawn around a curve with at most four terms through all bins, the window included, with
   the scatter of the bins outside. So the top of a hump does not count as a pile.
5. **Round numbers.** When most extra rows share one value, it is compared with at least five
   others that are as round (all multiples of 5,000, say) or end alike (49.99 and 59.99). What
   counts is how many rows are at the value for each row around it. Being rounder than its
   neighbours is not evidence. The other values come from all of the data, also when `within`
   (`bunching_window` in the survey) narrows the range of the curve.
6. **Other focal values.** A pile at one value farther away, such as 40 hours a week for a
   limit at 35, belongs to that value. Its rows are set aside, and the reason names it.

The result also says how far people moved. With `h` rows per unit of `x` on the curve at the
threshold `t`, the extra rows are the people of a stretch of `response = B / h`. If the
incentive changes from keeping `1 - t0` to keeping `1 - t1` of one more unit, pass
`kink=log((1 - t0) / (1 - t1))` and get the elasticity `(response / t) / kink`. Piles fed from
the values next to the threshold were measured at 96 to 101% of the rows that moved, and the
95% interval held the true number in 97 to 100% of the draws (6 settings, 60 draws each).

In `natex survey --threshold COL=VALUE` the family asks a second question, corrected
together with the first: does the number of rows **jump** at the threshold and stay
different? The verdicts:

- `credible`: a pile. The reason says how many rows too many, where, how wide, what share of
  all rows, and how it compares with other round values and other places.
- `design`: a lasting jump without a pile. The rows on the two sides were selected
  differently. That is not bunching, but a warning for every comparison across the threshold.
- `null`: neither, or a pile as clear exists at more than 10% of the other places.
- `inconclusive`: fewer than 50 rows, fewer than 15 different values (ratings from 1 to 5), or
  a threshold too close to the edge of the data.

Measured where nothing happens at the threshold (100 columns each, 23 distributions, among
them bell curves, incomes, heavy tails, firm sizes, ages, hours, scores, prices that end in .99
and money rounded to 1,000s, 5,000s or 10,000s): `credible` in 0 to 5%, `design` in 0 to 2%.
One shape is an exception. A narrow hump whose top is exactly at the threshold, on top of a wide
distribution, is a pile for anybody who only counts rows: 34% `credible`. When the number of
rows drops for good by 30% at the threshold, the verdict is `design` in 82% and `credible` in 3%.

| Planted (60 columns each) | `credible` | `design` |
|---|---|---|
| 4 to 6% of 1,500 to 5,000 rows, around the threshold, just below it or exactly at it | 92 to 100% | 0% |
| 40% / 60% of the rows just above a notch moved below it (1,500 / 3,000 rows) | 97 / 82% | 3 / 18% |
| 10% of 3,000 rows, spread over half a standard deviation below the threshold | 37% | 63% |
| 5% more rows at 50,000 where 40% of all incomes are rounded to 5,000s | 100% | 0% |
| The same where 30% are rounded to 10,000s, without / with a window of 5,000 | 10 / 98% | 0% |

In the last row the piles at the other multiples of 10,000 count as scatter of the bins unless a
window keeps them out of the curve.

Nobody has to name the threshold: `find_pile(values, rng)` tries all round values, corrects
for their number, and calls only narrow piles a pile. `natex sweep` asks it of every measured
column ([how often it errs](sweep.md)).

Limits: each row must be one person or firm, not a count of them. A pile that is wider than
about a third of the data on one side of the threshold looks like the shape of the
distribution and is missed. A pile says that people respond to the threshold, not why.

## API

```python
from natex import difference_in_kinks, regression_kink

rkd = regression_kink(
    y,
    running,
    policy_kink=-0.4,       # omit and pass treatment=policy for fuzzy RKD
    cutoff=0.0,
    bandwidth=1500.0,
)

dik = difference_in_kinks(
    y,
    running,
    post=time >= 2011,
    treatment=policy,      # or policy_kink_change=-1.0 for sharp DiK
    cutoff=0.0,
    bandwidth=1500.0,
    clusters=person_id,
)
print(dik.tau, dik.ci, dik.fieller_kind, dik.first_stage_F)

from natex.estimate.bunching import excess_mass

e = excess_mass(income, 50_000, rng)
print(e.excess, e.ci, e.p_value, e.side, e.response, e.reason)
# for a figure: e.edges, e.observed, e.expected (the curve) and e.window (left out of it)
```

CLI equivalents write NaN-clean `out/kink.json`; an undefined core estimate is still
written for diagnosis and then returns a nonzero process status:

```bash
natex kink data.csv --design rkd --outcome y --running score \
  --policy-kink -0.4 --cutoff 0 --bandwidth 1500 --out out/

natex kink panel.csv --design dik --outcome y --running score \
  --treatment policy --time year --t0 2011 --bandwidth 1500 \
  --cluster person_id --out out/

natex kink groups.csv --design dik --outcome capex --running quarter \
  --group big4 --policy-kink-change 1.0 --bandwidth 8 --hac-lags 4 --out out/
```

## Diagnostics the estimator does and does not provide

Every successful result reports the cell-specific outcome slopes, fuzzy policy slopes,
pre/post kinks, effective cell counts, design rank, row loss, covariance choice, first-stage
strength, and ratio confidence sets. These are computation diagnostics, not assumption
certification.

The paper's validation battery (Figures A2-A4, Table A3) is callable from `natex.kink`:

```python
from natex.kink import (
    covariate_kinks,       # predetermined covariates as placebo outcomes (Fig. A4 B-D)
    density_kink_difference,  # binned pre/post density-difference kink test (Fig. A4 A)
    event_study_kinks,     # per-period kinks relative to a base period (Fig. A2 D)
    placebo_calibrated_p,  # add-one placebo-calibrated p for the headline contrast
    placebo_kinks,         # shifted placebo cutoffs with empirical size (Fig. A3 C)
    sensitivity_grid,      # bandwidth-by-donut re-estimation grid (Fig. A3 A-B)
)
```

All but `placebo_calibrated_p` reuse the estimator's right-minus-left reduced-form contrast
and NaN-never-0.0 row handling, and accept the same `hac_lags` passthrough as the estimator.
The density test defaults to a degree-2 bin regression because the paper's degree-13
specification over-rejects under the null in calibration; the Table A3 spec is available via
`degree=13`. These grids are falsification evidence — passing them does not certify the
identifying assumptions, and a joint pretrend test, CLI flags, and report/paper bundle
integration remain follow-ups.

Under the `plot` extra, `natex.report.figures.kink_fit_plot` renders the estimation-window
scatter, the two-sided kernel-weighted local-linear fits, the dashed pre-trend continuation
past the cutoff, and an optional tau/se annotation from a `KinkEstimate`.
