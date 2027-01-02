# Method card — LoRD3 (Local Regression Discontinuity Design Discovery)

**Source:** Herlands, McFowland III, Wilson & Neill, "Automated Local Regression
Discontinuity Design Discovery" (KDD 2018) + thesis ch. 5 (Herlands 2020), which says in a
footnote that it was published as this paper.
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md): the audit wins
every conflict with the printed papers and the released code. **Modules:** `natex.discover`,
`natex.rdd` (roles, search, evidence), `natex.validate` (density, placebo),
`natex.estimate.local2sls`, on the engine of `natex.sweep` (breaks, local). The paper's own
scan: `natex.rdd.lord3`, `natex.scan`, `natex.validate.randomization`. **Backtests:**
`tests/backtests/` (test scores, academic probation, ED visits; run of record in
[docs/status/phase-2.md](../status/phase-2.md)).

## What it does

A rule gives a treatment to everybody beyond some value: a scholarship from 70 points on, a
subsidy from age 65 on. People just below and just above that value are nearly alike, so
what differs between them is the work of the treatment. LoRD3 finds such places without
being told where they are: it searches for values at which a TREATMENT jumps although its
smooth background does not.

`natex discover`, `natex survey` and `natex.discover.discover()` ask four questions in this
order, each with all rows that have the values it needs:

1. **Where does a treatment jump?** Every treatment is searched along every running
   variable, alone and together with others. Declared outcomes are kept away from this
   search, so nothing that happens to them can change what is found.
2. **Could rows have chosen their side?** Then the number of rows jumps there, too.
3. **What else jumps there?** What somebody declared as fixed before the treatment must
   not. Any other column that jumps is only listed: it may be an effect of the treatment,
   and a larger effect must never make a design less credible.
4. **By how much does each outcome jump?** With an interval, and a p-value corrected over
   all outcomes.

Every place gets its own checks and its own effects. The verdict is that of the best place;
the others are listed, so a bad design never hides a good one.

## Which columns take part

| Part | If declared | Else |
|---|---|---|
| treatment | the declared columns | every yes/no column |
| running variable | role `forcing`, searched in addition to the others | every numeric column with at least 6 different values (a usable cutoff needs 10 of them, and 4 on both sides) |
| outcome | the declared columns, always measured | the columns that the intake takes for outcomes, and every yes/no column |
| fixed before the treatment | role `covariate` | none, so nothing can reject a design for this reason, and nothing is held constant |

Not searched, and listed with the reason under `searched.excluded`: declared outcomes; rounded
or rescaled copies of another running variable (two traits that go together only because every
person has several rows are none); and, unless declared as running variable, ids and calendar
time (everything before a date is compared with everything after it, which is the interrupted
time series of `natex sweep`).

A column that counts 1, 2, 3 ... from the first row to the last may be a rank, or the number of
the row in a file that was sorted by treatment. It is searched, but a cutoff along it is
`inconclusive` until somebody declares the column as running variable.

Missing values cost only the rows of the step that needs the column: an outcome known for a
third of the rows is measured on that third. A running variable that is missing in most rows
is searched alone, not together with others; so is one that may only number the rows.

Never reported as an effect or used as a placebo: the treatment in other words (another
coding, another unit, or its amount, which is the same in every untreated row), and columns
that are computed from the running variable, like its logarithm, an age group or the
distance to the cutoff. Their neighbours agree perfectly, so nothing scatters with which a
jump could be compared.

## How a place is found

**Along one variable** (`search_along`): the calibrated scanner of `natex.sweep`. It tries
every cutoff that leaves 3% of the rows (10 to 40) and 4 different values on both sides,
with all rows and a smooth background as flexible as the data ask for. Rows with equal
values stay together, so whole-number scores work. The best cutoff is compared with the
best cutoffs of at least 199 tables drawn from the background, each searched in the same
way. It must also beat the steepest smooth selection: an S-shaped curve from 0 to 100% (for
a dose, from its smallest to its largest value), and a climb from one level to another within
a fifth of the range. The p-value of this comparison (`p_sharp`) is multiplied by the number
of columns tried for the treatment, because the share of the sick can climb steeply along
each of twenty blood values.

Then the rows on both sides of the best cutoff are searched again, even if it was not clear:
pensions that start at 60 for some and at 65 for others are two steps that hide each other. A
cutoff that turns out to have a neighbour is tested once more without the rows beyond it, and
its p-value doubles.

**Few values.** School grades from 1 to 9, or a rule from age 65 on in a table of people from 50
to 66: with fewer than ten different values, or fewer than four on one side, a jump and a slope
look the same. When nothing else is found these places are searched, too, down to two values on
a side, and the answer is `inconclusive` with the place and the reason. A single value on one
side is never named: it is often the zero of everybody without a loan.

**Along several variables together** (`search_across`): this follows the idea of LoRD3, because
only neighbourhoods find a boundary that is oblique (reading plus maths above 120), curved (a
border on a map) or present in one corner only. As in the paper, one calibration covers all
centres, sizes and directions. Different are:

* the statistic: a Gaussian likelihood ratio with one spread per neighbourhood, also for yes/no
  treatments, after a curved surface has been taken out of each neighbourhood (squares, cubes,
  and products for up to four variables). The paper compares two levels, with a spread for every
  row, and has a likelihood of its own for yes/no treatments;
* the background: curves of the running variables and their products, chosen by AICc. The paper
  leaves the choice to the user and lets all columns in;
* the sizes: k, 2k, 4k, ... rows, so that larger tables show smaller jumps. The paper runs over
  all sizes up to a limit;
* the places: random centres, so many that a row lies in about ten neighbourhoods of each size,
  but at least 80 (20 for sizes above 10,000 rows), with twelve directions and the axes. The paper
  puts a neighbourhood around every row, with one plane for each neighbour.

This misses moderate jumps that the paper's recipe signals. But with a straight background the
paper's recipe takes every smooth hump for a cutoff. In 60 tables of 1,000 rows each, a jump from
35 to 65% across an oblique line was found at the right place in 7 by natex and in 27 by the
paper's scan (k = 200), one from 25 to 75% in 46 by natex. A smooth hump without a jump was called a
cutoff in 2 and in 60.

Cutoffs of single variables belong to the background, so a second variable cannot find them again.
Tried are all pairs of up to ten running variables and all variables together. With more than ten,
pairs are formed of the ten that go most with the treatment (a smooth curve in their ranks; the
outcome is never looked at), and the others are named. These searches share 100,000 rows, with at
least 5,000 for each. A larger table is represented by a random sample; the output, the results and
the reports then say how many rows were looked at.

**Columns that were fixed before the treatment** (role `covariate`) are held constant in both
searches: what they say about the treatment, a straight line for each number beside a smooth
surface of the running variables, is taken out first, and the drawn tables are drawn from what is
left. The paper lets every other column into the background; natex only those that somebody
declared, because a column that is a result of the treatment would take a part of its jump away. For
the same reason a column that is only another name for a running variable is left out: an age group
changes exactly where a rule for an age starts, and rows that are neighbours along the age agree in
it. A rule without exception, and a table with fewer than ten rows (or units) for every number held
constant, are searched as they are. The notes of the search name the columns. In 100 simulated
tables of 800 rows, in which such a column drives the amount of the treatment, the right cutoff was
found in 65 with the column held constant and in 4 without. In 100 tables without a cutoff none was
found either way.

**A rule without exception** needs no background: the cutoff, or the straight boundary, is read
off, and p is the chance that treated and untreated rows in random order separate that cleanly.
Such a rule decides every row, so all other places of the same treatment are explained by it. A
rule in several variables keeps only those it needs: the least important one is left out as
long as a straight boundary still sorts every row, so that a rule in three scores does not
swallow the outcome. When a score was rounded after the rule had been applied, the rows at the
cutoff itself are a mixture (69.6 and 70.4 points are both 70 in the file); they are left out,
which the caveats say. When two variables decide the treatment equally well, one may be a
result of it: both are `inconclusive` until one is declared as running variable.

**What counts as one observation.** Ten rows of a firm with one treatment are one firm, not
ten rows, and a row that was copied is still one row. The unit is the declared one, else the
column of names or codes that the treatment follows, in any order of the rows. In a file without
such a column, neighbouring rows with the same treatment and nearly the same position stand in
for the unit, unless the file is merely sorted. Clinics that merely differ in how often
they treat are respected to the degree to which their patients are alike, wherever a
neighbourhood would hold a few clinics only; so are larger units around smaller ones, like
the villages of households. When no column names the units, rows with the same value of the
running variable count as one as soon as they are more alike than chance lets them be: pupils
described by the poverty of their school. The staff of a firm changes a little from year to
year. If its treatment changes, too, a rule may count the staff of the year or the usual
staff: both are tried along one variable, and the p-value doubles; several variables are
searched year by year. When rows are counted, each stays where it was in its year, because
the average of a unit hides the year in which it got over the cutoff; the counts are divided
by how strongly the rows of a unit stick together.

**Correction.** All places that were tested, in all configurations, enter one correction
(Benjamini-Hochberg, 5%). It allows for more doubtful places the more certain ones there are,
so rules that sort every row are left out when the other places are corrected: five age groups
in a table must not help a coin flip through. The p-value of a place comes from its rank
among the drawn tables (+1 rule), or from an exponential tail fitted to them when it is small.
`p_value` is corrected for the search inside one configuration, `p_corrected` for the whole
table.

## The checks

| Question | Speaks against the design | Cannot tell |
|---|---|---|
| Is it a cutoff at all? | a smooth curve describes it as well, or the treatment jump is below √10 = 3.2 times its error: `inconclusive` | |
| Did rows choose their side? (`row_jump`) | the number of rows changes at the cutoff for good, or rows next to it moved across, by possibly more than 25%, and the interval of the ratio leaves out 1: `null` | a doubling would have been missed, or guessed values pile up at a few round numbers |
| Is the running variable a result of the treatment? Asked only when nobody declared it as older. | it numbers the rows in their order; or nothing shows that rows are at least half as common at the cutoff as on both sides of it, so that these may be two groups pushed apart; or the number of rows fits such a shift; or there are fewer than 60 rows; or, for a rule in several columns, two bell-shaped groups with the same averages and spreads in all columns that were searched together could be sorted without exception, too (in more than 5% of 99 drawn tables): `inconclusive`, with the advice to declare it | |
| Is it a place of its own? | the running variable itself changes at a better place of the same treatment, so it is a result of the treatment or of its rule; or the same boundary was found with fewer variables: `null` | |
| Are the two sides alike otherwise? | a column declared as fixed before the treatment jumps (Holm-corrected; the shares of a text column are tested together): `null` | nothing declared, or nothing testable |

The number of rows is compared with a smooth curve through the counts. The curve that fits
best is often too stiff to follow incomes or waiting times around their peak, and would find a
jump in a third of honest tables. The interval of the ratio therefore comes from a curve with
two more degrees of freedom. Beside an empty gap it has no upper end.

"Cannot tell" neither helps nor harms; it is listed under the caveats. All of these can
speak against a design, none can prove it (audit item 6).

## The effects

The place is frozen before any outcome is read. Each outcome gets a straight line on both
sides, triangular weights and a window chosen from the data, among all rows with a value.
The errors come from leaving out one observation, or one unit, at a time (HC3, CR3), and the
side with fewer of them gives the degrees of freedom: with 12 rows below a cutoff and 900
above, the error is only known from the 12. Where rows with the same value are alike and only
their averages count, the averages of a side have at least the error of the rows behind them: a
curve meets three averages exactly, and that shows no error at all. So with ten to twelve values,
four of them on one side, the interval is often very wide. Interval and p-value are corrected for
a bend that straight lines miss. Where the treatment only becomes more likely, `effect_per_treated`
divides the jump of the outcome by that of the treatment, with the Anderson-Rubin interval,
which stays right when the treatment jump is imprecise (audit item 10). The ratio of plain
means (Wald) ignores every trend; it is kept as a diagnostic without an error.

`effect_per_treated` is the effect on those whom the rule moved. It assumes that the rule works only
through the treatment and moved nobody the other way.

Columns declared as fixed before the treatment are held constant for the outcome and for the
treatment (Calonico et al. 2019), which narrows the interval as far as they explain the outcome. The
verdict and the tables say which ones. In simulated tables of 1,000 rows the interval was 28 to 30%
narrower for a column that explains half of the outcome, and 67 to 69% for one that explains nine
tenths. It covered the truth in .955 to .960 of 200 tables, and with 300 rows in .895 to .935. In
600 other tables of 300 rows it was .93 to .94, and the same with the true slopes: the columns are
not the reason.

**Unknown values.** Wages are known for people with a job. A training that gives people a job
changes the mean of the known wages, although nobody's wage has to change. So the share of
rows with a value is tested for a jump at the cutoff first (5%). If it jumps, the interval
allows for the worst case: that the values missing on one side only are the highest, or the
lowest (trimming, Lee 2009). When this can explain the whole jump, the outcome counts as not
measured, and the reason names both shares. In simulated tables with 38% known below and 72%
above, and no change of any wage, an effect was claimed in 0 of 40 with 4000 rows and in 4 of
40 with 1000, where the check itself often sees nothing (without it 29 and 16). Values missing
at random trigger it in 2 to 8% of tables.

No rows are held back for this: on planted effects the intervals cover the truth in 94 to
96% of tables. Whoever wants discovery and estimation on different rows (audit §3) divides
the table with `natex.validate.honest.honest_split`; this search does not do it by itself.

## The verdict

| Status | Means |
|---|---|
| `credible` | a usable place, and an outcome that clearly moved |
| `design` | a usable place, but no measured outcome clearly moved |
| `inconclusive` | could not be judged: too few rows or values, a slope that may be a cutoff, a running variable that may be a result |
| `null` | no treatment jumps, or a check speaks against the place |

## How often it is right

Simulated tables with fixed seeds; "usable" is `credible` or `design`.

| Tables of 600 rows without any cutoff | Called usable |
|---|---|
| coin flips and unrelated numbers (also with 150 rows) | 1 of 180 |
| treatment and illness that become likelier with age, trends in all other columns | 5 of 120 |
| guessed ages, rounded incomes | 2 of 120 |
| patients of 40 clinics that differ in how often they treat, or treated by whole clinics | 1 of 120 |
| every row two or three times; households in villages and pupils in schools, with and without their names | 4 of 360 |
| 30 regions over 20 years with a law that starts at different times | 1 of 60 |
| people who choose the treatment by skill and motivation | 0 of 60 |
| 300 sick and healthy people who differ a lot in 6 or 12 blood values | 2 of 120 |
| trials of 24 to 200 people whose result moves by 3 to 8 standard deviations | 0 of 600 |

Four columns with answers from 1 to 7 beside a lottery: a place is named in 3 of 80 tables, as
`inconclusive`. A rule with and without exceptions along 6 to 9 values, or from age 64 or 65 on
in a table of people from 50 to 66, is named in 99 of 100 tables of 600 or 800 rows.

| Tables of two scores, a treatment and its result, nothing declared: usable at the right place | 300 rows | 1000 rows |
|---|---|---|
| a rule without exception | 95% | 95% |
| treated share jumps by 80 points | 75% | 95% |
| by 50 points | 5% | 85% |
| by 30 points | 0% | 23% |
| by 80 points across an oblique line in two scores | 30% | 97% |
| by 80 points in one corner, or inside a circle | 12%, 7% | 85%, 60% |

A rule for the sum of three scores, among five columns, is found and an effect of one standard
deviation noticed in 5 of 15 tables with 150 rows, 9 of 15 with 200 and 13 of 15 with 400.

| At a known cutoff | 300 rows | 1000 rows |
|---|---|---|
| outcome without an effect reported as moved | 4% | 6% |
| effect of 1 standard deviation found | 53% | 94% |
| 95% interval covers the truth | 94 to 96% | 94 to 96% |
| column fixed before the treatment, wrongly accused | 3% | 4% |
| the same column shifted by 0.5 or 1 standard deviation, noticed | 26%, 76% | 78%, 99% |
| honest rows accused of choosing their side | 1 to 4% | 1 to 6% |
| all rows within a fifth of a standard deviation below moved across, noticed | 100% | 100% |
| half of them moved across, noticed | 75 to 80% | 97 to 100% |

In panels of 200 firms over five years, 2 to 4% of the honest tables are accused; with 500
firms and more it is 1 to 5%. Firms that got over the cutoff are noticed in all of them.

A table of 600 rows takes about a second, one of 100,000 rows with 48 configurations about a minute,
and one of 150,000 rows with only two running variables a minute and a half, because their joint
search then looks at 100,000 rows.

## Where it is weak

* **Very steep smooth selection.** When the chance of treatment climbs from 20 to 80% within
  15% of the range of the only running variable, 12 to 18% of tables get a cutoff; within 10%
  of the range 16% of tables with 300 rows and 47% with 1500. Look at the figure.
* **A treatment that is an amount.** Where it rises gently along the running variable, `p_value` of
  a place is too small: it was at most .05 in 8 to 21% of 200 tables of 400 rows without a cutoff.
  `p_sharp`, the comparison with steep smooth curves, holds back all but 1% of them, and no place is
  usable without it.
* **Small jumps in small tables**, two moderate steps in one variable, and corners need about 1000
  rows. Many are then reported as `inconclusive`: a slope may describe them. Random draws decide
  doubtful places: with another seed, or with the columns in another order, 0 to 3 of 12 tables with
  an oblique cutoff got another verdict.
* **Few units.** A rule for whole schools that raises results by two standard deviations of
  the school means is noticed in 22, 59 and 87% of tables with 40, 80 and 160 schools; with
  fewer than 60 schools only if the running variable is declared (see below).
* **Many variables at once.** The search over all variables together needs more rows with every
  further variable, like the scan of the paper (thesis, Fig 5.5). In 12 tables of 1,000 rows each,
  an oblique line in two of 2, 4, 6 and 8 variables (treated share 10 to 90%) was found in 12, 12,
  10 and 1. So with 1,000 rows and eight variables an empty result of this search says nothing. Every
  pair of up to ten variables is searched by itself as well.
* **Cutoffs that differ between groups** (another threshold in every state) are not found in
  the pooled table. Search each group by itself. `natex sweep` does that for columns with 2 to 12
  groups of at least 100 rows. It also finds a yes/no column that follows a threshold of its own in
  every group without exception, in up to 200 groups.
* **Columns that nobody declared.** An outcome can then be searched as a running variable. The
  check for this needs rows: it doubts an honest rule in all tables with fewer than 60 rows (or
  schools, if whole schools are treated), in up to 31% with 60, 19% with 100 and 6% with 200,
  most when the values are evenly spread and hardly ever when they are bell-shaped. A trial
  whose arms the result just separates passes for a design in 1 to 3% of tables with 60 rows,
  but in half of them (and up to 100 rows) if the result is evenly spread within each arm: that
  looks exactly like a rule. A boundary with exceptions that is only found with all columns
  together also takes undeclared outcomes for running variables, so they are not measured.
  Declaring outcomes, running variables and what was fixed before the treatment settles all
  of this.
* **The row count check** cannot tell in most tables with fewer than 300 rows, and often not
  where values are guessed. If the numbers of rows climb to a sharp point right beside the
  cutoff, it accuses 16% of the honest tables with 300 rows, 30% with 1000 and 39% with 3000.
* **An outcome that itself climbs very steeply** at the cutoff (four standard deviations within
  an eighth of one of the running variable) looks like a jump in 7 to 12% of small tables.
* **Many outcomes.** The correction lets about one in twenty of the outcomes listed as moved be
  chance.

## The paper's own scan

`lord3_scan` with `randomization_test`, `local_2sls` and `wald_estimate` uses the statistic, the
neighbourhoods and the simulation of the paper, with the corrections below. It serves the
replications in `tests/backtests/`, the scan route of `natex debias`, and
`natex discover --design lord3` (with `--degree`, `--coarse`, `--n-coarse`). Of the neighbourhoods
that score above 95% of the drawn tables this command keeps the best one of each place, so that no
two share a row. It checks and measures each of them and gives the plain average of those that pass
their checks. Three things differ from the paper:

* The paper runs over all sizes. `lord3_scan` takes one neighbourhood size k that you choose, and
  with a fixed size more rows do not show smaller jumps.
* The paper averages all neighbourhoods that pass. The command takes one for each place.
* The paper holds all other columns constant when it measures the effect. `local_2sls` holds the
  distance to the cutoff and the columns named in `--covariates` (and not in `--forcing`), because
  any other column may be a result of the treatment.

There is one global model of the treatment, so a wavy background can pass for a cutoff. The
logistic background is shrunk (ridge penalty): without that it would follow a rule without
exceptions exactly, so that every drawn table would be a copy of the data. The price is a gap that
can look like a cutoff when selection is steep.

The scan cuts between rows. Where many rows share a value of the running variable (age in
years, exam marks) there is little to cut, and the cutoff stays hidden. This command and the
scan route of `natex debias` therefore move equal values apart at random, by less than half
a step, so that 14 stays below 15. In Python, call `Dataset.spread_ties` once before
`lord3_scan` and give its copy to every step. A column with fewer than ten different values
stays as it is: its few steps make a smooth rise look like a jump (7 of 40 tables with six
values, 1 of 40 with ten). Places are reported by the recorded value. Where one side of a
place has a single recorded value, 2SLS stays empty and says why: no slope was recorded
there.

### Corrected math (audit items in parentheses)

* **p-values are never "exact"** (item 1): the test draws treatments from a fitted
  background, a parametric bootstrap, and repeats the full scan on each; p = (1 + number of
  drawn maxima at or above the observed one) / (Q + 1).
* **Yes/no treatments are drawn with their own chance p̂** (item 2): the released generator
  thresholds a Gaussian at a uniform draw, whose success probability is not p̂ (about .176
  instead of .1 at p̂ = .1, σ̂ = .3).
* **Placebo tests leave out the running variables and compare intercepts** (item 3): the paper
  tests every column, also the running variable, which differs between the sides by construction, so
  every valid design fails. With plain averages (Eq 5.13) 46% of valid designs also fail on a column
  with a trend; with 2SLS they do not (4.5%). Here both sides have a trend.
* **The frozen side of the cutoff is the instrument** (item 4): `W = T − μ` of Eq 5.14
  removes the exogenous jump and keeps the endogenous residual, so it is inconsistent in the
  paper's own model. That is the instrument for numeric treatments. The one for yes/no treatments
  (Eq 5.15) does not have this fault, but its effect is too large when the smooth background has
  swallowed part of the jump. natex uses neither. The strength of the treatment jump is measured,
  never inferred from a high LLR (item 10).
* **The row count check has a test of its own, an interval and the answer "cannot tell"** (item 6).
  As in the paper, rows are counted across the boundary and can only speak against a design. An
  oblique projection can hide or create jumps in the number of rows.
* **Old outputs are no ground truth** (items 20–24): the released code takes *reverse*
  neighbours for the residual spread of a point (20), drops splits with a pure side (natex
  scores them with the supremum of the likelihood, 21), lets its root search run away when a
  chance is close to 0 or 1 (natex keeps it in a fixed bracket, 22) and puts an absolute
  floor of 1e-6 under the spread (natex scales it with the data, 24). The centre of a
  neighbourhood lies on every candidate boundary and counts as above: signed distance ≥ 0 is
  group 1 (23).
* **Printing errors in the papers**: the exponent of the polynomial term `γ_r x^R` is `x^r`
  (KDD paper and both thesis chapters); the union in Eq 5.18 is an intersection; in Eq 5.21
  (= KDD Eq 21) `Logit` must be the inverse logit, and the multiplier `μᵢ = exp(±ζ/2)` enters
  the linear predictor as `log μᵢ = ±ζ/2`, not as `+μᵢ`. `natex.data.synthetic` implements
  the shift in log-odds.

## Defaults

| Parameter | Default | Meaning |
|---|---|---|
| `k` | 50 | smallest neighbourhood of the search over several variables; the only size of `lord3_scan` |
| `q` | 99 | drawn tables of `lord3_scan`; the other searches draw at least 199, and four times as many when p is small |
| places tested per configuration | up to 18, 6 | along one variable, along several |
| pairs | up to 10 running variables | of more, those that go most with the treatment; all are still searched alone and all together |
| rows of a search over several variables | 100,000 for all of them together, at least 5,000 each | larger tables are represented by a random sample, and the notes say so |
| `max_configs` | no limit | configurations beyond it are listed as `skipped_budget` |
| `degree`, `coarse` | 1, off | `lord3_scan` only |

## Conventions

1. What could not be tested is listed with the reason (`not_tested`, `searched.excluded`,
   `skipped`); its numbers are missing (null in JSON), never 0.
2. One `numpy.random.Generator` flows through every random step, so a run replays bit for
   bit from its seed.
