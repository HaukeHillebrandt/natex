# Method card: the exhaustive search (`natex sweep`)

**Modules:** `natex.sweep` (`columns`, `designs`, `breaks`, `did`, `local`, `findings`, `runner`),
figures in `natex.sweep.figures`, pages in `natex.sweep.report`.
**CLI:** `natex sweep TABLES... [--about TEXT] [--rows NAME] [--ignore COL] [--at COL=VALUE=LABEL]`.
**Python:** `natex.sweep.sweep(df, rng=...)`.
**Error rates:** `benchmarks/run_sweep_calibration.py`, results [below](#how-often-it-errs).

## The idea

A natural experiment leaves a mark: something changes abruptly where everything else changes
smoothly. LoRD3 looks for that mark in a treatment that somebody named. The search drops this
requirement. It asks of *every* column whether it changes abruptly at some value of *any*
other column, at some date, or for one group and not for the others. Whether a column is the
treatment or the outcome is decided afterwards, by what changed: a yes/no column that switches
at the cutoff is the treatment, everything else that moves there is an effect.

This works on tables where nobody has recorded a treatment, which is most tables. The price is
the number of questions: hundreds to thousands per table. Nearly all of this card is about
paying that price honestly.

## What is asked

`columns` turns every column into variables that can be compared: dates into decimal years,
"$1,200" into numbers, skewed positive numbers into logarithms, categories and lists in cells
into one yes/no variable per frequent level, and gaps into "is reported". Columns that cannot
be used (free text, constants, row numbers) are listed with the reason. `designs.plan` then
writes down every question:

| Design | Question | Compared with |
|---|---|---|
| `rd` | Does y jump or bend at some value of a measured variable x? | rows on the other side of the value |
| `its` | Does y jump or bend at some date? | the time before |
| `did` | Does the gap between one group and all others jump or bend at some date? | all other groups |
| `policy` | Does y move when units switch a yes/no column on, or off, each at its own date? | units that never switch or switch later |
| `density` | Does the number of rows jump at some value of x? | the neighbouring values |
| `arrivals` | Does the number of new rows per period jump or bend, in total or for a group? | the time before |

Pairs that carry no information are left out and noted: a rounded or rescaled copy of the same
quantity, a group against the column that defines it, a policy as its own effect. Two groups
of questions are asked separately because their cutoffs are known without looking at an
outcome: cutoffs named in advance (`--at`), and *rules*, columns that follow another one
exactly (a grant from 70 points on).

Three things the search cannot see. A cutoff that holds only for a subgroup is found only if
it is still visible among all rows. An instrument is an argument about how something was
assigned, which no table contains: name it for `natex survey --instrument`. And a randomised
column looks like any other column.

## One question, one p-value

`breaks` answers one question about y along x. It cuts x into at most 120 bins with equal
numbers of rows and compares two families of models by BIC: smooth curves (flat, straight,
steep at one end, cubic splines with up to 12 degrees of freedom), and the same curves with a
jump, or a bend, at one of all possible positions:

```text
G = min BIC(smooth curve)  -  min BIC(smooth curve + break at c),  over all curves and all c
```

G is large only if the best broken curve beats the best *unbroken curve of any flexibility*.
That is the difference to a mean shift or a local line, for which every curved relation is
full of breaks.

The p-value comes from data without a break that otherwise look like the real ones: the fitted
curve plus the real residuals with random signs (a wild bootstrap). Data ordered in time get
autocorrelated errors; rows of one unit in a panel flip their sign together; in a single time
series compared along another variable, blocks of neighbouring periods do. On every such data
set the complete search is repeated, so the p-value of the best of a hundred positions is the
p-value of a best-of-a-hundred. Very small p-values are extrapolated with an exponential tail
that is never thinner than that of a likelihood ratio.

Two designs work on a series derived from the data first. For `did` it is the gap between the
group and all other rows, period by period. For `policy` the effect is an average over the
units that switch, each compared with units that had not switched, and the p-value counts how
often a random assignment of the same dates to units gives an effect as large.

Over all questions of the search the Benjamini-Hochberg procedure keeps the expected share of
false alarms among the reported breaks at 5%. Every design gets an equal part of these 5%
(weighted Benjamini-Hochberg; Genovese, Roeder and Wasserman 2006), so that thousands of
questions about groups do not drown the few about dates. Rules, cutoffs named in advance and
policies are corrected as families of their own.

## From a break to a finding

1. **Follow up.** The cutoff was found in one column. All other columns are tested at that
   exact point. Their values played no part in choosing it, so there is no search to pay for.
2. **Compare.** At a date, which groups moved and which did not? The latter become the
   comparison group, and an interrupted time series becomes a difference-in-differences.
3. **Say it once.** If y jumps at x = c, then x also jumps along y, and when one group leaves
   the others, all others leave it. Such mirror images are dropped.
4. **Lead with the outcome.** If a yes/no column flips at the cutoff for at least 40% of the
   rows, the finding is what else changed there; the flip is its reason.
5. **Check and grade.**

| Check | Fails when | Applies to |
|---|---|---|
| sharp | a steep but smooth curve, S-shaped ones included, describes the data as well (`p_sharp` > 0.02) | all but `policy` |
| window | the size or sign depends on how much data around the break is used | all but `policy` |
| placebo cutoffs, dates, groups, assignments | the change is common at places, or for groups, where nothing happened | all |
| held-out halves | a break found in one half of the data is not confirmed in the other half (needed in 60% of the splits) | `rd`, `its`, `did` |
| sorting | the number of rows itself jumps at the cutoff: rows may choose their side | `rd` |
| no single group | without one of the groups or units most of the change is gone | `rd`, `its`, `did`, `policy` |
| other variables, mix of rows | among rows that are alike in another variable, or category, the change is mostly gone | `rd`, `its` |
| parallel before | the gap to the others already changed course before; for `policy`, or where no drift had to be modelled, any drift counts | `did`, `policy` |
| quiet before | an earlier period shows a gap as large as the effect | `policy` |

*Strong*: at least four checks ran, all passed, and there is a comparison. *Moderate*: at most
one failed, or none but there is nothing to compare with. A group that drifts away from the
others at a steady pace has no real comparison (the drift is taken out, but the others do not
show what would have happened), and neither have the months of a single series. *Weak*: two failed, or one that
decides on its own; weak findings appear only in the list "Did not hold up". Two checks decide
on their own. Along a measured variable a break must be sharp, unless the cutoff was known
from another column, because steep curves are far more common than jumps. And in a single time
series a break along another variable must remain when the calendar is held fixed, because any
two drifting series look related.

Sizes and intervals come from local linear fits next to the cutoff with a triangular kernel
and robust standard errors, for `did` from the gap between the groups. They are measured on
the data that located the break, so just above the detection limit they are too large on
average. `held_out_effect` in `findings.json` is the size in halves of the data that were not
used to find it.

## How often it errs

CALIBRATION_TABLE

SCANNER_TABLE

What follows from these numbers:

- A few hundred rows can rarely tell a jump from a steep curve. The search prefers to miss it.
  Name a cutoff you know (`--at`): it needs a fraction of the evidence. The same holds for a
  change in one of several groups, where only the rows of that group speak: an unknown date
  and a trend of its own cost about three quarters of what they could show.
- A date found from the data has a confidence interval. The headline gives the best single
  month, the table in the report gives the interval.
- "Strong" means real, abrupt and not explained by the usual artefacts. It does not mean
  causal. That rests on the assumption printed under every finding, and on knowing what else
  happened at that point.

## Relation to the papers

The search keeps the idea of LoRD3 and SuDDDS (scan everything, calibrate the maximum by
simulation, validate afterwards) and changes what the [audit](../math_audit_final.md) and the
review of version 0.3.0 showed to fail on real tables. The background is chosen among curves of
all shapes instead of one fixed polynomial, so a smooth relation is not a discontinuity. The
p-value covers the choice of background, position, variable and design, not one configuration.
Precision grows with the number of rows, because the window is not a fixed number of
neighbours. LoRD3 remains the only method here for boundaries that depend on several variables
at once; `natex survey` and `natex discover` use it for those.
