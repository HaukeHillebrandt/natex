# Does natex find the causal evidence in any table?

A review of version 0.3, and what version 0.4 does about it. December 2026.

**Version 0.3 did not.** It asked one question of a table: does a column of zeros and ones
jump along a continuous number, or in part of a tidy panel? A table without such a column
got seven empty verdicts. Where the question fitted, the scan itself was sound: it found the
cutoff, and its p-value for one configuration was right. The layers around it undid that.
Column names and their order decided verdicts, a larger effect made a design *less*
credible, and in the review's tables of coin flips 58% got a "credible" discontinuity.

**Version 0.4 searches everything first.** `natex sweep` asks of every column whether it
changes abruptly along every other column, over time, or in one group but not in the others,
and it corrects for all the questions it asked. `natex survey` starts with that search, then
lets each method look at the design it knows. The report opens with the figure.

What it still cannot do is at the end, and it matters: a table can show *that* something
changed at a place, rarely *why*.

## The idea was narrower than the goal

| Source | Question it answers | What it leaves to the user |
|---|---|---|
| LoRD3 (Herlands et al., KDD 2018) | Where does this treatment jump along these variables? | which column is the treatment, the running variable, the outcome |
| SuDDDS (Herlands, thesis) | In which part of the panel does this treatment start, and when? | the same, and the unit |
| DEE (Jakubowski et al., JMLR 2023) | How wrong is a plain comparison, judged by many local jumps? | a treatment with many real jumps |
| The goal of natex | Where in this table does anything change that has a cause? | nothing |

The three methods search over *places* for one question that a researcher has already asked.
Version 0.3 wrapped them in a loop over columns. Three things were missing for the goal:

1. **Effects without a treatment column.** Most tables do not record the rule. They show
   deaths that jump at 21, or sales that collapse in one state. Kinks, bunching, breaks in a
   series and gaps in what gets reported were never searched for.
2. **A price for every question.** With 15 configurations the best p-value of a table of
   noise is below .05 more often than not.
3. **A verdict about the effect.** "Credible" meant that the treatment jumps. It did not ask
   whether an outcome moved, whether other things changed at the same place, or whether
   anybody was left to compare with.

## What went wrong, and how often

Four reviewers made 139 findings. A second reviewer checked each with fresh tables: 124 hold
as stated, 15 in part, none was refuted, and 59 came on top. Many share a cause. The rates
below are from the reviewers' tables; the next section has both versions on the same tables.

| Cause | What happened | Now |
|---|---|---|
| Every other column counted as a trait from before the treatment | A real effect failed the placebo test: a scholarship cutoff was "credible" in 7 of 8 tables without an effect, in 4 of 8 with one | Columns that the treatment can have moved are outcomes. Only the others are used to check it |
| The best of many configurations was judged as if it were the only one | 58% of tables of coin flips, 21% of panels with eight random policies | One correction for all questions; the number of questions is in the report |
| Two flat levels were compared, so a slope looks like a jump | Membership that rises and falls smoothly with age: a cutoff in 7 of 7 tables | A smooth curve, however steep, competes with the jump and must lose |
| The window always held 50 rows | With 2,000 rows a rise from 35% to 65% was found in 0 of 6 tables; standard errors never shrank; 50% manipulation was caught in 1 of 25 | Windows grow with the data |
| The roles of columns came from words in their names | `candidate_vote_share` contains "date": a textbook design was lost | Name and values must agree; what is not searched is listed with the reason |
| Whole numbers, words, dates and gaps | Yes/No was no treatment, a score in points failed in the last step, a date column crashed the survey after all the work | Read as what they are |
| The first column was the outcome | Moving a column changed the verdict of five methods | Every outcome is tested, with a correction |
| A policy that is 0 before it starts could not pass its own check | A textbook difference in differences was *always* null, and named the states without the law, with the wrong sign | Rebuilt on the switch itself: who, when, against whom |
| Rows of one person, school or state counted as independent | 40 clinics with ten rows each: significant in 25 of 25 tables of noise; intervals that should cover 95% covered 22% to 77% | Units are found in the table and drawn as a whole |
| Synthetic control compared an average of several states with single states | An effect in 61% of panels without one | Compared with averages of as many states |
| "Credible" for a kink, a pile or an instrument was a formality | Smooth pay curves (55%), bell curves (up to 100%), a random number per state (83%) | Tested against curves, against neighbouring values, and by units |
| Figures and headline came from another configuration than the verdict | The cutoff was missing in the report, 2012 was printed as `2.01e+03` | One finding, its sentence and its figure |

One sentence of the generated paper was untrue: that discovery never reads the outcome. The
survey ran the outcome as a running variable and wrote this next to it. The paper now says
what was done.

## The same tables, before and after

Fresh draws of the reviewers' cases, each put through the whole survey. "Right" is the share
that a perfect method would reach.

RESULTS_TABLE

Published effects are the harder test. In 150 tables that ship with textbooks, told nothing,
natex finds 8 of 13 effects from the literature at the right place, among them a Senate seat
won by a hair (7.3 points in the next election; published 7.4) and deaths at the drinking age
of 21 (4.6 per 100,000; published 4.5). See [benchmarks](../../benchmarks/README.md).

## What it cannot do

- **Say why.** Most sharp patterns in real tables come from how the data were made: a
  definition changed, a form offers round numbers, one source ends and another begins. A
  jump along a measured variable that nothing in the table explains is therefore never graded
  "strong", and neither is anything that rests on one series over time.
- **See a randomised trial.** Nothing in a table says that a coin was flipped. Two groups
  that differ are not evidence, and natex does not report them as such.
- **Name an instrument.** That a lottery moves income only through insurance is knowledge,
  not data. Instruments have to be named.
- **Work without rows near the place.** A few hundred rows rarely tell a jump from a steep
  curve. One treated state in a short panel is found only if somebody names it.
- **Find a rule for one group only**, unless it shows in the pooled data as well.

## Still open

- A pile of rows at a limit that is no round number is only found once somebody names it.
- A boundary across two variables is found at one spot; joining the spots would make it
  sharper.
- Rules that need more than two variables, and changes that take longer than one period, are
  found late or not at all.
