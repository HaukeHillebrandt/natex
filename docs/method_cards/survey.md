# Method card — one-command survey (`natex survey`)

**Modules:** `natex.survey` (`registry`, `applicability`, `runner`, `families/`, `figures`,
`drawings`, `report`); the search is `natex.sweep`, the page `natex.report.page`.
**CLI:** `natex survey CSV [--context ...] [--backend ...] [--seed N] [--treatment COL]
[--outcome COL ...] [--time COL --unit COL] [--cutoff COL=VALUE ...] [--threshold COL=VALUE ...]
[--instrument COL ...] [--workers N] [--out DIR]`.
**Skill:** [skills/natex-survey](../../skills/natex-survey/SKILL.md).
**Governing math:** [docs/math_audit_final.md](../math_audit_final.md): the audit wins every
conflict. **Plan of record:** [docs/plans/phase-survey.md](../plans/phase-survey.md).

Fixed family order: `rdd, did, kink, iv, sc, bunching, dee`

## What it does

One command takes a table, searches everything in it for causal evidence, and then asks each
of seven methods for a verdict. It writes one page that leads with figures.

```
table
  │
  ▼
read once             natex.intake.study: dates and numbers in text, what every column is,
  │                   which could be treatments, outcomes, running variables; heuristics
  │                   offline, or an analyst (agent or LLM)
  ▼
search                natex.sweep: every column along every date and measured column, for all
  │                   rows and each group. Its findings open the page, figure first
  ▼
which methods fit     requirements of each family, checked against what was read and declared;
  │                   an analyst with a stated reason may overrule them, and that is recorded
  ▼
seven verdicts        rdd → did → kink → iv → sc → bunching → dee; each on its own, so an
  │                   error in one is reported and the others go on
  ▼
figures and report    survey.json and report.md always, report.html with the report extra
```

The survey layer computes no statistic. `survey()` needs a `numpy.random.Generator` and splits
it once, before anything runs: one stream per family and one for the search. So a family that
does not run changes nothing for the others, and the same seed gives the same `survey.json`
(except for `created`).

## The verdicts

| Status | Means |
|---|---|
| `credible` | a usable natural experiment, and an outcome that clearly moved |
| `design` | a usable natural experiment, but no measured outcome clearly moved |
| `null` | tested: no usable natural experiment here, or a check speaks against it |
| `inconclusive` | could not be tested properly, so this says nothing either way |
| `needs_input` | has to be told where to look: a cutoff, a threshold, an instrument |
| `skipped` | does not fit this table, an analyst turned it off, or (DEE) there is nothing to check |
| `failed` | stopped with an error, which is quoted; the other families are not affected |

What each family asks before it says `credible`; the numbers behind these rules, with their
measured error rates, are in the card of each method:

| Family | `credible` needs | Card |
|---|---|---|
| rdd | a treatment that jumps somewhere, after correction for every place tried; no sign that rows chose their side; nothing declared as fixed that jumps as well; an outcome that jumps | [lord3](lord3.md) |
| did | units that took up a policy and others that did not; an outcome that left the path of the others, judged by re-assigning the policy among the units; no drift before | [suddds](suddds.md) |
| kink | a jump or bend of an outcome at a point you named, not at a clearer break elsewhere; no pile of rows on one side; along time, a bend that a smooth curve cannot describe | [kink](kink.md) |
| iv | instruments you named that clearly move the treatment and no other column; an outcome that moved, with an interval that holds for weak instruments | [iv_sc](iv_sc.md) |
| sc | a mix of other units that followed the treated ones well before, and a gap larger than almost all gaps of units treated only on paper (p ≤ 0.10, because few units allow no smaller p) | [iv_sc](iv_sc.md) |
| bunching | more rows at a threshold you named than the rest of the distribution and other round values explain. A lasting jump in the number of rows is a `design`: a warning, not bunching | [kink](kink.md) |
| dee | never `credible`: it checks the discontinuity result and says how far the plain comparison of treated and untreated rows is off | [dee](dee.md) |

`null` is never "no effect": a small table can miss a large one. `inconclusive` is neither for
nor against.

## Which methods run

Each family registers its requirements (`natex.survey.registry`). They read the profile of the
table and what was declared, never the data themselves. A missing cutoff, threshold or
instrument gives `needs_input`; any other missing requirement gives `skipped`, with the reason.

With `--backend agent` or an LLM, the `method_applicability` task lets an analyst turn families
on or off, name cutoffs, thresholds and instruments, and choose a treated unit and start date
for synthetic control. Whatever was overruled is recorded with both opinions and the reason. A
hint must name an existing column of numbers or dates, otherwise it is dropped and listed. What
you declare on the command line always wins.

Hints choose questions, never statistics: no backend computes, changes or drops a number, and
one and the same test gives the same result with and without an analyst. But what is tested may
differ, and with it the correction for the number of tests. `--context` reaches an analyst
only; with the default backend nobody reads it, and the page says so.

DEE runs after a `credible` or `design` verdict of rdd, along every clear cutoff of the best
place's treatment. Without one it is `skipped`.

## Coverage

The search plan only decides what comes first. The rdd family asks where every yes/no column
jumps along every measured column, alone and together with others (`role_space`); did reads
every policy recorded in the table and tests it on every outcome. `coverage` in `survey.json`
says how many configurations were scanned, failed, invalid or beyond the budget
(`--max-configs`), and lists the columns that were left out with the reason. The families put
every outcome they measured into `diagnostics`; for rdd, `effects_by_outcome` has the clearest
place for each outcome.

The page also names columns that were not used or read in a special way (text that holds
numbers, an id, a copy of another column) and advice of an analyst that could not be followed.

## What the page shows

1. The findings of the search: a figure, then a paragraph, strongest first.
2. One line per family: verdict and reason.
3. One section per family that ran: its question, the verdict, its figures, the numbers, what
   could not be checked, and the caveat that always applies.
4. What was read and what was left out.

Every method draws its own evidence next to a raincloud of the rows, units or places behind
it: the jump, the treated units against the others, the mix, the pile, the correction of DEE.
A missing number is shown as "—".

## With fewer extras

`survey.json`, `families/<name>.json` and `report.md` are always written, and the command exits
0 whenever `survey.json` was written.

| Extras | Figures | report.html |
|---|---|---|
| core only | each family says `no figure: matplotlib not installed (pip install "natex-discovery[plot]")` | not written; a note says how to get it |
| `plot` | PNG and PDF under `figures/` | not written |
| `report` | as with core only | written, with the reason in place of each figure |
| `plot` + `report` | PNG and PDF | written; one file with all figures inside |

The `llm` extra enables the anthropic and gemini backends. No family needs the `gp` extra.

## Audit corrections that bind the survey

Numbers refer to `docs/math_audit_final.md`.

| Audit item | Obligation here |
|---|---|
| 1 (Monte Carlo, never exact) | p-values from drawn tables count the observed one (+1 rule); small ones come from a tail fitted to the drawn maxima and are called estimates |
| 3 (placebo test redefined) | only columns declared as fixed before the treatment can reject a discontinuity; any other column that jumps is listed as a possible effect |
| 5 (synthetic control) | the p-value re-assigns the policy among the units and repeats everything; the interval comes from the same re-assignments |
| 6 (density test for a frozen cutoff) | the count of rows is tested at the place that was found or declared, and passing proves nothing |
| 10 (relevance does not follow) | a treatment jump below 3.2 standard errors is `inconclusive`; ratios carry an Anderson-Rubin interval |
| 18 (rows per date say nothing about sorting) | along calendar time no count of rows can reject or support a design; a pile at a date carries that caveat |
| 19 (dose) | effects are per unit of the policy where a policy has a size |
| NaN policy (item 8) | what could not be computed is missing, never zero; a failed family has no numbers |

An error in a family is caught, quoted and stored with its traceback in the file of the family;
an error in a drawing never changes a verdict.
