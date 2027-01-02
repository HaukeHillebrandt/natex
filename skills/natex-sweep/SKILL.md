---
name: natex-sweep
description: Search any table, or a whole folder of tables, for causal evidence with natex and present the result figure first, each figure followed by one short paragraph. No treatment, outcome or cutoff has to be named. Use when the user says things like "find causal evidence in this data", "go through all these datasets", "what surprising effects are in here", "is there a natural experiment in this file", "find discontinuities, kinks or difference-in-differences", or "show me a figure with a causal effect". Covers preparing a plan, running natex sweep, trying to refute what it found, and writing it up.
---

# Find causal evidence in any data

`natex sweep` compares every column with every date and every measured column, for all rows
and for each group. It reports where something changes abruptly although everything around it
changes smoothly, for good or for a while, from which date on an amount matters more or less (pay
where wages were low), what an outcome does for every unit of an amount that units change in steps
(a minimum wage, a tax, a price), and what happens at feasts whose date moves every year. You add
what the data cannot say about themselves: what a row is, which columns are computed from others,
what happened when, and whether a finding makes sense.

## 1. Look before you search

Open every table and answer these questions.

- **What is one row?** Give it a name in the plural ("models", "patients"). Drop duplicated
  rows and totals.
- **Which columns say nothing new?** Ids, ranks, sums, copies in other units, and columns
  computed from others. They go into `ignore`.
- **Which dates or cutoffs are known in advance?** Laws, launches, eligibility limits. They go
  into `at` and need much less evidence than a searched one. Name only what you would have
  named without seeing the outcomes. With the name of the treated column as label
  (`["points", 60, "insured"]`) the effect on those that switch there is told as well. What began
  and ended (a lockdown, a strike, a sale) gets both days:
  `["date", ["2020-03-16", "2020-05-31"], "first lockdown"]`. If a limit is for some rows only (help
  from 65 on, if the income is below 20,000), name these rows as well:
  `"groups": ["income < 20000"]`.
- **May a score of several columns decide?** Points in two tests together, say. The sweep finds
  such a limit only if every row keeps to it. If it just makes a treatment more likely, run
  `natex survey` on that table as well.
- **Was anything assigned?** A lottery, a trial arm, a setting at which the same model was run.
  It goes into `assigned` (`["arm"]`, `["effort within model"]`) and is then measured as an
  experiment. What people chose for themselves was not assigned.
- **Is there one outcome that matters?** Name it in `targets`. Hundreds of questions fall away,
  and a smaller effect becomes visible. Leave it out for a first look. One treatment that matters,
  a law or an amount such as a minimum wage, goes into `groups`.
- **Is every column a state, a firm or a person?** Say so with `units`.
- **Can tables be joined?** Findings often live between two files.

Then write a plan next to the data:

```json
[
 {"file": "loans.csv",
  "name": "Loans",
  "about": "Every loan application a bank received between 2015 and 2020.",
  "rows": "applications",
  "ignore": ["application_id", "risk_rank"],
  "at": [["applied", "2018-05-25", "GDPR takes effect"]]}
]
```

## 2. Run it

```bash
uv run natex sweep plan.json --out out/sweep
```

`out/sweep/report.html` is one self-contained page. For each table there is a folder with
`findings.json` (every finding with its numbers and checks), `tests.csv` (every question that
was asked, with its answer) and `figures/`. A first look works without a plan:
`uv run natex sweep data/`.

## 3. Try to refute every finding

A finding graded `strong` or `moderate` survived the validation battery: other windows,
placebo cutoffs, held-out halves, leaving out groups, sorting. That shows the break is real.
It does not show why it is there. Most breaks at a value that nothing explains (the check
"known rule" is open) are differences between kinds of rows. Look for the law, the age limit
or the price list that names this value. If there is one, name it in `at` and run again: a
jump in deaths at `agecell` 21 becomes evidence once you know that this is the drinking age.
If there is none, report it as a pattern, not as an effect. Then answer:

1. **What else changed at that point?** Look at `also` in `findings.json` and search for
   events at that date.
2. **Is it arithmetic?** An outcome computed from the running variable, a unit that changes,
   a value that is rounded or capped.
3. **Did the rows change instead of the world?** A new source, a new rule for what is listed,
   a reporting threshold.
4. **Do the raw numbers agree?** Recompute the averages on both sides yourself.
5. **Would the effect be there without its most unusual rows?**

Drop what fails, and say that you dropped it. If nothing is left, that is the result: report
how many questions were asked and that none of the breaks held up.

## 4. Write it up, figure first

For every finding that is left: the lead figure, then directly below it one short paragraph.

- One sentence on the data: what a row is, how many there are, where they come from.
- What changed, where, by how much, with the interval. Take the numbers from `findings.json`.
- Who did not change, if there is a comparison group.
- What has to be true for this to be causal, and the best argument against it.

Order findings by how surprising they are, not by p-value. Put nothing before the first
figure.

## Rules

- Never fabricate a number, a date or a source. A missing value stays missing.
- The page and your text are **AI-generated**: verify every number against `findings.json` and
  every event against a source before anyone relies on it.
- `weak` findings are not findings. They are listed under "Did not hold up" so that nobody
  finds them again.
- Say "is consistent with", not "proves". The assumption under each finding is part of it.
