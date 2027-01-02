# Synthetic benchmarks (KDD-2018 ch.5 evaluation curves)

`run_nig_curve.py` follows the LoRD3 paper's evaluation on synthetic tables, with
natex's implementation. Outputs land in `benchmarks/out/` (gitignored).

```sh
uv run python benchmarks/run_nig_curve.py --kind both --label-noise
```

CSV outputs: `nig_curve_real.csv`, `nig_curve_binary.csv`, `label_noise.csv`
(one row per sweep cell; see `natex.benchmarks.CURVE_COLUMNS`). If matplotlib
is installed (`uv sync --extra plot`), PNG line charts are also written;
without it, plotting is silently skipped — matplotlib stays an optional extra.

## Protocol, and where it differs from the paper

- 50 experiments per zeta, each on a fresh synthetic dataset with n = 1000,
  k = 50, tau = 5, unobserved confounder u ~ U(0, 1), heteroskedastic noise,
  random axis-aligned corner region (Eqs 17–22 with the audit's log-odds
  correction for binary T).
- zeta swept over [0, 2.5] for real-valued T and [0, 5] for binary T (there the
  paper goes to 8); background polynomial orders 1, 2, 4; for binary T both the Normal and
  Bernoulli observation models are scanned (Fig 7 comparison).
- p-values are +1-rank fitted-null Monte Carlo (Q = 99 here; a parametric
  bootstrap, never "exact"); power = fraction of experiments with p <= alpha
  at alpha = 0.05.
- Label noise: sharp-ish binary synthetic (T = D via large zeta) with k = 50,
  T replaced by T_rho with P(T_rho = T) = rho in [0.5, 1]; 25 experiments per
  rho on n = 2000 points; top-1 NIG reported. The paper flips the labels in two
  real data sets instead (test scores, college grades), with k = 100.
- NIG is the information gain divided by the entropy of the neighbourhood. The
  paper divides by the largest gain that k rows can have. Where 3 of 50 rows are
  cut off exactly, its value is .33 and natex's is 1.0.

## Expected qualitative shapes (read_kdd2018.md)

- NIG and power both increase with zeta (Fig 3).
- Polynomial orders 2 and 4 are mildly worse than order 1 (overfitting) but
  comparable — robustness to background misspecification.
- On binary T, the Bernoulli model dominates the Normal model on NIG for all
  specifications (Fig 7); the Normal model produces spurious high-LLR regions.
  natex does not reproduce this gap (.871 against .873 at zeta = 5). One reason is
  that it corrects the data generator (Eq 21).
- tau-hat converges to the true tau = 5 as zeta grows (Figs 4, 8). At low zeta
  (no real discontinuity to exploit) it is overestimated for numeric treatments
  (Fig 4); for yes/no treatments it can also start too low (Fig 8, order 4).
- Label-noise NIG rises with rho, from ~no signal at rho = 0.5. In the paper the
  test scores are recovered almost perfectly well before rho = 1 (Fig 12), the
  college grades only to .7 to .8 (Fig 13).

Small seeded slices of these curves run in default CI:
`tests/test_benchmarks_small.py`.

The changepoint-baseline comparison (KDD Fig 9) is out of scope for phase 2.

# DEE simulation-1 replication (phase 4)

`run_dee_sim.py` is the scaled analog of the DEE paper's simulation 1
(Jakubowski et al., JMLR 2023): per seed, a fresh GP-surface synthetic draw
(`natex.data.synthetic_dee`), a LoRD3 scan, the full `dee_debias` pipeline,
and truth-grid MSEs of raw / debiased / direct / mixture estimators.

```sh
uv run python benchmarks/run_dee_sim.py            # 20 seeds x {0.2, 0.5}^2, n=4000
uv run python benchmarks/run_dee_sim.py --small    # 3-seed quick pass
uv run python benchmarks/run_dee_sim.py --q-null 99  # number of candidates from the fitted null
```

Outputs: `dee_sim1.csv` (one row per replication; columns =
`RESULT_COLUMNS`) and, with matplotlib, the per-config MSE box plot
`dee_sim1_mse.png`. In the run of record (`docs/status/phase-4.md`) the mixture
beats the raw observational T-learner in median grid MSE in all four settings,
the debiased and the direct surface in three each. In the paper both surfaces
and all mixtures beat the causal forest in all four (its Figure 3).
The paper: 20,000 rows, 200 neighbours, 400 candidates, 50
repetitions, variance 5, noise 1, cutoffs .25 and .65. Here: 4,000 rows, 100
neighbours, 40 candidates, 20 seeds, variance 1, noise .5, cutoffs 1/3 and
2/3. The complier shares `type_probs=(0.1, 0.4, 0.4, 0.1)` are the paper's. An
extra `m_prime` column audits the `--q-null`/`select_m_prime` path.

The CI-small seeded slice — the spec §8 phase-4 gate, scaled — runs in
default CI: `tests/test_dee_benchmarks_small.py` (2 pinned seeds at n=1500;
calibration table in the test docstring).

# Blind-vs-informed guidance eval (phase llm-analyst)

`guidance_eval.py` measures whether an informed guidance backend puts the
TRUE design configuration earlier in the Stage-0 search plan than the blind
`NullBackend` heuristics. Each `natex.guidance_eval.EvalCase` buries a known
synthetic truth — rdd: `("rdd", "T", ("x0", "x1"))`, did: matched on
`(design, treatment, time)` — behind a binary decoy column inserted BEFORE
`T` (so blind column-order heuristics rank the decoy treatment first) plus a
pure-noise numeric column, and carries a free-text `context` hint only an
informed backend can exploit.

```sh
uv run python benchmarks/guidance_eval.py --backend null                 # smoke: blind arm twice
uv run python benchmarks/guidance_eval.py --backend agent --workdir DIR  # file-based agent arm
uv run python benchmarks/guidance_eval.py --backend anthropic            # API arm (manual only)
```

Output: `guidance_eval.csv` (one row per case; columns =
`natex.guidance_eval.EVAL_COLUMNS`) plus the per-arm mean rank of truth on
stdout; an empty rank cell means the truth was absent from that arm's plan
(worse than any finite rank). The gate question: `rank_backend` should be
lower than `rank_null`. API arms need `uv sync --extra llm` and a provider
key and are MANUAL ONLY — never CI. The CI slice
(`tests/test_guidance_eval.py`, MockBackend only, seeds 0–4 pinned per the
statistical-test policy) asserts `rank_backend == 0` on every case while
`rank_null >= 1` on every rdd case.

# Error rates of `natex sweep` on whole tables

`run_sweep_calibration.py` makes 24 kinds of tables: a survey, dated records, a panel, monthly
series, a fast growing field and two tests side by side without any break, and eighteen with one
planted break (a score rule for all or for one region, a new rule for all rows or for one kind, a
policy with own dates, four areas that change together, a threshold people avoid, a holiday whose
date moves, a tax that states change in steps, a benefit with a cap, a wage floor that bites where
many earned little, a day from which size has a price, schools with cutoffs of their own, help for
those who are old and poor, sizes that are larger for three months, a rush in one month, lessons
between two tests).
It sweeps every table without telling the sweep anything and counts
tables: how many break-free ones have a reported finding, and in how many the planted break
is found at the right place.

```sh
uv run python benchmarks/run_sweep_calibration.py --tables 100 --workers 4
uv run python benchmarks/run_sweep_calibration.py --tables 5 --worlds survey "score rule"
```

About five seconds per table and CPU. The results are in the
[method card](../docs/method_cards/sweep.md); `tests/test_sweep_calibration.py` runs three
tables in the default suite.

`run_test_calibration.py` does the same for single tests: experiments (`--assigned`) in six kinds of
tables that are hard for a plain t-test, rules that are in force for a while in three kinds of
panels, units that change together in eight (three of them with gaps), a named group in three, feasts
whose date moves in three kinds of dated rows, parts of the rows below or above some value in four,
amounts that units change in steps in five kinds of panels, dates from which an amount matters more
in seven kinds of tables, and changes that end again in fourteen kinds of series. A few minutes for
2,000 tables of each.

`run_interval_coverage.py` asks how often the printed 95% intervals hold the truth along time: a
step in a series, a step or a bend of the gap between two groups, and a change that ends again, in
short and long, calm and sluggish series, on straight and on curved courses. About twenty minutes of
one CPU for 100 series of each of the 640 settings.

```sh
uv run python benchmarks/run_interval_coverage.py 100
```

`run_date_coverage.py` asks the same of the place of a change that nobody names: dates in panels of
towns and shops, among new people every year, among customers that come at any time and in a series
that carries on from day to day, and cutoffs along a score, an age and an amount, or in the number
of rows. About twelve minutes of one CPU for 200 tables of each of the 16 kinds.

```sh
uv run python benchmarks/run_date_coverage.py 200
```

# Published effects, searched blind

`run_published.py` asks the hardest question: does `natex sweep` find effects from the
literature when nobody tells it what to look for? The tables are the 150 CSV files that ship
with five packages for textbooks and tutorials on PyPI. The search is told nothing about
them. 15 effects in them were published: 13 should show as an abrupt change, and two were drawn by
lot.

```sh
uv run python benchmarks/run_published.py --workers 4     # downloads the tables once
uv run python benchmarks/run_published.py --only drinking injury
```

| Published effect | Blind | With one hint | Source |
|---|---|---|---|
| A party that just wins a Senate seat gets 7.4 points more in the next election | strong: vote 7.26 [4.95, 9.58] |  | Cattaneo, Frandsen and Titiunik 2015 |
| 7.7 more deaths per 100,000 from the legal drinking age on, 4.5 of them in car accidents | moderate: all 7.75 [3.21, 12.3] | strong: external 7.15 [3.8, 10.5] | Carpenter and Dobkin 2009 |
| High earners stay away from work 21% longer after Kentucky raised their benefits | moderate, next to another outcome | moderate: durat 20.7% [6.64, 36.7] | Meyer, Viscusi and Durbin 1995 |
| A training grant adds about 34 hours of training per employee in its year | strong: hrsemp 33.7 [29.1, 38.4] |  | Holzer, Block, Cheatham and Knott 1993 |
| More people die on the roads where the speed limit rises to 70 mph or more | moderate: totfat 18.4% [11.8, 25.5] |  | Farmer, Retting and Lund 1999 |
| California: more accidents, but fewer deaths per accident, after the seat belt law (month 61) | moderate: totacc 3930 [2450, 5420] |  | McCarthy 1994 |
| California: more of the accidents are deadly after the speed limit rose (month 77) | not found |  | McCarthy 1994 |
| Banks of the 8th Federal Reserve district fail in a panic, December 1930 | not found, only as weak: the trend in bio8 bends downward in Dec 1930 |  | Richardson and Troost 2009 |
| Enterprise zones cut unemployment claims by 17% | not found |  | Papke 1994 |
| Houses near a new garbage incinerator lose value | not found | not found | Kiel and McClain 1995 |
| Cigarette sales fall in California after the tax of 1989 | not found | not found, only as weak: the trend in value for California bends downward around 1987 | Abadie, Diamond and Hainmueller 2010 |
| Fewer Californians register as organ donors when they are asked to choose | not found |  | Kessler and Roth 2014 |
| Families just poor enough for a transfer support the government more | not found, only as weak: a jump in Support at Income_Centered = 0 |  | Manacorda, Miguel and Vigorito 2011 |
| Job training drawn by lot raises earnings in 1978 by 1,794 dollars | not found | strong: re78 1.79 [0.474, 3.11] | LaLonde 1986; Dehejia and Wahba 1999 |
| Legislators answer a letter less often if its sender, by lot, lives outside their district | not found | strong: responded −0.266 [−0.291, −0.241] | Broockman 2013 |

Blind means that natex saw only the table. The hint is what a reader of the paper would name: the
age of 21, the outcome, or the column that was drawn by lot. Without a hint six of the 13 abrupt
changes are found. Two more are seen, but graded weak. What was drawn by lot has no date and no
threshold, so natex has to be told which column it is.

Why are the other seven missed? Told the outcome and the place, natex does not call five of them
clear either:

| Effect | What natex says when it is told where to look |
|---|---|
| Transfers in Uruguay | Nothing jumps close to the limit: 0.00 [−0.11, 0.11] in the window that natex chooses. Only straight lines through the whole table give −0.10 [−0.16, −0.03] |
| Organ donors | California is one of 27 states, and four of the others changed at least as much (p = 0.19) |
| Enterprise zones | The change is not clear (p = 0.23) |
| Garbage incinerator | The change is not clear (p = 0.51). natex compares the prices as they are; the paper also takes the size and the age of the houses into account |
| Speed limit in California | A curve without a break describes the months as well |

The gap between the cigarette sales of California and the other states opens step by step from
about 1987 on, before the tax, and is graded weak. The banks closed over several weeks. Told the
outcome, natex names the end of these weeks, January 1931, and grades it moderate.

All 150 tables together take 288,914 questions. In 46 of them nothing is reported, and in 52 only
weak breaks:

| Grade | Findings | Tables |
|---|---|---|
| strong | 11 | 9 |
| moderate | 90 | 47 |
| weak | 835 | 85 |

Among the strong and moderate breaks outside the first list are events that everybody knows: the
approval of the American president jumps in September 2001, share prices fall in October 1987,
the output of Spain falls in early 2020. Some follow from a definition, such as more members over
64 in households whose head is 65. Most of the others lie at places in small tables where nothing
is known to happen. They are leads at best.

# The review's cases, before and after

`run_review_cases.py` replays the failures that a review of version 0.3 found: 42 small
made-up tables with a known truth, each drawn anew 12 times and put through the whole
survey. Of these, 26 hold an effect that should be found and 16 hold none. The script runs on
older versions, too, when their `src` folder comes first in `PYTHONPATH`.

```sh
uv run python benchmarks/run_review_cases.py --workers 4 --out benchmarks/out/now.json
uv run python benchmarks/run_review_cases.py --show benchmarks/out/before.json benchmarks/out/now.json
```

The results of both versions are in the [review](../docs/status/pipeline-review.md).
