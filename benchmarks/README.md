# Synthetic benchmarks (KDD-2018 ch.5 evaluation curves)

`run_nig_curve.py` reproduces the LoRD3 paper's synthetic evaluation protocol
on natex's implementation. Outputs land in `benchmarks/out/` (gitignored).

```sh
uv run python benchmarks/run_nig_curve.py --kind both --label-noise
```

CSV outputs: `nig_curve_real.csv`, `nig_curve_binary.csv`, `label_noise.csv`
(one row per sweep cell; see `natex.benchmarks.CURVE_COLUMNS`). If matplotlib
is installed (`uv sync --extra plot`), PNG line charts are also written;
without it, plotting is silently skipped — matplotlib stays an optional extra.

## Paper protocol

- 50 experiments per zeta, each on a fresh synthetic dataset with n = 1000,
  k = 50, tau = 5, unobserved confounder u ~ U(0, 1), heteroskedastic noise,
  random axis-aligned corner region (Eqs 17–22 with the audit's log-odds
  correction for binary T).
- zeta swept over [0, 2.5] for real-valued T and up to ~5 for binary T;
  background polynomial orders 1, 2, 4; for binary T both the Normal and
  Bernoulli observation models are scanned (Fig 7 comparison).
- p-values are +1-rank fitted-null Monte Carlo (Q = 99 here; a parametric
  bootstrap, never "exact"); power = fraction of experiments with p <= alpha
  at alpha = 0.05.
- Label-noise protocol: sharp-ish binary synthetic (T = D via large zeta),
  T replaced by T_rho with P(T_rho = T) = rho in [0.5, 1]; 25 experiments per
  rho on n = 2000 points; top-1 NIG reported.

## Expected qualitative shapes (read_kdd2018.md)

- NIG and power both increase with zeta (Fig 3).
- Polynomial orders 2 and 4 are mildly worse than order 1 (overfitting) but
  comparable — robustness to background misspecification.
- On binary T, the Bernoulli model dominates the Normal model on NIG for all
  specifications (Fig 7); the Normal model produces spurious high-LLR regions.
- tau-hat is overestimated at low zeta (no real discontinuity to exploit) and
  converges to the true tau = 5 as zeta grows (Figs 4, 8).
- Label-noise NIG rises with rho: ~no signal at rho = 0.5, near-sharp
  recovery well before rho = 1 (Figs 12–13).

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
uv run python benchmarks/run_dee_sim.py --q-null 99  # M' from the fitted-null MC
```

Outputs: `dee_sim1.csv` (one row per replication; columns =
`RESULT_COLUMNS`) and, with matplotlib, the per-config MSE box plot
`dee_sim1_mse.png`. Expected qualitative shape (the sim-1 claim): the
debiased and mixture estimators beat the raw observational T-learner in
median grid MSE. Documented deviations (docstring): boosted complier shares
`type_probs=(0.1, 0.4, 0.4, 0.1)` (uniform types leave the local 2SLS too
weak at scaled-down n) and an extra `m_prime` column auditing the
`--q-null`/`select_m_prime` path.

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

`run_sweep_calibration.py` makes ten kinds of tables: a survey, dated records, a panel,
monthly series and a fast growing field without any break, and five with one planted break
(a score rule, a new rule for all rows or for one kind, a policy with own dates, a
threshold people avoid). It sweeps every table without telling the sweep anything and counts
tables: how many break-free ones have a reported finding, and in how many the planted break
is found at the right place.

```sh
uv run python benchmarks/run_sweep_calibration.py --tables 100 --workers 4
uv run python benchmarks/run_sweep_calibration.py --tables 5 --worlds survey "score rule"
```

About five seconds per table and CPU. The results are in the
[method card](../docs/method_cards/sweep.md); `tests/test_sweep_calibration.py` runs three
tables in the default suite.

# Published effects, searched blind

`run_published.py` asks the hardest question: does `natex sweep` find effects from the
literature when nobody tells it what to look for? The tables are the 150 CSV files that ship
with five packages for textbooks and tutorials on PyPI. The search is told nothing about
them. 13 effects in them were published and should show as an abrupt change.

```sh
uv run python benchmarks/run_published.py --workers 4     # downloads the tables once
uv run python benchmarks/run_published.py --only drinking injury
```

PUBLISHED_TABLE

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
