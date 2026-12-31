"""DEE orchestrator: end-to-end debiasing of an observational CATE estimator.

Comparing treated with untreated rows that look alike goes wrong when something
unseen drives treatment. At a few places a rule makes treatment jump, and there
the jump in the outcome tells the effect without that problem. The difference
between the two is the error of the comparison at these places; DEE carries it
over to the other rows.

Pipeline (each stage consumes the PREVIOUS stage's object -- the VKNN index
sets are computed once and passed by object, never recomputed downstream,
fixing the paper repo's silent step-4 row-mismatch truncation, repo risk 4):

    honest_experiments, places_along a known cutoff, or voronoi_knn_repair of
    given discoveries -> [balance_filter] -> experiment_effects (frozen-side 2SLS, HC1) -> drop
    non-finite tau/se into diagnostics -> experiment_crossfit_cate (audit 9) ->
    bias_obs = obs - tau -> stage-1 noise (chi-square measurement model,
    dee/noise.py) -> HeteroskedasticGP bias + direct surfaces -> model weights
    -> query predictions, the audit-8 mixture posterior, and the average effect.

Conventions that bind here (docs/math_audit_final.md + phase-4 plan):

- **Sign convention (pinned, Codex #30):** ``bias_u = cate_obs_u - tau_hat_u``;
  ``cate_debiased(x) = cate_raw(x) - bias_gp_mean(x)``. At known ``cutoffs`` the
  bias may jump, which the paper's smooth surface cannot follow: there the
  surface is that of the middle between the two sides, and half the jump is
  added or taken away according to the side of ``x``.
- The GPs live in Z_std space, and so does the estimator when there is a
  ``query``, which arrives in RAW forcing units and is standardized once via
  ``Dataset.standardize`` (bitwise consistent with ``Z_std``). Without one the
  estimator learns from every covariate (``Dataset.X``).
- Model A = "debias" (obs - bias-GP; its posterior is the bias posterior
  shifted by ``cate_raw`` -- the observational estimator's own uncertainty is
  not modeled, matching the paper; documented). Model B = "direct"
  (CATE-extrapolation GP). ``ModelWeights.w_debias`` weighs model A.
- One caller-supplied ``numpy.random.Generator`` drives every stochastic call
  (crossfit folds + estimator seeds, noise/GP fit restarts, stacking folds);
  identical seed => identical output.
- NaN policy: experiments with non-finite 2SLS tau/se are excluded from both
  GPs and listed in ``diagnostics["dropped"]``; usable experiments whose
  cross-fitted obs CATE is non-finite are additionally excluded from the BIAS
  side only (issue #23; dropped reason "non-finite cross-fitted obs CATE",
  count in ``diagnostics["n_experiments_used_bias"]``). Fewer than 3 usable
  experiments => every GP-derived field is None/NaN (never 0.0) with
  ``diagnostics["reason"]``; fewer than 3 bias-usable experiments => the bias
  side (``gp_bias``, ``w_debias``, ``mixture``, ``cate_debiased``) degenerates
  the same way while ``gp_direct``/``cate_direct`` are still produced. Weak
  instruments are kept, not dropped (audit 10): their large SE^2 downweights
  them in the heteroskedastic GP.
- A NaN stacking weight falls back to ``loo_weights`` (documented contract in
  ``dee/bma.py``), with the stacking detail preserved under
  ``detail["stacking_fallback"]``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from natex.data.spec import Dataset
from natex.dee.bma import (
    MixturePosterior,
    ModelWeights,
    buffered_stacking_weights,
    loo_weights,
    mixture_posterior,
    mll_weights,
)
from natex.dee.gp import GPPosterior, HeteroskedasticGP, _require_rng
from natex.dee.noise import smooth_noise
from natex.dee.observational import (
    ObservationalEstimator,
    comparable_rows,
    default_factory,
    experiment_crossfit_cate,
)
from natex.dee.vknn import (
    Cutoff,
    VKNNResult,
    balance_filter,
    experiment_effects,
    experiment_radius,
    nearest_cutoff,
    voronoi_knn_repair,
)
from natex.estimate.local2sls import EffectEstimate
from natex.rdd.lord3 import Discovery, LoRD3Result

_WEIGHTINGS = ("stacking", "loo", "mll")
_AVERAGED_ROWS = 500  # observed rows behind the average effect, drawn at random


@dataclass
class DEEResult:
    """Everything ``dee_debias`` produced; all per-experiment arrays are aligned
    with ``vknn.experiments`` (acceptance order, post balance filter)."""

    outcome: str
    vknn: VKNNResult
    effects: list[EffectEstimate]  # aligned with vknn.experiments
    used: np.ndarray  # bool over experiments: finite tau & se, post-filter
    obs_at_centers: np.ndarray  # cross-fitted obs-CATE, averaged over each one's rows (audit 9)
    obs_jump: np.ndarray  # upper minus lower side of a known cutoff, NaN without one
    bias_obs: np.ndarray  # obs_at_centers - tau_hat (pinned sign convention)
    noise_var: np.ndarray  # smoothed (stage-1) noise variances actually used
    gp_bias: HeteroskedasticGP | None  # fit on used & finite(obs_at_centers) rows (issue #23)
    gp_direct: HeteroskedasticGP | None  # fit on all used rows
    weights: ModelWeights
    query: np.ndarray  # raw-unit query points as given
    cate_raw: np.ndarray  # full-fit obs estimator at query
    cate_debiased: np.ndarray  # cate_raw - gp_bias posterior mean at query
    cate_direct: np.ndarray  # gp_direct posterior mean at query
    mixture: MixturePosterior | None  # over query points, variances only
    average_raw: float  # full-fit obs estimator averaged over observed, comparable rows
    average: MixturePosterior | None  # the same average as the two models see it (one "point")
    diagnostics: dict[str, Any]

    def average_effect(self, alpha: float = 0.05) -> dict[str, float]:
        """The average effect over the comparable rows with its ``1 - alpha`` interval; NaN
        when it could not be computed. ``plain`` is the uncorrected comparison, ``debiased``
        and ``direct`` are what the two models say, ``effect`` weighs them.

        The interval uses t quantiles: a handful of places says little about how much
        places differ, and the fit takes its best guess of that for the truth.
        """
        out = dict.fromkeys(("effect", "se", "ci_low", "ci_high", "debiased", "direct"),
                            float("nan"))
        out["plain"] = self.average_raw
        if self.average is not None:
            effect, se = float(self.average.mean[0]), float(np.sqrt(self.average.var[0]))
            reach = se * float(stats.t.isf(alpha / 2, np.count_nonzero(self.used) - 1))
            out |= {"effect": effect, "se": se,
                    "ci_low": effect - reach, "ci_high": effect + reach,
                    "debiased": float(self.average.post_a.mean[0]),
                    "direct": float(self.average.post_b.mean[0])}
        return out


def _above(Z: np.ndarray, cutoffs: Sequence[Cutoff]) -> np.ndarray:
    """1 where a row lies at or above a cutoff, else 0; a column per cutoff."""
    return np.array([Z[:, c.across] >= c.at for c in cutoffs], dtype=float).reshape(
        len(cutoffs), len(Z)).T


def _model_weights(
    weighting: str,
    centers_used: np.ndarray,
    tau_used: np.ndarray,
    obs_used: np.ndarray,
    nv_used: np.ndarray,
    gp_bias: HeteroskedasticGP,
    gp_direct: HeteroskedasticGP,
    n_folds: int,
    rng: np.random.Generator,
) -> ModelWeights:
    if weighting == "mll":
        return mll_weights(gp_bias, gp_direct)
    if weighting == "loo":
        return loo_weights(gp_bias, gp_direct)
    weights = buffered_stacking_weights(
        centers_used, tau_used, obs_used, nv_used, rng, n_folds=n_folds
    )
    if not np.isfinite(weights.w_debias):
        fallback = loo_weights(gp_bias, gp_direct)
        fallback.detail["stacking_fallback"] = weights.detail
        return fallback
    return weights


def dee_debias(
    dataset: Dataset,
    query: np.ndarray | None,
    discoveries: VKNNResult | LoRD3Result | Sequence[Discovery],
    *,
    cutoffs: Sequence[Cutoff] = (),
    over: Sequence[int] | None = None,
    m_prime: int | None = None,
    k_prime: int = 200,
    t_side: int = 30,
    factory: Callable[[], ObservationalEstimator] | None = None,
    weighting: str = "stacking",
    smooth_noise_stage1: bool = True,
    balance_alpha: float | None = 0.05,
    n_folds: int = 5,
    rng: np.random.Generator | None = None,
) -> DEEResult:
    """Run the full DEE debiasing pipeline; see the module docstring.

    Parameters
    ----------
    query : (m, d) query points in RAW forcing units (standardized internally);
        None for a random sample of at most 500 observed rows with a counterpart
        (:func:`~natex.dee.observational.comparable_rows`), the same rows over
        which the average effect is taken. The plain comparison is then made among
        rows alike in every covariate; a query point says nothing about covariates
        beyond the forcing columns, so with a query only these are used.
    discoveries : experiments from :func:`~natex.dee.vknn.honest_experiments`,
        used as they are, or a ``LoRD3Result`` or any sequence of ``Discovery``
        objects, which are repaired into experiments here. Discoveries that were
        found in the same rows keep a good part of the confounding.
    cutoffs : the known cutoffs along which the experiments lie, in the order of
        ``QuasiExperiment.cutoff``. Who is treated changes abruptly there, so the
        error of the plain comparison may jump as well. The learner is told on
        which side of each cutoff a row lies, the bias surface goes through the
        middle between the two sides, and every row is corrected by the error of
        its own side. Without them one smooth surface has to do for both sides.
    over : positions of the forcing columns on which the two surfaces depend; None for
        all of them. Leaving one out assumes that, among rows alike in the others, neither
        the effect nor the error of the plain comparison depends on it (the paper's
        Assumption 5). The intervals then no longer widen with the distance from the
        places in that column, and are too narrow where this is wrong.
    m_prime : number of top-LLR candidates offered to the VKNN repair
        (``select_m_prime`` supplies it from the randomization-test null);
        required unless the experiments are given.
    factory : zero-arg ``ObservationalEstimator`` factory; ``None`` selects the
        core-deps T-learner via ``default_factory(rng)``.
    weighting : "stacking" (default; buffered predictive stacking) | "loo" | "mll".
    smooth_noise_stage1 : when True (default), SE^2 pass through the chi-square
        measurement-model GP (``smooth_noise``, df = n_used - 4, with the luck in
        the treatment jump); when False,
        raw HC1 SE^2 are used directly.
    balance_alpha : placebo-battery level for the balance filter; ``None``
        disables the filter entirely.
    n_folds : folds for BOTH the leave-experiment-out cross-fit (audit 9) and
        the buffered stacking.
    rng : REQUIRED explicit numpy Generator (reproducibility contract).
    """
    rng = _require_rng(rng)
    if weighting not in _WEIGHTINGS:
        raise ValueError(f"weighting must be one of {list(_WEIGHTINGS)}, got {weighting!r}")
    if dataset.y is None:
        raise ValueError("dee_debias needs a dataset with an outcome column")
    if query is not None:
        query = np.asarray(query, dtype=float)
        dataset.standardize(query)  # validates (m, d) before the expensive stages
    if factory is None:
        factory = default_factory(rng)
    X = dataset.X if query is None else dataset.Z_std
    X = np.c_[X, _above(dataset.Z, cutoffs)]

    # --- discovery-side stages (never read y) --------------------------------
    if isinstance(discoveries, VKNNResult):
        vknn = discoveries
    elif m_prime is None:
        raise ValueError("m_prime is required when discoveries are to be repaired")
    else:
        discs = discoveries.discoveries if isinstance(discoveries, LoRD3Result) else discoveries
        vknn = voronoi_knn_repair(dataset, list(discs), m_prime, k_prime=k_prime, t_side=t_side)
    if balance_alpha is not None:
        vknn = balance_filter(dataset, vknn, alpha=balance_alpha)
    u = len(vknn.experiments)

    # --- local effects + usability mask ---------------------------------------
    effects = experiment_effects(dataset, vknn, method="2sls")
    tau = np.array([e.tau for e in effects], dtype=float)
    se = np.array([e.se for e in effects], dtype=float)
    used = np.isfinite(tau) & np.isfinite(se)
    dropped = [
        {
            "experiment": int(i),
            "center_index": int(vknn.experiments[i].center_index),
            "reason": effects[i].reason or "non-finite 2SLS tau/se",
        }
        for i in np.flatnonzero(~used)
    ]

    # --- cross-fitted bias observations (audit 9) -----------------------------
    obs = experiment_crossfit_cate(
        dataset, vknn, factory, rng, n_folds=n_folds, X=X, at_cutoff=len(cutoffs) > 0
    )
    obs_at_centers, obs_jump = obs.T if cutoffs else (obs, np.full(u, np.nan))
    bias_obs = obs_at_centers - tau  # pinned sign: bias = obs - tau
    # Issue #23: the bias surface also needs a finite cross-fitted obs CATE at
    # the center; tau/se-usable experiments failing that are dropped from the
    # BIAS side only (the healthy direct model keeps them).
    used_bias = used & np.isfinite(obs_at_centers)
    dropped.extend(
        {
            "experiment": int(i),
            "center_index": int(vknn.experiments[i].center_index),
            "reason": "non-finite cross-fitted obs CATE",
        }
        for i in np.flatnonzero(used & ~used_bias)
    )

    # --- stage-1 noise ---------------------------------------------------------
    over = list(range(dataset.Z.shape[1]) if over is None else over)
    centers = np.array([e.projected_center for e in vknn.experiments], dtype=float).reshape(
        u, dataset.Z.shape[1])[:, over]
    se2 = se**2
    noise_var = np.full(u, np.nan)
    if used.any():
        if smooth_noise_stage1:
            df = np.array([float(e.n_used - 4) for e in effects])
            jump_t = np.array([e.first_stage_t for e in effects])
            noise_var[used] = smooth_noise(
                centers[used], se2[used], df[used], rng=rng, first_stage_t=jump_t[used]
            )
        else:
            noise_var[used] = se2[used]

    # --- the result, filled in as far as the experiments allow ------------------
    n_used, n_used_bias = int(used.sum()), int(used_bias.sum())
    diagnostics: dict[str, Any] = {
        "m_prime": None if m_prime is None else int(m_prime),
        "dropped": dropped,
        "radii": np.array([experiment_radius(dataset, e) for e in vknn.experiments]),
        "n_experiments": u,
        "n_experiments_used": n_used,
        "n_experiments_used_bias": n_used_bias,
        "buffer": None,
        "fold_sizes": None,
    }
    if n_used < 3:
        diagnostics["reason"] = (
            f"only {n_used} usable experiments (< 3); GP-derived outputs are NaN"
        )
    elif n_used_bias < 3:
        # Issue #23: no bias surface to fit, but the direct model is healthy.
        diagnostics["reason"] = (
            f"only {n_used_bias} experiments with a finite cross-fitted obs CATE (< 3); "
            "bias-side outputs are NaN, direct-side outputs are kept"
        )
    nothing = np.full(0 if query is None else query.shape[0], np.nan)
    res = DEEResult(
        outcome=dataset.spec.outcome,
        vknn=vknn,
        effects=effects,
        used=used,
        obs_at_centers=obs_at_centers,
        obs_jump=obs_jump,
        bias_obs=bias_obs,
        noise_var=noise_var,
        gp_bias=None,
        gp_direct=None,
        weights=ModelWeights(
            w_debias=float("nan"),
            strategy=weighting,
            detail={"reason": diagnostics.get("reason")},
        ),
        query=np.empty((0, dataset.Z.shape[1])) if query is None else query,
        cate_raw=nothing,
        cate_debiased=nothing.copy(),
        cate_direct=nothing.copy(),
        mixture=None,
        average_raw=float("nan"),
        average=None,
        diagnostics=diagnostics,
    )
    if n_used < 3:
        return res

    # --- bias / direct surfaces and their weights --------------------------------
    # gp_bias fits the bias-usable rows EXPLICITLY (issue #23) so its
    # fit_report matches diagnostics; gp_direct keeps every usable experiment.
    both = n_used_bias >= 3
    if both:
        res.gp_bias = HeteroskedasticGP.fit(
            centers[used_bias], bias_obs[used_bias], noise_var[used_bias], rng=rng
        )
    res.gp_direct = HeteroskedasticGP.fit(centers[used], tau[used], noise_var[used], rng=rng)
    if both:
        # Stacking scores model A's held-out predictive, which needs a finite
        # obs CATE -- so the weighting sees the bias-usable rows.
        res.weights = _model_weights(
            weighting,
            centers[used_bias],
            tau[used_bias],
            obs_at_centers[used_bias],
            noise_var[used_bias],
            res.gp_bias,
            res.gp_direct,
            n_folds,
            rng,
        )
    if res.weights.strategy == "stacking":
        diagnostics["buffer"] = res.weights.detail.get("buffer")
        diagnostics["fold_sizes"] = [
            {"fold": f["fold"], "n_train": f["n_train"], "n_test": len(f["test_idx"])}
            for f in res.weights.detail.get("folds", [])
        ]

    # --- predictions at the query points and on average ---------------------------
    jump_at = np.full(len(cutoffs), obs_jump[used_bias].mean() if cutoffs and both else np.nan)
    for i in range(len(cutoffs)):
        here = used_bias & (np.array([e.cutoff for e in vknn.experiments]) == i)
        if here.any():
            jump_at[i] = obs_jump[here].mean()

    def beyond_middle(Z: np.ndarray) -> np.ndarray:
        """By how much more the comparison is wrong on a row's own side of the nearest cutoff
        than midway between the two sides: half the jump there, up or down."""
        if not cutoffs:
            return np.zeros(len(Z))
        near = nearest_cutoff(dataset, cutoffs, Z)
        return jump_at[near] * (_above(Z, cutoffs)[np.arange(len(Z)), near] - 0.5)

    comparable = np.flatnonzero(comparable_rows(X, dataset.T, rng))
    diagnostics["share_comparable"] = comparable.size / dataset.n
    rows = np.sort(rng.choice(comparable, min(comparable.size, _AVERAGED_ROWS), replace=False))
    if query is None:
        res.query = dataset.Z[rows]
        if rows.size == 0:
            diagnostics["reason"] = "the forcing columns settle the treatment of every row"
            return res
    model = factory().fit(X, dataset.T, dataset.y)
    at, rows_std = dataset.standardize(res.query), dataset.Z_std[rows][:, over]
    asked = X[rows] if query is None else np.c_[at, _above(query, cutoffs)]
    at = at[:, over]
    res.cate_raw = np.asarray(model.predict_cate(asked), dtype=float)
    if rows.size:
        res.average_raw = float(np.mean(model.predict_cate(X[rows])))
    direct = res.gp_direct.posterior(at, full_cov=False)
    res.cate_direct = direct.mean
    if both:
        # Model A posterior: the bias posterior shifted by cate_raw (the estimator's
        # own uncertainty is not modeled -- paper behavior, documented above).
        bias = res.gp_bias.posterior(at, full_cov=False)
        res.cate_debiased = res.cate_raw - bias.mean - beyond_middle(res.query)
        w = res.weights.w_debias
        res.mixture = mixture_posterior(
            GPPosterior(mean=res.cate_debiased.copy(), var=bias.var), direct, w
        )
    if both and rows.size:
        bias_mean, bias_var = res.gp_bias.average(rows_std)
        direct_mean, direct_var = res.gp_direct.average(rows_std)
        corrected = res.average_raw - bias_mean - beyond_middle(dataset.Z[rows]).mean()
        res.average = mixture_posterior(
            GPPosterior(mean=np.array([corrected]), var=np.array([bias_var])),
            GPPosterior(mean=np.array([direct_mean]), var=np.array([direct_var])),
            w,
        )
    return res
