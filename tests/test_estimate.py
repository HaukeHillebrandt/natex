import warnings

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic import make_synthetic
from natex.estimate.local2sls import local_2sls, wald_estimate
from natex.rdd.lord3 import Discovery, lord3_scan


def _discovered(zeta=4.0, tau=2.0, n=2000, kind="binary", seed=0):
    ds, _ = make_synthetic(n=n, zeta=zeta, tau=tau, kind=kind, rng=np.random.default_rng(seed))
    res = lord3_scan(ds, k=60, rng=np.random.default_rng(seed + 1))
    return ds, res.discoveries[0]


def _sharp_discovery(seed=0, n=200, treatment=None):
    """Hand-built sharp design: T = 1{z >= 0} exactly (deterministic first stage)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.0, 1.0, size=n)
    T = (z >= 0).astype(float) if treatment is None else np.full(n, float(treatment))
    y = 2.0 * T + 0.3 * z + rng.normal(0.0, 0.1, size=n)
    df = pd.DataFrame({"z": z, "T": T, "y": y})
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["z"], covariates=["z"])
    ds = Dataset(df, spec)
    zs = ds.df["z"].to_numpy()
    d = Discovery(
        center_index=int(np.argmin(np.abs(zs))),
        k=n,
        llr=0.0,
        normal=np.array([1.0]),
        members=np.arange(n),
        group1=zs >= 0,
    )
    return ds, d


def test_2sls_recovers_tau_binary():
    ds, d = _discovered()
    est = local_2sls(ds, d)
    assert est.method == "2sls"
    assert est.ci[0] < 2.0 < est.ci[1]
    assert est.first_stage_t > 2.0 and not est.weak_instrument


def test_wald_close_to_2sls():
    ds, d = _discovered(seed=3)
    a, b = local_2sls(ds, d), wald_estimate(ds, d)
    assert abs(a.tau - b.tau) < 1.5


@pytest.mark.parametrize("n, held", [(300, ("income", "region")), (30, ())])
def test_columns_fixed_before_the_treatment_are_held_constant(n, held):
    """The paper holds every column constant, natex only the distance to the cutoff. Where income
    explains most of the outcome, that made the effect three times as uncertain."""
    rng = np.random.default_rng(3)
    z, income = rng.uniform(-1.0, 1.0, n), rng.normal(50, 10, n)
    region = rng.choice(["north", "south", "west"], n)
    T = (rng.random(n) < np.where(z >= 0, 0.9, 0.1)).astype(float)
    y = T + 0.3 * income + 2.0 * (region == "north") + rng.normal(size=n)
    df = pd.DataFrame({"z": z, "T": T, "y": y, "income": income, "region": region,
                       "name": [f"person {i}" for i in range(n)], "over": z >= 0})
    df.loc[3, "income"] = np.nan  # a gap costs no row
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["z"], covariates=["z"]))
    d = Discovery(0, n, 0.0, np.array([1.0]), np.arange(n), ds.df["z"].to_numpy() >= 0)
    alone, together = (local_2sls(ds, d, names)  # "over" is only another name for z
                       for names in ([], ["income", "region", "name", "over"]))
    assert (alone.held, together.held) == ((), held) and alone.n_used == together.n_used == n
    if held:
        assert together.se < 0.4 * alone.se and abs(together.tau - 1.0) < 2 * together.se
        assert together.ar_ci[1] - together.ar_ci[0] < 0.4 * (alone.ar_ci[1] - alone.ar_ci[0])
    else:  # thirty rows are too few for four more numbers
        assert (together.tau, together.se) == (alone.tau, alone.se)


def test_no_outcome_raises():
    ds, d = _discovered(seed=5)
    ds.spec.outcome = None
    with pytest.raises(ValueError, match="outcome"):
        local_2sls(ds, d)


def test_issue_4_sharp_design_inf_first_stage_t_never_weak_both_estimators():
    # Deterministic first stage (sharp T = 1{z >= 0}): side variances are
    # exactly 0 and the 2SLS-side HC1 se is float noise (~1e-16). The t must
    # be +inf on BOTH estimators — never a meaningless ~1e15 float-noise value
    # (2sls) nor NaN (wald) — and the weak-IV flags must agree: not weak.
    ds, d = _sharp_discovery()
    a = local_2sls(ds, d)
    b = wald_estimate(ds, d)
    assert a.first_stage_jump == pytest.approx(1.0, abs=1e-8)
    assert b.first_stage_jump == pytest.approx(1.0, abs=1e-12)
    assert np.isinf(a.first_stage_t) and a.first_stage_t > 0
    assert np.isinf(b.first_stage_t) and b.first_stage_t > 0
    assert a.weak_instrument is False
    assert b.weak_instrument is False
    assert a.ci[0] < 2.0 < a.ci[1]
    assert np.isfinite(b.tau)  # wald tau is trend-biased here by design; only finiteness matters


def _wald_fixture(y, T, g):
    """Dataset + Discovery over all rows with ``g`` as the oriented side."""
    n = len(y)
    x = np.r_[np.linspace(-2.0, -1.0, int((~g).sum())), np.linspace(1.0, 2.0, int(g.sum()))]
    ds = Dataset(
        pd.DataFrame({"y": y, "T": T, "x": x}),
        DatasetSpec(outcome="y", treatment="T", forcing=["x"], covariates=["x"]),
    )
    d = Discovery(center_index=0, k=n, llr=1.0, normal=np.array([1.0]),
                  members=np.arange(n), group1=g)
    return ds, d


def test_issue_32_wald_se_is_zero_when_outcome_is_exactly_proportional():
    """Issue #32: with y = 2T in every observation the Wald ratio has zero
    sampling variance, but the two-term delta method (no covariance term)
    reported SE 0.268. The three-term formula gives numerical zero."""
    g = np.r_[np.zeros(100, bool), np.ones(100, bool)]
    T = np.r_[np.r_[np.ones(20), np.zeros(80)], np.r_[np.ones(80), np.zeros(20)]]
    ds, d = _wald_fixture(2.0 * T, T, g)
    est = wald_estimate(ds, d)
    assert est.tau == pytest.approx(2.0, abs=1e-12)
    # exact proportionality: only roundoff dust remains (tolerance is relative
    # to tau; absolute 1e-8 flaked on CI's py3.12 BLAS at 1.24e-8)
    assert est.se <= 1e-6 * abs(est.tau)
    assert est.ci[1] - est.ci[0] <= 1e-5 * abs(est.tau)


def test_issue_32_wald_se_matches_monte_carlo_sd_with_correlated_numerator():
    """Issue #32 calibration: on a fuzzy DGP where the outcome jump and the
    take-up jump are NEGATIVELY correlated within sides, the missing
    -2*(dy/dt^3)*Cov(dy, dt) term is positive, so the two-term SE UNDERSTATES
    (anti-conservative). Assert mean reported SE / empirical sd(tau-hat) is
    ~1 under the corrected formula.

    Calibration over seeds 0-6 (400 reps each): corrected ratio in
    [0.926, 1.067]; the two-term formula gives 0.777-0.894 on the same
    seeds. Seed 3 pinned (corrected 0.950, two-term 0.796 — fails the
    0.12 gate before the fix, passes with margin after).
    """
    rng = np.random.default_rng(3)
    n_side, reps = 150, 400
    g = np.r_[np.zeros(n_side, bool), np.ones(n_side, bool)]
    taus, ses = [], []
    for _ in range(reps):
        p = np.where(g, 0.8, 0.2)
        T = (rng.uniform(size=g.size) < p).astype(float)
        # big side jump up, T pulls the outcome DOWN: dy > 0 while
        # Cov(y, T | side) < 0, the anti-conservative sign combination
        y = 3.0 * g - 1.0 * T + rng.normal(0.0, 0.5, g.size)
        ds, d = _wald_fixture(y, T, g)
        est = wald_estimate(ds, d)
        taus.append(est.tau)
        ses.append(est.se)
    ratio = float(np.mean(ses) / np.std(taus, ddof=1))
    assert ratio == pytest.approx(1.0, abs=0.12)


def test_one_row_on_a_side_gives_a_ratio_without_an_error_and_no_warnings():
    """numpy printed seven warnings about degrees of freedom."""
    g = np.arange(40) == 39
    ds, d = _wald_fixture(np.arange(40.0), np.where(np.arange(40) % 39 == 0, 1.0, 0.0), g)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est = wald_estimate(ds, d)
    assert est.tau == pytest.approx((39.0 - 19.0) / (1.0 - 1.0 / 39.0))
    assert np.isnan([est.se, *est.ci, est.first_stage_t]).all() and est.weak_instrument


def _whole_years(ages, rows=10):
    """Ages in whole years, treated from the second one on; the effect is 5."""
    rng = np.random.default_rng(0)
    x = np.repeat(np.asarray(ages, dtype=float), rows)
    above = x >= ages[1]
    T = np.where(np.arange(x.size) % 5 == 4, ~above, above).astype(float)
    df = pd.DataFrame({"age": x, "T": T, "y": 5.0 * T + rng.normal(size=x.size)})
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["age"], covariates=[]))
    return ds, Discovery(center_index=rows, k=x.size, llr=1.0, normal=np.array([1.0]),
                         members=np.arange(x.size), group1=above)


@pytest.mark.parametrize("ages", [(59, 60), (59, 60, 61), (59, 60, 61, 62)])
@pytest.mark.parametrize("spread", [False, True])
def test_one_value_on_a_side_has_no_slope(ages, spread):
    """It ended with "instruments collinear with controls". Values that were moved apart at
    random are no slope either. The plain ratio needs none."""
    ds, d = _whole_years(ages)
    if spread:
        moved = ds.df.assign(age=ds.df["age"] + np.random.default_rng(1).uniform(-0.4, 0.4, ds.n))
        ds._recorded, ds.df = ds.with_outcome("y"), moved
    est = local_2sls(ds, d)
    assert np.isnan([est.tau, est.se, *est.ci, est.first_stage_jump, est.first_stage_t]).all()
    assert est.weak_instrument and est.ar_ci is None and est.n_used == ds.n
    assert "one side of the cutoff has a single value" in est.reason
    wald = wald_estimate(ds, d)
    assert wald.reason is None and wald.ci[0] < 5.0 < wald.ci[1]


def test_two_values_on_both_sides_give_a_slope():
    ds, d = _whole_years((58, 59, 60, 61))
    d.group1 = ds.Z[:, 0] >= 60
    ds.df["T"] = np.where(np.arange(ds.n) % 5 == 4, ~d.group1, d.group1).astype(float)
    ds.df["y"] = 5.0 * ds.df["T"] + np.random.default_rng(0).normal(size=ds.n)
    est = local_2sls(ds, d)
    assert est.reason is None and est.ci[0] < 5.0 < est.ci[1]


def test_issue_4_constant_treatment_keeps_nan_t_and_weak_flag():
    # No first stage at all (constant T): the t stays NaN — a zero se must
    # not be promoted to inf when there is no jump — and both flags are weak.
    ds, d = _sharp_discovery(treatment=1.0)
    a = local_2sls(ds, d)
    b = wald_estimate(ds, d)
    assert np.isnan(a.first_stage_t)
    assert np.isnan(b.first_stage_t)
    assert a.weak_instrument is True
    assert b.weak_instrument is True
    assert np.isnan(b.tau)  # wald dt == 0 path: NaN, never 0.0
