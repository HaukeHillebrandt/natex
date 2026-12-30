import numpy as np
import pandas as pd

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic import make_synthetic
from natex.rdd.lord3 import Discovery, lord3_scan
from natex.validate.density import binned_poisson_jump, density_test
from natex.validate.honest import honest_split
from natex.validate.placebo import _holm, hc1_ols, placebo_tests, signed_distance


def test_honest_split_disjoint_and_deterministic():
    a1, b1 = honest_split(100, rng=np.random.default_rng(0))
    a2, b2 = honest_split(100, rng=np.random.default_rng(0))
    assert set(a1) & set(b1) == set()
    assert len(a1) + len(b1) == 100
    np.testing.assert_array_equal(a1, a2)


def test_hc1_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = 1.0 + 2.0 * x[:, 0] - 3.0 * x[:, 1] + rng.normal(size=500)
    X = np.c_[np.ones(500), x]
    beta, se = hc1_ols(X, y)
    assert abs(beta[1] - 2.0) < 0.2 and abs(beta[2] + 3.0) < 0.2
    assert np.all(se > 0)


def test_placebo_passes_on_clean_synthetic():
    rng = np.random.default_rng(2)
    ds, _ = make_synthetic(n=1500, zeta=4.0, kind="real", px=3, pz=2, rng=rng)
    res = lord3_scan(ds, k=40, rng=np.random.default_rng(3))
    rep = placebo_tests(ds, res.discoveries[0])
    # x2 (non-forcing covariate) is smooth through the boundary -> should pass
    assert rep.passed


def test_placebo_holm_exact_values_with_nan():
    """F-A1 (audit item 3): NaN p-values are excluded from the Holm family and
    preserved as NaN — never a fabricated finite adjusted p, never 0.0, and
    never counted in the multiplier m."""
    out = _holm({"a": 0.02, "b": float("nan"), "c": 0.5})
    assert out["a"] == 0.04  # m = 2 finite entries, rank 0 -> 2 * 0.02
    assert out["c"] == 0.5  # max(0.04, 1 * 0.5)
    assert np.isnan(out["b"])  # excluded and preserved
    # NaN sorting first must not zero anything (the {b: NaN, a: .02} case)
    out2 = _holm({"b": float("nan"), "a": 0.02})
    assert out2["a"] == 0.02
    assert np.isnan(out2["b"])


def _at_the_median(df, covariates, members=None):
    """A discovery along ``z`` that splits at its median."""
    ds = Dataset(df, DatasetSpec(treatment="T", outcome=None, forcing=["z"],
                                 covariates=["z", *covariates]))
    center = int(np.argsort(df["z"].to_numpy())[len(df) // 2])
    members = np.arange(len(df)) if members is None else members
    normal = np.array([1.0])
    return ds, Discovery(
        center_index=center, k=members.size, llr=1.0, normal=normal, members=members,
        group1=((ds.Z_std[members] - ds.Z_std[center]) @ normal) >= 0)


def _coin_flips(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"z": rng.normal(size=n), "T": rng.integers(0, 2, n).astype(float)}), rng


def test_a_copy_of_the_running_variable_is_no_placebo():
    """The copy lies on the line up to rounding errors. Their ratio used to be a t-statistic,
    which failed 15 of 40 valid designs."""
    for seed in range(20):
        df, rng = _coin_flips(300, seed)
        df["fahrenheit"] = 32 + 1.8 * df["z"]
        rep = placebo_tests(*_at_the_median(df, ["fahrenheit"]))
        assert rep.passed is None and "determined by" in rep.skipped["fahrenheit"]


def test_untestable_covariates_are_neither_pass_nor_failure():
    """They stay out of the Holm family, are listed with the reason, and when nothing else is
    left the battery says None. It used to say "failed"."""
    df, rng = _coin_flips(200, 7)
    df["constant"], df["height"] = 1.0, rng.normal(size=200)
    rep = placebo_tests(*_at_the_median(df, ["constant"]))
    assert rep.passed is None and rep.m == 0 and rep.p_values == {}
    rep = placebo_tests(*_at_the_median(df, ["constant", "height"]))
    assert set(rep.p_values) == {"height"} and rep.m == 1 and rep.passed
    assert rep.p_holm == rep.p_values  # nothing else counts in the correction


def test_the_placebo_battery_uses_all_rows_along_one_variable():
    """A covariate that jumps by one standard deviation at the cutoff of 300 rows: the 50
    rows of the neighbourhood saw it in 17 of 40 tables."""
    failed = 0
    for seed in range(20):
        df, rng = _coin_flips(300, seed)
        df["height"] = (df["z"] >= df["z"].median()) + rng.normal(size=300)
        near = np.argsort(np.abs(df["z"] - df["z"].median()).to_numpy())[:50]
        failed += placebo_tests(*_at_the_median(df, ["height"], near)).passed is False
    assert failed >= 13


def test_a_boundary_known_only_nearby_is_tested_on_every_row_there():
    """In several running variables a discovery has no more than its 50 rows. A window chosen
    inside them and a curve on either side left little to see: a covariate that jumps by 1.5
    standard deviations was caught in 8% of 300 tables instead of 33%, and one whose share
    jumps from 15% to 85% in 14% instead of 50%."""
    caught = false = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(rng.uniform(-1, 1, (600, 2)), columns=["z", "v"])
        df["T"] = (df.z >= 0).astype(float)
        df["age"], df["height"] = 1.5 * df["T"] + rng.normal(size=600), rng.normal(size=600)
        df["town"] = np.where(rng.random(600) < 0.15 + 0.7 * df["T"], "north", "south")
        ds = Dataset(df, DatasetSpec(treatment="T", forcing=["z", "v"],
                                     covariates=["age", "height", "town"]))
        size = np.hypot(df.z, df.v).to_numpy()
        members, normal = np.argsort(size)[:50], np.array([1.0, 0.0])
        side = (ds.Z_std[members] - ds.Z_std[members[0]]) @ normal >= 0
        d = Discovery(center_index=int(members[0]), k=50, llr=1.0, normal=normal,
                      members=members, group1=side)
        p = placebo_tests(ds, d).p_values
        caught += (p["age"] <= 0.05) + (p["town"] <= 0.05)
        false += p["height"] <= 0.05
    assert caught >= 24 and false <= 5


def test_a_covariate_with_gaps_is_tested_on_the_rows_that_report_it():
    rng = np.random.default_rng(8)
    n = 200
    z = np.sort(rng.normal(size=n))
    jump = 2.0 * (z >= 0) + rng.normal(size=n)
    df = pd.DataFrame({"z": z, "T": (z >= 0).astype(float), "jumps": jump,
                       "gappy": np.where(rng.random(n) < 0.4, np.nan, jump)})
    ds = Dataset(df, DatasetSpec(treatment="T", forcing=["z"], covariates=["jumps", "gappy"]))
    assert ds.n == n
    center = int(np.argmin(np.abs(z)))
    d = Discovery(center_index=center, k=n, llr=1.0, normal=np.array([1.0]),
                  members=np.arange(n), group1=z >= 0)
    rep = placebo_tests(ds, d)
    assert rep.passed is False and max(rep.p_values.values()) < 0.05


def test_issue_34_vacuous_battery_reports_none_with_note():
    """Issue #34: a battery with NO testable covariate (the only covariate is
    the forcing column) must never be recorded as a real pass — ``passed`` is
    None (JSON null downstream), never True, with an explicit note saying the
    battery was vacuous (mirrors the ``placebo_dimension_tests`` precedent)."""
    rng = np.random.default_rng(5)
    n = 80
    z = rng.normal(size=n)
    center = int(np.argsort(z)[n // 2])
    df = pd.DataFrame({"z": z, "T": rng.binomial(1, 0.5, size=n).astype(float)})
    spec = DatasetSpec(treatment="T", outcome=None, forcing=["z"], covariates=["z"])
    ds = Dataset(df, spec)
    normal = np.array([1.0])
    group1 = ((ds.Z_std - ds.Z_std[center]) @ normal) >= 0
    d = Discovery(
        center_index=center, k=n, llr=1.0, normal=normal,
        members=np.arange(n), group1=group1,
    )
    rep = placebo_tests(ds, d)
    assert rep.passed is None  # not True: nothing was tested
    assert rep.p_values == {} and rep.p_holm == {}
    assert rep.m == 0
    assert rep.note is not None and "vacuous" in rep.note


def test_issue_3_text_is_one_test_and_ids_are_none():
    """Issue #3: every level of a text column used to be a test of its own, and those of an
    id or a date could never fail but diluted the correction for the others."""
    df, rng = _coin_flips(400, 11)
    df["height"] = rng.normal(size=400)
    df["town"] = rng.choice(["a", "b", "c"], 400)
    df["date"] = pd.date_range("2001-01-01", periods=400).strftime("%Y-%m-%d")
    rep = placebo_tests(*_at_the_median(df, ["height", "town", "date"]))
    assert set(rep.p_values) == {"height", "town"} and rep.m == 2 and rep.passed
    assert "hardly any repeated values" in rep.skipped["date"]
    df["town"] = np.where(df["z"] >= df["z"].median(), rng.choice(["a", "b"], 400), "c")
    assert placebo_tests(*_at_the_median(df, ["town"])).passed is False


def test_density_test_sees_rows_that_moved_across_the_cutoff():
    df, rng = _coin_flips(1500, 4)
    honest = density_test(*_at_the_median(df, []), np.random.default_rng(0))
    assert honest.passed is True and honest.low < 1 < honest.high
    middle = df["z"].median()
    moved = df["z"].between(middle - 0.3, middle, inclusive="left") & (rng.random(1500) < 0.7)
    df.loc[moved, "z"] = middle + rng.uniform(0, 0.3, int(moved.sum()))
    ds, _ = _at_the_median(df, [])
    center = int(np.flatnonzero(df["z"] == middle)[0]) if (df["z"] == middle).any() else int(
        df["z"].where(df["z"] >= middle).idxmin())
    d = Discovery(center_index=center, k=1500, llr=1.0, normal=np.array([1.0]),
                  members=np.arange(1500), group1=(ds.Z[:, 0] >= ds.Z[center, 0]))
    sorted_ = density_test(ds, d, np.random.default_rng(0))
    assert sorted_.passed is False and sorted_.ratio > 1.5


def test_density_test_says_when_it_cannot_tell():
    """Forty rows of a neighbourhood in two variables are too few to count."""
    ds, _ = make_synthetic(n=1500, zeta=4.0, kind="real", rng=np.random.default_rng(4))
    d = lord3_scan(ds, k=40, rng=np.random.default_rng(5)).discoveries[0]
    rep = density_test(ds, d, np.random.default_rng(0))
    assert rep.passed is None and np.isnan(rep.p_value) and "too few rows" in rep.note
    s = signed_distance(ds, d)
    assert s.shape == (d.members.size,) and np.isfinite(s).all()


def test_binned_poisson_jump_detects_gap():
    """Tripling the mass on [0, 0.1] of 2000 uniform[-1, 1] draws must yield a
    tiny p; the untouched symmetric sample must not.

    Recalibrated for issue #42 (mean-initialized IRLS, converges in ~4-5
    iterations; the old zero start exited the cap on this shape and the null
    p was seed-noisy): across seeds 0-4 the gap p is < 1e-7 on every seed
    and the null p is in [0.42, 0.89]. Seed 0 pinned per plan: gap
    p ~ 9.3e-10 < 0.01, null p ~ 0.89 > 0.05 — wide margin on both gates,
    and the draw is deterministic.
    """
    rng = np.random.default_rng(0)
    s = rng.uniform(-1.0, 1.0, 2000)
    bump = s[(s >= 0.0) & (s < 0.1)]
    s_gap = np.concatenate([s, bump, bump])  # mass on [0, 0.1] tripled
    assert binned_poisson_jump(s_gap).p_value < 0.01
    assert binned_poisson_jump(s).p_value > 0.05


def test_binned_poisson_jump_degenerate():
    """Constant input (< 2 distinct finite values) -> NaN p, NaN theta, NaN
    se — NaN, never 0. Same for empty and all-non-finite input."""
    rep = binned_poisson_jump(np.full(50, 3.7))
    assert np.isnan(rep.p_value) and np.isnan(rep.theta) and np.isnan(rep.se)
    rep_empty = binned_poisson_jump(np.array([]))
    assert np.isnan(rep_empty.p_value) and np.isnan(rep_empty.theta)
    assert np.isnan(rep_empty.se)
    rep_nan = binned_poisson_jump(np.array([np.nan, np.inf, -np.inf, 1.0]))
    assert np.isnan(rep_nan.p_value) and np.isnan(rep_nan.theta)
    assert np.isnan(rep_nan.se)


def test_binned_poisson_jump_smooth_null_calibrated():
    """Issue #42: with the zero-initialized IRLS the smooth-null fit exited
    at the iteration cap on ~100-count bins and reported a fabricated finite
    p that was seed-noisy (p = 0.0 at seed 3 on a plain uniform!). With the
    mean-initialized IRLS the fit converges in ~4 iterations and no smooth
    null rejects. Calibrated (n=2000 uniform[-1,1], seeds {0..4, 42}):
    p in [0.14, 0.89] — every seed clears the 0.01 gate by >= 14x."""
    for seed in (1, 3, 42):
        rng = np.random.default_rng(seed)
        rep = binned_poisson_jump(rng.uniform(-1.0, 1.0, 2000))
        assert rep.p_value > 0.01, f"seed {seed}: smooth null rejected (p={rep.p_value})"


def test_binned_poisson_jump_nonconvergence_is_nan():
    """Issue #42: a fit that exits the IRLS loop without converging must
    report NaN (p, theta, se) — never a fabricated finite statistic from
    wherever the iteration cap happened to leave beta (NaN-never-0.0)."""
    rng = np.random.default_rng(0)
    s = rng.uniform(-1.0, 1.0, 2000)
    bump = s[(s >= 0.0) & (s < 0.1)]
    rep = binned_poisson_jump(np.concatenate([s, bump, bump]), max_iter=1)
    assert np.isnan(rep.p_value) and np.isnan(rep.theta) and np.isnan(rep.se)


def test_binned_poisson_jump_window():
    """Issue #42: ``window`` restricts the fit to |s| <= window so the GLM
    tests the LOCAL density jump instead of binning the full data range.

    Far-mass invariance: mass entirely outside the window must not move the
    statistic — the report on (base + far mass, window=w) equals the report
    on the base sample alone at the same window, bitwise (issue #43 pins the
    windowed edges to [-w, w], so the comparison holds regardless of the
    realized data range). Localization (seed 3, calibrated): 4000
    uniform[-10,10] plus 300 planted on [-0.4, 0): the windowed fit
    concentrates the statistic (|theta| 2.1 vs 0.42 diluted, p ~1e-35 vs
    ~2e-12). The <2-distinct-values guard applies AFTER subsetting: a window
    that empties the sample yields NaN, never a crash or 0."""
    rng = np.random.default_rng(7)
    base = rng.uniform(-0.5, 0.5, 1500)
    far = rng.uniform(2.0, 3.0, 500)
    rep_base = binned_poisson_jump(base, window=0.5)
    rep_win = binned_poisson_jump(np.concatenate([base, far]), window=0.5)
    assert rep_win.p_value == rep_base.p_value  # bitwise
    assert rep_win.theta == rep_base.theta
    assert rep_win.se == rep_base.se

    rng = np.random.default_rng(3)
    sb = np.concatenate([rng.uniform(-10.0, 10.0, 4000), rng.uniform(-0.4, 0.0, 300)])
    rep_full = binned_poisson_jump(sb)
    rep_local = binned_poisson_jump(sb, window=1.0)
    assert abs(rep_local.theta) > abs(rep_full.theta)
    assert rep_local.p_value < 1e-20

    rep_empty = binned_poisson_jump(np.array([5.0, 6.0, 7.0]), window=1.0)
    assert np.isnan(rep_empty.p_value) and np.isnan(rep_empty.theta)
    assert np.isnan(rep_empty.se)


def test_binned_poisson_jump_pins_bin_edge_at_zero():
    """Issue #43: edges ran min(s) -> max(s) with no regard for the cutoff,
    so with asymmetric support one bin straddled 0 and its observations were
    assigned wholesale to the sign of the bin MID — mixing the two sides,
    attenuating theta, and letting the far tail (via min/max) silently steer
    the side split. Edges are now built per side, pinned at 0, with a
    log-bin-width exposure offset so unequal per-side widths cannot
    masquerade as a jump.

    Exact-grid pin: with window=1.0 the edges are deterministic (10 bins per
    side, width 0.1); atoms at the 20 bin centers with 10 copies/bin left and
    20 copies/bin right are a perfect piecewise-constant fit, so theta must
    equal ln 2 to machine precision (old min->max edges misalign with the
    atoms and miss). Statistical pin (x4 jump, support [-3, 0.6], 6000 left /
    4800 right): calibrated over seeds 0-7 the new error |theta - ln 4| is
    <= 0.036 while the old edges attenuate by 0.115-0.278 on every seed;
    seed 0 pinned (error 0.001 vs 0.226) with gate 0.08."""
    centers = -0.95 + 0.1 * np.arange(20)
    s = np.concatenate([np.repeat(centers[:10], 10), np.repeat(centers[10:], 20)])
    rep = binned_poisson_jump(s, window=1.0)
    assert np.isclose(rep.theta, np.log(2.0), atol=1e-8)

    rng = np.random.default_rng(0)
    s4 = np.concatenate([rng.uniform(-3.0, 0.0, 6000), rng.uniform(0.0, 0.6, 4800)])
    rep4 = binned_poisson_jump(s4)
    assert abs(rep4.theta - np.log(4.0)) < 0.08
    assert rep4.p_value < 1e-100


def test_binned_poisson_jump_one_sided_support_is_nan():
    """Issue #43: with every observation on one side of the cutoff there is
    no jump to test; the old code still fit the GLM (side indicator constant
    across bins) and returned a fabricated finite theta. NaN, never 0."""
    rep = binned_poisson_jump(np.linspace(0.5, 3.0, 50))
    assert np.isnan(rep.p_value) and np.isnan(rep.theta) and np.isnan(rep.se)
    rep_neg = binned_poisson_jump(-np.linspace(0.5, 3.0, 50))
    assert np.isnan(rep_neg.p_value) and np.isnan(rep_neg.theta)


def test_binned_poisson_jump_min_per_side_guard():
    """Issue #44: 2 observations on one side of the cutoff (the Epoch shape,
    19/2 at n=21) still returned a finite theta from <= 2 informative bins of
    a 4-parameter GLM (20/1 returned theta = -175). Below ``min_per_side``
    (default 5) the report must refuse with NaN and say why (n_left, n_right,
    note) — NaN, never 0."""
    rng = np.random.default_rng(0)
    s = np.concatenate([-rng.uniform(0.1, 3.0, 19), rng.uniform(0.0, 3.0, 2)])
    rep = binned_poisson_jump(s)
    assert np.isnan(rep.p_value) and np.isnan(rep.theta) and np.isnan(rep.se)
    assert rep.n_left == 19 and rep.n_right == 2
    assert rep.note is not None and "5" in rep.note

    # 20/1 (the theta = -175 shape) refuses identically
    s2 = np.concatenate([-rng.uniform(0.1, 3.0, 20), rng.uniform(0.0, 3.0, 1)])
    rep2 = binned_poisson_jump(s2)
    assert np.isnan(rep2.theta) and rep2.n_right == 1

    # the boundary runs: 5/5 at the default returns a finite report
    s3 = np.concatenate([-rng.uniform(0.1, 3.0, 5), rng.uniform(0.0, 3.0, 5)])
    rep3 = binned_poisson_jump(s3)
    assert np.isfinite(rep3.p_value) and rep3.n_left == 5 and rep3.n_right == 5
    assert rep3.note is None

    # explicit override: min_per_side=2 lets the 19/2 shape through, noted or not
    rep4 = binned_poisson_jump(s, min_per_side=2)
    assert np.isfinite(rep4.p_value)

    # side convention matches the bin indicator: s >= 0 counts as right, so a
    # right side made only of exact zeros is counted there (and the support
    # then fails to straddle the cutoff -> NaN with the counts surfaced)
    z = np.concatenate([-rng.uniform(0.1, 1.0, 10), np.zeros(6)])
    repz = binned_poisson_jump(z)
    assert repz.n_left == 10 and repz.n_right == 6
    assert np.isnan(repz.p_value)


def test_density_report_carries_wald_se():
    """Issue #41: the Wald SE the GLM already computes must be surfaced as
    ``DensityReport.se`` — reverse-engineering it as theta/isf(p/2) breaks
    when p underflows to exactly 0.0 (isf -> inf) and is 0/0 when theta == 0.

    Benign regime (task-4 seed-0 tripled-mass draw): se is finite, positive,
    and internally consistent with the reported Wald p. Extreme regime
    (right-side mass x100, n=20000): the reported p underflows toward 0 so
    the isf hack degenerates, yet se stays finite and positive."""
    from scipy import stats

    rng = np.random.default_rng(0)
    s = rng.uniform(-1.0, 1.0, 2000)
    bump = s[(s >= 0.0) & (s < 0.1)]
    rep = binned_poisson_jump(np.concatenate([s, bump, bump]))
    assert np.isfinite(rep.se) and rep.se > 0
    assert np.isclose(rep.p_value, 2 * stats.norm.sf(abs(rep.theta / rep.se)))

    rng = np.random.default_rng(1)
    s_extreme = np.concatenate(
        [rng.uniform(-1.0, 0.0, 200), rng.uniform(0.0, 1.0, 20000)]
    )
    rep_x = binned_poisson_jump(s_extreme)
    assert np.isfinite(rep_x.se) and rep_x.se > 0
    assert rep_x.p_value < 1e-8
