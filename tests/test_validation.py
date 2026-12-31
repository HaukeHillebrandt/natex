import numpy as np
import pandas as pd

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic import make_synthetic
from natex.rdd.lord3 import Discovery, lord3_scan
from natex.validate.density import density_test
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
