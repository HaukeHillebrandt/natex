"""Tests for the SuDDDS driver (Algorithms 6-7) — phase 3, task 5.

Covers the audit-11 repair (global incumbent across windows AND restarts),
the audit-12 repair (minimum two-sided support for every cutoff candidate),
y-blindness of the whole scan, planted (t0, subset) recovery through all
three methods, model auto-dispatch (audit 19), and determinism.
"""

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic_did import make_did_synthetic
from natex.did import suddds
from natex.did.panel import build_panel
from natex.did.statistics import double_beta_llr_masks, window_stats
from natex.did.suddds import Sides, default_windows, optimize_t0, suddds_scan

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def planted_frame(seed: int, n: int = 1500, zeta: float = 8.0, binary: bool = False):
    """m=3 dims x V=4 values, T=10 periods; persistent step zeta on dim0 in {1, 3} at t >= 5.

    The step is persistent (standard DD adoption), so T0 = 5 is the ONLY
    treatment discontinuity — a transient bump would plant a second, equally
    real cutoff at its offset.
    """
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(n, 3))
    t = rng.integers(0, 10, size=n).astype(float)
    truth = np.isin(codes[:, 0], [1, 3])
    post = t >= 5.0
    if binary:
        p = 0.2 + 0.6 * (truth & post)
        theta = (rng.random(n) < p).astype(float)
    else:
        theta = rng.normal(0.0, 1.0, size=n) + zeta * (truth & post)
    df = pd.DataFrame(
        {
            "d0": codes[:, 0],
            "d1": codes[:, 1],
            "d2": codes[:, 2],
            "time": t,
            "theta": theta,
        }
    )
    return df, truth


def make_dataset(df: pd.DataFrame, outcome: str | None = None) -> Dataset:
    spec = DatasetSpec(
        treatment="theta",
        outcome=outcome,
        forcing=[],
        covariates=["d0", "d1", "d2"],
        time="time",
    )
    return Dataset(df, spec)


def f_score(found: np.ndarray, truth: np.ndarray) -> float:
    tp = float(np.sum(found & truth))
    if tp == 0.0:
        return 0.0
    precision = tp / float(np.sum(found))
    recall = tp / float(np.sum(truth))
    return 2.0 * precision * recall / (precision + recall)


def fingerprint(result):
    """Bitwise-comparable summary of every discovery."""
    return [
        (
            d.llr,
            d.t0,
            d.window,
            d.model,
            d.method,
            d.mask.tobytes(),
            tuple(sorted((k, tuple(v)) for k, v in d.subset_values.items())),
        )
        for d in result.discoveries
    ]


def db_factory(t, r, sigma2, W):
    """make_evaluator closure for optimize_t0: double-beta LLR at each candidate T0."""

    def make(T0):
        ws = window_stats(t, r, sigma2, T0, W)

        def ev(M):
            return double_beta_llr_masks(ws, M)

        return ev, ws

    return make


# ---------------------------------------------------------------------------
# y-blindness: the scan NEVER reads the outcome
# ---------------------------------------------------------------------------


def test_y_blindness_bitwise_identical():
    df, _ = planted_frame(seed=2, n=400)
    df_real = df.assign(y=2.0 * df["theta"].to_numpy() + 0.1)
    df_garbage = df.assign(y=1e12)

    def run(dataset):
        return suddds_scan(
            dataset,
            windows=(3.0,),
            restarts=2,
            rng=np.random.default_rng(11),
        )

    fp_real = fingerprint(run(make_dataset(df_real, outcome="y")))
    fp_garbage = fingerprint(run(make_dataset(df_garbage, outcome="y")))
    fp_none = fingerprint(run(make_dataset(df, outcome=None)))
    assert fp_real == fp_garbage == fp_none
    assert len(fp_real) >= 1  # the scan actually found something to compare


# ---------------------------------------------------------------------------
# planted (t0, subset) recovery for all three methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("greedy", {}),
        ("wcc", {"exhaustive_max_values": 1}),  # force the WCC priority branch
        ("single_delta", {}),
    ],
)
def test_planted_recovery(method, kwargs):
    # Calibration (zeta=8, n=1500, restarts=8, rng seed 0): data seeds
    # 2, 5, 7, 29 recover t0 = 5.0 exactly with F = 1.0 for all three methods;
    # seed 13 + greedy alone converges to a trend-leakage local optimum (the
    # documented Alg 6 multi-modality — restarts=16 or any rng seed 1-4
    # recovers it). Seed 7 pinned; the 0.9 F threshold carries a wide margin.
    df, truth = planted_frame(seed=7)
    result = suddds_scan(
        make_dataset(df),
        windows=(3.0,),
        restarts=8,
        method=method,
        rng=np.random.default_rng(0),
        **kwargs,
    )
    top = result.discoveries[0]
    assert top.t0 == 5.0
    assert f_score(top.mask, truth) >= 0.9
    assert top.model == "normal"
    assert top.method == method
    assert top.llr > 0.0


# ---------------------------------------------------------------------------
# global incumbent across windows/restarts (audit item 11)
# ---------------------------------------------------------------------------


def test_global_incumbent_across_windows():
    # W=3 matches the planted step onset; W=2 (processed LAST) truncates the
    # window and scores strictly lower. An implementation that returned the
    # last window's best instead of the global incumbent would fail.
    # Calibration (restarts=8, rng seed 0): data seeds 2, 5, 7, 13, 29 all
    # give top window 3.0, t0 5.0, and a strictly weaker W=2-only optimum
    # (llr ~262-290 vs ~201-220); seed 7 pinned.
    df, truth = planted_frame(seed=7)
    both = suddds_scan(
        make_dataset(df),
        windows=(3.0, 2.0),
        restarts=8,
        rng=np.random.default_rng(0),
    )
    only_small = suddds_scan(
        make_dataset(df),
        windows=(2.0,),
        restarts=8,
        rng=np.random.default_rng(0),
    )
    top = both.discoveries[0]
    assert top.window == 3.0
    assert top.t0 == 5.0
    # [0] is the incumbent: the max over ALL recorded local optima
    assert top.llr == max(d.llr for d in both.discoveries)
    assert top.llr > only_small.discoveries[0].llr
    # ranked descending, deduped on (mask, t0)
    llrs = [d.llr for d in both.discoveries]
    assert llrs == sorted(llrs, reverse=True)
    keys = [(d.mask.tobytes(), d.t0) for d in both.discoveries]
    assert len(keys) == len(set(keys))
    assert both.top(1) == [top]


# ---------------------------------------------------------------------------
# minimum two-sided support (audit item 12)
# ---------------------------------------------------------------------------


def test_optimize_t0_min_side():
    # candidates {4, 5}: T0=4 has an empty pre side; T0=5 has 2 pre records.
    t = np.array([4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    r = np.array([0.1, -0.2, 3.0, 3.1, 2.9, 3.2, 3.0])
    sigma2 = np.ones_like(t)
    mask = np.ones(t.size, dtype=bool)
    make = db_factory(t, r, sigma2, W=2.0)
    assert optimize_t0(make, t, mask, W=2.0, min_side=3) is None
    got = optimize_t0(make, t, mask, W=2.0, min_side=2)
    assert got is not None
    t0, llr = got
    assert t0 == 5.0
    assert np.isfinite(llr) and llr > 0.0


def test_optimize_t0_candidates_restricted_to_subset():
    t = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    r = np.zeros_like(t)
    mask = np.array([True, True, True, True, False])  # 9.0 is outside the subset
    make = db_factory(t, r, np.ones_like(t), W=10.0)
    got = optimize_t0(make, t, mask, W=10.0, min_side=2)
    assert got is not None
    assert got[0] in {1.0, 2.0, 3.0, 4.0}  # never the out-of-subset time


def test_scan_terminates_when_no_cutoff_qualifies():
    # Every candidate has an empty side within W=1: t in {0, 5} only.
    rng = np.random.default_rng(3)
    n = 60
    df = pd.DataFrame(
        {
            "d0": rng.integers(0, 3, size=n),
            "time": np.repeat([0.0, 5.0], n // 2),
            "theta": rng.normal(0.0, 1.0, size=n),
        }
    )
    spec = DatasetSpec(
        treatment="theta", outcome=None, forcing=[], covariates=["d0"], time="time"
    )
    result = suddds_scan(
        Dataset(df, spec), windows=(1.0,), restarts=3, rng=np.random.default_rng(0)
    )
    assert result.discoveries == []  # incumbent stays empty; no exception, no score


# ---------------------------------------------------------------------------
# determinism and rng policy
# ---------------------------------------------------------------------------


def test_determinism_same_seed():
    df, _ = planted_frame(seed=5, n=400)

    def run(seed):
        return suddds_scan(
            make_dataset(df),
            windows=(3.0, 2.0),
            restarts=3,
            rng=np.random.default_rng(seed),
        )

    assert fingerprint(run(4)) == fingerprint(run(4))


def test_rng_required():
    df, _ = planted_frame(seed=5, n=100)
    with pytest.raises(ValueError):
        suddds_scan(make_dataset(df), windows=(3.0,), rng=None)


# ---------------------------------------------------------------------------
# model auto-dispatch (audit item 19)
# ---------------------------------------------------------------------------


def test_auto_model_dispatch_binary():
    df, _ = planted_frame(seed=9, n=300, binary=True)
    result = suddds_scan(
        make_dataset(df),
        windows=(3.0,),
        restarts=2,
        method="greedy",
        rng=np.random.default_rng(1),
    )
    assert result.model == "bernoulli"


def test_auto_model_dispatch_continuous():
    df, _ = planted_frame(seed=9, n=300)
    result = suddds_scan(
        make_dataset(df),
        windows=(3.0,),
        restarts=2,
        method="greedy",
        rng=np.random.default_rng(1),
    )
    assert result.model == "normal"


def test_forced_normal_on_binary_theta_allowed():
    # thesis-parity path: traffic-stop counts were forced through a Normal model
    df, _ = planted_frame(seed=9, n=300, binary=True)
    result = suddds_scan(
        make_dataset(df),
        windows=(3.0,),
        restarts=2,
        model="normal",
        rng=np.random.default_rng(1),
    )
    assert result.model == "normal"


def test_single_delta_requires_normal_model():
    df, _ = planted_frame(seed=9, n=300, binary=True)
    with pytest.raises(ValueError):
        suddds_scan(
            make_dataset(df),
            windows=(3.0,),
            method="single_delta",
            model="bernoulli",
            rng=np.random.default_rng(1),
        )
    with pytest.raises(ValueError):  # auto-resolves to bernoulli -> still raises
        suddds_scan(
            make_dataset(df),
            windows=(3.0,),
            method="single_delta",
            model="auto",
            rng=np.random.default_rng(1),
        )


def test_bernoulli_model_requires_binary_theta():
    df, _ = planted_frame(seed=9, n=300)
    with pytest.raises(ValueError):
        suddds_scan(
            make_dataset(df),
            windows=(3.0,),
            model="bernoulli",
            method="greedy",
            rng=np.random.default_rng(1),
        )


# ---------------------------------------------------------------------------
# default window grid (spec section 10: unreported hyperparameter)
# ---------------------------------------------------------------------------


def test_default_windows_grid():
    t = np.tile(np.arange(10.0), 5)
    # span=9, step=1: (9/8, 9/4, 9/2) -> snapped up, each >= 2*step -> (2, 3, 5)
    assert default_windows(t) == (2.0, 3.0, 5.0)


def test_default_windows_needs_time_variation():
    with pytest.raises(ValueError):
        default_windows(np.zeros(10))


def test_invalid_arguments():
    df, _ = planted_frame(seed=5, n=100)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        suddds_scan(make_dataset(df), windows=(3.0,), method="bogus", rng=rng)
    with pytest.raises(ValueError):
        suddds_scan(make_dataset(df), windows=(3.0,), restarts=0, rng=rng)
    with pytest.raises(ValueError):
        suddds_scan(make_dataset(df), windows=(-1.0,), rng=rng)
    with pytest.raises(ValueError):
        suddds_scan(make_dataset(df), windows=(3.0,), model="bogus", rng=rng)


# ---------------------------------------------------------------------------
# difference in differences: the group against the rest
# ---------------------------------------------------------------------------


def unit_panel(policy, seed: int = 0, n_units: int = 26, periods: int = 16, **attributes):
    """One row per unit and year; ``policy(unit, year, rng)`` fills the policy column."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(n_units), periods)
    year = np.tile(np.arange(2000, 2000 + periods), n_units)
    df = pd.DataFrame({"unit": unit, "year": year, "theta": policy(unit, year, rng)})
    for name, values in attributes.items():
        df[name] = np.asarray(values)[unit]
    spec = DatasetSpec(treatment="theta", outcome=None, forcing=[], time="year", unit="unit",
                       covariates=list(attributes))
    return Dataset(df.astype({"theta": float}), spec)


def scan(ds, seed: int = 0, **kwargs):
    return suddds_scan(ds, model="normal", rng=np.random.default_rng(seed), **kwargs)


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("n_treated", [1, 3, 7, 13, 18])
def test_the_scan_names_the_units_that_adopted(n_treated, degree):
    # A textbook policy column. With a fitted trend (degree 1, the old default) the scan
    # used to name the units that never changed whenever fewer than 40% were treated.
    ds = unit_panel(lambda u, y, rng: (u < n_treated) & (y >= 2005))
    top = scan(ds, degree=degree).discoveries[0]
    assert top.subset_values == {"unit": list(range(n_treated))} and top.t0 == 2005.0
    assert top.extras["delta_hat"] == pytest.approx(1.0)


@pytest.mark.parametrize("n_treated", [3, 8, 13, 18])
def test_a_dose_that_jumps_on_top_of_a_common_trend(n_treated):
    # a minimum wage that creeps up everywhere and jumps by 3 in some states
    ds = unit_panel(lambda u, y, rng: 5 + 0.05 * (y - 2000) + 3 * ((u < n_treated) & (y >= 2009))
                    + rng.normal(0, 0.05, u.size))
    top = scan(ds).discoveries[0]
    assert top.subset_values == {"unit": list(range(n_treated))} and top.t0 == 2009.0
    assert top.extras["delta_hat"] == pytest.approx(3.0, abs=0.1)


@pytest.mark.parametrize("n_treated", [4, 13, 19])
@pytest.mark.parametrize("phase", range(5))
def test_ups_and_downs_that_everybody_shares_do_not_turn_the_group_around(phase, n_treated):
    """A fee creeps up by .5 a year and falls back every fifth year, in all units alike. That
    typical step was taken for a drift of 4 in eight years, and the units without the jump of 3
    were named: they had "moved" more."""
    ds = unit_panel(lambda u, y, rng: 0.5 * ((y + phase) % 5) + 3 * ((u < n_treated) & (y >= 2008))
                    + rng.normal(0, 0.3, u.size))
    top = scan(ds).discoveries[0]
    assert top.subset_values == {"unit": list(range(n_treated))} and top.t0 == 2008.0


@pytest.mark.parametrize("n_treated", [4, 13, 22])
@pytest.mark.parametrize("drift", [-0.3, 0.0])
def test_only_what_both_sides_share_is_a_drift(drift, n_treated):
    """The units start between 2006 and 2010, so their average rises: most of the table rises
    with them, and yet the others did not. A fall that all units share is another matter."""
    ds = unit_panel(lambda u, y, rng: drift * (y - 2000) + rng.normal(0, 0.3, u.size)
                    + 3 * ((u < n_treated) & (y >= 2006 + u % 5)))
    top = scan(ds).discoveries[0]
    assert top.subset_values == {"unit": list(range(n_treated))}


def test_how_far_each_side_moved_by_itself():
    """Against least squares with a level per unit, in a table with holes: the slopes come from
    all periods, the moves from the years around the date, and only the slope that both sides
    share is taken out."""
    full = unit_panel(lambda u, y, rng: (0.4 + 0.2 * (u < 3)) * (y - 2000)
                      + 2 * ((u < 3) & (y >= 2006)) + rng.normal(0, 1, u.size), 4, 9, 12)
    panel = build_panel(Dataset(full.df[np.random.default_rng(1).random(full.n) > 0.2], full.spec))
    t, after, near = panel.t, (panel.t >= 2006) * 1.0, np.abs(panel.t - 2005.5) < 4

    def beside(rows, v, *columns):
        X = np.column_stack([*columns, *(panel.unit == k for k in range(9))])
        return np.linalg.lstsq(X[rows], v[rows], rcond=None)[0][0]

    both = [panel.unit < 3, panel.unit >= 3]
    shared = min(beside(side, panel.theta, t, after) for side in both)
    want = [abs(beside(side & near, panel.theta, after) - shared * beside(side & near, t, after))
            for side in both]
    sides = Sides(panel, panel.unit, np.ones(panel.n))
    rows = sides.at(2006.0, 4.0)
    moved, others = sides.moves(rows[:3].sum(axis=0)[None], rows.sum(axis=0))
    assert shared > 0 and (moved[0], others[0]) == pytest.approx(want)


def test_a_change_everybody_got_is_no_discovery():
    assert scan(unit_panel(lambda u, y, rng: y >= 2008)).discoveries == []


@pytest.mark.parametrize("policy", [
    lambda unit, year, rng: unit % 3,  # its residuals are all zero, and that was a traceback
    lambda unit, year, rng: rng.normal(size=26)[unit],  # a group was named in rounding errors
])
@pytest.mark.parametrize("degree", [0, 1])
def test_a_treatment_that_never_changes_is_no_discovery(policy, degree):
    assert not scan(unit_panel(policy, region=np.arange(26) % 2), degree=degree).discoveries


def test_without_a_column_that_describes_a_group_there_is_no_discovery():
    df = pd.DataFrame({"time": np.tile(np.arange(10.0), 20),
                       "theta": np.random.default_rng(0).normal(size=200)})
    spec = DatasetSpec(treatment="theta", outcome=None, forcing=[], covariates=[], time="time")
    res = scan(Dataset(df, spec))
    assert res.discoveries == [] and res.complete


def test_an_attribute_names_the_group_when_it_fits():
    # take-up rises from 20% to 80% in the north; 'odd' says nothing
    north = np.repeat(["north", "south"], [10, 16])

    def policy(u, y, rng):
        return rng.random(u.size) < np.where((u < 10) & (y >= 2008), 0.8, 0.2)

    hits = 0
    for seed in range(10):
        ds = unit_panel(policy, seed, region=north, odd=np.arange(26) % 2)
        top = scan(ds, seed).discoveries[0]
        hits += top.subset_values == {"region": ["north"]} and abs(top.t0 - 2008) <= 1
    assert hits >= 9


@pytest.mark.parametrize("treated, name", [
    ([12], {"unit": [12]}), ([12, 13], {"unit": [12, 13]}),
    ([1, 17], {"a": [1], "b": [0]}),  # as many units as values
])
def test_a_few_units_go_by_their_own_names(treated, name):
    """Two classes of old sales together fit California alone, and one of four values each is
    cheaper to name than one of 39 states. Nobody would recognise it."""
    ds = unit_panel(lambda u, y, rng: np.isin(u, treated) & (y >= 2008),
                    a=np.arange(26) % 4, b=np.arange(26) // 4 % 4)
    top = scan(ds).discoveries[0]
    assert top.subset_values == name and top.t0 == 2008
    assert set(ds.df["unit"][top.mask]) == set(treated)


def test_columns_that_say_nothing_are_no_cheap_name():
    """Seven columns of four classes fit one state of 39 by chance: two classes cost less than
    one of 39 names, as long as the choice of two columns out of seven was free."""
    codes = np.random.default_rng(0).integers(0, 4, (7, 39))
    ds = unit_panel(lambda u, y, rng: (u == 3) & (y >= 2012), n_units=39, periods=31,
                    **{f"c{i}": c for i, c in enumerate(codes)})
    alone, among = scan(ds, dims=["unit"]).discoveries[0], scan(ds).discoveries[0]
    assert among.subset_values == alone.subset_values == {"unit": [3]}
    assert among.llr == pytest.approx(alone.llr)


def test_every_way_to_search_asks_the_same_price_for_a_name():
    ds = unit_panel(lambda u, y, rng: rng.normal(size=u.size), n_units=60, periods=4,
                    a=np.arange(60) % 3, b=np.arange(60) // 3 % 4, c=np.arange(60) // 12 % 2)
    level = build_panel(ds).select([0, 1, 2])
    for part, sets in ((level, 4096), (level, 0), (level.select([0, 1]), 0)):
        P = int(part.profile_id.max()) + 1
        C, B = np.random.default_rng(0).normal(size=P), np.ones(P)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(suddds, "_MAX_SETS", sets)  # 0: runs of ordered values
            groups = suddds._Groups.lay_out(part, 1e9, level.m)
        sums, rank = groups.sums(C, B)
        for g in np.flatnonzero(sums[:, 1] > 0.0):
            included = groups.state(int(g), rank, B).included
            used = [inc for inc in included if not inc.all()]
            sizes = sorted(np.log(inc.size - 1) for inc in used)
            want = (sum(suddds._log_choose(inc.size, inc.sum()) for inc in used)
                    + suddds._log_choose(3, len(used)) + sum(sizes[:-1]))
            assert sums[g, 2] == pytest.approx(want)
            assert suddds._naming_cost(included, level.m) == pytest.approx(want)


@pytest.mark.parametrize(("periods", "missing"), [(2, 0.05), (2, 0.1), (3, 0.3)])
def test_people_who_miss_a_wave_are_no_reason_to_name_everybody_else(periods, missing):
    """43 of 300 people start a benefit between two waves, and one row in ten is missing. The
    group was "244 people": everybody who came twice, with 35 of the 43 among them."""
    full = unit_panel(lambda u, y, rng: (u % 7 == 0) & (y >= 2001), n_units=300, periods=periods)
    df = full.df[np.random.default_rng(0).random(full.n) >= missing]
    top = scan(Dataset(df, full.spec), degree=0).discoveries[0]
    law = df.groupby("unit")["theta"]
    assert top.subset_values == {"unit": list(law.max()[law.max() > law.min()].index)}
    assert top.t0 == 2001 and top.extras["delta_hat"] == pytest.approx(1.0)


@pytest.mark.parametrize("n_units", [50, 1100])
def test_names_of_units_are_a_way_of_their_own_to_name_a_group(n_units):
    """Next to a region, names of 50 states made the search random, and 1,100 names ended in an
    OverflowError: every set of names was combined with every set of regions."""
    names = np.array([f"n{i:04d}" for i in np.random.default_rng(0).permutation(n_units)])
    region = np.array(list("NESW"))[np.arange(n_units) % 4]
    ds = unit_panel(lambda u, y, rng: (u % 7 == 3) & (y >= 2003), n_units=n_units, periods=6,
                    name=names, region=region)
    top = scan(ds).discoveries[0]
    assert top.subset_values == {"name": sorted(names[np.arange(n_units) % 7 == 3])}
    in_a_region = unit_panel(lambda u, y, rng: (u % 4 == 1) & (y >= 2003), n_units=n_units,
                             periods=6, name=names, region=region)
    assert scan(in_a_region).discoveries[0].subset_values == {"region": ["E"]}


def test_the_answer_does_not_depend_on_the_random_seed():
    def policy(u, y, rng):
        return rng.random(u.size) < np.where((u % 4 < 2) & (y >= 2008), 0.6, 0.3)

    codes = np.random.default_rng(3).integers(0, 4, size=(2, 26))
    ds = unit_panel(policy, 1, a=codes[0], b=codes[1], c=np.arange(26) % 4)
    runs = [fingerprint(scan(ds, seed)) for seed in range(3)]
    assert runs[0] == runs[1] == runs[2] and len(runs[0]) > 5


# ---------------------------------------------------------------------------
# more possible groups than can be tried one by one
# ---------------------------------------------------------------------------


def table_of(sizes, hit, seed: int = 0, jump: float = 12.0, n: int | None = None):
    """Columns a, b, ... with so many values each. The policy of the rows of ``hit`` jumps in
    2013; without ``n`` there is one unit for each combination, else n units at random."""
    if n is None:
        codes = np.indices(sizes).reshape(len(sizes), -1)
    else:
        codes = np.random.default_rng(seed + 100).integers(
            0, np.array(sizes)[:, None], (len(sizes), n))
    names = {c: np.char.add(c, v.astype(str)) for c, v in zip("abcdefghijklmnop", codes)}
    treated = hit(*codes)
    return unit_panel(
        lambda u, y, rng: rng.normal(0, 1, u.size) + jump * (treated[u] & (y >= 2013)),
        seed, codes.shape[1], 24, **names)


@pytest.mark.parametrize("sizes", [(9, 4), (9, 5), (12, 4), (30, 9), (50, 4)])
def test_one_cell_of_a_large_grid_is_found_whatever_the_seed(sizes):
    # From 4,096 possible groups on, random starts used to miss it in 7 to 10 of 10 tables.
    ds = table_of(sizes, lambda a, b: (a == 2) & (b == 1))
    for seed in range(2):
        found = scan(ds, seed)
        assert found.discoveries[0].subset_values == {"a": ["a2"], "b": ["b1"]}
        assert found.discoveries[0].t0 == 2013 and found.complete and found.notes == []


@pytest.mark.parametrize("seed", range(6))
def test_runs_of_ordered_values_miss_no_better_group(seed, monkeypatch):
    # Two groups changed, and noise is large: the best group is no neat rectangle.
    ds = table_of((6, 3, 2), lambda a, b, c: (a < 2) & (b == 1) | (a == 4) & (c == 1), seed, 1.0)
    monkeypatch.setattr(suddds, "_log_choose", lambda n, k: np.zeros(np.broadcast(n, k).shape))
    every = scan(ds).discoveries[0]
    monkeypatch.setattr(suddds, "_MAX_SETS", 0)
    run = scan(ds).discoveries[0]
    assert (run.llr, run.t0) == pytest.approx((every.llr, every.t0))


@pytest.mark.parametrize(("sizes", "tried"), [((4,) * 12, "that one of them describes"),
                                              ((5,) * 6, "that at most 2 of them describe")])
def test_a_search_that_cannot_try_every_group_says_so(sizes, tried):
    ds = table_of(sizes, lambda a, b, *_: (a == 0) & (b == 0), n=200, jump=3.0)
    found = scan(ds)
    assert found.discoveries[0].subset_values == {"a": ["a0"], "b": ["b0"]}
    assert not found.complete and len(found.notes) == 1
    names = ", ".join("abcdefghijkl"[: len(sizes)])
    assert found.notes[0].startswith(f"search not complete: {names} can describe too many groups")
    assert f"All groups {tried} were tried" in found.notes[0]
    assert "8 starting points" in found.notes[0]


def test_the_result_says_which_columns_could_not_describe_the_group():
    """Searches of cars rise in the north. Their legal basis changes from year to year, so it
    cannot say who was treated, and it was left out without a word."""
    ds = unit_panel(lambda u, y, rng: rng.normal(0, 1, u.size) + 6.0 * ((u < 9) & (y >= 2008)),
                    region=np.repeat(["north", "south"], [9, 17]))
    basis = np.random.default_rng(1).choice(["consent", "warrant"], ds.n)
    many = {f"count_{i:02d}": np.random.default_rng(i).normal(size=ds.n) for i in range(14)}
    df = ds.df.assign(search_basis=basis, **many)
    first = ", ".join(list(many)[:11])
    for more, names in (([], "search_basis"),
                        (list(many), f"search_basis, {first} and 3 more")):
        found = scan(Dataset(df, ds.spec.model_copy(
            update={"covariates": ["region", "search_basis", *more]})))
        assert found.discoveries[0].subset_values == {"region": ["north"]} and found.complete
        assert found.notes == ["not used to describe the group, because the values change within "
                               f"a unit: {names}"]


@pytest.mark.parametrize(("n", "said"), [(1500, True), (15000, False)])
def test_few_rows_for_each_combination_are_too_few_to_tell_who_changed(n, said):
    """People without a name or number, seen once: each combination of what describes them is
    compared with itself, before and after."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.integers(0, 8, n).astype(str) for c in "abcd"}).assign(
        year=rng.integers(2000, 2010, n), theta=rng.normal(size=n))
    df = df if said else df.assign(d="0")
    found = scan(Dataset(df, DatasetSpec(treatment="theta", outcome=None, forcing=[],
                                         covariates=list("abcd"), time="year")))
    few = [note for note in found.notes if "rows for each combination" in note]
    assert len(few) == said and all("a, b, c, d" in note for note in few)


def test_a_group_is_found_among_people_who_were_seen_once():
    """The design of the thesis (6.4.1) with 2,000 people: two values in each of two of four
    columns, 4,096 combinations. Each combination was compared with itself, which says nothing
    about people seen once, and the group was never found."""
    ds, truth = make_did_synthetic(n=2000, zeta=10.0, rng=np.random.default_rng(50))
    names = ds.df[ds.spec.covariates].astype(int).astype(str)  # as numbers they would be binned
    found = scan(Dataset(ds.df.assign(**names), ds.spec))
    best = found.discoveries[0]
    assert np.array_equal(best.mask, truth.record_mask) and best.t0 == truth.t0
    assert not found.complete and "the p-value takes every row for a person of its own" in (
        found.notes[0])
