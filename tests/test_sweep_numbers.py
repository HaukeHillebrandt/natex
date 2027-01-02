"""Numbers and checks of the sweep that a reader takes at their word: gaps before a policy, what
is left without a single unit, how many assignments were larger, intervals that few rows carry."""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from natex.sweep.breaks import row_scanner
from natex.sweep.columns import build_table
from natex.sweep.designs import Test as Question
from natex.sweep.did import (
    GroupSeries,
    adoption_effect,
    gap_effect,
    group_break,
    group_series,
    held_out_group,
)
from natex.sweep.findings import examine
from natex.sweep.local import leave_one_out, local_fit, measure, spread
from natex.sweep.runner import sweep
from natex.sweep.spells import Course, found_again, spell_size


def _firms(starts, years=12, level=3.0, noise=1.0, seed=0, effect=0.0):
    """A balanced panel in long form. ``starts``: the year in which each firm adopts, or None."""
    rng = np.random.default_rng(seed)
    start = np.array([np.inf if s is None else s for s in starts])
    firm, year = (x.ravel() for x in np.indices((start.size, years)))
    on = year >= start[firm]
    y = (rng.normal(0, level, start.size)[firm] + np.sin(year) + effect * on
         + noise * rng.normal(size=firm.size))
    return pd.DataFrame({"firm": [f"f{i:02d}" for i in firm], "year": 2000 + year,
                         "law": on.astype(int), "y": y})


def _effect(d, seed=0, **options):
    return adoption_effect(d["firm"], d["year"], d["law"], d["y"], np.random.default_rng(seed),
                           **options)


def _finding(d, target="y", seed=0):
    """The policy of ``d`` with all of its checks, whatever its p-value."""
    table = build_table(d)
    t = Question("policy", "year", target, "jump", "law", "firm", 0.0, (0.0, 0.0), (0.0, 0.0),
                 0.0, 0.01, 0.01, float("nan"), 0, len(d), 0, 0, None, None, q_value=0.001)
    f = examine(table, t, np.random.default_rng(seed))
    return f, {c.name: c for c in f.checks}


# ---------------------------------------------------------------------------------------
# gaps before a policy
# ---------------------------------------------------------------------------------------


def test_gaps_before_a_policy_are_as_large_as_they_are():
    """Six of eight firms adopt. Until then they take part in the average that they are compared
    with, which left a quarter of every earlier gap; those afterwards were shown in full."""
    d = _firms([6] * 6 + [None] * 2)
    wide = d.pivot(index="firm", columns="year", values="y").to_numpy()
    gap = wide[:6].mean(axis=0) - wide[6:].mean(axis=0)
    gap -= gap[:6].mean()  # the plain difference-in-differences of every single year
    e = _effect(d)
    assert e.path["event_time"].tolist() == list(range(-6, 6))
    assert e.path["gap"] == pytest.approx(gap)
    assert e.estimate == pytest.approx(gap[6:].mean())
    assert e.trajectories["treated"] - e.trajectories["counterfactual"] == pytest.approx(gap)
    # before the date the line of the comparison is that of the others, moved up or down
    apart = (e.trajectories["counterfactual"] - e.trajectories["control"])[:6]
    assert np.ptp(apart) < 1e-9


def test_gaps_before_are_measured_against_firms_that_have_not_adopted_either():
    """With two dates each group is compared with everybody who does not have the policy yet."""
    d = _firms([4, 4, 4, 8, 8, 8, 8, None, None])
    wide = d.pivot(index="firm", columns="year", values="y").to_numpy()
    start = np.array([4] * 3 + [8] * 4 + [99] * 2)
    want: dict[int, list[float]] = {}
    for s in (4, 8):
        others = [(i, t) for i in range(9) for t in range(12) if start[i] != s and t < start[i]]
        X = np.zeros((len(others), 9 + 12))
        for row, (i, t) in enumerate(others):
            X[row, i] = X[row, 9 + t] = 1.0
        fit = np.linalg.lstsq(X, np.array([wide[cell] for cell in others]), rcond=None)[0]
        for i in np.flatnonzero(start == s):
            rest = wide[i, :s] - fit[9:9 + s]
            for t, r in enumerate(rest - rest.mean()):
                want.setdefault(t - s, []).append(r)
    path = _effect(d).path
    before = {int(k): g for k, g in zip(path["event_time"], path["gap"]) if k < 0}
    assert before == pytest.approx({k: np.mean(want[k]) for k in before})
    assert set(before) == set(range(-8, 0))


@pytest.mark.parametrize("earlier,quiet", [(2.0, False), (0.0, True)])
def test_a_change_as_large_as_the_effect_before_it_is_noticed(earlier, quiet):
    """Seven of nine firms were 2 higher in one earlier year. That is more than the effect of
    1.5, but only two ninths of it were seen."""
    d = _firms([6] * 7 + [None] * 2, noise=0.05, effect=1.5)
    d["y"] += earlier * ((d["firm"] < "f07") & (d["year"] == 2002))
    _, checks = _finding(d)
    assert checks["quiet before"].passed is quiet, checks["quiet before"].detail


@pytest.mark.parametrize("starts", [[6] * 6 + [None] * 3, [4, 4, 6, 6, 8, 8, None, None, None]])
def test_a_drift_before_was_and_is_told_in_full(starts):
    """The slope of the gap before is that of a regression, which knows how much of the time that
    has passed the common years took away. So "parallel before" never shared the fault above."""
    d = _firms(starts, noise=0.0)
    adopts, year = d["firm"].map(d.groupby("firm")["law"].max()), d["year"] - 2000
    start = d["firm"].map(dict(zip(sorted(d["firm"].unique()), starts, strict=True))).fillna(0)
    d["y"] += 0.4 * adopts * year
    e = _effect(d)
    since = (year - start)[(adopts == 1) & (d["law"] == 1)]
    assert e.drift == pytest.approx(e.estimate) and e.drift > 0.4 * since.mean()


# ---------------------------------------------------------------------------------------
# what is left without one unit
# ---------------------------------------------------------------------------------------


def _moved(d, firm, by):
    """The same panel, but ``firm`` moves by so much in 2006, when the law starts."""
    return d.assign(y=d["y"] + by * ((d["firm"] == firm) & (d["year"] >= 2006)))


@pytest.mark.parametrize("starts,firm,by,says", [
    ([6] * 5 + [None] * 3, "f06", -9.0, "f06, one of the units they are compared with"),
    ([6] * 16 + [None] * 8, "f14", 48.0, "f14, one of the adopting units"),  # not the first twelve
    ([6] * 2 + [None] * 9, "f01", 9.0, "f01, one of the adopting units"),  # two adopt, not one
    ([6] + [None] * 10, "f03", -90.0, "f03, one of the units they are compared with"),
])
def test_the_unit_that_makes_the_effect_is_found_and_named(starts, firm, by, says):
    _, checks = _finding(_moved(_firms(starts, noise=0.1), firm, by))
    check = checks["no single group"]
    assert check.passed is False and check.detail == f"mostly gone without {says}"


def test_an_outcome_that_only_one_unit_ever_has_is_its_own():
    """Without that unit the outcome is zero everywhere. There was no estimate then, so the one
    run that tells everything was left out of the count."""
    d = _firms([6] * 3 + [None] * 9, level=0.0)
    d["y"] = np.where(d["firm"] == "f00", d["y"] + 6.0 * d["law"], 0.0)
    _, checks = _finding(d)
    check = checks["no single group"]
    assert check.passed is False and "without f00" in check.detail


def test_an_effect_that_all_share_remains_without_any_one_unit():
    _, checks = _finding(_firms([6] * 5 + [None] * 9, effect=6.0))
    check = checks["no single group"]
    assert check.passed and check.detail == (
        "remains without any one of 5 adopting units and 9 others")
    _, checks = _finding(_firms([6] + [None] * 12, effect=9.0))
    assert checks["no single group"].passed is None
    assert checks["no single group"].detail == "only one unit adopts"


def test_leaving_out_a_unit_is_the_same_as_a_panel_without_it():
    d = _firms([4, 4, 7, 7, None, None, None], effect=2.0)
    e = _effect(d)
    assert set(e.without) == set(d["firm"])
    for firm, estimate in e.without.items():
        assert estimate == pytest.approx(_effect(d[d["firm"] != firm]).estimate, abs=1e-8)


def test_in_a_large_panel_only_the_units_that_can_matter_are_left_out():
    """A thousand firms, one of which makes the effect. Leaving out all in turn would take as long
    as a thousand estimates."""
    starts = [6] * 200 + [None] * 800
    for firm in (77, 640):  # one with the law and one without
        d = _firms(starts, noise=0.1)
        d["y"] += (2000.0 if firm < 200 else -8000.0) * (
            (d["firm"] == f"f{firm:02d}") & (d["year"] >= 2006))
        e = _effect(d, permutations=19)
        assert len(e.without) < 200 and next(iter(e.without)) == f"f{firm:02d}"
        assert e.estimate > 5 and abs(e.without[f"f{firm:02d}"]) < 0.1


# ---------------------------------------------------------------------------------------
# handing the policy to other units
# ---------------------------------------------------------------------------------------


def test_few_assignments_are_all_gone_through_once():
    """Three of ten firms can be chosen in 120 ways. 299 draws among them repeated most of them, and
    the p-value depended on which."""
    d = _firms([6] * 3 + [None] * 7, effect=1.2)
    runs = [_effect(d, seed=seed) for seed in range(3)]
    for e in runs:
        assert e.placebo.size == 119 and np.unique(e.placebo.round(9)).size == 119
        assert e.p_value == (1 + (np.abs(e.placebo) >= abs(e.estimate)).sum()) / 120
        assert e.smallest_p == pytest.approx(1 / 120)
    assert len({(e.p_value, e.pretrend_p, round(e.se, 12)) for e in runs}) == 1
    e = _effect(_firms([6] * 5 + [None] * 5, effect=30.0))
    assert e.placebo.size == 251 and e.p_value == e.smallest_p == pytest.approx(1 / 252)


def test_different_dates_are_handed_out_together():
    e = _effect(_firms([4, 6, 6, None, None, None], effect=1.0))
    assert e.placebo.size == 6 * 10 - 1  # one firm for 2004, two of the other five for 2006


def test_a_small_p_value_does_not_depend_on_the_draws():
    """299 draws leave a p-value of 0.05 anywhere between 0.025 and 0.075."""
    d = _firms([6] * 6 + [None] * 14, effect=1.0, seed=4)
    p = np.array([_effect(d, seed=seed).p_value for seed in range(12)])
    assert 0.03 < p.mean() < 0.12 and p.std() < 0.006
    quick = _effect(_firms([6] * 6 + [None] * 14, seed=1))
    assert quick.p_value > 0.3 and quick.placebo.size == 299  # clear enough


def _young(seed, effect=0.0, firms=26, adopt=12, years=14):
    """Firms are founded one after the other, and adopt some years later or never."""
    rng = np.random.default_rng(seed)
    born = np.r_[np.zeros(4), rng.integers(0, years - 4, firms - 4)].astype(int)
    start = np.where(rng.permutation(firms) < adopt, born + rng.integers(2, 6, firms), 99)
    d = pd.DataFrame(
        {"i": np.repeat(np.arange(firms), years), "t": np.tile(np.arange(years), firms)}
    )
    on = d["t"] >= start[d["i"]]
    d["y"] = rng.normal(0, 2, firms)[d["i"]] + 0.2 * d["t"] + effect * on + rng.normal(size=len(d))
    d["firm"], d["year"], d["law"] = "f" + d["i"].astype(str), 2000 + d["t"], on.astype(int)
    return d[d["t"] >= born[d["i"]]]


def test_a_policy_is_only_handed_to_firms_that_existed_then():
    """A firm cannot have adopted in 2004 if it was founded in 2007. Such draws were thrown away,
    all but 18 of 299 in a table like this."""
    sizes, p = [], []
    for seed in range(40):
        e = _effect(_young(seed), seed=seed, permutations=99)
        sizes.append(e.placebo.size)
        p.append(e.p_value)
    assert min(sizes) >= 99
    assert np.mean(np.array(p) <= 0.1) <= 0.2 and np.mean(np.array(p) <= 0.5) >= 0.3


def test_every_possible_assignment_is_equally_likely():
    """Eight firms, two of them founded late, so that one date has six firms to choose from and the
    other eight. The draws have to agree with going through all ways."""
    from natex.sweep.did import _every_way, _exchanged
    could = np.array([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 0, 1, 1, 0, 1, 1]],
                     dtype=bool)
    own, kind = np.array([0, 1, 6]), np.array([0, 0, 1])
    ways = _every_way(could, own, kind, 1000)
    seen = {tuple(w) for w in ways}
    assert len(seen) == len(ways) == sum(
        6 - sum(could[1, u] and could[2, u] and u in pair for u in range(8))
        for pair in [(a, b) for a in range(6) for b in range(a)]) - 1
    assert _every_way(could, own, kind, len(ways) - 1) is None
    drawn = _exchanged(could, own, 40_000, np.random.default_rng(0))
    drawn[drawn == 1] = 0  # firms 0 and 1 have the same history
    lines, n = np.unique(drawn, axis=0, return_counts=True)
    assert len(lines) == len(ways) + 1  # and the real one
    expected = len(drawn) / len(lines)
    assert ((n - expected) ** 2 / expected).sum() < 1.35 * len(lines)


def test_test_and_check_use_the_same_draws():
    """The table said p = 0.07 and the check below it p = 0.03: two sets of draws."""
    d = _firms([6] * 5 + [None] * 10, effect=1.6, seed=3)
    res = sweep(d, designs=["policy"], rng=np.random.default_rng(0), fdr=1.0)
    f = next(f for f in res.findings if f.test.target == "y")
    e, detail = f.evidence["adoption"], {c.name: c for c in f.checks}["placebo assignments"].detail
    assert f.test.p_value == e.p_value and f"p = {e.p_value:.2g}" in detail
    row = res.tests[res.tests["target"] == "y"].iloc[0]
    assert row["p_value"] == e.p_value and "adoption" not in res.tests
    assert "adoption" not in res.describe(f)["test"]


def test_too_few_units_to_hand_the_policy_out_again_is_a_reason():
    """It used to be a KeyError when the finding was examined."""
    d = _firms([6] + [None] * 4, effect=9.0)
    e = _effect(d)
    assert np.isnan(e.p_value) and "too few units" in e.reason
    with pytest.raises(ValueError, match="too few units to re-assign the policy"):
        _finding(d)


# ---------------------------------------------------------------------------------------
# how many others were larger
# ---------------------------------------------------------------------------------------


def _said(d, **options):
    _, checks = _finding(d, **options)
    return checks["placebo assignments"]


def test_the_check_says_how_many_assignments_were_as_large():
    d = _firms([6] * 3 + [None] * 7, effect=0.7)
    e = _effect(d)
    k = int((np.abs(e.placebo) >= abs(e.estimate)).sum())
    assert 0 < k < 11
    said = _said(d)
    assert said.passed and said.detail.startswith(
        f"larger than at {119 - k} of 119 other assignments (p = {e.p_value:.2g})")
    said = _said(_firms([6] * 3 + [None] * 7, effect=30.0))
    assert said.passed and said.detail.startswith("larger than at all of 119 other assignments")
    d = _firms([6] * 3 + [None] * 7, effect=0.3)
    e = _effect(d)
    k = int((np.abs(e.placebo) >= abs(e.estimate)).sum())
    said = _said(d)
    assert not said.passed and said.detail == (
        f"{k} of 119 other assignments show a change at least as large (p = {e.p_value:.2g})")


def test_the_check_says_how_small_p_can_get():
    said = _said(_firms([6] + [None] * 10, effect=30.0))
    assert said.passed and said.detail == (
        "larger than at all of 10 other assignments (p = 0.091; with 11 units p cannot be lower "
        "than 0.091)")


def test_a_rank_among_other_dates_is_not_told_as_the_number_of_dates():
    """"Also appear at 14 other dates (p = 0.13)": 14 were tried, and at one it was as large."""
    from natex.sweep.findings import _placebo
    assert _placebo(2 / 15, 14, "dates").detail == (
        "1 of 14 other dates show a change at least as large (p = 0.13)")
    assert (
        _placebo(1 / 15, 14, "dates").detail == "larger than at all of 14 other dates (p = 0.067)"
    )
    assert _placebo(2 / 21, 20, "dates").detail == "larger than at 19 of 20 other dates (p = 0.095)"
    assert _placebo(float("nan"), 3, "dates").passed is None
    few = _placebo(1 / 6, 5, "cutoffs")  # five others cannot show more than that
    assert few.passed and few.detail == "larger than at all of 5 other cutoffs (p = 0.17)"


def _lot(n, effect, seed=0):
    rng = np.random.default_rng(seed)
    drawn = rng.permutation(np.arange(n) % 2)
    return pd.DataFrame({"treated": drawn, "score": rng.normal(size=n) + effect * drawn,
                         "age": rng.normal(40, 9, n)})


@pytest.mark.parametrize("n,effect,says", [
    (80, 0.0, "no larger than chance explains (p = "),
    (24_000, 0.2, "larger than chance explains (p = "),
])
def test_where_nothing_was_drawn_the_check_says_what_p_comes_from(n, effect, says):
    """"Changes of this size also appear at 0 other assignments (p = 0.42)": it was a t-test."""
    d = _lot(n, effect)
    table = build_table(d)
    from natex.sweep.trial import assign
    assign(d, table, ["treated"])
    running = next(iter(table.arms))
    t = Question("trial", running, "score", "jump", None, None, 1.0, (0.0, 1.0), (0.0, 1.0),
                 float("nan"), 0.01, 0.01, float("nan"), 0, n, 0, 0, None, None, q_value=0.001)
    checks = {c.name: c for c in examine(table, t, np.random.default_rng(0)).checks}
    check = checks["placebo assignments"]
    assert check.detail.startswith(says) and "from a t-test" in check.detail
    assert check.passed is (effect > 0)


def test_a_lot_drawn_again_is_counted_as_it_was_judged():
    """The p-value compares differences relative to their error, and so does the count."""
    from natex.sweep.trial import compare
    d = _lot(60, 0.6, seed=2)
    c = compare(d["score"], d["treated"], np.random.default_rng(0))
    assert c.placebo.size and 10 < c.as_clear
    assert c.p_value == pytest.approx((1 + c.as_clear) / (1 + c.placebo.size))
    pair, on = np.repeat(np.arange(8), 2), np.tile([0.0, 1.0], 8)
    y = np.random.default_rng(1).normal(size=16) + 1.5 * on
    c = compare(y, on, np.random.default_rng(0), block=pair)
    assert c.placebo.size == 2**8 - 1 and c.p_value == (1 + c.as_clear) / 2**8


# ---------------------------------------------------------------------------------------
# one group that makes the whole effect, in comparisons of groups
# ---------------------------------------------------------------------------------------


def _asked(d, design, group, cutoff, running="year", target="y", df=0, seed=0):
    """The checks of one question about ``d``, whatever its p-value."""
    table = build_table(d)
    t = Question(design, running, target, "jump", group, None, cutoff, (cutoff, cutoff),
                 (cutoff - 1, cutoff), 0.0, 0.001, 0.001, 0.0, df, len(d), 0, 0, None, None,
                 q_value=0.001)
    return {c.name: c for c in examine(table, t, np.random.default_rng(seed)).checks}


def _regions(n=30, years=20, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    region, year = (x.ravel() for x in np.indices((n, years)))
    return pd.DataFrame({"region": [f"r{i:02d}" for i in region], "year": 2000 + year,
                         "y": rng.normal(0, 1, n)[region] + noise * rng.normal(size=region.size)})


def test_any_other_group_can_make_the_gap_of_a_group():
    """All regions have as many rows. Only eight of them were left out, those last in the
    alphabet; the fall of any other one was told as the rise of the group."""
    d = _regions()
    d.loc[(d["region"] == "r07") & (d["year"] >= 2010), "y"] -= 60.0
    checks = _asked(d, "did", "region = r00", 2010.0)
    assert checks["no single group"].passed is False
    assert checks["no single group"].detail == "mostly gone without region = r07"
    d = _regions()
    d.loc[(d["region"] == "r00") & (d["year"] >= 2010), "y"] += 2.0
    checks = _asked(d, "did", "region = r00", 2010.0)
    assert checks["no single group"].passed
    assert checks["no single group"].detail == "remains without any one of 29 groups"


def test_a_group_that_alone_fills_the_comparison_is_named():
    """Without region b hardly a year is left in which anybody could be compared with a. That
    was no reason to say anything."""
    d = _regions(5, noise=0.5).replace({"region": {f"r0{i}": x for i, x in enumerate("abcde")}})
    d.loc[(d["region"] == "a") & (d["year"] >= 2010), "y"] += 2.0
    d = d[d["region"].isin(["a", "b"]) | d["year"].isin([2004, 2005, 2014, 2015])]
    check = _asked(d, "did", "region = a", 2010.0)["no single group"]
    assert check.passed is False
    assert check.detail == "nothing is left to compare with without region = b"
    # with no other region at all there is nothing to leave out
    check = _asked(d[d["region"].isin(["a", "b"])], "did", "region = a", 2010.0)["no single group"]
    assert check.passed is None and check.detail == "only one group to compare with"


def test_other_groups_are_left_out_of_a_comparison_of_two_periods_too():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"region": rng.choice(list("abcdefgh"), 1600),
                      "after": rng.integers(0, 2, 1600), "y": rng.normal(size=1600)})
    d.loc[(d["region"] == "e") & (d["after"] == 1), "y"] -= 14.0
    check = _asked(d, "waves", "region = a", 1.0, running="after")["no single group"]
    assert check.passed is False and check.detail == "mostly gone without region = e"


def test_a_lot_whose_outcome_varies_in_one_school_only():
    """Without that school the outcome is the same for all: no effect is left, and that says
    more than any other school."""
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame({"treated": rng.permutation(np.arange(n) % 2),
                      "school": np.resize(list("abcd"), n), "score": 5.0})
    here = d["school"] == "c"
    d.loc[here, "score"] += rng.normal(size=here.sum()) + 3.0 * d.loc[here, "treated"]
    table = build_table(d)
    from natex.sweep.trial import assign
    assign(d, table, ["treated"])
    t = Question("trial", next(iter(table.arms)), "score", "jump", None, None, 1.0, (0.0, 1.0),
                 (0.0, 1.0), float("nan"), 0.01, 0.01, float("nan"), 0, n, 0, 0, None, None,
                 q_value=0.001)
    checks = {c.name: c for c in examine(table, t, np.random.default_rng(0)).checks}
    assert checks["no single group"].passed is False
    assert checks["no single group"].detail == "mostly gone without school = c"


# ---------------------------------------------------------------------------------------
# intervals that one period decides
# ---------------------------------------------------------------------------------------


def _steps(rho, n, late, tables, seed=0, step=2.0):
    """Series with AR(1) noise of variance one, and a step ``late`` of the way through."""
    e = np.random.default_rng(seed).normal(size=(tables, n))
    for j in range(1, n):
        e[:, j] = rho * e[:, j - 1] + np.sqrt(1 - rho**2) * e[:, j]
    t = np.arange(n, dtype=float)
    return t, float(int(n * late)), e + step * (t >= int(n * late))


@pytest.mark.parametrize("rho", [0.0, 0.6, 0.95])
def test_the_size_of_a_step_is_as_certain_as_it_is_said_to_be(rho):
    """If the noise hardly changes from one period to the next, the period of the step alone tells
    its size. That period fits its own line, so its residual is next to nothing. It was taken for
    a sign of certainty: intervals of 95% missed one step in three."""
    hit, wide = {"its": [], "did": []}, []
    for late in (0.5, 0.8):
        t, c, series = _steps(rho, 30, late, 150)
        many = np.full(t.size, 10.0)
        for y in series:
            low, high = local_fit(t, y, c, "jump", weight=many, rho=rho).ci
            hit["its"].append(low <= 2 <= high)
            wide.append(high - low)
            gap = GroupSeries(t, t, t, y, 0 * y, many, many)
            low, high = gap_effect(gap, c, "jump", rho=rho, drift=False).ci
            hit["did"].append(low <= 2 <= high)
    assert all(np.mean(h) >= 0.9 for h in hit.values()), {k: np.mean(h) for k, h in hit.items()}
    if rho == 0.95:  # and not by being endless: the step is six standard deviations of a change
        assert np.median(wide) < 2.5


def test_a_period_that_decides_alone_takes_its_noise_from_the_others():
    """The jump is one row of the design. Its residual is exactly zero, 0 / 0 for a jackknife."""
    y = np.random.default_rng(1).normal(size=40)
    X = np.c_[np.ones(40), np.arange(40) == 25]
    beta, change, dof = leave_one_out(X, y[:, None], np.ones(40))
    se = np.sqrt(spread(change[:, :, 0])[1, 1])
    others = np.delete(y, 25)
    assert beta[1, 0] == pytest.approx(y[25] - others.mean())
    assert se == pytest.approx(others.std(ddof=1), rel=0.05) and dof == 38


@pytest.mark.parametrize("rho", [0.6, 0.9])
def test_a_period_that_decides_nearly_alone_has_an_error_of_the_right_size(rho):
    """The period of a step makes up nine tenths of its own fitted value. What was left of it was
    divided by the last tenth, and the largest jump of US productivity since 1947 had an interval
    from -1.6 to 11.3. The error has to be as large as the estimates scatter, and not twice that."""
    t, c, series = _steps(rho, 40, 0.8, 300)
    fits = [measure(t, y, c, "jump", np.random.default_rng(0), serial=True) for y in series]
    said = np.sqrt(np.mean([f.se**2 for f in fits]))
    assert 0.95 < said / np.std([f.estimate for f in fits]) < 1.4


def test_the_interval_of_a_temporary_change_knows_that_noise_lingers():
    hit = []
    for seed in range(300):
        rng = np.random.default_rng([seed, 1])
        e = lfilter([1.0], [1.0, -0.95], rng.normal(size=220))[100:]
        t = np.arange(120.0)
        inside = (t >= 60) & (t < 72)
        low, high = spell_size(
            Course(t, e + 4 * inside, np.full(120, 10.0), inside), cautious=True).ci
        hit.append(low <= 4 <= high)
    assert np.mean(hit) >= 0.92


def test_the_interval_of_a_step_asks_the_data_again_how_much_periods_hang_together():
    """The scan picks the autocorrelation together with a curve, and a curve explains what is
    left of one period in the next just as well. With the value it picks, intervals of 95%
    missed one step in six."""
    hit = {"its": [], "did": []}
    for late in (0.5, 0.8):
        t, c, series = _steps(0.8, 40, late, 80)
        two, group = np.r_[t, t], np.repeat([1.0, 0.0], t.size)
        for y in series:
            rng = np.random.default_rng(0)
            scan, b = row_scanner(t, serial=True, kinds=("jump",), at=c)
            picked = scan.scan(b.mean(y), rng, replicas=1)["jump"].rho
            low, high = measure(t, y, c, "jump", rng, serial=True, rho=picked).ci
            hit["its"].append(low <= 2 <= high)
            found = group_break(two, np.r_[y, 0 * y], group, rng, kinds=("jump",), replicas=1, at=c)
            low, high = found.effect("jump", c).ci
            hit["did"].append(low <= 2 <= high)
    assert all(np.mean(h) >= 0.88 for h in hit.values()), {k: np.mean(h) for k, h in hit.items()}


def test_a_finding_reports_the_same_size_whatever_the_scan_has_picked():
    t, c, (y,) = _steps(0.8, 40, 0.5, 1)
    d = pd.DataFrame({"year": np.r_[t, t] + 1980, "group": np.repeat(["a", "b"], 40),
                      "y": np.r_[y, 0.3 * np.random.default_rng(5).normal(size=40)]})
    said = []
    for picked in (0.0, 0.8):
        q = Question("did", "year", "y", "jump", "group = a", None, c + 1980, (c + 1980,) * 2,
                     (c + 1979, c + 1980), 0.0, 0.01, 0.01, picked, 0, 80, 40, 40, None, None,
                     q_value=0.01)
        said.append(examine(build_table(d), q, np.random.default_rng(0)).effect)
    assert said[0].ci == said[1].ci and said[0].estimate == said[1].estimate


def test_half_of_the_periods_may_know_of_a_change_one_period_too_late():
    """They find a rise without its first quarter. In the other half that quarter was one before
    the rise, and in a sluggish series it decides: true rises were "not confirmed"."""
    x = np.arange(40.0)
    late, seen = x % 2 == 1, []

    def measure(rows, first, end):
        seen.append(x[rows].tolist())
        return spell_size(
            Course(
                x[rows],
                5.0 * ((x >= 20) & (x < 31))[rows] + 0.1 * np.sin(x[rows]),
                np.ones(rows.sum()),
                (x[rows] >= first) & (x[rows] < end),
            )
        )

    held = found_again(x, [(late, ~late)], lambda rows: (21.0, 31.0, 1.0), measure)
    assert seen == [[q for q in x[~late].tolist() if q not in (20, 30)]]
    assert held.confirmed == 1 and held.effect == pytest.approx(5, abs=0.2)


def test_the_periods_in_between_are_on_no_side_of_a_step_of_the_gap_either():
    t, one = np.arange(60.0), np.ones(60)
    step = 10.0 * (t >= 29) + 0.01 * np.random.default_rng(1).normal(size=60)
    held = held_out_group(np.r_[t, t], np.r_[step, 0 * t], np.r_[one, 0 * one], "jump",
                          np.random.default_rng(0))
    assert held.n_halves == 10 and held.confirmed == 1
    assert held.effect == pytest.approx(10, abs=0.03)


@pytest.mark.parametrize("after, known", [(5, False), (16, True)])
def test_halves_say_nothing_about_a_step_of_the_gap_that_is_too_close_to_the_end(after, known):
    """Five of sixty months follow it, two or three in each half. Nobody can look there, so every
    half found another place, and a step of three standard deviations was "confirmed in the other
    half only 0 of 10 times"."""
    when, who = np.tile(np.arange(60.0), 12), np.repeat(np.arange(12), 60) == 0
    y = np.random.default_rng(3).normal(size=720) + 3.0 * (who & (when >= 60 - after))
    held = held_out_group(when, y, 1.0 * who, "jump", np.random.default_rng(0), at=60.0 - after)
    assert held.n_halves == (10 if known else 0)
    assert held.confirmed == 1 if known else np.isnan(held.confirmed)


# ---------------------------------------------------------------------------------------
# rows at times at which only one of two groups has any
# ---------------------------------------------------------------------------------------


def _releases(n=120, seed=0, step=1.0, date=2022.5):
    """Events of two groups, each with a date of its own: most days have one of them only."""
    rng = np.random.default_rng(seed)
    when = np.sort(rng.choice(np.arange(40), n) / 12 + 2021)  # the month of the event
    group = rng.random(n) < 0.3
    y = 0.3 * rng.normal(size=n) + step * (group & (when >= date))
    return when, y, group.astype(float)


@pytest.mark.parametrize("n", [90, 400])  # every month by itself, and more times than bins
def test_hardly_an_event_is_lost_because_the_other_group_has_none_at_that_time(n):
    when, y, g = _releases(n)
    if n > 100:
        when = when + np.random.default_rng(1).random(n) / 12
    s = group_series(when, y, g, split=2022.5)
    assert s.n_treated.sum() == g.sum() and s.n_control.sum() == (g == 0).sum() - s.lost
    assert s.lost <= 0.05 * n  # nobody of the other group came out within some months
    assert (s.n_treated > 0).all() and (s.n_control > 0).all()
    # what is joined lies on the same side of the date
    assert ((s.end < 2022.5) | (s.start >= 2022.5)).all() and (np.diff(s.start) > 0).all()
    # nothing but the little that everybody changed within a period is taken off
    assert (s.n_treated * s.treated).sum() == pytest.approx(y[g == 1].sum(), rel=0.01)


def _growing(seed, gone, slope, n=300):
    """Two groups grow alike; one of them has no rows during a part of the time (from 0 to 1)."""
    rng = np.random.default_rng([seed, n])
    t = np.sort(rng.random(n))
    ours = (rng.random(n) < 0.35) & ~((t >= gone[0]) & (t < gone[1]))
    keep = ours | (rng.random(n) < 0.65)
    y = slope * t + rng.normal(size=n)
    return 2000 + 20 * t[keep], y[keep], ours[keep].astype(float)


@pytest.mark.parametrize("gone, slope", [
    ((0.75, 1.01), 12), ((0.75, 1.01), 60), ((0.0, 0.25), 60), ((0.45, 0.65), 60)])
def test_growth_while_one_group_is_away_is_no_break(gone, slope):
    """One group ends early. The last period then held its last rows and all later ones of the
    others, who had grown meanwhile: a bend had p <= .05 in 23% of such tables."""
    p = []
    for seed in range(40):
        r = group_break(*_growing(seed, gone, slope=slope), np.random.default_rng(seed),
                        replicas=99, independent=True)
        p.append([r.tests[k].p_value for k in ("jump", "kink")])
    assert (np.array(p) <= 0.05).mean(axis=0).max() <= 0.10


def test_rows_are_compared_with_others_of_about_the_same_time():
    year = np.arange(2000, 2030)
    ours = ~np.isin(year, [2008, 2009, 2010, 2011, 2012]) & (year < 2025)
    t, g = np.r_[year, year[ours]].astype(float), np.repeat([0.0, 1.0], [30, ours.sum()])
    s = group_series(t, 5 * (t - 2000), g)  # the others were there all the time
    there = {int(a): (int(a), int(b)) for a, b in zip(s.start, s.end)}
    assert there[2007] == (2007, 2009) and there[2011] == (2011, 2013)  # each to the nearer side
    assert max(there.values())[1] == 2026 and s.lost == 1 + 3  # 2010, and all from 2027 on
    # everybody grows by five a year: that alone does not part those of 2011 from those of 2013
    assert np.abs(s.difference).max() < 1e-9 and np.allclose(s.treated, 5 * (s.center - 2000))


def test_the_periods_of_a_panel_are_not_joined_but_what_is_left_out_is_counted():
    """A row per region and year: what one group did in 2010 is no comparison for 2011."""
    region, year = (x.ravel() for x in np.indices((6, 20)))
    there = ~((region == 0) & np.isin(year, [3, 11]))
    y = np.random.default_rng(0).normal(size=region.size)
    s = group_series(year[there], y[there], (region == 0)[there].astype(float), panel=True)
    assert s.center.tolist() == [t for t in range(20) if t not in (3, 11)] and s.lost == 2 * 5


def _dated(when, y, g):
    day = pd.Timestamp("2021-01-01") + pd.to_timedelta((np.asarray(when) - 2021) * 365.25, "D")
    return pd.DataFrame({"released": day.normalize(), "maker": np.where(g == 1, "ours", "theirs"),
                         "size": y})


def test_a_date_that_was_asked_for_stays_that_date():
    """No event of the group falls into the three months after the date. The first one that does
    was given as the date, and the events of the others in between were left out."""
    when, y, g = _releases(300, step=1.5)
    keep = ~((g == 1) & (when >= 2022.5) & (when < 2022.8)) & ~((when >= 2022.4) & (when < 2022.55))
    d = _dated(when[keep], y[keep], g[keep])
    res = sweep(d, at=[("released", "2022-07-01", "the new rule")], targets=["size"],
                groups=["maker"], designs=("did",), search=False, replicas=199,
                rng=np.random.default_rng(0))
    t = res.tests[(res.tests["kind"] == "jump") & (res.tests["design"] == "did")].iloc[0]
    assert t["cutoff"] == pytest.approx(2022 + 181 / 365)  # 1 July
    # rows, not those of the rarer group; some of the others came out when ours had none for long
    assert 0.95 * len(d) <= t["n"] == t["n_left"] + t["n_right"] <= len(d)
    assert 0.95 * (d["released"] < "2022-07-01").sum() <= t["n_left"]
    f = next(f for f in res.findings if f.test.kind == "jump")
    assert "on 2022-07-01" in f.headline


def test_a_finding_says_how_many_rows_of_a_panel_it_leaves_out():
    d = _regions(8, noise=0.3)
    d.loc[(d["region"] == "r00") & (d["year"] >= 2010), "y"] += 3.0
    gone = (d["region"] == "r00") & d["year"].isin([2004, 2007, 2015])
    table = build_table(d[~gone])
    t = Question("did", "year", "y", "jump", "region = r00", None, 2010.0, (2010.0, 2010.0),
                 (2009.0, 2010.0), 0.0, 0.001, 0.001, 0.0, 0, 157, 0, 0, None, None, q_value=0.001)
    f = examine(table, t, np.random.default_rng(0))
    assert "21 of 140 other rows are left out: there are no rows with region = r00 from the same " \
           "period." in f.sentence
    assert "left out" not in examine(build_table(d), t, np.random.default_rng(0)).sentence


def test_the_rows_on_both_sides_of_a_date_that_was_found_are_those_of_both_groups():
    """The exact day is looked for in the rows of the group alone, but all are compared."""
    when, y, g = _releases(400, step=2.0)
    when = when + np.random.default_rng(1).random(400) / 12
    d = _dated(when, y, g)
    res = sweep(d, targets=["size"], groups=["maker"], designs=("did",), replicas=199,
                rng=np.random.default_rng(0))
    t = res.tests[(res.tests["kind"] == "jump") & (res.tests["design"] == "did")].iloc[0]
    assert t["p_value"] < 0.05 and abs(t["cutoff"] - 2022.5) < 0.15
    before = (when < t["cutoff"] - 0.004).sum(), (when < t["cutoff"] + 0.004).sum()
    assert before[0] <= t["n_left"] <= before[1] and t["n_left"] + t["n_right"] == t["n"] == 400
