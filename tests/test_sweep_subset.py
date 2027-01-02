"""Groups of units that change together: the scan alone, and as a design of the sweep."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, plan, run_job
from natex.sweep.findings import TooLittle, called, examine, who
from natex.sweep.report import write_report
from natex.sweep.subset import _precision, subset_break

STATES = ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Delaware",
          "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Iowa", "Kansas", "Kentucky",
          "Maine"]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def panel(rng, units=16, periods=20, moved=(), at=10, effect=0.0, persistence=0.0):
    """(date, value, unit) of every row; some units shift at ``at``, all share the ups and downs."""
    noise = rng.normal(size=(units, periods))
    for k in range(1, periods):
        noise[:, k] += persistence * noise[:, k - 1]
    y = rng.normal(0, 3, (units, 1)) + np.cumsum(rng.normal(0, 0.5, periods)) + noise
    y[list(moved), at:] += effect
    return np.tile(np.arange(periods), units), y.ravel(), np.repeat(np.arange(units), periods)


def by_state(rng, **kw):
    t, y, unit = panel(rng, **kw)
    return pd.DataFrame({"state": np.array(STATES)[unit], "year": 2000 + t,
                         "rate": (50 + y).round(2)})


def cases(rng, fall=0.0, at=30, per_month=14.0):
    """Individual cases by state and kind; one kind falls in one state only."""
    many = np.full((6, 4, 60), per_month) * np.exp(rng.normal(0, 0.3, (6, 4, 1)))
    many[2, 1, at:] *= 1 - fall
    n = rng.poisson(many)
    state, kind, month = (np.repeat(i.ravel(), n.ravel()) for i in np.indices(n.shape))
    return pd.DataFrame({
        "state": np.array(STATES)[state], "kind": np.array(["fraud", "theft", "arson", "speeding"])[
            kind], "month": pd.date_range("2010-01-01", periods=60, freq="MS")[month].strftime(
            "%Y-%m-%d"), "age": rng.normal(40, 12, state.size).round()})


def test_the_scan_names_exactly_the_units_that_changed(rng):
    t, y, unit = panel(rng, moved=(2, 5, 7, 12), at=9, effect=3.0)
    found = subset_break(t, y, unit, rng)
    assert found.p_value < 0.01
    assert sorted(found.moved) == [2, 5, 7, 12]
    assert found.cutoff == 9 and found.around == (8, 10)


def test_a_group_that_falls_is_found_as_well():
    """By three standard deviations: in 55 of 60 such panels, and in one of these."""
    right = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        found = subset_break(*panel(rng, moved=(0, 1, 3, 9), at=12, effect=-3.0), rng)
        right += found.p_value < 0.01 and sorted(found.moved) == [0, 1, 3, 9]
    assert right >= 5


@pytest.mark.parametrize("persistence", [0.0, 0.8, 1.0])
def test_units_that_wander_on_their_own_are_no_group(persistence):
    p = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        p.append(subset_break(*panel(rng, persistence=persistence), rng, alone=True).p_value)
    assert np.mean(np.array(p) <= 0.05) <= 0.125  # 5 of 40; more than that has p < 0.05


def test_changes_at_different_dates_are_no_group():
    wrong = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t, y, unit = panel(rng)
        own = rng.integers(3, 17, 16)
        y += 4.0 * ((t >= own[unit]) & (unit % 2 == 0))
        wrong += subset_break(t, y, unit, rng).p_value <= 0.01
    assert wrong <= 2


def test_a_single_unit_counts_only_when_nobody_asks_it_by_itself(rng):
    t, y, unit = panel(rng, moved=(4,), at=10, effect=12.0)
    assert subset_break(t, y, unit, rng).p_value > 0.05
    alone = subset_break(t, y, unit, rng, alone=True)
    assert alone.p_value < 0.01 and list(alone.moved) == [4] and alone.cutoff == 10


@pytest.mark.parametrize("effect", [3.0, 5.0, 8.0])
def test_a_larger_step_of_a_unit_is_no_harder_to_see(effect):
    """A large step looks as if every shock stayed with the unit, and as if it moved as far as that
    all the time."""
    for alone, moved in ((True, (3,)), (False, (3, 7, 11, 16))):
        p = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            t, y, unit = panel(rng, units=20, periods=60, moved=moved, at=25, effect=effect)
            found = subset_break(t, y, unit, rng, alone=alone, replicas=199)
            p.append(found.p_value)
            assert set(moved) <= set(found.moved) or effect < 5
        assert np.median(p) < 0.01 and max(p) < 0.05


@pytest.mark.parametrize("moved", [(2, 5, 7), (5,)])
def test_states_that_are_surveyed_every_other_year_can_be_searched(moved):
    """Half of the states are seen in even years, the others in odd ones. A window of three years
    knows nothing about any of them, and it took the answer of all years with it: no p-value, and
    no word about it. Two years together show every state once."""
    t, y, unit = panel(np.random.default_rng(1), units=12, periods=24, moved=moved, at=12, effect=5)
    seen = (t + unit) % 2 == 0
    found = subset_break(t[seen], y[seen], unit[seen], np.random.default_rng(0),
                         alone=len(moved) == 1)
    assert found.p_value < 0.01 and sorted(found.moved) == list(moved) and found.cutoff == 12
    short = seen & (t >= 6)  # nine pairs of years are too few
    found = subset_break(t[short], y[short], unit[short], np.random.default_rng(0), alone=True)
    assert np.isnan(found.p_value) and not found.moved.size
    assert found.reason == "the units are seen too rarely, each in other periods"


def test_a_change_may_begin_in_the_second_of_two_years_put_together():
    """The search looks at two years at a time here. Whether the group broke away at once was then
    asked for the first of the two years only. Where the change came in the second, the year
    between spoiled the answer, and every third large change was thrown away."""
    for seed in (0, 3, 6, 12):
        t, y, unit = panel(np.random.default_rng(seed), units=16, periods=40, moved=(4, 7, 8, 11),
                           at=21, effect=8)
        seen = (t + unit) % 2 == 0
        table = build_table(pd.DataFrame({"state": np.array(STATES)[unit[seen]],
                                          "year": 1980 + t[seen], "rate": y[seen]}))
        job = next(j for j in plan(table, designs=["subset"]) if "rate" in j.targets)
        found = run_job(table, job, np.random.default_rng(0))[0]
        assert found.p_value < 0.01, seed
        assert set(found.moved) == {STATES[k] for k in (4, 7, 8, 11)}
        assert found.cutoff == 2001 and found.gap == (2000, 2001)


@pytest.mark.parametrize("at", [6, 34])
def test_two_years_put_together_do_not_push_the_ends_further_in(at):
    """Four periods before and after a break are needed. Where two years were put together these
    were eight years, and every large change in the first or last of them was lost."""
    for seed in range(4):
        t, y, unit = panel(np.random.default_rng(seed), units=16, periods=40, moved=(4, 7, 8, 11),
                           at=at, effect=8)
        seen = (t + unit) % 2 == 0
        found = subset_break(t[seen], y[seen], unit[seen], np.random.default_rng(0))
        assert found.p_value < 0.01 and sorted(found.moved) == [4, 7, 8, 11], seed
        assert found.cutoff == at


@pytest.mark.parametrize("seed", [1, 30, 55, 101])
def test_who_never_changes_is_not_steady_beyond_measure(seed):
    """Rows of eleven countries: nobody says yes at first, and then everybody does now and then,
    all alike. An average of the same values over and over differs in its last digit. Measured by
    that, a real change looked enormous: p was below .001 in 11 of 200 such tables, down to 1e-25.
    """
    rng = np.random.default_rng(seed)
    rows = rng.poisson(3, (11, 24))
    unit, t = (np.repeat(i.ravel(), rows.ravel()) for i in np.indices(rows.shape))
    yes = rng.random(t.size) < np.where(t < 14, 0, 0.1)
    found = subset_break(t.astype(float), yes.astype(float), unit, np.random.default_rng(0))
    assert found.p_value > 0.05


@pytest.mark.parametrize("seed", [17, 58, 94, 220])
def test_rare_events_that_came_close_together_are_no_change(seed):
    """Rows of eleven countries, most of them small, and one row in ten says yes, whenever it may
    be. A small country with two yes in a row, next to years without rows, looked like one that
    moves once and never else: p was below .001 in 16 of 270 such tables, down to 1e-25."""
    rng = np.random.default_rng(seed)
    size = np.array([40, 30, 6, 3, 3, 2, 2, 2, 1, 1, 1])
    unit = rng.choice(11, 2500, p=size / size.sum())
    day = np.sort(9000 * rng.beta(4, 1, 2500))
    yes = rng.random(2500) < 0.1
    found = subset_break(day, yes.astype(float), unit, np.random.default_rng(0), alone=True)
    assert found.p_value > 0.05


@pytest.mark.parametrize("seed", [1, 29, 61, 67])
def test_places_that_wander_through_years_with_gaps_are_no_group(seed):
    """Random walks, half of the years unknown. The median of a year jumped from the level of one
    place to that of another as they came and went, above all in the shuffled panels. So changes
    looked smaller there than in the table, and p was below .001 in 20 of 80 such tables."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(16, 40)).cumsum(axis=1)
    unit, t = np.indices(y.shape)
    seen = rng.random(y.shape) < 0.5
    y -= np.nanmean(np.where(seen, y, np.nan), axis=1)[:, None]  # as the sweep follows them
    found = subset_break(t[seen].astype(float), y[seen], unit[seen], np.random.default_rng(0))
    assert found.p_value > 0.05


def joining(seed, rise, effect=0.0):
    """16 places over 40 years that all rise by ``rise`` SD a year. About half of them join in one
    of the years 5 to 24, and four of the others rise by ``effect`` from year 20 on."""
    rng = np.random.default_rng([seed, 13])
    unit, t = np.indices((16, 40))
    y = rng.normal(size=t.shape) + rng.normal(0, 3, (16, 1))
    y += rng.normal(rise, 0.5, (1, 40)).cumsum(axis=1)
    first = rng.integers(5, 25, (16, 1)) * (rng.random((16, 1)) < 0.5)
    seen, moved = t >= first, np.flatnonzero(first == 0)[:4]
    y += effect * (np.isin(unit, moved) & (t >= 20))
    level = np.zeros((16, 1))
    for _ in range(50):  # as the sweep follows the places
        course = np.nanmean(np.where(seen, y - level, np.nan), axis=0)
        level = np.nanmean(np.where(seen, y - course, np.nan), axis=1)[:, None]
    return (t[seen].astype(float), (y - level)[seen], unit[seen]), moved


@pytest.mark.parametrize("seed", range(4))
def test_places_that_join_late_are_no_group_when_everything_rises(seed):
    """What they all share was taken out as the median of the changes at a date. But for places
    that had joined only then the time before was shorter and later, so they had risen by less: p
    was below .001 in 21 of 25 such tables."""
    found = subset_break(*joining(seed, rise=1.0)[0], np.random.default_rng(0))
    assert found.p_value > 0.05


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_group_is_found_however_fast_everything_rises(seed):
    for rise in (0.0, 5.0):
        rows, moved = joining(seed, rise, effect=4.0)
        found = subset_break(*rows, np.random.default_rng(0))
        assert found.p_value < 0.01 and sorted(found.moved) == list(moved)


@pytest.mark.parametrize("seed", [2, 5, 11, 12])
def test_years_that_are_missing_here_and_there_do_not_hide_a_group(seed):
    """Two in five years of each place are known. In some year enough places happen to be seen on
    both sides, and that was enough to take the table as it is: of eight places that rise together
    only two or three could be compared, and 31 of 100 such groups were found."""
    rng = np.random.default_rng(seed)
    moved = (1, 4, 7, 8, 11, 17, 20, 25)
    t, y, unit = panel(rng, units=30, periods=60, moved=moved, at=30, effect=6)
    seen = rng.random(t.size) < 0.4
    found = subset_break(t[seen], y[seen], unit[seen], np.random.default_rng(0))
    assert found.p_value < 0.01 and sorted(found.moved) == list(moved)
    assert found.together > 1 and found.around[0] < 30 <= found.around[1]


def test_places_that_join_later_are_taken_as_they_are(rng):
    """Half of the cells are empty, and no putting together fills them."""
    t, y, unit = panel(rng, units=30, periods=40, moved=(1, 4, 7, 8), at=24, effect=6)
    seen = t >= np.r_[np.zeros(10), np.repeat([14, 20, 24, 28], 5)][unit]
    found = subset_break(t[seen], y[seen], unit[seen], np.random.default_rng(0))
    assert found.p_value < 0.01 and sorted(found.moved) == [1, 4, 7, 8]
    assert found.together == 1 and found.cutoff == 24


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("seed", [0, 3, 4])
def test_a_few_years_with_most_of_the_answers_leave_enough_years(seed):
    rng = np.random.default_rng([seed, 17])
    i, t = (k.ravel() for k in np.indices((16, 40)))
    there = (i + t) % 2 == 0  # every other year
    i, t = i[there], t[there]
    large = np.isin(t, rng.choice(40, 5, replace=False))
    i, t = np.repeat(i, np.where(large, 10, 1)), np.repeat(t, np.where(large, 10, 1))
    moved = np.sort(rng.choice(16, 4, replace=False))
    y = rng.normal(0, 3, 16)[i] + rng.normal(size=i.size) + 5 * (np.isin(i, moved) & (t >= 20))
    found = subset_break(1980.0 + t, y, i, np.random.default_rng(seed))
    assert found.reason is None  # ten periods with as many rows each would be too few
    assert found.p_value < 0.01 and sorted(found.moved) == list(moved)


def test_three_years_with_many_rows_each_do_not_hide_what_three_places_do():
    """Fourteen branches over 26 years, and in three of these years twelve rows for each. Years were
    put together until all periods had about as many rows as those. That left ten periods, and
    three dates at which something can begin: there three branches that each change on their own
    meet by chance in every ninth table. So nothing was clear in five of twelve such tables."""
    for seed in (4, 5, 7, 8):
        rng = np.random.default_rng(seed)
        i, t = (k.ravel() for k in np.indices((14, 26)))
        k = np.where(np.isin(t, rng.choice(26, 3, replace=False)), 12, 1)
        i, t = np.repeat(i, k), np.repeat(t, k)
        rise = np.isin(i, (2, 6, 9)) & (t >= 13)
        y = rng.normal(0, 3, 14)[i] + rng.normal(size=i.size) + 5 * rise
        found = subset_break(t, y, i, np.random.default_rng(seed))
        assert found.p_value < 1e-9 and sorted(found.moved) == [2, 6, 9]
        assert found.cutoff == pytest.approx(13, abs=1)


def test_one_half_of_a_survey_that_changes_is_compared_with_the_other_half(recwarn):
    """Six states are surveyed in even years and ten in odd ones, and the six change. No year knows
    both, so nothing could be compared, and the report began with "no break stands out"."""
    rng = np.random.default_rng(7)
    i, t = (k.ravel() for k in np.indices((16, 40)))
    even = i < 6
    y = 50 + rng.normal(0, 3, 16)[i] + rng.normal(size=i.size) + 5 * (even & (t >= 20))
    there = (t % 2 == 0) == even
    d = pd.DataFrame({"state": np.array(STATES)[i], "year": 1980 + t, "score": y.round(3)})[there]
    r = sweep(d, rng=np.random.default_rng(0), designs=["subset"])
    found = r.tests.sort_values("p_value").iloc[0]
    assert found.p_value < 0.001 and sorted(found.moved) == STATES[:6]
    f = r.findings[0]
    assert f.grade == "moderate" and f.test.cutoff in (1999, 2000)
    assert "None of the 40 periods has rows of both" in f.sentence
    assert f.effect.ci[0] < 5 < f.effect.ci[1] and not any("could not" in n for n in r.notes)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("seed", [0, 1])
def test_where_a_few_never_say_yes_the_others_are_the_group_that_changed(seed):
    """Nine of twelve states began to say yes, three never do. The three were the smaller group, and
    nothing ever happens there: "computation failed: weights sum to zero", and nothing was told."""
    rng = np.random.default_rng(seed)
    i, t = (np.repeat(k.ravel(), 6) for k in np.indices((12, 30)))
    yes = rng.random(i.size) < np.where(i < 3, 0.0, np.where(t >= 15, 0.5, 0.1))
    d = pd.DataFrame({"state": np.array(STATES)[i], "year": 1985 + t,
                      "answer": np.where(yes, "yes", "no")})
    r = sweep(d, rng=np.random.default_rng(seed), designs=["subset"])
    assert not [n for n in r.notes if "could not check" in n]
    assert [f.headline for f in r.findings] == [
        "A jump in the share of rows with answer for Arkansas, California, Colorado or 6 more in "
        "2000"]
    nobody = replace(r.findings[0].test, cutoff=float("nan"), reason="only 2 rows of the group")
    with pytest.raises(TooLittle, match="only 2 rows of the group"):
        examine(r.table, nobody, rng)


def test_few_units_with_many_gaps_get_a_reason():
    """Too few of twelve units are seen around the same date, in this table or in the shuffled
    ones. The search divided by a usual size of 0 there."""
    rng = np.random.default_rng(38)
    y = rng.normal(size=(12, 24)) + rng.normal(0, 3, (12, 1))
    unit, t = np.indices(y.shape)
    seen = rng.random(y.shape) < 0.45
    for alone in (False, True):
        found = subset_break(t[seen].astype(float), y[seen], unit[seen], np.random.default_rng(0),
                             alone=alone)
        assert np.isnan(found.p_value) and not found.moved.size
        assert found.reason == "the units are seen too rarely, each in other periods"


@pytest.mark.filterwarnings("error")
def test_a_unit_that_is_never_seen_twice_in_a_row_is_no_trouble():
    """numpy warned of an empty row then, and whoever ran the search saw that."""
    rng = np.random.default_rng(12)
    y = rng.normal(size=(12, 18)) + rng.normal(0, 3, (12, 1))
    unit, t = np.indices(y.shape)
    seen = rng.random(y.shape) < 0.45
    found = subset_break(t[seen].astype(float), y[seen], unit[seen], np.random.default_rng(0))
    assert found.reason is None and np.isfinite(found.p_value)


def test_what_cannot_be_answered_says_why(rng):
    t, y, unit = panel(rng, units=5)
    assert "only 5 units" in subset_break(t, y, unit, rng).reason
    t, y, unit = panel(rng, periods=8)
    assert "only 8 periods" in subset_break(t, y, unit, rng).reason
    t, y, unit = panel(rng)
    found = subset_break(t, unit.astype(float), unit, rng)
    assert found.reason == "most units never change" and np.isnan(found.p_value)


def test_an_average_of_few_rows_counts_less(rng):
    count = np.tile([1.0, 4.0, 16.0, 4.0, 1.0, 16.0], (8, 3))
    rows = [[rng.normal(size=int(n)) for n in unit] for unit in count]
    total = np.array([[r.sum() for r in unit] for unit in rows])
    squares = np.array([[(r**2).sum() for r in unit] for unit in rows])
    w = _precision(count, total, squares)
    assert 8 < w[0, 2] / w[0, 0] <= 16  # independent rows: nearly in proportion to their number
    alike = _precision(np.ones((8, 18)), total, total**2)  # one row per unit and period
    assert np.all(alike == 1)


def test_the_sweep_names_the_states_that_changed_together():
    hits = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        four = sorted(rng.choice(16, 4, replace=False))
        df = by_state(rng, moved=four, at=11, effect=3.5)
        r = sweep(df, rng=rng)
        for f in r.findings:
            if f.test.design == "did" and set(df.state[r.table[f.test.group].values == 1]) == {
                    STATES[i] for i in four}:
                hits += f.grade in ("strong", "moderate") and f.test.cutoff == 2011
                assert all(STATES[i] in f.headline for i in four)
                break
    assert hits >= 3


def test_a_group_that_another_column_names_goes_by_that_name():
    rng = np.random.default_rng(0)
    df = by_state(rng, moved=(1, 4, 6, 9), at=11, effect=3.5)
    four = {STATES[i] for i in (1, 4, 6, 9)}
    df["part"] = np.where(df.state.isin(four), "coast", "inland")
    table = build_table(df)
    group = table.group("state", sorted(four), sorted(set(df.state) - four))
    assert group.key == "part = coast"
    three = sorted(four)[:3]
    assert table.group("state", three, sorted(set(df.state) - set(three))).key.startswith(
        "state = "
    )
    r = sweep(df, rng=rng)
    assert [f.test.group for f in r.findings if f.test.target == "rate"] == ["part = coast"]


def _cities(rng, groups, effect=5.0):
    """18 cities for 30 months. Every column of ``groups`` rises in some of them from a month on."""
    city = [f"{a}{b}" for a in "ABCDEF" for b in ("dorf", "furt", "hausen")]
    unit, month = np.repeat(np.arange(18), 30), np.tile(np.arange(30), 18)
    df = pd.DataFrame({"city": np.array(city)[unit], "month": pd.date_range(
        "2017-01-01", periods=30, freq="MS")[month].strftime("%Y-%m")})
    for column, (members, at) in groups.items():
        y = rng.normal(50, 5, 18)[unit] + rng.normal(0, 1.5, unit.size)
        df[column] = (y + effect * (df.city.isin(members) & (month >= at))).round(2)
    return df


FIRST, SECOND = (["Adorf", "Afurt", "Ahausen", *more] for more in (
    ["Bdorf", "Bfurt"], ["Chausen", "Dfurt", "Fdorf"]))


def test_groups_that_begin_with_the_same_names_are_not_mixed_up(rng):
    """Sentences name three members of a group and say how many more there are. A second group with
    the same first three was compared by the rows of the first: 1.5 more instead of 5."""
    df = _cities(rng, {"rent": (FIRST, 12)})
    table, every = build_table(df), sorted(set(df.city))
    groups = [table.group("city", list(some), [k for k in every if k not in {*some, *out}])
              for some, out in ((FIRST, ()), ([*FIRST[:3], "Edorf", "Efurt"], ()), (SECOND, ()),
                                (FIRST, ("Ffurt",)), (FIRST, ("Ffurt", "Fhausen")),
                                (["Adorf"], ()), (["Adorf"], ("Ffurt",)))]
    assert len({g.key for g in groups}) == len(groups)
    assert all(table[g.key] is g for g in groups)
    assert groups[0].members == tuple(FIRST) and groups[3].without == ("Ffurt",)
    assert [called(g) for g in groups[:2]] == ["city = Adorf, Afurt, Ahausen or 2 more"] * 2
    assert {who(g) for g in groups[3:5]} == {"Adorf, Afurt, Ahausen or 2 more"}
    assert {called(g) for g in groups[5:]} == {"city = Adorf"}
    for g, (some, out) in zip(groups[3:], ((FIRST, {"Ffurt"}), (FIRST, {"Ffurt", "Fhausen"}),
                                           (["Adorf"], set()), (["Adorf"], {"Ffurt"}))):
        assert set(df.city[g.values == 1]) == set(some)
        assert set(df.city[np.isnan(g.values)]) == out
    again = table.group("city", FIRST, [k for k in every if k not in FIRST])
    assert again is groups[0]


def test_a_column_that_describes_a_group_lends_it_its_name_but_not_its_rows(rng):
    """Cities that are left out are in the column too: the group keeps its own rows."""
    df = _cities(rng, {"rent": (FIRST, 12)})
    df["part"] = np.where(df.city.isin([*FIRST, "Ffurt"]), "coast", "inland")
    table, every = build_table(df), sorted(set(df.city))
    group = table.group("city", FIRST, [k for k in every if k not in {*FIRST, "Ffurt"}])
    assert called(group) == "part = coast" and group.key != "part = coast"
    assert set(df.city[group.values == 1]) == set(FIRST)
    assert set(df.city[np.isnan(group.values)]) == {"Ffurt"}
    assert set(df.city[table["part = coast"].values == 1]) == {*FIRST, "Ffurt"}


def test_every_member_of_a_group_is_named_on_the_page(rng, tmp_path):
    df = _cities(rng, {"rent": (FIRST, 12), "sales": (SECOND, 20)})
    r = sweep(df, rng=rng, designs=["subset"], replicas=199)
    page = write_report(r, tmp_path, figures=False).read_text()
    said = (tmp_path / "report.md").read_text()
    for target, members in (("rent", FIRST), ("sales", SECOND)):
        f, = (f for f in r.findings if f.test.target == target)
        assert "Adorf, Afurt, Ahausen or " in f.headline and abs(f.effect.estimate - 5) < 1
        used = sorted(set(df.city[r.table[f.test.group].values == 1]))
        assert len(set(used) ^ set(members)) <= 1  # the scan may take one city too many
        assert list(r.describe(f)["test"]["moved"]) == used
        listed = f"{', '.join(used[:-1])} and {used[-1]}"
        assert listed in page and listed in said
        rows = r.tests[(r.tests.design == "did") & (r.tests.group == f.test.group)]
        assert all(list(m) == used for m in rows.moved)


def test_a_group_is_part_of_the_search_and_pays_for_it():
    rng = np.random.default_rng(0)
    r = sweep(by_state(rng, moved=(1, 4, 6, 9), at=11, effect=3.5), rng=rng)
    asked = r.tests[(r.tests.design == "subset") & (r.tests.stage == "search")]
    assert len(asked) == 1 and asked.unit.item() == "state"
    assert asked.q_value.item() > asked.p_value.item()
    # the states that are left are asked once more: nothing else happens among them
    more = r.tests[(r.tests.design == "subset") & (r.tests.stage == "further")]
    assert len(more) == 1 and more.p_value.item() > 0.05 and len(more["without"].item()) == 4


def test_units_that_all_grow_by_the_same_percentage_are_no_group():
    wrong = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        unit, t = np.repeat(np.arange(20), 24), np.tile(np.arange(24), 20)
        y = np.exp(rng.normal(3, 0.3, 20)[unit] + 0.06 * t) + rng.normal(0, 0.6, unit.size)
        table = build_table(pd.DataFrame({
            "town": [f"town {i:02d}" for i in unit], "year": 1990 + t, "value": y - 30}))
        for job in plan(table):
            if job.design == "subset":
                wrong += run_job(table, job, rng, replicas=199)[0].p_value <= 0.01
    assert wrong <= 1


def test_one_kind_of_case_in_one_state_is_a_group_of_its_own():
    rng = np.random.default_rng(3)
    r = sweep(cases(rng, fall=0.7), rng=rng)
    assert all("Arizona" in f.headline and "theft" in f.headline for f in r.findings)
    counted = next(f for f in r.findings if f.test.design == "arrivals")
    assert "Arizona · theft" in counted.headline and "drops" in counted.headline
    assert abs(counted.test.cutoff - 2012.5) < 0.3
    assert {c.name: c.passed for c in counted.checks}["others stay calm"] is True
    assert "nothing else changed for Arizona · theft" in counted.assumption


def _by_firm(rng, later=1.0):
    """Products of 14 firms. A firm has one country, and from 2019 on those of the last seven bring
    out ``later`` times as many."""
    firm, month = np.repeat(np.arange(14), 84), np.tile(np.arange(84), 14)
    often = 0.9 * np.where((firm >= 7) & (month >= 48), later, 1.0)
    n = rng.poisson(often)
    firm, month = np.repeat(firm, n), np.repeat(month, n)
    day = pd.Timestamp("2015-01-01") + pd.to_timedelta(
        30.4 * month + rng.integers(0, 30, month.size), "D")
    return pd.DataFrame({"firm": np.array([f"firm {k}" for k in range(14)])[firm],
                         "country": np.where(firm % 2, "Chile", "Peru"),
                         "shops": 3 + firm % 5, "day": day.strftime("%Y-%m-%d"),
                         "price": rng.normal(50, 5, firm.size).round(2)})


def test_what_a_unit_keeps_is_no_outcome_of_a_group_of_units(rng):
    """26 firms were told to be more often from China from some day on, because of the firms among
    them that brought out more by then."""
    df = _by_firm(rng, later=3.0)
    for country, asked in ((df.country, False), (rng.permutation(df.country), True)):
        table = build_table(df.assign(country=country))
        of_firms, = (j.targets for j in plan(table) if j.design == "subset" and j.unit == "firm")
        assert {ROWS, "price"} <= set(of_firms) and "shops" not in of_firms
        assert any(k in table and table[k].source == "country" for k in of_firms) is asked


def test_cases_are_counted_per_group_only_where_rows_are_events():
    rng = np.random.default_rng(1)
    counted = [j for j in plan(build_table(cases(rng))) if j.design == "subset"]
    assert {j.unit for j in counted} == {"state", "state × kind"}
    assert all(j.targets[0] == ROWS for j in counted)
    of_states = [j for j in plan(build_table(by_state(rng))) if j.design == "subset"]
    assert [j.targets for j in of_states] == [("rate",)]


def test_two_sets_are_each_measured_against_cities_that_never_changed():
    """Eight cities rise from April to October 2018, six others for good in January 2019. Against
    all others those six seemed to fall in April, and their rise was measured from there."""
    rng = np.random.default_rng(3)
    city, month = (a.ravel() for a in np.meshgrid(np.arange(24), np.arange(36), indexing="ij"))
    brief, last = city % 3 == 0, np.isin(city, (1, 4, 7, 10, 13, 16))
    y = rng.normal(40, 5, 24)[city] + np.cumsum(rng.normal(0, 0.4, 36))[month] + rng.normal(
        0, 1.5, city.size)
    y += 5 * (brief & (month >= 15) & (month <= 21)) + 5 * (last & (month >= 24))
    df = pd.DataFrame({"city": [f"C{i:02d}" for i in city], "bookings": y,
                       "month": pd.date_range("2017-01-01", periods=36, freq="MS")[month]})
    out = sweep(df, designs=["subset"], replicas=199, rng=np.random.default_rng(0))
    assert len(out.findings) == 2
    found = {f.test.kind: f for f in out.findings}
    for kind, mine, theirs in (("spell", brief, last), ("jump", last, brief)):
        f, names = found[kind], df["city"]
        group = out.table[f.test.group].values
        assert {*names[group == 1]} == {*names[mine]} and f.test.between is None
        assert {*names[group == 0]} == {*names[~brief & ~last]}
        assert {*f.test.without} == {*names[theirs]} and not f.test.outside
        assert f.effect.ci[0] < 5 < f.effect.ci[1] and f.effect.ci[1] - f.effect.ci[0] < 2.5
        assert " of the others changed at another date and are left out: C" in f.sentence
