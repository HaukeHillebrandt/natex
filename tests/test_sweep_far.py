"""Single values that lie far from everything around them make no event, and hide none."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, part_of
from natex.sweep.far import beyond_all, off_its_course

PLACES = [f"P{k:02d}" for k in range(16)]
FOUR = "place = P00, P01, P02 or P03"


def panel(seed, rise=20.0, wrong=None, years=30):
    """Income of 16 places in 30 years. Four of them are up for good from 2005; ``wrong`` is the
    row of a value that somebody has written ten times too large (None: no such value)."""
    rng = np.random.default_rng(seed)
    i, t = (k.ravel() for k in np.indices((16, years)))
    y = 40 + rng.normal(0, 5, 16)[i] + rise * ((i < 4) & (t >= years // 2)) + rng.normal(
        0, 3.5, i.size)
    if wrong is not None:
        y[wrong] *= 10
    return pd.DataFrame({"place": np.array(PLACES)[i], "year": 1990 + t, "income": y.round(1)})


def cells(d):
    y, year = (d[k].to_numpy(float).copy() for k in ("income", "year"))
    return y, pd.factorize(d["place"])[0], year


def told(d, **kw):
    return sweep(d, rng=np.random.default_rng(0), workers=1, targets=["income"], **kw)


# ---------------------------------------------------------------------------------------
# which values are far out?
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_one_wrong_value_of_a_panel_is_found_and_nothing_else(seed):
    row = int(np.random.default_rng(100 + seed).integers(480))
    assert not off_its_course(*cells(panel(seed))).any()
    assert np.flatnonzero(off_its_course(*cells(panel(seed, wrong=row)))).tolist() == [row]


def test_the_first_and_the_last_year_have_neighbours_on_one_side_only():
    d = panel(0)
    for row in (30 * 7, 30 * 7 + 29):
        y, unit, year = cells(d)
        y[row] = 400
        assert np.flatnonzero(off_its_course(y, unit, year)).tolist() == [row]


def test_what_a_unit_keeps_is_no_odd_value():
    y, unit, year = cells(panel(0))
    y[(unit == 7) & (year >= 2003)] += 300
    assert not off_its_course(y, unit, year).any()


def test_a_unit_that_begins_to_grow_makes_no_mistake():
    y, unit, year = cells(panel(0))
    grows = np.log(np.array([6.0, 60, 200, 500, 900, 1400, 1900]))
    y[unit == 7] = np.r_[grows, grows[-1] + 0.1 * np.arange(1, 24)]
    y[unit != 7] = y[unit != 7] / 100
    assert not off_its_course(y, unit, year).any()


def test_what_several_units_do_in_one_year_is_an_event():
    y, unit, year = cells(panel(0))
    y[np.isin(unit, (3, 7)) & (year == 2003)] += 300
    assert not off_its_course(y, unit, year).any()
    y[year == 2010] += 300  # and so is what all of them do
    assert not off_its_course(y, unit, year).any()


def test_where_many_values_are_far_out_these_numbers_are_like_that():
    y, unit, year = cells(panel(0))
    for k in range(6):
        y[30 * k + 4 * k + 2] *= 10
    assert not off_its_course(y, unit, year).any()


def test_a_value_beyond_all_others():
    y = np.random.default_rng(0).normal(40, 5, 600)
    assert not beyond_all(y).any()
    for wrong in (400.0, -400.0):
        y[17] = wrong
        assert np.flatnonzero(beyond_all(y)).tolist() == [17]
    y[:12] = 400.0  # two in a hundred are no slip
    assert not beyond_all(y).any()


def test_a_few_values_tell_nothing():
    y = np.array([1.0, 2, 3, 4, 5, 6, 500])
    assert not beyond_all(y).any()
    assert not off_its_course(y, np.zeros(7, dtype=int), np.arange(7.0)).any()
    assert not beyond_all(np.repeat([0.0, 1.0, 100.0], [300, 40, 1])).any()  # hardly any values


# ---------------------------------------------------------------------------------------
# what the sweep makes of them
# ---------------------------------------------------------------------------------------


def test_such_a_value_counts_for_its_own_unit_only():
    d = panel(0, wrong=30 * 8)
    table = build_table(d)
    assert [n for n in table.notes if "mistake" in n] == [
        "income: 341.4 for P08 in 1990 lies far from the values around it: a mistake in the "
        "table, or something that happened once. No comparison of groups counts it"]

    def counted(group):
        part = part_of(table, Job("did", "year", ("income",), group))
        return np.isfinite(part["income"].values[30 * 8])

    table.combined.append(table.group("place", ["P08", "P09"], []))
    assert counted("place = P08")
    assert not counted("place = P01")
    assert not counted("place = P08 or P09")


def test_a_table_without_such_a_value_says_nothing_of_it():
    table = build_table(panel(0))
    assert table["income"].far is None
    assert not any("mistake" in n for n in table.notes)


@pytest.mark.parametrize("row", [30 * 8, 30 * 10 + 1])
def test_one_wrong_value_hides_nothing_that_several_units_do(row):
    r = told(panel(0, wrong=row), designs=["subset"])
    lead = r.findings[0]
    assert lead.headline == f"A jump in income for {FOUR} in 2005, but not for the others"
    assert lead.grade == "strong"


def test_one_wrong_value_is_nothing_that_several_units_do():
    r = told(panel(1, wrong=30 + 17))  # P01 in 2007
    assert all("temporary" not in f.headline or "P00" not in f.headline for f in r.findings)
    assert r.findings[0].headline == (
        f"A jump in income for {FOUR} in 2005, but not for the others")


def test_one_wrong_value_hides_no_effect_of_a_law():
    """Eight of 16 places adopt it in different years, and it is worth 7. One income of a place
    without the law is ten times too large."""
    d = panel(0, rise=0.0, wrong=30 * 12 + 9)
    start = np.r_[np.arange(1999, 2007), np.full(8, 2100)]
    d["law"] = (d["year"] >= start[pd.factorize(d["place"])[0]]).astype(int)
    d["income"] += 7.0 * d["law"]
    lead = told(d, designs=["policy"]).findings[0]
    assert lead.grade == "strong" and lead.headline == "A rise in income once law switches on"
    assert lead.effect.ci[0] < 7 < lead.effect.ci[1] and lead.effect.ci[1] < 10


def test_one_odd_year_of_one_place_may_be_a_mistake():
    r = told(panel(2, wrong=30 * 12 + 22))  # P12 in 2012
    odd = next(f for f in r.findings if "temporary rise" in f.headline)
    assert "place = P12 in 2012" in odd.headline and odd.grade == "moderate"
    check = next(c for c in odd.checks if c.name == "more than one value")
    assert check.passed is None and check.needed


def test_one_wrong_income_hides_no_break_along_a_score():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, 600)
    y = 40 + 0.05 * x + 5 * (x >= 50) + rng.normal(0, 5, 600)
    y[int(np.flatnonzero(np.abs(x - 48) < 1)[0])] *= 10
    r = told(pd.DataFrame({"score": x.round(1), "income": y.round(1)}), designs=["rd"])
    lead = r.findings[0]
    assert abs(lead.test.cutoff - 50) < 2 and 2 < lead.effect.estimate < 8
    assert any("lies far beyond all others" in n for n in r.notes)


def test_what_one_of_four_places_does_is_not_told_of_all_four():
    """They are up for good together, and one of them is up by 40 more for three years."""
    d = panel(0)
    d["income"] += 40.0 * ((d["place"] == "P01") & d["year"].between(2010, 2012))
    titles = [f.headline for f in told(d).findings]
    assert f"A jump in income for {FOUR} in 2005, but not for the others" in titles
    assert ("A temporary rise in income for place = P01 from 2010 to 2012, but not for the others"
            in titles)
    assert not any("temporary" in s and "P00" in s for s in titles)
