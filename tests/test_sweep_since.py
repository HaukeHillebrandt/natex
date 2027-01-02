"""The plainest difference-in-differences: units, years, and a yes/no column that never changes."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep
from natex.sweep.since import clearer, dates_of, parted


def _firms(years=6, effect=2.0, seed=0, units=50, treated=20, drift=0.0, rho=0.0):
    """Firms with a level of their own; from half time on the treated ones sell more."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, (units, years))
    for t in range(1, years):
        e[:, t] += rho * e[:, t - 1]
    group = np.zeros(units)
    group[rng.permutation(units)[:treated]] = 1
    y = (rng.normal(60, 4, units)[:, None] + rng.normal(0, 0.4, years).cumsum() + e
         + group[:, None] * (effect * (np.arange(years) >= years // 2) + drift * np.arange(years)))
    u, t = (x.ravel() for x in np.indices(y.shape))
    return pd.DataFrame({"firm": [f"F{i:03d}" for i in u], "year": 2010 - years // 2 + t,
                         "treated": group[u].astype(int), "sales": y.ravel().round(2)})


def _asked(d, rng, **kw):
    ids = pd.factorize(d["firm"])[0]
    return parted(
        ids, *(d[k].to_numpy(dtype=float) for k in ("year", "sales", "treated")), rng, **kw
    )


@pytest.mark.parametrize("years", [3, 4, 6, 9, 16])
def test_a_group_that_never_changes_is_compared_with_the_others_however_few_the_years(years):
    """With less than ten years nobody asked about it, and a table whose whole story it is got no
    answer. With sixteen the firms were listed one by one."""
    found = sweep(_firms(years), replicas=199, rng=np.random.default_rng(0)).findings
    assert found[0].headline.startswith("A jump in sales for treated in 2010, ")
    assert not [f.headline for f in found if "F0" in f.headline]
    assert found[0].effect.estimate == pytest.approx(2.0, abs=0.8)
    # with one year before, nobody can see whether the two groups moved alike
    assert found[0].grade == ("strong" if years > 3 else "moderate")
    assert "That is 20 of 50 units (firm)." in found[0].sentence


def _lessons(years, start, effect, seed, units=300):
    """Lessons from the year ``start`` on for pupils who did badly in the year before, be it a bad
    day or not. Who had one is back to normal a year later, with or without lessons."""
    rng = np.random.default_rng([years, start, seed])
    usual, day = rng.normal(50, 8, units), rng.normal(0, 6, (years, units))
    low = rng.random(units) < 1 / (1 + np.exp((usual + day[start - 1] - 46) / 4))
    score = usual + effect * (low & (np.arange(years)[:, None] >= start)) + day
    k, u = (x.ravel() for x in np.indices(score.shape))
    return pd.DataFrame({"pupil": [f"P{i:03d}" for i in u], "year": 2015 + k,
                         "lessons": np.where(low, "yes", "no")[u], "score": score.ravel().round(1)})


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("effect, grade", [(0.0, "weak"), (5.0, "moderate")])
def test_with_one_year_before_who_had_a_bad_day_is_compared_with_others_who_had_one(
        effect, grade, seed):
    d = _lessons(3, 1, effect, seed)
    r = sweep(d, rng=np.random.default_rng(seed), replicas=199, designs=["did"])
    lead = r.findings[0]
    checks = {c.name: c for c in lead.checks}
    assert lead.test.group == "lessons" and lead.grade == grade
    assert checks["parallel before"].passed is checks["quiet before"].passed is None
    assert checks["same start"].passed is (True if effect else False)
    assert "units (pupil) that started at the same level" in checks["same start"].detail
    said = [m for m in r.remarks if m.startswith("maybe only back to normal")]
    assert len(said) == (0 if effect else 1)


@pytest.mark.parametrize("seed", range(3))
def test_one_bad_year_right_before_the_lessons_is_no_event_of_its_own(seed):
    """It was told as a drop in 2019, "strong", and the lessons of 2020 were lost beside it."""
    r = sweep(_lessons(8, 5, 5.0, seed), rng=np.random.default_rng(seed), replicas=199,
              designs=["did"])
    lead = r.findings[0]
    assert lead.test.cutoff == 2020 and lead.test.group == "lessons"
    assert lead.effect.estimate == pytest.approx(5.0, abs=2.0) and lead.grade != "strong"
    assert not {c.name: c.passed for c in lead.checks}["parallel before"]
    assert not [f.headline for f in r.findings[1:] if f.grade != "weak"]


def test_a_date_can_be_named_in_a_short_panel():
    d = _firms(6)
    r = sweep(d, at=[("year", 2010, None)], groups=["treated"], replicas=199)
    assert r.findings[0].test.cutoff == 2010 and not [n for n in r.notes if "need 10" in n]


def test_units_that_a_column_names_are_told_under_its_name():
    """Two other counties seemed to fall as well, and the headline listed 27 of them."""
    rng = np.random.default_rng(1)
    south, year = rng.random(75) < 0.35, np.arange(2000, 2018)
    y = (rng.normal(50, 6, 75)[:, None] + rng.normal(0, 0.6, 18).cumsum()
         + rng.normal(0, 1, (75, 18))
         - 2.0 * south[:, None] * (year >= 2010))
    u, t = (x.ravel() for x in np.indices(y.shape))
    d = pd.DataFrame({"county": [f"C{i:03d}" for i in u], "year": year[t],
                      "south": np.where(south, "yes", "no")[u], "jobs": y.ravel().round(2)})
    lead = sweep(d, replicas=199, rng=np.random.default_rng(1)).findings[0]
    assert lead.headline.startswith("A drop in jobs for south in 2010, ")


@pytest.mark.parametrize("rho, treated", [(0.5, 2), (0.8, 4), (1.0, 10)])
def test_units_that_carry_on_from_year_to_year_are_no_evidence(rho, treated):
    rng = np.random.default_rng(3)
    p = np.array([_asked(_firms(6, 0.0, seed, 30, treated, rho=rho), rng, replicas=99).p_value
                  for seed in range(60)])
    assert np.mean(p <= 0.05) <= 0.15 and np.mean(p <= 0.5) >= 0.25


def test_a_gap_that_grows_steadily_is_no_jump():
    rng = np.random.default_rng(0)
    p = [_asked(_firms(9, 0.0, seed, drift=0.5), rng, replicas=99).p_value for seed in range(20)]
    assert np.mean(np.array(p) <= 0.05) <= 0.1


def test_p_is_never_lower_than_one_in_all_ways_to_draw_the_group():
    b = _asked(_firms(9, 30.0, units=12, treated=2), np.random.default_rng(0), replicas=99)
    assert b.cutoff == 2010 and 1 / 66 <= b.p_value <= 0.05


def test_units_that_change_sides_and_missing_cells_do_not_matter():
    d = _firms(6)
    d.loc[(d["firm"] == "F000") & (d["year"] >= 2009), "treated"] ^= 1
    d.loc[d["firm"] == "F000", "sales"] += 1000.0 * (d["year"] >= 2009)
    d.loc[np.random.default_rng(0).random(len(d)) < 0.1, "sales"] = np.nan
    b = _asked(d.sample(frac=1, random_state=0), np.random.default_rng(0))
    assert b.cutoff == 2010 and b.p_value < 1e-4


def test_what_cannot_be_asked_says_so():
    d, rng = _firms(6, units=20, treated=1), np.random.default_rng(0)
    assert np.isnan(_asked(d, rng).p_value) and "fewer than two units" in _asked(d, rng).reason
    assert np.isnan(_asked(_firms(2), rng).p_value)
    assert list(dates_of(np.arange(3.0))) == [1, 2] and not dates_of(np.arange(3.0), at=7.0).size
    assert list(dates_of(np.arange(5.0), beside=(False, True))) == [1, 2, 3]
    assert list(dates_of(np.arange(5.0), beside=(True, False))) == [2, 3, 4]
    assert not dates_of(np.arange(2.0), beside=(False, True)).size


@pytest.mark.parametrize("seed", range(4))
def test_units_that_hardly_ever_change_by_themselves_do_not_stop_the_search(seed):
    """Five public clinics raise their fee in the same year, and one of the seven others changes its
    own once. The gap is the same from both sides: what is told is who moved."""
    g = np.random.default_rng(seed)
    fee = np.repeat(np.round(30 + g.normal(0, 4, 12), 2)[:, None], 6, axis=1)
    fee[:5, 3:] += 9
    fee[5 + seed, 1 + seed:] += 1.2
    u, t = (x.ravel() for x in np.indices(fee.shape))
    df = pd.DataFrame({"clinic": [f"clinic {i:02d}" for i in u], "owner": np.where(
        u < 5, "public", "private"), "year": 2005 + t, "fee": fee.ravel()})
    r = sweep(df, rng=g, replicas=99)
    assert r.found[0].headline == "A jump in fee for public in 2008, but not for the others"


def test_a_second_look_has_its_price():
    one = _asked(_firms(6), np.random.default_rng(0))
    worse, better = (type(one)(**{**vars(one), "p_value": p}) for p in (0.04, 1e-9))
    assert clearer(worse, better)[1] and clearer(worse, better)[0].p_value == pytest.approx(5e-9)
    assert not clearer(better, worse)[1]
    assert clearer(better, worse)[0].p_value == pytest.approx(1.25e-9)
