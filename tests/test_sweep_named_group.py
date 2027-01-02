"""Who names a group or a treatment asks about it, and not about everything else in the table."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep

ASK = dict(replicas=99)


def _people(n=400, seed=1, north=0.0, all_rows=0.0):
    """Visits by score. In the North, or for everybody, something begins at a score of 60."""
    rng = np.random.default_rng(seed)
    score, age = rng.integers(0, 101, n), rng.integers(18, 90, n)
    region = rng.choice(["North", "South"], n)
    above = score >= 60
    return pd.DataFrame({
        "score": score, "age": age, "region": region,
        "income": (10 ** rng.normal(4.3, 0.2, n)).round(-2),
        "visits": (20 + 0.02 * age + north * (above & (region == "North")) + all_rows * above
                   + rng.normal(0, 1, n)).round(2)})


def _panel(effect=0.0, units=20, periods=14, seed=2):
    rng = np.random.default_rng(seed)
    unit, year = (a.ravel() for a in np.meshgrid(np.arange(units), np.arange(periods)))
    start = np.where(np.arange(units) < 8, rng.integers(5, 10, units), 99)
    law = (year >= start[unit]).astype(int)
    return pd.DataFrame({
        "town": [f"town {u:02d}" for u in unit], "year": 2000 + year, "law": law,
        "jobs": (50 + unit + effect * law + rng.normal(0, 1, unit.size)).round(2),
        "rent": (20 + rng.normal(0, 1, unit.size)).round(2)})


def _students(n=500, seed=3, exact=True):
    """A grant from 60 points on raises later pay; ``exact`` or taken by most of them only."""
    rng = np.random.default_rng(seed)
    points, age = rng.integers(0, 101, n), rng.integers(18, 30, n)
    grant = (points >= 60) if exact else rng.random(n) < np.where(points >= 60, 0.9, 0.1)
    return pd.DataFrame({
        "points": points, "age": age, "grant": grant.astype(int), "height": rng.normal(170, 9, n),
        "pay": (30 + 0.05 * points + 5 * grant + rng.normal(0, 1.5, n)).round(2)})


def _others(r, group):
    """The questions that are not about the group. A yes/no column has two sides, and both are."""
    t = r.tests[~r.tests.stage.isin(["linked", "further"])]
    about = t.group.isin([group, f"{group} = yes", f"{group} = no"]) | (t.running == group) | (
        t.target.isin([group, f"number of rows: {group}"]))
    return t[~about]


@pytest.mark.parametrize("df, group", [
    (_people(), "region = North"), (_people(), "income < 20000"), (_panel(), "law"),
    (_students(exact=False), "grant"),
    (_people().assign(asked=pd.date_range("2015-01-01", periods=400)), "region = North")])
def test_every_question_is_about_the_group_that_was_named(df, group):
    r = sweep(df, groups=[group], **ASK)
    group = group if group in r.table else next(v.key for v in r.table.combined)
    others = _others(r, group)
    assert r.asked and not len(others), others[["design", "running", "target", "group"]]
    assert len(_others(sweep(df, **ASK), group))  # there is more to ask


def test_what_only_the_named_group_does_is_found():
    r = sweep(_people(north=3.0), groups=["region = North"], **ASK)
    f = r.findings[0]
    assert f.headline == "A jump in visits at score = 60 in region = North, and only there"
    assert f.grade != "weak"


def test_a_break_of_all_rows_is_none_of_the_group():
    r = sweep(_people(all_rows=3.0), groups=["region = North"], **ASK)
    assert not [f for f in r.found if f.grade != "weak" and "only there" in f.headline]
    assert not [t for t in r.tests.itertuples() if t.group is None and t.target == "visits"
                and t.stage == "search"]


def test_what_changes_where_all_rows_get_the_treatment_is_about_the_treatment():
    r = sweep(_students(), groups=["grant"], **ASK)
    (f,) = [f for f in r.found if f.grade != "weak"]
    assert f.headline == "A jump in pay at points = 60" and f.grade == "strong"
    assert "That is exactly where grant switches" in f.sentence
    at = r.tests[(r.tests.stage == "rule") & (r.tests.running == "points")]
    assert {"pay", "age", "height"} <= set(at.target)  # what else changes there is a check
    assert not len(_others(r, "grant")[lambda t: t.stage == "search"])


def test_all_columns_are_looked_up_where_the_treatment_is_found_to_jump():
    r = sweep(_students(exact=False), groups=["grant"], **ASK)
    (f,) = [f for f in r.found if f.grade != "weak"]
    linked = r.tests[r.tests.stage == "linked"]
    assert {"pay", "age", "height"} <= {*linked.target, f.test.target}
    assert f.headline.startswith("A jump in pay at points = ") and abs(f.test.cutoff - 60) <= 2


@pytest.mark.parametrize("group", ["grant", "height < 170"])
def test_a_place_and_a_group_that_are_named_leave_no_question_open(group):
    """All rows get the grant at 60, so what all of them do there is the answer; of a group that
    is there on both sides, its own rows are."""
    r = sweep(_students(), groups=[group], at=[("points", 60, "a rule")], search=False, fdr=1.0,
              **ASK)
    assert not r.remarks, r.remarks
    designs = set(r.tests.design)
    assert "rd" in designs if group == "grant" else "within" in designs
    assert group == "grant" or "pay" not in set(r.tests[r.tests.design == "rd"].target)


@pytest.mark.parametrize("df, design, own, place", [
    (_people(north=3.0), "rd", "within", ("score", 60, None)),
    (_panel().assign(east=lambda d: (d.town < "town 10") * 1), "its", "did", ("year", 2007, None))])
def test_a_design_for_all_rows_is_asked_of_the_named_group(df, design, own, place):
    group = "region = North" if design == "rd" else "east"
    for more in ({}, {"at": [place], "search": False}):
        r = sweep(df, designs=[design], groups=[group], **more, **ASK)
        assert own in set(r.tests.design) and not len(_others(r, group))
        assert not [n for n in r.remarks if not n.startswith("nothing clear at year = 2007: ")]
