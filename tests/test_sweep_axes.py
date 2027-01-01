"""Along what may one look for a break? One axis per series, short panels, natural thresholds."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import natural_points, plan, relations
from natex.sweep.runner import sweep


def _series(n=120, seed=0):
    """Monthly prices that all rise together, and a law from month 70 on."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return pd.DataFrame({
        "month": pd.date_range("2010-01-01", periods=n, freq="MS").strftime("%Y-%m-%d"),
        "cpi": 100 + 0.3 * t + np.cumsum(rng.normal(0, 0.4, n)),
        "food": 90 + 0.35 * t + np.cumsum(rng.normal(0, 0.5, n)),
        "fuel": 80 + 25 * (t >= 60) + np.cumsum(rng.normal(0, 1.5, n)),
        "law": (t >= 70).astype(int)})


def test_the_columns_of_one_series_are_only_compared_with_time():
    table = build_table(_series())
    assert table.series == "month"
    jobs = plan(table)
    assert {(j.design, j.running) for j in jobs} == {("its", "month")}  # one row per month:
    # neither do prices jump "along" other prices, nor is a number of rows worth counting
    assert "law" not in {k for j in jobs for k in j.targets}
    for f in sweep(_series(), replicas=99).findings:
        assert f.test.running == "month"


def test_averages_by_age_are_a_series_along_age():
    """Published tables often hold one row per bin of the running variable."""
    rng = np.random.default_rng(3)
    age = 19.07 + np.arange(48) / 12
    deaths = 92 + 1.0 * (age - 21) + 7.7 * (age >= 21) + rng.normal(0, 1.1, 48)
    df = pd.DataFrame({"agecell": age, "all": deaths, "crashes": 0.4 * deaths + rng.normal(
        0, 0.7, 48), "drugs": 4 + 0.6 * (age - 21) + rng.normal(0, 0.35, 48)})
    table = build_table(df)
    assert table.series == "agecell"
    assert table.serial("agecell")  # it was one row after another for whole numbers only
    assert {j.running for j in plan(table)} == {"agecell"}
    lead = sweep(df, replicas=199).findings[0]
    assert abs(lead.test.cutoff - 21) < 0.1 and lead.grade != "weak"
    assert lead.test.target in ("all", "crashes")


def test_a_policy_in_a_short_panel_is_examined():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"city": np.repeat(np.arange(1, 31), 6), "year": np.tile(range(2001, 2007), 30)}
    )
    start = np.where(df["city"] <= 12, 2004 + df["city"] % 2, 9999)
    df["zone"] = (df["year"] >= start).astype(int)
    df["claims"] = (rng.normal(50, 8, 31)[df["city"]] + 2 * (df["year"] - 2001) - 6 * df["zone"]
                    + rng.normal(0, 2, 180))
    jobs = plan(build_table(df))
    assert [(j.design, j.running, j.group, j.targets) for j in jobs if j.running == "year"] == [
        ("policy", "year", "zone", ("claims",))]
    lead = sweep(df, replicas=199).findings[0]
    assert lead.test.design == "policy" and lead.effect.estimate == pytest.approx(-6, abs=1.2)


def _laws(seed=0, states=32, years=24, effect=-3.0):
    """Two laws of the states: one in force for part of the year it starts, one an age limit."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(states):
        start, level = 8 + rng.integers(0, 10) + 0.25 * rng.integers(1, 4), rng.normal(20, 3)
        raised = 5 + int(rng.integers(0, 6)) if i % 2 else None
        for t in range(years):
            strict = float(np.clip(t + 1 - start, 0, 1))
            limit = 21.0 if raised is None or t > raised else 19.5 if t == raised else 18.0
            rows.append((f"S{i:02d}", 1980 + t, strict, limit, float(rng.random() < 0.5),
                         level + 0.2 * t + effect * (strict >= 0.5) + rng.normal(0, 1.2)))
    return pd.DataFrame(rows, columns=["state", "year", "zerotol", "minage", "rain", "deaths"])


def test_a_law_in_force_for_part_of_a_year_is_a_policy_and_so_is_a_limit_that_moves():
    table = build_table(_laws())
    law, limit = table["zerotol"], table["minage rises"]
    assert law.kind == limit.kind == "binary" and set(np.unique(law.values)) == {0.0, 1.0}
    assert "minage" not in {v.key for v in table.of_kind("numeric")}
    assert np.isclose(limit.values[_laws().state == "S01"].sum(), 24 - 1 - np.flatnonzero(
        _laws().query("state == 'S01'").minage.to_numpy() == 18)[-1])
    jobs = plan(table)
    assert {j.group for j in jobs if j.design == "policy"} == {"zerotol", "minage rises"}
    assert not {"zerotol", "minage rises", "minage"} & {k for j in jobs for k in j.targets}
    assert not any(j.group in ("zerotol", "minage rises") for j in jobs if j.design == "did")


def test_a_law_with_kinds_that_come_and_go_is_one_policy_per_kind():
    """No seat belt law, one for drivers only, one that the police may enforce on its own."""
    df = _laws()
    late = np.where(df.year < 1986, 0, np.where(df.year < 1993, 2, 1))
    early = np.where(df.year < 1990, 1, 2)
    even = df.state.str[1:].astype(int) % 2 == 0
    df["seatbelt"] = np.where(even, late, early)
    table = build_table(df)
    kinds = [v for v in table.variables if v.source == "seatbelt"]
    assert {v.key for v in kinds} == {"seatbelt = 0", "seatbelt = 1", "seatbelt = 2"}
    assert all(v.law for v in kinds) and "seatbelt" not in table


def _two_kinds(codes=(0, 1, 2), does=(0, -4, 4), seed=0):
    """14 of 36 states pass a law of the first kind and 10 one of the second, and nobody goes on."""
    rng = np.random.default_rng(seed)
    kind = np.zeros((36, 18), dtype=int)
    for i in range(24):
        kind[i, rng.integers(4, 14):] = 1 if i < 14 else 2
    y = (rng.normal(50, 3, 36)[:, None] + rng.normal(0, 0.5, 18).cumsum()
         + rng.normal(size=kind.shape) + np.array(does)[kind])
    u, t = (x.ravel() for x in np.indices(y.shape))
    return pd.DataFrame({"state": [f"S{i:02d}" for i in u], "year": 1990 + t,
                         "beltlaw": np.array(codes)[kind].ravel(), "deaths": y.ravel().round(2)})


@pytest.mark.parametrize("codes", [(0, 1, 2), (1, 2, 3)])
def test_two_kinds_of_a_law_are_no_limit_that_rises(codes):
    """One saves four lives and the other one costs four. "Once beltlaw rises" they were 1.2
    fewer."""
    df = _two_kinds(codes)
    table = build_table(df)
    kinds = [v for v in table.variables if v.source == "beltlaw"]
    assert [v.key for v in kinds] == [f"beltlaw = {q}" for q in codes[1:]]
    other = df["beltlaw"].to_numpy() == codes[2]
    assert np.isnan(kinds[0].values[other]).all() and np.isfinite(kinds[0].values[~other]).all()
    found = sweep(df, designs=["policy"], replicas=199, rng=np.random.default_rng(0)).findings
    assert {f.test.group: f.effect.estimate for f in found if f.grade != "weak"} == {
        f"beltlaw = {codes[1]}": pytest.approx(-4, abs=1),
        f"beltlaw = {codes[2]}": pytest.approx(4, abs=1)}


def test_a_number_that_units_raise_step_by_step_still_rises():
    """Most states go from none over the first level to the second, and nobody goes back."""
    df = _two_kinds()
    late = df.groupby("state")["beltlaw"].cumsum() > 4
    df["beltlaw"] = np.where(df["beltlaw"] > 0, 1 + late, 0)
    assert [v.key for v in build_table(df).variables if v.source == "beltlaw"] == ["beltlaw rises"]


def test_the_effect_of_such_a_law_is_found():
    """In one draw of twenty the states drift apart before by chance (p = .05 in the first of
    these), and that costs a grade."""
    grades = []
    for seed in range(4):
        out = sweep(_laws(seed), replicas=199)
        lead = out.findings[0]
        found = lead.test.design, lead.test.group, lead.test.target
        assert found == ("policy", "zerotol", "deaths")
        assert lead.effect.estimate == pytest.approx(-3, abs=0.8)
        assert not any(f.test.group == "minage rises" for f in out.findings)
        grades.append(lead.grade)
    assert grades.count("strong") >= 3


def test_zero_and_one_half_are_natural_thresholds():
    rng = np.random.default_rng(3)
    margin = rng.normal(0, 30, 1300)
    df = pd.DataFrame({"margin": margin, "income": np.exp(rng.normal(10, 1, 1300)),
                       "size": rng.uniform(5, 45, 1300), "age": rng.uniform(18, 95, 1300),
                       "union_vote": np.clip(rng.normal(55, 12, 1300), 1, 99)})
    df["next"] = 45 + 0.25 * margin + 7 * (margin > 0) + rng.normal(0, 14, 1300)
    table = build_table(df)
    points = natural_points(table, relations(table))
    assert ("margin", 0.0, "zero") in points and ("union_vote", 50.0, "one half") in points
    assert {k for k, _, _ in points} <= {"margin", "union_vote", "next"}  # nobody is half an age
    out = sweep(df, replicas=199)
    lead = out.findings[0]
    assert (lead.test.running, lead.test.target, lead.test.label) == ("margin", "next", "zero")
    assert lead.effect.ci[0] < 7 < lead.effect.ci[1]
    assert "changes its sign" in lead.sentence


def test_a_break_elsewhere_is_not_reported_at_a_point_fixed_in_advance():
    """The price jumps in month 60. The law of month 70 is close enough to feel that."""
    rng = np.random.default_rng(4)
    t = np.arange(120)
    df = pd.DataFrame({"month": pd.date_range("2010-01-01", periods=120, freq="MS"),
                       "fuel": 80 + 0.1 * t + 9 * (t >= 60) + rng.normal(0, 2, 120),
                       "law": (t >= 70).astype(int)})
    out = sweep(df, replicas=199)
    assert [round(f.test.cutoff, 2) for f in out.findings] == [2015.0]
    assert "law" not in out.findings[0].sentence


def test_a_rule_that_only_follows_the_calendar_is_no_threshold_of_another_column():
    """The law starts when prices happen to pass 121: prices did not start it."""
    df = _series()
    df["cpi"] = 100 + 0.3 * np.arange(120)  # a straight line: the law switches at one price
    out = sweep(df, replicas=99)
    assert all(f.test.running == "month" for f in out.findings)
    assert ("cpi", "law") not in out.rules and ("month", "law") in out.rules
