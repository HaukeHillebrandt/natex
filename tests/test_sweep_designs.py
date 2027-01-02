"""Enumerating and running every design a table allows."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import (
    ROWS,
    Job,
    benjamini_hochberg,
    count_edges,
    count_grid,
    count_of,
    counts,
    plan,
    relations,
    run_job,
    values_once,
)
from natex.sweep.findings import step_name
from natex.sweep.runner import sweep


def _run(table, jobs, seed=0, replicas=199):
    rngs = np.random.default_rng(seed).spawn(len(jobs))
    return [t for job, rng in zip(jobs, rngs) for t in run_job(table, job, rng, replicas=replicas)]


def _best(tests, **want):
    hits = [t for t in tests if all(getattr(t, k) == v for k, v in want.items())]
    return min(hits, key=lambda t: t.p_value)


def _people(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n)
    grant = np.where(score >= 60, "Yes", "No")
    return pd.DataFrame({
        "score": score,
        "grant": grant,
        "income": 20 + 0.1 * score + 8 * (score >= 60) + rng.normal(0, 4, n),
        "height": rng.normal(170, 9, n),
        "region": rng.choice(["north", "south", "east"], n),
        "joined": pd.to_datetime("2015-01-01") + pd.to_timedelta(rng.integers(0, 2500, n), "D"),
    })


def test_every_pair_is_planned_and_nothing_is_tested_against_itself():
    table = build_table(_people())
    jobs = plan(table)
    pairs = {(j.running, t) for j in jobs if j.design in ("rd", "its") for t in j.targets}
    assert {("score", "income"), ("income", "score"), ("joined", "income"), ("income", "grant"),
            ("height", "region = north")} <= pairs
    assert ("score", "grant") not in pairs  # assigned by the score: the treatment itself
    assert not any(table[r].source == table[t].source for r, t in pairs)
    did = {(j.group, t) for j in jobs if j.design == "did" for t in j.targets}
    assert ("region = north", "income") in did
    assert not any(table[g].source == table[t].source for g, t in did)
    corner = {(j.running, t) for j in jobs if j.design == "corner" for t in j.targets}
    assert ("score", "income") in corner and ("score", "grant") not in corner
    assert not any(table[r].source == table[t].source for r, t in corner)
    assert {j.design for j in jobs} == {"rd", "within", "corner", "its", "did", "exposure",
                                        "density", "arrivals", "feast"}


def test_the_calendar_year_of_a_date_is_not_a_finding():
    df = _people()
    df["join year"] = df["joined"].dt.year
    df["income in cents"] = df["income"] * 100
    table = build_table(df)
    rel = relations(table)
    assert ("joined", "join year") in rel.same
    assert table.skipped["income in cents"] == "a rescaled copy of income"
    assert rel.rules[("score", "grant")] == [np.sort(df["score"][df["score"] >= 60])[0]]
    pairs = {(j.running, t) for j in plan(table) for t in j.targets}
    assert ("joined", "join year") not in pairs and ("income", "income in cents") not in pairs
    # one copy of the same information is enough as a running variable
    running = {j.running for j in plan(table) if j.design in ("rd", "its")}
    assert "join year" not in running and "income in cents" not in running


def test_an_undeclared_threshold_is_found_with_its_outcome():
    table = build_table(_people())
    jobs = [j for j in plan(table) if j.design == "rd" and j.running == "score"]
    tests = _run(table, jobs)
    effect = _best(tests, target="income", kind="jump")
    assert effect.p_value < 1e-4 and abs(effect.cutoff - 60) < 1
    assert _best(tests, target="height").p_value > 0.01


def test_bunching_below_a_threshold_is_found():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, 4000)
    move = (x > 50) & (x < 60) & (rng.random(4000) < 0.6)
    x[move] = rng.uniform(45, 50, move.sum())
    table = build_table(pd.DataFrame({"turnover": x, "z": rng.normal(size=4000)}))
    tests = _run(table, [j for j in plan(table) if j.design == "density" and
                         j.running == "turnover"])
    t = _best(tests, kind="jump")
    assert t.p_value < 0.01 and abs(t.cutoff - 50) < 3 and t.target == "number of rows"


def test_a_jump_in_arrivals_is_found_for_the_group_that_drives_it():
    rng = np.random.default_rng(2)
    base = rng.uniform(2010, 2020, 1500)
    extra = rng.uniform(2016, 2020, 700)
    df = pd.DataFrame({"year": np.r_[base, extra],
                       "type": np.r_[rng.choice(["a", "b"], 1500), np.repeat("b", 700)]})
    df["date"] = pd.to_datetime("2010-01-01") + pd.to_timedelta((df.year - 2010) * 365.25, "D")
    table = build_table(df.drop(columns="year"))
    tests = _run(table, [j for j in plan(table) if j.design == "arrivals"])
    t = _best(tests, target="number of rows: type = b", kind="jump")
    assert t.p_value < 0.001 and abs(t.cutoff - 2016) < 0.5
    assert _best(tests, target="number of rows: type = a", kind="jump").p_value > 0.01


def test_a_policy_column_in_a_panel_is_used_whatever_the_unit_is_called():
    rng = np.random.default_rng(3)
    rows = [(i, 2000 + t, "Yes" if (i < 6 and t >= 9) else "No",
             i % 7 + 0.3 * t + 4 * (i < 6 and t >= 9) + rng.normal())
            for i in range(24) for t in range(16)]
    df = pd.DataFrame(rows, columns=["district", "year", "ban in force", "accidents"])
    table = build_table(df)
    jobs = [j for j in plan(table) if j.design == "policy"]
    assert [(j.unit, j.running, j.group) for j in jobs] == [("district", "year", "ban in force")]
    t = _best(_run(table, jobs), target="accidents")
    assert t.p_value < 0.001 and t.kind == "jump"


def test_a_policy_that_differs_by_region_and_year_works_without_a_panel():
    rng = np.random.default_rng(4)
    n = 6000
    region = rng.choice(list("ABCDEFGHIJ"), n)
    year = rng.integers(2005, 2019, n)
    law = (np.isin(region, ["A", "B", "C"]) & (year >= 2012)).astype(int)
    df = pd.DataFrame({"region": region, "year": year, "law": law,
                       "wage": 10 + 1.5 * law + rng.normal(size=n)})
    table = build_table(df)
    jobs = [j for j in plan(table) if j.design == "policy"]
    assert any(j.unit == "region" and j.group == "law" for j in jobs)
    t = _best(_run(table, jobs), target="wage")
    assert 1 / 120 <= t.p_value * (1 + 1e-9) < 0.01  # 3 of 10 regions: 120 possible assignments


def test_a_known_cutoff_runs_every_design_there():
    table = build_table(_people())
    jobs = plan(table, at=[("score", 60.0, "the published cutoff")])
    assert jobs and all(j.at == 60.0 and j.label == "the published cutoff" for j in jobs)
    tests = _run(table, jobs)
    assert _best(tests, target="income", kind="jump").p_value < 1e-4
    dated = plan(table, at=[("joined", 2018.0, "reform")])
    assert {j.design for j in dated} == {"its", "did", "exposure", "arrivals"}


def test_few_questions_of_one_kind_are_not_drowned_by_many_of_another():
    p = np.r_[0.001, 0.5, 0.6, np.linspace(0.01, 1, 2000)]
    kind = np.r_[["dates"] * 3, ["groups"] * 2000]
    assert benjamini_hochberg(p)[0] > 0.05
    assert benjamini_hochberg(p, kind)[0] < 0.01
    # and the promise stands: without any effect 5% of the tables have a false alarm
    rng = np.random.default_rng(0)
    alarms = [(benjamini_hochberg(rng.random(2003), kind) <= 0.05).any() for _ in range(1000)]
    assert 0.03 < np.mean(alarms) < 0.07


def test_a_correction_never_makes_a_result_look_better():
    """A kind with few questions weighs more. That may not push its corrected value below the
    value it had on its own."""
    p, kind = np.r_[0.9, np.linspace(0.01, 0.4, 40)], np.r_[["few"], ["many"] * 40]
    assert (benjamini_hochberg(p, kind) >= p).all()


def test_benjamini_hochberg_ignores_untestable_rows():
    q = benjamini_hochberg(np.array([0.001, np.nan, 0.02, 0.9]))
    np.testing.assert_allclose(q[[0, 2, 3]], [0.003, 0.03, 0.9])
    assert np.isnan(q[1])


def test_the_density_is_searched_for_jumps_not_for_bends():
    df = pd.DataFrame(
        {
            "staff": np.random.default_rng(0).poisson(30, 2000),
            "z": np.random.default_rng(1).normal(size=2000),
        }
    )
    table = build_table(df)
    job = next(j for j in plan(table, designs=["density"]) if j.running == "staff")
    kinds = {t.kind for t in run_job(table, job, np.random.default_rng(1), replicas=99)}
    assert kinds == {"jump", "pile"}


def test_a_few_extreme_values_do_not_blur_the_counting():
    """Returns and profit margins: with a few extreme rows, bins of equal width put the whole
    middle into three of them, and the slope of the bell looked like a cliff."""
    false = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = rng.standard_t(2, 220) * 10 + 15
        table = build_table(pd.DataFrame({"roe": x, "size": rng.normal(size=x.size)}))
        job = next(j for j in plan(table, designs=["density"]) if j.running == "roe")
        edges = count_grid(x, timed=False)
        middle = np.quantile(x, [0.25, 0.75])
        assert np.histogram(middle, edges)[0].sum() == 2
        assert (middle[1] - middle[0]) / (edges[1] - edges[0]) >= 4
        false += run_job(table, job, rng, replicas=199)[0].p_value <= 0.05
    assert false <= 2


def _pay(rng, share, n=3000):
    """Pay just above a limit of 40,000 is pushed to just below it."""
    x = rng.lognormal(np.log(38_000), 0.45, n)
    go = (x > 40_000) & (x < 44_800) & (rng.random(n) < share)
    x[go] = 40_000 - rng.exponential(480, go.sum())
    return x.round(0)


def test_a_pile_is_found_where_the_number_of_rows_hardly_jumps():
    """Rows that pile up are more and then fewer again. As a jump this was missed in most
    tables, although the same rows are a clear pile once somebody names the limit."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        table = build_table(pd.DataFrame({"pay": _pay(rng, 0.4), "z": rng.normal(size=3000)}))
        assert table["pay"].transform == "log10"
        t = _best(_run(table, [Job("density", "pay", (ROWS,))]), kind="pile")
        assert t.p_value < 0.01 and 10**t.cutoff == pytest.approx(40_000)
        assert t.cutoff_ci[0] < t.gap[0] < t.cutoff <= t.gap[1]
        named = _best(_run(table, [Job("density", "pay", (ROWS,), at=np.log10(4e4))]), kind="pile")
        assert named.p_value < 0.01 and named.cutoff == t.cutoff


def test_a_firm_that_stays_where_it_is_counts_once():
    """Every firm keeps its size over four years. That makes four rows, but not four firms
    that chose the same size, so a few large groups by chance are no pile."""
    p = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({
            "firm": np.repeat(np.arange(1500), 4), "year": np.tile(np.arange(4), 1500),
            "workers": np.repeat(rng.gamma(9, 6, 1500).round(1), 4),
            "sales": rng.normal(size=6000)})
        table = build_table(df)
        assert table.panel is not None and values_once(table, "workers").size == 1500
        p.append(_best(_run(table, [Job("density", "workers", (ROWS,))]), kind="pile").p_value)
    assert np.sum(np.array(p) <= 0.05) <= 2


def test_the_date_of_a_row_is_never_an_outcome():
    """Two surveys in one table: prices tell them apart, which is no effect of prices."""
    rng = np.random.default_rng(2)
    year = rng.choice([82, 87], 400)
    df = pd.DataFrame({"year": year, "income": 8000 + 200 * (year - 82) + rng.normal(0, 300, 400),
                       "post": (year == 87) * 1, "crime": rng.normal(size=400)})
    targets = {k for j in plan(build_table(df)) for k in j.targets}
    assert "crime" in targets and not {"year = 87", "post"} & targets


def test_a_discontinuity_needs_more_rows_than_a_series():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.random(30), "y": rng.normal(size=30)})
    table = build_table(df)
    job = next(j for j in plan(table, designs=["rd"]) if j.running == "x")
    assert "need 40" in run_job(table, job, rng)[0].reason


def test_a_single_unit_is_not_tested_against_yes_no_columns():
    # one unit switching from no to yes once is not a rate that "jumps"
    rows = [(f"s{i}", 2000 + t, "yes" if i < 5 and t >= 6 + i else "no", float(i + t))
            for i in range(12) for t in range(18)]
    table = build_table(pd.DataFrame(rows, columns=["state", "year", "ban", "sales"]))
    single = [j for j in plan(table, designs=["did"]) if j.group.startswith("state = ")]
    assert single and all(j.targets == ("sales",) for j in single)


def _districts(seed=0, ban=None):
    rng = np.random.default_rng(seed)
    rows = [(f"D{i:02d}", 2000 + t, int(i < 8 and t >= 6), 50 + i % 5 + 0.35 * t
             - 4 * (i < 8 and t >= 6) + rng.normal(0, 1.2)) for i in range(30) for t in range(18)]
    df = pd.DataFrame(rows, columns=["district", "year", "ban", "admissions"])
    return df if ban is None else df.assign(ban=ban(rng, len(df)))


def test_units_and_codes_are_groups_but_never_outcomes():
    """Every state has one row per year, so its share of the rows cannot change."""
    df = _districts()
    rng = np.random.default_rng(1)
    df["income"] = rng.normal(30, 5, len(df))
    jobs = plan(build_table(df))
    assert {"rd", "did"} <= {j.design for j in jobs}
    assert not any(t.startswith("district = ") for j in jobs for t in j.targets)
    assert any(j.group and j.group.startswith("district = ") for j in jobs if j.design == "did")
    schools = pd.DataFrame({"district_id": rng.integers(1, 9, 900) * 1000, "year": rng.integers(
        1990, 2010, 900), "score": rng.normal(60, 9, 900), "income": rng.normal(30, 5, 900)})
    jobs = plan(build_table(schools))
    assert not any(t.startswith("district_id") for j in jobs for t in j.targets)
    assert any(j.group and j.group.startswith("district_id = ") for j in jobs)


def test_alternatives_are_no_effects_of_each_other():
    """The police may stop a car for a missing belt (primary) or not (secondary): one law
    replaces the other by definition."""
    df = _districts()
    i, t = df.district.str[1:].astype(int), df.year - 2000
    df["primary"] = ((i < 14) & (t >= 5 + i % 5)).astype(int)
    df["secondary"] = ((i < 26) & (t >= 2) & (df.primary == 0)).astype(int)
    df["other"] = ((i % 2 == 0) & (t >= 4)).astype(int)
    table = build_table(df.drop(columns="ban"))
    jobs = plan(table, targets=["secondary", "other", "admissions"])
    asked = {(j.group, t) for j in jobs for t in j.targets}
    assert ("primary", "admissions") in asked and ("other", "secondary") in asked
    assert ("primary", "secondary") not in asked


def test_in_a_panel_a_group_keeps_its_members():
    """States with a law in force are not the same states every year; that is a policy."""
    df = _districts(ban=lambda rng, n: rng.integers(0, 2, n))
    df["south"] = df.district.str[1:].astype(int) < 12
    groups = {j.group for j in plan(build_table(df), designs=["did"])}
    assert "south" in groups and "ban" not in groups


def test_a_unit_counts_once_wherever_it_stays():
    """Countries grow slowly: their 40 years in one bin are one country, not 40 rows."""
    rng = np.random.default_rng(2)
    size = np.repeat(rng.normal(0, 1, 150), 40) + np.cumsum(rng.normal(0.01, 0.01, (150, 40)),
                                                            axis=1).ravel()
    df = pd.DataFrame({"country": np.repeat(np.arange(150), 40), "year": np.tile(
        np.arange(1970, 2010), 150), "size": size})
    table = build_table(df)
    edges = np.linspace(-3, 3, 41)
    once = counts(size, edges, unit=table.repeated("size"))
    assert (once <= counts(size, edges) + 1e-9).all() and once.sum() < 0.5 * counts(
        size, edges
    ).sum()
    p = [next(iter(run_job(build_table(df.assign(size=np.repeat(rng.normal(0, 1, 150), 40)
                                                 + rng.normal(0, 0.02, 6000))),
                           Job("density", "size", (ROWS,)), rng, replicas=99))).p_value
         for _ in range(25)]
    assert np.mean(np.array(p) <= 0.05) <= 0.16


def test_units_that_wander_from_value_to_value_make_no_jump_in_their_number():
    """Shops whose sales go up and down by chance: each is seen in many neighbouring bins, and
    where one of them turned around their number looked as if it jumped (12% had p <= 0.01)."""
    p = []
    for seed in range(20):
        rng = np.random.default_rng([seed, 1])
        sales = rng.normal(20, 5, 20)[:, None] + np.cumsum(rng.normal(size=(20, 150)), axis=1)
        df = pd.DataFrame({"shop": np.repeat(np.arange(20), 150), "day": np.tile(
            pd.date_range("2016-01-01", periods=150), 20), "sales": sales.ravel()})
        p += [t.p_value for t in run_job(build_table(df), Job("density", "sales", (ROWS,)), rng,
                                         replicas=99) if t.kind == "jump" and t.between is None]
    assert np.sum(np.array(p) <= 0.01) == 0 and np.sum(np.array(p) <= 0.05) <= 3


def test_where_few_units_are_their_number_says_nothing():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"shop": np.repeat(np.arange(8), 60), "day": np.tile(
        pd.date_range("2016-01-01", periods=60), 8), "sales": rng.normal(20, 5, 480)})
    t = next(t for t in run_job(build_table(df), Job("density", "sales", (ROWS,)), rng,
                                replicas=99) if t.kind == "jump")
    assert np.isnan(t.p_value) and t.reason == "only 8 units to count (need 20)"


def test_the_introduction_of_a_policy_is_not_an_outcome():
    jobs = plan(build_table(_districts()))
    assert any(j.design == "policy" and j.group == "ban" for j in jobs)
    assert not any("ban" in t for j in jobs if j.running == "year" for t in j.targets)


def test_an_attribute_that_comes_and_goes_is_not_a_policy():
    # one row per district and year, so every cell is all-0 or all-1 whatever the column means
    jobs = plan(build_table(_districts(ban=lambda rng, n: rng.integers(0, 2, n))))
    assert not any(j.design == "policy" for j in jobs)
    assert any("ban" in j.targets for j in jobs if j.design == "its")


@pytest.mark.parametrize("seed", range(4))
def test_a_notch_is_placed_where_the_rows_stop(seed):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(10.2, 0.6, 5000)
    m = (x > 50000) & (x < 62000) & (rng.random(5000) < 0.8)
    x[m] = 50000 - rng.exponential(1500, m.sum())
    table = build_table(pd.DataFrame({"turnover": x.round(0), "z": rng.normal(size=5000)}))
    t = _best(_run(table, [j for j in plan(table, designs=["density"])
                           if j.running == "turnover"]), kind="jump")
    assert t.p_value < 1e-3
    assert table["turnover"].transform == "log10"  # skewed and positive
    assert 10**t.cutoff == pytest.approx(50000, abs=400)
    assert t.gap[0] <= np.log10(50001) and np.log10(50000) <= t.gap[1]
    assert t.cutoff_ci[0] <= t.gap[0] and t.gap[1] <= t.cutoff_ci[1]


def _months(rng, n=96):
    def drifting(rho):
        e = rng.normal(size=n)
        for i in range(1, n):
            e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * e[i]
        return e
    t = np.arange(n)
    return pd.DataFrame({"month": pd.date_range("2013-01-01", periods=n, freq="MS"),
                         "sales": 200 + 1.2 * t + 15 * drifting(0.5),
                         "rate": 50 + np.cumsum(rng.normal(size=n)),
                         "staff": 40 + 6 / (1 + np.exp(-(t - 50) / 12)) + drifting(0.4)})


def test_two_series_that_both_drift_rarely_look_related_by_a_jump():
    """Neighbouring months are not independent rows. Treated as such, 38% of such tables with
    250 months contain a "jump" of one series along another at p < .001; in blocks 14% do.
    (The checks in ``findings`` hold the calendar fixed and remove most of the rest.)"""
    alarms = 0
    for seed in range(30):
        table = build_table(_months(np.random.default_rng(seed), 250))
        jobs = plan(table, designs=["rd"], running=["sales", "rate", "staff"])  # on request only
        tests = _run(table, jobs, seed=seed, replicas=199)
        alarms += min(t.p_value for t in tests if t.kind == "jump") < 0.001
    assert alarms <= 6


def test_rows_with_scattered_dates_are_independent_and_a_monthly_series_is_not():
    rng = np.random.default_rng(0)
    table = build_table(_months(rng))
    assert table.series == "month"
    blocks = table.dependent("sales", "rate")
    assert np.unique(blocks).size == 8 and np.all(np.diff(blocks) >= 0)
    people = build_table(_people())
    assert people.series is None and people.dependent("score", "income") is None


def test_a_law_of_a_place_is_no_outcome_even_when_it_ends_again():
    """States replace one kind of seat belt law by another; people marry, which is an outcome."""
    df = _districts()
    i, t = df.district.str[1:].astype(int), df.year - 2000
    on = ((i % 3 > 0) & (t >= 3 + i % 4) & ~((i % 3 == 2) & (t >= 9 + i % 4))).astype(int)
    states = df.assign(belts=on)
    jobs = plan(build_table(states))
    assert not any("belts" in j.targets for j in jobs)
    people = states.rename(columns={"district": "person", "belts": "married"})
    jobs = plan(build_table(people))
    assert any("married" in j.targets for j in jobs)
    assert any("belts" in j.targets for j in plan(build_table(states), targets=["belts"]))


def test_a_code_that_covers_the_high_values_is_no_rule():
    """All schools of district 7 have the most free lunches. That is no reason for anything."""
    rng = np.random.default_rng(0)
    n = 1200
    lunch = rng.uniform(0, 100, n)
    df = pd.DataFrame({"lunch": lunch, "district_id": np.where(lunch >= 80, 7000, rng.integers(
        1, 6, n) * 1000), "score": rng.normal(size=n), "grant": (lunch >= 40) * 1})
    rel = relations(build_table(df))
    assert set(rel.rules) == {("lunch", "grant")}


@pytest.mark.parametrize("events", [2, 3, 5])
def test_a_rare_event_is_no_rule(events):
    """Sorted by income, three deaths come and go six times. That was read as a rule with six
    cutoffs, and every other column was tested at each of them, as at known cutoffs."""
    rng = np.random.default_rng(events)
    income, died = rng.lognormal(10.3, 0.5, 1500).round(2), np.zeros(1500, dtype=int)
    died[rng.choice(1500, events, replace=False)] = 1
    df = pd.DataFrame({"income": income, "died": died, "pay": rng.normal(30, 5, 1500)})
    assert relations(build_table(df)).rules == {}
    df["died"] = (income >= np.sort(income)[-events]).astype(int)  # a grant for the richest
    assert set(relations(build_table(df)).rules) == {("income", "died")}


def _leaderboard(seed: int, days: int = 40) -> pd.DataFrame:
    """Results of models. A new model comes out in several sizes on one day; that of Ash did so on
    three days, with six sizes each."""
    g = np.random.default_rng(seed)
    sizes = g.integers(1, 4, days)
    ours = g.choice(np.arange(4, days - 4), 3, replace=False)
    sizes[ours] = 6
    when = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.sort(g.choice(900, days, False)), "D")
    maker = np.array([f"maker {k}" for k in range(days)], dtype=object)
    maker[ours] = "Ash"
    n = int(sizes.sum())
    return pd.DataFrame({"release_date": np.repeat(when, sizes), "maker": np.repeat(maker, sizes),
                         "accuracy": g.normal(0.5, 0.1, n).round(3),
                         "speed": g.normal(30, 5, n).round(1)})


@pytest.mark.parametrize("seed", range(8))
def test_what_only_goes_along_with_time_is_no_rule(seed):
    """"Organization = Meta AI" switched at five release dates, since a model comes out with all of
    its sizes at once. Everything else was then tested at each of them, as at a known date."""
    assert relations(build_table(_leaderboard(seed))).rules == {}


def test_two_lockdowns_are_a_rule_of_the_calendar():
    """Four limits, with many rows on every step."""
    g = np.random.default_rng(0)
    day = np.sort(g.integers(0, 1400, 3000))
    closed = ((day >= 400) & (day < 480)) | ((day >= 700) & (day < 820))
    df = pd.DataFrame({"admitted": pd.Timestamp("2019-01-01") + pd.to_timedelta(day, "D"),
                       "lockdown": closed.astype(int), "stay": g.normal(5, 1, 3000).round(1)})
    rules = relations(build_table(df)).rules
    assert [len(rules[k]) for k in rules if k[1] == "lockdown"] == [4]


@pytest.mark.parametrize("rows, top, rule", [(60, 6, True), (60, 1, False), (30, 2, False),
                                             (1000, 2, True)])
def test_a_limit_that_any_order_of_the_rows_may_show_is_none(rows, top, rule):
    """The one person with the highest income is ill. One in sixty would be by luck."""
    g = np.random.default_rng(1)
    income = np.sort(g.lognormal(10, 0.6, rows)).round(0)
    df = pd.DataFrame({"income": income, "grant": (np.arange(rows) >= rows - top).astype(int),
                       "age": g.integers(20, 60, rows)})
    table = build_table(df, min_level_rows=1)
    assert (("income", "grant") in relations(table).rules) == rule


def test_nobody_counts_rows_along_a_rank():
    """"The number of rows jumps at Rank = 233": it says which ranks somebody wrote down."""
    g = np.random.default_rng(3)
    df = pd.DataFrame({"Rank": np.sort(g.choice(np.arange(1, 600), 300, replace=False)),
                       "score": g.normal(50, 9, 300).round(1)})
    assert {j.running for j in plan(build_table(df)) if j.design == "density"} == {"score"}


@pytest.mark.parametrize("bulk, pile", [(170, False), (60, True)])
def test_half_of_a_table_is_no_pile(bulk, pile):
    """Most answers are right about as often, and a rule begins there. That is where the table
    is."""
    g = np.random.default_rng(3)
    df = pd.DataFrame({"score": np.round(np.r_[g.normal(50, 1, bulk), g.uniform(20, 80, 130)], 1)})
    job = Job("density", "score", ("number of rows",), at=50.0, label="a grant")
    t = run_job(build_table(df), job, np.random.default_rng(0), replicas=99)[-1]
    assert t.kind == "pile" and t.clear == pile
    assert pile or "more than half of the rows" in t.reason


@pytest.mark.parametrize("pieces, rule", [
    ((0, 1), True), ((0, 1, 0), True), ((0, 1, 0, 1), False), ((0, 1, 0, 1, 0), False),
    ((0, 10, 20, 10, 0), True), ((0, 1, 0, 1, 0, 10), False)])
def test_a_rule_goes_up_and_down_again_at_most(pieces, rule):
    """Models that see more examples answer more questions right: sorted by accuracy they were
    shown 0, 1, 0, 1, 0 and 10 examples. That was read as a rule with five cutoffs, and whatever
    happened at one of them was "exactly where the number of examples switches"."""
    rng = np.random.default_rng(2)
    accuracy = np.sort(rng.uniform(20, 90, 240)).round(2)
    df = pd.DataFrame({"accuracy": accuracy, "pay": rng.normal(30, 5, 240),
                       "shots": np.repeat(pieces, np.diff(np.linspace(0, 240, len(pieces) + 1)
                                                          .astype(int)))})
    assert set(relations(build_table(df)).rules) == ({("accuracy", "shots")} if rule else set())


@pytest.mark.parametrize("first, last", [(2019, 2020), (2004, 2006)])
def test_a_law_of_a_few_years_is_a_rule_of_the_calendar(first, last):
    """In force in the last two of forty years, or in three years in the middle."""
    years = np.arange(1981, 2021)
    df = pd.DataFrame({"year": years, "law": ((years >= first) & (years <= last)).astype(int),
                       "deaths": np.random.default_rng(0).normal(300, 10, 40)})
    assert set(relations(build_table(df)).rules) == {("year", "law")}


@pytest.mark.parametrize("classes", ["decades", "fifths", "lower limits", "codes"])
def test_the_classes_of_a_variable_are_no_rule_of_it(classes):
    """Each border of an age group was tested as a known cutoff, for every other column."""
    rng = np.random.default_rng(1)
    age = rng.integers(18, 90, 2000)
    limits = {"decades": np.arange(20, 90, 10), "fifths": np.quantile(age, [0.2, 0.4, 0.6, 0.8]),
              }.get(classes, np.array([25, 40, 65]))
    group = np.digitize(age, limits)
    if classes in ("decades", "lower limits"):
        group = np.r_[age.min() if classes == "lower limits" else 10, limits][group]
    df = pd.DataFrame({"age": age, "band": group, "pay": rng.normal(30, 5, 2000),
                       "fare": np.select([age < 25, age < 40, age < 65], [40, 90, 100], 30)})
    rel = relations(build_table(df))
    assert {b for a, b in rel.rules if a == "age"} == {"fare"}
    assert ("age", "band") in rel.same and ("band", "age") not in rel.same


@pytest.mark.parametrize("paid, corners", [
    (lambda age: 100 * np.clip(age - 60, 0, None), [60]), (lambda age: np.minimum(age, 50), [50]),
    (lambda age: 50 * np.clip(age - 55, 0, 10), [55, 65])])
def test_the_same_sum_for_every_whole_year_is_an_amount_with_a_corner(paid, corners):
    """It rises in steps of one size, as the numbers of age groups do."""
    rng = np.random.default_rng(1)
    age = rng.integers(40, 81, 1500)
    df = pd.DataFrame({"age": age, "paid": paid(age), "health": rng.normal(50, 9, 1500)})
    rel = relations(build_table(df))
    assert rel.rules == {("age", "paid"): pytest.approx(corners)}
    assert ("age", "paid") in rel.schedules and ("age", "paid") not in rel.same


@pytest.mark.parametrize("names, slips", [
    ([1, 3, 4, 5, 6, 7, 30, 31, 32, 33, 34, 13, 14, 15, 16], 3), ([3, 1, 7, 2, 6, 4, 5], 0),
    ([3, 1, 7, 2, 6, 4, 5], 2), ([1, 2, 5, 6, 3, 4], 0), ([10, 20, 30, 40, 50, 60], 3)])
def test_the_number_of_the_group_of_a_code_is_a_name(names, slips):
    """Detailed codes of occupations lie in groups, whose numbers go up and down along the codes:
    "a jump in Q26 at Q261 = 280,000". Three typing errors among thousands do not change that."""
    rng = np.random.default_rng(1)
    edges = np.sort(rng.choice(np.arange(112, 453), len(names) - 1, replace=False)) * 1000
    code = rng.choice(rng.choice(np.arange(111010, 454020), 300, replace=False), 4000)
    group = np.array(names)[np.digitize(code, edges)]
    group[rng.choice(4000, slips, replace=False)] = names[0]
    df = pd.DataFrame({"Q261": code, "Q26": group, "pay": rng.normal(30, 5, 4000)})
    table = build_table(df)
    rel = relations(table)
    assert ("Q261", "Q26") in rel.same and not rel.rules
    assert not {(j.running, t) for j in plan(table) for t in j.targets} & {
        ("Q261", "Q26"), ("Q26", "Q261")}


def _visits(rows, people=1200, seed=0):
    """People with two traits of their own, one of which decides who gets a grant, and ``rows``
    incomes for each of them."""
    rng = np.random.default_rng([seed, rows])
    poverty, score, other = rng.normal(size=(3, people))
    grant = 3.2 * ((score >= 0.2) - 0.5) + 0.9 * other + 0.6 * rng.normal(size=people) > 0
    df = pd.DataFrame({
        "person": [f"p{i}" for i in rng.permutation(people)], "poverty": poverty, "score": score,
        "grant": grant.astype(int), "income": 0.5 * score + grant + other})
    df = df.loc[np.repeat(np.arange(people), rows)].reset_index(drop=True)
    df["income"] += rng.normal(size=len(df))
    return df


@pytest.mark.parametrize("rows", [1, 5, 12])
def test_two_traits_of_a_person_are_no_copies_of_each_other(rows):
    """With five rows for each person every score goes with one poverty, as every age goes with
    one age group. But a group holds several ages, and a copy in other units keeps the order."""
    df = _visits(rows)
    df["score in points"] = 100 * df["score"]
    df["class of poverty"] = np.floor(3 * df["poverty"])
    table = build_table(df)
    same = relations(table).same
    assert ("poverty", "score") not in same and ("score", "poverty") not in same
    assert table.skipped["score in points"] == "a rescaled copy of score"
    assert ("poverty", "class of poverty") in same


def test_a_price_that_two_people_looked_up_stays_one_price():
    """Of twenty chips six cost 2,900 in one column and 2,704 in the other."""
    rng = np.random.default_rng(0)
    price = np.round(np.geomspace(2_000, 40_000, 20), -2)
    again = np.where(np.arange(20) % 3 == 1, np.round(0.93 * price), price)
    chip = np.repeat(np.arange(20), 8)
    df = pd.DataFrame({"chip": [f"c{i}" for i in chip], "price": price[chip],
                       "price (linked)": again[chip], "sold": rng.normal(size=160)})
    assert {("price", "price (linked)"), ("price (linked)", "price")} <= relations(
        build_table(df)).same


def test_a_cutoff_is_found_with_five_rows_for_each_person():
    found = sweep(_visits(5), rng=np.random.default_rng(0), replicas=99, name="visits").findings
    at = {(f.test.running, round(f.test.cutoff, 1)) for f in found if f.grade != "weak"}
    assert at == {("score", 0.2)}


@pytest.mark.parametrize("amounts, slips", [
    ([0, 90, 150, 320, 400, 610, 1000], 0), ([0, 20, 60, 90, 45, 10], 0), ([5, 9, 7, 2], 0),
    ([1, 2, 1, 3, 2, 3, 1], 0), ([3, 1, 7, 2, 6, 4, 5], 40)])
def test_an_amount_that_goes_by_another_one_is_no_list_of_names(amounts, slips):
    """A benefit rises with the number of children, and may be taken back from some income on."""
    rng = np.random.default_rng(1)
    income = rng.integers(1000, 90000, 4000)
    got = np.array(amounts)[np.digitize(income, np.linspace(1000, 90000, len(amounts) + 1)[1:-1])]
    got[rng.choice(4000, slips, replace=False)] = amounts[0]
    rel = relations(build_table(pd.DataFrame({"income": income, "benefit": got})))
    assert ("income", "benefit") not in rel.same
    assert bool(rel.rules) == (len(amounts) < 7 or sorted(amounts) == amounts)


@pytest.mark.parametrize("every", ["D", "MS"])
def test_a_row_counts_for_the_month_of_its_date(every):
    """1 September is 0.6658 of a year and not two thirds of it: it must not count for August."""
    days = pd.Series(pd.date_range("2003-01-01", "2008-12-31", freq=every))
    x = dates_to_decimal_years(days)
    edges = count_grid(x, True)
    month = np.searchsorted(edges, x, side="right") - 1
    number = (12 * days.dt.year + days.dt.month).to_numpy()
    np.testing.assert_array_equal(month, number - number[0])
    v = Variable("date", "date", "time", x, "date")
    assert v.show(edges[32]) == "Sep 2005" and v.show(edges[25]) == "Feb 2005"
    assert step_name(edges[1] - edges[0], v) == "month" == step_name(edges[2] - edges[1], v)


@pytest.mark.parametrize("digits", [2, 3, 9])
def test_months_written_as_a_part_of_the_year_count_for_themselves(digits):
    x = np.round(2003 + np.arange(72) / 12, digits)  # 2005.083 is February
    month = np.searchsorted(count_grid(x, True), x, side="right") - 1
    np.testing.assert_array_equal(month, np.arange(72))


def test_a_date_with_the_time_of_day_counts_for_its_month():
    seconds = np.random.default_rng(0).integers(0, 6 * 365 * 86400, 4000)
    when = pd.Series(pd.Timestamp("2003-01-01") + pd.to_timedelta(seconds, unit="s"))
    x = dates_to_decimal_years(when) + (when.dt.hour / 24 / 365.25).to_numpy()
    month = np.searchsorted(count_grid(x, True), x, side="right") - 1
    number = (12 * when.dt.year + when.dt.month).to_numpy()
    np.testing.assert_array_equal(month, number - number.min())


def test_a_named_month_is_counted_as_it_is():
    """No other month moves when one is named, and a stretch of days gets steps of its own."""
    x = dates_to_decimal_years(pd.Series(pd.date_range("2003-01-01", "2008-12-31", freq="D")))
    whole = count_edges(x, True)
    for first, end in (("2005-09-01", "2005-10-01"), ("2005-03-01", "2006-02-01")):
        a, b = dates_to_decimal_years(pd.Series(pd.to_datetime([first, end])))
        np.testing.assert_array_equal(count_edges(x, True, a), whole)
        np.testing.assert_array_equal(count_edges(x, True, a, b), whole)
    a, b = dates_to_decimal_years(pd.Series(pd.to_datetime(["2005-09-12", "2005-10-23"])))
    edges = count_edges(x, True, a, b)
    assert np.isclose(edges, a).any() and np.isclose(edges, b).any()
    assert np.allclose(np.diff(edges), edges[1] - edges[0])


def test_a_short_month_is_no_month_with_fewer_rows():
    """As many rows on every day: no month stands out, although some have three days less."""
    x = np.repeat(dates_to_decimal_years(pd.Series(pd.date_range("2003-01-01", "2006-12-31"))), 40)
    z = counts(x, count_grid(x, True)[:-1])
    assert np.ptp(z) < 0.2 and count_of(z).mean() == pytest.approx(40 * 365.25 / 12, rel=0.002)


def test_quarters_and_half_years_begin_on_their_first_day():
    for years, months in ((25, 3), (50, 6), (100, 12)):
        days = pd.Series(pd.date_range("1900-01-01", periods=int(365.25 * years), freq="D"))
        x = dates_to_decimal_years(days)
        step = np.searchsorted(count_grid(x, True), x, side="right") - 1
        number = (12 * (days.dt.year - 1900) + days.dt.month - 1).to_numpy() // months
        np.testing.assert_array_equal(step, number)


def test_towns_are_no_pile_at_a_longitude():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"latitude": rng.normal(40, 8, 400), "price": rng.lognormal(3, 1, 400),
                       "longitude": np.r_[rng.uniform(-120, 140, 200), np.full(200, 102.0)]})
    table = build_table(df)
    assert {j.running for j in plan(table, designs=None) if j.design == "density"} == {"price"}
    assert {j.running for j in plan(table, designs=["density"])} >= {"latitude", "longitude"}
