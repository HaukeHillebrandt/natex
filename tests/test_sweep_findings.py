"""From a test result to a checked, graded, readable finding."""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import ROWS, Job, count_tests, plan, run_job
from natex.sweep.findings import (
    Check,
    Effect,
    _change,
    _over,
    _slope,
    cut_words,
    examine,
    grade_of,
    round_number_in,
    who,
)
from natex.sweep.runner import sweep
from natex.words import format_number, value_text


def _find(df, *, design, target, running=None, group=None, kind="jump", seed=0, **kw):
    table = build_table(df, **kw)
    jobs = [j for j in plan(table, designs=[design], running=running and [running])
            if target in j.targets and running in (None, j.running) and group in (None, j.group)]
    rng = np.random.default_rng(seed)
    tests = [t for j in jobs for t in run_job(table, j, rng, replicas=199)
             if t.target == target and t.kind == kind]
    best = min(tests, key=lambda t: t.p_value)
    return table, best, examine(table, best, rng)


def _grants(n=1500, seed=0, tau=8.0):
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n)
    return pd.DataFrame({
        "score": score,
        "income": 20 + 0.1 * score + tau * (score >= 60) + rng.normal(0, 4, n),
        "school": rng.choice(["a", "b", "c"], n),
        "age": rng.uniform(20, 60, n),
    })


def test_a_clean_discontinuity_is_graded_strong_and_described_in_plain_words():
    table, t, f = _find(_grants(), design="rd", target="income", running="score")
    assert f.grade == "strong"
    assert {c.name for c in f.checks} == {
        "sharp", "window", "placebo cutoffs", "held-out halves", "sorting", "no single group",
        "other variables", "clear size", "at the cutoff itself",
    }
    assert all(c.passed in (True, None) for c in f.checks) and all(c.detail for c in f.checks)
    assert f.effect.ci[0] <= 8.0 <= f.effect.ci[1]
    assert f.headline == "A jump in income at score = 60"
    assert "just below" in f.sentence and "just above" in f.sentence
    assert f.assumption.startswith("This is causal if")


def test_people_born_before_and_after_a_day_are_compared_with_each_other():
    """"A drop in health in Jun 1955; there is no comparison group" said that something
    happened in 1955. The health was measured in 2018, and the day of birth divides people."""
    rng = np.random.default_rng(0)
    born = rng.uniform(0, 55, 1500)
    df = pd.DataFrame({
        "date_of_birth": (pd.Timestamp("1935-01-01") + pd.to_timedelta(born * 365.25, "D")),
        "health": 90 - 0.3 * born - 8 * (born >= 20.5) + rng.normal(0, 6, 1500)})
    _, _, f = _find(df, design="its", target="health", running="date_of_birth")
    assert f.headline.startswith("A drop in health at date_of_birth = ")
    assert "just below" in f.sentence and "would otherwise be alike" in f.assumption
    assert f.grade == "strong" and "sorting" in {c.name for c in f.checks}
    _, _, f = _find(df.rename(columns={"date_of_birth": "date"}), design="its", target="health",
                    running="date")
    assert " in " in f.headline and "no comparison group" in f.assumption and f.grade != "strong"


def test_a_school_law_of_one_region_is_told_by_year_of_birth():
    """The children born from 1958 on stayed longer at school. Nothing happened in 1958."""
    rng, n = np.random.default_rng(1), 6000  # 28 a year in B, so that the year itself is clear
    born, region = rng.integers(1940, 1976, n), rng.choice(list("ABCDEF"), n)
    df = pd.DataFrame({
        "birth_year": born, "region": region,
        "schooling": 9 + 0.05 * (born - 1940) + 1.5 * ((region == "B") & (born >= 1958))
        + rng.normal(0, 1.5, n)})
    _, _, f = _find(df, design="did", target="schooling", running="birth_year",
                    group="region = B")
    assert f.headline == ("A jump in schooling for region = B at birth_year = 1958, but not for "
                          "the others")
    assert f.sentence.startswith("From birth_year = 1958 on, the average of schooling")


def test_an_effect_that_lives_in_one_group_is_not_strong():
    df = _grants(tau=0.0)
    df["income"] += 24.0 * ((df.score >= 60) & (df.school == "a"))
    _, _, f = _find(df, design="rd", target="income", running="score")
    check = {c.name: c for c in f.checks}["no single group"]
    assert check.passed is False and "school = a" in check.detail and f.grade != "strong"


def test_sorting_at_the_cutoff_is_reported():
    df = _grants(n=4000)
    rng = np.random.default_rng(1)
    move = (df.score > 50) & (df.score < 60) & (rng.random(4000) < 0.7)
    df.loc[move, "score"] = rng.uniform(60, 65, move.sum())
    _, _, f = _find(df, design="rd", target="income", running="score")
    assert {c.name: c.passed for c in f.checks}["sorting"] is False


def test_time_series_breaks_are_never_strong_without_a_comparison():
    rng = np.random.default_rng(2)
    when = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 3650, 2500), "D")
    years = (when - pd.Timestamp("2012-01-01")).days / 365.25
    df = pd.DataFrame({"date": when, "price": 10.0 ** (1 + 0.1 * years + 0.7 * (years >= 6)
                                                       + rng.normal(0, 0.5, 2500))})
    _, t, f = _find(df, design="its", target="price")
    assert t.p_value < 0.001 and f.grade == "moderate"
    assert "2018" in f.headline or "2017" in f.headline
    assert "times" in f.sentence or "%" in f.sentence  # a log-scale outcome reads as a ratio
    assert "comparison" in f.assumption


def _bends(curve, noise, *, timed, seeds=10):
    """Grade and checks of the best bend in ``seeds`` tables that follow ``curve``."""
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        u = np.arange(120) / 120 if timed else rng.uniform(0, 1, 1000)
        df = pd.DataFrame({"y": curve(u) + rng.normal(0, noise, u.size)})
        if timed:
            df["date"] = pd.date_range("2010-01-01", periods=u.size, freq="MS")
        else:
            df["score"] = 100 * u
        yield _find(df, design="its" if timed else "rd", target="y", kind="kink",
                    running=None if timed else "score", seed=seed)[2]


@pytest.mark.parametrize("curve, noise", [
    (lambda u: np.exp(-(u - 0.5) ** 2 / 0.01), 0.2),
    (lambda u: np.exp(-(np.log(u + 1e-3) + 1.6) ** 2 / 0.5), 0.25),  # up fast, down slowly
], ids=["hump", "skewed hump"])
def test_the_top_of_a_hump_is_no_bend(curve, noise):
    """Two straight lines and a bend imitate it, and the date of the top is where they meet."""
    found = list(_bends(curve, noise, timed=True))
    assert sum(f.grade != "weak" for f in found) <= 1
    why = [c for f in found for c in f.checks if c.name == "placebo dates"]
    assert sum("as it does around the turn of a smooth curve" in c.detail for c in why) >= 5


def test_a_trend_that_changes_at_one_point_is_a_bend():
    """No other point comes near it. Until this was the question, a steep curve was, and three
    in four of these bends were taken for one."""
    found = list(_bends(lambda u: u + 30 * np.clip(u - 0.6, 0, None), 1.0, timed=False))
    assert sum(f.grade != "weak" for f in found) >= 9
    assert {c.name for c in found[0].checks} >= {"placebo cutoffs", "window", "held-out halves"}
    assert "at 95% of" in found[0].checks[0].detail


@pytest.mark.parametrize("timed, curve, noise", [
    (False, lambda u: 2 * u + 6 * np.clip(u - 0.5, 0, None), 1.0),
    (True, lambda u: 6 * u - 5 * np.clip(u - 0.5, 0, None), 0.3),
], ids=["steeper", "slower"])
def test_a_bend_that_keeps_its_direction_need_not_be_glaring(timed, curve, noise):
    """Every smooth hump is sharpest at its top, but few curves that only rise have one such
    point. As long as all of them had to be three times as sharp there as elsewhere, 8 in 10 of
    these bends stayed open."""
    found = list(_bends(curve, noise, timed=timed))
    assert sum(f.checks[0].passed is True for f in found) >= 5


@pytest.mark.parametrize("halves", [False, True])
def test_outcomes_that_share_a_hump_do_not_bend_at_its_top(halves):
    """A trend that turns round needs more than one that only gets steeper. As long as it did not,
    one of three outcomes with a common age profile passed for a bend in 5 of these 15 tables.
    A column that says who is in the upper half switches at the top, but it is no policy."""
    passed = 0
    for seed in range(15):
        rng = np.random.default_rng(seed)
        age = rng.uniform(0, 100, 1000)
        hump = 2 * np.exp(-((age - 50) / 25) ** 2 / 2)
        df = pd.DataFrame({"age_index": age} | {
            name: hump + rng.normal(size=1000) for name in ("wage", "hours", "savings")})
        if halves:
            df["upper_half"] = (age >= 50).astype(int)
        found = sweep(df, designs=("rd",), rng=rng, workers=1).findings
        passed += any(f.test.kind == "kink" and f.grade != "weak" for f in found)
    assert passed <= 1


def test_only_a_rule_at_that_point_makes_it_easier_for_a_turn_to_count():
    """Another outcome that bends there is none: the humps of two outcomes often share a top."""
    asked = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, 1000)
        df = pd.DataFrame({"x": x, "y": 0.05 * np.abs(x - 60) + rng.normal(0, 1.5, 1000),
                           "other": rng.normal(size=1000)})
        t, test, _ = _find(df, design="rd", target="y", kind="kink", running="x", seed=seed)
        asked.append([examine(t, replace(test, label=label), np.random.default_rng(0), rule=rule)
                      .checks[0].passed for label, rule in ((None, False), ("other", False),
                                                            (None, True))])
    alone, beside, ruled = map(sum, zip(*asked))
    assert alone == beside < ruled


def test_the_size_of_a_bend_in_a_curve():
    """Straight lines take the curve for a part of the bend: their interval contained the true
    size in 3 of these 10 tables."""
    found = list(_bends(lambda u: 6 * u**2 + 8 * np.clip(u - 0.6, 0, None), 0.3, timed=False))
    sizes = [f.effect for f in found]
    assert sum(e.ci[0] <= 0.08 <= e.ci[1] for e in sizes) >= 9
    assert all(e.ci[0] <= e.estimate <= e.ci[1] for e in sizes)
    assert np.mean([e.estimate for e in sizes]) == pytest.approx(0.08, rel=0.15)


@pytest.mark.parametrize("countries, grade", [("ABCDEF", "moderate"), ("ABCDEFGHIJ", "strong")])
def test_group_divergence_reports_parallel_trends_and_placebo_groups(countries, grade):
    """One of six countries has the largest change of them all whatever happens: nobody can say
    then how common such a change is."""
    rng = np.random.default_rng(3)
    n = 700 * len(countries)
    t = rng.uniform(2010, 2020, n)
    g = rng.choice(list(countries), n)
    y = 5 + 0.4 * (t - 2010) + 2 * (t >= 2014) + 2.5 * ((g == "A") & (t >= 2016))
    df = pd.DataFrame({"date": pd.to_datetime("2010-01-01")
                       + pd.to_timedelta((t - 2010) * 365.25, "D"),
                       "country": g, "yield": y + rng.normal(size=n)})
    _, test, f = _find(df, design="did", target="yield", group="country = A")
    assert abs(test.cutoff - 2016) < 0.4
    names = {c.name: c for c in f.checks}
    placebo = names["placebo groups"]
    assert names["parallel before"].passed and placebo.passed is (
        True if grade == "strong" else None
    )
    assert f"larger than at all of {len(countries) - 1} other groups" in placebo.detail
    assert f.grade == grade and "country = A" in f.headline
    assert f.effect.estimate == pytest.approx(f.effect.right - f.effect.left)
    assert f.effect.ci[0] <= 2.5 <= f.effect.ci[1]


def test_two_columns_of_one_series_never_make_a_strong_finding():
    """Months above and below a value of another series are not two comparable groups."""
    rng = np.random.default_rng(2)
    level = 50 + 20 * np.sin(np.arange(240) / 9) + rng.normal(0, 3, 240)
    df = pd.DataFrame({"month": pd.date_range("2000-01-01", periods=240, freq="MS"),
                       "level": level, "other": 10 + 6 * (level >= 55) + rng.normal(0, 1, 240)})
    _, test, f = _find(df, design="rd", target="other", running="level")
    assert test.p_value < 0.001 and abs(test.cutoff - 55) < 1
    assert not any(c.passed is False for c in f.checks) and f.grade == "moderate"


def _two_kinds(gap, jump=6.0, n=2400, seed=0):
    """Two kinds of things over ten years; ``gap(t)`` is what B has more than A anyway."""
    rng = np.random.default_rng(seed)
    t, b = rng.uniform(0, 10, n), rng.random(n) < 0.5
    return pd.DataFrame({
        "day": pd.Timestamp("2010-01-01") + pd.to_timedelta(t * 365.25, "D"),
        "kind": np.where(b, "B", "A"),
        "price": 50 + 0.5 * t + b * (gap(t) + jump * (t >= 6)) + rng.normal(0, 3, n)})


def test_a_steady_drift_of_the_gap_is_taken_out_but_is_not_a_parallel_path():
    _, test, f = _find(_two_kinds(lambda t: 1.0 * t), design="did", target="price",
                       group="kind = B")
    before = {c.name: c for c in f.checks}["parallel before"]
    assert before.passed and "steadily" in before.detail
    assert f.effect.ci[0] < 6 < f.effect.ci[1]
    assert f.grade == "moderate"  # the others do not show what would have happened
    assert "same pace" in f.assumption


def test_a_gap_that_changed_course_before_counts_against_the_finding():
    _, test, f = _find(_two_kinds(lambda t: 8 * np.clip(3 - t, 0, None)), design="did",
                       target="price", group="kind = B")
    before = {c.name: c for c in f.checks}["parallel before"]
    assert before.passed is False and "before" in before.detail


def test_policy_panels_and_row_counts_are_described_too():
    rng = np.random.default_rng(4)
    rows = [(f"d{i}", 2000 + t, int(i < 6 and t >= 9),
             i % 7 + 0.3 * t + 4 * (i < 6 and t >= 9) + rng.normal())
            for i in range(24) for t in range(16)]
    df = pd.DataFrame(rows, columns=["district", "year", "ban", "accidents"])
    _, _, f = _find(df, design="policy", target="accidents", group="ban")
    assert f.grade == "strong" and "ban" in f.headline and "6 of 24" in f.sentence

    x = rng.uniform(0, 100, 4000)
    move = (x > 50) & (x < 60) & (rng.random(4000) < 0.6)
    x[move] = rng.uniform(45, 50, move.sum())
    _, _, f = _find(pd.DataFrame({"turnover": x, "z": rng.normal(size=4000)}), design="density",
                    target="number of rows", running="turnover")
    assert "turnover" in f.headline and "rows" in f.sentence


@pytest.mark.parametrize("below, inside", [(0.03, False), (0.15, True)])
@pytest.mark.parametrize("mirrored", [False, True])
def test_where_a_list_begins_says_who_is_listed(below, inside, mirrored):
    """Machines are listed from 1% of the fastest one on, and a few slower ones were kept."""
    rng = np.random.default_rng(0)
    speed = np.where(rng.random(900) < below, rng.uniform(0, 100, 900), rng.uniform(100, 300, 900))
    speed = 400 - speed if mirrored else speed
    r = sweep(pd.DataFrame({"speed": speed}), rng=rng, designs=["density"], replicas=199)
    f = next(f for f in r.findings if f.test.kind == "jump")
    c = {c.name: c for c in f.checks}["inside the table"]
    assert c.passed is inside and f.grade == ("moderate" if inside else "weak")
    assert ("above" if mirrored else "below") in c.detail
    assert ("the list may end "
            "here" if mirrored else "the list may begin here") in c.detail or inside


def test_a_cutoff_next_to_the_last_row_has_no_size_and_no_warning():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 300))
    table, t, _ = _find(pd.DataFrame({"x": x, "y": (x >= 5) + rng.normal(0, 0.3, 300),
                                      "z": rng.normal(size=300)}),
                        design="rd", target="y", running="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = examine(table, replace(t, cutoff=float(x[-3])), rng)
    assert np.isnan(f.effect.estimate) and np.isnan(f.effect.bandwidth)


def test_where_units_are_counted_their_share_says_who_is_listed():
    """One firm in ten is small, and the small ones report in two of the twelve years only."""
    rng, rows = np.random.default_rng(0), []
    for k in range(400):
        small, years = k < 40, np.arange(2000, 2012)
        size = rng.uniform(1, 49) if small else 50 + 100 * rng.beta(1, 2)
        for year in rng.choice(years, 2, replace=False) if small else years:
            now = size + rng.normal(0, 0.3)
            rows.append((f"firm {k}", year, round(now if small else max(now, 50.01), 1)))
    df = pd.DataFrame(rows, columns=["firm", "year", "employees"])
    r = sweep(df, rng=rng, designs=["density"], replicas=199)
    f = next(f for f in r.findings if f.test.kind == "jump")
    assert f.headline.startswith("The number of units (firm) jumps")
    c = {c.name: c for c in f.checks}["inside the table"]
    assert c.passed and "10% of all units" in c.detail
    assert "of 4,400 rows are left out" in f.sentence


def test_binary_outcomes_are_reported_in_percentage_points():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 10, 3000)
    df = pd.DataFrame({"dose": x, "cured": np.where(rng.random(3000) < 0.2 + 0.4 * (x >= 5),
                                                    "Yes", "No")})
    _, _, f = _find(df, design="rd", target="cured", running="dose")
    assert "percentage points" in f.sentence and (
        f.headline == "A jump in the share of rows with cured at dose = 5")


def test_the_label_of_a_cutoff_is_where_the_line_is_drawn():
    rng = np.random.default_rng(0)
    x = rng.lognormal(10, 0.6, 4000)
    m = (x > 50000) & (x < 62000) & (rng.random(x.size) < 0.75)
    x[m] = 50000 - rng.exponential(1500, m.sum())
    table, t, f = _find(pd.DataFrame({"turnover": x, "z": rng.normal(size=x.size)}),
                        design="density", target="number of rows", running="turnover")
    shown = float(cut_words(table["turnover"], t).replace(",", ""))
    assert shown == 50000
    assert "drops" in f.headline


def test_the_first_value_above_a_gap_is_the_threshold_of_whole_numbers():
    """School years: everything changes between 11 and 12, so the rule says 12, not 11."""
    rng = np.random.default_rng(4)
    educ = rng.integers(4, 18, 3000).astype(float)
    df = pd.DataFrame({"educ": educ, "wage": 5 + 0.2 * educ + 3 * (educ >= 12)
                       + rng.normal(0, 2, 3000)})
    _, t, f = _find(df, design="rd", target="wage", running="educ")
    assert t.gap == (11, 12) and f.headline == "A jump in wage at educ = 12"


def test_rows_that_pile_up_at_one_value_name_that_value():
    """An acre has 43,560 square feet; nobody would look for a rule at 43,000."""
    rng = np.random.default_rng(5)
    land = np.r_[rng.uniform(2000, 90000, 500), np.full(60, 43560.0),
                 rng.uniform(43560, 60000, 150)].round()
    df = pd.DataFrame({"land": land, "noise": rng.normal(size=land.size)})
    _, _, f = _find(df, design="density", target="number of rows", running="land")
    assert f.headline == "The number of rows jumps at land = 43,560"


def test_a_pile_is_told_in_rows_and_compared_with_other_places():
    rng = np.random.default_rng(0)
    pay = rng.lognormal(np.log(38_000), 0.45, 3000)
    go = (pay > 40_000) & (pay < 44_800) & (rng.random(3000) < 0.5)
    for where, to in (("just below", 40_000 - rng.exponential(480, go.sum())), ("at", 40_000)):
        pay[go] = to
        df = pd.DataFrame({"pay": pay.round(0), "z": rng.normal(size=3000)})
        table, t, f = _find(df, design="density", target="number of rows", running="pay",
                            kind="pile", rows="workers")
        assert f.headline == f"Workers pile up {where} pay = 40,000"
        assert "where a smooth curve through the rest predicts" in f.sentence
        assert f.effect.ci[0] > 0 and f.effect.right - f.effect.left == pytest.approx(
            f.effect.estimate)
        assert {c.name: c.passed for c in f.checks}["placebo places"] is True


def test_one_maker_who_lists_a_machine_in_many_sizes_is_no_pile():
    """Of 143 chillers 34 were hardly wider than 2.2 m, but 24 of these rows were two machines in
    many sizes. If many makers build one of that width it is a pile, whoever they are."""
    rng = np.random.default_rng(0)
    width = np.r_[rng.lognormal(np.log(2.4), 0.3, 400).round(2), np.full(40, 2.0)]
    usual = rng.integers(0, 80, 400)
    for more, passed in ((np.full(40, 7), False), (np.arange(40), True), (None, None)):
        maker = rng.integers(0, 4, 440) if more is None else np.r_[usual, more]
        df = pd.DataFrame({"width": width, "maker": [f"Maker {i}" for i in maker],
                           "power": rng.normal(size=440)})
        out = sweep(df, rng=np.random.default_rng(0), replicas=199, designs=["density"])
        f = next(f for f in out.findings if f.test.kind == "pile")
        votes = [c.passed for c in f.checks if c.name == "no single group"]
        assert votes == ([] if passed is None else [passed])  # of 110 rows each nobody asks
        assert f.headline == "Rows pile up at width = 2"


def test_rows_can_be_called_by_their_name():
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 10, 3000)
    df = pd.DataFrame({"dose": x, "cured": np.where(rng.random(3000) < 0.2 + 0.4 * (x >= 5),
                                                    "Yes", "No")})
    _, _, f = _find(df, design="rd", target="cured", running="dose", rows="patients")
    assert f.headline == "A jump in the share of patients with cured at dose = 5"


def test_a_column_that_follows_the_rule_exactly_does_not_break_the_checks():
    x = np.random.default_rng(0).uniform(0, 100, 800)
    df = pd.DataFrame({"score": x, "pay": 5.0 * (x >= 60) + 0.1 * (x % 1 > 0.5), "age": x[::-1]})
    _, _, f = _find(df, design="rd", target="pay", running="score")
    assert f.effect.estimate == pytest.approx(5.0, abs=0.05)
    assert np.isnan(_over(1.0, 0.0)) and np.isnan(_over(float("nan"), 1.0))


def test_strong_needs_a_replication_and_every_needed_answer():
    fine = [Check(k, True, "") for k in ("sharp", "window", "clear size", "sorting")]
    assert grade_of(fine, comparison=True) == "moderate"  # nothing repeated the result
    fine.append(Check("held-out halves", True, ""))
    assert grade_of(fine, comparison=True) == "strong"
    assert grade_of(fine, comparison=False) == "moderate"
    unknown = Check("known rule", None, "", needed=True)
    assert grade_of([*fine, unknown], comparison=True) == "moderate"  # an open question, no fault
    lucky = Check("clear after the search", None, "", needed=True)  # one of many questions
    assert grade_of([*fine, lucky], comparison=True) == "moderate"
    assert grade_of([*fine, Check("sharp", False, ""), lucky], comparison=True) == "weak"
    # at a value that nothing explains no check may fail: it may be a steep curve, or a place
    # where two kinds of rows meet
    known = Check("known rule", True, "", needed=True)
    for name in ("sharp", "window", "other columns", "sorting"):
        assert grade_of([*fine, Check(name, False, ""), unknown], comparison=True) == "weak"
        assert grade_of([*fine, Check(name, False, ""), known], comparison=True) == "moderate"


def test_an_outcome_that_follows_from_the_rule_by_definition_says_so():
    """People of 65 and older in a household, against the age of the person who answered."""
    rng = np.random.default_rng(0)
    age = rng.integers(25, 90, 2500).astype(float)
    df = pd.DataFrame({"age": age, "seniors": (age >= 65) + (rng.random(2500) < 0.2) * 1.0
                       + (rng.random(2500) < 0.1), "income": rng.normal(50, 9, 2500)})
    _, t, f = _find(df, design="rd", target="seniors", running="age")
    check = {c.name: c for c in f.checks}["not by definition"]
    assert t.cutoff == 65 and check.passed is False and f.grade != "strong"
    assert "no row just above that point has less than 1" in check.detail
    _, _, f = _find(_grants(), design="rd", target="income", running="score")
    assert "not by definition" not in {c.name for c in f.checks}


def test_an_interval_that_includes_no_change_is_no_clear_change_in_the_sentence():
    from natex.sweep.findings import Effect, _change
    from natex.sweep.columns import Variable
    v = Variable("y", "y", "numeric", np.zeros(1), "identity")
    assert _change(v, Effect(3.0, 1, (1.0, 5.0), 1, 4))[1] == "1 to 5"
    assert _change(v, Effect(3.0, 2, (-1.0, 7.0), 1, 4))[1].endswith("7, so maybe no change")


def test_slopes_and_shares_of_a_value_are_written_so_that_they_can_be_read():
    worth = Variable("worth", "worth", "numeric", np.linspace(-50, 850, 200))
    year = Variable("year", "year", "time", np.arange(200.0))
    margin = Variable("margin", "margin", "numeric", np.linspace(-0.4, 0.4, 200))
    sales = Variable("sales", "sales", "numeric", np.ones(200), "log10")
    owns = Variable("owns", "owns", "binary", np.ones(200), "flag")
    assert _slope(owns, worth, 0.0004) == "+4.0 points per 100 units of worth"
    assert _slope(sales, year, np.log10(1.034)) == "+3.4% per year"
    assert _slope(sales, year, np.log10(2.5)) == "2.5x per year"
    assert _slope(sales, worth, np.log10(0.9) / 100) == "−10% per 100 units of worth"
    assert _slope(worth, margin, 40.0) == "+4 per 0.1 of margin"
    assert _slope(worth, worth, 0.5, window=30.0) == "+5 per 10 units of worth"

    def told(low, mid, high):
        return _change(sales, Effect(np.log10(mid), 0.1, (np.log10(low), np.log10(high)), 0, 0))
    assert told(1.112, 1.18, 1.25) == ("18% higher", "+11% to +25%")
    assert told(0.9, 1.034, 1.2) == ("3.4% higher", "−10% to +20%, so maybe no change")
    assert told(1.8, 2.3, 3.0) == ("2.3 times as high", "1.8x to 3x")


def test_what_other_groups_do_as_well_is_not_special_to_one():
    """A finding about one state must beat the other states, not only the noise of its own."""
    rng = np.random.default_rng(4)
    walk = np.cumsum(rng.normal(0, 1.0, (12, 30)), axis=1)  # every state wanders
    df = pd.DataFrame({"state": np.repeat([f"S{i:02d}" for i in range(12)], 30),
                       "year": np.tile(np.arange(1980, 2010), 12), "rate": walk.ravel()})
    table = build_table(df)
    grades = {}
    for g in [v.key for v in table.variables if v.source == "state"][:6]:
        job = Job("did", "year", ("rate",), g, at=1995.0)
        test = next(t for t in run_job(table, job, rng, replicas=99) if t.kind == "jump")
        found = examine(table, test, np.random.default_rng(0))
        placebo = next(c for c in found.checks if c.name == "placebo groups")
        assert placebo.decisive
        grades[placebo.passed] = grades.get(placebo.passed, []) + [found.grade]
    assert set(grades[False]) == {"weak"}


def test_round_numbers_inside_the_interval_are_preferred():
    assert round_number_in(59.7, 60.4) == 60
    assert round_number_in(9.6e24, 1.3e25) == 1e25
    assert round_number_in(0.0123, 0.0124) == pytest.approx(0.0123)
    assert round_number_in(-3.2, 4.0) == 0


def test_a_value_with_few_digits_is_written_in_full():
    values = [2.345, 0.4375, -59.98, 41313.25, 1234567.0, 0.7583412, 1e-6]
    assert [value_text(x) for x in values] == [
        "2.345", "0.4375", "\u221259.98", "41,313.25", "1,234,567", "0.76", "1e-6"]


def test_numbers_and_sentences_are_typeset():
    assert format_number(-3.214) == "\u22123.2"
    assert format_number(-12000) == "\u221212,000"
    df = pd.DataFrame({"district": np.repeat([f"d{i}" for i in range(24)], 12),
                       "year": np.tile(np.arange(2000, 2012), 24)})
    treated = df["district"].isin([f"d{i}" for i in range(8)])
    df["indoor ban"] = (treated & (df["year"] >= 2006)).astype(int)
    df["cases"] = -3.0 * df["indoor ban"] + np.random.default_rng(0).normal(0, 1, len(df))
    res = sweep(df, rng=np.random.default_rng(1), replicas=99, designs=["policy"])
    sentence = res.findings[0].sentence
    assert sentence.startswith(
        "“indoor ban” switches on in 8 of 24 units (district), first in 2006.")
    assert "\u2212" in sentence and "-" not in sentence.replace("2006-", "")


def test_a_policy_that_ends_is_a_policy_too():
    """Repeals and expiring programmes: the switch from 1 to 0 is the event."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"state": np.repeat([f"s{i}" for i in range(24)], 12),
                       "year": np.tile(np.arange(2000, 2012), 24)})
    ends = df["state"].isin([f"s{i}" for i in range(9)]) & (df["year"] >= 2005)
    df["fuel subsidy"] = (~ends).astype(int)
    df["price"] = 4.0 * ends + rng.normal(0, 1, len(df))
    res = sweep(df, rng=np.random.default_rng(1), replicas=99, designs=["policy"])
    f = res.findings[0]
    assert f.headline == "A rise in price once fuel subsidy ends"
    assert f.sentence.startswith("“fuel subsidy” ends in 9 of 24 units (state), first in 2005.")
    assert 3 < f.effect.estimate < 5
    assert set(res.tests["target"]) == {"price"}


@pytest.mark.parametrize("kind", ["jump", "kink"])
def test_a_break_close_to_the_end_still_has_a_level_to_tell(kind):
    """Four years are enough to see a group leave the others, though not for a local line."""
    rng = np.random.default_rng(3)
    town, year = (g.ravel() for g in np.meshgrid(np.arange(60), np.arange(1980, 1997)))
    state = town // 5
    moved = (state == 4) * ((year >= 1993) * 9.0 if kind == "jump" else 6.0 * (year - 1992).clip(0))
    df = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "town": town, "year": year,
                       "rate": 40 + state + 0.2 * (year - 1980) + moved + rng.normal(0, 0.4, 1020)})
    out = sweep(df, replicas=99, designs=["did"]).findings
    lead = next(f for f in out if f.test.kind == kind)
    assert lead.test.group == "state = S04" and abs(lead.test.cutoff - 1993) <= 1
    assert not any("n/a" in f.sentence for f in out)
    assert lead.effect.right - lead.effect.left == pytest.approx(
        9 if kind == "jump" else 6, abs=1.5
    )


def test_a_group_that_only_follows_the_others_less_is_no_finding():
    """Men are counted in another way from 1993 on. One state gains 7 points, the others 9."""
    rng = np.random.default_rng(5)
    state, year = (g.ravel() for g in np.meshgrid(np.arange(20), np.arange(1970, 2010)))
    df = pd.DataFrame({"state": [f"S{i:02d}" for i in state], "year": year,
                       "men": 41 + state / 9 + (year >= 1993) * np.where(state == 4, 7.0, 9.0)
                       + rng.normal(0, 0.1, 800)})
    out = sweep(df, replicas=99).findings
    assert out[0].test.group is None and out[0].test.cutoff == 1993  # it happens to everybody
    mine = [f for f in out if f.test.group == "state = S04"]
    assert mine and "but not for the others" not in mine[0].headline
    check = next(c for c in mine[0].checks if c.name == "others stay calm")
    assert check.passed is False and "9" in check.detail


def test_more_rows_in_one_group_between_two_of_its_breaks():
    """Only the periods between the neighbouring breaks are used, for the other rows as well."""
    rng, rows = np.random.default_rng(1), []
    for m in range(60):
        month = pd.Timestamp("2018-01-01") + pd.DateOffset(months=m)
        for kind, rate in (("letters", 30 + 60 * (20 <= m < 40)), ("calls", 50)):
            days = rng.integers(0, 28, rng.poisson(rate))
            rows += [((month + pd.Timedelta(days=int(d))).date().isoformat(), kind) for d in days]
    df = pd.DataFrame(rows, columns=["day", "kind"])
    table, best, _ = _find(df, design="arrivals", target="number of rows: kind = letters",
                           running="day")
    first, second = 2019 + 8 / 12, 2021 + 4 / 12
    f = examine(table, replace(best, cutoff=first, between=(-np.inf, second)),
                np.random.default_rng(0))
    check = next(c for c in f.checks if c.name == "others stay calm")
    assert check.passed and f.effect.estimate > 0


def test_a_place_right_beside_another_break_is_no_number_and_no_warning():
    """Too few bins lie between the two to say how many rows there would have been."""
    rng = np.random.default_rng(0)
    table = build_table(pd.DataFrame({"income": np.round(np.exp(rng.normal(10.1, 0.65, 1200)))}))
    job = Job("density", "income", (ROWS,), at=4.6027, between=(4.57, np.inf), only=("jump",))
    test = count_tests(table, job, rng, replicas=49)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = examine(table, test, rng)
    assert np.isnan(f.effect.estimate)
    assert {c.name: c.passed for c in f.checks}["inside the table"] is None  # unknown, not fine


@pytest.mark.parametrize("column, level, said", [
    ("Country", "China", "China"),
    ("Organization categorization", "Industry alone", "Industry alone"),
    ("sector", "Health, Trade or 3 more", "Health, Trade or 3 more"),
    ("certainty", "Likely", "certainty = Likely"),  # "for Likely" says nothing
    ("region", "3", "region = 3"), ("school", "B", "school = B"),
])
def test_a_group_is_called_by_its_name_where_that_says_enough(column, level, said):
    assert who(Variable(f"{column} = {level}", column, "binary", np.ones(3), "level")) == said
    assert who(Variable("urban", "urban", "binary", np.ones(3), "flag")) == "urban"


# ---------------------------------------------------------------------------------------
# what a change of one kind alone, or of the table, is worth
# ---------------------------------------------------------------------------------------


def _chips(seed=0, makers=7):
    """Output of seven makers by month; only the first one doubles in January 2020."""
    rng = np.random.default_rng(seed)
    month = np.tile(np.arange(72), makers)
    maker = np.repeat(list("ABCDEFG")[:makers], 72)
    y = rng.normal(10, 1, month.size) + 9.0 * ((maker == "A") & (month >= 36))
    when = pd.to_datetime("2017-01-15") + pd.to_timedelta(30.44 * month, "D")
    return pd.DataFrame({"month": when.strftime("%Y-%m"), "maker": maker, "output": y})


def test_what_only_one_of_the_others_does_says_nothing_about_a_group():
    """Against the average of the others, every chip that nobody bought any more "rose" in the month
    in which the output of one new chip took off."""
    table = build_table(_chips())
    job = Job("did", "month", ("output",), "maker = C", label="named", at=2020.0)
    rng = np.random.default_rng(0)
    t = next(t for t in run_job(table, job, rng, replicas=199) if t.kind == "jump")
    f = examine(table, t, rng)
    one = {c.name: c for c in f.checks}["no single group"]
    assert one.passed is False and one.decisive and "maker = A" in one.detail
    assert f.grade == "weak"


def test_a_third_of_the_rows_may_carry_much_of_an_effect():
    """Women are half of all people. An effect that is lost in the noise without them is no
    fault."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 1500)
    half = np.where(rng.random(1500) < 0.5, "a", "b")
    y = x + 2.0 * ((half == "a") & (x >= 0)) + rng.normal(0, 0.5, 1500)
    table, _, f = _find(pd.DataFrame({"x": x, "half": half, "y": y}), design="rd", target="y",
                        running="x")
    one = {c.name: c for c in f.checks}["no single group"]
    assert one.passed is False and not one.decisive


def test_an_unexplained_jump_that_nothing_repeats_is_weak():
    ok = [Check(n, True, "") for n in ("sharp", "window", "clear size", "other variables")]
    rule, lucky = (Check("known rule", None, "", needed=True),
                   Check("clear after the search", True, ""))
    missing = [Check("placebo cutoffs", None, ""), Check("held-out halves", None, "")]
    assert grade_of([rule, *ok, *missing, lucky], comparison=True) == "weak"
    once = [Check("placebo cutoffs", True, ""), missing[1]]
    assert grade_of([rule, *ok, *once, lucky], comparison=True) == "moderate"
    known = replace(rule, passed=True)
    assert grade_of([known, *ok, *missing, lucky], comparison=True) == "moderate"
