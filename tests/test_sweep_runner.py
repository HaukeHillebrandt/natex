"""The whole sweep: planted effects come back, noise stays quiet."""

import importlib
import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import natex
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, relations, run_job
from natex.sweep.did import Movers
from natex.sweep.runner import Event, sweep


def _planted(n=2500, seed=0):
    """An eligibility rule, a reform that hits one region, and a dozen distractors."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n)
    day = rng.integers(0, 3650, n)
    year = 2010 + day / 365.25
    region = rng.choice(list("ABCDE"), n)
    df = pd.DataFrame({
        "score": score,
        "scholarship": np.where(score >= 70, "yes", "no"),
        "enrolled": pd.to_datetime("2010-01-01") + pd.to_timedelta(day, "D"),
        "region": region,
        "earnings": 30 + 0.1 * score + 6 * (score >= 70) + rng.normal(0, 4, n),
        "commute": 40 + 9.0 * ((region == "B") & (year >= 2015)) + rng.normal(0, 6, n),
    })
    for k in range(6):
        df[f"noise{k}"] = rng.normal(size=n)
    return df


@pytest.fixture(scope="module")
def planted():
    return sweep(_planted(), rng=np.random.default_rng(1), replicas=199)


def test_nobody_names_a_treatment_and_both_planted_effects_come_back(planted):
    leads = [(f.test.design, f.test.running, f.test.target, f.test.group) for f in planted.findings]
    assert ("rd", "score", "earnings", None) in leads
    assert ("did", "enrolled", "commute", "region = B") in leads
    rd = next(f for f in planted.findings if f.test.target == "earnings")
    assert rd.grade == "strong" and rd.headline.endswith("score = 70")
    assert "exactly where scholarship switches" in rd.sentence  # the rule behind the cutoff
    assert rd.test.cutoff == pytest.approx(70, abs=0.1)


def _checks(f):
    return {c.name: c for c in f.checks}


def test_a_cutoff_that_nothing_explains_is_moderate_until_somebody_names_the_rule():
    rng = np.random.default_rng(5)
    age = rng.uniform(17, 25, 3000)
    df = pd.DataFrame({"age": age, "deaths": 20 + 0.3 * age + 5 * (age >= 21)
                       + rng.normal(0, 4, 3000)})
    blind = sweep(df, rng=np.random.default_rng(0), replicas=199).findings[0]
    assert blind.headline == "A jump in deaths at age = 21" and blind.grade == "moderate"
    assert _checks(blind)["known rule"].passed is None
    assert "nothing in this table says why" in _checks(blind)["known rule"].detail
    told = sweep(df, rng=np.random.default_rng(0), replicas=199,
                 at=[("age", 21, "alcohol is legal")]).findings[0]
    assert told.grade == "strong" and "alcohol is legal" in _checks(told)["known rule"].detail


def test_what_is_known_about_the_place_is_said(planted):
    rd = next(f for f in planted.findings if f.test.target == "earnings")
    assert "scholarship switches" in _checks(rd)["known rule"].detail
    assert _checks(rd)["clear after the search"].passed


def test_an_assignment_rule_is_not_sold_as_an_effect(planted):
    assert not any(f.test.target == "scholarship" and f.test.running == "score"
                   for f in planted.findings)
    assert planted.rules == {("score", "scholarship"): [pytest.approx(70, abs=0.2)]}


def test_the_rule_finds_the_cutoff_so_a_small_effect_needs_no_search():
    # 4 of 5 such effects are invisible to a search over every position
    hits = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, 1500)
        df = pd.DataFrame({"score": x, "grant": np.where(x >= 70, "yes", "no"),
                           "gpa": 0.01 * x + 0.45 * (x >= 70) + rng.normal(size=1500)})
        out = sweep(df, rng=np.random.default_rng(seed), replicas=199)
        hits += any(f.test.target == "gpa" and "grant switches" in f.sentence
                    for f in out.findings)
        assert not any(f.test.target == "grant" for f in out.findings)
    assert hits >= 4


def test_one_series_gives_one_break():
    # with a jump at 70, a bend somewhere below fits a yes/no share quite well too
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 2500)
    df = pd.DataFrame({"score": x, "college": (rng.random(2500) < 0.3 + 0.3 * (x >= 70)) * 1})
    out = sweep(df, rng=np.random.default_rng(1), replicas=199, designs=["rd"])
    assert len(out.findings) == 1 and out.findings[0].test.kind == "jump"


def _houses(seed=0, n=3000, regions=("North", "South", "East", "West")):
    rng = np.random.default_rng(seed)
    day, region = rng.integers(0, 3650, n), rng.choice(list(regions), n)
    drop = (region == "East") & (day >= 2100)
    return pd.DataFrame({
        "sold": pd.to_datetime("2012-01-01") + pd.to_timedelta(day, "D"), "region": region,
        "city": np.where(region == "East", rng.choice(["Oststadt", "Seebad"], n), region),
        "price": 200 + 0.01 * day - 60 * drop + rng.normal(0, 50, n)})


@pytest.mark.parametrize("seed", range(3))
def test_the_other_groups_do_not_jump_when_one_group_drops(seed):
    # every other group rises relative to an average that contains the group that fell
    out = sweep(_houses(seed), rng=np.random.default_rng(1), replicas=199)
    leads = [(f.test.group, f.test.target, f.effect.estimate > 0) for f in out.findings]
    assert leads == [("region = East", "price", False)], [f.headline for f in out.findings]


def test_a_policy_effect_is_reported_once():
    rng = np.random.default_rng(0)
    rows = [(f"D{i:02d}", 2000 + t, int(i < 8 and t >= 6), 50 + i % 5 + 0.35 * t
             - 4 * (i < 8 and t >= 6) + rng.normal(0, 1.2)) for i in range(30) for t in range(18)]
    df = pd.DataFrame(rows, columns=["district", "year", "ban", "admissions"])
    out = sweep(df, rng=np.random.default_rng(1), replicas=199)
    assert [(f.test.design, f.test.target) for f in out.findings] == [("policy", "admissions")]


@pytest.mark.parametrize("seed", range(3))
def test_groups_that_move_together_are_compared_with_those_that_do_not(seed):
    # half of the regions drop at the same time: the total drops, and relative to the
    # total the two others seem to jump
    df = _houses(seed)
    late = (df["region"] == "West") & (df["sold"] >= "2017-10-01")
    df.loc[late, "price"] -= 60
    out = sweep(df, rng=np.random.default_rng(1), replicas=199)
    (f,) = [f for f in out.findings if f.grade != "weak"]
    assert f.test.group == "region = East or West" and f.test.design == "did"
    if seed == 1:  # here both of the others seem to jump by themselves as well
        assert any("other side" in n for n in out.notes)
    assert f.effect.estimate == pytest.approx(-60, abs=15)
    assert all(c.passed is not False for c in f.checks)
    assert "but not for the others" in f.headline


def test_a_clear_break_is_not_diluted_by_groups_that_moved_a_little(monkeypatch):
    # a tax in Indiana; the split by size puts two states next to it that fell by a little
    rng = np.random.default_rng(0)
    states = ["Indiana", "Kentucky", "Ohio", *(f"State {i}" for i in range(17))]
    size = {"Indiana": 24.0, "Kentucky": 1.0, "Ohio": 1.0}
    df = pd.DataFrame(
        [
            (s, 1970 + t, 120 + 3 * i - 0.5 * t - size.get(s, 0) * (t >= 12) + rng.normal(0, 2))
            for i, s in enumerate(states)
            for t in range(31)
        ],
        columns=["state", "year", "packs"],
    )
    monkeypatch.setattr(importlib.import_module("natex.sweep.runner"), "movers",
                        lambda *a, **k: Movers(states[:3], states[3:], 0.001, 0.05))
    out = sweep(df, rng=np.random.default_rng(1), replicas=199)
    f = out.findings[0]
    assert f.test.group == "state = Indiana" and f.test.cutoff == 1982, [
        f.headline for f in out.findings
    ]
    assert f.grade != "weak" and f.effect.estimate == pytest.approx(-23, abs=4)


def test_two_groups_with_effects_at_different_times_are_both_reported():
    regions = ["North", "South", "East", "West", "Coast", "Hills", "Lakes"]
    both = 0
    for seed in (1, 2, 3):
        df = _houses(seed, n=5000, regions=regions)
        late = (df["region"] == "West") & (df["sold"] >= "2014-06-01")
        df.loc[late, "price"] += 60
        out = sweep(df, rng=np.random.default_rng(1), replicas=199)
        found = {(f.test.group.partition(",")[0], f.effect.estimate > 0) for f in out.findings
                 if f.test.target == "price"}
        both += found == {("region = East", False), ("region = West", True)}
    assert both >= 2


def test_a_threshold_that_only_counts_for_some_says_so():
    rng = np.random.default_rng(0)
    x, state = rng.uniform(0, 100, 3000), rng.choice(["Ohio", "Iowa", "Utah"], 3000)
    df = pd.DataFrame(
        {
            "score": x,
            "state": state,
            "pay": 0.1 * x + 5 * ((x >= 60) & (state == "Ohio")) + rng.normal(0, 3, 3000),
        }
    )
    out = sweep(df, rng=np.random.default_rng(1), replicas=199, designs=["rd"])
    (f,) = [f for f in out.findings if f.test.target == "pay"]
    assert "only for state = Ohio, not for state = Iowa or Utah" in f.sentence


def test_every_question_is_logged_with_its_answer_or_the_reason_it_has_none(planted):
    t = planted.tests
    assert {"design", "running", "target", "kind", "cutoff", "p_value", "q_value", "reason",
            "stage"} <= set(t.columns)
    assert len(t) > 400 and t["reason"].notna().eq(t["p_value"].isna()).all()
    assert (t.loc[t.p_value.notna(), "q_value"] >= t.loc[t.p_value.notna(), "p_value"]).all()


def test_distractors_stay_out(planted):
    noise = [f for f in planted.findings if "noise" in f"{f.test.target} {f.test.running}"]
    assert len(noise) <= 1


def test_the_changed_variable_as_the_axis_is_a_mirror_image_not_a_finding(planted):
    assert not any(f.test.running == "earnings" for f in planted.findings)
    mirrored = planted.tests.query("running == 'earnings' and target == 'score'")
    assert len(mirrored) and mirrored.p_value.min() < 0.05  # logged, but not sold
    assert any("mirror" in n for n in planted.notes)


def _bonus(seed, gain=1.0, sales=4.0, mood=0.5, n=900, bends=False):
    """From 50 sales on there is a bonus, and people are happier. In spring 2020 sales and mood go
    up as well, for some other reason, on that day or (``bends``) little by little."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(0, 2200, n))
    since = np.maximum(0, day - 1300) / 365.25 if bends else day >= 1300
    sold = np.round(np.clip(rng.normal(48 + sales * since, 12, n), 1, None))
    return pd.DataFrame({
        "date": pd.to_datetime("2016-09-01") + pd.to_timedelta(day, "D"), "sales": sold,
        "mood": np.round(5 + gain * (sold >= 50) + mood * since + rng.normal(0, 1, n), 2)})


@pytest.mark.parametrize("seed, more", [(3, {}), (4, {}), (1, {"sales": 12.0, "mood": 1.0})])
def test_a_clear_break_is_no_image_of_a_small_change_in_time(seed, more):
    """Both columns change in spring 2020. That was enough to drop the bonus, which is far clearer,
    and the day of the change was the only find."""
    out = sweep(_bonus(seed, **more), rng=np.random.default_rng(seed), replicas=199,
                designs=["rd", "its"])
    along = [f.test for f in out.findings if f.test.running == "sales"]
    assert [(t.target, t.kind) for t in along] == [("mood", "jump")]
    assert along[0].cutoff == pytest.approx(50, abs=1)


@pytest.mark.parametrize("bends, sales, mood", [(False, 30.0, 3.0), (True, 15.0, 1.5)])
def test_two_columns_that_change_at_one_date_are_no_break_along_each_other(bends, sales, mood):
    """Few sales and a low mood are from before, many and a high one from after. Nothing happens at
    a number of sales, and the rows of one side show that."""
    for seed in range(3):
        df = _bonus(seed, 0.0, sales, mood, bends=bends)
        out = sweep(df, rng=np.random.default_rng(seed), replicas=199, designs=["rd", "its"])
        assert out.findings and {f.test.running for f in out.findings} == {"date"}


def _along(df, designs, seed=0):
    """What natex tells along the two columns of ``df`` in which nothing happens."""
    out = sweep(df, rng=np.random.default_rng(seed), replicas=199, designs=designs)
    assert out.findings or "waves" in designs
    return [f.headline for f in out.findings if f.test.design in ("rd", "within")]


def test_the_rows_that_a_change_has_left_alone():
    """Those before it, each group for itself, and after it those of all others. What it has
    reached is a mixture: a change seldom moves every row by the same amount."""
    from natex.sweep.runner import _left_alone

    df = pd.DataFrame({
        "year": np.tile(np.arange(2000.0, 2012), 4), "town": np.repeat(list("abcd"), 12),
        "region": np.repeat(["north", "north", "south", "south"], 12),
        "sales": np.random.default_rng(0).normal(size=48)})
    df["law"] = np.where((df["town"] == "a") & (df["year"] >= 2005), "yes", "no")
    table = build_table(df)
    job = Job("its", "year", ("sales",), only=("jump",))
    t = run_job(table, job, np.random.default_rng(0), replicas=19)[0]
    t = replace(t, cutoff=2006.0, gap=(2005.0, 2006.0), cutoff_ci=(2006.0, 2007.0))

    def rows(**kw):
        return _left_alone(table, replace(t, **kw)).reshape(4, 12).tolist()

    assert rows() == [[0] * 6 + [-1] * 6] * 4
    assert rows(cutoff_ci=(2003.0, 2007.0)) == [[0] * 4 + [-1] * 8] * 4
    assert rows(design="did", group="region = north") == [
        [1] * 6 + [-1] * 6] * 2 + [[0] * 6 + [-1] + [2] * 5] * 2
    assert rows(kind="spell", end=2009.0, cutoff_ci=(2006.0, 2006.0)) == [
        [0] * 6 + [-1] * 3 + [0] * 3] * 4
    assert rows(design="policy", group="law", unit="town", cutoff=np.nan) == [
        [1] * 5 + [-1] * 7] + [[0] * 12] * 3
    assert rows(design="feast", label="Easter") == [[-1] * 12] * 4


def test_days_of_a_feast_make_no_break_along_what_they_change():
    """Sales and mood are higher in every Ramadan. Before the last one lie nine others, so those
    rows are a mixture, and there was a jump of the mood at 75 sales in most such tables."""
    first = np.array(["2015-06-18", "2016-06-06", "2017-05-27", "2018-05-16", "2019-05-06",
                      "2020-04-24", "2021-04-13", "2022-04-02", "2023-03-23", "2024-03-11"],
                     dtype="datetime64[D]")
    for seed in range(2):
        rng = np.random.default_rng(seed)
        day = np.sort(np.datetime64("2015-01-01") + rng.integers(0, 3650, 5000))
        on = ((day[:, None] >= first) & (day[:, None] < first + 30)).any(axis=1)
        df = pd.DataFrame({"date": day, "sales": (50 + 30 * on + rng.normal(0, 10, 5000)).round(1),
                           "mood": (5 + 2 * on + rng.normal(0, 1, 5000)).round(2)})
        assert not _along(df, ["rd", "its", "feast"], seed)


@pytest.mark.parametrize("seed", [9, 15])
def test_a_change_of_some_rows_makes_no_break_along_what_it_changes(seed):
    """From one day on a part of the rows is higher in both columns, and no column says which. The
    rows after that day are two clusters, and along one of them the other one jumps."""
    rng = np.random.default_rng([41, seed])
    n, (a, b) = int(rng.choice([300, 600, 1000, 2000, 3000])), rng.uniform(1, 4, 2)
    q = rng.uniform(0.3, 0.7)
    day = np.sort(rng.integers(0, 2200, n))
    on = (day >= 1100) & (rng.random(n) < q)
    df = pd.DataFrame({"date": pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D"),
                       "sales": 50 + 10 * (a * on + rng.normal(0, 1, n)),
                       "mood": 5 + b * on + rng.normal(0, 1, n)})
    assert not _along(df, ["rd", "its"], seed)


@pytest.mark.parametrize("seed", [0, 11])
def test_a_group_with_another_level_makes_no_break_along_what_changes_for_it(seed):
    """The North is higher in both columns all along, and rises further in the second year. Also the
    first year is a mixture then, unless the two regions are looked at one by one."""
    level = float(np.random.default_rng([56, seed]).uniform(1, 3))
    rng = np.random.default_rng([18, seed])
    n, (a, b) = max(600, int(rng.choice([300, 600, 1000, 2000, 3000]))), rng.uniform(1, 4, 2)
    north, after = rng.random(n) < 0.4, rng.random(n) < 0.5
    df = pd.DataFrame({
        "year": np.where(after, 2020, 2015), "region": np.where(north, "North", "South"),
        "sales": 50 + 10 * (a * (north & after) + level * north + rng.normal(0, 1, n)),
        "mood": 5 + b * (north & after) + level * north + rng.normal(0, 1, n)})
    assert not _along(df, ["rd", "waves"], seed)


def test_a_limit_makes_no_break_along_the_outcome_that_it_moves():
    """The outcome rises with the score and jumps at the limit. Among rows below the limit no score
    is above it, so the score must bend along the outcome there: that is no sign of anything."""
    for seed in range(8):
        rng = np.random.default_rng([32, seed])
        n, _ = int(rng.choice([300, 600, 1000, 2000, 3000])), rng.uniform(1, 4, 2)
        z = rng.normal(0, 1, n)
        gain, slope = rng.uniform(1, 3), rng.uniform(0.5, 3)
        df = pd.DataFrame({"score": 50 + 10 * z,
                           "result": 5 + slope * z + gain * (z >= 0.2) + rng.normal(0, 1, n)})
        out = sweep(df, rng=np.random.default_rng(seed), replicas=199, designs=["rd"])
        assert {f.test.running for f in out.findings} == {"score"}


def test_the_size_of_a_break_is_told_without_the_other_change():
    """A part of the size among all rows is the image of the other change: 1.3 to 1.5 was told where
    the truth is 1, and the interval did not say so."""
    rng = np.random.default_rng([21, 5])
    day = np.sort(rng.integers(0, 2200, 2000))
    since = day >= 1300
    sales = np.round(48 + 12 * (2.0 * since + rng.normal(0, 1, 2000)), 1)
    df = pd.DataFrame({
        "date": pd.Timestamp("2016-09-01") + pd.to_timedelta(day, "D"), "sales": sales,
        "mood": np.round(5 + (sales >= 60) + 2.0 * since + rng.normal(0, 1, 2000), 2)})
    out = sweep(df, rng=np.random.default_rng(5), replicas=199, designs=["rd", "its"])
    f = next(f for f in out.findings if f.test.running == "sales" and f.test.target == "mood")
    assert f.test.cutoff == pytest.approx(60, abs=1.5)
    assert "Both columns also change " in f.sentence and "2020" in f.sentence
    size, low, high = re.search(
        r"and a part of this may come from that\. Among the [\d,]+ rows that it did not reach, it "
        r"is ([\d.]+) higher beyond that point \(95% interval ([\d.]+) to ([\d.]+)\)\.",
        f.sentence).groups()
    assert float(low) < 1 < float(high) and abs(float(size) - 1) < f.effect.estimate - 1


def test_a_policy_panel_leads_with_the_outcome_not_with_the_policy_itself():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(24):
        first, level = (2006 + int(rng.integers(0, 5)) if i < 8 else 9999), rng.normal(0, 3)
        rows += [(f"S{i:02d}", y, "yes" if y >= first else "no",
                  50 + level + 0.4 * (y - 2000) + 4 * (y >= first) + rng.normal(0, 1.5))
                 for y in range(2000, 2018)]
    df = pd.DataFrame(rows, columns=["state", "year", "ban", "admissions"])
    out = sweep(df, rng=np.random.default_rng(1), replicas=199)
    top = out.findings[0]
    assert (top.test.design, top.test.group, top.test.target) == ("policy", "ban", "admissions")
    assert top.effect.ci[0] < 4 < top.effect.ci[1]
    assert not any(f.test.target == "ban" for f in out.findings)


def test_one_failing_computation_does_not_lose_the_sweep(monkeypatch):
    from natex.sweep import runner

    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(runner, "examine", broken)
    out = sweep(_planted(n=1200), rng=np.random.default_rng(1), replicas=99)
    assert len(out.tests) > 400 and out.findings == []
    assert any("singular" in n for n in out.notes)


def _towns(effect, moved, towns=12):
    """One number per town and year. The first ``moved`` of them change in 2002."""
    town, year = (a.ravel() for a in np.meshgrid(np.arange(towns), np.arange(1990, 2014)))
    return pd.DataFrame({"town": np.array([f"T{i:02d}" for i in range(towns)])[town], "year": year,
                         "part": np.where(town < moved, "coast", "inland"),
                         "rate": town + effect * ((town < moved) & (year >= 2002))
                         + np.random.default_rng(0).normal(0, 1, town.size)})


def _two_dates(first, second, until=99):
    """Six towns. The first changes in 1998 and the fourth in 2005, perhaps for a while."""
    town, t = (a.ravel() for a in np.meshgrid(np.arange(6), np.arange(24), indexing="ij"))
    rng = np.random.default_rng(2)
    rate = rng.normal(0, 3, 6)[town] + 0.3 * t + rng.normal(0, 1, town.size) + first * (
        (town == 0) & (t >= 8)) + second * ((town == 3) & (t >= 15) & (t < until))
    return pd.DataFrame({"town": [f"T{i:02d}" for i in town], "year": 1990 + t, "rate": rate})


def test_two_towns_are_each_measured_without_the_other():
    """Next to five others, one of which rises by 9, a rise by 9 seemed to be one by 7 or 11."""
    out = sweep(_two_dates(9.0, 9.0), designs=["did"], replicas=199, rng=np.random.default_rng(0))
    assert {(f.test.cutoff, f.test.without) for f in out.findings} == {
        (1998, ("T03",)), (2005, ("T00",))}
    for f in out.findings:
        mine, other = ("T00", "T03") if f.test.cutoff == 1998 else ("T03", "T00")
        assert f"for {mine} in" in f.headline.replace("town = ", "")
        assert f"1 of the others changed at another date and is left out: {other}." in f.sentence
        assert f.effect.ci[0] < 9 < f.effect.ci[1] and f.effect.ci[1] - f.effect.ci[0] < 5


def test_what_is_only_there_next_to_another_group_is_no_finding():
    """T03 rises for five years. When that is over, the others seem to rise, and if one of them is
    clearer by chance than T03 itself, nothing was left to question it."""
    table, rng = build_table(_two_dates(0.0, 9.0, until=20)), np.random.default_rng(0)
    runner = importlib.import_module("natex.sweep.runner")

    def event(town, p, **place):
        job = Job("did", "year", ("rate",), f"town = {town}", **place)
        kind = "spell" if "end" in place else "jump"
        t = next(t for t in run_job(table, job, rng, replicas=99) if t.kind == kind)
        t = replace(t, p_value=p, q_value=p)
        return Event(t, [t])

    seeming, real = event("T05", 1e-9, at=2010), event("T03", 1e-6, at=2005, end=2010)
    left, gone = runner._without_each_other(table, [seeming, real], rng)
    assert [e.lead.group for e in left] == ["town = T03"] and gone == 1
    assert left[0].lead.p_value == 1e-6 and not left[0].lead.without  # T05 never changed
    assert [e.lead.group for e in real.hides] == ["town = T05"]


def _cannot_measure(monkeypatch, group):
    runner = importlib.import_module("natex.sweep.runner")
    real = runner.examine

    def broken(table, t, *args, **kwargs):
        if t.group == group:
            raise ValueError("too few rows")
        return real(table, t, *args, **kwargs)

    monkeypatch.setattr(runner, "examine", broken)
    return runner


@pytest.mark.parametrize("error, told", [
    ("TooLittle", "nothing is left"),
    ("ValueError", "computation failed: ValueError: nothing is left")])
def test_too_few_rows_are_no_failed_computation(monkeypatch, error, told):
    runner = importlib.import_module("natex.sweep.runner")
    kind = getattr(importlib.import_module("natex.sweep.findings"), error, ValueError)

    def broken(*args, **kwargs):
        raise kind("nothing is left")

    monkeypatch.setattr(runner, "examine", broken)
    assert runner._work(("examine", None, None, (None, None))) == told


def test_no_note_speaks_of_a_finding_that_is_not_there(monkeypatch):
    """Next to a town that jumps the others seem to fall. That is the same break from another side,
    but only if the report has it."""
    df, ask = _towns(9.0, 1).drop(columns="part"), dict(designs=["did"], replicas=199)
    runner = importlib.import_module("natex.sweep.runner")
    real = runner._without_shadows

    def one_more(table, events, rng):
        kept, gone = real(table, events, rng)
        fall = replace(kept[0].lead, group="town = T05")
        kept[0].hides.append(Event(fall, [fall]))
        return kept, gone + 1

    monkeypatch.setattr(runner, "_without_shadows", one_more)
    whole = sweep(df, rng=np.random.default_rng(1), **ask)
    assert [f.test.group for f in whole.findings] == ["town = T00"]
    assert any("1 break is a finding seen from another side" in n for n in whole.notes)
    _cannot_measure(monkeypatch, "town = T00")
    out = sweep(df, rng=np.random.default_rng(1), **ask)
    assert not out.findings and not any("another side" in n for n in out.notes)
    assert any(n.startswith("could not check rate for town = T00 along year:") for n in out.notes)


def test_a_break_that_cannot_be_measured_hides_none_of_its_parts(monkeypatch):
    table, rng = build_table(_towns(8.0, 3)), np.random.default_rng(0)
    every = []
    for group in ("part = coast", "town = T00", "town = T05"):
        job = Job("did", "year", ("rate",), group, at=2002)
        t = next(t for t in run_job(table, job, rng, replicas=99) if t.kind == "jump")
        every.append(Event(replace(t, q_value=t.p_value), [t]))
        every[-1].members = [every[-1].lead]
    coast, part, mirror = every
    coast.hides = [part, mirror]
    runner, events, notes = _cannot_measure(monkeypatch, "part = coast"), [coast], []
    found = runner._examine_events(table, relations(table), events, [], [], rng, 1, 9, notes, None)
    assert [f.test.group for f in found] == ["town = T00"]  # nothing happened in T05
    assert events == [coast, part] and not coast.hides and len(notes) == 1


def test_pure_noise_yields_nothing_strong():
    found = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        df = pd.DataFrame(rng.normal(size=(600, 6)), columns=list("uvwxyz"))
        df["flag"] = rng.integers(0, 2, 600)
        df["day"] = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 900, 600), "D")
        found += len(sweep(df, rng=np.random.default_rng(seed), replicas=199).findings)
    assert found <= 1


def test_a_date_known_in_advance_is_tested_separately():
    out = sweep(_planted(n=1500, seed=3), rng=np.random.default_rng(1), replicas=199,
                at=[("enrolled", "2015-01-01", "zoning reform")], designs=["did"])
    known = out.tests[out.tests.stage == "known"]
    hit = known.sort_values("p_value").iloc[0]
    assert (hit.group, hit.target, hit.label) == ("region = B", "commute", "zoning reform")
    assert hit.q_value < 0.05
    assert any("zoning reform" in f.sentence for f in out.findings)


def test_results_do_not_depend_on_the_number_of_workers():
    df = _planted(n=500, seed=2).drop(columns=[f"noise{k}" for k in range(5)])
    a = sweep(df, rng=np.random.default_rng(1), replicas=99, workers=1)
    b = sweep(df, rng=np.random.default_rng(1), replicas=99, workers=2)
    pd.testing.assert_frame_equal(a.tests, b.tests)
    assert [(f.headline, f.sentence) for f in a.findings] == [
        (f.headline, f.sentence) for f in b.findings] != []


def test_public_entry_point_and_plain_json(planted, tmp_path):
    assert natex.sweep is sweep
    path = planted.save(tmp_path)
    data = json.loads((path / "findings.json").read_text())
    assert data["findings"][0]["headline"] and data["rows"] == 2500
    assert (path / "tests.csv").exists()


def test_impossible_requests_fail_loudly():
    with pytest.raises(ValueError, match="no column"):
        sweep(_planted(n=100), at=[("nonsense", 1, None)])
    out = sweep(pd.DataFrame({"a": [1, 2, 3]}))
    assert out.findings == [] and any("nothing" in n for n in out.notes)


def test_only_the_named_cutoffs_when_not_searching():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.uniform(0, 100, n)
    df = pd.DataFrame({"score": x, "pay": 2.0 * (x >= 60) + rng.normal(0, 1, n),
                       "grant": (x >= 30).astype(int), "noise": rng.normal(size=n)})
    res = sweep(df, rng=np.random.default_rng(0), at=[("score", 60, "the pass mark")],
                search=False, replicas=199)
    assert set(res.tests["stage"]) == {"known"}
    assert set(res.tests["label"]) == {"the pass mark"}
    assert [f.test.target for f in res.findings] == ["pay"]
    assert res.findings[0].headline == "A jump in pay at score = 60"


def _aid(n=1500, seed=0, gain=0.45):
    """Aid is mostly, but not only, given from 60 points on; it raises later pay."""
    rng = np.random.default_rng(seed)
    test = np.round(np.clip(rng.normal(58, 14, n), 0, 100))
    aid = rng.random(n) < np.where(test >= 60, 0.85, 0.05)
    return pd.DataFrame({"test": test, "aid": aid, "age": rng.uniform(18, 60, n),
                         "pay": np.exp(3 + 0.006 * test + gain * aid + rng.normal(0, 0.45, n))})


@pytest.mark.parametrize("seed", range(3))
def test_where_a_yes_no_column_switches_the_outcome_leads_and_the_switch_explains_it(seed):
    out = sweep(_aid(seed=seed), rng=np.random.default_rng(1), replicas=199)
    f = out.findings[0]
    assert (f.test.running, f.test.target, f.test.kind) == ("test", "pay", "jump")
    assert f.test.cutoff == 60 and f.grade in ("strong", "moderate")
    assert "That is exactly where the share of rows with aid goes from" in f.sentence
    assert not any(g.test.target == "aid" for g in out.findings)  # told once, not twice


@pytest.mark.parametrize("seed", [4, 14, 25])
def test_a_grant_that_starts_there_settles_the_place_for_its_effect(seed):
    """A steep curve would describe pay about as well as a jump. But the grant jumps at the
    same score, which no curve describes, and the curve of pay would have to be centred
    there by coincidence. The effect was hidden behind the grant in a quarter of tables."""
    rng = np.random.default_rng(seed)
    n = 1200
    score = rng.integers(20, 100, n)
    grant = rng.random(n) < np.where(score >= 60, 0.85, 0.05)
    pay = np.exp(3.2 + 0.006 * score + 0.4 * grant + rng.normal(0, 0.45, n)).round(1)
    out = sweep(pd.DataFrame({"score": score, "grant": grant, "pay": pay}),
                rng=np.random.default_rng(0), replicas=199)
    f = out.findings[0]
    assert f.headline == "A jump in pay at score = 60" and f.grade == "moderate"
    sharp = next(c for c in f.checks if c.name == "sharp")
    assert sharp.passed or "but grant jumps at the same place" in sharp.detail


def test_rows_that_pile_up_at_the_limit_of_a_grant_are_evidence():
    """A grant ends at 40,000 and people stay just below it. Without the grant in the table
    nothing says why, and then the same pile is only worth a look."""
    rng = np.random.default_rng(2)
    pay = rng.lognormal(np.log(38_000), 0.45, 3000)
    go = (pay > 40_000) & (pay < 44_800) & (rng.random(3000) < 0.5)
    pay[go] = 40_000 - rng.exponential(480, go.sum())
    df = pd.DataFrame({"pay": pay.round(0), "age": rng.normal(45, 9, 3000).round(1)})

    def pile(d):
        out = sweep(d, rng=np.random.default_rng(0), replicas=199)
        return next(f for f in out.findings if f.test.kind == "pile")

    f = pile(df)
    assert f.headline == "Rows pile up just below pay = 40,000" and f.grade == "moderate"
    f = pile(df.assign(grant=(df["pay"] <= 40_000).astype(int)))
    assert f.grade == "strong" and "That is exactly where grant switches." in f.sentence


def test_zero_and_round_values_explain_no_pile():
    """Three in ten people have no savings and many work 40 hours. Values are written that way, and
    nobody responds to anything. Yet "Rows pile up at savings = 0" was strong evidence, because
    zero is where a column changes its sign. That is a reason for an outcome that jumps there,
    such as the vote after a won election, but not for a pile."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({
        "savings": np.where(rng.random(n) < 0.3, 0, rng.normal(5, 40, n)).round(1),
        "hours": np.where(rng.random(n) < 0.3, 40, rng.normal(38, 9, n)).round(1),
        "age": rng.normal(45, 9, n).round(1)})

    def piles(**named):
        out = sweep(df, rng=np.random.default_rng(0), replicas=199, **named)
        return {f.test.running: f for f in out.findings if f.test.kind == "pile"}

    blind = piles()
    assert {k: f.grade for k, f in blind.items()} == {"savings": "weak", "hours": "weak"}
    assert all(_checks(f)["known rule"].passed is False for f in blind.values())
    assert "changes its sign" not in blind["savings"].sentence
    told = piles(at=[("savings", 0, "debts are taxed"),
                     ("hours", 40, "overtime is paid from here")])
    assert {k: f.grade for k, f in told.items()} == {"savings": "strong", "hours": "strong"}


def test_a_jump_in_the_number_of_rows_asks_for_a_rule_as_well():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, 4000)
    df = pd.DataFrame({"x": x[(x > 43.7) | (rng.random(4000) < 0.4)].round(2)})
    f = sweep(df, rng=np.random.default_rng(0), replicas=199).findings[0]
    assert f.headline.startswith("The number of rows jumps at x = 43.")
    assert _checks(f)["known rule"].passed is None and f.grade == "moderate"


def test_a_switch_without_an_effect_is_reported_as_the_switch_it_is():
    out = sweep(_aid(gain=0.0), rng=np.random.default_rng(1), replicas=199)
    assert [f.test.target for f in out.findings if f.grade != "weak"] == ["aid"]


def test_monthly_series_that_drift_are_not_findings_about_each_other():
    """Before blocks of months and a fixed calendar, 22% of such tables reported one."""
    reported = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t = np.arange(96)
        df = pd.DataFrame({"month": pd.date_range("2013-01-01", periods=96, freq="MS"),
                           "sales": 200 + 1.2 * t + 15 * rng.normal(size=96),
                           "rate": 50 + np.cumsum(rng.normal(size=96)),
                           "staff": 40 + 6 / (1 + np.exp(-(t - 50) / 12)) + rng.normal(size=96)})
        out = sweep(df, rng=rng, replicas=99, designs=["rd", "density"])
        reported += any(f.grade != "weak" for f in out.findings)
    assert reported <= 2


def test_the_reason_is_looked_up_even_when_only_the_outcome_is_asked_for():
    rng = np.random.default_rng(8)
    n = 3000
    score = rng.uniform(0, 100, n)
    grant = (score >= 55) & (rng.random(n) < 0.7)
    df = pd.DataFrame({"score": score, "grant": grant * 1, "age": rng.normal(40, 9, n),
                       "income": rng.normal(30, 5, n), "height": rng.normal(170, 9, n),
                       "weight": rng.normal(70, 9, n), "saved": 5.0 * grant + rng.normal(0, 4, n)})
    out = sweep(df, targets=["saved"], replicas=199)
    assert set(out.tests[out.tests.stage == "search"].target) == {"saved"}
    (lead,) = out.findings
    assert lead.test.target == "saved" and "grant goes from 0%" in lead.sentence
    assert next(c for c in lead.checks if c.name == "other columns").passed
    assert sweep(df, targets=["age"], replicas=199).findings == []
    with pytest.raises(ValueError, match="no usable column named 'wealth'"):
        sweep(df, targets=["wealth"])


@pytest.mark.parametrize("seed", [1, 2])
def test_only_a_date_that_somebody_named_is_called_named(seed):
    """Several columns break in the same states; any of them may lead the finding."""
    rng = np.random.default_rng(seed)
    unit, year = (g.ravel() for g in np.meshgrid(np.arange(20), np.arange(1970, 2005)))
    hit = np.isin(unit, (3, 7)) & (year >= 1987)
    df = pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": year,
                       **{k: 10 + unit / 5 + s * hit + rng.normal(0, 1, unit.size)
                          for k, s in (("a", 4), ("b", 3), ("c", 3.5))}})
    (lead,) = sweep(df, replicas=99, designs=["did"]).findings
    assert lead.test.group == "state = S03 or S07" and "named in advance" not in lead.sentence
    named = sweep(df, replicas=99, designs=["did"], search=False, at=[("year", 1987, "a law")])
    assert "That is the point named in advance: a law." in named.findings[0].sentence


def test_a_date_written_as_a_number_begins_with_the_reading_of_that_month():
    """July 2012 is 2012.5 to many, but 1 July is 2012.4973 in the table."""
    month = pd.date_range("2010-01-01", periods=60, freq="MS")
    y = 5.0 * (np.arange(60) >= 30) + np.random.default_rng(1).normal(size=60)
    df = pd.DataFrame({"month": month.strftime("%Y-%m-%d"), "y": y})
    tests = [sweep(df, rng=np.random.default_rng(0), search=False, designs=["its"],
                   at=[("month", july, "a law")]).tests for july in (2012.5, "2012-07-01")]
    pd.testing.assert_frame_equal(*tests)


def test_a_table_typed_by_the_caller_is_used_as_it_is():
    """Whoever knows that a column is a clock can say so before the sweep."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"step": np.arange(120.0), "y": rng.normal(size=120)})
    table = build_table(df)
    assert table["step"].kind == "numeric"
    table.variables = [replace(v, kind="time") if v.key == "step" else v for v in table.variables]
    asked = dict(rng=rng, at=[("step", 60.0, "")], search=False, designs=("rd", "its"))
    assert set(sweep(df, **asked).tests.design) == {"rd"}
    assert set(sweep(table, **asked).tests.design) == {"its"}


def test_two_columns_that_break_at_once_need_not_have_moved_for_the_same_rows():
    """In one month open releases became common everywhere, and only companies stopped to say how
    large their models are. The first break is the clearer one and has no comparison group; the
    second one has: universities, whose names share cells with those of companies."""
    rng = np.random.default_rng(1)
    n = 2000
    day = pd.Timestamp("2016-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 3285, n)), unit="D")
    late = day >= "2022-12-01"
    sector = rng.choice(["Industry", "Academia", "Industry,Academia", "Government"], n,
                        p=[0.5, 0.25, 0.15, 0.1])
    secret = rng.random(n) < np.where(sector == "Industry", 0.2 + 0.45 * late, 0.2)
    df = pd.DataFrame({
        "published": day.date, "sector": sector, "open": (rng.random(n) < 0.2 + 0.6 * late) * 1,
        "size": np.where(secret, np.nan, np.exp(rng.normal(3, 1, n)))})
    out = sweep(df, rng=np.random.default_rng(0), workers=1)
    found = {f.test.target: f for f in out.findings if f.grade != "weak" or f.news}
    assert found["open"].test.design == "its"
    size = found["size is reported"]
    assert size.test.design == "did" and size.test.group.startswith("sector = Industry")
    assert -0.6 < size.effect.estimate < -0.25  # all with a company in them, or those alone
    assert size.test.cutoff_ci[0] <= 2022.917 <= size.test.cutoff_ci[1]
    assert "2022, " in size.headline and size.headline.endswith("the others")


def test_what_somebody_asked_about_comes_first():
    rng, i = np.random.default_rng(0), np.arange(600)
    df = pd.DataFrame({"day": pd.date_range("2020-01-01", periods=600, freq="D"),
                       "visits": 50 + 4 * (i >= 200) + rng.normal(0, 3, 600),
                       "calls": 80 + 30 * (i >= 400) + rng.normal(0, 3, 600)})
    first, second = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=99,
                          at=[("day", "2020-07-19", "a law")]).findings
    assert (first.test.label, first.test.target, second.test.target) == ("a law", "visits", "calls")
    assert first.grade == second.grade and second.test.p_value < first.test.p_value
