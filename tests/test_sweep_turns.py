"""Groups that are hardly ever seen in the same period: surveys in which one half of the states is
asked in even years and the other half in odd ones, and tables with a big survey now and then."""

import importlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.did import group_series, held_out_group
from natex.sweep.figures import lead_figure
from natex.sweep.findings import HALVES, TooLittle, examine
from natex.sweep.local import held_out_check
from natex.sweep.subset import subset_break

sweep = importlib.import_module("natex.sweep.runner").sweep
TOGETHER = "seen together"
STATES = ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Delaware",
          "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
          "Kentucky"]


def survey(seed: int, *, years=40, rise=5.0, at=20, turn=0, joint=()) -> pd.DataFrame:
    """Six states that are asked in even years from number ``turn`` on, and ten in odd ones; all of
    them before, and in the years ``joint``. The six change ``at`` some year."""
    rng = np.random.default_rng(seed)
    i, t = (k.ravel() for k in np.indices((16, years)))
    y = 50 + rng.normal(0, 3, 16)[i] + rng.normal(size=i.size) + rise * ((i < 6) & (t >= at))
    there = ((t % 2 == 0) == (i < 6)) | (t < turn) | np.isin(t, joint)
    return pd.DataFrame({"state": np.array(STATES)[i], "year": 1980 + t, "score": y.round(3),
                         "round": np.where(i < 6, "A", "B")})[there]


def told(d: pd.DataFrame, *, time="year", value="score", group="round = A", **kw):
    """The jump of one group that the search finds, as it is told; ``kw``: what else is known."""
    table, rng = build_table(d), np.random.default_rng(0)
    job = Job("did", time, (value,), group=group, only=("jump",))
    test = run_job(table, job, rng, replicas=99)[0]
    return examine(table, replace(test, **{"p_value": 1e-4, "q_value": 1e-3, **kw}), rng)


def check(f, name: str):
    return next((c for c in f.checks if c.name == name), None)


def test_two_groups_take_turns_if_most_periods_have_only_one_of_them():
    from natex.sweep.did import in_turns

    t = np.repeat(np.arange(20.0), 2)
    g = np.tile([0.0, 1.0], 20)
    y = np.zeros(40)
    even = (t % 2 == 0) == (g == 1)
    assert not in_turns(t, y, g) and in_turns(t[even], y[even], g[even])
    later = even | (t < 10)  # all are there in the first ten years
    assert not in_turns(t[later], y[later], g[later])
    assert in_turns(t[later], y[later], g[later], split=10.0)
    one = (g == 1) | (t < 6)  # some are never there again: that is no turn
    assert not in_turns(t[one], y[one], g[one], split=3.0)
    y[even] = np.nan
    assert in_turns(t, y, g)


def test_neighbouring_years_are_put_together_where_two_groups_take_turns():
    d = survey(0, rise=0.0)
    x, y, g = d["year"].to_numpy(float), d["score"].to_numpy(), (d["round"] == "A").to_numpy(float)
    s = group_series(x, y, g, panel=True)
    assert s.turns and s.panel and s.start.size == 20 and s.lost == 0
    s = group_series(x, y, g, panel=True, split=1991.0)  # an odd year begins on its own side
    assert 1991.0 in s.start and not ((s.start < 1991) & (s.end >= 1991)).any()
    all_there = survey(0, turn=40)
    x, y = all_there["year"].to_numpy(float), all_there["score"].to_numpy()
    s = group_series(x, y, (all_there["round"] == "A").to_numpy(float), panel=True)
    assert not s.turns and s.start.size == 40


def test_what_is_never_seen_together_is_never_strong_and_the_report_says_so():
    """"Strong" was the grade, and nobody read that no year has states of both halves."""
    f = told(survey(7))
    assert f.test.cutoff in (1999, 2000)
    assert f.grade == "moderate" and f.effect.ci[0] < 5 < f.effect.ci[1]
    assert "None of the 40 periods has rows of both, so neighbouring ones are put together." in (
        f.sentence)
    assert check(f, TOGETHER).passed is None and check(f, TOGETHER).needed
    assert check(f, TOGETHER).detail == (
        "none of the 40 periods has rows of both, and what happens to everybody in the periods of "
        "one of them looks just like this")
    seldom = told(survey(7, joint=(5, 12, 31)))
    assert "Only 3 of the 40 periods have rows of both, so" in seldom.sentence
    assert seldom.grade == "moderate"
    f = told(survey(7, turn=40))
    assert check(f, TOGETHER) is None and "of both" not in f.sentence


def test_the_years_that_have_both_halves_can_show_the_jump_alone():
    """The states take turns from 2000 on, and six of them jumped in 1994. The twenty years before
    the turn know all of them, and they would say so without the later ones."""
    d = survey(1, at=14, turn=20).drop(columns="round")
    f = sweep(d, rng=np.random.default_rng(0), designs=["subset"]).findings[0]
    assert f.grade == "strong" and f.test.cutoff == 1994
    c = check(f, TOGETHER)
    assert c.passed and c.detail.startswith(
        "only 20 of the 40 periods have rows of both, and it shows in these alone (p = ")


def clinics(seed: int) -> pd.DataFrame:
    """Six clinics report every January and ten every July. From 2008 on all winters are worse."""
    rng = np.random.default_rng(seed)
    i, k = (v.ravel() for v in np.indices((16, 40)))
    winter, year = k % 2 == 0, 1998 + k // 2
    y = 50 + rng.normal(0, 3, 16)[i] + rng.normal(size=i.size) + 4.0 * (winter & (year >= 2008))
    when = [f"{a}-{'01' if w else '07'}-01" for a, w in zip(year, winter)]
    return pd.DataFrame({"clinic": np.array(STATES)[i], "month": when, "waiting": y.round(2),
                         "round": np.where(i < 6, "A", "B")})[winter == (i < 6)]


def test_winter_against_summer_is_no_evidence_about_the_clinics_that_report_in_winter():
    """Nothing happened to the six that would not have happened to any clinic in winter. Eleven of
    twelve such tables gave a strong finding, "but not for the others"."""
    f = told(clinics(0), time="month", value="waiting")
    assert f.grade == "weak"
    c = check(f, TOGETHER)
    assert c.passed is False and c.decisive and "in other parts of the year" in c.detail
    r = sweep(clinics(1), rng=np.random.default_rng(0), designs=["subset", "did"])
    assert {f.grade for f in r.findings} <= {"weak"}


@pytest.mark.parametrize("name, x, want", [
    ("date", 2000 + np.arange(24) / 12 + 0.01, list(range(12)) * 2),
    ("month", np.arange(1.0, 25), [*range(1, 12), 0] * 2),
    ("quarter", np.arange(1.0, 25), [1, 2, 3, 0] * 6),
    ("year", np.arange(1980.0, 2004), None),
    ("wave", np.arange(1.0, 25), None),
    ("day", np.arange(1.0, 25), None),
])
def test_which_columns_tell_the_part_of_the_year(name, x, want):
    from natex.sweep.season import part_of_year

    part = part_of_year(name, x, name == "date")
    assert part is None if want is None else part.tolist() == want


def test_a_named_year_finds_the_jump_of_one_half_of_a_survey():
    """Asked by name it was "no clear jump (p = 1)", since no year has both sides: a question that
    could not be answered in that way is no answer."""
    r = sweep(survey(7), rng=np.random.default_rng(0), at=[("year", 2000, "a new law")],
              groups=["round = A"], search=False)
    f = r.findings[0]
    assert f.test.p_value < 0.001 and f.grade == "moderate" and f.test.cutoff == 2000
    assert f.headline == "A jump in score for round = A in 2000, but not for the others"
    nothing = sweep(survey(8, rise=0.0), rng=np.random.default_rng(0), groups=["round = A"],
                    at=[("year", 2000, "a new law")], search=False)
    assert nothing.tests["p_value"].min() > 0.05


def test_a_survey_that_begins_to_take_turns_keeps_its_jump():
    """All states are asked every year until 1999. Then no year after the jump has both halves:
    "computation failed: weights sum to zero", and the finding was gone."""
    f = told(survey(1, turn=20), cutoff=2000.0, gap=(1999.0, 2000.0), reason=None)
    assert f.grade == "moderate" and f.effect.ci[0] < 5 < f.effect.ci[1]
    assert "Only 20 of the 40 periods have rows of both" in f.sentence
    s = f.evidence["series"]
    assert s.turns and (s.start < 2000).sum() == 20 and (s.start >= 2000).sum() == 10


@pytest.mark.parametrize("seed", range(3))
def test_states_that_change_after_a_survey_began_to_take_turns_are_found(seed):
    """All states are asked every year until 2003, and in turns from then on. Over the whole table
    most of them have rows in most years, so it was asked year by year only, and no window of a few
    years knew half of them on both sides of the jump."""
    d = survey(seed, turn=24, at=27)
    found = subset_break(d["year"].to_numpy(float), d["score"].to_numpy(),
                         np.unique(d["state"], return_inverse=True)[1], np.random.default_rng(seed))
    assert found.p_value < 0.001 and sorted(found.moved) == [0, 1, 2, 3, 4, 5]
    assert abs(found.cutoff - 2007) <= 1 and found.together == 2


def test_a_year_missing_here_and_there_is_no_turn():
    """One in five is missing by chance: each year is looked at, as it was before, and once."""
    d = survey(5, turn=40, at=20)
    d = d[np.random.default_rng(5).random(len(d)) > 0.2]
    found = subset_break(d["year"].to_numpy(float), d["score"].to_numpy(),
                         np.unique(d["state"], return_inverse=True)[1], np.random.default_rng(5))
    assert found.p_value < 0.01 and found.cutoff == 2000 and found.together == 1


def test_a_date_without_rows_of_both_on_one_side_gets_a_reason():
    d = survey(2, turn=40)
    d = d[(d["round"] == "B") | (d["year"] >= 2000)]  # the group comes in 2000
    with pytest.raises(TooLittle, match="next to the break"):
        told(d, cutoff=2000.0, gap=(1999.0, 2000.0), reason=None)


def test_the_report_of_a_survey_that_changes_twice_is_written(tmp_path):
    """The figure asked for ten years that have both halves, and there were four. One such finding
    cost the report on all findings."""
    d = survey(0, years=50, at=17, joint=(3, 18, 30, 44), rise=4.0)
    d["score"] += 4.0 * ((d["round"] == "A") & (d["year"] >= 2013))
    pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")
    f = told(d, cutoff=1997.0, gap=(1996.0, 1997.0), between=(-np.inf, 2012.0), reason=None)
    paths = lead_figure(build_table(d), f, tmp_path, "one")
    assert paths.png.stat().st_size > 10_000


def with_big_surveys(seed: int, rare: int = 8, years: int = 40, large: int = 11) -> tuple:
    """Sixteen places; the last ``rare`` of them have rows in the years of a big survey only. The
    first four of these rise halfway."""
    rng = np.random.default_rng([seed, years, large, 33])
    big = rng.choice(years, large, replace=False)
    i, t = (k.ravel() for k in np.indices((16, years)))
    k = np.where(np.isin(t, big), 6, (i < 16 - rare).astype(int))
    i, t = np.repeat(i, k), np.repeat(t, k)
    there = (i >= 16 - rare) & (i < 20 - rare) & (t >= years // 2)
    return t, rng.normal(0, 2, 16)[i] + rng.normal(size=i.size) + 3.0 * there, i


@pytest.mark.parametrize("seed", range(4))
def test_places_that_only_a_big_survey_knows_can_change(seed):
    """A panel in which a few years have most of the rows was asked year by year. Places that have
    rows in these years only are then seen too rarely, and fell out without a word."""
    t, y, i = with_big_surveys(seed)
    found = subset_break(t, y, i, np.random.default_rng(seed))
    assert found.p_value < 0.01 and sorted(found.moved) == [8, 9, 10, 11]


def test_the_halves_of_a_short_series_are_too_little():
    """"It lies too near an end for them", the report said of a jump in the very middle."""
    rng = np.random.default_rng(1)
    year = 1985.0 + np.arange(24)
    y = rng.normal(size=24) + 6.0 * (year >= 1997)
    held = held_out_check(year, y, "jump", rng, serial=True, at=1997.0, periods=True)
    assert held.n_halves == 0 and held.short == held.drawn > 0
    d = pd.DataFrame({"year": year, "births": (50 + y).round(3)})
    f = sweep(d, rng=np.random.default_rng(0)).findings[0]
    assert check(f, HALVES).detail == "half of the data is too little to find it again"
    d = survey(3)
    held = held_out_group(d["year"].to_numpy(float), d["score"].to_numpy(),
                          (d["round"] == "A").to_numpy(float), "jump", rng, panel=True, at=2000.0)
    assert held.n_halves == 0 and held.short == held.drawn > 0
    long = np.arange(120.0)
    y = rng.normal(size=120) + 6.0 * (long >= 116)
    held = held_out_check(long, y, "jump", rng, serial=True, at=116.0, periods=True)
    assert held.n_halves == 0 and held.short == 0 < held.drawn
