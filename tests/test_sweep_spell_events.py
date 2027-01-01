"""Changes that end again in whole sweeps: found blind, named by people, and never told as lasting."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, failed_tests, plan
from natex.sweep.figures import lead_figure
from natex.sweep.runner import sweep
from natex.sweep.spell_events import (
    CLEARER,
    asked_again,
    began,
    best_shape,
    both_ends,
    ended_again,
    known_again,
    named_stretch,
    once_more,
    same_spell,
    together,
    told_once_more,
    what_lasts,
)

LOCKDOWN = ("2020-03-16", "2020-05-31")
REPORTED = ("strong", "moderate")


def _visits(seed=0, n=2400, wait=9.0, only=None, rush=0.0, during=LOCKDOWN, later=0.0):
    """Visits to four towns in four years. While it is on, people wait longer, everywhere or in one
    town ``only``, or more of them come. ``later``: what stays from 2019 on."""
    rng = np.random.default_rng(seed)
    first, a, b = pd.Timestamp("2018-01-01"), *map(pd.Timestamp, during)
    more = int(rush * n * ((b - a).days + 1) / 1461)
    day = np.r_[rng.integers(0, 1461, n), rng.integers((a - first).days, (b - first).days + 1, more)]
    date = first + pd.to_timedelta(day, unit="D")
    town = rng.choice(["Ash", "Birch", "Cedar", "Dale"], date.size)
    on = (date >= a) & (date <= b) & (True if only is None else town == only)
    minutes = 20 + rng.gamma(4, 3, date.size) + wait * on + later * (date.year >= 2019)
    return pd.DataFrame({"date": date.strftime("%Y-%m-%d"), "town": town,
                         "minutes": np.round(minutes, 1),
                         "cost": np.round(3 * minutes + rng.normal(0, 12, date.size), 1),
                         "age": rng.integers(1, 95, date.size)})


def _swept(df, *designs, seed=0, **more):
    return sweep(df, rng=np.random.default_rng(seed), replicas=99, rows="visits",
                 designs=list(designs) or None, **more)


def _told(result):
    return [f for f in result.findings if f.grade in REPORTED]


@pytest.fixture(scope="module")
def everywhere():
    return _swept(_visits(), "its")


def test_a_lockdown_is_told_with_both_of_its_ends(everywhere):
    f, = _told(everywhere)
    t = f.test
    assert (t.kind, t.design, f.grade) == ("spell", "its", "moderate")
    assert abs(t.cutoff - 2020.205) < 0.02 and abs(t.end - 2020.415) < 0.02
    assert f.headline.startswith("A temporary rise in ") and " from 2020-03-" in f.headline
    e, = everywhere.events  # both columns are of one event and not two of them
    assert {"minutes", "cost"} == {m.target for m in e.members}
    assert f.also and f.also[0].startswith("A temporary rise in ")


def test_what_ended_is_not_told_as_lasting():
    """Three quarters of a year at another level and three months after it: a jump fits as well,
    and before it was told as a rise from January 2021 on."""
    out = _swept(_visits(during=("2021-01-01", "2021-09-30"), wait=6.0), "its")
    tests = out.tests[out.tests.target.isin(["minutes", "cost"])]
    assert ((tests.kind == "jump") & (tests.q_value <= 0.05)).any()
    assert {f.test.kind for f in out.findings} == {"spell"}
    f, = _told(out)
    assert "from 2021-01-0" in f.headline and "to 2021-09-" in f.headline
    note, = [n for n in out.notes if "ended again" in n]
    assert "only listed in tests.csv" in note


def test_a_change_in_one_town_only():
    f, = _told(_swept(_visits(only="Ash", wait=12.0), "its", "did"))
    assert (f.test.kind, f.test.design, f.grade) == ("spell", "did", "strong")
    assert f.headline.startswith("A temporary rise in ")
    assert " for Ash from 2020-03-" in f.headline and f.headline.endswith(
        ", but not for the others")


def test_the_rows_of_one_month():
    df = _visits(wait=0.0, rush=1.8, during=("2019-09-01", "2019-09-30"))
    f, = _told(_swept(df, "arrivals"))
    assert (f.test.kind, f.grade) == ("spell", "moderate")
    assert f.headline == "A temporary rise in the number of visits in Sep 2019"


def test_a_change_that_lasts_stays_one():
    out = _swept(_visits(wait=0.0, later=6.0), "its")
    f, = _told(out)
    assert f.test.kind == "jump" and abs(f.test.cutoff - 2019) < 0.05
    assert not any("ended again" in n for n in out.notes)


def test_a_change_that_lasts_next_to_one_that_ended():
    """Both are told, and the lasting one is dated and measured without the time of the other."""
    out = _swept(_visits(wait=12.0, later=8.0), "its")
    brief, last = sorted(_told(out), key=lambda f: f.test.kind, reverse=True)
    assert (brief.test.kind, last.test.kind) == ("spell", "jump")
    assert brief.headline.endswith("from 2020-03-15 to 2020-05-30")
    assert last.headline == f"A jump in {last.test.target} in Jan 2019"
    size = {"minutes": 8, "cost": 24}[last.test.target]
    assert last.effect.ci[0] < size < last.effect.ci[1] and last.test.without is not None
    assert last.sentence.endswith("The values from 2020-03-15 to 2020-05-30 are left out: they stand "
                                  "out from what came before and after.")
    assert out.describe(last)["test"]["without"] == last.test.without


def test_a_change_that_ended_does_not_hide_one_that_lasts():
    """With the lockdown in it the series scatters so much that nothing else in it is clear."""
    out = _swept(_visits(rush=1.6, wait=9.0, later=6.0), "its")
    first = out.tests[(out.tests.stage == "search") & (out.tests.kind == "jump")]
    assert first.q_value.min() > 0.05
    brief, last = sorted(_told(out), key=lambda f: f.test.kind, reverse=True)
    assert last.test.kind == "jump" and last.headline.endswith("in Jan 2019")
    assert last.test.without == ((brief.test.cutoff, brief.test.end),)
    assert {m.target for m in next(e for e in out.events if e.lead.kind == "jump").members} == {
        "cost", "minutes"}
    asked = out.tests[out.tests.stage == "again"]
    assert set(asked.kind) == {"jump", "kink", "spell"} and last.test.without in set(asked.without)
    assert not any("ended again" in n for n in out.notes)


def _twice(seed, one, two):
    """Two lockdowns, the second one in January 2021."""
    first = _visits(seed=seed, wait=one)
    second = _visits(seed=seed + 1, wait=two, during=("2021-01-10", "2021-03-10"))
    return pd.concat([first[first.date < "2020-09-01"], second[second.date >= "2020-09-01"]])


def test_a_second_lockdown():
    a, b = sorted(_told(_swept(_twice(5, 9, 5), "its")), key=lambda f: f.test.cutoff)
    assert " from 2020-03-" in a.headline and " from 2021-01-" in b.headline
    later = a if a.test.without else b  # found once the other one was set aside
    assert later.sentence.endswith("are left out: they stand out from what came before and after.")
    for f, minutes in ((a, 9), (b, 5)):
        size = minutes * {"minutes": 1, "cost": 3}[f.test.target]
        assert f.effect.ci[0] < size < f.effect.ci[1]


@pytest.mark.parametrize("later, size, since", [(4, 4, "May 2015"), (-4, -4, "May 2016")])
def test_a_new_level_begins_with_what_is_left_out_next_to_it_or_after_it(later, size, since):
    """Higher still in its first year, or a rush before a lower level: the first one came with the
    time that is left out and the second one after it."""
    rng, t = np.random.default_rng(2), np.arange(96)
    df = pd.DataFrame({
        "month": pd.date_range("2012-01-01", periods=96, freq="MS").strftime("%Y-%m-%d"),
        "level": rng.normal(50, 1, 96) + 8 * ((t >= 40) & (t < 52)) + later * (t >= 52)})
    told = {f.test.kind: f for f in _swept(df, "its").findings}
    assert told["spell"].headline == "A temporary rise in level from May 2015 to Apr 2016"
    f = told["jump"]
    assert f.headline.endswith(f" in level in {since}") and f.effect.ci[0] < size < f.effect.ci[1]
    assert f.sentence.endswith("The values from May 2015 to Apr 2016 are left out: they stand "
                               "out from what came before and after.")


def test_one_month_that_stands_out_does_not_hide_what_lasts():
    """Registrations double when a rule is announced, and in the month of its deadline there are
    ten times as many. Nobody knows how much a month can vary, so the rush is no event here. What
    lasts is, and the rush must not make it look larger."""
    rng = np.random.default_rng(1)
    level = np.where(np.arange(120) < 60, 200, 500) * np.exp(rng.normal(0, 0.15, 120))
    level[63] = 4000
    df = pd.DataFrame({"month": pd.date_range("2001-01-01", periods=120, freq="MS"),
                       "registered": level.round()})
    f, = _told(sweep(df, rng=np.random.default_rng(1), replicas=99, rows="months"))
    assert f.test.kind == "jump" and "in Jan 2006" in f.headline
    assert f.sentence.endswith("The values in Apr 2006 are left out: they stand out from "
                               "what came before and after.")
    assert 350 < f.effect.levels[1] < 600


def test_a_column_that_follows_has_one_odd_month_of_its_own():
    """It changes where another column does, and what it changes by is measured without the month
    that stood out long before."""
    rng, t = np.random.default_rng(1), np.arange(96)
    df = pd.DataFrame({
        "month": pd.date_range("2012-01-01", periods=96, freq="MS").strftime("%Y-%m-%d"),
        "price": rng.normal(size=96) + 6 * (t >= 60),
        "demand": rng.normal(size=96) + 1.6 * (t >= 60) + 15 * (t == 30)})
    result = _swept(df)
    follows = result.tests[(result.tests.stage == "linked") & (result.tests.target == "demand")]
    assert follows.p_value.min() < 0.05
    f, = _told(result)
    assert f.headline.startswith("A jump in price") and "demand" in " ".join(f.also)


def test_more_rows_from_a_month_on_and_a_rush_in_between():
    rng = np.random.default_rng(4)
    rate = np.where(np.arange(96) < 40, 20, 34)
    rate[50] = 160
    month = np.repeat(pd.date_range("2012-01-01", periods=96, freq="MS"), rng.poisson(rate))
    df = pd.DataFrame({"filed": month + pd.to_timedelta(rng.integers(0, 28, month.size), "D")})
    rush, last = sorted(_told(_swept(df, "arrivals")), key=lambda f: f.test.kind, reverse=True)
    assert rush.headline == "A temporary rise in the number of visits in Mar 2016"
    assert last.headline.startswith("The number of visits jumps in ") and "2015" in last.headline
    assert last.sentence.endswith("Visits in Mar 2016 are left out: they stand out from "
                                  "what came before and after.")
    assert last.effect.levels[1] == pytest.approx(34, abs=6)
    assert np.isnan(last.evidence["counts"]).sum() == 1


def test_two_lockdowns_that_are_alike():
    """Each of them is noise to the other one, so no test of all the time shows either of them."""
    out = _swept(_twice(3, 9, 9), "its")
    first = out.tests[(out.tests.stage == "search") & (out.tests.kind == "spell")]
    assert first.q_value.min() > 0.05
    a, b = sorted(_told(out), key=lambda f: f.test.cutoff)
    assert a.headline.endswith(" from 2020-03-16 to 2020-05-31")
    assert b.headline.endswith(" from 2021-01-11 to 2021-03-11")
    assert a.test.without == ((b.test.cutoff, b.test.end),)
    assert b.test.without == ((a.test.cutoff, a.test.end),)
    for _, pair in out.tests[(out.tests.stage == "again") & (out.tests.p_value < 0.01)
                             ].groupby("target"):
        assert len(pair) == 2 and pair.p_value.nunique() == 1  # the less certain one counts
    assert a.sentence.endswith("The values from 2021-01-11 to 2021-03-11 are left out: they stand "
                               "out from what came before and after.")
    for f in (a, b):
        assert f.effect.ci[0] < 9 * {"minutes": 1, "cost": 3}[f.test.target] < f.effect.ci[1]


@pytest.mark.parametrize("seed", [4, 5])
def test_three_months_with_more_rows(seed):
    """Three times as many in each: the more alike they are, the better they hide each other."""
    rng = np.random.default_rng(seed)
    rate = np.full(96, 25.0)
    rate[[20, 47, 75]] = 75
    month = np.repeat(pd.date_range("2012-01-01", periods=96, freq="MS"), rng.poisson(rate))
    df = pd.DataFrame({"filed": month + pd.to_timedelta(rng.integers(0, 28, month.size), "D")})
    told = sorted(_told(_swept(df, "arrivals")), key=lambda f: f.test.cutoff)
    assert [f.headline.removeprefix("A temporary rise in the number of visits in ") for f in told
            ] == ["Sep 2013", "Dec 2015", "Apr 2018"]
    assert told[0].sentence.endswith("Visits in Dec 2015 and in Apr 2018 are left out: they stand "
                                     "out from what came before and after.")


def test_nothing_is_told_without_a_change():
    assert not _told(_swept(_visits(wait=0.0), "its", "arrivals"))


# ---------------------------------------------------------------------------------------
# which shape a series has
# ---------------------------------------------------------------------------------------


def _answer(kind, cutoff, end=np.nan, *, gain=30.0, p=1e-4, target="cost"):
    """A made-up answer about one series, with a month of doubt about when it began."""
    t = failed_tests(Job("its", "date", (target,)), "")[0]
    return replace(t, kind=kind, cutoff=cutoff, end=end, gain=gain, p_value=p, q_value=p,
                   cutoff_ci=(cutoff - 0.04, cutoff + 0.04), reason=None)


def test_a_lasting_change_goes_if_the_series_only_was_different_for_a_while():
    spell = _answer("spell", 2020.2, 2020.4)
    tests = [_answer("jump", 2020.22, gain=20), _answer("kink", 2020.4, gain=20),
             _answer("jump", 2020.2, gain=20, target="minutes")]
    assert ended_again(tests, [spell], lambda t, o: replace(t, p_value=0.4)) == {0: None, 1: None}
    assert ended_again(tests, [spell]) == {0: None, 1: None}
    assert ended_again(tests, [replace(spell, p_value=np.nan, gain=np.nan)]) == {}


def test_what_lasts_is_asked_for_without_the_time_of_what_ended():
    """A deadline brought a rush, and since a year before it the level was another one."""
    def again(t, o):
        return replace(t, cutoff=2019.0, p_value=0.002, q_value=np.nan,
                       without=((o.cutoff, o.end),))

    left = ended_again([_answer("jump", 2020.22, gain=20)], [_answer("spell", 2020.2, 2020.4)],
                       again)[0]
    assert (left.cutoff, left.without) == (2019.0, ((2020.2, 2020.4),))
    assert left.p_value == left.q_value == 0.002 and left.clear  # the less certain one of both
    assert ended_again([left], [_answer("spell", 2020.2, 2020.4)], again) == {}  # asked once


def test_which_end_of_the_time_that_is_left_out_a_lasting_change_has():
    """The one that describes all values better."""
    other, near = (2016.0, 2016.5), (2020.2, 2020.4)
    t = replace(_answer("jump", 2020.4, gain=20), gap=(2020.19, 2020.4), without=(other, near),
                cutoff_ci=(2020.1, 2020.5))

    def ask(jobs):
        asked.extend(jobs)
        return [replace(_answer("jump", j.at, gain=g), gap=(j.at - 0.01, j.at))
                for j, g in zip(jobs, gains, strict=True)]

    for gains, since in (((12, 9), 2020.2), ((9, 12), 2020.4), ((np.nan, 12), 2020.4)):
        asked: list[Job] = []
        new = began(t, ask)
        assert new.cutoff == since and [(j.at, j.without, j.kinds) for j in asked] == [
            (2020.2, (other,), ("jump",)), (2020.4, (other,), ("jump",))]
        assert (new.gap[1], new.cutoff_ci) == (since, (2020.1, 2020.5))
    # a change at another time, and one that ended
    far = replace(t, cutoff=2018.0, gap=(2017.99, 2018.0))
    assert began(far, None) is far and began(replace(t, kind="spell"), None).kind == "spell"


def test_nothing_is_left_out_for_what_may_be_chance():
    """A level that is higher still in its first months, but not clearly so. As long as the lasting
    change is there without these months as well, it stays as it is."""
    def told(t, o):
        places.clear()
        new = what_lasts(t, o, asked, None)
        return new.cutoff, new.without, new.p_value

    def asked(at):
        places.append(at)
        new = _answer("jump", 2016.0 if at is None else at, gain=15, p=2e-3 if at is None else fixed)
        return replace(new, without=((2020.2, 2020.4),), gap=(new.cutoff - 0.01, new.cutoff))

    places: list[float | None] = []
    jump, fixed = _answer("jump", 2020.2, gain=20), 1e-3
    first = _answer("spell", 2020.2, 2020.4, gain=40, p=0.3)
    assert (told(jump, first), places) == ((2020.2, None, 1e-3), [2020.4])
    assert told(replace(jump, label="a law"), first) == (2020.2, None, 1e-3)
    far = replace(jump, cutoff=2018.0)
    assert (told(far, first), places) == ((2018.0, None, 1e-3), [2018.0])
    # without these months it is not there: they were all of it
    fixed, gone = 0.4, ((2020.2, 2020.4),)
    assert (told(jump, first), places) == ((2016.0, gone, 2e-3), [2020.4, None])
    # one odd period may be anything, and a clear change is an event of its own
    fixed = 1e-3
    assert (told(jump, replace(first, p_value=1.0)), places) == ((2016.0, gone, 2e-3), [None])
    clear = replace(first, p_value=1e-4, q_value=1e-4)
    assert (told(replace(jump, label="a law"), clear), places) == ((2020.2, gone, 1e-3), [2020.2])


def test_every_series_with_a_clear_temporary_change_is_asked_once_more():
    a, b = _answer("spell", 2020.2, 2020.4), _answer("spell", 2020.2, 2020.4, target="minutes")
    odd = _answer("spell", 2020.2, 2020.3, target="age", p=0.6)
    second = replace(b, cutoff=2018.0, end=2018.3, without=((2020.2, 2020.41),))
    jobs = once_more([a, b, second, odd, _answer("jump", 2020.2)])
    assert [(j.targets, j.without) for j in jobs] == [
        (("cost",), ((2020.2, 2020.4),)), (("minutes",), ((2018.0, 2018.3), (2020.2, 2020.41)))]
    assert jobs[0].kinds == ("jump", "kink", "spell")


def test_what_is_left_of_a_temporary_change_is_no_second_one():
    """Its first days, or a level that takes a month to come back."""
    def answer(first, end, **more):
        return replace(_answer("spell", first, end, **more), without=((2020.2, 2020.4),))

    alone, flank, both, near = (answer(2021.0, 2021.1), answer(2020.4, 2020.5),
                                answer(2020.1, 2020.5), answer(2020.0, 2020.15))
    for t, told in ((alone, [alone]), (flank, []), (both, []), (near, [])):
        assert told_once_more([t], lambda *_: False) == (told, [])
    # and what seems to last then can be that second one, or what is left of the first
    jump = replace(_answer("jump", 2021.0, gain=20), without=((2020.2, 2020.4),))
    assert told_once_more([jump, alone], lambda *_: False)[0] == [alone]
    assert told_once_more([jump, flank], lambda *_: False)[0] == []
    assert told_once_more([jump, replace(alone, p_value=0.3, q_value=0.3, gain=1.0)],
                          lambda *_: False)[0] == [jump]


def test_the_time_between_two_lockdowns_is_no_drop():
    long = replace(_answer("spell", 2020.2, 2021.2), without=((2020.4, 2021.0),))
    asked = []
    told, none = told_once_more([long], lambda *both: asked.append(both) or True)
    assert told == [long] and [(t.cutoff, t.end) for t in none] == [(2020.4, 2021.0)]
    assert asked == [(long, none[0])]


class _Series:
    """Stands for a series with some ``events``, (first value, first value after it) -> how clear
    each one is, by the number of the others that are still in the data."""

    def __init__(self, events, lasting=None):
        self.events, self.lasting, self.asked = events, lasting, []

    def __call__(self, jobs):
        out = []
        for job in jobs:
            self.asked.append(job.without)
            left = [e for e in self.events if e not in (job.without or ())]
            p = [self.events[e][len(left) - 1] for e in left]
            best = min(zip(p, left), default=(1.0, (2010.0, 2010.1)))
            out.append(replace(_answer("spell", *best[1], p=best[0], gain=30 * (best[0] < 1)),
                               without=job.without))
            if self.lasting and "jump" in job.kinds:
                out.append(replace(_answer("jump", 2016.0, gain=20, p=self.lasting[len(left)]),
                                   without=job.without))
        return out


A, B, C = (2012.0, 2012.2), (2015.0, 2015.2), (2018.0, 2018.2)


@pytest.mark.parametrize("events, told", [
    ({A: (1e-5, 0.03), B: (1e-4, 0.04)}, {A: (B,), B: (A,)}),
    ({A: (1e-5, 0.03, 0.08), B: (1e-5, 0.07, 0.3), C: (1e-4, 0.2, 0.4)},
     {A: (B, C), B: (A, C), C: (A, B)}),
    # the second one is clear while the third one still hides the first one
    ({A: (1e-5, 0.12, 0.5), B: (1e-5, 0.03, 0.6), C: (1e-4, 0.3, 0.7)},
     {A: (B, C), B: (A, C), C: (A, B)}),
    # no third one, and no second one
    ({A: (1e-5, 1e-3, 0.03), B: (1e-5, 1e-3, 0.04), C: (0.2, 0.3, 0.4)}, {A: (B,), B: (A,)}),
    ({A: (0.02, 0.03), B: (0.2, 0.3)}, {}),
    ({A: (0.03,)}, {}),
    ({A: (1.0, 1.0), B: (1e-5, 1.0)}, {}),  # nothing says that there is anything
])
def test_temporary_changes_that_hide_each_other(events, told):
    ask = _Series(events)
    first = replace(ask([Job("its", "date", ("cost",))])[0], q_value=0.5)
    found = [t for t in together([first], ask, lambda *_: False) if t.clear]
    assert {(t.cutoff, t.end): t.without for t in found} == told
    assert len({t.p_value for t in found}) <= 1 and all(t.p_value <= 1e-3 for t in found)


def test_one_of_two_that_is_not_clear_without_the_other_one():
    ask = _Series({A: (0.2, 0.01), B: (1e-5, 0.02)})
    first = replace(ask([Job("its", "date", ("cost",))])[0], q_value=0.5)
    pair = together([first], ask, lambda *_: False)
    assert [(t.p_value, t.clear) for t in pair] == [(0.2, False)] * 2


def test_every_series_counts_in_the_search_for_what_is_hidden():
    ask = _Series({A: (1e-3, 0.03), B: (1e-3, 0.04)})
    first = replace(ask([Job("its", "date", ("cost",))])[0], q_value=0.5)
    others = [_answer("spell", *A, target=f"c{k}", p=1.0) for k in range(99)]
    pair = together([first, *others], ask, lambda *_: False)
    assert [round(t.q_value, 6) for t in pair] == [0.1, 0.1] and not any(t.clear for t in pair)
    assert ask.asked == [None, (A,), (B,)]  # and of those only one is asked for more


def test_the_usual_level_between_two_changes_that_hide_each_other():
    long, between = (2012.0, 2016.0), (2013.0, 2015.0)

    def ask(jobs):
        return [replace(_answer("spell", *(between if j.without is None else long),
                                p=0.03 if j.without is None else 1e-5), without=j.without)
                for j in jobs]

    first = replace(ask([Job("its", "date", ("cost",))])[0], q_value=0.5)
    t, = together([first], ask, lambda *_: True)
    assert ((t.cutoff, t.end), t.without) == (long, (between,)) and t.clear
    assert together([first], ask, lambda *_: False) == []


def test_a_series_is_asked_until_nothing_else_ended():
    """And what lasts is told only once nothing is in its way."""
    ask = _Series({A: (1e-6, 1e-6, 1e-6), B: (1e-5, 1e-5, 0.3), C: (1e-4, 0.3, 0.4)},
                  lasting=(1e-3, 1e-3, 0.04, 0.2))
    searched = ask([Job("its", "date", ("cost",))])
    found = [t for t in searched if t.clear]
    answers, told, none = asked_again(found, searched, ask, lambda *_: False)
    assert [(t.kind, t.cutoff, t.without) for t in told] == [
        ("spell", 2015.0, (A,)), ("spell", 2018.0, (A, B)), ("jump", 2016.0, (A, B, C))]
    assert ask.asked == [None, (A,), (A, B), (A, B, C)] and not none and len(answers) == 6


def test_a_temporary_change_that_is_not_clear_must_describe_the_series_better_by_far():
    """One month that stands out, where nobody knows how much a month can vary."""
    jump = _answer("jump", 2020.2, gain=20)
    for more, gone in ((CLEARER - 1, {}), (CLEARER + 1, {0: None})):
        odd = _answer("spell", 2020.2, 2020.28, gain=20 + more, p=1.0)
        assert ended_again([jump], [odd]) == gone
    # a bend that is worse than the jump of the same series is no reason to doubt the jump
    bend = _answer("kink", 2020.4, gain=10)
    assert ended_again([bend, jump], [replace(odd, gain=19)]) == {}


def test_the_shape_is_the_one_that_describes_the_series_best():
    """A small p-value says that something happened, not that it had this shape."""
    jump, bend = _answer("jump", 2020.2, gain=12, p=1e-3), _answer("kink", 2020.1, gain=9, p=1e-5)
    assert best_shape([bend, jump]) is jump
    assert best_shape([bend, replace(jump, gain=np.nan)]) is bend


def test_two_temporary_changes_are_one_if_they_share_most_of_their_time():
    a, b = _answer("spell", 2020.2, 2020.4), _answer("spell", 2020.25, 2020.42)
    assert same_spell(a, b) and same_spell(b, a)
    assert not same_spell(a, _answer("spell", 2020.35, 2020.6))
    assert not same_spell(a, _answer("jump", 2020.2))


# ---------------------------------------------------------------------------------------
# both ends are known in advance
# ---------------------------------------------------------------------------------------


def test_a_stretch_that_somebody_names():
    df = _visits(wait=4.0)
    at = [("date", LOCKDOWN, "first lockdown")]
    f, *rest = _told(_swept(df, "its", at=at, search=False))
    assert not rest and f.test.kind == "spell" and f.test.label == "first lockdown"
    assert f.headline.endswith(" from 2020-03-16 to 2020-05-31")
    assert f.sentence.endswith("That is the time named in advance: first lockdown.")
    # the same as text, as the command line and the plans of tables hand it on
    again = _swept(df, "its", at=[("date", "..".join(LOCKDOWN), "first lockdown")], search=False)
    assert [g.sentence for g in _told(again)] == [f.sentence]


def test_two_stretches_that_somebody_names():
    """Each of them is asked without the time of the other one, which is known as well."""
    at = [("date", LOCKDOWN, "first"), ("date", ("2021-01-10", "2021-03-10"), "second")]
    out = _swept(_twice(3, 9, 4), "its", at=at)
    a, b = sorted(_told(out), key=lambda f: f.test.cutoff)
    for f, other, name in ((a, b, "first"), (b, a, "second")):
        assert f.test.without == ((other.test.cutoff, other.test.end),)
        assert " are left out: that time may have been different too. " in f.sentence
        assert f.sentence.endswith(f"That is the time named in advance: {name}.")


def test_a_stretch_next_to_one_that_nobody_named():
    """The other one is larger. It hid the one that was asked for, and is told as well."""
    out = _swept(_twice(3, 9, 4), "its", at=[("date", ("2021-01-10", "2021-03-10"), "second")])
    a, b = sorted(_told(out), key=lambda f: f.test.cutoff)
    assert a.headline.endswith(" from 2020-03-16 to 2020-05-31") and a.test.label is None
    assert b.headline.endswith(" from 2021-01-10 to 2021-03-10") and b.test.label == "second"
    assert b.sentence.endswith("That is the time named in advance: second.")


def test_a_law_next_to_something_that_nobody_named():
    df = _visits(rush=1.6, wait=9.0, later=4.0)
    last, brief = sorted(_told(_swept(df, "its", at=[("date", "2019-01-01", "a law")])),
                         key=lambda f: f.test.kind)
    assert last.test.kind == "jump" and last.test.label == "a law"
    assert last.test.without == ((brief.test.cutoff, brief.test.end),)
    assert last.sentence.endswith("are left out: they stand out from what came before and after. That is the "
                                  "point named in advance: a law.")


def test_known_places_are_asked_again_without_what_ended_at_another_time():
    asked = []

    def ask(jobs):
        asked.extend(jobs)
        return [replace(_answer(kind, j.at, j.end or np.nan, p=1e-5), label=j.label,
                        without=j.without) for j in jobs for kind in j.kinds]

    ended = _answer("spell", 2020.2, 2020.4)
    law = [replace(_answer(k, 2018.0, p=0.2), label="a law", named=2018.0)
           for k in ("jump", "kink")]
    before = [law[0], replace(law[0], target="wage"), law[1],
              replace(ended, cutoff=2016.0, end=2016.1, label="a sale", p_value=0.2),
              replace(ended, cutoff=2020.3, end=2020.5, label="no other time", p_value=0.2)]
    after = known_again(before, [ended], ask)
    assert [(t.kind, t.label, t.p_value) for t in after] == [
        ("jump", "a law", 1e-5), ("jump", "a law", 0.2), ("kink", "a law", 1e-5),
        ("spell", "a sale", 1e-5), ("spell", "no other time", 0.2)]
    assert [(j.at, j.end, j.named) for j in asked] == [(2018.0, None, True), (2016.0, 2016.1, False)]
    assert {j.without for j in asked} == {((2020.2, 2020.4),)}
    assert known_again(before, [], ask) == before and len(asked) == 2


def test_a_column_that_applies_twice():
    df = _twice(3, 9, 4)
    day = pd.to_datetime(df.date)
    df["lockdown"] = day.between(*LOCKDOWN) | day.between("2021-01-10", "2021-03-10")
    told = [f for f in _told(_swept(df, "its")) if f.test.target in ("minutes", "cost")]
    a, b = sorted(told, key=lambda f: f.test.cutoff)
    assert a.test.without == ((b.test.cutoff, b.test.end),)
    assert b.test.without == ((a.test.cutoff, a.test.end),)
    words = " That is exactly one of the times when lockdown applies."
    assert all(f.sentence.endswith(words) for f in told)


def test_a_named_day_after_which_it_ended_again():
    """The day is right and the shape is not: before, this was a rise that lasts, or none."""
    for day, words in ((LOCKDOWN[0], "It begins at the point named in advance: a law."),
                       ("2020-06-01", "It ends at the point named in advance: a law.")):
        f, = _told(_swept(_visits(), "its", at=[("date", day, "a law")]))
        assert f.test.kind == "spell" and f.sentence.endswith(words)


def test_a_column_that_applies_only_for_a_while():
    df = _visits(wait=5.0)
    df["lockdown"] = pd.to_datetime(df.date).between(*LOCKDOWN).map({True: "yes", False: "no"})
    f, = [f for f in _told(_swept(df, "its")) if f.test.target in ("minutes", "cost")]
    assert f.test.kind == "spell"
    assert f.sentence.endswith("That is exactly as long as lockdown applies.")
    assert f.headline.endswith(" from 2020-03-16 to 2020-05-30")  # the last day with a visit


@pytest.mark.parametrize("value, ends", [
    (("2020-03-16", "2020-05-31"), ("2020-03-16", "2020-05-31")),
    ("2020-03-16..2020-05-31", ("2020-03-16", "2020-05-31")),
    (" 1990 .. 1993 ", ("1990", "1993")),
    ([1990, 1993], (1990, 1993)),
    ("2020-03-16", None), (3.5, None), ("3.5", None), (("2020",), None),
])
def test_two_values_are_a_stretch(value, ends):
    assert both_ends(value) == ends


@pytest.mark.parametrize("value", [("a", "b", "c"), "2020..", "..2020", "2019..2020..2021"])
def test_what_is_neither_a_value_nor_a_stretch(value):
    with pytest.raises(ValueError, match="one value or the first and the last"):
        both_ends(value)


@pytest.mark.parametrize("first, last, days", [
    ("2020-03-16", "2020-05-31", ("2020-03-16", "2020-06-01")),
    ("2020-03", "2020-05", ("2020-03-01", "2020-06-01")),
    ("Mar 2020", "May 2020", ("2020-03-01", "2020-06-01")),
    ("2019", "2020", ("2019-01-01", "2021-01-01")),
    ("2020-Q2", "2020-Q2", ("2020-04-01", "2020-07-01")),
])
def test_the_last_day_belongs_to_it(first, last, days):
    v = build_table(_visits())["date"]
    a, b = dates_to_decimal_years(pd.Series(pd.to_datetime(list(days))))
    assert named_stretch(v, first, last) == pytest.approx((a, b), abs=2e-3)


def test_years_are_counted_with_the_last_one():
    df = pd.DataFrame({"year": np.arange(1960, 2020), "x": np.arange(60) % 7})
    assert named_stretch(build_table(df)["year"], 1990, 1993) == (1990, 1994)


def test_a_stretch_that_makes_no_sense():
    df = _visits()
    with pytest.raises(ValueError, match="has to end after it begins"):
        _swept(df, "its", at=[("date", LOCKDOWN[::-1], None)])
    with pytest.raises(ValueError, match="only a time can have a stretch"):
        _swept(df, "its", at=[("age", (30, 40), None)])


def test_a_named_stretch_that_cannot_be_asked_says_why():
    late = _swept(_visits(), "its", at=[("date", ("2021-10-01", "2021-12-25"), "late")],
                  search=False)
    assert not late.findings and len(late.tests)
    assert late.tests.p_value.isna().all() and late.tests.reason.astype(bool).all()
    assert "2021-10-01 to 2021-12-25 (late)" in " ".join(late.notes)
    df = _visits()
    df = df[~pd.to_datetime(df.date).between(*LOCKDOWN)]
    empty = _swept(df, "its", at=[("date", LOCKDOWN, "lockdown")], search=False)
    assert not empty.findings and len(empty.tests)
    assert empty.tests.p_value.isna().all() and empty.tests.reason.astype(bool).all()
    assert "2020-03-16 to 2020-05-31 (lockdown)" in " ".join(empty.notes)


# ---------------------------------------------------------------------------------------
# what is written down, and odd tables
# ---------------------------------------------------------------------------------------


def test_the_time_that_is_left_out_is_marked_in_the_figure(monkeypatch, tmp_path):
    """And no dot is an average of values from both sides of it."""
    plt = pytest.importorskip("matplotlib.pyplot")
    at = [("date", LOCKDOWN, "first"), ("date", ("2021-01-10", "2021-03-10"), "second")]
    out = _swept(_twice(3, 9, 4), "its", at=at, search=False)
    kept = []
    monkeypatch.setattr(plt, "close", kept.append)
    for f in _told(out):
        lead_figure(out.table, f, tmp_path)
        ax, ((first, end),) = kept[-1].axes[0], f.test.without
        note, = [t for t in ax.texts if t.get_text() == "left out"]
        assert first < note.xy[0] < end
        dots = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections if c.get_offsets(
            ).size])
        assert dots.size > 40 and not ((dots >= first) & (dots < end)).any()


def test_the_end_is_in_the_files(everywhere, tmp_path):
    everywhere.save(tmp_path)
    rows = pd.read_csv(tmp_path / "tests.csv")
    assert rows.loc[rows.kind != "spell", "end"].isna().all()
    asked = rows[(rows.kind == "spell") & rows.p_value.notna()]
    assert len(asked) and (asked.end > asked.cutoff).all()
    told = json.loads((tmp_path / "findings.json").read_text())["findings"]
    assert told[0]["test"]["end"] == pytest.approx(everywhere.findings[0].test.end)


def test_the_result_does_not_depend_on_the_number_of_workers():
    df = _visits(n=1200)
    one, two = (_swept(df, "its", "did", workers=w) for w in (1, 2))
    pd.testing.assert_frame_equal(one.tests, two.tests)
    assert [f.sentence for f in one.findings] == [f.sentence for f in two.findings]


ODD = {
    "gaps": lambda df: df.assign(minutes=df.minutes.where(np.arange(len(df)) % 3 > 0)),
    "text": lambda df: df.assign(minutes=df.minutes.map(lambda v: f" {v:,.1f} ")),
    "empty dates": lambda df: df.assign(date=df.date.where(np.arange(len(df)) % 5 > 0, "")),
    "constant": lambda df: df.assign(nothing=7, same="x"),
    "one town": lambda df: df.assign(town="Ash"),
}


@pytest.mark.parametrize("how", list(ODD))
def test_odd_tables_with_a_lockdown(how):
    told = _told(_swept(ODD[how](_visits()), "its", "did"))
    assert told and all(f.test.kind == "spell" for f in told), [f.headline for f in told]


@pytest.mark.parametrize("n", [3, 15, 45])
def test_few_rows_say_why(n):
    df = _visits(n=n)[["date", "minutes", "town"]]
    try:
        out = _swept(df, "its", "did", "arrivals")
    except ValueError as exc:
        assert str(exc)
        return
    assert not _told(out)
    if len(out.tests):
        assert (out.tests.p_value.notna() | out.tests.reason.astype(bool)).all()


def test_a_change_that_ends_is_planned_blind_and_without_a_name():
    jobs = plan(build_table(_visits()))
    assert {j.design for j in jobs if "spell" in j.kinds} == {"its", "did", "arrivals"}
