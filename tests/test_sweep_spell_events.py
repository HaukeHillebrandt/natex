"""Changes that end again in whole sweeps: found blind, named by people, and never told as lasting."""

import json
from dataclasses import replace
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years, read_value
from natex.sweep.again import (
    CLEARER,
    back_after_all,
    best_story,
    ended_again,
    hide_each_other,
    look_again,
    series_of,
    strays,
)
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, _series, failed_tests, plan
from natex.sweep.figures import lead_figure
from natex.sweep.runner import sweep
from natex.sweep.spell_events import both_ends, named_stretch, same_spell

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
    assert last.headline == f"A jump in {last.test.target} on 2019-01-03"
    size = {"minutes": 8, "cost": 24}[last.test.target]
    assert last.effect.ci[0] < size < last.effect.ci[1]
    assert last.test.outside == ((brief.test.cutoff, brief.test.end),)
    assert last.sentence.endswith("The values from 2020-03-15 to 2020-05-30 are left out: what was "
                                  "different then ended again.")
    told = out.describe(last)["test"]
    assert told["outside"] == (("2020-03-15", "2020-06-01"),)  # up to the first day after it
    assert told["scanned"]["outside"] == last.test.outside


def test_a_change_that_ended_does_not_hide_one_that_lasts():
    """With the lockdown in it the series scatters so much that nothing else in it is clear: the
    first search sees where it began and where it ended, and not what happened a year before."""
    out = _swept(_visits(rush=1.6, wait=9.0, later=6.0), "its")
    first = out.tests[(out.tests.stage == "search") & (out.tests.q_value <= 0.05)]
    assert len(first) and first.cutoff.min() > 2020.1
    brief, last = sorted(_told(out), key=lambda f: f.test.kind, reverse=True)
    assert last.test.kind == "jump" and last.headline.endswith("on 2019-01-07")
    assert last.test.outside == ((brief.test.cutoff, brief.test.end),)
    assert {m.target for m in next(e for e in out.events if e.lead.kind == "jump").members} == {
        "cost", "minutes"}
    asked = out.tests[(out.tests.stage == "further") & (out.tests.kind == "jump")]
    assert (asked.q_value <= 0.05).any() and last.test.outside in set(asked.outside)


def _twice(seed, one, two):
    """Two lockdowns, the second one in January 2021."""
    first = _visits(seed=seed, wait=one)
    second = _visits(seed=seed + 1, wait=two, during=("2021-01-10", "2021-03-10"))
    return pd.concat([first[first.date < "2020-09-01"], second[second.date >= "2020-09-01"]])


def test_two_lockdowns_that_are_alike():
    """Each of them is noise to the other one, so no test of all the time shows either of them."""
    out = _swept(_twice(8, 9, 9), "its")
    first = out.tests[(out.tests.stage == "search") & (out.tests.kind == "spell")]
    assert first.q_value.min() > 0.05
    a, b = sorted(_told(out), key=lambda f: f.test.cutoff)
    assert a.headline.endswith(" from 2020-03-16 to 2020-06-02")
    assert b.headline.endswith(" from 2021-01-09 to 2021-03-10")
    assert a.test.outside == ((b.test.cutoff, b.test.end),)
    assert b.test.outside == ((a.test.cutoff, a.test.end),)
    assert "from 2021-01-09 to 2021-03-10 are left out: what was different then ended again" in (
        a.sentence)
    for f in (a, b):
        assert f.effect.ci[0] < 9 * {"minutes": 1, "cost": 3}[f.test.target] < f.effect.ci[1]


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_bends_in_the_middle_of_two_lockdowns_are_none(seed):
    """A bend in each of them fits better than nothing, and both were clear. Without the time of
    the lockdowns nothing bends."""
    told = _told(_swept(_twice(seed, 9, 9), "its"))
    assert {f.test.kind for f in told} == {"spell"}
    began = [f.test.cutoff for f in told]  # seed 3 has ten odd days in July as well, by chance
    assert all(min(abs(x - c) for c in began) < 0.02 for x in (2020.205, 2021.027))


@pytest.mark.parametrize("seed", [0, 3])
@pytest.mark.parametrize("times", [[(50, 70)], [(50, 55), (62, 67)], [(45, 48), (54, 66)]])
def test_one_long_change_is_no_two_and_two_short_ones_are_no_long_one(times, seed):
    """From the first one to the end of the second most months are unusual. What decides is whether
    the level was as usual in between, for as long as the shorter one lasted."""
    e = np.random.default_rng(seed).normal(size=160)
    for i in range(1, 160):
        e[i] += 0.3 * e[i - 1]
    y = e[40:]
    for first, end in times:
        y[first:end] += 5
    told = _told(_swept(pd.DataFrame({
        "month": pd.date_range("2010-01-01", periods=120, freq="MS"), "minutes": y}), "its"))
    assert all(f.test.kind == "spell" for f in told)
    got = sorted((round((f.test.cutoff - 2010) * 12), round((f.test.end - 2010) * 12))
                 for f in told)
    assert len(got) == len(times)
    assert all(abs(a - b) <= 1 for one, two in zip(got, times) for a, b in zip(one, two))


def test_three_months_with_more_rows():
    rng = np.random.default_rng(4)
    rate = np.full(96, 25.0)
    rate[[20, 47, 75]] = 60
    month = np.repeat(pd.date_range("2012-01-01", periods=96, freq="MS"), rng.poisson(rate))
    df = pd.DataFrame({"filed": month + pd.to_timedelta(rng.integers(0, 28, month.size), "D")})
    told = sorted(_told(_swept(df, "arrivals")), key=lambda f: f.test.cutoff)
    assert [f.headline.removeprefix("A temporary rise in the number of visits in ") for f in told
            ] == ["Sep 2013", "Dec 2015", "Apr 2018"]


def test_a_second_lockdown():
    a, b = sorted(_told(_swept(_twice(5, 9, 5), "its")), key=lambda f: f.test.cutoff)
    assert " from 2020-03-" in a.headline and " from 2021-01-" in b.headline
    for f, minutes in ((a, 9), (b, 5)):
        assert f.sentence.endswith("are left out: what was different then ended again.")
        size = minutes * {"minutes": 1, "cost": 3}[f.test.target]
        assert f.effect.ci[0] < size < f.effect.ci[1]


def test_one_month_that_stands_out_does_not_hide_what_lasts():
    """Registrations double when a rule is announced, and in the month of its deadline there are
    eight times as many. The other months say how much a month can vary. What lasts is another
    event, and the rush must not make it look larger."""
    rng = np.random.default_rng(1)
    level = np.where(np.arange(120) < 60, 200, 500) * np.exp(rng.normal(0, 0.15, 120))
    level[63] = 4000
    df = pd.DataFrame({"month": pd.date_range("2001-01-01", periods=120, freq="MS"),
                       "registered": level.round()})
    f, rush = _told(sweep(df, rng=np.random.default_rng(1), replicas=99, rows="months"))
    assert rush.headline == "A temporary rise in registered in Apr 2006"
    assert f.test.kind == "jump" and "in Jan 2006" in f.headline
    assert f.sentence.endswith("The values in Apr 2006 are left out: what was different then "
                               "ended again.")
    assert 350 < f.effect.levels[1] < 600


def test_more_rows_from_a_month_on_and_a_rush_in_between():
    rng = np.random.default_rng(3)
    rate = np.where(np.arange(96) < 40, 20, 34)
    rate[50] = 160
    month = np.repeat(pd.date_range("2012-01-01", periods=96, freq="MS"), rng.poisson(rate))
    df = pd.DataFrame({"filed": month + pd.to_timedelta(rng.integers(0, 28, month.size), "D")})
    rush, last = sorted(_told(_swept(df, "arrivals")), key=lambda f: f.test.kind, reverse=True)
    assert rush.headline == "A temporary rise in the number of visits in Mar 2016"
    assert last.headline.startswith("The number of visits jumps in ") and "2015" in last.headline
    assert last.sentence.endswith("Visits in Mar 2016 are left out: what was different then "
                                  "ended again.")
    assert last.effect.levels[1] == pytest.approx(34, abs=6)
    assert np.isnan(last.evidence["counts"]).sum() == 1


def test_nothing_is_told_without_a_change():
    assert not _told(_swept(_visits(wait=0.0), "its", "arrivals"))


def _drawn(table, f):
    """What stands in the lead figure, and its left half."""
    import matplotlib.pyplot as plt

    axes = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plt, "close", lambda fig: axes.extend(fig.axes))
        lead_figure(table, f, mkdtemp())
    return {t.get_text() for a in axes for t in a.texts}, axes[0]


def test_a_figure_says_what_was_left_out():
    """Else a hole in the data looks as if nothing was recorded then."""
    rng = np.random.default_rng(3)
    rate = np.where(np.arange(96) < 40, 20, 34)
    rate[50] = 160
    month = np.repeat(pd.date_range("2012-01-01", periods=96, freq="MS"), rng.poisson(rate))
    rows = pd.DataFrame({"filed": month + pd.to_timedelta(rng.integers(0, 28, month.size), "D")})
    town = _visits(n=4000, only="Ash", wait=12.0)
    town["minutes"] += 6 * ((town.town == "Ash") & (town.date >= "2019-01-01"))
    for df, design in ((_visits(wait=12.0, later=8.0), "its"), (rows, "arrivals"), (town, "did")):
        out = _swept(df, design)
        brief, last = sorted(_told(out), key=lambda f: f.test.kind, reverse=True)
        assert (brief.test.kind, last.test.kind) == ("spell", "jump"), design
        assert "left out" in _drawn(out.table, last)[0]
        words, _ = _drawn(out.table, brief)
        assert "breaks here too" in words and "left out" not in words


def test_no_average_is_made_of_rows_before_and_after_what_was_left_out():
    """Its dot would lie in the middle of a time from which no row was used."""
    df = _twice(3, 9, 9)
    f = _told(out := _swept(df, "its"))[0]
    (a, b), = f.test.outside
    assert not [x for x in f.evidence["course"].at if a < x < b]
    table = build_table(df)
    job = Job("its", "date", ("minutes",), outside=((a, b),))
    (_, _, _, (_, bins)), = _series(table, job)
    assert not ((bins.start < a) & (bins.end >= b)).any()
    assert "left out" in _drawn(out.table, f)[0]


# ---------------------------------------------------------------------------------------
# which shape a series has
# ---------------------------------------------------------------------------------------


def _answer(kind, cutoff, end=np.nan, *, gain=30.0, p=1e-4, target="cost"):
    """A made-up answer about one series of fortnights, and a month of doubt about when it began."""
    t = failed_tests(Job("its", "date", (target,)), "")[0]
    return replace(t, kind=kind, cutoff=cutoff, end=end, gain=gain, p_value=p, q_value=p,
                   cutoff_ci=(cutoff - 0.04, cutoff + 0.04), gap=(cutoff - 0.04, cutoff),
                   reason=None)


@pytest.mark.parametrize("gain, ended", [(37.0, True), (35.0, False)])
def test_a_change_is_told_as_what_describes_it_better_by_far(gain, ended):
    """A level that falls back along a curve is no clear temporary change, as a curve can do that.
    The jump on the way up was clear, and so it was told as one that lasts."""
    jump, brief = _answer("jump", 2020.2), _answer("spell", 2020.2, 2020.4, gain=gain, p=0.12)
    other = replace(_answer("spell", 2015.0, 2015.2, target="minutes", p=0.5), q_value=0.9)
    got = back_after_all([jump, brief, other])
    assert got[0] == jump and got[2] == other  # nothing lasting is known about the other series
    assert got[1].p_value == (jump.p_value if ended else 0.12) and got[1].clear is ended


BRIEF = _answer("spell", 2020.2, 2020.4)
SHARED = (2020.2, 2020.4)


def _searched(told, *rounds, opposite=False, odd=()):
    """``look_again`` with made-up answers to the questions of every round, and what was asked."""
    asked, replies = [], iter(rounds)

    def ask(jobs):
        asked.append(jobs)
        some = next(replies, [])
        return [[replace(t, between=j.between, outside=j.outside) for t in some
                 if t.target in j.targets and (j.between or (-np.inf,))[0] < t.cutoff < (
                     j.between or (np.inf, np.inf))[1]] for j in jobs]

    now, new, _ = look_again(told, [], ask, odd=odd, opposite=lambda a, b: opposite)
    return [now[id(t)] for t in told if now[id(t)] is not None], new, asked


def test_a_lasting_change_goes_if_the_series_only_was_different_for_a_while():
    tests = [_answer("jump", 2020.22, gain=20), _answer("kink", 2020.4, gain=20),
             _answer("jump", 2020.2, gain=20, target="minutes"),
             replace(_answer("jump", 2019, gain=20), outside=(SHARED,))]
    assert ended_again(tests, [BRIEF]) == {0, 1}  # the last one was asked without its time
    assert ended_again(tests, [replace(BRIEF, p_value=np.nan, gain=np.nan)]) == set()


def test_what_lasts_is_asked_for_without_the_time_of_what_ended():
    """A deadline brought a rush, and since a year before it the level was another one."""
    (brief,), (last,), asked = _searched([BRIEF], [_answer("jump", 2019.0, gain=20)])
    assert [j.outside for j in asked[0]] == [(SHARED,)]
    assert (last.kind, last.cutoff, last.outside, last.between) == ("jump", 2019, (SHARED,), None)
    # what ended is measured from there on, and both halves are looked through once more
    assert brief.between == (2019.04, np.inf) and not brief.outside
    assert {(j.between, j.outside) for j in asked[1]} == {
        ((-np.inf, 2018.96), ()), ((2019.04, np.inf), (SHARED,))}
    assert len(asked) == 2


def test_every_series_with_a_temporary_change_is_asked_once_more():
    b, odd = replace(BRIEF, target="minutes"), _answer("spell", 2020.2, 2020.3, target="age", p=0.6)
    told, new, asked = _searched([BRIEF, _answer("spell", 2018.0, 2018.1), b], odd=[odd])
    assert not new and [(j.targets, j.outside) for jobs in asked for j in jobs] == [
        (("cost",), ((2018.0, 2018.1), SHARED)), (("minutes",), (SHARED,)),
        (("age",), ((2020.2, 2020.3),))]
    assert [t.outside for t in told] == [((2018.0, 2018.1),), (SHARED,), ()]


def test_what_is_left_of_a_temporary_change_is_no_second_one():
    """Its first days, or a level that takes a month to come back."""
    alone, flank, both, near = (_answer("spell", 2021.0, 2021.1), _answer("spell", 2020.4, 2020.5),
                                _answer("spell", 2020.1, 2020.5), _answer("spell", 2020.0, 2020.15))
    for t, told in ((alone, True), (flank, False), (both, False), (near, False)):
        old, new, _ = _searched([BRIEF], [t])
        assert [(n.cutoff, n.end) for n in new] == [(t.cutoff, t.end)] * told
        assert [(o.cutoff, o.end) for o in old] == [SHARED]
    # and what seems to last then can be that second one, or what is left of the first
    jump = _answer("jump", 2021.0, gain=20)
    assert [t.kind for t in _searched([BRIEF], [jump, alone])[1]] == ["spell"]
    assert _searched([BRIEF], [jump, flank])[1] == []
    unclear = replace(alone, p_value=0.3, q_value=0.3, gain=1.0)
    assert [t.kind for t in _searched([BRIEF], [jump, unclear])[1]] == ["jump"]


def test_the_time_between_two_lockdowns_is_no_drop():
    between, long = _answer("spell", 2020.4, 2021.0), _answer("spell", 2020.2, 2021.2)
    old, (told,), _ = _searched([between], [long], opposite=True)
    assert old == [] and (told.cutoff, told.end, told.outside) == (2020.2, 2021.2, ((2020.4, 2021.0),))
    # a drop inside of a drop is two things, and the first one stays
    old, new, _ = _searched([between], [long])
    assert [(t.cutoff, t.end) for t in old] == [(2020.4, 2021.0)] and new == []
    # and so does what somebody named
    named = replace(between, label="reopened")
    assert [t.label for t in _searched([named], [long], opposite=True)[0]] == ["reopened"]


def test_what_seemed_to_last_is_gone_if_it_does_not_show_without_what_ended():
    """A lockdown a year after a jump, and a jump that only the lockdown made look like one."""
    jump = _answer("jump", 2019.0, gain=20)
    gone = replace(jump, p_value=0.6, q_value=0.6)
    old, new, asked = _searched([jump], [BRIEF], [], [gone])
    assert old == [] and [(t.kind, t.between, t.outside) for t in new] == [("spell", None, ())]
    assert [(j.at, j.outside) for j in asked[-1]] == [(2019.0, (SHARED,))]
    old, new, _ = _searched([jump], [BRIEF], [], [jump])
    assert [(t.cutoff, t.outside) for t in old] == [(2019.0, (SHARED,))]
    assert [t.between for t in new] == [(2019.04, np.inf)]


def test_a_temporary_change_that_is_not_clear_must_describe_the_series_better_by_far():
    """One month that stands out, where nobody knows how much a month can vary."""
    jump = _answer("jump", 2020.2, gain=20)
    for more, gone in ((CLEARER - 1, set()), (CLEARER + 1, {0})):
        odd = _answer("spell", 2020.2, 2020.28, gain=20 + more, p=1.0)
        assert ended_again([jump], [odd]) == gone
        assert list(strays([jump], [odd]).values()) == [odd] * len(gone)
        # it is no event: its time is left out, without a word, and the search goes on
        _, new, asked = _searched([_answer("jump", 2016.0, gain=90)], [jump, odd], [jump])
        assert [t.outside for t in new] == [((2020.2, 2020.28),) if gone else ()]
        assert [t.kind for t in new] == ["jump"]
    # a longer stretch has two ends, and each of them is a break if it is one
    long = replace(odd, end=2020.6)
    assert ended_again([jump], [long]) == set() and strays([jump], [long]) == {}
    # that it is better than a bend is no reason to doubt the jump, which is better than both
    bend = _answer("kink", 2020.4, gain=10)
    assert ended_again([bend, jump], [replace(odd, gain=19)]) == set()


def test_the_story_is_the_one_that_describes_the_series_best():
    """A small p-value says that something happened, not that it had this shape."""
    jump, bend = _answer("jump", 2020.2, gain=12, p=1e-3), _answer("kink", 2020.1, gain=9, p=1e-5)
    assert best_story([bend, jump]) == [jump]
    assert best_story([bend, replace(jump, gain=np.nan)]) == [bend]
    assert best_story([bend, jump, BRIEF]) == [BRIEF]


def test_a_rise_and_a_fall_are_one_story_if_the_level_comes_back():
    """A pair of breaks has one number more than a change that ended, and must earn it."""
    up = replace(_answer("jump", 2020.2), between=(-np.inf, 2020.36))
    down = replace(_answer("jump", 2020.4), between=(2020.24, np.inf))
    for more, told in ((CLEARER - 1, ["spell"]), (CLEARER + 1, ["jump", "jump"])):
        pair = [replace(t, gain=BRIEF.gain + more) for t in (up, down)]
        assert [t.kind for t in best_story([*pair, BRIEF])] == told
        assert best_story(pair) == pair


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


def test_the_end_is_in_the_files(everywhere, tmp_path):
    everywhere.save(tmp_path)
    rows = pd.read_csv(tmp_path / "tests.csv")
    assert rows.loc[rows.kind != "spell", "end"].isna().all()
    asked = rows[(rows.kind == "spell") & rows.p_value.notna()]
    assert len(asked) and (asked.end > asked.cutoff).all()
    told = json.loads((tmp_path / "findings.json").read_text())["findings"]
    first = everywhere.findings[0].test
    assert told[0]["test"]["scanned"]["end"] == pytest.approx(first.end)
    assert read_value(told[0]["test"]["end"], date=True) == pytest.approx(first.end, abs=1e-6)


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


# ---------------------------------------------------------------------------------------
# changes that hide each other
# ---------------------------------------------------------------------------------------


class _Series:
    """Stands for a series with some ``events``, (first value, first value after it) -> how clear
    each one is, by the number of the others that are still in the data."""

    def __init__(self, events):
        self.events, self.asked = events, []

    def __call__(self, jobs):
        out = []
        for job in jobs:
            self.asked.append(job.outside)
            left = [e for e in self.events if e not in job.outside]
            p = [self.events[e][len(left) - 1] for e in left]
            best = min(zip(p, left), default=(1.0, (2010.0, 2010.1)))
            t = replace(_answer("spell", *best[1], p=best[0]), outside=job.outside)
            out.append([replace(t, q_value=0.5)])  # no single question is clear after the search
        return out


A, B, C = (2012.0, 2012.2), (2015.0, 2015.2), (2018.0, 2018.2)
ALL_OF_IT = Job("its", "date", ("cost",), only=("spell",))


@pytest.mark.parametrize("events, told", [
    ({A: (1e-5, 0.03), B: (1e-4, 0.04)}, {A: (B,), B: (A,)}),
    ({A: (1e-5, 0.03, 0.08), B: (1e-5, 0.07, 0.3), C: (1e-4, 0.2, 0.4)},
     {A: (B, C), B: (A, C), C: (A, B)}),
    # no third one, and no second one
    ({A: (1e-5, 1e-3, 0.03), B: (1e-5, 1e-3, 0.04), C: (0.2, 0.3, 0.4)}, {A: (B,), B: (A,)}),
    ({A: (0.02, 0.03), B: (0.2, 0.3)}, {}),
    ({A: (0.03,)}, {}),
    ({A: (1.0, 1.0), B: (1e-5, 1.0)}, {}),  # nothing says that there is anything
])
def test_temporary_changes_that_hide_each_other(events, told):
    ask = _Series(events)
    first, = ask([ALL_OF_IT])[0]
    found, _ = hide_each_other([first], set(), ask, lambda *_: False)
    assert {(t.cutoff, t.end): t.outside for t in found} == told
    assert len({t.p_value for t in found}) <= 1 and all(t.p_value <= 1e-3 for t in found)
    assert len(best_story(found)) == len(found)  # they are one story, and each of them is told
    assert hide_each_other([first], {series_of(first)}, ask, lambda *_: False) == ([], [])


def test_one_of_two_that_is_not_clear_without_the_other_one():
    ask = _Series({A: (0.2, 0.01), B: (1e-5, 0.02)})
    told, answers = hide_each_other(ask([ALL_OF_IT])[0], set(), ask, lambda *_: False)
    assert not told and [(t.p_value, t.clear) for t in answers[-2:]] == [(0.2, False)] * 2


def test_every_series_counts_in_the_search_for_what_is_hidden():
    ask = _Series({A: (1e-3, 0.03), B: (1e-3, 0.04)})
    first, others = ask([ALL_OF_IT])[0], [
        _answer("spell", *A, target=f"c{k}", p=1.0) for k in range(99)]
    told, answers = hide_each_other([*first, *others], set(), ask, lambda *_: False)
    assert not told and [round(t.q_value, 6) for t in answers[-2:]] == [0.1, 0.1]
    assert ask.asked == [(), (A,), (A, B), (B,)]  # and of those only one is asked for more


def test_the_usual_level_between_two_changes_that_hide_each_other():
    long, between = (2012.0, 2016.0), (2013.0, 2015.0)

    def ask(jobs):
        return [[replace(_answer("spell", *(long if j.outside else between),
                                 p=1e-5 if j.outside else 0.03), outside=j.outside, q_value=0.5)]
                for j in jobs]

    first = ask([ALL_OF_IT])[0]
    (t,), _ = hide_each_other(first, set(), ask, lambda *_: True)
    assert ((t.cutoff, t.end), t.outside) == (long, (between,)) and t.clear
    assert hide_each_other(first, set(), ask, lambda *_: False)[0] == []


# ---------------------------------------------------------------------------------------
# one event that fills many rows, and one event with two dates
# ---------------------------------------------------------------------------------------


def _releases(seed=0, many=14, one_day=True, months=60):
    """Products of five makers by the day of their release. Maker A brings out ``many`` more in
    April 2020: all sizes of one product on one day, or as many products."""
    rng = np.random.default_rng(seed)
    day, maker = [], []
    for k, per_month in enumerate((1.0, 3.0, 4.0, 5.0, 6.0)):
        n = rng.poisson(per_month * months)
        day += list(rng.integers(0, 30 * months, n))
        maker += ["ABCDE"[k]] * n
    day += [1201] * many if one_day else list(1187 + rng.integers(0, 29, many))
    maker += ["A"] * many
    when = pd.Timestamp("2017-01-01") + pd.to_timedelta(np.array(day), "D")
    return pd.DataFrame({"released": when, "maker": maker, "size": rng.normal(10, 2, len(day))})


@pytest.mark.parametrize("one_day", [True, False])
def test_all_sizes_of_one_product_are_one_event(one_day):
    """16 rows about one model that came out on one day were told as a rush of models."""
    r = sweep(_releases(one_day=one_day), rng=np.random.default_rng(0), replicas=199)
    told = [(f.grade, *f.also) for f in r.findings if "maker = A" in f.headline]
    assert told == ([] if one_day else [
        ("moderate", "A temporary rise in the number of rows with maker = A in Apr 2020")])


def test_waves_of_a_survey_are_days_by_design():
    """All answers of a week carry its Monday. That says nothing about the answers."""
    rng = np.random.default_rng(1)
    week = np.repeat(np.arange(120), 40)
    df = pd.DataFrame({"asked": pd.Timestamp("2018-01-01") + pd.to_timedelta(7 * week, "D"),
                       "mood": rng.normal(50, 10, week.size) + 9 * ((week >= 60) & (week < 64))})
    r = sweep(df, rng=np.random.default_rng(0), replicas=199)
    f = next(f for f in r.findings if f.test.kind == "spell")
    assert "no single day" not in {c.name for c in f.checks} and f.grade != "weak"


def test_one_event_with_two_dates_is_told_once():
    """The day of a release and the day of the paper about it: two headlines said the same."""
    df = _releases(one_day=False, many=20)
    late = np.random.default_rng(5).integers(0, 4, len(df))
    df["announced"] = df.released - pd.to_timedelta(late, "D")
    r = sweep(df, rng=np.random.default_rng(0), replicas=199)
    about = [f for f in r.findings if "maker = A" in f.headline and f.grade != "weak"]
    assert len(about) == 1, [f.headline for f in about]  # their share and their number
    assert any("number of rows with maker = A" in a for a in (about[0].headline, *about[0].also))
    assert any(a == "the same along announced" or a == "the same along released"
               for a in about[0].also)


# ---------------------------------------------------------------------------------------
# a time that lacks its usual season
# ---------------------------------------------------------------------------------------


def _visitors(seed=0, years=9, missing=5, peak=8.0):
    """Visitors per month, many more from June to August, but not in one year."""
    rng = np.random.default_rng(seed)
    month = np.arange(12 * years)
    summer = np.isin(month % 12, (5, 6, 7))
    y = 20 + rng.normal(0, 0.7, month.size) + peak * (summer & (month // 12 != missing))
    day = pd.date_range("2010-01-01", periods=month.size, freq="MS")
    return pd.DataFrame({"month": day.strftime("%Y-%m"), "visitors": y})


def _spell_of(df):
    r = sweep(df, rng=np.random.default_rng(0), replicas=199, designs=["its"])
    return next(f for f in r.findings if f.test.kind == "spell")


def test_a_summer_without_its_peak_is_told_as_it_was():
    """It was told as less than nothing: the level without the peak of other years."""
    f = _spell_of(_visitors())
    assert "from Jun 2015 to Aug 2015" in f.headline and f.effect.right == pytest.approx(20, abs=2)
    assert f.effect.left == pytest.approx(28, abs=2) and f.effect.estimate < -5
    told = {c.name: c for c in f.checks}["not only a season"]
    assert told.passed and f.grade == "moderate", f.checks


def test_few_other_years_do_not_say_what_is_usual():
    f = _spell_of(_visitors(years=4, missing=2))
    told = {c.name: c for c in f.checks}["not only a season"]
    assert told.passed is False and told.decisive and f.grade == "weak", told.detail
