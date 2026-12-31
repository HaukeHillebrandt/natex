"""Changes that end again in whole sweeps: found blind, named by people, and never told as lasting."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, failed_tests, plan
from natex.sweep.runner import sweep
from natex.sweep.spell_events import (
    CLEARER,
    best_shape,
    both_ends,
    ended_again,
    named_stretch,
    once_more,
    same_spell,
    told_once_more,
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
    assert last.sentence.endswith("The values from 2020-03-15 to 2020-05-30 are left out: what was "
                                  "different then ended again.")
    assert out.describe(last)["test"]["without"] == last.test.without


def test_a_change_that_ended_does_not_hide_one_that_lasts():
    """With the lockdown in it the series scatters so much that nothing else in it is clear."""
    out = _swept(_visits(rush=1.6, wait=9.0, later=6.0), "its")
    first = out.tests[(out.tests.stage == "search") & (out.tests.kind == "jump")]
    assert first.q_value.min() > 0.05
    brief, last = sorted(_told(out), key=lambda f: f.test.kind, reverse=True)
    assert last.test.kind == "jump" and last.headline.endswith("in Jan 2019")
    assert last.test.without == (brief.test.cutoff, brief.test.end)
    assert {m.target for m in next(e for e in out.events if e.lead.kind == "jump").members} == {
        "cost", "minutes"}
    asked = out.tests[out.tests.stage == "again"]
    assert set(asked.without) == {last.test.without} or len(set(asked.without)) == 2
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
    assert later.sentence.endswith("are left out: what was different then ended again.")
    for f, minutes in ((a, 9), (b, 5)):
        size = minutes * {"minutes": 1, "cost": 3}[f.test.target]
        assert f.effect.ci[0] < size < f.effect.ci[1]


def test_two_lockdowns_that_are_alike():
    """Of all single stretches the time between them stood out most: a drop, as it seemed."""
    out = _swept(_twice(3, 9, 9), "its")
    f, = _told(out)
    assert f.headline.startswith("A temporary rise in ")
    assert abs(f.test.cutoff - 2020.205) < 0.03 and abs(f.test.end - 2021.19) < 0.03
    assert f.sentence.endswith("are left out: the level was as usual then.")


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
        return replace(t, cutoff=2019.0, p_value=0.002, q_value=np.nan, without=(o.cutoff, o.end))

    left = ended_again([_answer("jump", 2020.22, gain=20)], [_answer("spell", 2020.2, 2020.4)],
                       again)[0]
    assert (left.cutoff, left.without) == (2019.0, (2020.2, 2020.4))
    assert left.p_value == left.q_value == 0.002 and left.clear  # the less certain one of both
    assert ended_again([left], [_answer("spell", 2020.2, 2020.4)], again) == {}  # asked once


def test_every_series_with_a_clear_temporary_change_is_asked_once_more():
    a, b = _answer("spell", 2020.2, 2020.4), _answer("spell", 2020.2, 2020.4, target="minutes")
    odd = _answer("spell", 2020.2, 2020.3, target="age", p=0.6)
    jobs = once_more([a, replace(a, cutoff=2018.0), b, odd, _answer("jump", 2020.2)])
    assert [(j.targets, j.without) for j in jobs] == [
        (("cost",), (2020.2, 2020.4)), (("minutes",), (2020.2, 2020.4))]
    assert jobs[0].kinds == ("jump", "kink", "spell")


def test_what_is_left_of_a_temporary_change_is_no_second_one():
    """Its first days, or a level that takes a month to come back."""
    def answer(first, end, **more):
        return replace(_answer("spell", first, end, **more), without=(2020.2, 2020.4))

    alone, flank, both, near = (answer(2021.0, 2021.1), answer(2020.4, 2020.5),
                                answer(2020.1, 2020.5), answer(2020.0, 2020.15))
    for t, told in ((alone, [alone]), (flank, []), (both, []), (near, [])):
        assert told_once_more([t], lambda *_: False) == (told, [])
    # and what seems to last then can be that second one, or what is left of the first
    jump = replace(_answer("jump", 2021.0, gain=20), without=(2020.2, 2020.4))
    assert told_once_more([jump, alone], lambda *_: False)[0] == [alone]
    assert told_once_more([jump, flank], lambda *_: False)[0] == []
    assert told_once_more([jump, replace(alone, p_value=0.3, q_value=0.3, gain=1.0)],
                          lambda *_: False)[0] == [jump]


def test_the_time_between_two_lockdowns_is_no_drop():
    long = replace(_answer("spell", 2020.2, 2021.2), without=(2020.4, 2021.0))
    asked = []
    told, none = told_once_more([long], lambda *both: asked.append(both) or True)
    assert told == [long] and [(t.cutoff, t.end, t.without) for t in none] == [(2020.4, 2021.0, None)]
    assert asked == [(long, none[0])]


def test_a_temporary_change_that_is_not_clear_must_describe_the_series_better_by_far():
    """One month that stands out, where nobody knows how much a month can vary."""
    jump = _answer("jump", 2020.2, gain=20)
    for more, gone in ((CLEARER - 1, {}), (CLEARER + 1, {0: None})):
        odd = _answer("spell", 2020.2, 2020.28, gain=20 + more, p=1.0)
        assert ended_again([jump], [odd]) == gone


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
