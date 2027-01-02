"""What the rows next to a date or a cutoff say, in numbers that stand in the table."""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine


def _found(df, design, target, seed=0, **kw):
    """The jump of one question, examined as the sweep does it."""
    table, rng = build_table(df), np.random.default_rng(seed)
    job = Job(design, kw.pop("running", "date"), (target,), only=("jump",), **kw)
    return examine(table, run_job(table, job, rng, replicas=99)[0], rng)


def _dates(day, start="2014-01-01"):
    return (pd.Timestamp(start) + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d")


def _chips(before, after, n=300, seed=1):
    """Chips by the day they came out; a share ``before`` and ``after`` Feb 2018 is open."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(0, 3000, n))
    opened = rng.random(n) < np.where(day < 1500, before, after)
    return pd.DataFrame({"date": _dates(day), "maker": rng.choice(list("abcd"), n),
                         "open": np.where(opened, "yes", "no"), "price": rng.normal(100, 20, n)})


def _counts(df, f, *, yes="yes"):
    """Every "a of b rows" of the sentence, counted again in the table."""
    when = pd.to_datetime(df.date)
    c = pd.Timestamp("2000-01-01") + pd.to_timedelta((f.test.cutoff - 2000) * 365.25, "D")
    out = []
    for a, b, months, way in re.findall(
            r"(\d+) of (\d+)(?: rows)?(?: in the (\d*) ?months?)? (before|after)", f.sentence):
        away = (when - c).dt.days * (1 if way == "after" else -1)
        side = df[(away >= -1) & (away < (30.44 * int(months or 1) if months else 1e9))]
        out.append((int(a), int(b), int((side.open == yes).sum()), len(side)))
    return out


def test_a_share_stands_beside_the_rows_that_it_counts():
    """"0% to 77%" was 0 of 27 rows before and 280 of 374 after: only the counts say so."""
    df = _chips(0.8, 0.3)
    f = _found(df, "its", "open")
    assert f.headline.startswith("A drop in the share of rows with open")
    assert re.search(r"In the table that is \d+ of \d+ rows in the .*months before and \d+ of \d+ "
                     r"in the .*months after\.", f.sentence)
    for a, b, k, n in _counts(df, f):
        assert abs(a - k) <= 2 and abs(b - n) <= 3  # a day more or less at the ends


def _in_lots(seed, before, after, n=260):
    """Launches of one to seven chips, all open or none."""
    rng = np.random.default_rng(seed)
    day, size = np.sort(rng.choice(3000, n, replace=False)), rng.integers(1, 8, n)
    opened, k = rng.random(n) < np.where(day < 1500, before, after), np.repeat(np.arange(n), size)
    return pd.DataFrame({"date": _dates(day[k]), "open": np.where(opened[k], "yes", "no"),
                         "price": rng.normal(100, 20, k.size)})


def test_rows_of_one_launch_are_counted_as_they_stand_in_the_table():
    """Chips of one launch are alike, so they count for less in the test. The sentence speaks of
    the table, though, and it said 20 of 31 rows where anybody finds 38 of 42."""
    df = _in_lots(4, 0.85, 0.3)
    f = _found(df, "its", "open")
    assert f"the {len(df):,} rows used here count as 260." in f.sentence
    said = re.search(r"In the table that is (\d+) of (\d+) rows in the 3 months before and "
                     r"(\d+) of (\d+) in the 3 months after\.", f.sentence)
    away = build_table(df)["date"].values - f.test.cutoff
    opened = df.open.to_numpy() == "yes"
    sides = (away < 0) & (away > -0.25), (away >= 0) & (away < 0.25)
    assert [int(q) for q in said.groups()] == [
        int(n) for side in sides for n in (opened[side].sum(), side.sum())]


def test_what_nobody_had_before_begins_and_does_not_jump():
    df = _chips(0.0, 0.7)
    f = _found(df, "its", "open")
    first = df.date[df.open == "yes"].min()
    assert f.headline == f"The first rows with open are from {first}"
    assert re.match(rf"The first rows with open are from {first}: 0 of (\d+) rows before and "
                    r"\d+ of \d+ in the .*months after\. By lines", f.sentence)
    assert int(re.search(r"0 of (\d+)", f.sentence)[1]) == (df.date < first).sum()
    assert "jump" not in f.headline + f.sentence


@pytest.mark.parametrize("before, after, words", [
    (0.7, 0.0, "The last rows with open are from "), (1.0, 0.4, "The first rows without open are"),
    (0.4, 1.0, "The last rows without open are from ")])
def test_what_ends_or_is_no_longer_in_all_rows(before, after, words):
    f = _found(_chips(before, after), "its", "open")
    assert f.headline.startswith(words) and f.sentence.startswith(words)
    assert re.search(r"\b0 of \d+", f.sentence)  # counted are those that the sentence is about


def test_a_share_that_is_only_small_still_jumps():
    f = _found(_chips(0.06, 0.7), "its", "open")
    assert f.headline.startswith("A jump in the share of rows with open")
    assert re.search(r"In the table that is \d+ of \d+ rows in the .*months before", f.sentence)


def test_a_column_that_is_filled_since_a_date():
    df = _chips(0.0, 0.7).rename(columns={"open": "cores"})
    df["cores"] = np.where(df.cores == "yes", 12.5 + np.arange(len(df)) % 7, np.nan)
    f = _found(df, "its", "cores is reported")
    assert f.headline.startswith("The first rows that report cores are from 2018-0")


def test_above_a_value_rows_begin_to_have_it():
    rng = np.random.default_rng(1)
    score = rng.uniform(0, 100, 800)
    df = pd.DataFrame({"score": score.round(2), "age": rng.normal(40, 9, 800).round(1),
                       "won": np.where(rng.random(800) < np.where(score < 50, 0.2, 0.6), 1, 0)})
    f = _found(df, "rd", "won", running="score")
    assert re.search(r"In the table that is \d+ of 20 rows just below and \d+ of 20 just above\.",
                     f.sentence)


def test_the_group_is_counted_and_not_the_others():
    rng, n = np.random.default_rng(2), 1200
    day, owner = rng.integers(0, 1800, n), rng.choice(["Google", "Meta", "Amazon"], n)
    share = np.where(owner == "Google", np.where(day < 900, 0, 0.6), 0.3)
    df = pd.DataFrame({"date": _dates(day, "2018-01-01"), "owner": owner,
                       "sure": np.where(rng.random(n) < share, "yes", "no")})
    f = _found(df, "did", "sure", group="owner = Google")
    assert f.headline.startswith("The first rows with sure for Google are from 2020-0")
    assert "Compared with all other rows, the share of rows with sure is" in f.sentence


@pytest.mark.parametrize("known", [False, True])
def test_something_new_is_no_effect(known):
    """From the day on which a chip comes out some rows are about it. With a few rows about it from
    before, by whomever, something has changed."""
    rng, n = np.random.default_rng(2), 1200
    day, owner = rng.integers(0, 1800, n), rng.choice(["Google", "Meta", "Amazon"], n)
    new = (owner == "Google") & (day >= 900) & (rng.random(n) < 0.6)
    new |= known & (owner == "Meta") & (day < 900) & (rng.random(n) < 0.1)
    df = pd.DataFrame({"date": _dates(day, "2018-01-01"), "owner": owner,
                       "chip": np.where(new, "TPU", rng.choice(["A", "B"], n))})
    f = _found(df, "did", "chip = TPU", group="owner = Google")
    assert f.headline.startswith("The first rows with chip = TPU for Google are from 2020-0")
    assert ("there before" in {c.name for c in f.checks if c.passed is False}) is not known
    assert (f.grade == "weak") is not known


def test_without_a_row_for_half_a_year_both_ends_are_named():
    """"In Apr 2026" was only the first row after 170 days without any."""
    rng = np.random.default_rng(1)
    day = np.sort(rng.integers(0, 3000, 300))
    day += 180 * (day >= 1500)
    df = pd.DataFrame({"date": _dates(day),
                       "price": (50 + 20 * (day > 1600) + rng.normal(0, 6, 300)).round(1)})
    f = _found(df, "its", "price")
    last, first = df.date[day < 1600].max(), df.date[day > 1600].min()
    assert f.headline == "A jump in price between Feb 2018 and Aug 2018"
    assert (
        f"There are no rows between {last} and {first}: the change may have come at any time in "
        "between." in f.sentence
    )
    f = _found(df.assign(open=np.where(day < 1600, "no", rng.choice(["yes", "no"], 300))),
               "its", "open")
    assert f.headline == "The first rows with open come between Feb 2018 and Aug 2018"


@pytest.mark.parametrize("none", [(1020, 1040, 1060), (1061,)])
def test_a_date_that_hangs_on_the_rows_of_one_day(none):
    """30 Nov 2022 was the date of four rows of one model. Without them the step lies in Feb
    2023."""
    rng = np.random.default_rng(1)
    day = np.sort(rng.integers(0, 2000, 400))
    day = day[(day < 1000) | (day >= 1080)]
    told = np.where(day >= 1080, rng.random(day.size) < 0.9, False)
    df = pd.DataFrame({"date": _dates(np.r_[day, [1000] * 6, none]),
                       "told": np.where(np.r_[told, [True] * 6, [False] * len(none)], "yes", "no")})
    f = _found(df, "its", "told")
    assert f.headline == "The first rows with told come between Sep 2016 and Dec 2016"
    last, first = _dates(np.r_[none[-1], day[told][0]])
    assert (f"The date hangs on the rows of 2016-09-27: without them the change lies between "
            f"{last} and {first}.") in f.sentence


def test_what_begins_does_so_with_its_first_row():
    """"0 of 37 before and 5 of 12 after" from Oct 2025 on, where the first one came in May 2026."""
    rng = np.random.default_rng(1)
    day = np.sort(rng.integers(0, 3000, 300))
    day = np.r_[day[(day < 1500) | (day >= 1520)], 1505, 1510]
    told = (day >= 1520) & (rng.random(day.size) < 0.7)
    df = pd.DataFrame({"date": _dates(day), "told": np.where(told, "yes", "no")})
    first = df.date[told].min()
    f = _found(df, "its", "told", at=pd.Timestamp("2018-02-14").dayofyear / 365 + 2018)
    assert f.test.cutoff < 2018 + pd.Timestamp("2018-02-16").dayofyear / 365
    assert f.headline == f"The first rows with told are from {first}"
    assert f": 0 of {(df.date < first).sum()} rows before and " in f.sentence


def test_a_jump_among_rows_of_every_day_has_one_date():
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(0, 1000, 500))
    df = pd.DataFrame({"date": _dates(day),
                       "score": (10 + 6 * (day >= 500) + rng.normal(0, 2, 500)).round(1)})
    f = _found(df, "its", "score")
    assert f.headline.startswith("A jump in score on 2015-05-1") and "between" not in f.sentence


def test_no_level_of_a_share_lies_outside_of_what_can_be():
    from natex.sweep.columns import Variable
    from natex.sweep.findings import Effect, _told

    v = Variable("open", "open", "binary", np.r_[np.zeros(50), np.ones(50)])
    told = _told(v, Effect(1.1, 0.1, (0.9, 1.3), -0.05, 1.05))
    assert (told.left, told.right) == ("0%", "100%") and "cannot be less than 0%" in told.note


def _stretches(y, outside, effect, **kw):
    """A series by year, examined at a change, with the stretches that are left out."""
    from natex.sweep.beside import why_left_out
    from natex.sweep.designs import Test
    from natex.sweep.findings import Finding

    table = build_table(pd.DataFrame({"year": np.arange(1913, 1913 + len(y)), "pe": y}))
    at = kw.pop("cutoff")
    t = Test(design="its", running="year", target="pe", kind=kw.pop("kind", "jump"), group=None,
             unit=None, cutoff=at, cutoff_ci=(at, at), gap=(at - 1, at), gain=9.0, p_value=1e-4,
             p_sharp=1e-4, rho=0.0, df=3, n=64, n_left=28, n_right=36, label=None, reason="",
             outside=tuple(outside), **kw)
    reasons = {}
    why_left_out(table, Finding(t, effect, [], "", "", "", ""), reasons)
    return reasons


def test_why_years_in_the_middle_of_a_change_are_left_out():
    """The two years of the highest tax were left out "because the level was as usual then"."""
    from natex.sweep.findings import Effect

    y = np.r_[np.full(28, 107.0), [144, 145, 143, 243.8, 238.4, 144], np.full(30, 107.0)]
    y += np.random.default_rng(0).normal(0, 3, y.size).round(1)
    effect = Effect(37.0, 3.0, (31.0, 43.0), 107.0, 144.0)
    war = dict(kind="spell", cutoff=1941.0, end=1947.0)
    assert list(_stretches(y, [(1944.0, 1946.0)], effect, **war)) == [
        "the level was even higher then"]
    y[31:33] = 108  # a pause in between
    assert list(_stretches(y, [(1944.0, 1946.0)], effect, **war)) == ["the level was as usual then"]
    assert list(_stretches(y, [(1920.0, 1922.0)], effect, **war)) == [
        "what was different then ended again"]


def test_years_inside_of_years_are_told_once():
    from natex.sweep.findings import Effect

    found = _stretches(np.full(64, 50.0) + np.arange(64) % 5, [(1941.0, 1947.0), (1944.0, 1946.0)],
                       Effect(120.0, 5.0, (110.0, 130.0), 52.0, 172.0), cutoff=1941.0)
    assert found == {"what was different then ended again": [(1941.0, 1947.0)]}


def test_only_the_rows_after_the_last_edge_are_of_the_last_month():
    """One row was of the last month, and 8 were left out with the month of a launch."""
    from natex.sweep.beside import not_complete

    edges = np.arange(2020.0, 2024.0)
    inside = np.linspace(2020.1, 2022.9, 44)
    said = not_complete(np.r_[inside, 2023.1], edges, 53, "rows", "year")
    assert said == " 1 of 53 rows is left out: the last year may not be complete."
    said = not_complete(np.r_[2019.9, 2019.95, inside, 2023.1], edges, 53, "rows", "year")
    assert said == " 3 of 53 rows are left out: the first and the last year may not be complete."
    assert not_complete(inside, edges, 53, "rows", "year") == ""


def _monthly(y):
    when = pd.date_range("2010-01-01", periods=len(y), freq="MS").strftime("%Y-%m-%d")
    return pd.DataFrame({"date": when, "output": np.round(y, 1)})


def test_the_nearest_values_of_a_series_stand_beside_the_lines():
    """"From 70.3 just before to 99.1 just after", where the table has 96.1 and 114.9."""
    k = np.arange(90) - 45
    df = _monthly(50 + 0.3 * k + 12 * (k >= 0) + np.random.default_rng(1).normal(0, 1, 90))
    f = _found(df, "its", "output")
    assert f.headline == "A jump in output in Oct 2013"
    a, b = re.search(r"In the table the average of the 3 values before is (\S+) and of the 3 after "
                     r"(\S+)\.", f.sentence).groups()
    assert float(a) == pytest.approx(df.output[42:45].mean(), abs=0.06)
    assert float(b) == pytest.approx(df.output[45:48].mean(), abs=0.06)


def test_no_levels_where_the_interval_includes_no_change():
    """"From 104 just before to 110 just after", with an interval from -5 to +15."""
    k = np.arange(90) - 45
    y = 50 + 12 * (k >= 0) * np.exp(-k.clip(0) / 8)
    df = _monthly(y + np.random.default_rng(1).normal(0, 1, 90))
    table, rng = build_table(df), np.random.default_rng(0)
    t = run_job(table, Job("its", "date", ("output",), at=2013.75, only=("jump",)), rng,
                replicas=39)[0]  # a month too late
    f = examine(table, replace(t, p_value=1e-4, named=float("nan")), rng)
    assert f.effect.ci[0] < 0 < f.effect.ci[1]
    assert re.match(
        r"The average of output is \S+ higher just after than just before \(95% interval "
        r"\S+ to \S+\)\. That something changes",
        f.sentence,
    )
    assert "goes from" not in f.sentence and "In the table the average of the 3" in f.sentence


def test_rows_beside_a_cutoff_are_told_where_they_lie_far_from_the_lines():
    """Prices fell "from 5.7 to 3.4" at a place where the nearest rows rise from 5.2 to 7.4."""
    from natex.sweep.beside import in_the_table

    rng = np.random.default_rng(2)
    score = np.sort(rng.uniform(0, 100, 400))
    pay = np.where(score < 50, 20, 26) + rng.normal(0, 1, 400)
    df = pd.DataFrame({"score": score.round(2), "pay": pay.round(2)})
    f = _found(df, "rd", "pay", running="score")
    assert "In the table" not in f.sentence  # the lines end where the rows are
    f.effect = replace(f.effect, left=f.effect.left + 4)  # a line that misses the last rows
    in_the_table(build_table(df), f)
    said = re.search(r"In the table the average of the 20 rows just below is (\S+) and of the 20 "
                     r"just above (\S+)\.", f.sentence)
    near = [df.pay[df.score < f.test.cutoff].tail(20), df.pay[df.score >= f.test.cutoff].head(20)]
    assert [float(q) for q in said.groups()] == pytest.approx([q.mean() for q in near], abs=0.06)


def _runs(seed, step=0.0, one_day=0.0):
    """The computing power of 120 models, as powers of ten: it grows by 0.6 a year and scatters by
    one. From the middle on it is ``step`` higher, or only for the four models of one paper."""
    rng = np.random.default_rng(seed)
    day = np.sort(np.r_[rng.integers(0, 2200, 120), [1100] * 4])
    flops = 18 + 0.6 * day / 365 + rng.normal(0, 1, day.size) + step * (day >= 1100)
    return pd.DataFrame({"date": _dates(day), "flops": 10 ** (flops + one_day * (day == 1100)),
                         "maker": rng.choice(list("abcd"), day.size)})


def _single(f):
    return [(c.passed, c.detail) for c in f.checks if c.name == "no single day"]


def test_a_jump_that_hangs_on_one_day_is_no_change():
    """Three giant models of one paper, on the first day after the cut, were a jump of computing
    power to 29 times as much, and moderate. One day later most of it was gone."""
    at = 2017 + 3.5 / 365  # the night before
    for seed in range(3):
        f = _found(_runs(seed, one_day=4), "its", "flops", at=at)
        assert f.grade == "weak" and _single(f) == [
            (False, "mostly gone without the 4 rows of 2017-01-05: this may be one event that "
                    "fills many rows")]
        f = _found(_runs(seed, step=2), "its", "flops", at=at)
        assert _single(f) == [(True, "remains without any one day with 3 rows or more")]
        assert f.grade != "weak"


def test_a_jump_of_which_hardly_more_than_one_day_is_known_says_so():
    """The list ends with twelve models of one day, and three more. Without that day there is
    nothing to measure, and the check was not even listed."""
    table = _runs(3, step=3)
    early = table[table.date < "2017-01-05"]
    last = pd.DataFrame({"date": ["2017-01-05"] * 12 + ["2017-02-10", "2017-03-20", "2017-04-28"],
                         "flops": 10 ** (23 + np.random.default_rng(3).normal(0, 1, 15)),
                         "maker": list("abc") * 5})
    f = _found(pd.concat([early, last], ignore_index=True), "its", "flops", at=2017 + 3.5 / 365)
    assert f.test.p_value < 0.01
    assert _single(f) == [(False, "nothing is left to measure it by without the 12 rows of "
                                  "2017-01-05: this may be one event that fills many rows")]


def test_a_jump_that_may_have_been_a_steep_climb_says_so():
    """The sentence told of "just before" and "just after", and only the list of checks that a
    smooth curve would do as well."""
    told = "A steep but smooth curve describes this almost as well, so it may have taken a while."
    for after, smooth in ((0.0, False), (0.3, True)):
        f = _found(_chips(0.8, after), "its", "open")
        assert next(c.passed for c in f.checks if c.name == "sharp") is not smooth
        assert (told in f.sentence) is smooth
