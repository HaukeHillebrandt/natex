"""What the rows next to a date or a cutoff say, in numbers that stand in the table."""

import re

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


def test_no_level_of_a_share_lies_outside_of_what_can_be():
    from natex.sweep.columns import Variable
    from natex.sweep.findings import Effect, _told

    v = Variable("open", "open", "binary", np.r_[np.zeros(50), np.ones(50)])
    told = _told(v, Effect(1.1, 0.1, (0.9, 1.3), -0.05, 1.05))
    assert (told.left, told.right) == ("0%", "100%") and "cannot be less than 0%" in told.note
