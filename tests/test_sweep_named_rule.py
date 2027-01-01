"""A cutoff that somebody names and a column that switches there are one finding, told once."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep


def _grants(n=500, seed=1, above=False, at=60) -> pd.DataFrame:
    """A scholarship from 60 points on (``above``: for more than 60), and the pay afterwards."""
    rng = np.random.default_rng(seed)
    points = rng.integers(20, 100, n)
    got = points > at if above else points >= at
    return pd.DataFrame({"points": points, "scholarship": got.astype(int),
                         "pay": np.round(2000 + 8 * points + 300 * got + rng.normal(0, 120, n))})


def _fines(since="2015-07-01", seed=1) -> pd.DataFrame:
    """A law for everybody from some day on, and two fines on every day."""
    rng = np.random.default_rng(seed)
    day = pd.date_range("2014-12-01", periods=400).repeat(2)
    law, n = day >= since, day.size
    return pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "new_law": law.astype(int),
                         "fine": np.round(80 + 25 * law + rng.normal(0, 15, n), 1)})


def _asked(df, *at, **kw):
    return sweep(df, rng=np.random.default_rng(0), at=at, replicas=99, **kw)


@pytest.mark.parametrize("label", [None, "the grant", "scholarship"])
def test_a_named_cutoff_at_which_a_column_switches_is_told_once(label):
    (f,) = _asked(_grants(), ("points", 60, label)).findings
    said = label or "points = 60"
    assert f.headline == "A jump in pay at points = 60"
    assert (f.grade, f.test.label, f.test.named) == ("strong", said, 60)
    assert "That is exactly where scholarship switches." in f.sentence
    assert f"point named in advance: {said}." in f.sentence


def test_the_date_that_was_named_is_the_one_in_the_headline():
    """No row lies between the day on which the law begins and the first row with the law."""
    df = _fines()
    df = df[~df.date.between("2015-06-29", "2015-07-05")]
    (f,) = _asked(df, ("date", "2015-07-01", "the law")).findings
    assert f.headline == "A jump in fine on 2015-07-01"
    assert "exactly where new_law switches" in f.sentence and "advance: the law." in f.sentence


@pytest.mark.parametrize("named, words", [
    ("2015-06-28", "lies 3 days before"), ("2015-07-02", "lies 1 day after")])
def test_a_date_that_is_a_few_days_off_means_the_switch_nearby(named, words):
    (f,) = _asked(_fines(), ("date", named, "the law")).findings
    assert f.headline == "A jump in fine on 2015-07-01" and f.test.label == "the law"
    assert "exactly where new_law switches" in f.sentence
    assert f"The point named in advance {words}: the law (date = {named})." in f.sentence


def test_who_names_60_for_more_than_60_means_the_switch_at_61():
    (f,) = _asked(_grants(above=True), ("points", 60, "the grant")).findings
    assert f.headline == "A jump in pay at points = 61"
    assert ("That is exactly where scholarship switches. The point named in advance lies right "
            "before it: the grant (points = 60).") in f.sentence


def _two_laws(second) -> pd.DataFrame:
    """Two laws, and only the first one has a column."""
    rng = np.random.default_rng(3)
    age = rng.integers(20, 100, 3000)
    return pd.DataFrame({"age": age, "retired": (age >= 60).astype(int), "costs": np.round(
        100 + 40 * (age >= 60) + 40 * (age >= second) + rng.normal(0, 12, age.size), 1)})


def test_two_cutoffs_near_each_other_stay_two():
    found = _asked(_two_laws(65), ("age", 65, "free travel")).findings
    told = {f.test.cutoff: f.sentence for f in found if f.test.running == "age"}
    assert set(told) == {60, 65}
    assert "where retired switches" in told[60] and "advance" not in told[60]
    assert "named in advance: free travel." in told[65] and "retired" not in told[65]


def test_of_two_named_cutoffs_only_one_is_the_switch():
    found = _asked(_two_laws(65), ("age", 60, "pension"), ("age", 65, "free travel")).findings
    told = [(f.test.cutoff, f.sentence) for f in found if f.test.running == "age"]
    assert len(told) == 2 and {*(told := dict(told))} == {60, 65}
    assert "where retired switches" in told[60] and "advance: pension." in told[60]
    assert "advance: free travel." in told[65] and "retired" not in told[65]


def test_a_time_that_was_named_and_is_written_down_is_told_once():
    rng = np.random.default_rng(5)
    day = pd.date_range("2019-01-01", periods=900).repeat(2)
    shut = (day >= "2020-03-16") & (day <= "2020-06-30")
    df = pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "lockdown": shut.astype(int),
                       "trips": np.round(100 - 30 * shut + rng.normal(0, 8, day.size), 1)})
    f = _asked(df, ("date", ("2020-03-16", "2020-06-30"), "schools are closed"),
               targets=["trips"]).findings[0]
    assert "exactly as long as lockdown applies" in f.sentence
    assert "That is the time named in advance: schools are closed." in f.sentence


def test_an_answer_of_no_at_a_named_switch_is_given_once():
    df = _grants().assign(pay=np.random.default_rng(2).normal(2000, 100, 500).round())
    found = _asked(df, ("points", 60, "the grant"), fdr=1, search=True, targets=["pay"],
                   designs=["rd"]).findings
    assert len({f.headline for f in found}) == len(found)
    (f,) = [f for f in found if f.test.cutoff == 60]
    assert not f.test.clear and f.test.label == "the grant"


def test_the_same_headline_along_two_dates_says_along_which():
    from collections import Counter

    rng = np.random.default_rng(7)
    sent = pd.Timestamp("2015-01-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 1500, 900)), unit="D")
    paid = sent + pd.to_timedelta(rng.integers(0, 3, 900), unit="D")
    df = pd.DataFrame({"sent": sent.strftime("%Y-%m-%d"), "paid": paid.strftime("%Y-%m-%d"),
                       "price": (20 + 9 * (sent >= "2017-03-01") + rng.normal(0, 4, 900)).round(1)})
    found = _asked(df, ("sent", "2017-03-01", "a"), ("paid", "2017-03-01", "b")).findings
    assert max(Counter(f.headline for f in found).values()) == 1
