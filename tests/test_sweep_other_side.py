"""What is not told, since another finding explains it: for the right reason, and by its name."""

from __future__ import annotations

import importlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.runner import Event, _told_by, sweep

GRADES = ("UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL")


def _three(seed: int = 0, middle: float = 13.0) -> pd.DataFrame:
    """One grade goes up in Jul 2020, a little further in Jul 2021, and far down in Jul 2022."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        (f"{2018 + m // 12}-{m % 12 + 1:02d}", grade, round(60 + 10 * k + rng.normal(0, 3) + (
            k == 0) * (40 * (m >= 30) + middle * (m >= 42) - 50 * (m >= 54)), 1))
        for m in range(72) for k, grade in enumerate(GRADES)],
        columns=["month", "severity", "score"])


def _break(table, at: float, between=None, group: str = "severity = UNKNOWN", seed: int = 0):
    job = Job("did", "month", ("score",), group=group, at=at, between=between)
    t = next(t for t in run_job(table, job, np.random.default_rng(seed), replicas=199)
             if t.kind == "jump")
    return replace(t, q_value=0.001)


@pytest.mark.parametrize("seed", range(4))
def test_a_break_between_two_others_of_its_group_is_not_asked_again_with_one_of_them(seed):
    """Jul 2021 was found among the months from Jul 2020 to Jun 2022. Next to the drop alone, the
    months before Jul 2020 count as well, and there it is a small part of a large rise."""
    table = build_table(_three(seed))
    up, at, down = (np.unique(table["month"].values)[m] for m in (30, 42, 54))
    middle = _break(table, at, between=(up - 0.01, down - 0.01))
    last = _break(table, down, between=(at - 0.01, np.inf))
    assert middle.p_value < 0.01
    e = Event(last, [last])
    assert not any(_told_by(table, middle, e, np.random.default_rng(s)) for s in range(5))


def test_a_break_at_the_same_place_is_still_one():
    table = build_table(_three())
    last = _break(table, 2022.5)
    assert _told_by(table, replace(last, cutoff=last.cutoff + 0.01), Event(last, [last]),
                    np.random.default_rng(0))


def test_close_to_the_limit_more_random_series_decide(monkeypatch):
    """With a hundred of them p = 0.05 is 0.03 in one run and 0.07 in the next."""
    runner = importlib.import_module("natex.sweep.runner")
    table = build_table(_towns().drop(columns="part"))
    job = Job("did", "year", ("rate",), group="town = T00", at=1995.0)
    t = run_job(table, job, np.random.default_rng(0), replicas=99)[0]
    for few, many, gone in ((0.06, 0.04, False), (0.04, 0.06, True), (0.4, 0.04, True)):
        monkeypatch.setattr(runner, "_ask_at", lambda table, t, rng, replicas=199, **_: replace(
            t, p_value=few if replicas < 200 else many))
        assert runner._gone_without(table, replace(t, group="town = T01"), t,
                                    np.random.default_rng(0)) == gone


def _towns(seed: int = 1) -> pd.DataFrame:
    """Town T00 jumps in 1995. Its north does so with it."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([(f"T{i:02d}", part, 1980 + t, 50 + 0.5 * i + 9 * (i == 0 and t >= 15)
                          + rng.normal()) for i in range(8) for part in ("north", "south")
                         for t in range(30)], columns=["town", "part", "year", "rate"])


def test_the_note_names_what_is_not_told_and_why(monkeypatch):
    runner = importlib.import_module("natex.sweep.runner")
    real = runner._without_shadows

    def more(table, events, rng):
        kept, gone = real(table, events, rng)
        for group in ("town = T05", None):
            t = replace(kept[0].lead, group=group, design="did" if group else "its")
            kept[0].hides.append(Event(t, [t]))
        return kept, gone + 2

    monkeypatch.setattr(runner, "_without_shadows", more)
    out = sweep(_towns().drop(columns="part"), designs=["did"], replicas=199,
                rng=np.random.default_rng(1))
    assert [f.test.group for f in out.findings] == ["town = T00"]
    note = next(n for n in out.notes if "a finding seen from another side: " in n)
    assert "rate for town = T05 in 1995 and rate for all rows in 1995" in note
    assert note.endswith(" (gone without the rows of town = T00). They are only listed in "
                         "tests.csv")


def test_a_part_of_the_group_is_called_one():
    runner = importlib.import_module("natex.sweep.runner")
    df = _towns()
    df["place"] = df["town"] + " " + df["part"]
    table = build_table(df)
    job = Job("did", "year", ("rate",), group="town = T00", at=1995.0)
    whole = run_job(table, job, np.random.default_rng(0), replicas=99)[0]
    part = replace(whole, group="place = T00 north")
    e = Event(whole, [whole], hides=[Event(part, [part])])
    assert runner._seen_otherwise(table, [e], 9) == (
        "9 breaks are a finding seen from another side: rate for place = T00 north in 1995 (a "
        "part of town = T00), and 8 more. They are only listed in tests.csv")
