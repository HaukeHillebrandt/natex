"""What a text or a caption counts is what everybody finds in the table, and one day with many
rows is no lasting change."""

from __future__ import annotations

import importlib
import re

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.figures import lead_figure
from natex.sweep.findings import examine


def _dates(day, start="2018-01-01"):
    return (pd.Timestamp(start) + pd.to_timedelta(day, "D")).strftime("%Y-%m-%d")


def _asked(df, design, target, rows="rows", running="date", seed=0, **job):
    table, rng = build_table(df, rows=rows), np.random.default_rng(seed)
    kind = job.pop("kind", "jump")
    t = run_job(table, Job(design, running, (target,), only=(kind,), **job), rng, replicas=99)[0]
    return table, examine(table, t, rng)


def _chips(seed, share, n=300, firms="GABC", lone=0):
    """Launches of one to seven chips that are alike; ``share(day, firm)`` of them are open. At
    first only G has ``lone`` launches."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.choice(np.arange(260 if lone else 0, 1500), n, replace=False))
    firm = rng.choice(list(firms), n)
    if lone:
        day = np.r_[np.sort(rng.choice(200, lone, replace=False)), day]
        firm = np.r_[["G"] * lone, firm]
    opened = rng.random(day.size) < share(day, firm)
    k = np.repeat(np.arange(day.size), rng.integers(1, 8, day.size))
    return pd.DataFrame({"date": _dates(day[k]), "firm": firm[k],
                         "open": np.where(opened[k], "yes", "no")})


# ---------------------------------------------------------------------------------------
# how many rows
# ---------------------------------------------------------------------------------------


def _note(table, f, tmp_path, monkeypatch) -> str:
    """What the figure of the finding says about its rows."""
    notes = []
    for name in ("natex.sweep.figures", "natex.sweep.spell_figures"):
        module = importlib.import_module(name)

        def heard(plt, title, note, *a, _plain=module.canvas, **k):
            notes.append(note)
            return _plain(plt, title, note, *a, **k)

        monkeypatch.setattr(module, "canvas", heard)
    lead_figure(table, f, tmp_path)
    return notes[0]


def test_a_temporary_change_of_all_is_drawn_from_as_many_rows_as_there_are(tmp_path, monkeypatch):
    df = _chips(1, lambda d, g: np.where((d >= 700) & (d < 800), 0.95, 0.15))
    table, f = _asked(df, "its", "open", "chips", kind="spell")
    assert f.test.p_value < 0.01
    note = _note(table, f, tmp_path, monkeypatch)
    assert f"{len(df):,} chips, counted as 300" in note


def test_rows_without_anybody_beside_them_are_counted_as_in_the_table(tmp_path, monkeypatch):
    """"7 of 110 chips with firm = G are left out", and the table has 428 of them, 30 before the
    others begin."""
    df = _chips(2, lambda d, g: np.where((d >= 700) & (d < 850) & (g == "G"), 0.98, 0.1), n=420,
                lone=7)
    mine = df.firm == "G"
    early = int((mine & (df.date < df.date[~mine].min())).sum())
    table, f = _asked(df, "did", "open", "chips", group="firm = G", kind="spell")
    left = f"{early} of {mine.sum()} chips with firm = G are left out: there are no other chips"
    assert f.test.p_value < 0.01 and left in f.sentence
    assert f"the {len(df):,} chips used here count as " in f.sentence
    note = _note(table, f, tmp_path, monkeypatch)
    assert f"{mine.sum() - early} chips with firm = G, {(~mine).sum():,} others, counted " in note


def test_a_lasting_change_counts_who_is_left_out_as_well():
    df = _chips(2, lambda d, g: np.where((d >= 750) & (g == "G"), 0.9, 0.1), n=420, lone=7)
    mine = df.firm == "G"
    early = int((mine & (df.date < df.date[~mine].min())).sum())
    f = _asked(df, "did", "open", "chips", group="firm = G")[1]
    assert f.test.clear and (
        f" {early} of {mine.sum()} chips with firm = G are left out: " in f.sentence)


def test_a_group_by_itself_is_counted_by_itself(tmp_path, monkeypatch):
    df = _chips(3, lambda d, g: np.where(g != "G", 0.0, np.where(d >= 750, 0.85, 0.1)), n=320)
    table, f = _asked(df, "did", "open", "chips", group="firm = G")
    mine = int((df.firm == "G").sum())
    assert "There is nobody to compare with" in f.sentence
    assert f"the {mine} chips used here count as " in f.sentence
    assert f"{mine} chips in firm = G, counted as " in _note(table, f, tmp_path, monkeypatch)


def test_the_nearest_rows_do_not_depend_on_their_order_in_the_file():
    """25 pupils have the last score below the cutoff. The first 20 of them in the file were "3 of
    20 just below" or "8 of 20", as the table was sorted."""
    rng = np.random.default_rng(3)
    score = np.repeat(np.arange(40, 80), 25)
    won = rng.random(score.size) < np.where(score < 60, 0.3, 0.7)
    df = pd.DataFrame({"score": score, "age": rng.normal(40, 9, score.size).round(1),
                       "won": np.where(won, "yes", "no")})
    below, above = (int(won[score == s].sum()) for s in (59, 60))
    for up in (True, False):
        f = _asked(df.sort_values("won", ascending=up, kind="stable"), "rd", "won", "pupils",
                   "score")[1]
        assert f.test.cutoff == 60
        assert f"{below} of 25 pupils just below and {above} of 25 just above." in f.sentence


def test_averages_of_the_nearest_rows_do_not_depend_on_their_order_either():
    rng = np.random.default_rng(5)
    day = np.repeat(np.sort(rng.choice(1500, 60, replace=False)), 30)
    cost = 100 + 15 * (day >= 750) + 12 * np.isin(day, np.unique(day)[[29, 30]])
    df = pd.DataFrame({"date": _dates(day), "price": (cost + rng.normal(0, 25, day.size)).round(1)})
    told = set()
    for up in (True, False):
        f = _asked(df.sort_values("price", ascending=up), "its", "price", "chips")[1]
        told |= {f.sentence}
        said = re.search(r"of the (\d+) chips just before is \S+ and of the (\d+) just after",
                         f.sentence)
        assert said is None or said.groups() == ("30", "30")
    assert len(told) == 1


def test_rows_whose_outcome_nobody_knows_are_there_all_the_same():
    rng, n = np.random.default_rng(1), 900
    day = np.sort(rng.integers(0, 1400, n))
    kind = rng.choice(["text", "picture"], n, p=[0.6, 0.4])
    firm = np.where(rng.random(n) < 0.06, "G", rng.choice(list("ABCDEF"), n)).astype(object)
    there = (day >= 690) & (day < 760) & (kind == "picture")
    firm[there] = np.where(rng.random(there.sum()) < 0.9, "G", "A")
    firm[rng.random(n) < 1 / 3] = None
    df = pd.DataFrame({"date": _dates(day), "kind": kind, "firm": firm})
    table, f = _asked(df, "did", "firm = G", "visits", group="kind = picture", kind="spell")
    x = table["date"].values
    here = df[(x >= f.test.cutoff) & (x < f.test.end) & (kind == "picture")]
    assert len(here) > here.firm.notna().sum() > 9
    assert (f"There are {len(here)} visits with kind = picture at that time, and firm is known for "
            f"{here.firm.notna().sum()} of them.") in f.sentence


def test_rows_without_a_date_are_not_used():
    rng = np.random.default_rng(1)
    k = np.repeat(np.arange(200), rng.integers(1, 7, 200))
    day = np.sort(rng.choice(2500, 200, replace=False))
    opened = rng.random(200) < np.where(day < 1250, 0.8, 0.2)
    df = pd.DataFrame({"date": _dates(day[k]), "open": np.where(opened[k], "yes", "no")})
    df.loc[rng.random(len(df)) < 0.3, "date"] = None
    f = _asked(df, "its", "open")[1]
    assert f"so the {df.date.notna().sum()} rows used here count as " in f.sentence


# ---------------------------------------------------------------------------------------
# one day with many rows
# ---------------------------------------------------------------------------------------

DAY = "2021-04-15"  # day 1200


def _near_the_end(seed, before=20, giant=16, after=8, boost=1.7, n=1300, step=0.0):
    """Firm G has a few rows over four years, then many on one day, ``boost`` higher, and a few
    later on. The others have 1,300 rows on days of their own."""
    rng = np.random.default_rng(seed)
    day = np.r_[rng.integers(0, 1600, n), rng.integers(0, 1200, before), [1200] * giant,
                rng.integers(1215, 1600, after)]
    firm = np.r_[rng.choice(list("ABC"), n), ["G"] * (before + giant + after)]
    y = rng.normal(0, 1, day.size) + (firm == "G") * (boost * (day == 1200) + step * (day >= 1200))
    return pd.DataFrame({"date": _dates(day), "firm": firm, "score": y.round(3)})


def _single(df, day=DAY, **more):
    at = pd.Timestamp(day)  # the night before
    f = _asked(df, "did" if more else "its", "score", at=at.year + (at.dayofyear - 1.5) / 365,
               **more)[1]
    assert f.test.clear
    return next((c for c in f.checks if c.name == "no single day"), None)


@pytest.mark.parametrize("more", [{"seed": 19}, {"seed": 2, "giant": 20, "after": 9, "boost": 1.6,
                                                "n": 1700}])
def test_what_is_gone_without_one_day_does_not_remain(more):
    """A jump of +1.33 that is −0.61 without the 16 rows of one day: "remains without any one
    day". In the second table nothing was said, because too few periods were left for the check,
    though enough for the finding itself."""
    df = _near_the_end(**more)
    c, here = _single(df, group="firm = G"), int((df.date == DAY).sum())
    assert c.passed is None and c.needed
    assert re.fullmatch(f"mostly gone without the {here} rows of {DAY}, but that is [34][0-9]% of "
                        "the rows on one side of the comparison: chance can do as much", c.detail)


def test_what_lasts_remains():
    c = _single(_near_the_end(3, before=60, giant=12, after=40, boost=0.0, step=2.0),
                group="firm = G")
    assert c.passed is True


def test_it_says_how_many_days_it_asked_about():
    """Of very many days only those with the most rows are left out, one by one."""
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(0, 1500, 30_000))
    df = pd.DataFrame({"date": _dates(day), "score": rng.normal(0.5 * (day >= 750), 1)})
    c = _single(df, str(pd.Timestamp("2018-01-01") + pd.Timedelta(days=750))[:10])
    assert c.passed
    assert re.fullmatch("remains without any one of the [0-9]+ days with the most rows", c.detail)


def test_one_day_of_the_others_can_make_the_jump_as_well():
    """The launch is one of the others, whom firm M is compared with."""
    df = _near_the_end(16)
    rng = np.random.default_rng(16)
    df["firm"] = np.where(df.firm == "G", rng.choice(list("ABCD"), len(df)), "M")
    c, here = _single(df, group="firm = M"), int((df.date == DAY).sum())
    assert c.passed is False and c.decisive
    assert c.detail.startswith(f"mostly gone without the {here} rows of {DAY}: ")


def test_all_rows_of_that_day_are_counted():
    """40 rows of one day count as 5, and the check told of 5."""
    rng = np.random.default_rng(1)
    day = np.sort(np.r_[rng.choice(np.setdiff1d(np.arange(0, 900), [450]), 30, False), 450])
    size = rng.integers(8, 18, day.size)
    size[day == 450] = 40
    lot = rng.normal(0, 0.17, day.size) + 1.5 * (day == 450) + 0.38 * (day > 450)
    k = np.repeat(np.arange(day.size), size)
    df = pd.DataFrame({"date": _dates(day[k]), "score": lot[k] + rng.normal(0, 0.985, k.size)})
    c = _single(df, "2019-03-27")
    assert c.passed is False
    assert c.detail.startswith("mostly gone without the 40 rows of 2019-03-27: ")
