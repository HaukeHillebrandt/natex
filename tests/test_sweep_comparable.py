"""Has a group anybody to be compared with? (natex.sweep.comparable)"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import Variable, build_table
from natex.sweep.comparable import measured_by, nobody_else, whole
from natex.sweep.designs import Job, run_job
from natex.sweep.figures import lead_figure
from natex.sweep.findings import examine
from natex.sweep.runner import sweep


def _asked(df: pd.DataFrame, target: str, group: str, at: float | None, running: str = "published",
           design: str = "did", replicas: int = 199):
    table = build_table(df)
    return table, next(
        t
        for t in run_job(
            table,
            Job(design, running, (target,), group=group, at=at),
            np.random.default_rng(0),
            replicas=replicas,
        )
        if t.kind == "jump"
    )


def _examined(df: pd.DataFrame, target: str, group: str, at: float, **kw):
    table, test = _asked(df, target, group, at, **kw)
    assert np.isfinite(test.p_value), test.reason
    return table, examine(table, replace(test, q_value=0.001), np.random.default_rng(0))


def _models(share: float, others: float, *, seed: int = 0, n: int = 800, course: bool = False):
    """A data set of texts is used for ``share`` of the language models from mid 2017 on."""
    rng = np.random.default_rng(seed)
    year = np.sort(rng.uniform(2012, 2022, n))
    domain = rng.choice(["Language", "Vision", "Games", "Speech"], n, p=[0.35, 0.35, 0.2, 0.1])
    now = share * ((year - 2012) / 10 if course else year >= 2017.5)
    texts = rng.random(n) < np.where(domain == "Language", now, others)
    rest = np.where(rng.random(n) < 0.5, "ImageNet", "Other")
    day = pd.Timestamp("2012-01-01") + pd.to_timedelta((year - 2012) * 365.25, unit="D")
    return pd.DataFrame({"published": day.date, "domain": domain,
                         "dataset": np.where(texts, "WikiText", rest)})


def test_others_among_which_it_never_occurs_are_no_comparison(tmp_path):
    table, f = _examined(_models(0.45, 0.0), "dataset = WikiText", "domain = Language", 2017.5)
    assert f.test.design == "did" and "others" not in f.headline
    assert f.headline.startswith("The first rows with dataset = WikiText for Language ")
    assert ": 0 of 140 rows before and " in f.sentence
    assert "By lines through the rows on both sides, the share of rows with" in f.sentence
    assert "There is nobody to compare with: no other rows have dataset = WikiText." in f.sentence
    assert "there is no comparison group" in f.assumption
    assert [c.name for c in f.checks if c.passed is False] == ["there before"]
    assert f.grade == "weak"  # it came out then, and that is all
    assert not {"placebo groups", "others stay calm", "parallel before"} & {
        c.name for c in f.checks}
    assert lead_figure(table, f, tmp_path).png.exists()


def test_others_among_which_it_sometimes_occurs_are_one():
    _, f = _examined(_models(0.45, 0.06), "dataset = WikiText", "domain = Language", 2017.5)
    assert "Compared with all other rows, the share of rows with dataset = WikiText" in f.sentence
    assert {"placebo groups", "others stay calm"} <= {c.name for c in f.checks}


def test_a_slow_rise_of_a_group_by_itself_is_no_break():
    """Next to others that are always at zero any course is the gap, and a straight line for a
    background is too little for it."""
    p = [_asked(_models(0.9, 0.0, seed=s, course=True), "dataset = WikiText", "domain = Language",
                None)[1].p_value for s in range(3)]
    assert min(p) > 0.01


def test_a_group_in_which_it_hardly_ever_occurs_gives_no_answer():
    df = _models(0.0, 0.3)
    df.loc[df.index[df["domain"] == "Language"][:1], "dataset"] = "WikiText"
    _, t = _asked(df, "dataset = WikiText", "domain = Language", 2017.5)
    assert (
        np.isnan(t.p_value) and t.reason == "dataset = WikiText hardly ever changes in this group"
    )


def _plants(column: str = "units", seed: int = 0, times: tuple[float, ...] = (1.0, 1.35, 1.45)):
    """Three numbers of ten labs in two years: a share, chips and dollars, one below the other."""
    rng, rows = np.random.default_rng(seed), []
    for lab in range(10):
        for year in (2024, 2025):
            for (unit, size), grows in zip({"share": 0.9, "chips": 3e4, "dollars": 300.0}.items(),
                                           times, strict=True):
                rows.append(("here" if lab % 2 else "there", year, unit,
                             size * grows ** (year - 2024) * np.exp(rng.normal(0, 0.1))))
    return pd.DataFrame(rows, columns=["place", "year", column, "value"])


def _in_plain_numbers(df: pd.DataFrame):
    table = build_table(df)
    return replace(table, unit_names={}, variables=[
        replace(v, values=10.0**v.values, transform="identity") if v.key == "value" and (
            v.transform == "log10") else v for v in table.variables])


@pytest.mark.parametrize("column", ["topic", "what"])
def test_a_column_that_says_in_which_unit_numbers_are_is_known(column):
    """Its name does not say so. Where it does, the numbers are taken apart when the table is
    read (natex.sweep.quantities)."""
    table = _in_plain_numbers(_plants(column))
    assert measured_by(table, table["value"]) == column
    for design, group in (("waves", f"{column} = chips"), ("waves", "place = here"), ("its", None)):
        tests = run_job(table, Job(design, "year = 2025", ("value",), group=group),
                        np.random.default_rng(0), replicas=99)
        assert all(np.isnan(t.p_value) for t in tests), design
    assert nobody_else(table, "year = 2025", f"{column} = chips", "value") == (
        f"{column} says that all other rows are measured in other units")


def test_logarithms_can_be_compared_in_any_unit():
    table = build_table(_plants("what"))
    assert table["value"].transform == "log10" and measured_by(table, table["value"]) is None


def test_states_of_very_different_size_are_no_units_of_measurement():
    rng = np.random.default_rng(0)
    size = np.exp(np.linspace(0, 6, 30))
    df = pd.DataFrame([(f"S{i:02d}", y, "north" if i % 2 else "south", size[i] * 10
                        + rng.normal(0, 1)) for i in range(30) for y in range(1980, 2000)],
                      columns=["state", "year", "region", "people"])
    table = _in_plain_numbers(df.rename(columns={"people": "value"}))
    assert measured_by(table, table["value"]) is None


def test_more_in_numbers_and_less_in_percent_is_weak():
    """Chips go from 30,000 to 40,500 and dollars from 300 to 435: who gains more?"""
    rng, rows = np.random.default_rng(0), []
    for lab in range(12):
        for year in (2024, 2025):
            for kind, size, grows in (("large", 900, 1.3), ("small", 300, 1.6)):
                rows.append((f"Lab{lab}", year, kind, size * (grows if year == 2025 else 1)
                             * np.exp(rng.normal(0, 0.05))))
    table = _in_plain_numbers(pd.DataFrame(rows, columns=["lab", "year", "kind", "value"]))
    test = run_job(table, Job("waves", "year = 2025", ("value",), group="kind = large"),
                   np.random.default_rng(0))[0]
    f = examine(table, replace(test, q_value=0.001), np.random.default_rng(0))
    check = next(c for c in f.checks if c.name == "in percent, too")
    assert check.passed is False and "the other way round" in check.detail and f.grade == "weak"


def _shares(n: int = 40, seed: int = 0, makers: int = 1) -> pd.DataFrame:
    """Six kinds of chips share one market, and one of them takes off in 2015."""
    rng, t = np.random.default_rng(seed), np.arange(n)
    out = []
    for m in range(makers):
        size = np.exp(rng.normal(0, 0.05, (6, n)) + rng.normal(0, 0.5, (6, 1)))
        size[0] *= np.where(t >= n // 2, 4, 1)
        out += [pd.DataFrame({"year": 2015 - n // 2 + t, "country": f"c{m}", "chip": f"k{i}",
                              "share": 100 * size[i] / size.sum(axis=0), "sold": 1000 * size[i]})
                for i in range(6)]
    return pd.concat(out, ignore_index=True)


def test_parts_of_a_whole_are_no_comparison():
    """What one kind of chip gains in market share the others lose, whatever the cause."""
    df = _shares().drop(columns="country")
    table, f = _examined(df, "share", "chip = k0", 2015, running="year")
    assert nobody_else(table, "year", "chip = k0", "share") == (
        "the values of share for every chip always add up to 100, so what one gains the others "
        "lose")
    assert "the others" not in f.headline and "There is nobody to compare with" in f.sentence
    assert nobody_else(table, "year", "chip = k0", "sold") == ""  # they can all sell more
    out = run_job(table, Job("subset", "year", ("share", "sold"), unit="chip"),
                  np.random.default_rng(0), replicas=99)
    assert "no group of them can be compared with the rest" in out[1].reason
    assert np.isnan(out[1].p_value) and np.isfinite(out[0].p_value)


def test_a_sweep_says_what_it_did_not_ask_about_parts_of_a_whole():
    """Each kind has a history of its own. Their average is the whole divided by their number, and
    when one of them takes off all others lose: that is one event."""
    df = _shares().drop(columns=["country", "sold"])
    df = df[(df.chip != "k5") | (df.year >= 2010)]  # from then on there are six instead of five
    df["share"] *= 100 / df.groupby("year")["share"].transform("sum")
    out = sweep(df, rng=np.random.default_rng(0), replicas=99)
    told = [(f.test.group, f.test.cutoff, f.evidence.get("alone"), f.grade) for f in out.findings]
    assert told == [("chip = k0", 2015.0, True, "moderate")]
    assert any("for every chip always add up to 100, so what one gains the others lose: each of "
               "them was only compared with its own past" in n for n in out.notes), out.notes
    assert any("5 other parts change at the same time as share for chip = k0" in n
               for n in out.notes), out.notes


def test_parts_of_a_whole_are_found_within_every_country():
    table = build_table(_shares(makers=4))
    assert "add up to 100" in nobody_else(table, "year", "chip = k0", "share")
    assert nobody_else(table, "year", "country = c0", "share") == ""  # each has 100 of its own


def test_a_sum_that_is_always_the_same_by_chance_is_no_whole():
    """A thousand firms of which each has good and bad years, and people who keep their schooling
    while they change jobs."""
    rng = np.random.default_rng(0)
    firms = pd.DataFrame({"year": np.tile(np.arange(2000, 2020), 1000),
                          "firm": np.repeat([f"f{i}" for i in range(1000)], 20),
                          "y": rng.normal(10, 1, 20000)})
    table = build_table(firms)
    assert whole(table, "year", "firm", table["y"]) is None
    people = pd.DataFrame({"year": np.tile(np.arange(2000, 2020), 200),
                           "who": np.repeat([f"p{i}" for i in range(200)], 20),
                           "job": rng.choice(["nurse", "cook", "clerk"], 4000),
                           "educ": np.repeat(rng.integers(8, 20, 200), 20)})
    table = build_table(people)
    assert whole(table, "year", "job", Variable("educ", "educ", "numeric", people["educ"].to_numpy(
        dtype=float))) is None
