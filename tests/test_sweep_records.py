"""What a table says about itself is no effect, but it tells when the table changed."""

import numpy as np
import pandas as pd
import pytest

from natex.data.records import nobody_knows
from natex.sweep.columns import build_table
from natex.sweep.designs import plan, relations
from natex.sweep.findings import Check
from natex.sweep.report import sweep_page
from natex.sweep.runner import sweep


def _models(n=1200, seed=0, *, filled=False, notes_change=False, effect=0.0):
    """Models published from 2015 to 2024: size, price, who made it, and notes about the row.

    ``filled``: from 2020 on the price is filled in far more often. ``notes_change``: and so are
    the notes. ``effect``: what happens to the size at that date, in standard deviations."""
    rng = np.random.default_rng(seed)
    when = np.sort(rng.uniform(2015, 2025, n))
    late = when >= 2020
    text = np.array([f"taken from page {i}" for i in range(n)], dtype=object)
    some = rng.random(n) < np.where(late & notes_change, 0.8, 0.25)
    price = np.where(
        rng.random(n) < np.where(late & filled, 0.85, 0.3), rng.normal(20, 3, n), np.nan
    )
    size = rng.normal(50, 5, n) + 5 * effect * late
    df = pd.DataFrame({
        "published": pd.to_datetime("2015-01-01") + pd.to_timedelta((when - 2015) * 365.25, "D"),
        "size": size.round(2), "size standard error": rng.uniform(1, 2, n).round(3),
        "price": price.round(2), "maker": rng.choice(["Ada", "Bo", "Cy", "Dee"], n),
        "Notes": np.where(some, text, None),
        "Source type": rng.choice(["paper", "press", "blog"], n),
        "Confidence": rng.choice(["Confident", "Likely", "Speculative"], n),
    })
    return df


def test_columns_about_the_table_are_never_searched():
    table = build_table(_models())
    about = {"Notes", "Source type", "Confidence", "size standard error"}
    assert not about & {v.source for v in table.variables}
    assert {v.source for v in table.records} == about - {"size standard error"}
    assert "how exact" in table.skipped["size standard error"]
    assert "filled in differently" in table.skipped["Notes"]
    for job in plan(table):
        named = [job.running, job.group, job.unit, *job.targets]
        assert not any(k and k.removeprefix("number of rows: ").startswith(tuple(about))
                       for k in named)


def test_a_note_can_be_asked_for_by_name():
    table = build_table(_models(), keep=["Notes is reported", "size standard error"])
    assert {"Notes", "size standard error"} <= {v.source for v in table.variables}


def _of(result, target):
    return next(f for f in result.findings if f.test.target == target)


def _check(f, name):
    return next(c for c in f.checks if c.name == name)


def test_what_changes_together_with_the_notes_is_how_the_table_was_filled_in():
    r = sweep(_models(filled=True, notes_change=True), rng=np.random.default_rng(1), replicas=199)
    filled = _of(r, "price is reported")
    assert filled.grade == "weak" and filled.news
    check = _check(filled, "table kept alike")
    assert check.passed is False and "Notes is reported" in check.detail


def test_an_effect_that_comes_with_other_notes_is_weak():
    r = sweep(_models(filled=True, notes_change=True, effect=2), rng=np.random.default_rng(1),
              replicas=199)
    size = _of(r, "size")
    assert size.grade == "weak" and _check(size, "table kept alike").passed is False
    assert not _check(size, "table kept alike").decisive


def test_notes_that_stay_as_they_were_speak_for_the_event():
    r = sweep(_models(effect=2), rng=np.random.default_rng(1), replicas=199)
    check = _check(_of(r, "size"), "table kept alike")
    assert check.passed and "Notes is reported" in check.detail and "7 looked at" in check.detail


def test_a_cell_that_is_filled_in_is_news_about_the_table():
    rng = np.random.default_rng(5)
    df = _models(n=2400, seed=2).drop(columns=["Notes", "Source type", "Confidence"])
    # one maker only, so that the others are a comparison
    mine = (df["maker"] == "Ada") & (df["published"] >= "2020-01-01")
    known = rng.random(len(df)) < np.where(mine, 0.95, 0.3)
    df["price"] = np.where(known, 20 + rng.normal(size=len(df)), np.nan)
    f = _of(sweep(df, rng=np.random.default_rng(1), replicas=199), "price is reported")
    assert f.test.group == "maker = Ada" and f.news and f.grade == "weak"
    assert all(c.passed for c in f.checks if c.passed is not None)
    check = _check(f, "the world, not the table")
    assert check.passed is None and check.needed


def _holes(rng, *, graded=False, worse=False, months=48, at=24):
    """Security holes per month and grade. ``graded``: from one month on somebody grades all that
    nobody had looked at. ``worse``: from then on there are more critical ones."""
    rows = []
    for m in range(months):
        unknown, critical, low = 60.0, 40.0, 90.0
        if graded and m >= at:
            unknown, critical, low = 6.0, 58.0, 126.0
        if worse and m >= at:
            critical *= 2
        day = (pd.Timestamp("2021-01-01") + pd.DateOffset(months=m)).date().isoformat()
        for grade, mean in (("unknown", unknown), ("critical", critical), ("low", low)):
            rows += [(day, grade)] * int(rng.poisson(mean))
    return pd.DataFrame(rows, columns=["month", "severity"])


def test_a_group_of_which_nobody_knows_anything_says_something_about_the_table():
    r = sweep(_holes(np.random.default_rng(1), graded=True), rng=np.random.default_rng(0))
    told = [f for f in r.findings if "unknown" in f.headline]
    assert told and all(f.news and f.grade == "weak" for f in told)
    for f in told:
        assert _check(f, "the world, not the table").passed is None
    # the others gain what the unknown ones lose: a reason to doubt them
    others = [f for f in r.findings if "unknown" not in f.headline and f.test.group is not None]
    assert all(_check(f, "table kept alike").passed is False for f in others)


def test_it_stays_so_when_another_group_is_left_out_of_the_comparison():
    """The critical ones change at another date, so the unknown ones are compared without them."""
    rng, rows = np.random.default_rng(2), []
    for m in range(60):
        day = (pd.Timestamp("2020-01-01") + pd.DateOffset(months=m)).date().isoformat()
        for k in range(6):
            for grade, mean in (("UNKNOWN", 0.5 if m >= 40 else 60), ("LOW", 50), ("MEDIUM", 90),
                                ("HIGH", 70), ("CRITICAL", 80 if m >= 20 else 25)):
                if n := int(rng.poisson(mean * (1 + k / 4))):
                    rows.append((day, f"firm {k}", grade, n))
    df = pd.DataFrame(rows, columns=["month", "firm", "severity", "count"])
    told = [f for f in sweep(df, rng=np.random.default_rng(0), replicas=199).findings
            if (f.test.group or "").startswith("severity = UNKNOWN") and f.test.clear]
    assert any("without" in f.test.group for f in told)
    assert all(f.news and f.grade == "weak" for f in told)


def test_more_critical_ones_are_no_change_of_the_unknown_ones():
    r = sweep(_holes(np.random.default_rng(1), worse=True), rng=np.random.default_rng(0))
    f = next(f for f in r.findings if "critical" in f.headline)
    assert f.grade != "weak" and all(c.passed for c in f.checks if c.name == "table kept alike")


@pytest.mark.parametrize("word, unknown", [
    ("UNKNOWN", True), ("Not disclosed", True), ("unspecified", True), ("Unclear", True),
    ("not classified", True), ("TBD", True), ("(unknown)", True), ("Unknown soldier", False),
    ("Don't know", False), ("other", False), ("none", False), ("refused", False)])
def test_words_for_what_nobody_knows(word, unknown):
    assert nobody_knows(word) is unknown


def test_a_category_that_names_a_period_is_no_outcome():
    rng = np.random.default_rng(4)
    n = 900
    when = np.sort(rng.uniform(2010, 2025, n))
    record = np.array(["Titan", "Summit", "Fugaku", "Frontier", "Capitan"])
    era = np.clip(((when + rng.normal(0, 0.25, n) - 2010) / 3).astype(int), 0, 4)
    day = pd.to_datetime("2010-01-01") + pd.to_timedelta((when - 2010) * 365.25, "D")
    df = pd.DataFrame({"opened": day.floor("D"), "power": rng.normal(10, 2, n),
                       "owner": rng.choice(["state", "firm", "lab"], n),
                       "largest machine of its day": record[era]})
    table = build_table(df)
    rel = relations(table)
    assert rel.linked("opened", "largest machine of its day = Fugaku")
    assert not rel.linked("opened", "owner = lab")
    named = {k for j in plan(table, rel=rel) for k in (j.group, j.unit, *j.targets) if k}
    assert not any("largest" in k for k in named) and any("owner" in k for k in named)
    r = sweep(df, rng=np.random.default_rng(1), replicas=199)
    assert not any("largest" in f.test.target for f in r.findings)


def test_a_bend_that_nothing_explains_is_weak():
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 100, 4000)
    y = 0.1 * x + 0.5 * np.maximum(x - 60, 0) + rng.normal(0, 3, 4000)
    df = pd.DataFrame({"income": x, "spending": y, "age": rng.integers(18, 80, 4000)})
    bend = _of(sweep(df, rng=np.random.default_rng(1), replicas=199), "spending")
    assert bend.test.kind == "kink" and bend.test.cutoff == pytest.approx(60, abs=3)
    assert bend.grade == "weak" and "curve" in _check(bend, "known rule").detail
    named = sweep(df, rng=np.random.default_rng(1), replicas=199,
                  at=[("income", 60, "the tax allowance ends")])
    assert _of(named, "spending").grade == "strong"


def test_a_running_total_repeats_what_was_added():
    rng = np.random.default_rng(7)
    firm, quarter = np.repeat(np.arange(12), 30), np.tile(np.arange(30), 12)
    sold = rng.poisson(40, firm.size).astype(float)
    total = pd.Series(sold).groupby(firm).cumsum()
    df = pd.DataFrame({"firm": [f"firm {i}" for i in firm], "quarter": quarter, "sold": sold,
                       "sold so far": total, "price": rng.normal(size=firm.size)})
    table = build_table(df.sample(frac=1, random_state=1))
    assert table.skipped["sold so far"] == "the running total of sold"
    assert "sold" in table and "price" in table


def test_the_page_counts_what_a_deciding_check_refutes_and_does_not_list_it(tmp_path):
    r = sweep(_models(effect=2), rng=np.random.default_rng(1), replicas=199)
    _of(r, "size").add(Check("not by definition", False, "it is computed from it", decisive=True))
    refuted = [f for f in r.findings if any(c.decisive and c.passed is False for c in f.checks)]
    assert refuted
    page = sweep_page([r], tmp_path, figures=False)
    listed = {h for h, _ in page["doubtful"]}
    assert not listed & {f.headline for f in refuted}
    assert any(line.startswith(f"{len(refuted)} ") and "refuted" in line for line in page["how"])


def test_more_rows_from_a_new_source_are_no_event():
    """A table of two archives in which the second begins three years later."""
    rng = np.random.default_rng(0)
    rows = [(f"{2018 + m // 12}-{m % 12 + 1:02d}", s, f"{s}{k}")
            for m in range(72) for s, first, n in (("bio", 0, 12), ("arx", 36, 30))
            for k in range(n) if m >= first]
    df = pd.DataFrame(rows, columns=["month", "source", "field"])
    df["papers"] = rng.poisson(40, len(df))
    r = sweep(df, rng=np.random.default_rng(0), replicas=199)
    told = [f for f in r.findings if f.headline.startswith("The number of")]
    assert all(f.grade == "weak" for f in told), [(f.grade, f.headline) for f in told]


def test_a_kind_of_which_nobody_knows_anything_follows_no_rule():
    """Six long runs that hold a pile at 90 days were said to do so by a rule about the data."""
    rng = np.random.default_rng(0)
    hours = np.r_[rng.uniform(10, 1900, 50), np.full(6, 2160.0), rng.uniform(2200, 4000, 10)]
    data = np.where(hours >= 2160, "Unspecified, unreleased", "Common Crawl")
    table = build_table(pd.DataFrame({"hours": hours, "data": data, "y": rng.normal(size=66)}))
    assert not [k for k in relations(table).rules if "Unspecified" in k[1]]
