"""Columns that only repeat another one are named, not searched."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep import derived
from natex.sweep.columns import build_table


def _monthly(n=108, seed=0):
    """A monthly series the way textbooks ship it: with logs, trends, lags and dummies."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    month = (t - 1) % 12 + 1
    accidents = np.round(40000 + 900 * np.sin(month) + rng.normal(0, 1500, n))
    price = np.round(100 * np.exp(np.cumsum(rng.normal(0.004, 0.01, n))), 2)
    df = pd.DataFrame({"year": 1981 + (t - 1) // 12, "t": t, "tsq": t**2, "accidents": accidents,
                       "laccidents": np.log(accidents).astype(np.float32), "price": price,
                       "beltlaw": (t >= 61).astype(int), "speedlaw": (t >= 77).astype(int)})
    df["accidents_1"] = df["accidents"].shift(1)
    df["dprice"] = df["price"].diff()
    df["gprice"] = 100 * df["price"].pct_change()
    df["belt_t"] = df["beltlaw"] * df["t"]
    df["nobelt"] = 1 - df["beltlaw"]
    df["dprice_1"] = df["dprice"].shift(1)
    df["ldeaths_1"] = np.log(accidents / 100) # another unit, a period earlier
    df["ldeaths_1"] = df["ldeaths_1"].shift(1)
    df["deaths"] = rng.poisson(9, n) + 2
    df["ldeaths"] = np.log(df["deaths"]).astype(np.float32)
    df["belt_laccidents"] = df["beltlaw"] * df["laccidents"]
    df["accidentsfitted"] = 40000 + 3.0 * df["t"]
    for k, name in ((2, "feb"), (3, "mar"), (12, "dec")):
        df[name] = (month == k).astype(int)
    df["d85"] = (df["year"] == 1985).astype(int)
    return df


def test_copies_of_other_columns_are_skipped_with_the_reason():
    table = build_table(_monthly())
    left = {v.key for v in table.variables if v.transform != "reported"}
    assert left == {"year", "t", "accidents", "price", "beltlaw", "speedlaw", "deaths"}
    why = {k: table.skipped[k] for k in (
        "tsq", "laccidents", "accidents_1", "dprice", "gprice", "belt_t", "feb", "d85",
        "dprice_1", "ldeaths", "belt_laccidents", "accidentsfitted", "ldeaths_1")}
    assert why == {
        "tsq": "the square of t", "laccidents": "the logarithm of accidents",
        "accidents_1": "accidents, 1 period earlier", "dprice": "the change in price",
        "gprice": "the relative change in price", "belt_t": "beltlaw × t",
        "feb": "a mark for the calendar", "d85": "a mark for the calendar",
        "dprice_1": "dprice, 1 period earlier", "ldeaths": "the logarithm of deaths",
        "belt_laccidents": "beltlaw × laccidents",
        "accidentsfitted": "values fitted to accidents",
        "ldeaths_1": "laccidents, 1 period earlier"}
    assert "nobelt" in table["beltlaw"].aliases  # the opposite answer, still found by its name


def test_logs_of_columns_with_zeros_are_copies_too():
    """Hours of training: many firms offer none, so people take log(1 + hours)."""
    rng = np.random.default_rng(3)
    hours = np.round(np.maximum(0, rng.gamma(1.2, 15, 300) - 6), 1)
    df = pd.DataFrame({"hours": hours, "lhours": np.log(1 + hours).astype(np.float32),
                       "spend": np.round(rng.gamma(2, 400, 300) * (rng.random(300) < 0.8), 2)})
    df["ihs_spend"] = np.arcsinh(df["spend"])
    table = build_table(df)
    assert table.skipped["lhours"] == "the logarithm of one plus hours"
    assert table.skipped["ihs_spend"] == "the inverse hyperbolic sine of spend"


def test_logs_with_zeros_left_at_zero_and_signed_copies_are_copies():
    """``lre74`` is the log of earnings, and 0 for those who earned nothing; ``signed`` is the
    margin of the incumbent, once from each party's side; ``part`` is known in some years."""
    rng = np.random.default_rng(3)
    earned = np.where(rng.random(400) < 0.6, 0.0, rng.gamma(2, 3, 400).round(4) + 0.01)
    growth = rng.normal(2, 3, 400).round(2)
    school = rng.integers(3, 18, 400).astype(float)
    with np.errstate(divide="ignore"):
        logged = np.where(earned > 0, np.log(earned), 0.0)
    df = pd.DataFrame({
        "re74": earned, "lre74": logged, "growth": growth,
        "signed": growth * np.where(rng.random(400) < 0.5, 1, -1), "educ": school,
        "part": school * (rng.random(400) < 0.3), "other": rng.normal(size=400)})
    skipped = build_table(df).skipped
    assert skipped["lre74"] == "the logarithm (0 where there is none) of re74"
    assert skipped["signed"] == "growth, with the opposite sign in some rows"
    assert skipped["part"] == "educ in some rows, 0 in the others"
    assert not {"re74", "growth", "educ", "other"} & set(skipped)


def test_unrelated_columns_are_told_apart_at_a_glance(monkeypatch):
    """Every formula was tried on every pair of columns, a minute for a table of 400 columns."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 500))
    # nine in ten amounts are below five, and vanish where thousands have two decimals
    amount = np.where(rng.random(500) < 0.9, rng.integers(0, 5, 500), rng.integers(1000, 9000, 500))
    pairs = [(x**2, x), (5 - x**2, x), (1 / (x + 9), x + 9), (np.log(amount + 1.0), amount),
             ((amount / 1000).round(2), amount)]
    assert [derived.function_of(a, b) for a, b in pairs] == [
        "the square of", "the square of", "the reciprocal of", "the logarithm of one plus",
        "a rescaled copy of"]
    monkeypatch.setattr(derived, "_computed", lambda *a: pytest.fail("tried a formula"))
    assert derived.function_of(y, x) is None and derived.function_of(y, amount) is None


def test_the_shorter_name_is_the_original_wherever_it_stands():
    df = _monthly()[["t", "laccidents", "accidents_1", "accidents"]]
    table = build_table(df)
    assert "accidents" in table and "laccidents" not in table and "accidents_1" not in table


def test_lags_are_found_within_the_units_of_a_panel():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"state": np.repeat([f"S{i}" for i in range(12)], 10),
                       "year": np.tile(np.arange(2000, 2010), 12), "sales": rng.normal(50, 9, 120)})
    df["before"] = df.groupby("state")["sales"].shift(2)
    assert build_table(df).skipped["before"] == "sales, 2 periods earlier"


def test_marks_for_single_units_and_the_change_of_a_policy_repeat_the_panel():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"year": np.tile(np.arange(1980, 1990), 20),
                       "claims": rng.normal(50, 9, 200), "city": np.repeat(np.arange(1, 21), 10)})
    df["zone"] = ((df["city"] % 3 == 0) & (df["year"] >= 1983 + df["city"] % 2)).astype(int)
    df["czone"] = df.groupby("city")["zone"].diff()
    df["grant"] = (df["year"] == 1984 + df["city"] % 3).astype(int)  # for one year only
    df["cgrant"] = df.groupby("city")["grant"].diff().fillna(0)  # 1, then -1
    df["cgrant_1"] = df.groupby("city")["cgrant"].shift()
    df["zone_1"] = df.groupby("city")["zone"].shift()
    df["next_zone"] = df.groupby("city")["zone"].shift(-1)
    for k in (1, 2, 20):
        df[f"c{k}"] = (df["city"] == k).astype(int)
    table = build_table(df)
    assert table.skipped["c2"] == "a mark for city = 2"
    assert table.skipped["czone"] == "the change in zone"
    assert table.skipped["cgrant"] == "the change in grant"
    assert table.skipped["cgrant_1"] == "the change in grant, 1 period earlier"
    assert table.skipped["zone_1"] == "zone, 1 period earlier"
    assert table.skipped["next_zone"] == "zone, 1 period later"
    assert "zone" in table and "claims" in table


def test_a_growing_population_and_two_policies_in_a_row_are_no_copies():
    rng = np.random.default_rng(2)
    n = 60
    df = pd.DataFrame({"year": np.arange(1960, 1960 + n),
                       "population": 50 * np.exp(0.012 * np.arange(n)) + rng.normal(0, 0.12, n),
                       "ban": (np.arange(n) >= 30).astype(int),
                       "tax": (np.arange(n) >= 31).astype(int)})
    table = build_table(df)
    assert {"population", "ban", "tax"} <= {v.key for v in table.variables}


def test_a_cutoff_named_on_a_copy_is_moved_to_the_original():
    from natex.sweep.runner import sweep

    rng = np.random.default_rng(3)
    income = np.exp(rng.normal(10, 1, 900))
    df = pd.DataFrame({"income": income, "log_income": np.log(income),
                       "aid": 5.0 * (income < 20000) + rng.normal(0, 1, 900)})
    out = sweep(df, at=[("log_income", np.log(20000), "the limit")], search=False, replicas=99)
    lead = out.findings[0]
    assert lead.test.running == "income" and 10**lead.test.cutoff == pytest.approx(20000, rel=0.02)


def test_columns_asked_for_by_name_are_kept():
    df = _monthly()
    table = build_table(df, keep=["laccidents"])
    assert "laccidents" in table and "accidents" in table


def test_one_huge_value_makes_no_rule():
    """Training sets grow from a few words to 10^14, and one was entered as 10^26. Next to that one
    all others are nothing, and nothing lies on a straight line. A tax still is a rule, even where a
    few people pay a hundred times as much as the others."""
    rng = np.random.default_rng(0)
    compute, words = 10.0 ** rng.normal(20, 3, 400), np.round(10.0 ** rng.normal(9, 3, 400))
    words[7] = 2.167e26
    assert derived.schedule(compute, words) is None
    assert derived.schedule(np.log(compute), words) is None
    income = np.round(np.exp(rng.normal(10, 1.2, 2000)))
    tax = np.round(0.2 * np.maximum(income - 12_000, 0), -1)  # to the next ten
    assert derived.schedule(income, tax) == pytest.approx([12_000], rel=0.02)


def test_one_wrong_row_makes_no_rule():
    """The logarithm of a salary with a slip in one row is one line, not two that meet nowhere."""
    rng = np.random.default_rng(0)
    salary = np.round(rng.normal(36_000, 8_000, 1800))
    logs = np.log(salary).round(6)
    logs[1507] -= 1.15
    assert derived.schedule(np.log(salary), logs) is None
    assert derived.schedule(salary, np.where(np.arange(1800) == 9, 0, 0.4 * salary)) is None
    capped = np.minimum(0.4 * salary, 14_000)  # a real cap stays one, whatever one row says
    capped[7] = 1
    assert derived.schedule(salary, capped) == pytest.approx([35_000], rel=0.01)
    stepped = 0.4 * salary + 500 * (salary >= 35_000)  # and so does a step of the same slope
    assert derived.schedule(salary, stepped) == pytest.approx([35_000], rel=0.01)
