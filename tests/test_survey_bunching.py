"""The bunching family: do rows respond to the thresholds the user named?"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import typed_frame
from natex.intake.analyst import study
from natex.survey.families.bunching import run_bunching
from natex.survey.registry import DeclaredInputs


def ask(df, thresholds, seed=0, **declared):
    """The family alone, on a table read the way the survey reads it."""
    intake = study(df, rng=np.random.default_rng(seed))
    frame, _ = typed_frame(df)
    art = {}
    res = run_bunching(frame, intake, DeclaredInputs(thresholds=thresholds, **declared), None,
                       None, np.random.default_rng(seed), Path("."), art)
    return res, art["thresholds"] if "thresholds" in art else []


def credible(*columns, draws=20):
    """Share of verdicts "credible" over draws of several (column, threshold) pairs."""
    return np.mean([ask(pd.DataFrame({"v": make(np.random.default_rng(1000 + s))}),
                        {"v": threshold}, s)[0].status == "credible"
                    for make, threshold in columns for s in range(draws)])


# ------------------------------------------------------------------ what is found


def test_rows_piling_up_around_the_threshold_are_found():
    """A pile on both sides leaves the two sides equal, so a jump test cannot see it."""
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(50_000, 15_000, 2760), rng.normal(50_000, 800, 240)]
    res, _ = ask(pd.DataFrame({"income": x}), {"income": 50_000.0})
    assert res.status == "credible", res.reason
    assert res.reason.startswith("Rows pile up at income = 50,000: ")
    k = res.key_numbers
    assert (k["column"], k["threshold"], k["side"]) == ("income", 50_000.0, "both sides")
    assert k["excess"] == pytest.approx(k["rows"] - k["usual"])
    assert k["ci_low"] < 240 < k["ci_high"] and k["share"] == pytest.approx(0.08, abs=0.02)
    assert k["corrected_p"] <= 0.001


def test_rows_exactly_at_the_threshold_are_found():
    rng = np.random.default_rng(2)
    x = np.r_[rng.uniform(0, 100, 2820), np.full(180, 50.0)]
    res, _ = ask(pd.DataFrame({"share": x}), {"share": 50.0})
    assert res.status == "credible", res.reason
    assert "most of the extra ones at exactly 50" in res.reason
    assert res.key_numbers["excess"] == pytest.approx(180, abs=30)


def test_the_clearest_threshold_comes_first():
    """The old headline mixed the numbers of the first threshold with the p-value of another."""
    rng = np.random.default_rng(3)
    x = np.r_[rng.uniform(0, 100, 3000), rng.normal(70, 0.5, 200)]
    res, art = ask(pd.DataFrame({"v": x}), {"v": (30.0, 70.0)})
    assert res.status == "credible" and res.key_numbers["threshold"] == 70.0
    assert [a["key"] for a in art] == ["v=70", "v=30"]
    rows = res.diagnostics["per_threshold"]
    assert rows["v=70"]["status"] == "credible" and rows["v=30"]["status"] == "null"
    assert "No clear pile at v = 30" in rows["v=30"]["reason"]


def test_dates_are_thresholds_too():
    """Births moved to just before a new rule: named as a date, answered as a date."""
    rng = np.random.default_rng(4)
    day = np.r_[rng.integers(0, 3650, 3000), 1826 + rng.integers(-20, 0, 200)]
    df = pd.DataFrame({"born": (pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D"))
                       .strftime("%Y-%m-%d")})
    res, _ = ask(df, {"born": 2020.0})
    assert res.status == "credible", res.reason
    assert "Rows pile up at Jan 2020" in res.reason and res.key_numbers["side"] == "below"
    assert "information-free" in " ".join(res.diagnostics["caveats"])


# ------------------------------------------------------------------ what is not a pile


def test_the_shape_of_a_distribution_is_not_bunching():
    """A straight line on each side of a bell curve called nearly every threshold a break."""
    assert credible((lambda r: r.normal(100, 15, 2000), 115.0),
                    (lambda r: r.lognormal(np.log(35_000), 0.6, 2000), 40_000.0),
                    (lambda r: 20_000 * (1 - r.random(2000)) ** (-1 / 2), 50_000.0)) <= 0.1


def test_a_null_says_that_the_clearest_range_was_picked():
    """35 rows more, 95% interval +4 to +67, p = 0.33: no reader could put that together. The
    interval is about one range, the p-value about all ranges that were tried."""
    x = np.exp(np.random.default_rng(0).normal(np.log(35_000), 0.6, 2000)).round()
    res, _ = ask(pd.DataFrame({"income": x}), {"income": 40_000.0})
    assert res.status == "null" and res.key_numbers["ci_low"] > 0
    assert "some range around it is as clear as that with p = 0.3" in res.reason, res.reason


def test_whole_and_round_numbers_are_not_bunching():
    """Bins of unequal numbers of ages, and round incomes, used to count as pile-ups."""
    def rounded(r):
        x = r.uniform(20_000, 90_000, 3000)
        return np.where(r.random(3000) < 0.3, 5000 * np.round(x / 5000), x)

    assert credible((lambda r: r.integers(18, 65, 2000), 25.0), (rounded, 50_000.0)) <= 0.1
    res, _ = ask(pd.DataFrame({"rating": np.random.default_rng(0).integers(1, 6, 1000)}),
                 {"rating": 3.0})
    assert res.status == "inconclusive" and "different values (5)" in res.reason


def test_a_window_does_not_hide_the_other_values_that_people_round_to():
    """With a window of 5,000 every table with rounded incomes had a credible pile at 50,000."""
    def pay(seed, extra):
        r = np.random.default_rng(seed)
        x = r.uniform(20_000, 90_000, 3000)
        x = np.where(r.random(3000) < 0.3, 5000 * np.round(x / 5000), x)
        return ask(pd.DataFrame({"pay": np.r_[x, np.full(extra, 50_000.0)]}), {"pay": 50_000.0},
                   seed, bunching_window=5000.0)[0]

    plain = [pay(seed, 0) for seed in range(10)]
    assert sum(r.status == "credible" for r in plain) <= 1
    assert all("other multiples of 10,000" in r.reason for r in plain)
    res = pay(0, 250)
    assert res.status == "credible" and "more than at the" in res.reason, res.reason


def test_focal_values_near_the_threshold_are_named_and_not_counted():
    """40 hours a week and prices of 49.99 are there with or without a limit at 35 or 50."""
    said = []
    for seed in range(6):
        r = np.random.default_rng(seed)
        usual = np.round(np.clip(r.normal(37, 9, 3000), 1, 80))
        res, _ = ask(pd.DataFrame({"hours": np.where(r.random(3000) < 0.35, 40, usual)}),
                     {"hours": 35.0})
        assert res.status == "null", res.reason
        said.append("rows at exactly 40 are a pile of their own and are not counted" in res.reason)
    assert any(said)

    def prices(extra):
        r = np.random.default_rng(4)
        x = np.floor(np.exp(r.normal(3.5, 0.6, 3000)))
        cents = np.where(r.random(3000) < 0.6, 0.99, r.integers(0, 100, 3000) / 100)
        return pd.DataFrame({"price": np.round(np.r_[x + cents, np.full(extra, 49.99)], 2)})

    assert ask(prices(0), {"price": 50.0})[0].status == "null"
    res, _ = ask(prices(90), {"price": 50.0})
    assert res.status == "credible", res.reason
    assert "other values that end like 49.99" in res.reason
    assert "to 49.99, where" in res.reason  # it said "to 50", which is the other side


def test_a_lasting_jump_in_the_number_of_rows_is_not_bunching():
    rng = np.random.default_rng(5)
    x = np.r_[rng.uniform(0, 50, 2000), rng.uniform(50, 100, 1000)]
    res, art = ask(pd.DataFrame({"v": x}), {"v": 50.0})
    assert res.status == "design", res.reason
    assert "The number of rows drops at v = 50" in res.reason
    assert "not what bunching looks like" in res.reason
    assert res.key_numbers["jump_p"] <= 0.001
    assert art[0]["finding"].grade in ("strong", "moderate")
    assert art[0]["headline"] == "The number of rows drops at v = 50"  # and not a pile


def test_a_wage_is_no_date_because_month_is_in_its_name():
    """A pile of dates may only mean that records were filed then; a pile of wages does not."""
    rng = np.random.default_rng(8)
    def caveats(name, x, at):
        res, _ = ask(pd.DataFrame({name: x, "y": rng.normal(size=x.size)}), {name: at})
        return " ".join(res.diagnostics["caveats"])
    assert "calendar-time column" not in caveats(
        "monthly_wage", np.round(rng.lognormal(8, 0.45, 1500)), 4000.0)
    assert "calendar-time column 'year'" in caveats(
        "year", rng.integers(1950, 2020, 1500), 1985.0)


def test_too_few_rows_on_one_side_say_nothing():
    rng = np.random.default_rng(6)
    x = np.r_[rng.uniform(20.0, 24.9, 67), rng.uniform(25.0, 26.0, 3)]
    res, _ = ask(pd.DataFrame({"v": x}), {"v": 25.0})
    assert res.status == "inconclusive" and "too close to the edge" in res.reason
    row = res.diagnostics["per_threshold"]["v"]
    assert (row["n_left"], row["n_right"]) == (67, 3) and np.isnan(row["p_value"])


# ------------------------------------------------------------------ the figure


def test_a_threshold_in_an_unusable_column_is_named_beside_the_others():
    """A misspelled column was left out without a word next to a threshold that was tested."""
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"income": rng.normal(100, 20, 2000), "name": ["a", "b"] * 1000})
    res, _ = ask(df, {"income": (100.0,), "incom": (100.0,), "name": (1.0,)})
    assert res.status == "null" and res.reason.endswith(
        "Not tested: threshold column 'incom' not in the dataset; "
        "threshold column 'name' is not numeric.")


def test_nothing_lies_below_zero_in_amounts():
    """The number of rows was tested at 1 instead, and "does not jump there" was the answer."""
    debt = np.exp(np.random.default_rng(4).normal(0, 2.2, 1200))
    res, _ = ask(pd.DataFrame({"debt": debt}), {"debt": 0.0})
    assert res.status == "inconclusive", res.reason
    assert np.isnan(res.key_numbers["jump_p"]) and np.isnan(res.key_numbers["p_value"])


def test_the_figure_gets_bins_that_start_at_the_threshold():
    """Bins drawn over the whole range put rows of both sides of the threshold in one bar."""
    rng = np.random.default_rng(7)
    x = np.r_[rng.uniform(0, 100, 2850), rng.uniform(47, 50, 150)]
    _, art = ask(pd.DataFrame({"v": x}), {"v": 50.0})
    a = art[0]
    assert np.isclose(a["edges"], a["threshold"]).sum() == 1
    assert len(a["observed"]) == len(a["expected"]) == len(a["edges"]) - 1
    assert a["edges"][0] < a["window"][0] < 50 < a["window"][1] < a["edges"][-1]
    inside = (a["values"] >= a["edges"][0]) & (a["values"] < a["edges"][-1])
    assert a["observed"].sum() == inside.sum()
    beside = (a["edges"][1:] <= a["window"][0]) | (a["edges"][:-1] >= a["window"][1])
    assert a["expected"][beside].sum() == pytest.approx(a["observed"][beside].sum(), rel=0.05)
