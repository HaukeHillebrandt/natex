"""Helpers behind exhaustive role enumeration: ``Dataset.with_outcome`` (a
row-aligned outcome swap for per-outcome effect estimation at one discovered
boundary) and ``mechanical_step_column`` (a treatment that is a global
deterministic step in a time column is the design's own adoption boundary,
not a scannable natural experiment — issue #52)."""

import importlib

import numpy as np
import pandas as pd
import pytest
from survey_helpers import run_family
from typer.testing import CliRunner

from natex.cli import app
from natex.data.spec import Dataset, DatasetSpec
from natex.discover import enumerate_role_configs
from natex.intake.profiler import mechanical_step_column, profile
from natex.rdd.search import search_across
from natex.sweep.columns import Variable

natex_discover = importlib.import_module("natex.discover")  # natex.discover is the function


def test_with_outcome_swaps_the_outcome_column_without_redoing_row_deletion():
    df = pd.DataFrame({
        "T": [0, 1, 0, 1, 0, 1],
        "z": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "w": [9.0, 8.0, 7.0, 6.0, 5.0, 4.0],
    })
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["z"], covariates=["z"]))
    other = ds.with_outcome("w")
    assert other.spec.outcome == "w"
    assert other.n == ds.n
    assert other.df.index.equals(ds.df.index)  # same rows, same order: members stay aligned
    np.testing.assert_array_equal(other.y, df["w"].to_numpy())
    assert ds.spec.outcome == "y"  # the original is untouched
    with pytest.raises(ValueError, match="not in dataframe"):
        ds.with_outcome("nope")


def test_mechanical_step_column_names_the_time_column_of_a_global_step():
    years = np.repeat(np.arange(2000, 2010), 3).astype(float)
    df = pd.DataFrame({
        "year": years,
        "post": (years >= 2005).astype(int),
        "mixed": (np.arange(30) % 2).astype(int),
    })
    assert mechanical_step_column(df, "post", ["year"]) == "year"
    assert mechanical_step_column(df, "mixed", ["year"]) is None  # not a step in time
    assert mechanical_step_column(df, "post", []) is None  # no time column offered


def test_states_over_years_are_not_searched_again_as_zones_over_years():
    """The search for a treated group tries zones anyway. With a second pair, the same half of
    the states won under the names of its 13 members, and not as "zone = north"."""
    df = pd.DataFrame([(f"s{i}", y, "north" if i < 6 else "south", int(i < 6 and y > 2005))
                       for i in range(12) for y in range(2000, 2012)],
                      columns=["state", "year", "zone", "law"])
    df["wage"] = np.random.default_rng(0).normal(size=len(df))

    def panels(frame):
        columns = [c for c in frame if c not in ("law", "wage")]
        ds = Dataset(frame, DatasetSpec(treatment="law", outcome="wage", forcing=[],
                                        covariates=columns, time="year", unit=columns[0]))
        return enumerate_role_configs(ds, profile(frame), "did")[1]["panels"]

    assert panels(df) == [["state", "year"]]
    assert panels(df[["zone", "year", "law", "wage"]]) == [["zone", "year"]]  # better than none


def test_a_mostly_empty_column_is_searched_alone():
    """Together with the others it would cost them the rows in which it is missing."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({name: rng.normal(size=300) for name in ("a", "b", "c", "rare")})
    df.loc[rng.random(300) < 0.7, "rare"] = np.nan
    df["t"] = rng.integers(0, 2, 300)
    data = Dataset(df, DatasetSpec(treatment="t", outcome=None, forcing=["a"], covariates=["a"]))
    sets = [c.forcing for c in enumerate_role_configs(data, profile(df), "rdd")[0]]
    assert ["a", "b", "c"] in sets
    assert [names for names in sets if "rare" in names] == [["rare"]]


def table_of_numbers(names: list[str], n: int = 400) -> pd.DataFrame:
    """Independent numbers; a yes/no treatment ``t`` goes with the last two of them."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({name: rng.normal(size=n) for name in names})
    odds = np.exp(1.5 * df[names[-1]] + 1.5 * df[names[-2]])
    df["t"] = (rng.random(n) < odds / (1 + odds)) * 1
    return df.assign(answer=df["t"] * 5.0 + df[names[0]] ** 2)


@pytest.mark.parametrize("n_columns", [6, 10, 13])
def test_the_order_of_the_columns_does_not_decide_which_pairs_are_searched(n_columns):
    """Pairs were formed from the first four running variables: the same rule in the first two
    columns was found in 8 of 8 tables, and in the last two in none."""
    names = [f"x{i:02d}" for i in range(n_columns)]
    df, spec = table_of_numbers(names), dict(treatment="t", outcome="answer", forcing=["x00"])
    pairs, said = [], []
    for order in (names, names[::-1], names[3:] + names[:3]):
        data = Dataset(df[[*order, "t", "answer"]], DatasetSpec(covariates=["x00"], **spec))
        configs, space = enumerate_role_configs(data, profile(data.df_input), "rdd")
        pairs.append({frozenset(c.forcing) for c in configs if len(c.forcing) == 2})
        said.append({t: set(columns) for t, columns in space["not_paired"].items()})
        assert sum(len(c.forcing) == n_columns for c in configs) == 1  # and all together
    assert pairs[0] == pairs[1] == pairs[2] and frozenset(names[-2:]) in pairs[0]
    assert len(pairs[0]) == {6: 15, 10: 45, 13: 45}[n_columns]
    left = {name for name in names if not any(name in pair for pair in pairs[0])}
    assert said == [{"t": left} if left else {}] * 3


def test_which_pairs_are_searched_never_depends_on_the_outcome():
    names = [f"x{i:02d}" for i in range(13)]
    df = table_of_numbers(names)
    pairs = []
    for answer in (df["answer"], df["x05"] * 10, -df["x07"]):
        data = Dataset(df.assign(answer=answer), DatasetSpec(
            treatment="t", outcome="answer", forcing=["x00"], covariates=["x00"]))
        pairs.append([c.forcing for c in enumerate_role_configs(
            data, profile(data.df_input), "rdd")[0] if len(c.forcing) == 2])
    assert pairs[0] == pairs[1] == pairs[2]


def test_what_was_not_searched_in_pairs_or_in_all_rows_is_said(monkeypatch, tmp_path):
    """The joint search looked at 5,000 rows of any larger table and kept it to itself."""
    monkeypatch.setattr(natex_discover, "MOST_PAIRED", 2)
    monkeypatch.setattr(natex_discover, "MOST_ROWS", 300)
    df = table_of_numbers(["age", "income", "size", "score"])
    df.to_csv(tmp_path / "people.csv", index=False)
    pairs = ("t: pairs were formed of the 2 running variables that go most with it. Searched only "
             "alone and all together: age, income")
    rows = ("t: the searches over several running variables together looked at 300 of 400 rows, "
            "drawn at random, so a small jump may have been missed")
    for budget, expected in ((400_000, [pairs]), (0, [pairs, rows])):
        monkeypatch.setattr(natex_discover, "ROWS_IN_ALL", budget)
        survey = run_family(df, "rdd", treatment="t", outcomes=("answer",))
        assert survey.diagnostics["searched"]["notes"] == expected
        assert [c for c in survey.diagnostics["caveats"] if c in (pairs, rows)] == expected
        done = CliRunner().invoke(app, [
            "discover", str(tmp_path / "people.csv"), "--treatment", "t", "--outcome", "answer",
            "--out", str(tmp_path / "out")])
        assert done.exit_code == 0, done.output
        report = (tmp_path / "out" / "discover_report.md").read_text(encoding="utf-8")
        for note in (pairs, rows):
            assert (note in done.output) == (f"- {note}" in report) == (note in expected)


def test_few_searches_look_at_all_rows_of_a_large_table():
    """Treated 30% on one side of an oblique line and 55% on the other: too little to see in
    5,000 rows."""
    rng, n = np.random.default_rng(702), 20_000
    x = rng.random((n, 2))
    t = (rng.random(n) < np.where(x[:, 0] + 2 * x[:, 1] > 1.5, 0.55, 0.30)) * 1.0
    columns = [Variable(c, c, "numeric", v, "identity") for c, v in zip("ab", x.T)]
    few, every = (search_across(columns, t, None, np.random.default_rng(0), most_rows=rows)
                  for rows in (5000, n))
    assert (few.looked, few.n_rows) == (5000, n) and (every.looked, every.n_rows) == (None, n)
    assert few.tests[0].p_value > 0.05 >= every.tests[0].p_value
    assert np.isfinite(few.tests[0].position).sum() > 5000 * 0.05  # places use all rows


def test_the_rows_of_sampled_units_are_counted():
    """Units that never move are sampled as a whole: 100 of 400, with five rows each."""
    rng, unit = np.random.default_rng(1), np.repeat(np.arange(400), 5)
    columns = [Variable(c, c, "numeric", rng.random(400)[unit], "identity") for c in "ab"]
    found = search_across(columns, rng.integers(0, 2, 400)[unit] * 1.0, unit, rng, most_rows=100)
    assert (found.looked, found.n_rows) == (500, 2000)
