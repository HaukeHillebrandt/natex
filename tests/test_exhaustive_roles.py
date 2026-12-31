"""Helpers behind exhaustive role enumeration: ``Dataset.with_outcome`` (a
row-aligned outcome swap for per-outcome effect estimation at one discovered
boundary) and ``mechanical_step_column`` (a treatment that is a global
deterministic step in a time column is the design's own adoption boundary,
not a scannable natural experiment — issue #52)."""

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import enumerate_role_configs
from natex.intake.profiler import mechanical_step_column, profile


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
