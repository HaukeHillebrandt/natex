"""Tests for the DiD panel data layer (phase 3, task 1)."""

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.did.panel import build_panel, fixed_attributes, quantile_bins, why_left_out

# ---------------------------------------------------------------------------
# quantile_bins
# ---------------------------------------------------------------------------


def test_quantile_bins_known_codes():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    codes, edges = quantile_bins(x, bins=4)
    np.testing.assert_array_equal(codes, [0, 0, 1, 1, 2, 2, 3, 3])
    assert codes.dtype == np.int64
    assert edges.shape == (5,)
    np.testing.assert_allclose(edges, [1.0, 2.75, 4.5, 6.25, 8.0])


def test_quantile_bins_constant_column_single_bin():
    x = np.full(10, 3.14)
    codes, edges = quantile_bins(x, bins=4)
    np.testing.assert_array_equal(codes, np.zeros(10, dtype=np.int64))
    assert np.unique(codes).size == 1


def test_quantile_bins_monotone_in_x():
    rng = np.random.default_rng(0)
    x = np.sort(rng.normal(size=200))
    codes, _ = quantile_bins(x, bins=5)
    assert np.all(np.diff(codes) >= 0)


def test_quantile_bins_rejects_nonfinite():
    with pytest.raises(ValueError, match="finite"):
        quantile_bins(np.array([1.0, np.nan, 2.0]), bins=2)


# ---------------------------------------------------------------------------
# build_panel on a toy panel DataFrame
# ---------------------------------------------------------------------------


def panel_df() -> pd.DataFrame:
    # 12 rows; 2 categorical dims, 1 continuous dim (12 distinct values),
    # 1 binary 0/1 numeric dim, a unit column, and a time column.
    return pd.DataFrame(
        {
            "group": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "a", "a"],
            "region": ["n", "s", "e", "n", "s", "e", "n", "s", "e", "n", "s", "n"],
            "income": [10.0, 25.0, 3.0, 47.0, 8.0, 31.0, 19.0, 55.0, 2.0, 40.0, 15.0, 22.0],
            "flag": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
            "state": ["CA", "NY", "CA", "TX", "NY", "TX", "CA", "NY", "TX", "CA", "NY", "CA"],
            "year": [1980, 1981, 1982, 1983, 1984, 1985, 1986, 1987, 1988, 1989, 1990, 1991],
            "T": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        }
    )


DIMS = ["group", "region", "income", "flag"]


def panel_dataset() -> Dataset:
    spec = DatasetSpec(
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
        time="year",
        unit="state",
    )
    return Dataset(panel_df(), spec)


def test_build_panel_codes_and_dim_sizes():
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)
    assert panel.n == 12
    assert panel.m == 4
    assert panel.codes.shape == (12, 4)
    assert panel.codes.dtype == np.int64
    assert panel.dim_names == ["group", "region", "income", "flag"]
    # group: {a, b}; region: {e, n, s}; income: 12 distinct -> 4 quantile bins;
    # flag: binary {0, 1} coded by its values, NOT quantile-split.
    assert panel.dim_sizes == (2, 3, 4, 2)


def test_the_treated_group_is_named_by_lasting_attributes_or_by_unit():
    # sales moves over time (it could carry the outcome), rain has gaps (it would delete
    # rows): neither may define a group. The coast and the unit itself may.
    units = ["CA", "NY", "TX"]
    df = pd.DataFrame({"state": np.repeat(units, 6), "year": np.tile(np.arange(6), 3)})
    df["coast"] = (df["state"] != "TX").astype(int)
    df["income_1990"] = df["state"].map({"CA": 30.0, "NY": 28.0, "TX": 20.0})
    df["sales"] = np.arange(18.0)
    df["rain"] = np.where(df["state"] == "CA", np.nan, 1.0)
    df["T"] = ((df["state"] == "CA") & (df["year"] >= 3)).astype(float)
    spec = DatasetSpec(treatment="T", outcome=None, forcing=[], time="year", unit="state",
                       covariates=["year", "coast", "income_1990", "sales"])
    panel = build_panel(Dataset(df, spec))
    assert panel.dim_names == ["coast", "income_1990", "state"]
    assert panel.left_out == {"sales": "the values change within a unit"}
    assert fixed_attributes(df, "state", ["coast", "sales", "rain"]) == ["coast"]
    assert why_left_out(df, ["rain", "sales"], "year", "state") == {
        "rain": "some values are missing", "sales": "the values change within a unit"}


def test_a_column_that_only_tells_the_date_names_no_group():
    """Without a unit, "post" and "era" split every group at the date of the policy itself."""
    year = np.repeat([2000, 2001, 2002, 2003], 6)
    df = pd.DataFrame({"year": year, "region": list("aabbcc") * 4, "post": (year >= 2002) * 1,
                       "era": np.where(year >= 2002, "new", "old"), "gdp": 1.5 * year,
                       "T": np.arange(24) % 2})
    columns = ["region", "post", "era", "gdp"]
    spec = DatasetSpec(treatment="T", outcome=None, forcing=[], time="year", covariates=columns)
    panel = build_panel(Dataset(df, spec))
    assert panel.dim_names == ["region"]
    assert panel.left_out == dict.fromkeys(columns[1:], "the values tell only the period")
    named = df.assign(note=[f"row {i}" for i in range(24)])
    assert why_left_out(named, ["note"], "year", None) == {
        "note": "the values name single rows or tell the time"}
    # with one row per date every column has one value per date, and it says nothing
    assert build_panel(Dataset(df.assign(year=np.arange(24)), spec)).dim_names == columns


def test_the_treatment_in_other_words_is_left_out_with_that_reason():
    """People without units: "arm" neither names single rows nor tells the time."""
    year, arm = np.repeat([2000, 2001, 2002, 2003], 9), np.arange(36) % 3
    df = pd.DataFrame({"year": year, "town": list("aabbccaab") * 4} | {
        f"drug_{name}": (arm == i) * 1 for i, name in enumerate("abc")})
    df["label"] = np.where(arm == 0, "drug a", "no drug a")
    spec = DatasetSpec(treatment="drug_a", outcome=None, forcing=[], time="year",
                       covariates=["town", "drug_b", "drug_c", "label"])
    panel = build_panel(Dataset(df, spec))
    another = "it is another answer to the same question as drug_a (no row has both)"
    assert panel.dim_names == ["town"] and panel.left_out == {
        "drug_b": another, "drug_c": another, "label": "it is drug_a in other words"}


def test_build_panel_binary_column_not_quantile_split():
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)
    j = panel.dim_names.index("flag")
    np.testing.assert_allclose(np.asarray(panel.dim_values[j], dtype=float), [0.0, 1.0])
    np.testing.assert_array_equal(panel.codes[:, j], panel_df()["flag"].to_numpy())


def test_build_panel_arrays_and_unit():
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)
    np.testing.assert_allclose(panel.t, panel_df()["year"].to_numpy(dtype=float))
    np.testing.assert_allclose(panel.theta, panel_df()["T"].to_numpy(dtype=float))
    assert panel.y is not None
    np.testing.assert_allclose(panel.y, panel_df()["y"].to_numpy(dtype=float))
    # unit codes decode back to the original state labels
    decoded = np.asarray(panel.unit_values)[panel.unit]
    np.testing.assert_array_equal(decoded, panel_df()["state"].to_numpy())
    assert panel.unit.dtype == np.int64
    assert panel.unit.min() >= 0
    assert panel.unit.max() == len(panel.unit_values) - 1


def test_profile_id_equal_iff_codes_equal():
    df = panel_df()
    # duplicate row 0's dim values into row 11 so at least one profile repeats
    for c in ["group", "region", "income", "flag"]:
        df.loc[11, c] = df.loc[0, c]
    spec = DatasetSpec(
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
        time="year",
        unit="state",
    )
    panel = build_panel(Dataset(df, spec), dims=DIMS, bins=4)
    pid = panel.profile_id
    assert pid.shape == (12,)
    assert pid[0] == pid[11]
    for i in range(panel.n):
        for k in range(panel.n):
            same_codes = bool(np.all(panel.codes[i] == panel.codes[k]))
            assert (pid[i] == pid[k]) == same_codes


def test_subset_mask_matches_pandas_reimplementation():
    df = panel_df()
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)

    def masks_for(allowed: dict[str, list]) -> list[np.ndarray]:
        out = []
        for j, name in enumerate(panel.dim_names):
            if name in allowed:
                out.append(np.isin(panel.dim_values[j], allowed[name]))
            else:
                out.append(np.ones(len(panel.dim_values[j]), dtype=bool))
        return out

    # subset 1: group in {a}
    got = panel.subset_mask(masks_for({"group": ["a"]}))
    np.testing.assert_array_equal(got, df["group"].isin(["a"]).to_numpy())
    # subset 2: group in {b} AND region in {n, s}
    got = panel.subset_mask(masks_for({"group": ["b"], "region": ["n", "s"]}))
    expected = (df["group"].isin(["b"]) & df["region"].isin(["n", "s"])).to_numpy()
    np.testing.assert_array_equal(got, expected)
    # subset 3: flag in {1} AND region in {e}
    got = panel.subset_mask(masks_for({"flag": [1], "region": ["e"]}))
    expected = (df["flag"].isin([1]) & df["region"].isin(["e"])).to_numpy()
    np.testing.assert_array_equal(got, expected)


def test_subset_mask_all_true_is_full_dataset():
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)
    full = [np.ones(k, dtype=bool) for k in panel.dim_sizes]
    assert panel.subset_mask(full).all()


def test_build_panel_unit_defaults_to_profile_id():
    spec = DatasetSpec(
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
        time="year",
    )
    panel = build_panel(Dataset(panel_df(), spec), bins=4)
    # each profile is one unit: unit codes partition exactly like profile_id
    pid = panel.profile_id
    for i in range(panel.n):
        for k in range(panel.n):
            assert (panel.unit[i] == panel.unit[k]) == (pid[i] == pid[k])
    assert panel.unit.min() >= 0
    assert panel.unit.max() == len(panel.unit_values) - 1


def test_build_panel_requires_time():
    spec = DatasetSpec(
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
    )
    ds = Dataset(panel_df(), spec)
    with pytest.raises(ValueError, match="time"):
        build_panel(ds)


# ---------------------------------------------------------------------------
# DatasetSpec unit/time validation, empty forcing
# ---------------------------------------------------------------------------


def test_missing_unit_column_raises():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=[], covariates=["group"], time="year", unit="nope"
    )
    with pytest.raises(ValueError, match="unit"):
        Dataset(panel_df(), spec)


def test_missing_time_column_raises():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=[], covariates=["group"], time="nope", unit="state"
    )
    with pytest.raises(ValueError, match="time"):
        Dataset(panel_df(), spec)


def test_nonnumeric_time_column_raises():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=[], covariates=["group"], time="state"
    )
    with pytest.raises(ValueError, match="time"):
        Dataset(panel_df(), spec)


def test_nan_unit_and_time_rows_dropped_never_outcome():
    df = panel_df()
    df.loc[2, "state"] = np.nan
    df.loc[5, "year"] = np.nan
    df.loc[7, "y"] = np.nan  # outcome NaN must NOT drop the row
    spec = DatasetSpec(
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
        time="year",
        unit="state",
    )
    ds = Dataset(df, spec)
    assert ds.n == 10  # rows 2 and 5 dropped; row 7 kept
    assert np.isnan(ds.y).sum() == 1


# ---------------------------------------------------------------------------
# issue #27: float64 precision loss on large integer time columns
# ---------------------------------------------------------------------------


def _time_dataset(times) -> Dataset:
    n = len(times)
    df = pd.DataFrame(
        {
            "g": (["a", "b"] * n)[:n],
            "T": np.linspace(0.0, 1.0, n),
            "t": times,
        }
    )
    spec = DatasetSpec(
        treatment="T", outcome=None, forcing=[], covariates=["g"], time="t"
    )
    return Dataset(df, spec)


def test_issue_27_large_int_times_origin_normalized():
    # float64 ulp at 1e18 is 128: naive conversion collapses ns-scale
    # timestamps to a single value. Integer times are shifted by their min in
    # exact int64 arithmetic; the offset is recorded on the panel.
    times = np.int64(10**18) + np.arange(8, dtype=np.int64)
    panel = build_panel(_time_dataset(times))
    assert np.unique(panel.t).size == 8
    np.testing.assert_array_equal(panel.t, np.arange(8, dtype=float))
    assert panel.t_origin == float(10**18)


def test_issue_27_partial_collapse_not_silent():
    # 8 distinct raw times previously collapsed SILENTLY to 2 distinct floats;
    # after origin normalization the full time structure survives.
    times = np.int64(10**18) + np.array(
        [0, 1, 2, 3, 1000, 1001, 1002, 1003], dtype=np.int64
    )
    panel = build_panel(_time_dataset(times))
    assert np.unique(panel.t).size == 8
    np.testing.assert_array_equal(
        panel.t, np.array([0, 1, 2, 3, 1000, 1001, 1002, 1003], dtype=float)
    )
    assert panel.t_origin == float(10**18)


def test_issue_27_still_collapsing_raises_diagnostic():
    # Gaps below the post-shift ulp cannot be represented: 2**53 + 1 is not a
    # float64. Never silently merge distinct time points — raise with advice.
    times = np.array([0, 2**53, 2**53 + 1], dtype=np.int64)
    with pytest.raises(ValueError, match="loses distinct values"):
        build_panel(_time_dataset(times))


def test_issue_27_ordinary_times_unshifted():
    # Exactly representable times keep their original coordinates: t0 stays
    # user-facing in raw units, t_origin stays 0.
    panel = build_panel(panel_dataset(), dims=DIMS, bins=4)
    assert panel.t_origin == 0.0
    np.testing.assert_array_equal(panel.t, np.arange(1980.0, 1992.0))


def test_empty_forcing_end_to_end():
    ds = panel_dataset()
    assert ds.spec.forcing == []
    assert ds.Z.shape == (ds.n, 0)
    assert ds.n == 12


def test_from_csv_unit_passthrough(tmp_path):
    p = tmp_path / "panel.csv"
    panel_df().to_csv(p, index=False)
    ds = Dataset.from_csv(
        p,
        treatment="T",
        outcome="y",
        forcing=[],
        covariates=["group", "region", "income", "flag"],
        time="year",
        unit="state",
    )
    assert ds.spec.unit == "state"
    assert ds.spec.time == "year"
    panel = build_panel(ds)
    assert panel.n == 12
