import numpy as np
import pandas as pd
import pytest

from natex.data.parse import typed_frame
from natex.data.spec import Dataset, DatasetSpec
from natex.intake.analyst import study
from natex.rdd.lord3 import lord3_scan
from natex.validate.placebo import placebo_tests
from natex.validate.randomization import randomization_test


def toy_df():
    return pd.DataFrame(
        {
            "age": [1.0, 2.0, 3.0, 4.0],
            "score": [10.0, 20.0, 30.0, 40.0],
            "group": ["a", "b", "a", "b"],
            "T": [0, 0, 1, 1],
            "y": [0.1, 0.4, 0.2, 0.3],
        }
    )


def test_explicit_spec_shapes():
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["age"],
                       covariates=["age", "score", "group"])
    ds = Dataset(toy_df(), spec)
    assert ds.n == 4
    assert ds.T.shape == (4,) and ds.T.dtype == float
    assert ds.Z.shape == (4, 1)
    assert ds.X.shape[0] == 4 and ds.X.shape[1] >= 4  # age, score, group one-hot(2)
    assert ds.treatment_is_binary is True
    np.testing.assert_allclose(ds.Z_std.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(ds.Z_std.std(axis=0), 1.0, atol=1e-12)


def test_from_csv_defaults(tmp_path):
    p = tmp_path / "d.csv"
    toy_df().to_csv(p, index=False)
    ds = Dataset.from_csv(p, treatment="T", outcome="y")
    assert set(ds.spec.forcing) == {"age", "score"}  # numeric, non-T/y
    assert "group" in ds.spec.covariates


def test_nonnumeric_forcing_rejected():
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["group"], covariates=["group"])
    with pytest.raises(ValueError, match="forcing"):
        Dataset(toy_df(), spec)


def test_issue_39_spec_auto_unions_forcing_into_covariates():
    """Issue #39: forcing not repeated in covariates used to raise at Dataset()
    construction — a Python-API-only contract the CLI never surfaced. The spec
    now auto-unions silently, matching ``Dataset.from_csv`` semantics."""
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["age"], covariates=[])
    assert spec.covariates == ["age"]


def test_issue_39_auto_union_is_order_preserving_and_duplicate_free():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["score", "age"], covariates=["age", "group"]
    )
    # Existing covariate order kept; only missing forcing appended, in forcing order.
    assert spec.covariates == ["age", "group", "score"]


def test_issue_39_spec_with_forcing_already_covered_is_unchanged():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["age"], covariates=["age", "score", "group"]
    )
    assert spec.covariates == ["age", "score", "group"]


def test_issue_39_dataset_accepts_forcing_missing_from_covariates():
    # End to end through Dataset: the auto-unioned spec binds and the forcing
    # column reaches the covariate matrix X (group one-hot 2 + age = 3).
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["age"], covariates=["group"])
    ds = Dataset(toy_df(), spec)
    assert ds.spec.covariates == ["group", "age"]
    assert ds.Z.shape == (4, 1)
    assert ds.X.shape == (4, 3)


def test_standardize_bitwise_consistent_with_Z_std():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["age", "score"], covariates=["age", "score", "group"]
    )
    ds = Dataset(toy_df(), spec)
    assert np.array_equal(ds.standardize(ds.Z), ds.Z_std)  # bitwise


def _marks(steps=(1.0,), n=600, values=30):
    """Rows with a few different marks, whose gaps repeat ``steps``, and a wage without ties."""
    rng = np.random.default_rng(0)
    marks = np.cumsum(np.resize(steps, values))
    df = pd.DataFrame({"mark": marks[rng.integers(0, values, n)], "wage": rng.normal(size=n),
                       "T": rng.integers(0, 2, n)})
    return Dataset(df, DatasetSpec(treatment="T", forcing=["mark", "wage"], covariates=[]))


@pytest.mark.parametrize("steps", [(1.0,), (1.0, 0.5, 5.0)])
def test_equal_values_move_apart_but_never_past_the_next_value(steps):
    recorded = _marks(steps)
    moved = recorded.spread_ties(np.random.default_rng(1))
    old, new = recorded.Z[:, 0], moved.Z[:, 0]
    assert np.unique(new).size == recorded.n
    values = np.unique(old)
    half = np.diff(values) / 2
    at = np.searchsorted(values, old)
    assert (new > values[at] - np.r_[half[0], half][at]).all()
    assert (new < values[at] + np.r_[half, half[-1]][at]).all()
    in_order = np.sort(new)  # the space between two values fills up
    assert np.diff(in_order).max() < 0.6 * max(steps)
    assert np.array_equal(moved.Z[:, 1], recorded.Z[:, 1])  # no wage occurs twice
    assert moved.spread == ("mark",) and moved.recorded is recorded
    assert np.array_equal(moved.X[:, 0], new) and np.array_equal(recorded.X[:, 0], old)
    copy = moved.with_outcome("wage").with_treatment(np.ones(recorded.n))
    assert np.array_equal(copy.recorded.Z, recorded.Z)


def test_a_column_with_few_values_stays_as_it_is():
    """A smooth rise in six steps looks like a jump."""
    few = _marks(values=9)
    assert few.spread_ties(np.random.default_rng(1)) is few
    assert _marks(values=10).spread_ties(np.random.default_rng(1)).spread == ("mark",)


def test_without_equal_values_nothing_moves_and_no_random_number_is_drawn():
    rng = np.random.default_rng(1)
    recorded = Dataset(toy_df(), DatasetSpec(treatment="T", forcing=["age"], covariates=[]))
    assert recorded.spread_ties(rng) is recorded and recorded.recorded is recorded
    assert recorded.spread == ()
    assert rng.random() == np.random.default_rng(1).random()


def test_standardize_zero_variance_column_passes_through():
    df = toy_df()
    df["const"] = 3.0
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["age", "const"], covariates=["age", "const"]
    )
    ds = Dataset(df, spec)
    out = ds.standardize(np.array([[2.0, 10.0]]))
    assert out[0, 1] == 10.0 - 3.0  # centered, unscaled (sd 0 -> 1)
    assert np.array_equal(ds.standardize(ds.Z), ds.Z_std)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"treatment": "nope"},
        {"outcome": "nope"},
        {"forcing": ["age", "nope"], "covariates": ["age", "nope"]},
        {"covariates": ["age", "score", "nope"]},
        {"time": "nope"},
        {"unit": "nope"},
    ],
    ids=["treatment", "outcome", "forcing", "covariate", "time", "unit"],
)
def test_issue_26_missing_role_column_raises_eagerly(kwargs):
    """Issue #26: EVERY declared role — outcome included — must fail at
    construction with a ValueError naming the column, not a raw KeyError from
    ``ds.y`` after an expensive discovery scan."""
    base = dict(treatment="T", outcome="y", forcing=["age"], covariates=["age", "score"])
    base.update(kwargs)
    spec = DatasetSpec(**base)
    with pytest.raises(ValueError, match="nope"):
        Dataset(toy_df(), spec)


def test_issue_26_from_csv_missing_outcome_raises(tmp_path):
    p = tmp_path / "d.csv"
    toy_df().to_csv(p, index=False)
    with pytest.raises(ValueError, match="yy"):
        Dataset.from_csv(p, treatment="T", outcome="yy")


def test_issue_26_nan_outcome_values_still_tolerated():
    """Guard: only the outcome COLUMN's existence is validated — NaN outcome
    VALUES must never listwise-delete scan rows (load-bearing LSO policy)."""
    df = toy_df()
    df.loc[0, "y"] = np.nan
    spec = DatasetSpec(treatment="T", outcome="y", forcing=["age"], covariates=["age", "score"])
    ds = Dataset(df, spec)
    assert ds.n == 4


def _scan_df():
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0, 4.0],
            "w": [5.0, 4.0, 3.0, 2.0, 1.0],
            "g": ["a", "a", "b", "b", "a"],
            "t": [0.0, 1.0, 2.0, 3.0, 4.0],
            "T": [0.0, 0.0, 1.0, 1.0, 1.0],  # float: int64 refuses an inf assignment
            "y": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )


def _scan_spec():
    return DatasetSpec(
        treatment="T", outcome="y", forcing=["x"], covariates=["x", "w", "g"], time="t"
    )


@pytest.mark.parametrize("col", ["T", "x", "w", "t"], ids=["treatment", "forcing", "cov", "time"])
@pytest.mark.parametrize("val", [np.inf, -np.inf], ids=["+inf", "-inf"])
def test_issue_20_nonfinite_scan_values_drop_the_row(col, val):
    """Issue #20: dropna misses +/-inf — one inf row poisons Z_std into all-NaN
    (mean/std over inf), crashes build_geometry far from the cause, and inf in
    the treatment silently flips treatment_is_binary."""
    df = _scan_df()
    df.loc[2, col] = val
    ds = Dataset(df, _scan_spec())
    # the poisoned row is dropped, like a NaN would be; a control costs no row
    assert ds.n == (5 if col == "w" else 4)
    assert np.isfinite(ds.Z_std).all() and np.isfinite(ds.X).all()
    assert ds.treatment_is_binary is True


@pytest.mark.parametrize("val", [np.inf, -np.inf, np.nan], ids=["+inf", "-inf", "nan"])
def test_issue_20_nonfinite_outcome_rows_preserved(val):
    """Guard: the outcome is not a scan column — non-finite y values must
    never listwise-delete rows (load-bearing LSO policy)."""
    df = _scan_df()
    df.loc[2, "y"] = val
    ds = Dataset(df, _scan_spec())
    assert ds.n == 5


def test_issue_1_row_loss_bookkeeping_recorded():
    """Issue #1: listwise deletion was silent — no input row count, no
    per-column attribution. Every row with a bad value in the treatment or a
    running variable IS dropped, so the per-column counts among input rows are
    exactly the losses attributable to each column. Gaps in a control cost nothing."""
    df = _scan_df()
    df.loc[0, "x"] = np.nan
    df.loc[[0, 1], "w"] = np.nan
    df.loc[3, "w"] = np.inf  # non-finite counts as missing too (issue #20)
    df.loc[4, "y"] = np.nan  # outcome: never dropped, never attributed
    ds = Dataset(df, _scan_spec())
    assert ds.n_rows_input == 5
    assert ds.n == ds.n_rows_used == 4
    assert ds.nan_dropped_by_column == {"x": 1}


def test_issue_1_no_loss_bookkeeping_empty():
    ds = Dataset(_scan_df(), _scan_spec())
    assert ds.n_rows_input == ds.n_rows_used == 5
    assert ds.nan_dropped_by_column == {}


def test_standardize_shape_errors():
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["age", "score"], covariates=["age", "score"]
    )
    ds = Dataset(toy_df(), spec)
    with pytest.raises(ValueError, match="shape"):
        ds.standardize(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="shape"):
        ds.standardize(np.zeros(4))


def _mixed(n=400):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, n)
    p = 0.05 + 0.9 * (x >= 60)
    df = pd.DataFrame({
        "score": x, "group": np.where(rng.random(n) < p, "treated", "control"),
        "region": rng.choice(list("abc"), n), "org": rng.choice([f"o{j}" for j in range(60)], n),
        "name": [f"person {i}" for i in range(n)], "firm_id": rng.integers(1, 90, n),
        "industry_code": rng.choice([11, 21, 31], n), "age": rng.normal(40, 9, n)})
    df.loc[rng.choice(n, 180, replace=False), "age"] = np.nan
    return df


def _with_everything(df, treatment="group = treated"):
    others = [c for c in df.columns if c != treatment]
    return Dataset(df, DatasetSpec(treatment=treatment, forcing=["score"], covariates=others))


def test_a_gap_in_a_control_costs_no_row():
    df = typed_frame(_mixed())[0]
    ds = _with_everything(df)
    assert ds.n == 400 and ds.nan_dropped_by_column == {}
    table = ds.covariate_table()[0]
    assert table["age"].isna().sum() == 180  # known only where it was measured
    assert np.isfinite(ds.X).all() and ds.X.shape == table.shape


@pytest.mark.parametrize("in_words", [False, True])
@pytest.mark.parametrize("reported_by_others", [0.0, 0.05])
def test_what_only_treated_people_report_hides_no_cutoff(reported_by_others, in_words):
    """Months paid, date of the grant, dose: the gap itself tells who was treated. A column
    that marked the gaps explained the treatment, and LLR 14 became 0.3 (4 when a few others
    report it as well)."""
    rng = np.random.default_rng(100)
    score = rng.uniform(0, 100, 300)
    grant = (rng.random(300) < np.where(score >= 60, 0.9, 0.1)).astype(int)
    gap = rng.random(300) > np.where(grant == 1, 1.0 - reported_by_others, reported_by_others)
    paid = pd.Series(rng.integers(1, 4, 300)).where(~gap)
    if in_words:
        paid = paid.map({1.0: "state", 2.0: "church", 3.0: "firm"})
    df = pd.DataFrame({"score": score, "grant": grant, "paid": paid})

    def llr(covariates):
        ds = Dataset(df, DatasetSpec(treatment="grant", forcing=["score"], covariates=covariates))
        assert ds.n == 300
        return lord3_scan(ds, k=50, rng=np.random.default_rng(0)).discoveries[0].llr, ds.excluded

    alone, with_paid = llr([]), llr(["paid"])
    assert with_paid[0] > 0.9 * alone[0] > 9
    assert with_paid[1] == ({} if reported_by_others else {"paid": "reported only where grant = 1"})


@pytest.mark.parametrize("copy, why", [
    (lambda grant, rng: np.where(grant == 1, "treated", "control"), "in other words"),
    (lambda grant, rng: np.where(grant == 1, "gold", rng.choice(["none", "silver"], grant.size)),
     "in more detail"),
    (lambda grant, rng: 1 - grant, "in other words"),
    (lambda grant, rng: np.where(rng.random(grant.size) < 0.1, np.nan, 500.0 * grant),
     "in other words"),
    (lambda grant, rng: grant * rng.integers(100, 900, grant.size), "the amount of grant")],
    ids=["words", "one of three values", "rejected", "gaps", "amount"])
def test_the_treatment_told_twice_hides_no_cutoff(copy, why):
    """The second column explained the treatment completely (LLR 17 became 0.2), it jumps at
    every real cutoff, which counted as a failed placebo check, and the search for a treated
    group stopped with an error."""
    rng = np.random.default_rng(100)
    score = rng.uniform(0, 100, 300)
    grant = (rng.random(300) < np.where(score >= 60, 0.9, 0.1)).astype(int)
    df = pd.DataFrame({"score": score, "grant": grant, "again": copy(grant, rng)})
    ds = Dataset(df, DatasetSpec(treatment="grant", forcing=["score"], covariates=["again"]))
    assert why in ds.excluded["again"]
    best = lord3_scan(ds, k=50, rng=np.random.default_rng(0)).discoveries[0]
    assert best.llr > 10
    assert placebo_tests(ds, best).passed is None
    spec = DatasetSpec(treatment="grant", forcing=[], covariates=["again"], time="year")
    groups = Dataset(df.assign(year=np.arange(300) % 10), spec)
    assert groups.spec.covariates == [] and groups.n == 300


def test_the_other_arms_of_a_programme_hide_no_cutoff():
    """With one yes/no column per arm, nobody in the two others is in the first one."""
    rng = np.random.default_rng(100)
    score = rng.uniform(0, 100, 300)
    arm = np.where(rng.random(300) < np.where(score >= 60, 0.9, 0.1), 0, rng.integers(1, 3, 300))
    df = pd.DataFrame({"score": score, "female": rng.integers(0, 2, 300),
                       **{f"arm_{name}": (arm == i) * 1 for i, name in enumerate("abc")}})
    ds = Dataset(df, DatasetSpec(treatment="arm_a", forcing=["score"],
                                 covariates=["arm_b", "arm_c", "female"]))
    assert set(ds.spec.covariates) == {"score", "female"}
    assert ds.excluded["arm_b"] == "another answer to the same question as arm_a (no row has both)"
    assert lord3_scan(ds, k=50, rng=np.random.default_rng(0)).discoveries[0].llr > 10


def test_the_tables_without_an_effect_have_the_same_background():
    """What is left out because it repeats the treatment came back in the drawn tables, where
    the treatment is another one: 6 columns there and 4 in the table they are compared with."""
    rng = np.random.default_rng(100)
    score = rng.uniform(0, 100, 300)
    grant = (rng.random(300) < np.where(score >= 60, 0.9, 0.1)).astype(int)
    df = pd.DataFrame({"score": score, "grant": grant, "rejected": 1 - grant,
                       "paid": np.where(grant == 1, 1.0 + np.arange(300) % 3, np.nan),
                       "age": rng.normal(size=300), "region": rng.choice(["a", "b"], 300)})
    ds = _with_everything(df, "grant")
    seen = []

    def search(drawn):
        seen.append(drawn)
        return lord3_scan(drawn, k=50, centers=np.arange(5))

    randomization_test(ds, lord3_scan(ds, k=50), Q=2, rng=rng, search=search)
    for drawn in seen:
        assert np.array_equal(drawn.X, ds.X) and drawn.X.shape == (300, 4)
        assert not np.array_equal(drawn.T, ds.T) and np.array_equal(ds.T, grant)


def test_a_group_search_needs_every_covariate_it_searches():
    df = typed_frame(_mixed())[0].assign(year=np.arange(400) % 10)
    spec = DatasetSpec(
        treatment="group = treated", forcing=[], covariates=["age", "region"], time="year"
    )
    assert Dataset(df, spec).n == 220 and Dataset(df, spec).nan_dropped_by_column == {"age": 180}


def test_the_background_has_no_names_no_long_categories_and_not_the_treatment():
    ds = _with_everything(typed_frame(_mixed())[0])
    table, excluded = ds.covariate_table()
    assert list(table.columns) == ["score", "age", "region_a", "region_b", "region_c",
                                   "industry_code_11", "industry_code_21", "industry_code_31"]
    assert excluded["name"] == "names, ids or free text"
    assert excluded["org"].endswith(" different values, too many for 400 rows")
    assert excluded["firm_id"].endswith(" different values, too many for 400 rows")
    assert excluded["group"] == "the treatment is one of its values"
    assert excluded["region = a"] == "made from region"
    assert ds.excluded == excluded
    # the same columns for another treatment: group is an ordinary control then
    other = _with_everything(ds.df, "region = a").covariate_table()[0]
    assert "group_treated" in other and not any(c.startswith("region") for c in other)


def test_the_search_never_reads_the_outcome_through_the_column_it_was_made_from():
    df = typed_frame(_mixed())[0]
    others = [c for c in df.columns if c not in ("region = a", "group = treated")]
    ds = Dataset(df, DatasetSpec(treatment="group = treated", outcome="region = a",
                                 forcing=["score"], covariates=others))
    assert not any(c.startswith("region") for c in ds.spec.covariates)
    assert ds.excluded["region"] == ds.excluded["region = b"] == "the outcome is one of its values"


def test_the_search_never_reads_the_outcome_in_other_units():
    df = pd.DataFrame({"score": np.arange(200.0), "grant": np.arange(200) // 100,
                       "wage": np.random.default_rng(0).normal(20, 3, 200)})
    df = df.assign(wage_in_euro=0.92 * df["wage"], late=1 - df["grant"])
    ds = Dataset(df, DatasetSpec(treatment="grant", outcome="wage", forcing=["score"],
                                 covariates=["wage_in_euro", "late"]))
    assert ds.spec.covariates == ["score"]
    assert ds.excluded == {"wage_in_euro": "it is wage in other units",
                           "late": "it is grant in other words"}


def test_groups_are_searched_in_complete_columns_that_tell_no_time():
    rows = [(f"s{i}", 2015 + k // 12, k % 12 + 1, "north" if i < 5 else "south", i * k,
             int(i < 5 and k > 20)) for i in range(10) for k in range(36)]
    df = pd.DataFrame(rows, columns=["state", "year", "month", "region", "sales", "law"])
    df.loc[3, "sales"] = np.nan
    rep = study(df, rng=np.random.default_rng(0))
    did = next(i for i, c in enumerate(rep.search_plan.ranked()) if c.design == "did")
    ds = rep.prepare(candidate=did)
    assert (ds.spec.unit, ds.spec.time, ds.n) == ("state", "year + month", 360)
    assert set(ds.spec.covariates) == {"state", "year + month", "region"}


def test_a_textbook_cutoff_is_found_next_to_names_and_gaps():
    """A name per row used to explain the treatment, so that the jump at 60 was gone."""
    df = typed_frame(_mixed())[0]
    alone = Dataset(df, DatasetSpec(treatment="group = treated", forcing=["score"], covariates=[]))
    best = [lord3_scan(ds, k=50).discoveries[0].llr for ds in (alone, _with_everything(df))]
    assert best[0] > 8 and best[1] > 0.8 * best[0]


def test_from_csv_reads_the_same_roles(tmp_path):
    df = _mixed().drop(columns=["industry_code"])
    df.to_csv(tmp_path / "t.csv", index=False)
    ds = Dataset.from_csv(tmp_path / "t.csv", treatment="group = treated")
    assert ds.spec.forcing == ["score", "age"]
    assert ds.spec.covariates == ["score", "region", "org", "name", "firm_id", "age"]
    # a search for the treated group takes the complete columns, so that no row is lost, and
    # leaves out what names or numbers every single row
    df.to_csv(tmp_path / "t.csv")
    did = Dataset.from_csv(
        tmp_path / "t.csv", treatment="group = treated", forcing=[], time="score"
    )
    assert did.n == 400 and did.spec.covariates == ["score", "region", "org", "firm_id"]
