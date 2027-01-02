"""One value of a category against all others is a yes/no column: "tier = gold"."""

import numpy as np
import pandas as pd
import pytest

from natex.data.levels import other_values
from natex.data.parse import typed_frame
from natex.intake.analyst import study
from natex.intake.profiler import profile
from natex.survey.runner import survey
from natex.sweep.columns import build_table


def _table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "group": rng.permutation(np.repeat(["control", "treated"], n // 2)),
        "sex": rng.choice(["female", "male"], n, p=[0.4, 0.6]),
        "wage_floor": rng.choice([4.25, 5.05], n),
        "tier": rng.choice(["basic", "silver", "gold"], n, p=[0.6, 0.3, 0.1]),
        "country": rng.choice([f"c{j}" for j in range(12)], n),
        "makers": rng.choice(["Google", "OpenAI", "Google, OpenAI", "Meta"], n),
        "name": [f"model {i}" for i in range(n)],
        "spend": rng.normal(100, 20, n), "y": rng.normal(size=n),
    })


def test_two_groups_in_words_are_a_yes_no_column():
    df = _table()
    df.loc[:9, "sex"] = None
    out, read_as = typed_frame(df)
    np.testing.assert_array_equal(out["group = treated"], (df["group"] == "treated").astype(float))
    assert out["sex = female"][:10].isna().all() and "sex = male" not in out  # the rarer one
    np.testing.assert_array_equal(
        out["sex = female"][10:], (df["sex"][10:] == "female").astype(float)
    )
    assert out["group"].equals(df["group"]) and "group = treated" not in read_as
    p = profile(df)
    assert p.treatment_candidates == ["wage_floor", "group = treated", "sex = female"]
    by = {c.name: c for c in p.columns}
    assert by["sex = female"].made_from == "sex" and by["sex"].made_from is None


@pytest.mark.parametrize("zero, one", [
    ("control", "fertilizer"), ("untreated", "treated"), ("no insurance", "insurance"),
    ("non-smoker", "smoker"), ("never married", "married"), ("before 2010", "2010 or later"),
    ("no prior conviction", "prior conviction"), ("refused", "granted"), ("Uninsured", "insured"),
    ("ineligible", "eligible"), ("non smoker", "smoker"), ("failed", "passed")])
def test_of_two_values_the_one_that_says_no_is_the_zero(zero, one):
    """Even where it is the rarer one, else the effect of a treatment changes its sign."""
    df = pd.DataFrame({"x": [zero] * 10 + [one] * 30, "y": np.arange(40.0)})
    assert [c.name for c in profile(df).columns if c.made_from] == [f"x = {one}"]


def test_group_1_and_2_are_read_like_any_two_numbers():
    """The survey told what is so in group 1 and the search what is so in group 2."""
    df = pd.DataFrame({"group": [1] * 10 + [2] * 30, "y": np.arange(40.0)})
    assert profile(df).treatment_candidates == ["group = 2"]
    assert "group = 2" in {v.key for v in build_table(df).variables}


def test_two_numbers_are_low_and_high_and_the_code_is_kept_in_the_record():
    df = _table().assign(
        sign=lambda d: np.where(d["spend"] > 100, 1, -1), percent=lambda d: 100 * (d["y"] > 0)
    )
    out, read_as = typed_frame(df)
    np.testing.assert_array_equal(out["wage_floor"], (df["wage_floor"] == 5.05).astype(float))
    assert read_as["wage_floor"] == "5.05 counts as 1, 4.25 as 0"
    assert read_as["sign"] == "1 counts as 1, -1 as 0"
    assert set(out["percent"]) == {0.0, 1.0}
    rare = pd.DataFrame({"x": [3.0] * 50 + [7.0] * 4})  # four rows cannot be compared
    assert typed_frame(rare)[0].equals(rare) and profile(rare).treatment_candidates == []


def test_frequent_values_of_longer_categories_are_tried_and_the_cut_is_told():
    df = _table()
    p = profile(df)
    assert {"tier = gold", "tier = silver", "tier = basic"} <= set(p.level_candidates)
    assert {"makers = Google", "makers = OpenAI"} <= set(p.level_candidates)
    out, _ = typed_frame(df)
    np.testing.assert_array_equal(
        out["makers = Google"], df["makers"].str.contains("Google").astype(float)
    )
    countries = [c for c in p.level_candidates if c.startswith("country = ")]
    assert len(countries) == 5
    top = df["country"].value_counts().index[:5]
    assert {c.removeprefix("country = ") for c in countries} == set(top)
    assert p.not_scanned["country"] == "only its 5 most frequent values are tried as groups, of 12"
    assert "makers" not in p.not_scanned and "tier" not in p.not_scanned
    assert not any(c.startswith("name = ") for c in out)
    assert "free text" in p.not_scanned["name"]


def test_reading_twice_adds_nothing_and_the_sweep_sees_no_new_columns():
    df = _table()
    once, _ = typed_frame(df)
    twice, read_as = typed_frame(once)
    pd.testing.assert_frame_equal(twice, once)
    assert read_as == {}
    raw, typed = build_table(df), build_table(once)
    assert [v.key.split(" = 5")[0] for v in raw.variables] == [v.key for v in typed.variables]
    assert not any(v.key in v.aliases for v in typed.variables)


def test_a_wide_table_gives_a_bounded_number_of_groups():
    rng = np.random.default_rng(1)
    wide = pd.DataFrame({f"c{j}": rng.choice(list("abcdef"[:3 + j % 4]), 600) for j in range(12)})
    p = profile(wide)
    assert len(p.level_candidates) == 20
    # three values each: tried before longer ones
    short = [f"c{j}" for j in range(12) if j % 4 == 0]
    assert all(f"{c} = a" in p.level_candidates for c in short)
    assert "c3" in p.not_scanned and "20 groups" in p.not_scanned["c3"]


def _people(n=400, seed=4):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": rng.integers(18, 85, n), "income": rng.gamma(4, 9, n),
                       "tier": rng.choice(["basic", "silver", "gold"], n), "y": rng.normal(size=n)})
    df["age_group"] = pd.cut(df["age"], [0, 29, 64, 99], labels=["young", "middle", "old"])
    df["bracket"] = pd.cut(df["income"], [0, 20, 35, 60, 999], labels=["d", "a", "c", "b"])
    df["income"] = df["income"].round()  # rounded after it was cut: 20 is in two brackets
    df.loc[:19, "age"], df.loc[20:29, "bracket"] = np.nan, None
    return df


def test_a_category_cut_from_a_number_is_no_treatment():
    """An age group changes at 65 by definition. 24 of 24 tables of people without any effect
    reported that as a natural experiment, and 6 of them as a credible one."""
    df = _people()
    p = profile(df)
    assert [c.cut_from for c in p.columns[:6]] == [None, None, None, None, "age", "income"]
    assert {c.split(" = ")[0] for c in p.level_candidates} == {"tier"}
    assert p.not_scanned["age_group"] == (
        "each value covers one stretch of age, so its steps are there by definition. If it "
        "decides who gets something, declare the value that counts as treated, for example "
        "'age_group = middle'")
    out, _ = typed_frame(df)
    assert "age_group = old" in out  # for whoever declares it
    rep = study(df, rng=np.random.default_rng(0))
    assert not any("age_group" in c.treatment or "bracket" in c.treatment
                   for c in rep.search_plan.candidates)


def test_real_categories_come_before_those_cut_from_a_number():
    rng = np.random.default_rng(5)
    x = {f"x{j}": rng.normal(size=300) for j in range(6)}
    df = pd.DataFrame(
        {
            **{
                f"band{j}": pd.cut(v, 4, labels=list("abcd")).astype(str)
                for j, v in enumerate(x.values())
            },
            **x,
            "city": rng.choice(list("ABCDE"), 300),
        }
    )
    p = profile(df)
    assert p.level_candidates == [f"city = {c}" for c in df["city"].value_counts().index]
    assert "city" not in p.not_scanned


@pytest.mark.parametrize("layout", ["shuffled", "sorted file", "few units", "one place each"])
def test_a_category_is_not_cut_from_a_number_by_accident(layout):
    """Rows sorted by study arm carry a row number that is sorted, too; three regions of
    seven states can line up along the area of the states; and a mean per arm is one place."""
    rng = np.random.default_rng(6)
    arm = np.repeat(["a", "b", "c"], 60)
    x = {
        "shuffled": rng.normal(size=180),
        "sorted file": np.arange(180),
        "few units": np.repeat(
            [10.5, 11.5, 12.5, 20.5, 21.5, 30.5, 31.5], [20, 20, 20, 30, 30, 30, 30]
        ),
        "one place each": np.repeat([1.5, 2.5, 3.5], 60),
    }[layout]
    p = profile(pd.DataFrame({"Unnamed: 0": x, "arm": arm, "y": rng.normal(size=180)}))
    assert p.level_candidates == ["arm = a", "arm = b", "arm = c"]


def test_the_units_of_a_panel_are_no_treatments():
    rows = [
        (f"s{i}", 2000 + t, "open" if i < 4 and t > 6 else "closed", "north" if i % 2 else "south")
        for i in range(10)
        for t in range(12)
    ]
    p = profile(pd.DataFrame(rows, columns=["state", "year", "border", "region"]))
    assert p.panel_candidates == [("state", "year")]
    assert p.treatment_candidates == ["border = open", "region = south"]
    assert p.level_candidates == []


def test_an_answer_can_be_the_outcome():
    """Graduated yes or no is what a scholarship is meant to change."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"score": rng.normal(60, 9, 300)})
    df["scholarship"] = np.where(df["score"] >= 60, "Yes", "No")
    df["graduated"] = np.where(rng.random(300) < 0.4 + 0.3 * (df["score"] >= 60), "Yes", "No")
    df["exam"] = np.where(rng.random(300) < 0.5, "passed", "failed")
    rep = study(df, rng=np.random.default_rng(0))
    assert [g.column for g in rep.understanding.outcomes] == [
        "score", "scholarship", "graduated", "exam = passed"]
    assert rep.outcome_candidates(rep._df) == ["score", "scholarship", "graduated", "exam = passed"]
    c = next(c for c in rep.search_plan.ranked() if c.treatment == "scholarship")
    assert (c.outcome, c.forcing) == ("graduated", ["score"])


@pytest.mark.parametrize(
    "answer", [("Yes", "No"), (True, False), ("treated", "control"), (2, 1), ("Y", "N")]
)
def test_a_treatment_is_found_however_it_is_written(answer):
    rng = np.random.default_rng(3)
    x = rng.normal(60, 9, 300)
    df = pd.DataFrame({"score": x, "arm": np.where(x >= 60, *answer), "y": rng.normal(size=300)})
    rep = study(df, rng=np.random.default_rng(0))
    plan = [(c.treatment, c.outcome, c.forcing) for c in rep.search_plan.ranked()]
    name = "arm = treated" if "treated" in answer else "arm"
    assert plan == [(name, "score", ["y"])]  # a guess: discover tries every number as both
    np.testing.assert_array_equal(rep.prepare().T, (x >= 60).astype(float))


def test_a_yes_no_fact_that_is_told_several_times_is_one_treatment(tmp_path):
    """Granted, its label, the reverse and one value of a longer list: four treatments were
    tried, each finding was told as often, and all of them counted in the correction."""
    rng = np.random.default_rng(3)
    score = rng.uniform(0, 100, 500)
    granted = (rng.random(500) < np.where(score >= 60, 0.85, 0.1)).astype(int)
    df = pd.DataFrame({
        "score": score, "granted": granted, "female": rng.integers(0, 2, 500),
        "rejected": 1 - granted, "label": np.where(granted == 1, "granted", "not granted"),
        "support": np.where(granted == 1, "grant", rng.choice(["loan", "none"], 500)),
        "y": granted + rng.normal(size=500)})
    p = profile(df)
    assert p.treatment_candidates == ["granted", "female"]
    assert p.level_candidates == ["support = loan", "support = none"]
    for again in ("rejected", "label"):
        assert p.not_scanned[again] == "says the same as granted"
    assert "granted" not in p.not_scanned and "support" not in p.not_scanned
    found = survey(df, rng=rng, out_dir=tmp_path, search=False).families["rdd"]
    treatments = {d["treatment"] for d in found.diagnostics["designs"]}
    assert found.reason.startswith("granted jumps at score = 60")
    assert treatments <= {"granted", "support = loan", "support = none"}


def test_yes_no_columns_that_exclude_each_other_are_one_category():
    """North, south and west are, and so are two arms of a programme with three. A vaccine
    after which nobody falls ill is not: that is an effect, also when nobody fell ill in one
    of the years, for which there are columns too, with or without one for the first year.
    Nor are two rare columns that no row happens to share."""
    rng = np.random.default_rng(0)
    region, arm, year = rng.integers(0, 4, 800), rng.integers(0, 3, 800), np.arange(800) // 100
    vaccine = (year >= 4) & (rng.random(800) < 0.5)
    df = pd.DataFrame({
        **{name: (region == i) * 1.0 for i, name in enumerate(["north", "south", "west"])},
        "arm_b": arm == 1, "arm_c": arm == 2, "sales": region * 1.5, "town": "Ulm",
        "vaccine": vaccine, "ill": (rng.random(800) < 0.3) & ~vaccine & (year != 2),
        **{f"y{i}": year == i for i in range(8)},
        "rare": np.arange(800) < 5, "seldom": np.arange(800) > 790})
    df.loc[::9, "west"] = np.nan
    for first in (0, 1):
        table = df.drop(columns=[f"y{i}" for i in range(first)])
        assert {c: set(other_values(table, c)) for c in table if c[0] != "y"} == {
            "north": {"south", "west"}, "south": {"north", "west"}, "west": {"north", "south"},
            "arm_b": {"arm_c"}, "arm_c": {"arm_b"},
            **{c: set() for c in ("sales", "town", "vaccine", "ill", "rare", "seldom")}}
        assert set(other_values(table, "y2")) == {f"y{i}" for i in range(first, 8)} - {"y2"}


def test_a_category_that_is_the_outcome_is_no_treatment(tmp_path):
    """With --outcome tier the survey called it credible that tier = gold jumps at 60 and that
    tier = tin then falls. That is one fact, and nothing is said about its cause."""
    rng = np.random.default_rng(1)
    score = rng.uniform(0, 100, 400)
    df = pd.DataFrame({
        "score": score, "member": rng.integers(0, 2, 400),
        "tier": np.where(score > 60, "gold", rng.choice(["tin", "zinc"], 400))})
    rdd = survey(
        df,
        rng=np.random.default_rng(0),
        out_dir=tmp_path,
        search=False,
        outcomes=["tier"],
        budget={"q": 19},
    ).families["rdd"]
    assert rdd.status not in ("credible", "design")
    assert not [d for d in rdd.diagnostics["designs"] if "tier" in d["treatment"]]
