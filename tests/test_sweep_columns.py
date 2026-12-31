"""Typed columns for the sweep: any table in, scannable variables out.

The sweep must not lose a natural experiment because a date is a string, a
policy is written "Yes"/"No", an organisation list sits in one cell, or an id
is an integer. Every column is either turned into variables or listed with a
reason — never dropped silently.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table, even_scales
from natex.sweep.designs import plan
from natex.sweep.runner import sweep


def _models(n=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3600, n), unit="D")
    compute = 10 ** rng.normal(23, 2, n)
    df = pd.DataFrame({
        "Model": [f"model-{i}" for i in range(n)],
        "Organization": rng.choice(["Google", "OpenAI", "Google,OpenAI", "Meta"], n),
        "Publication date": dates.strftime("%Y-%m-%d"),
        "Training compute (FLOP)": np.where(rng.random(n) < 0.4, np.nan, compute),
        "Open weights?": rng.choice(["Yes", "No"], n),
        "Training time (hours)": rng.gamma(2.0, 50.0, n),
        "Notes": [f"free text {i} about something" if i % 3 else None for i in range(n)],
        "Constant": 1,
    })
    return df


def test_string_dates_become_a_time_variable_in_decimal_years():
    t = build_table(_models())
    v = t["Publication date"]
    assert v.kind == "time"
    assert 2015 <= np.nanmin(v.values) and np.nanmax(v.values) < 2025.1
    assert v.show(2020.5).startswith("Jul 2020") or v.show(2020.5).startswith("Jun 2020")


@pytest.mark.parametrize("fmt", ["%Y-%m", "%b %Y", "%B %d, %Y", "%m/%d/%Y", "%Y/%m/%d"])
def test_common_date_spellings_are_understood(fmt):
    df = _models()
    df["when"] = pd.to_datetime(df["Publication date"]).dt.strftime(fmt)
    assert build_table(df)["when"].kind == "time"


@pytest.mark.parametrize("name", [
    "candidate", "sentiment", "centimeter", "headquarters", "Training time (hours)",
    "update count", "lifetime value",
])
def test_time_is_recognised_by_whole_words_and_values_not_substrings(name):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({name: rng.normal(100, 20, 300), "y": rng.normal(size=300)})
    assert build_table(df)[name].kind == "numeric"


@pytest.mark.parametrize("name,values", [
    ("year", np.repeat(np.arange(1990, 2010), 10)),
    ("fiscal year", np.repeat(np.arange(1990, 2010), 10)),
    ("t", np.repeat(np.arange(20), 10)),
    ("week", np.repeat(np.arange(1, 21), 10)),
])
def test_integer_calendar_columns_are_time(name, values):
    df = pd.DataFrame({name: values, "y": np.arange(200.0)})
    assert build_table(df)[name].kind == "time"


@pytest.mark.parametrize("pair", [("Yes", "No"), (True, False), ("true", "false"), ("Y", "N"), (1, 0), (2, 1)])
def test_two_valued_columns_are_binary(pair):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"flag": rng.choice(np.array(pair, dtype=object), 200), "y": rng.normal(size=200)})
    v = [v for v in build_table(df).variables if v.source == "flag"]
    assert len(v) == 1 and v[0].kind == "binary"
    assert set(np.unique(v[0].values)) == {0.0, 1.0}


def test_multi_valued_cells_are_split_into_membership_indicators():
    t = build_table(_models())
    g = t["Organization = Google"]
    assert g.kind == "binary"
    raw = _models()["Organization"]
    np.testing.assert_array_equal(g.values, raw.str.contains("Google").astype(float))
    assert "Organization = Google,OpenAI" not in t


def test_missingness_is_a_variable_because_disclosure_is_an_outcome():
    df = _models()
    t = build_table(df)
    v = t["Training compute (FLOP) is reported"]
    np.testing.assert_array_equal(v.values, df["Training compute (FLOP)"].notna().astype(float))


def test_wide_ranging_positive_columns_are_scanned_on_a_log_scale():
    t = build_table(_models())
    v = t["Training compute (FLOP)"]
    assert v.transform == "log10"
    assert 15 < np.nanmedian(v.values) < 30
    assert build_table(_models())["Training time (hours)"].transform in ("identity", "log10")


def test_skewed_positive_columns_are_scanned_on_a_log_scale_and_others_are_not():
    rng = np.random.default_rng(0)
    t = build_table(pd.DataFrame({"price": np.exp(rng.normal(4, 0.6, 800)).round(2),
                                  "age": rng.uniform(18, 90, 800).round(),
                                  "score": rng.normal(500, 100, 800).round(),
                                  "balance": rng.normal(0, 500, 800).round()}))
    assert t["price"].transform == "log10"
    assert {t[c].transform for c in ("age", "score", "balance")} == {"identity"}


def test_a_series_is_compared_in_units_when_its_noise_is_the_same_at_every_level():
    """A level of 2 that rises to 30 spans enough for a logarithm. But that blows up the noise
    at 2, and hides where the rise begins. Shares are for amounts that scatter more when high."""
    units = shares = counts = 0
    for s in range(10):
        rng = np.random.default_rng(s)
        t, e = np.arange(120), rng.normal(size=120)
        level = 2 + 0.5 * np.maximum(t - 60, 0)
        table = build_table(pd.DataFrame({
            "month": pd.date_range("2010-01-01", periods=120, freq="MS"),
            "even": np.maximum(level + e, 0.1), "growing": level * np.exp(0.2 * e[::-1]),
            "cases": 1 + rng.poisson(level**2)}))
        units += table["even"].transform == "identity"
        shares += table["growing"].transform == "log10"
        counts += table["cases"].transform == "log10"
    assert (units, shares, counts) == (10, 10, 10)


def test_rows_without_a_value_do_not_decide_about_the_scale():
    """They lie nowhere on the axis: from one of them to the next, everything goes up and down."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 600)
    y = np.maximum(3 + 0.6 * np.maximum(x - 50, 0) + rng.normal(size=600), 0.2)
    table = build_table(pd.DataFrame({"score": np.where(x % 2 < 1, np.nan, x), "y": y}))
    assert table["y"].transform == "log10"
    assert even_scales(table, "score")["y"].transform == "identity"


def test_every_column_is_used_or_explained():
    df = _models()
    t = build_table(df)
    used = {v.source for v in t.variables}
    for col in df.columns:
        assert col in used or col in t.skipped, col
    assert "constant" in t.skipped["Constant"].lower()
    assert "Model" in t.skipped


def test_numeric_text_with_separators_and_units_is_parsed():
    rng = np.random.default_rng(3)
    raw = rng.integers(1000, 9_000_000, 200)
    df = pd.DataFrame({
        "cost": [f"${v:,}" for v in raw],
        "share": [f"{v:.1f}%" for v in rng.uniform(0, 100, 200)],
    })
    t = build_table(df)
    assert t["cost"].kind == "numeric"
    assert t["cost"].transform == "identity"  # a flat spread needs no log scale
    np.testing.assert_allclose(t["cost"].values, raw)
    assert t["share"].kind == "numeric"


def test_declared_roles_and_ignored_columns_are_respected():
    df = _models()
    t = build_table(df, ignore=["Organization"])
    assert not [v for v in t.variables if v.source == "Organization"]
    assert "ignored" in t.skipped["Organization"].lower()
    with pytest.raises(ValueError, match="not in"):
        build_table(df, ignore=["nope"])


def test_exact_duplicate_indicators_are_scanned_once_and_listed():
    df = _models()
    df["Organization copy"] = df["Organization"]
    t = build_table(df)
    keys = [v.key for v in t.variables]
    assert "Organization = Google" in keys and "Organization copy = Google" not in keys
    assert "Organization copy = Google" in t["Organization = Google"].aliases
    assert t["Organization copy = Google"] is t["Organization = Google"]


def test_panel_structure_is_found_for_string_and_integer_units():
    years = np.arange(2000, 2012)
    for units in ([f"s{i}" for i in range(20)], list(range(100, 120))):
        df = pd.DataFrame([(u, y) for u in units for y in years], columns=["state", "year"])
        df["y"] = np.random.default_rng(0).normal(size=len(df))
        t = build_table(df)
        assert t.panel is not None
        assert (t.panel.unit, t.panel.time) == ("state", "year")
    assert build_table(_models()).panel is None


def test_a_named_unit_beats_a_whole_number_that_happens_to_identify_the_rows():
    rows = [(f"s{i}", 2000 + t, i + t) for i in range(12) for t in range(18)]
    table = build_table(pd.DataFrame(rows, columns=["state", "year", "sales"]))
    assert (table.panel.unit, table.panel.time) == ("state", "year")
    table = build_table(pd.DataFrame(rows, columns=["state", "year", "sales"])
                        .assign(state=[int(r[0][1:]) for r in rows])
                        .rename(columns={"state": "state_id"}))
    assert table.panel.unit == "state_id"


def test_a_bare_time_count_is_shown_with_its_name():
    """"A jump in y in 60" says nothing; "in month 60" does. Calendar years need no name."""
    t = build_table(pd.DataFrame({"month": np.arange(120), "year": np.repeat(range(2010, 2020), 12)}))
    assert t["month"].show(60.0) == "month 60"
    assert t["year"].show(2015.0) == "2015"


def test_equally_frequent_words_of_a_list_keep_the_order_of_the_table():
    """Their order changed from run to run, and with it the draws that every p-value rests on."""
    fruit = ["pear", "fig", "lime", "plum", "kiwi", "date", "apple", "melon"]
    baskets = [fruit[:4], fruit[4:], fruit[::2], fruit[1::2], fruit[:2] + fruit[4:6],
               fruit[2:4] + fruit[6:]]
    table = build_table(pd.DataFrame({"basket": [", ".join(b) for b in baskets] * 20 + ["pear"] * 2,
                                      "y": np.arange(122.0)}))
    assert [v.level for v in table.of_kind("binary")] == fruit


def test_lists_in_cells_are_also_groups_that_share_no_row():
    """"Industry" and "Academia" overlap where both worked together, so neither can be compared
    with the other. The whole cells can, whatever the order of the names in them."""
    cells = (["Industry"] * 60 + ["Academia"] * 50 + ["Industry,Academia"] * 20
             + ["Academia,Industry"] * 20 + ["Government"] * 30 + ["Industry,Government"] * 2)
    rng = np.random.default_rng(0)
    table = build_table(pd.DataFrame({"sector": rng.permutation(cells),
                                      "y": rng.normal(size=len(cells))}))
    labels, counts = np.unique(table.labels("sector").astype(str), return_counts=True)
    assert dict(zip(labels, counts, strict=True)) == {
        "Industry alone": 60, "Academia alone": 50, "Academia & Industry": 40, "Government": 30,
        "None": 2}
    rest = ["Academia alone", "Government"]
    assert table.group("sector", ["Academia & Industry", "Industry alone"], rest).key == (
        "sector = Industry")
    alone = table.group("sector", ["Industry alone"], [*rest, "Academia & Industry"])
    assert alone.key == "sector = Industry alone" and np.nansum(alone.values) == 60


# -- totals ------------------------------------------------------------------------------------


def _months(n=96, **columns):
    return pd.DataFrame({"month": pd.date_range("2013-01-01", periods=n, freq="MS"), **columns})


def test_what_never_falls_is_read_as_what_comes_on_top():
    """Users so far: every month carries on from the last one."""
    rng = np.random.default_rng(0)
    new = rng.gamma(4, 1, 96).round(1)
    df = _months(users=(1000 + np.cumsum(new)).round(1), sales=rng.normal(200, 15, 96))
    table = build_table(df)
    v = table["users"]
    assert v.key == "monthly rise of users" and v.source == "users"
    assert np.isnan(v.values[0]) and np.allclose(v.values[1:], new[1:], atol=1e-6)
    assert any("users never falls" in n for n in table.notes)
    assert {j.design for j in plan(table) if v.key in j.targets} == {"its"}
    assert table["sales"].key == "sales"


def test_a_missing_month_is_no_large_one():
    rng = np.random.default_rng(1)
    df = _months(users=1000 + np.cumsum(rng.gamma(4, 1, 96)).round(1)).drop(index=[40, 41])
    v = build_table(df)["users"]
    assert np.isfinite(v.values).sum() == 92 and np.nanmax(v.values) < 20


def test_growth_with_little_noise_stays_a_level():
    """A level that rises by five a month and is off by one here and there never falls either. No
    month carries on from the last one: too high now means a small rise next."""
    rng = np.random.default_rng(2)
    level = 100 + 5.0 * np.arange(96) + rng.uniform(-1, 1, 96)
    table = build_table(_months(staff=(level + 20 * (np.arange(96) >= 60)).round(2)))
    assert table["staff"].key == "staff"
    assert "staff" in next(j.targets for j in plan(table) if j.design == "its")


def test_a_clock_is_no_total():
    t = np.arange(96)
    days = (pd.date_range("2013-01-01", periods=96, freq="MS") - pd.Timestamp("2013-01-01")).days
    df = _months(trend=t + 1, age_in_days=days, squared=(t + 1.0) ** 2, y=np.sin(t * 1.7))
    table = build_table(df)
    asked = {k for j in plan(table) for k in j.targets}
    assert asked == {"y"} and not any("rise" in v.key for v in table.variables)


def test_the_monthly_numbers_stay_when_the_table_has_them_next_to_the_total():
    rng = np.random.default_rng(3)
    new = rng.gamma(4, 1, 96).round(1)
    for order in (["sold", "in_total"], ["in_total", "sold"]):
        table = build_table(_months(sold=new, in_total=np.cumsum(new).round(1))[["month", *order]])
        assert table["sold"].key == "sold"
        assert table.skipped == {"in_total": "the running total of sold"}


def test_a_rate_that_triples_is_found_in_the_total():
    rng = np.random.default_rng(5)
    new = rng.gamma(4, 1, 96) * np.where(np.arange(96) >= 60, 3.0, 1.0)
    out = sweep(_months(users=(1000 + np.cumsum(new)).round(1), sales=rng.normal(200, 15, 96)),
                rng=np.random.default_rng(0))
    (f,) = out.findings
    assert f.grade == "moderate"
    assert f.headline == "A jump in monthly rise of users in Jan 2018"
    assert np.log10(1.8) < f.effect.ci[0] < np.log10(3) < f.effect.ci[1]


def test_a_column_that_nobody_asks_about_is_named_with_the_reason():
    t = np.arange(96)
    out = sweep(_months(squared=(t + 1.0) ** 2 + 0.3 * t, y=np.sin(t * 1.7)),
                rng=np.random.default_rng(0))
    said = [n for n in out.notes if n.startswith("squared")]
    assert said == ["squared was not examined: it rises from every row to the next, like another "
                    "name for month"]
    assert not any(n.startswith(("y ", "month ")) for n in out.notes)
