"""Typed columns for the sweep: any table in, scannable variables out.

The sweep must not lose a natural experiment because a date is a string, a
policy is written "Yes"/"No", an organisation list sits in one cell, or an id
is an integer. Every column is either turned into variables or listed with a
reason — never dropped silently.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import _wants_log, build_table, even_scales
from natex.sweep.derived import raw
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


@pytest.mark.parametrize(
    "pair", [("Yes", "No"), (True, False), ("true", "false"), ("Y", "N"), (1, 0), (2, 1)]
)
def test_two_valued_columns_are_binary(pair):
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"flag": rng.choice(np.array(pair, dtype=object), 200), "y": rng.normal(size=200)}
    )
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
    t = build_table(
        pd.DataFrame({"month": np.arange(120), "year": np.repeat(range(2010, 2020), 12)})
    )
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


def _countries(rng, *, size=(3, 8), weeks=60, steps=None, each=1.0):
    """Cases per week in twelve countries of very different size that a wave reaches together."""
    t = np.arange(weeks)
    rate = np.exp(rng.uniform(*size, 12))[:, None] * np.exp(0.9 * np.sin(t / 8)) * np.ones((12, 1))
    if steps is not None:
        rate[3, steps:] *= each
    new = rng.negative_binomial(20, 20 / (20 + rate)).astype(float)
    return new, pd.DataFrame({
        "country": np.repeat([f"C{k:02d}" for k in range(12)], weeks),
        "week": np.tile(pd.date_range("2020-02-03", periods=weeks, freq="W-MON"), 12)})


def test_countries_that_move_alike_in_percent_are_compared_in_percent():
    """In cases every country leaves the path of the others whenever a wave comes."""
    new, df = _countries(np.random.default_rng(4), size=(4.6, 5.6))
    low, high = np.quantile(new, [0.02, 0.98])
    assert high / low < 20 and not _wants_log(new[:, :20].ravel())  # one look at all rows says no
    table = build_table(df.assign(cases=new.ravel()))
    assert table["cases"].transform == "log10"
    points = df.assign(rate=(5 + np.arange(12)[:, None] + 2 * np.sin(np.arange(60) / 8)
                             + np.random.default_rng(1).normal(0, 0.5, (12, 60))).ravel())
    assert build_table(points)["rate"].transform == "identity"  # up by two points everywhere


def test_a_week_without_cases_does_not_keep_a_country_from_being_compared():
    new, df = _countries(np.random.default_rng(4))
    new[0, [3, 17, 40]] = 0
    table = build_table(df.assign(cases=new.ravel()))
    v, least = table["cases"], new[new > 0].min() / 2
    assert v.transform == "log10" and np.allclose(10.0**v.values, np.maximum(new.ravel(), least))
    assert any(n.startswith("cases is compared in percent") and "0 counts as" in n
               for n in table.notes)


def test_a_change_in_one_of_the_countries_is_found_in_cases_and_in_their_total():
    new, df = _countries(np.random.default_rng(6), size=(5, 7), steps=35, each=2.0)
    for name, values in (("cases", new), ("total_cases", new.cumsum(axis=1))):
        r = sweep(df.assign(**{name: values.ravel()}), rng=np.random.default_rng(0), replicas=299)
        f, = [f for f in r.findings if f.grade != "weak"]
        what = "cases" if name == "cases" else "weekly rise of total_cases"
        assert f.headline == (f"A jump in {what} for country = C03 on 2020-10-05, but not for the "
                              "others")
        assert f.effect.percent_ci[0] < 100 < f.effect.percent_ci[1]
    assert any("total_cases adds something up in every country" in n for n in r.notes)


def _sold(rng, units=8, quarters=16):
    """Chips sold so far, of eight kinds that come to the market at different times."""
    new = np.round(np.exp(rng.normal(6, 1, (units, 1)) + 0.1 * np.arange(quarters)
                          + rng.normal(0, 0.3, (units, quarters))))
    return new, pd.DataFrame({
        "chip": np.repeat([f"chip {k}" for k in range(units)], quarters),
        "until": np.tile(pd.date_range("2021-03-31", periods=quarters, freq="QE"), units),
        "units": new.cumsum(axis=1).ravel()})


def test_the_names_of_the_rows_can_say_that_a_column_adds_up():
    new, df = _sold(np.random.default_rng(0))
    df["name"] = [f"{c} cumulative until {d:%B %Y}" for c, d in zip(df.chip, df.until, strict=True)]
    df["units"] += 50_000  # they were sold for years before, so the column does not begin small
    for told in (df, df.drop(columns="name").rename(columns={"until": "cumulative until"})):
        v = build_table(told)["units"]
        assert v.key == "quarterly rise of units"
        assert np.allclose(raw(v).reshape(new.shape)[:, 1:], new[:, 1:])
    assert build_table(df.drop(columns="name"))["units"].key == "units"


def test_a_total_that_is_corrected_later_is_one_all_the_same():
    new, df = _sold(np.random.default_rng(1))
    df = df.rename(columns={"units": "cumulative units"})
    df.loc[20, "cumulative units"] = df.loc[19, "cumulative units"] - 5
    table = build_table(df)
    v = table["cumulative units"]
    assert v.key == "quarterly rise of cumulative units" and np.isnan(v.values[20])
    assert any("It falls in 1 of 120 periods, which no total does; they are left out." in n
               for n in table.notes)


def test_what_begins_small_and_never_falls_adds_up_whatever_its_name():
    """Unless a high value is followed by a small step, as in a level that grows and is noisy."""
    rng = np.random.default_rng(2)
    _, df = _sold(rng)
    assert build_table(df)["units"].key == "quarterly rise of units"
    level = 10 + 30 * np.arange(16) + rng.uniform(-14, 14, (8, 16))
    assert np.diff(level, axis=1).min() > 0 and np.median(level[:, 0] / level[:, -1]) < 0.25
    assert build_table(df.assign(units=level.ravel()))["units"].key == "units"


def _so_far(rng, slows=False, years=8.0, rates=(9.0, 6.0, 12.0, 3.0, 10.0)):
    """Models trained so far on five chips, each at an even pace. Every new model is a row for every
    chip. With ``slows`` the first chip gets a fifth of its models after four years."""
    events = []
    for k, rate in enumerate(rates):
        t = rng.uniform(0, 1.5) if k else 0.0
        while (t := t + rng.exponential(1 / (rate * (0.2 if slows and k == 0 and t > 4 else 1)))
               ) < years:
            events.append((round(2017 + t, 3), k))
    have, rows = np.zeros(len(rates), dtype=int), []
    for when, k in sorted(events):
        have[k] += 1
        rows += [(f"chip {j}", when, int(have[j])) for j in range(len(rates)) if have[j]]
    df = pd.DataFrame(rows, columns=["chip", "Year (decimal)", "Cumulative models"])
    return df.groupby(["chip", "Year (decimal)"], as_index=False).max()


def test_a_total_with_a_row_for_every_event_is_read_once_a_month():
    """Most rows repeat the last total, and say nothing that the row before did not say."""
    df = _so_far(np.random.default_rng(0))
    table = build_table(df)
    v = table["Cumulative models"]
    assert v.key == "monthly rise of Cumulative models"
    assert v.n < 5 * 96 and any(
        n == "Cumulative models adds something up in every chip. It is examined by how much comes "
        "on top in every month." for n in table.notes)
    one = df[df.chip == "chip 2"]
    last = one["Cumulative models"].groupby(
        np.floor((one["Year (decimal)"] - 2017) * 12 + 1e-6).astype(int)).max()
    mine = raw(v)[one.index.to_numpy()]
    assert np.allclose(mine[np.isfinite(mine)], last.diff()[last.index.diff() == 1])


def test_an_even_pace_shows_no_break_in_a_total_and_a_slower_one_does():
    """When every row counts, one in three such tables breaks somewhere."""
    for seed in (3, 6, 8, 12):  # in the last one Ramadan seemed to matter to the monthly numbers
        r = sweep(_so_far(np.random.default_rng(seed)), rng=np.random.default_rng(seed),
                  replicas=199, designs=["did", "its", "feast"])
        assert not [f.headline for f in r.findings if "Cumulative" in f.headline]
    for seed in range(3):
        df = _so_far(np.random.default_rng(seed), slows=True, rates=(48, 24, 60, 12, 40))
        r = sweep(df, rng=np.random.default_rng(seed), replicas=199, designs=["did"],
                  groups=["chip = chip 0"], at=[("Year (decimal)", 2021.0, "a rival")])
        f = next(f for f in r.findings if f.test.label == "a rival")
        assert f.headline.startswith("A drop in monthly rise of Cumulative models for chip = "
                                     "chip 0")


def test_what_a_law_lifts_once_is_no_total():
    """Wages of a state hardly ever fall either. Their name does not say that they add up."""
    rng = np.random.default_rng(3)
    wage = 10 + np.cumsum(rng.gamma(4, 0.1, (12, 40)), axis=1) + rng.uniform(0, 5, (12, 1))
    df = pd.DataFrame({"state": np.repeat([f"S{k:02d}" for k in range(12)], 40),
                       "year": np.tile(np.arange(1980, 2020), 12), "wage": wage.ravel(),
                       "total_staff": (1000 + 1000 * wage + 100 * np.cumsum(
                           rng.gamma(4, 1, (12, 40)), axis=1)).ravel()})
    table = build_table(df)
    assert {"wage", "total_staff"} <= {v.key for v in table.variables}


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
