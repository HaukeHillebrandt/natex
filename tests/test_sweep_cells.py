"""Lessons from 286 real tables: what a row is, and what names a row.

Downloads of a dashboard are cross tables in long form: one row per week, firm and city with a
number in it. Which rows exist says how the table was made. Rows that share one value because they
are the same thing (254 anonymous clusters at one longitude) are one observation, and their name
is no reason for anything.
"""

import numpy as np
import pandas as pd
import pytest

from natex.data.cells import find_cells, total_rows
from natex.sweep.columns import build_table
from natex.sweep.designs import plan, relations, run_job
from natex.sweep.did import group_break
from natex.sweep.findings import KEPT
from natex.sweep.runner import sweep


def _postings(rng, jump=0.0, totals=False, weeks=40):
    """Open jobs per week, lab and city. Some cities open late; they have no rows before."""
    cities = [f"city {c}" for c in "abcdefghijkl"]
    level = rng.normal(3, 0.6, (3, 12))
    rows = []
    for w in range(weeks):
        day = pd.Timestamp("2026-01-05") + pd.Timedelta(weeks=w)
        for i, lab in enumerate(("Ada", "Bix", "Cyr")):
            for c, city in enumerate(cities):
                if c >= 9 and w < 20:
                    continue
                y = level[i, c] + 0.01 * w + jump * (lab == "Ada" and w >= 25) + rng.normal(0, .12)
                rows.append((day.date().isoformat(), lab, city, round(float(np.exp(y)), 1)))
    df = pd.DataFrame(rows, columns=["week", "lab", "city", "open_roles"])
    if totals:
        total = df.groupby(["week", "city"], as_index=False)["open_roles"].sum()
        df = pd.concat([df, total.assign(lab="All labs")], ignore_index=True)
    return df


def test_the_rows_of_a_cross_table_are_no_events():
    r = sweep(_postings(np.random.default_rng(0)))
    assert r.table.panel is not None and set(r.table.panel.unit.split(" × ")) == {"lab", "city"}
    assert not r.tests.target.str.contains("number of rows").any()
    assert not r.tests.target.str.contains(r"^(?:city|lab) = ").any()
    assert not [f for f in r.findings if f.grade != "weak"]
    assert any("one row for every" in n for n in r.notes)


def test_a_lab_that_hires_is_still_found_in_a_cross_table():
    r = sweep(_postings(np.random.default_rng(1), jump=0.7))
    best = r.findings[0]
    assert best.test.target == "open_roles" and "lab" in best.test.group
    assert best.grade in ("strong", "moderate") and abs(best.test.cutoff - 2026.49) < 0.06


def test_a_city_that_opens_is_followed_from_then_on():
    """New cities with few jobs lower the average of a lab, though no city lost any."""
    df = _postings(np.random.default_rng(6))
    small = df.lab.eq("Bix") & df.city.isin([f"city {c}" for c in "jkl"])
    df.loc[small, "open_roles"] /= 8
    r = sweep(df, targets=["open_roles"], groups=["lab = Bix"])
    assert not [f for f in r.findings if f.grade != "weak"]


def test_the_total_is_no_lab():
    table = build_table(_postings(np.random.default_rng(2), totals=True))
    assert any("All labs" in n and "total" in n for n in table.notes)
    total = np.arange(table.n) >= table.n - np.sum([40 * 9 + 20 * 3])
    assert np.isnan(table["open_roles"].values[total]).all()
    assert "lab = All labs" not in table
    assert np.isfinite(table["open_roles"].values[~total]).all()


def _shares(rng, names):
    """An answer in percent for everybody, the first name, and for the groups of people."""
    parts = rng.uniform(5, 60, len(names) - 1)
    return zip(names, [round(float(rng.dirichlet(np.ones(parts.size)) @ parts), 1), *parts])


def test_a_question_that_begins_with_overall_is_no_total():
    rng = np.random.default_rng(12)
    questions = ["Overall, would you say that life is good?", "Do you like tea?", "Do you ski?"]
    df = pd.DataFrame([(q, a, w, pct) for q in questions for w in range(12)
                       for a, pct in _shares(rng, ("All", "18-29", "30-49", "50+"))],
                      columns=["question", "age", "wave", "pct"])
    notes = " ".join(build_table(df).notes)
    assert "'All' are the average" in notes and "life is good" not in notes


def _firms(seed, total="Zeta", how="total", names=("Ash", "Birch", "Cedar"), months=60):
    """Sales of a few firms, one of which grows from a day on, and a row for all of them."""
    g = np.random.default_rng(seed)
    y = np.array([100 * (i + 1) + 3 * g.normal(size=months).cumsum() for i in range(len(names))])
    y[0, 35:] += 40
    y = np.round(y, 1)
    rows = y.sum(axis=0) if how == "total" else np.round(y.mean(axis=0), 2)
    df = pd.DataFrame({"month": np.tile(pd.date_range("2018-01-01", periods=months, freq="MS"),
                                        len(names) + 1),
                       "firm": np.repeat([*names, total], months), "sales": np.r_[y.ravel(), rows]})
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.mark.parametrize("total, how", [("All firms", "total"), ("Zeta", "total"),
                                        ("Zeta", "average"), ("World", "total")])
def test_a_total_is_no_unit_of_a_panel(total, how):
    """It moves whenever one of its parts does, and was compared with them."""
    table = build_table(_firms(1, total, how))
    groups = {v.key for v in (*table.variables, *table.unit_flags) if v.source == "firm"}
    assert groups == {"firm = Ash", "firm = Birch", "firm = Cedar"} and table.panel.n_units == 3
    assert table.notes == [f"firm: the rows of '{total}' are the {how} of the others and are left "
                           "out."]


@pytest.mark.parametrize("total", ["Zeta", "All firms"])
def test_a_total_is_found_among_many_firms_on_many_days(total):
    """As the last of 80 names it was not looked at."""
    names = [f"firm {k}" for k in range(80)]
    df = _firms(2, total, names=names, months=900).sort_values("firm", ignore_index=True)
    found = total_rows(df["firm"], pd.factorize(df["month"])[0], [df["sales"].to_numpy()])
    assert found[0] == total and found[1].sum() == 900 and found[2] == "total"


@pytest.mark.parametrize("seed", range(6))
def test_what_only_nearly_adds_up_is_no_total(seed):
    """Firms with 100, 200 and 300 are: three names, and the third is about the sum of the others,
    the second about the average. Counts that stay the same add up, too. Neither is a total."""
    g = np.random.default_rng(seed)
    df = _firms(seed)
    alone = df[df.firm != "Zeta"].reset_index(drop=True)
    size = alone.firm.map({"Ash": 100, "Birch": 200, "Cedar": 300})
    alone["sales"] = np.round(size + g.normal(0, 0.5, len(alone)), seed % 3)
    alone["shops"] = alone.firm.map({"Ash": 1, "Birch": 2, "Cedar": 3})
    assert build_table(alone).notes == [] and build_table(alone).panel.n_units == 3


def test_a_name_such_as_world_needs_numbers_that_fit():
    """A newspaper called World sells less than the others."""
    df = _firms(3, "World")
    df.loc[df.firm == "World", "sales"] = np.round(
        20 + np.random.default_rng(0).normal(0, 2, 60), 1
    )
    table = build_table(df)
    assert table.panel.n_units == 4 and not table.notes


def test_people_with_damaged_numbers_are_no_cells():
    """One copy of a famous survey numbers 3,010 people from 0 to 991. Enough yes/no answers tell
    the three people with one number apart."""
    rng = np.random.default_rng(15)
    df = pd.DataFrame({"id": np.arange(3010) % 992,
                       **{f"south{k}": rng.integers(0, 2, 3010) for k in range(20)},
                       "year": rng.integers(1970, 1990, 3010), "wage": rng.normal(6, 1, 3010)})
    assert build_table(df).cells == ()


def test_runs_that_happened_once_are_events():
    """Every run has its own model, team and day. Nothing is followed from day to day."""
    rng = np.random.default_rng(20)
    df = pd.DataFrame(
        [
            (
                f"model {rng.integers(40)}",
                f"team {rng.integers(8)}",
                rng.normal(),
                pd.Timestamp("2025-05-01") + pd.Timedelta(days=int(d)),
            )
            for d in range(160)
        ],
        columns=["model", "team", "score", "created"],
    )
    table = build_table(df)
    assert table.panel is None and table.cells == ()


def test_districts_with_a_number_are_places_and_no_cells():
    rng = np.random.default_rng(21)
    df = pd.DataFrame([(f"S{s}", d, rng.lognormal(5, 1), rng.normal(50, 9)) for s in range(30)
                       for d in range(1, 8)], columns=["state", "district", "spending", "vote"])
    assert "density" in {j.design for j in plan(build_table(df))}


def test_two_waves_of_people_stay_people():
    rng = np.random.default_rng(16)
    who = np.tile(np.arange(300), 2)
    df = pd.DataFrame({"id": who, "spring": np.repeat([0, 1], 300), "sat": np.tile(
        rng.normal(1000, 150, 300).round(-1), 2), "gpa": rng.normal(2.5, 0.5, 600)})
    table = build_table(df)
    assert table.cells == () and {"density"} <= {j.design for j in plan(table)}


@pytest.mark.parametrize("scale, total", [
    (("All or almost all", "Some", "None"), None), (("All", "Some", "None"), None),
    (("All the time", "Often", "Never"), None), (("All others", "Paris", "Rome"), None),
    (("All", "Women", "Men"), "All"), (("All labs", "Ada", "Bix"), "All labs"),
    (("All", "No college", "Some college"), "All"), (("All people", "Old", "Young"), "All people"),
    (("Total", "Ada", "Bix"), "Total"), (("World", "Chad", "Peru"), "World")])
def test_which_names_mean_a_total(scale, total):
    rng = np.random.default_rng(17)
    df = pd.DataFrame(
        [(f"question {q}", a, pct) for q in range(30) for a, pct in _shares(rng, scale)],
        columns=["question", "lab", "pct"],
    )
    found = total_rows(df["lab"], pd.factorize(df["question"])[0], [df["pct"].to_numpy()])
    assert (None if found is None else found[0]) == total
    df["pct"] = rng.uniform(5, 60, len(df))  # no name is believed if the numbers say otherwise
    assert total_rows(df["lab"], pd.factorize(df["question"])[0], [df["pct"].to_numpy()]) is None


def test_a_missing_name_is_a_name_too():
    """In a table of fields and subfields the empty subfield is often the whole field."""
    df = _postings(np.random.default_rng(18), totals=True)
    df["lab"] = df["lab"].where(df["lab"] != "All labs", None)
    table = build_table(df)
    assert table.panel is not None and any("the empty name are the total" in n for n in table.notes)
    df = _postings(np.random.default_rng(19))
    df["lab"] = df["lab"].where(df["lab"] != "Bix", None)
    table = build_table(df)
    assert table.panel is not None and np.isfinite(table["open_roles"].values).all()


def test_what_never_changes_within_a_unit_responds_to_nothing():
    """Which continent a country lies in is no outcome, even if new countries join late."""
    rng = np.random.default_rng(13)
    rows = [(f"c{c}", 2000 + t, "Asia" if c % 3 else "Europe", c % 3 == 0, rng.normal())
            for c in range(60) for t in range(20) if t >= 10 or c % 2]
    df = pd.DataFrame(rows, columns=["country", "year", "continent", "island", "y"])
    df["island"] = df.island.astype(int)
    keys = {k for j in plan(build_table(df)) if j.running == "year" for k in j.targets}
    assert "y" in keys and not {"continent = Asia", "continent = Europe", "island"} & keys


def test_a_new_mix_of_rows_along_a_measure_needs_a_reason():
    """Chips above some speed are mostly made by one firm: that is no response of anybody."""
    rng = np.random.default_rng(14)
    x = rng.uniform(0, 100, 500)
    df = pd.DataFrame({"speed": x, "maker": np.where(
        rng.random(500) < np.where(x > 62.3, 0.95, 0.1), "N", rng.choice(["A", "B"], 500))})
    df["price"] = rng.normal(size=500)
    r = sweep(df)
    assert r.findings and all(f.grade == "weak" for f in r.findings if f.test.design == "rd")


@pytest.mark.parametrize("n, columns", [(1500, 9), (10_000, 12), (30_000, 14)])
def test_answers_to_many_questions_are_no_cells(n, columns):
    """Enough answers name nearly every person. A few pairs of people still answer alike, and as
    many as chance would have it."""
    rng = np.random.default_rng(n)
    answers = {f"q{k}": rng.integers(0, 3 + k % 4, n) for k in range(columns)}
    names = {k: v for k, v in answers.items()}
    assert find_cells(names) == ()
    everybody_once = np.arange(n) // (n // 5), np.arange(n) % (n // 5)
    assert set(find_cells({**names, "a": everybody_once[0], "b": everybody_once[1]})) == {"a", "b"}


def test_a_list_of_events_stays_one():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 500, 400), "D"),
        "city": rng.choice(["a", "b", "c", "d"], 400), "kind": rng.choice(["x", "y"], 400),
        "size": rng.normal(size=400)})
    table = build_table(df)
    assert table.panel is None
    assert {"arrivals"} <= {j.design for j in plan(table)}


def test_a_name_is_no_reason():
    """Forty copies of one machine have one efficiency. "chip = X" says nothing about 265."""
    rng = np.random.default_rng(4)
    x = np.r_[rng.uniform(100, 500, 300), np.full(40, 265.0)]
    df = pd.DataFrame({"efficiency": x, "chip": np.r_[rng.choice(list("ABC"), 300),
                                                      np.full(40, "X")]})
    df["eligible"] = (df.efficiency >= 300).astype(int)
    df["supplier"] = np.where(df.chip == "X", "secret", np.where(rng.random(340) < 0.06, "N", None))
    rel = relations(build_table(df))
    assert ("efficiency", "supplier = secret") not in rel.rules  # though few rows name another one
    assert ("efficiency", "chip = X") not in rel.rules and rel.linked("efficiency", "chip = X")
    assert ("efficiency", "eligible") in rel.rules


def test_a_class_is_a_rule_as_a_whole_or_not_at_all():
    rng = np.random.default_rng(5)
    size = rng.uniform(1, 100, 600)
    law = np.select([size < 10, size < 50], ["micro", "small"], "large")
    task = np.where(size > 90, "chat", rng.choice(["code", "maths", "image"], 600))
    rel = relations(build_table(pd.DataFrame({"size": size, "law": law, "task": task})))
    assert ("size", "law = micro") in rel.rules
    assert ("size", "task = chat") not in rel.rules  # the other tasks follow no rule


def test_a_property_of_the_state_has_as_many_values_as_there_are_states():
    """The minimum wage is one number per state, however many people live there."""
    p = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        state = rng.integers(0, 40, 1200)
        wage, own = rng.uniform(5, 15, 40), rng.normal(0, 1, 40)
        df = pd.DataFrame({"state": [f"s{s}" for s in state], "minimum": wage[state],
                           "income": own[state] + rng.normal(size=1200)})
        table = build_table(df)
        job = next(j for j in plan(table, running=["minimum"], targets=["income"])
                   if j.design == "rd")
        p += [t.p_value for t in run_job(table, job, rng, replicas=99) if t.kind == "jump"]
    assert np.mean(np.array(p) <= 0.05) <= 0.15


def test_a_group_without_a_single_case_is_no_proof():
    """0 of 19 when 8% are expected happens one time in five."""
    p = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        t = np.r_[rng.uniform(2010, 2023, 565), rng.uniform(2023, 2026, 418),
                  rng.uniform(2010, 2023, 114), rng.uniform(2023, 2026, 19)]
        g = np.r_[np.zeros(983), np.ones(133)]
        y = (rng.random(t.size) < np.where(t < 2023, 0.009, 0.08)).astype(float)
        b = group_break(t, y, g, rng, replicas=99, independent=True)
        p.append(b.tests["jump"].p_value)
    assert np.mean(np.array(p) <= 0.05) <= 0.12 and np.nanmin(p) > 1e-4


def test_a_group_with_too_few_rows_around_the_break_is_no_crash():
    rng = np.random.default_rng(7)
    n = 160
    df = pd.DataFrame(
        {
            "day": pd.to_datetime("2025-03-01")
            + pd.to_timedelta(np.sort(rng.integers(0, 500, n)), "D"),
            "lab": np.where(rng.random(n) < 0.12, "A", rng.choice(["B", "C", "D"], n)),
        }
    )
    df["score"] = rng.normal(size=n) + 3 * ((df.lab == "A") & (df.day > "2026-03-01"))
    df["cost"] = np.exp(rng.normal(size=n))
    r = sweep(df)
    assert r.asked > 0


def test_the_grade_of_a_pile_needs_a_limit():
    """Ten machines rated at exactly 2e15 because a new number format begins there."""
    rng = np.random.default_rng(8)
    x = np.r_[10 ** rng.uniform(12, 15.2, 220), np.full(14, 2e15), 10 ** rng.uniform(15.35, 16, 60)]
    df = pd.DataFrame({"speed": x, "new_format": np.where(x >= 2e15, x / 2, np.nan),
                       "size": rng.normal(size=x.size)})
    r = sweep(df)
    assert not [f for f in r.findings if f.test.kind == "pile" and f.grade == "strong"]


@pytest.mark.parametrize("seed", range(3))
def test_nothing_in_a_cross_table_is_nothing(seed):
    rng = np.random.default_rng(100 + seed)
    r = sweep(_postings(rng, totals=True))
    assert not [f for f in r.findings if f.grade in ("strong", "moderate")]


def _visits(seed=0, products=6, jump=0.0, towns=24, months=36, wide=0.1):
    """Visitors of a shop in every town and month, once more in the row of each of its products,
    next to what was sold of that product."""
    rng = np.random.default_rng(seed)
    t, town, product = (a.ravel() for a in np.meshgrid(
        np.arange(months), np.arange(towns), np.arange(products), indexing="ij"))
    visitors = np.exp(rng.normal(5, 0.5, towns) + np.cumsum(rng.normal(0, wide, (months, towns)), 0)
                      + jump * (np.arange(months)[:, None] >= 20) * (np.arange(towns) < 8))
    return pd.DataFrame({
        "month": pd.period_range("2021-01", periods=months, freq="M").astype(str).to_numpy()[t],
        "town": [f"town {k}" for k in town], "region": np.where(town < 8, "north", "south"),
        "product": [f"product {k}" for k in product], "visitors": visitors[t, town].round(1),
        "sold": np.exp(rng.normal(3, 0.4, t.size)).round(1)})


def test_a_number_that_every_product_repeats_counts_once():
    """Six copies of the visitors of 24 towns are 24 towns, and not 144 units."""
    df = _visits(jump=0.5)
    table = build_table(df)
    unit = table.units[table.panel.unit]
    known = {k: np.unique(unit[np.isfinite(table[k].values)]).size for k in ("visitors", "sold")}
    assert known == {"visitors": 24, "sold": 144}
    assert any("visitors is the same for every product" in n for n in table.notes)
    # the answer is that of a table with one row for every town and month
    once = df[df["product"] == "product 0"].drop(columns=["product", "sold"])
    a, b = (next(f for f in sweep(z, targets=["visitors"], groups=["region = north"]).findings
                 if f.test.design == "did").effect for z in (df, once))
    assert a.estimate == pytest.approx(b.estimate, rel=0.02)
    assert a.ci == pytest.approx(b.ci, rel=0.1)


def test_copies_of_a_town_prove_nothing():
    """A town goes its own way. Six copies of it that all do look like six proofs."""
    p = []
    for seed in range(12):
        r = sweep(_visits(seed), targets=["visitors"], groups=["region = north"], replicas=99)
        p.append(r.tests.p_value.min())
    assert np.median(p) > 0.05


def test_a_number_of_the_state_in_the_row_of_every_county():
    rng = np.random.default_rng(3)
    year, county = (a.ravel() for a in np.meshgrid(np.arange(2000, 2020), np.arange(60),
                                                   indexing="ij"))
    state = county // 5
    jobless = rng.normal(6, 1, 12) + np.cumsum(rng.normal(0, 0.3, (20, 12)), 0)
    df = pd.DataFrame({"county": [f"c{k}" for k in county], "state": [f"s{k}" for k in state],
                       "year": year, "jobless": jobless[year - 2000, state],
                       "births": rng.normal(12, 1, year.size)})
    table = build_table(df)
    unit = table.units[table.panel.unit]
    assert table.panel.unit == "county"
    assert np.unique(unit[np.isfinite(table["jobless"].values)]).size == 12
    assert np.unique(unit[np.isfinite(table["births"].values)]).size == 60
    # what is the same everywhere is one series, and a number of its own stays what it is
    df["nation"] = df.groupby("year").jobless.transform("mean")
    assert np.isfinite(build_table(df)["nation"].values).all()


def test_what_was_sold_without_a_name_says_nothing_about_the_visitors():
    """Nobody looks up the cells of a cross table: "unspecified" is one of its products. Its own
    number changes on the day when the visitors do, and that is no other way to keep the table."""
    df = _visits(jump=0.5)
    df["product"] = df["product"].replace({"product 5": "unspecified"})
    df["sold"] *= np.where((df["month"] >= "2022-09") & (df["product"] == "unspecified"), 3, 1)
    sold, visitors = (next(f for f in found if f.test.target == k) for found in [
        sweep(df).findings] for k in ("sold", "visitors"))
    assert not [c for c in visitors.checks if c.name == KEPT and c.passed is False]
    assert visitors.grade == "strong"
    # and it goes by the name that six products have, not by those of 24 rows or a few more
    assert sold.headline.startswith("A jump in sold for unspecified in Sep 2022"), sold.headline
