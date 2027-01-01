"""Treatments that are amounts: a minimum wage, a tax rate, a price, a dosage.

Units change the amount in steps, each at its own date and by its own size. The effect is told
per unit of the amount, compared with units that kept theirs at the same time.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import plan
from natex.sweep.dose import dose_effect, unit_of
from natex.sweep.runner import sweep


def _wages(effect=-2.0, units=30, movers=14, periods=16, seed=0, noise=1.0, sizes=(0.5, 1.0, 2.0),
           down=0.0, dates=(5, 6, 7, 8, 9, 10), again=0.3, trend=0.0, carry=0.0):
    """States raise (or, a share ``down`` of them, lower) a minimum wage. ``again``: share of the
    states that take a second step later. ``effect`` is per dollar. ``trend``: how much states
    differ in their yearly drift; ``carry``: how much of a good year is left in the next."""
    rng = np.random.default_rng(seed)
    level = rng.normal(0, 3, units)
    common = rng.normal(0, 1, periods).cumsum()
    drift = trend * rng.normal(size=units)
    amount = np.repeat(rng.choice([4.0, 4.25, 5.0, 6.0], units)[:, None], periods, axis=1)
    for i in range(movers):
        start, sign = rng.choice(dates), -1 if rng.random() < down else 1
        amount[i, start:] += sign * rng.choice(sizes)
        if rng.random() < again and start + 3 < periods:
            amount[i, start + 3:] += sign * rng.choice(sizes)
    e = rng.normal(size=(units, periods))
    for t in range(1, periods):
        e[:, t] = carry * e[:, t - 1] + np.sqrt(1 - carry**2) * e[:, t]
    y = level[:, None] + common + drift[:, None] * np.arange(periods) + noise * e + effect * (
        amount - amount[:, :1])
    unit, year = (x.ravel() for x in np.indices((units, periods)))
    return pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": 1990 + year,
                         "minwage": amount.ravel(), "jobs": y.ravel()})


def _ask(d, seed=0, **kw):
    return dose_effect(d["state"], d["year"], d["minwage"], d["jobs"],
                       np.random.default_rng(seed), **kw)


def test_the_effect_per_dollar_is_measured():
    d = _wages()
    e = _ask(d)
    assert e.reason is None
    assert e.estimate == pytest.approx(-2.0, abs=0.35) and e.p_value < 1e-3
    assert e.ci[0] < -2.0 < e.ci[1] < 0
    assert (e.n_treated, e.n_control) == (14, 16)
    assert e.pretrend_p > 0.05
    k, gap = e.path["event_time"], e.path["gap"]
    assert np.abs(gap[k < 0]).max() < 1 and gap[k >= 0].max() < -1  # per dollar, before and after


def test_the_measure_does_not_depend_on_the_currency():
    d = _wages()
    e, cents = _ask(d), _ask(d.assign(minwage=100 * d["minwage"]))
    assert cents.estimate == pytest.approx(e.estimate / 100)
    assert cents.p_value == pytest.approx(e.p_value)
    assert np.allclose(np.array(cents.ci) * 100, e.ci)
    other = _ask(d.assign(jobs=1000 - 5 * d["jobs"]))
    assert other.estimate == pytest.approx(-5 * e.estimate) and other.p_value == pytest.approx(
        e.p_value)


def test_steps_down_count_as_much_as_steps_up():
    d = _wages(down=0.5, movers=20, units=36)
    e = _ask(d)
    assert e.estimate == pytest.approx(-2.0, abs=0.4)
    assert e.up.estimate == pytest.approx(-2.0, abs=0.7)
    assert e.down.estimate == pytest.approx(-2.0, abs=0.7)
    assert e.up.n + e.down.n == e.n_treated


def test_larger_steps_that_do_more_are_told_from_a_mere_switch():
    """The same years, states and sizes: once the wage works per dollar, once any rise does."""
    grows, switch = [], []
    for seed in range(8):
        d = _wages(units=40, movers=24, seed=seed, sizes=(0.5, 1.0, 3.0))
        e = _ask(d)
        grows.append((e.more.estimate - 2 * e.more.se, e.more.estimate + 2 * e.more.se))
        raised = d["minwage"] > d.groupby("state")["minwage"].transform("first")
        rise = d["minwage"] - d.groupby("state")["minwage"].transform("first")
        s = _ask(d.assign(jobs=d["jobs"] + 2.0 * rise - 3.0 * raised))
        switch.append((s.more.estimate - 2 * s.more.se, s.more.estimate + 2 * s.more.se))
    assert np.mean([hi < 0 for _, hi in grows]) >= 0.85
    assert np.mean([lo <= 0 <= hi for lo, hi in switch]) >= 0.75


def test_no_unit_serves_as_a_comparison_after_it_has_changed():
    """Effects that build up make later years of the first movers a wrong comparison."""
    d = _wages(effect=0.0, noise=0.2, movers=24, seed=1)
    base = d.groupby("state")["minwage"].transform("first")
    first = d[d["minwage"] != base].groupby("state")["year"].min()
    age = d["year"] - d["state"].map(first)
    rise = d["minwage"] - base
    d["jobs"] += np.where(age >= 0, -0.5 * (1 + age) * rise, 0.0)
    e = _ask(d)
    assert e.estimate < -1 and e.ci[0] < e.estimate < e.ci[1]
    late = e.path["gap"][e.path["event_time"] == 4]
    assert late == pytest.approx(-2.5, abs=0.5)


def test_without_an_effect_small_p_values_are_rare():
    p = np.array([_ask(_wages(effect=0.0, seed=s, units=20, movers=8, periods=12, carry=0.5,
                              trend=0.1), s, permutations=99).p_value for s in range(120)])
    assert np.isfinite(p).all()
    assert np.mean(p <= 0.05) <= 0.1 and np.mean(p <= 0.01) <= 0.04 and np.mean(p <= 0.5) >= 0.35


def test_the_interval_covers_the_truth():
    hits = [e.ci[0] <= -1.0 <= e.ci[1] for e in (
        _ask(_wages(effect=-1.0, seed=s, units=18, movers=7, periods=12, carry=0.4), s,
             permutations=99) for s in range(60))]
    assert np.mean(hits) >= 0.88


def test_few_units_are_judged_by_all_ways_to_hand_out_the_steps():
    d = _wages(units=9, movers=2, sizes=(1.0, 2.0), again=0, seed=3, effect=-30)
    e = _ask(d)
    # nine units for the first path, eight for the next
    assert e.smallest_p == pytest.approx(1 / 72)
    assert e.p_value == pytest.approx(1 / 72)
    one = _ask(_wages(units=9, movers=1, again=0, effect=-30))
    assert one.p_value == pytest.approx(1 / 9) and not np.isfinite(one.ci).all()


@pytest.mark.parametrize("change, why", [
    (lambda d: d.assign(minwage=5.0), "never changes"),
    (lambda d: d.assign(minwage=5.0 + (d["year"] >= 1996)), "nobody is left"),
    (lambda d: d[d["state"].isin(["S00", "S01"])], "too few"),
    (lambda d: d.assign(jobs=np.nan), "no complete rows"),
    (lambda d: d.assign(jobs=3.0), "never changes by itself"),
])
def test_what_cannot_be_answered_says_why(change, why):
    e = _ask(change(_wages()))
    assert np.isnan(e.estimate) and np.isnan(e.p_value) and why in e.reason


def test_a_step_that_everybody_takes_ends_the_comparison():
    """From 2000 on a federal law raises all of them: nobody is left who kept the old amount."""
    d = _wages(movers=12, dates=(3, 4, 5), again=0)
    late = d["year"] >= 2000
    all_ = d.assign(minwage=np.where(late, np.maximum(d["minwage"], 9.0), d["minwage"]))
    all_["jobs"] += np.where(late, 50 * (all_["minwage"] - d["minwage"]), 0)  # whatever it does
    e, before = _ask(all_), _ask(d[~late])
    assert e.estimate == pytest.approx(before.estimate) and e.p_value == before.p_value
    assert (e.n_treated, e.n_control) == (12, 18)


def test_unbalanced_panels_and_missing_values():
    d = _wages(units=40, movers=20)
    rng = np.random.default_rng(0)
    d.loc[rng.random(len(d)) < 0.1, "jobs"] = np.nan
    d.loc[rng.random(len(d)) < 0.05, "minwage"] = np.nan
    d = d[(d["state"] > "S05") | (d["year"] > 1992)]
    e = _ask(d.sample(frac=1, random_state=0))
    assert e.estimate == pytest.approx(-2.0, abs=0.5) and e.p_value < 0.01


def test_an_amount_that_goes_back_leaves_nothing_behind():
    d = _wages(units=30, movers=0)
    changed = d["state"] < "S10"
    d["minwage"] += np.where(changed & d["year"].between(1995, 1999), 2.0, 0.0)
    for stays in (0.0, -4.0):
        jobs = d["jobs"] - 2 * np.where(changed & d["year"].between(1995, 1999), 2.0, 0.0) + (
            stays * (changed & (d["year"] > 1999)))
        e = _ask(d.assign(jobs=jobs))
        assert e.estimate == pytest.approx(-2.0, abs=0.4)
        assert e.remains.n == 10  # per dollar of what was taken back
        assert e.remains.estimate == pytest.approx(stays / 2, abs=0.4) and 0 < e.remains.se < 0.5


# ---------------------------------------------------------------------------------------
# which columns are amounts
# ---------------------------------------------------------------------------------------


def _fine(d, seed=0):
    """The same wages with more than twelve different values, as every state has its own."""
    extra = np.random.default_rng(seed).integers(0, 40, d["state"].nunique()) * 0.05
    return d.assign(minwage=(d["minwage"] + d["state"].map(dict(zip(
        d["state"].unique(), extra, strict=True)))).round(2))


def _asked(table, **kw):
    return {(j.group, j.unit): j.targets for j in plan(table, **kw) if j.design == "dose"}


def test_a_minimum_wage_with_many_values_is_a_treatment_and_no_outcome():
    d = _fine(_wages())
    assert d["minwage"].nunique() > 12
    table = build_table(d)
    assert [a.key for a in table.amounts] == ["minwage"]
    assert table["minwage"].law and not table["minwage"].outcome
    assert _asked(table) == {("minwage", "state"): ("jobs",)}
    assert not [j for j in plan(table) if "minwage" in j.targets]


def test_a_drinking_age_is_an_amount_next_to_the_law_that_it_becomes():
    d = _wages()
    d["minage"] = 18 + d["minwage"].rank(method="dense").astype(int) % 4
    d["minage"] = np.where(d["state"] < "S14", 18 + (d["year"] >= 1996) * (
        1 + d["state"].str[1:].astype(int) % 3), 21)
    table = build_table(d.drop(columns="minwage"))
    assert [v.key for v in table.variables if v.source == "minage"] == ["minage rises"]
    assert [a.key for a in table.amounts] == ["minage"] and table["minage"].kind == "numeric"
    asked = {j.design: j.group for j in plan(table) if j.design in ("dose", "policy")}
    assert asked == {"dose": "minage", "policy": "minage rises"}


@pytest.mark.parametrize("column", [
    lambda d, rng: 1000 + rng.normal(0, 50, len(d)).cumsum(),  # an income: other every year
    # rare events
    lambda d, rng: np.where(rng.random(len(d)) < 0.06, rng.integers(1, 30, len(d)), 0),
    lambda d, rng: (d["year"] >= 1993 + d["state"].str[1:].astype(int) % 9) * (
        1 + d["state"].str[1:].astype(int) % 2),  # no law, a primary or a secondary one
    lambda d, rng: 0.5 * (d["year"] >= 1997),  # two values: yes or no
])
def test_what_is_no_amount(column):
    d = _wages().drop(columns="minwage")
    d["x"] = column(d, np.random.default_rng(0))
    assert not build_table(d).amounts


def test_a_tax_goes_up_by_points_and_a_price_by_percent():
    """Both are spread as widely as prices are. But a tax goes up by a point wherever it was before,
    and a higher price goes up by more."""
    rng = np.random.default_rng(0)
    d, level = _wages(movers=0, units=40), 10.0 ** rng.uniform(-0.3, 1.3, 40)
    raised = np.zeros((40, 16))
    for i in range(30):
        raised[i, rng.integers(4, 12):] += rng.choice([0.5, 1.0, 1.5])
    tax = np.round(level[:, None] + raised, 2).ravel()
    price = np.round(level[:, None] * 1.2 ** (2 * raised), 2).ravel()
    for keep in ([], ["tax", "price"]):
        table = build_table(d.drop(columns="minwage").assign(tax=tax, price=price), keep=keep)
        assert {a.key: a.transform for a in table.amounts} == {"tax": "identity", "price": "log10"}
        assert table["tax"].transform == "identity" and (table["tax"].values == tax).all()
    firms = build_table(d.rename(columns={"state": "firm"}).assign(minwage=tax))
    assert firms["minwage"].outcome and firms["minwage"].transform == "identity"
    assert firms.amounts == [firms["minwage"]]  # the same column on both sides of a question


def test_a_firm_sets_its_price_and_it_can_respond_to_something():
    d = _fine(_wages()).rename(columns={"state": "firm", "minwage": "price"})
    table = build_table(d)
    assert [a.key for a in table.amounts] == ["price"] and table["price"].outcome
    assert ("price", "firm") in _asked(table)


def test_numbers_written_as_text():
    d = _fine(_wages())
    table = build_table(d.assign(minwage=[f"${x:.2f}" for x in d["minwage"]]))
    assert _asked(table) == {("minwage", "state"): ("jobs",)}


def test_who_sets_the_amount_is_the_unit():
    """Twenty people of each state are asked every year, or four counties: the state decides."""
    d = _fine(_wages(units=16, movers=8))
    people = d.loc[d.index.repeat(12)].reset_index(drop=True)
    people["works"] = np.random.default_rng(0).random(len(people)) < 0.6
    table = build_table(people)
    assert table.panel is None and "minwage" in {a.key for a in table.amounts}
    assert "works" in _asked(table)["minwage", "state"] and not table["minwage"].outcome
    counties = d.loc[d.index.repeat(4)].reset_index(drop=True)
    counties["county"] = counties["state"] + "-" + (counties.index % 4).astype(str)
    counties["jobs"] += np.random.default_rng(0).normal(size=len(counties))
    table = build_table(counties)
    assert table.panel.unit == "county" and list(_asked(table)) == [("minwage", "state")]


def test_what_all_units_change_together_is_no_treatment():
    """Every state gets its new number in 1997, as from a census: nobody is left to compare with."""
    d = _fine(_wages(movers=0))
    d["minwage"] += (d["year"] >= 1997) * (0.4 + d["state"].str[1:].astype(int) % 5 * 0.5)
    table = build_table(d)
    assert not table.amounts and table["minwage"].outcome
    time, x = table["year"].values, table["minwage"].values
    unit, why = unit_of(table, time, x, named=True)
    assert unit == "state" and why.startswith("all units (state) change it in the same period")


def test_two_corrected_numbers_are_no_treatment():
    d = _fine(_wages(movers=2))
    table = build_table(d)
    assert not table.amounts and table["minwage"].outcome
    assert [a.key for a in build_table(d, keep=["minwage"]).amounts] == ["minwage"]


@pytest.mark.parametrize("name, read", [
    ("stage", False), ("shops", True), ("beertax", True), ("dose_mg", True), ("limit", True)])
def test_numbers_that_may_stand_for_kinds_need_a_name_that_counts(name, read):
    """Stages 1 to 7, in steps: stage 6 is not twice stage 3. But six shops are twice three, and a
    tax of six cents is twice one of three."""
    d = _fine(_wages(movers=0))
    level = 1 + d["state"].str[1:].astype(int) % 7
    d[name] = level + (d["year"] >= 1996 + level) * (1 + level % 2) * (level < 6)
    assert set(d[name]) == set(range(1, 8))
    table = build_table(d.drop(columns="minwage"))
    assert bool(table.amounts) is read
    assert [a.key for a in build_table(d, keep=[name]).amounts] == [name]  # somebody says so
    r = _sweep(d.drop(columns="minwage"), designs=["dose"])
    assert (
        bool(r.asked) is read and any(n.startswith("nothing to test") for n in r.notes) is not read
    )


@pytest.mark.parametrize("name, digits", [
    *((name, k) for name in ("real_wage", "wage_with_tax", "log_real_wage") for k in (2, 1, None)),
    ("rank", None), ("percentile", 2)])
def test_what_follows_from_an_amount_at_every_date_is_no_outcome(name, digits):
    """Prices rise from year to year, so a real wage moves by itself. But it is the wage."""
    d = _fine(_wages())
    late = d["year"].to_numpy() - 1990
    prices = 1.03 ** late * (1 + 0.02 * np.random.default_rng(0).normal(size=16))[late]
    rank = d.groupby("year")["minwage"].rank()
    d[name] = {"real_wage": d["minwage"] / prices, "wage_with_tax": 1.2 * d["minwage"] + 0.3 * late,
               "log_real_wage": np.log(d["minwage"] / prices), "rank": rank,
               "percentile": rank**1.2 / 30}[name]
    if digits is not None:
        d[name] = d[name].round(digits + 2 * name.startswith("log"))
    table = build_table(d)
    assert table.skipped[name] == "follows from minwage, date by date" and name not in table
    assert _asked(table) == {("minwage", "state"): ("jobs",)}
    assert name in build_table(d, keep=[name])  # somebody asks for it
    r = _sweep(d, designs=["dose"], targets=[name], fdr=1)
    assert not r.findings and (r.asked == 0 or any(
        "the outcome is computed from the amount itself" in n for n in r.notes)), r.notes


@pytest.mark.parametrize("name, stays", [("total_tax", "total_tax"), ("log_index", "minwage")])
def test_an_amount_with_a_common_part_on_top_is_the_same_amount(name, stays):
    """The tax of a state, and the same with the federal tax, which rose once for everybody."""
    d = _fine(_wages())
    common = 1.0 * (d["year"] >= 1999)
    d.insert(0, name, d["minwage"] + 2 + common if name == "total_tax" else np.log(
        d["minwage"]) + 0.1 * common)
    table = build_table(d)
    assert [a.key for a in table.amounts] == [stays] and list(_asked(table)) == [(stays, "state")]
    assert ({name, "minwage"} - {stays}).pop() in table.skipped


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("name, why", [
    ("lag", "minwage, 1 period earlier"), ("lag3", "minwage, 3 periods earlier"),
    ("lead", "minwage, 1 period later"), ("change", "the change in minwage"),
    ("change_pct", "the relative change in minwage"), ("dlog", "the relative change in minwage"),
    ("so_far", "minwage, but for what every state began with")])
def test_what_is_computed_from_an_amount_is_neither_outcome_nor_treatment(name, why, first):
    """A table made for a regression has the wage of last year as well, and its change."""
    d = _fine(_wages(movers=20))
    path = d.groupby("state")["minwage"]
    made = {"lag": path.shift(1), "lag3": path.shift(3), "lead": path.shift(-1),
            "change": path.diff(), "change_pct": (100 * path.pct_change()).round(1),
            "dlog": np.log(d["minwage"]) - np.log(path.shift(1)),
            "so_far": (d["minwage"] - path.transform("first")).round(2)}[name]
    d.insert(0 if first else len(d.columns), name, made)
    table = build_table(d)
    assert table.skipped[name] == why and [a.key for a in table.amounts] == ["minwage"]
    assert not [v for v in table.variables if v.source == name]
    assert not [note for note in table.notes if note.startswith(f"{name} ")]
    assert _asked(table) == {("minwage", "state"): ("jobs",)}
    assert name in build_table(d, keep=[name])


def test_a_mark_for_high_amounts_is_no_outcome():
    """People of a state that pays 6 or more. That some of them are marked is the wage itself."""
    d = _fine(_wages(units=16, movers=8))
    people = d.loc[d.index.repeat(12)].reset_index(drop=True)
    people["high"] = np.where(people["minwage"] >= 6, "yes", "no")
    people["works"] = np.random.default_rng(0).random(len(people)) < 0.6
    table = build_table(people)
    assert table["high"].outcome and "high" not in _asked(table)["minwage", "state"]
    assert "works" in _asked(table)["minwage", "state"]


@pytest.mark.parametrize("name, how, why", [
    ("kaitz", lambda w, o: (w / o).round(3), "minwage divided by other"),
    ("multiple", lambda w, o: (o / w).round(3), "other divided by minwage"),
    ("paid", lambda w, o: (w * o).round(1), "minwage times other")])
@pytest.mark.parametrize("first", [True, False])
def test_what_was_computed_from_an_amount_and_another_column_is_no_outcome(name, how, why, first):
    """A minimum wage as a share of the median wage goes up with the wage by definition. It was the
    strongest finding of a table in which the wage does nothing."""
    d = _fine(_wages())
    d["other"] = np.random.default_rng(1).normal(17, 2, len(d)).round(2)
    d[name] = how(d["minwage"], d["other"])
    table = build_table(d[[name, *d.columns[:-1]]] if first else d)
    left = {v.source for v in table.variables}
    assert table.skipped[name] == why and name not in left
    assert {"minwage", "other", "jobs"} <= left and [v.key for v in table.amounts] == ["minwage"]


@pytest.mark.parametrize("order", [["sales", "sold"], ["sold", "sales"]])
def test_what_is_sold_is_an_outcome_and_the_price_times_it_is_none(order):
    """Each of the two follows from the price and the other one."""
    d = _fine(_wages()).rename(columns={"minwage": "price"})
    d["sold"] = np.random.default_rng(1).integers(200, 900, len(d))
    d["sales"] = (d["sold"] * d["price"]).round(0)
    table = build_table(d[["state", "year", "price", *order]])
    assert table.skipped["sales"] == "price times sold" and "sold" not in table.skipped


@pytest.mark.parametrize("digits", [3, 12])
@pytest.mark.parametrize("first", [True, False])
def test_a_ratio_that_takes_the_same_steps_is_no_amount_either(digits, first):
    """Where the median wage of a state never changes, the ratio goes up in steps as well."""
    d = _fine(_wages())
    usual = np.random.default_rng(1).normal(17, 2, 30).round(2)
    d["median"] = usual[d["state"].str[1:].astype(int)]
    d["kaitz"] = (d["minwage"] / d["median"]).round(digits)
    table = build_table(d[["kaitz", *d.columns[:-1]]] if first else d)
    assert [v.key for v in table.amounts] == ["minwage"] and "median" not in table.skipped
    assert table.skipped["kaitz"] == "minwage divided by median"


def test_what_only_looks_computed_from_an_amount_stays():
    """What follows a product but for 1% is a measurement. Of a price with a tax and one without it
    nobody can say which was computed."""
    d, rng = _fine(_wages(noise=0.1)), np.random.default_rng(1)
    d["net"] = rng.normal(17, 2, len(d)).round(2)
    d["gross"] = (d["net"] + d["minwage"]).round(2)
    d["close"] = (d["minwage"] * d["net"] * (1 + rng.normal(0, 0.01, len(d)))).round(2)
    assert {"jobs", "net", "gross", "close"} <= {v.source for v in build_table(d).variables}


def test_of_an_amount_and_its_logarithm_the_amount_is_kept_wherever_it_stands():
    """Where the logarithm stood first, the wage was set aside as its exponential."""
    d = _fine(_wages())
    d.insert(0, "lnwage", np.log(d["minwage"]).round(4))
    table = build_table(d)
    assert table.skipped["lnwage"] == "the logarithm of minwage"
    assert [v.key for v in table.amounts] == ["minwage"]


def test_what_follows_a_rule_along_the_amount_is_no_outcome_of_it():
    """A firm sets its price. The fee of the platform is a tenth of it, up to a cap."""
    d = _fine(_wages(movers=20)).rename(columns={"state": "firm", "minwage": "price"})
    d["fee"] = (0.1 * d["price"].clip(upper=6)).round(3)
    table = build_table(d)
    assert table["fee"].outcome and "fee" not in table.skipped
    assert _asked(table)["price", "firm"] == ("jobs",)


def test_a_fee_that_moves_with_the_tax_is_an_amount_of_its_own():
    d = _fine(_wages(movers=20))
    more = d["minwage"] - d.groupby("state")["minwage"].transform("first")
    d["fee"] = (30 + 4 * np.sqrt(more) + d["state"].str[1:].astype(int) % 7).round(1)
    d["began_with"] = d.groupby("state")["minwage"].transform("first")
    table = build_table(d)
    assert {a.key for a in table.amounts} == {"minwage", "fee"} and "began_with" in table


def test_what_follows_an_amount_closely_is_an_outcome():
    d = _fine(_wages())
    d["lowest_pay"] = (1.1 * d["minwage"] + np.random.default_rng(0).normal(0, 0.05, len(d))).round(
        2
    )
    table = build_table(d)
    assert set(_asked(table)["minwage", "state"]) == {"jobs", "lowest_pay"}
    f, _ = _told(d, targets=["lowest_pay"])
    assert abs(f.effect.per_unit.estimate - 1.1) < 0.03 and f.grade == "strong"


def test_people_and_firms_can_share_an_amount_that_is_no_law():
    d = _fine(_wages(units=16, movers=8)).rename(columns={"state": "chain", "minwage": "shops"})
    visits = d.loc[d.index.repeat(6)].reset_index(drop=True)
    table = build_table(visits)
    assert [a.key for a in table.amounts] == ["shops"] and table["shops"].outcome


def test_whoever_names_an_amount_decides():
    """A tax rate that changes in every third year is no rule by itself, unless somebody says so."""
    rng = np.random.default_rng(0)
    d = _wages(movers=0).drop(columns="minwage")
    late = d["state"].str[1:].astype(int) % 2 * (d["year"] >= 1993)
    d["rate"] = np.round(20 + late * (rng.random(len(d)) < 0.5).cumsum() * 0.1, 1)
    assert not build_table(d).amounts
    table = build_table(d, keep=["rate"])
    assert _asked(table, groups=["rate"]) == {("rate", "state"): ("jobs",)}


# ---------------------------------------------------------------------------------------
# the whole sweep
# ---------------------------------------------------------------------------------------


def _ages(per_year=0.0, switch=0.0, units=40, movers=26, periods=18, seed=0, noise=1.0):
    """States raise a drinking age of 18, 19 or 20 to 21, or not all the way."""
    rng = np.random.default_rng(seed)
    age = np.repeat(rng.choice([18, 18, 19, 20], units)[:, None], periods, axis=1)
    for i in range(movers):
        start = rng.integers(5, 12)
        age[i, start:] = rng.integers(age[i, 0] + 1, 22)
    age[movers:, :] = rng.choice([18, 19, 20, 21], units - movers)[:, None]
    rise = age - age[:, :1]
    deaths = rng.normal(20, 3, units)[:, None] + rng.normal(0, 1, periods).cumsum() + rng.normal(
        0, noise, (units, periods)) + per_year * rise + switch * (rise > 0)
    unit, year = (x.ravel() for x in np.indices((units, periods)))
    return pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": 1980 + year,
                         "minage": age.ravel(), "deaths": deaths.ravel()})


def _sweep(d, seed=0, **kw):
    return sweep(d, rng=np.random.default_rng(seed), **kw)


def test_a_minimum_wage_is_found_by_a_sweep_that_is_told_nothing():
    r = _sweep(_fine(_wages()))
    f = r.found[0]
    assert (f.test.design, f.test.group, f.test.target, f.grade) == (
        "dose", "minwage", "jobs", "strong")
    assert f.headline == "The more minwage goes up, the lower jobs"
    assert f.sentence.startswith("For every 1 by which a state raised minwage, the average of jobs "
                                 "fell by ")
    assert "compared with states that kept theirs. 14 of 30 states changed minwage" in f.sentence
    assert f.effect.per_unit.estimate == pytest.approx(-2, abs=0.35)
    assert f.effect.per_unit.interval[0] < -2 < f.effect.per_unit.interval[1]
    said = r.describe(f)["effect"]["per_unit"]
    assert (said["of"], said["unit"]) == ("minwage", "1 of minwage")
    assert len([g for g in r.found if g.test.target == "jobs"]) == 1


def test_the_other_answers_do_not_depend_on_the_questions_about_amounts():
    """Amounts are corrected as a family of their own, as policies are: a law that is a yes or no is
    judged as if nobody had asked about the wage as well."""
    d = _fine(_wages(effect=0.0))
    d["law"] = ((d["state"] > "S20") & (d["year"] >= 1996 + d["state"].str[1:].astype(int) % 5)) * 1
    with_it, without = _sweep(d).tests, _sweep(d, designs=[
        "rd", "its", "did", "subset", "policy", "density", "arrivals", "feast"]).tests
    rest = with_it[with_it["design"] != "dose"].reset_index(drop=True)
    assert (with_it["design"] == "dose").sum() == 1 == (rest["design"] == "policy").sum()
    pd.testing.assert_frame_equal(rest[["p_value", "q_value"]], without[["p_value", "q_value"]])


def test_a_column_is_told_once_in_the_version_that_says_more():
    """Deaths fall by 2 for every year of the drinking age, or by 4 wherever it rises at all."""
    more = _sweep(_ages(per_year=-2.0), designs=["dose", "policy"])
    assert {t for t in more.tests["design"]} == {"dose", "policy"}
    assert (more.tests["p_value"] < 1e-3).all()  # both versions are clear
    assert [(f.test.design, f.test.group) for f in more.found] == [("dose", "minage")]
    assert more.found[0].headline == "The more minage goes up, the lower deaths"
    switch = _sweep(_ages(switch=-4.0), designs=["dose", "policy"])
    assert [(f.test.design, f.test.group) for f in switch.found] == [("policy", "minage rises")]
    assert switch.found[0].headline == "A fall in deaths once minage rises"
    assert switch.found[0].sentence.startswith("“minage” rises in ")


@pytest.mark.parametrize("per_dollar, once, told", [
    (0.0, -3.0, ("policy", "law")), (-2.0, 0.0, ("dose", "minwage"))])
@pytest.mark.parametrize("fine", [True, False])
def test_a_law_next_to_its_amount_is_told_once_in_the_version_that_says_more(per_dollar, once, told,
                                                                           fine):
    """Every raise costs three jobs, however large it is. It was told per dollar, and the column
    that says when the law came was only named beside it. Nor is it "once minwage rises" then."""
    d = _wages(effect=per_dollar)
    d["law"] = (d["minwage"] > d.groupby("state")["minwage"].transform("first")).astype(int)
    d["jobs"] += once * d["law"]
    r = _sweep(_fine(d) if fine else d, designs=["dose", "policy"])
    assert [(f.test.design, f.test.group) for f in r.found] == [told]
    assert r.found[0].effect.estimate == pytest.approx(per_dollar + once, abs=0.7) or not once


def test_two_rare_switches_are_not_one_because_most_rows_are_off_in_both():
    from natex.sweep.amounts import _same_switch
    one, other = np.zeros((2, 1000))
    one[:20], other[30:50] = 1, 1
    assert (one == other).mean() > 0.95 and not _same_switch(one, other)
    assert _same_switch(one, np.where(np.arange(1000) < 3, np.nan, np.roll(one, 1)))


def test_the_answer_of_no_is_told_once_too():
    r = _sweep(_ages(), designs=["dose", "policy"], fdr=1)
    assert len(r.tests) == 2 and len(r.findings) == 1 and not r.found


def test_a_named_amount_is_asked_about_and_no_outcome():
    d = _fine(_wages())
    r = _sweep(d, groups=["minwage"])
    assert "minwage" not in set(r.tests["target"])
    assert [f.test.design for f in r.found if f.test.group == "minwage"] == ["dose"]


@pytest.mark.parametrize("change, why", [
    (lambda d: d.assign(minwage=d["state"].str[1:].astype(float) * 1.37), "never changes within"),
    (lambda d: d.assign(minwage=d["minwage"] + (d["year"] >= 1997) * d["state"].str[1:].astype(
        float).add(1)).assign(minwage=lambda q: np.where(q["year"] < 1997, 5.0, q["minwage"])),
     "all units"),
    (lambda d: d.assign(minwage=np.random.default_rng(0).normal(5, 1, len(d))), "all units"),
    (lambda d: pd.DataFrame({"year": np.arange(1960, 2020),
                             "minwage": np.arange(60) // 7 * 0.35 + 1,
                             "jobs": np.random.default_rng(0).normal(size=60)}),
     "takes a date and several units"),
])
def test_a_named_number_that_is_no_treatment_says_why(change, why):
    with pytest.raises(ValueError, match=why):
        _sweep(change(_fine(_wages())), groups=["minwage"], designs=["dose"])


def test_a_number_that_a_state_keeps_may_still_matter_from_some_date_on():
    """Who names it without a design is asked for the design that knows such numbers."""
    d = _fine(_wages(units=30, periods=24))
    r = _sweep(d.assign(minwage=d["state"].str[1:].astype(float) * 1.37), groups=["minwage"])
    assert set(r.tests.loc[r.tests["group"] == "minwage", "design"]) == {"exposure"}


def test_breaks_of_single_states_are_the_same_story():
    r = _sweep(_fine(_wages(periods=34, movers=12, dates=(12, 14, 16, 18, 20), noise=0.7)))
    did = r.tests[(r.tests["design"] == "did") & (r.tests["target"] == "jobs")]
    assert (did["q_value"] < 0.05).sum() > 3  # some states alone show it as well
    assert [f.test.design for f in r.found if f.test.target == "jobs"] == ["dose"]
    assert any("the same break within state = S" in line for line in r.found[0].also)


def _two_laws(other=1.2, per_unit=-2.5, later=None, tax=True, without=0, units=40, periods=24,
              seed=0):
    """Every state changes its tax at some time, except the last few. Eighteen of them introduce a
    licence, at dates of their own or so many years ``later`` than they changed their tax."""
    rng = np.random.default_rng(seed)
    start = np.where(np.arange(units) < units - without, rng.integers(4, 13, units), 99)
    licence = np.where(np.arange(units) < 18, rng.integers(8, 19, units) if later is None else
                       start + later, 99)
    licence[units - without:] = rng.integers(8, 19, without)
    size = rng.integers(1, 5, units) / 2 if tax else np.ones(units)
    first = rng.integers(4, 9, units) if tax else np.zeros(units)
    i, t = (x.ravel() for x in np.indices((units, periods)))
    after = t >= start[i]
    return pd.DataFrame({
        "state": [f"S{u:02d}" for u in i], "year": 1990 + t, "tax": first[i] + size[i] * after,
        "licence": (t >= licence[i]).astype(int), "sales": rng.normal(20, 2, units)[i]
        + rng.normal(0, 0.4, periods).cumsum()[t] + per_unit * size[i] * after
        + other * (t >= licence[i]) + rng.normal(0, 1, i.size)})


@pytest.mark.parametrize("tax", [True, False])
@pytest.mark.parametrize("other, per_unit, without", [(1.2, -2.5, 0), (2.5, -1.2, 0),
                                                      (1.2, -2.5, 3)])
def test_a_second_law_is_not_hidden_by_one_that_all_states_have(other, per_unit, without, tax):
    """Once every state has the first law, those with any other are a part of them, and without
    them nobody is left to compare. Whichever of the two was less clear was gone."""
    d = _two_laws(other, per_unit, tax=tax, without=without)
    r = _sweep(d, designs=["policy", "dose"])
    told = {f.test.group.split()[0]: f.effect.estimate for f in r.found if f.test.target == "sales"}
    assert told == {"tax": pytest.approx(per_unit, abs=0.4),
                    "licence": pytest.approx(other, abs=0.45)}
    assert not any("other side" in n for n in r.notes)
    assert not any("the same break within" in a for f in r.found for a in f.also)


def test_units_are_cut_where_another_amount_changes():
    """In any order of the rows, with a gap in the amount and rows of no known state."""
    d = _two_laws(units=12, periods=10).drop(columns="licence")
    d["tax"] = 5.0 + (d["year"] >= 1994) * (d["state"] < "S06") + (d["year"] >= 1997) * (
        d["state"] < "S03")
    d.loc[d["year"].isin([1993, 1995]), "tax"] = np.nan
    d.loc[d["state"] == "S11", "state"] = None
    d = d.sample(frac=1, random_state=1).reset_index(drop=True)
    table = build_table(d)
    ids = table.while_it_stays("tax", "state", "year").units["state"]
    assert np.all((ids == -1) == d["state"].isna())
    parts = d.assign(part=ids)[ids >= 0].groupby(["state", "part"])["year"].agg(["min", "max"])
    years = {s: sorted(map(tuple, g.to_numpy())) for s, g in parts.groupby(level="state")}
    assert years["S00"] == [(1990, 1993), (1994, 1996), (1997, 1999)]  # a gap changes nothing
    assert years["S04"] == [(1990, 1993), (1994, 1999)] and years["S08"] == [(1990, 1999)]
    assert np.unique(ids[ids >= 0]).size == 3 * 3 + 3 * 2 + 5
    assert np.array_equal(table.units["state"] >= 0, ids >= 0)  # the table itself stays as it was
    assert np.unique(table.units["state"]).size == 12


@pytest.mark.parametrize("tax", [True, False])
@pytest.mark.parametrize("later, told", [
    (0, "licence switches on as well, and these data cannot tell the two apart"),
    (1, "licence switches on as well in some cases, and shows nothing by itself while {} stays as "
        "it is")])
def test_a_second_law_that_comes_with_the_first_is_the_same_story(later, told, tax):
    r = _sweep(_two_laws(0.0, later=later, tax=tax, seed=1 + tax), designs=["policy", "dose"])
    found, clear = ([f for f in r.found if f.test.target == "sales"],
                    r.tests[r.tests["q_value"] <= 0.05])
    assert len(found) == 1 and found[0].test.group.startswith("tax") and {*clear["group"]} >= {
        "licence"}
    assert found[0].also == [told.format("tax")]


@pytest.mark.parametrize("p, told", [
    ([0.03], 1), ([0.03] + [0.5] * 7, 0), ([0.01, 0.01] + [0.5] * 6, 2), ([0.5] * 8, 0),
    ([float("nan")] * 3, 0), ([0.01, float("nan")], 1)])
def test_a_second_law_is_asked_about_many_outcomes_and_corrected_for_it(p, told, monkeypatch):
    """Eight outcomes move with the tax, so they seem to move with a licence that often came with
    it. Each of them is asked about again, and one in twenty says yes by chance."""
    runner = sys.modules["natex.sweep.runner"]
    monkeypatch.setattr(runner, "_ask_at", lambda table, m, *a: SimpleNamespace(
        p_value=p[int(m.target[1:])]))

    def event(group):
        members = [SimpleNamespace(design="policy", running="year", unit="state", group=group,
                                   target=f"y{k}", p_value=1e-4) for k in range(len(p))]
        return runner.Event(members[0], members)

    tax, licence = event("tax"), event("licence")
    table = SimpleNamespace(while_it_stays=lambda *a: None)
    back = runner._second_laws(table, [tax, licence], [tax], np.random.default_rng(0))
    assert sum(len(e.members) for e in back) == told
    assert [t.group for t in tax.parts] == ([] if told else ["licence"])


def test_workers_do_not_matter():
    d = _fine(_wages(effect=-0.6))
    one, two = (_sweep(d, designs=["dose", "policy", "did"], workers=n) for n in (1, 2))
    pd.testing.assert_frame_equal(one.tests, two.tests)
    assert [f.sentence for f in one.findings] == [f.sentence for f in two.findings]


# ---------------------------------------------------------------------------------------
# words and checks
# ---------------------------------------------------------------------------------------


def _told(d, **kw):
    r = _sweep(d, designs=["dose"], **kw)
    assert len(r.findings) == 1, [t for t in r.tests["reason"]]
    f = r.findings[0]
    return f, {c.name: c for c in f.checks}


def test_steps_down_and_steps_up_check_each_other():
    f, checks = _told(_wages(down=0.4, movers=20, units=40))
    assert f.grade == "strong" and checks["back when it goes back"].passed
    assert "11 raised it and 9 lowered it, by 0.5 to 2.5." in f.sentence
    assert "where the amount went down (9 units) the outcome went the other way, too (+" in checks[
        "back when it goes back"].detail
    up, checks = _told(_fine(_wages()))
    assert checks["back when it goes back"].passed is None
    assert "no unit went down" in checks["back when it goes back"].detail and up.grade == "strong"


def test_where_most_states_lower_it_the_story_is_about_lowering():
    f, _ = _told(_wages(down=1.0))
    assert f.headline == "The more minwage goes down, the higher jobs"
    assert (
        "For every 1 by which a state lowered minwage, the average of jobs rose by " in f.sentence
    )
    assert "all lowered it, by " in f.sentence
    assert f.effect.estimate > 0 > f.effect.per_unit.estimate  # for a wage that is higher by one


def test_a_mere_switch_fails_the_more_the_more():
    f, checks = _told(_ages(switch=-4.0))
    assert f.headline == "A fall in deaths when minage goes up" and f.grade != "strong"
    assert checks["the more, the more"].passed is False
    assert "it may count that the amount changed, and not how far" in checks[
        "the more, the more"].detail
    assert "Larger steps did not do more: it may count that it changed, not how far." in f.sentence


def test_what_is_left_when_an_amount_is_back_where_it_was():
    """Ten states take their wage back after five years. If jobs come back, too, that speaks for the
    wage, and if they do not, something else stayed. One or two states cannot tell."""
    d = _wages(units=40, movers=16, again=0.0, seed=2)
    back = (d["state"] >= "S20") & (d["state"] < "S30")
    up = back & d["year"].between(1996, 2000)
    d["minwage"] += 2.0 * up
    d["jobs"] -= 4.0 * up
    _, checks = _told(d)
    assert checks["gone afterwards"].passed is True
    assert "% of the change is left" in checks["gone afterwards"].detail
    _, checks = _told(d.assign(jobs=d["jobs"] - 4.0 * (back & (d["year"] > 2000))))
    assert checks["gone afterwards"].passed is False
    assert "something that stays explains it as well" in checks["gone afterwards"].detail
    alone = (d["state"] == "S20") | ~back
    rng = np.random.default_rng(0)
    noisy = d[alone].assign(jobs=d["jobs"] + rng.normal(0, 3, len(d)))
    _, checks = _told(noisy, fdr=1)
    assert checks["gone afterwards"].passed is None
    assert "one unit went back to its first amount" in checks["gone afterwards"].detail


def test_steps_of_one_size_say_nothing_about_larger_ones():
    f, checks = _told(_wages(sizes=(1.0,), again=0.0, movers=16))
    assert checks["the more, the more"].passed is None
    assert checks["the more, the more"].detail == "all units went about as far"
    assert "all raised it, by 1 each." in f.sentence
    assert "Whether larger steps do more cannot be told from these data." in f.sentence


def test_amounts_and_outcomes_in_their_own_units():
    d, rng = _wages(movers=24, units=50), np.random.default_rng(0)
    many = d.loc[d.index.repeat(25)].reset_index(drop=True)
    many["smokes"] = np.where(
        rng.random(len(many)) < np.clip(0.45 + 0.05 * many.pop("jobs"), 0, 1), "yes", "no")
    f, _ = _told(many.rename(columns={"minwage": "wage_dollars"}))
    assert f.headline.startswith("The more wage_dollars goes up, the lower the share of rows with")
    assert (
        "For every dollar by which a state raised wage_dollars, the share of rows with"
        in f.sentence
    )
    assert "percentage points (95% interval −" in f.sentence

    state = d["state"].str[1:].astype(int)
    price = np.round(10.0 ** rng.uniform(1, 3, 50)[state] * 2.0 ** (d["minwage"] - 5), 2)
    sales = np.exp(8 + rng.normal(0, 1.5, 50)[state] + 0.1 * d["jobs"])
    f, _ = _told(pd.DataFrame({"firm": d["state"], "year": d["year"], "price": price,
                               "sales": sales}))
    assert f.sentence.startswith("Each time a firm doubled price, the typical value of sales fell "
                                 "by 1") and "% (95% interval −" in f.sentence
    assert f.effect.per_unit.unit == "tenfold increase in price"
    assert f.effect.per_unit.estimate == pytest.approx(f.effect.estimate / np.log10(2))
    assert f.effect.scale.endswith(", for every doubling of price")


def test_an_answer_of_no_says_how_large_it_could_be():
    f, _ = _told(_fine(_wages(effect=0.0)), fdr=1)
    assert f.headline == "No clear change in jobs when minwage goes up"
    assert "With minwage up by 1, the average of jobs is " in f.sentence
    assert "and states that kept theirs imply " in f.sentence and "The data allow " in f.sentence
    assert f.grade == "weak" and "As an answer about cause and effect" in f.assumption


def test_a_step_that_all_take_together_is_said_to_end_the_comparison():
    """A federal minimum wage of 2002 binds everybody. Who reads the answer has to know that all it
    says comes from the years before."""
    d = _wages(units=40, movers=18, seed=3)
    d.loc[d["year"] >= 2002, "minwage"] += 1
    told = _told(d)[0].sentence
    assert "Until 2001, 18 of 40 states had changed minwage, the first in " in told
    assert told.endswith("The other 22 followed in 2002, so what came later can be compared with "
                         "nobody and is not used.")
    assert "followed in" not in _told(_wages(seed=3))[0].sentence


def test_a_unit_without_a_name_is_called_a_unit():
    d = _wages().rename(columns={"state": "fcode"})
    f, _ = _told(d, groups=["minwage"])
    assert "For every 1 by which a unit (fcode) raised minwage" in f.sentence
    assert "compared with units (fcode) that kept theirs" in f.sentence


def test_few_units_say_how_low_p_can_get():
    f, _ = _told(_wages(units=8, movers=2, again=0.0, noise=0.2, dates=(8,)), groups=["minwage"],
                 fdr=1)
    assert "With so few units p cannot fall below 1/28, however large the change is." in f.sentence
    assert f.grade != "strong"


# ---------------------------------------------------------------------------------------
# odd tables, and questions without an answer
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [
    lambda d, rng: d.assign(jobs=d["jobs"].where(rng.random(len(d)) > 0.15)),
    lambda d, rng: d.assign(minwage=d["minwage"].where(rng.random(len(d)) > 0.1)),
    lambda d, rng: d.assign(jobs=d["jobs"].map("{:.2f}".format), minwage=d["minwage"].map(
        "${:,.2f}".format)),
    lambda d, rng: d.assign(nothing=np.nan, always=1, same="x"),
    lambda d, rng: d.sample(frac=1, random_state=1).reset_index(drop=True),
    lambda d, rng: d[(d["state"] > "S04") | (d["year"] > 1998)],  # some come late
], ids=["outcome missing", "amount missing", "text", "empty columns", "shuffled", "newcomers"])
def test_odd_tables_get_the_same_answer(change):
    d = change(_fine(_wages()), np.random.default_rng(0))
    f, _ = _told(d)
    assert f.headline == "The more minwage goes up, the lower jobs"
    assert f.effect.per_unit.estimate == pytest.approx(-2, abs=0.5)


@pytest.mark.parametrize("change", [
    lambda d: d[d["state"] == "S00"], lambda d: d.head(12), lambda d: d.assign(jobs=3.0),
    lambda d: d[d["year"] < 1992], lambda d: d.assign(jobs=np.nan), lambda d: d.assign(minwage=5.0),
], ids=["one state", "few rows", "constant outcome", "two years", "no outcome", "constant amount"])
def test_tables_that_say_nothing_give_no_finding(change):
    assert "dose" not in {f.test.design for f in _sweep(change(_fine(_wages()))).findings}


def test_a_design_without_a_question_says_why():
    d = _fine(_wages())
    d["minwage"] = 5 + (d["year"] >= 1998) * (1 + d["state"].str[1:].astype(int) * 0.1)
    said = " ".join(_sweep(d, designs=["dose"]).notes)
    assert "nothing to test with dose: it needs a date and a number that units change in steps, " \
           "some of them while others do not." in said
    assert "minwage: all units (state) change it in the same period, so nobody is left" in said
    assert "jobs: it changes in 100% of the periods" in said


def test_a_date_is_not_asked_for():
    said = " ".join(_sweep(_fine(_wages()), designs=["dose"], at=[("year", 1996, None)]).notes)
    assert "dose reads its dates from the amount that units change, so ask without a date" in said


def test_an_outcome_that_is_the_amount_in_other_words_gets_no_answer():
    d = _fine(_wages())
    d["wage_with_tax"] = 1.2 * d["minwage"] + (d["year"] - 1990) * 0.3
    r = _sweep(d, designs=["dose"], targets=["wage_with_tax"], fdr=1)
    assert not r.findings and any(
        "no answer for wage_with_tax when minwage changes: the outcome is computed from the amount "
        "itself" in n for n in r.notes), r.notes


# ---------------------------------------------------------------------------------------
# figures and the command
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("fdr, effect", [(0.05, -2.0), (1, 0.0)])
def test_the_figure_shows_every_unit_and_the_course(tmp_path, monkeypatch, fdr, effect):
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep import figures

    f, _ = _told(_fine(_wages(effect=effect)), fdr=fdr)
    table, kept = build_table(_fine(_wages(effect=effect))), []
    assert figures.support_figure(table, f, tmp_path).png.stat().st_size > 10_000
    monkeypatch.setattr(figures, "store", lambda fig, *a: kept.append(fig))
    monkeypatch.setattr(plt, "close", lambda *a: None)
    figures.lead_figure(table, f, tmp_path)
    ax, side = kept[0].axes[:2]
    assert ax.get_xlabel() == "how far minwage went" and ax.get_ylabel() == "change in jobs"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "states that changed it, one dot each", "the effect in the text, and its 95% interval",
        "states that kept theirs"]
    dots = max((c.get_offsets() for c in ax.collections if len(c.get_offsets()) > 1), key=len)
    assert len(dots) == 14
    assert side.get_title(loc="left") == "With minwage up by 1"
    assert side.get_xlabel() == "periods since the first step"
    monkeypatch.undo()
    plt.close(kept[0])


def test_the_legend_hides_no_unit(tmp_path, monkeypatch):
    """Eighty states without an effect lie everywhere, so that no corner is free."""
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep import figures

    d, kept = _fine(_wages(units=80, movers=60, effect=0.0, down=0.5)), []
    f, _ = _told(d, fdr=1)
    monkeypatch.setattr(figures, "store", lambda fig, *a: kept.append(fig))
    monkeypatch.setattr(plt, "close", lambda *a: None)
    figures.lead_figure(build_table(d), f, tmp_path)
    kept[0].canvas.draw()
    ax, steps = kept[0].axes[0], f.evidence["dose"].steps
    dots = np.c_[steps["size"], steps["change"]]
    low, high = ax.get_ylim()
    seen = (dots[:, 1] > low) & (dots[:, 1] < high)
    assert seen.mean() > 0.9
    assert (
        not ax.get_legend().get_window_extent().count_contains(ax.transData.transform(dots[seen]))
    )
    monkeypatch.undo()
    plt.close(kept[0])


def test_the_command_takes_a_design_and_a_group(tmp_path):
    import json

    from typer.testing import CliRunner

    from natex.cli import app

    pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")
    d = _fine(_wages())
    d.to_csv(tmp_path / "wages.csv", index=False)
    done = CliRunner().invoke(app, ["sweep", str(tmp_path / "wages.csv"), "--design", "dose",
                                    "--group", "minwage", "--out", str(tmp_path / "out"),
                                    "--workers", "1"])
    assert done.exit_code == 0, done.output
    assert "The more minwage goes up, the lower jobs" in done.output
    found, = json.loads((tmp_path / "out" / "wages" / "findings.json").read_text())["findings"]
    assert found["effect"]["per_unit"]["estimate"] == pytest.approx(-2, abs=0.4)
    wrong = CliRunner().invoke(app, ["sweep", str(tmp_path / "wages.csv"), "--group", "jobs",
                                     "--design", "dose", "--out", str(tmp_path / "out")])
    assert wrong.exit_code == 2 and "--group: 'jobs' is no group" in " ".join(wrong.output.split())
    missing = CliRunner().invoke(app, ["sweep", str(tmp_path / "wages.csv"), "--group", "minwge",
                                       "--out", str(tmp_path / "out")])
    assert missing.exit_code == 2 and "--group: no usable column named 'minwge'" in " ".join(
        missing.output.split())
