"""Groups made by cutting a measured column: breaks below or above some value of it, by name and
found blind."""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.breaks import untestable
from natex.sweep.columns import build_table
from natex.sweep.cuts import (
    Cut,
    FirstLook,
    both_smooth,
    columns_to_cut,
    condition,
    cut,
    limit_between,
    limit_of,
    named_cut,
)
from natex.sweep.designs import Job, benjamini_hochberg, plan, relations, run_job
from natex.sweep.runner import Event, _without_mirrors


def _people(n=2000, seed=5, effect=6.0, **more):
    """Health gets better at 65, but only for people with an income up to 20,000. No column says
    so."""
    rng = np.random.default_rng(seed)
    age, income = rng.integers(20, 95, n), np.round(np.exp(rng.normal(10, 0.8, n)))
    df = pd.DataFrame({"age": age, "income": income, "size": rng.integers(1, 7, n),
                       "weight": rng.normal(70, 10, n), "region": rng.choice(["N", "S", "E"], n)})
    df["health"] = 50 - 0.1 * age + 3 * np.log10(income) + effect * (
        (age >= 65) & (income <= 20_000)) + rng.normal(0, 6, n)
    return df.assign(**more)


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(1), replicas=199, **more)


def _checks(f):
    return {c.name: c for c in f.checks}


# ---------------------------------------------------------------------------------------
# a group and its words
# ---------------------------------------------------------------------------------------


def test_a_group_is_named_after_the_condition_and_keeps_missing_values():
    df = _people(400)
    df.loc[:9, "income"] = np.nan
    table = build_table(df)
    g = cut(table, "income", "<=", 20_000)
    assert g.key == "income <= 20,000" and g.words == "income is 20,000 or less"
    assert g.among == "income up to 20,000" and not g.outcome
    assert np.isnan(g.values[:10]).all()
    assert np.array_equal(g.values[10:] == 1, df.income[10:] <= 20_000)
    assert table[g.key] is g and g.key not in [v.key for v in table.variables]
    assert cut(table, "income", "<=", 20_000) is g  # the same group once


@pytest.mark.parametrize("sign, text, among", [
    (">=", "age is 65 or more", "age from 65 on"), (">", "age is more than 65", "age above 65"),
    ("<=", "age is 65 or less", "age up to 65"), ("<", "age is less than 65", "age below 65")])
def test_the_words_of_a_condition(sign, text, among):
    assert condition(build_table(_people(300))["age"], sign, 65) == (text, among)


def test_years_that_are_only_numbers_are_named_once():
    df = pd.DataFrame({"year": np.repeat(np.arange(72, 86, 2), 60),
                       "kids": np.random.default_rng(0).normal(3, 1, 420)})
    g = named_cut(build_table(df), relations(build_table(df)), "year > 82")
    assert (g.words, g.among) == ("year is later than 82", "year after 82")


@pytest.mark.parametrize("below, above, upper, said", [
    (64, 65, True, (">=", 65)), (64, 65, False, ("<=", 64)),  # nobody lies in between
    (19_880.5, 20_110.2, False, ("<=", 20_000)), (19_880.5, 20_110.2, True, (">=", 20_000)),
    (1.5, 2.5, True, (">=", 2))])
def test_a_limit_is_the_number_that_somebody_would_write_down(below, above, upper, said):
    assert limit_between(below, above, upper) == said


def test_a_group_can_be_named_by_a_condition():
    df = _people(600)
    df["asked on"] = pd.to_datetime("2001-01-01") + pd.to_timedelta(np.arange(600) * 5, "D")
    table = build_table(df)
    rel = relations(table)
    for name in ("income < 20000", "income<20,000", "income < $20,000 "):
        assert named_cut(table, rel, name).key == "income < 20,000"
    assert named_cut(table, rel, "income \u2265 20000").key == "income >= 20,000"
    late = named_cut(table, rel, "asked on >= 2004-07-01")
    assert late.key == "asked on >= 2004-07-01"
    assert np.array_equal(late.values == 1, df["asked on"] >= "2004-07-01")
    assert named_cut(table, rel, "region = N") is None and named_cut(table, rel, "age") is None
    assert named_cut(table, rel, "incom < 5") == "incom"  # no such column


@pytest.mark.parametrize("name, why", [
    ("incom < 20000", "no usable column named 'incom': the table has none; did you mean 'income'"),
    ("region < 5", "'region < 5' is no group: region holds names and no numbers; name one of them"),
    ("woman < 1", "'woman < 1' is no group: woman has only two values; name one of them"),
    ("income < abc", "'income < abc' is no group: neither a number nor a date: 'abc'"),
    ("size = 3", "'size = 3' is no group: size holds numbers or dates; name one side of a value, "
                 "such as 'size <= 3'"),
    ("size", "'size' is no group: it is neither a yes/no column nor one value of a column, such as "
             "'town = Ash', nor a side of a value, such as 'size < 10'")])
def test_what_is_no_group_is_refused_with_the_reason(name, why):
    df = _people(300)
    df["woman"] = np.arange(300) % 2
    with pytest.raises(ValueError) as error:
        _sweep(df, groups=[name], targets=["health"])
    assert why in str(error.value)


def test_a_limit_in_a_copy_of_a_column_is_one_in_the_column():
    df = _people(500)
    df["log income"] = np.log(df.income)
    table = build_table(df)
    kept, = [k for k in ("income", "log income") if k in table]
    other = "income" if kept == "log income" else "log income"
    assert other in table.copies
    limit = 20_000 if other == "income" else np.log(20_000)
    g = named_cut(table, relations(table), f"{other} < {limit}")
    assert g.of == kept and np.array_equal(g.values == 1, df.income < 20_000)


# ---------------------------------------------------------------------------------------
# asked by name
# ---------------------------------------------------------------------------------------


def test_a_corner_that_somebody_knows_can_be_asked():
    ask = dict(at=[("age", 65, "Medicare")], targets=["health"], search=False, fdr=1.0)
    out = _sweep(_people(), groups=["income < 20000"], **ask)
    lead = out.findings[0]
    assert lead.grade == "strong"
    assert lead.headline == ("A jump in health at age = 65 among rows with income below 20,000, "
                             "and only there")
    assert lead.sentence.startswith("Among rows with income below 20,000, the average of health "
                                    "goes")
    assert lead.sentence.endswith("Among the others nothing happens there. That is the point named "
                                  "in advance: Medicare.")
    checks = _checks(lead)
    assert checks["only there"].passed and checks["the other edge"].passed
    assert (
        "at income = 20,000 among rows with age from 65 on it is" in checks["the other edge"].detail
    )
    out = _sweep(_people(), groups=["income >= 20000"], **ask)  # the others
    no = next(f for f in out.findings if f.test.group is not None)
    assert not no.test.clear and no.headline.startswith(
        "No clear jump in health at age = 65 among rows with income from 20,000 on")


def test_a_named_group_works_with_the_design_corner_and_along_time():
    df = _people()
    df["asked on"] = pd.to_datetime("2001-01-01") + pd.to_timedelta(
        np.random.default_rng(0).integers(0, 4000, len(df)), "D")
    one, two = (_sweep(df, at=[("age", 65, "Medicare")], groups=["income < 20000"], designs=[d],
                       targets=["health"], search=False) for d in ("corner", "within"))
    assert one.findings[0].headline == two.findings[0].headline and not one.remarks
    late = df["asked on"] >= "2006-01-01"
    df["health"] += 5 * (late & (df.income < 20_000))
    out = _sweep(df, at=[("asked on", "2006-01-01", "a law")], groups=["income < 20000"],
                 targets=["health"], search=False)
    assert out.findings[0].test.design == "did"
    assert "for income below 20,000" in out.findings[0].headline


def test_a_group_can_be_named_on_the_command_line(tmp_path):
    from typer.testing import CliRunner

    from natex.cli import app

    _people().to_csv(tmp_path / "people.csv", index=False)
    ask = ["sweep", str(tmp_path / "people.csv"), "--out", str(tmp_path / "out"), "--replicas",
           "199", "--workers", "1", "--at", "age=65=Medicare"]
    done = CliRunner().invoke(app, [*ask, "--group", "income < 20000", "--outcome", "health"])
    assert done.exit_code == 0, done.output
    said = " ".join(done.output.split())
    assert ("A jump in health at age = 65 among rows with income below 20,000, and only there"
            in said)
    assert (tmp_path / "out" / "report.html").is_file()
    for group, why in (("incom < 20000", "did you mean 'income'"),
                       ("region < 5", "is no group: region holds names")):
        wrong = CliRunner().invoke(app, [*ask, "--group", group])
        assert wrong.exit_code == 2 and "--group: " in wrong.output and why in wrong.output


@pytest.mark.parametrize("group, why", [
    ("income < 100", "no rows with income < 100 (need 100)"),
    ("age < 60", "age is the axis itself, so these are its rows on one side and no group"),
    ("health < 60", "the group says the same as the outcome")])
def test_a_group_that_cannot_answer_says_why(group, why):
    out = _sweep(_people(600), at=[("age", 65, "Medicare")], groups=[group], targets=["health"],
                 search=False)
    assert out.remarks == [f"no answer for health for {out.table[_key(out, group)].among} at age = "
                           f"65 (Medicare): {why}"]


def _key(out, group):
    return next(v.key for v in out.table.combined if isinstance(v, Cut))


def test_units_of_a_panel_have_to_stay_on_one_side():
    rng = np.random.default_rng(3)
    unit, year = (a.ravel() for a in np.meshgrid(np.arange(30), np.arange(2000, 2015)))
    size = rng.uniform(1, 100, 30)[unit]
    df = pd.DataFrame({"town": np.array([f"t{i}" for i in range(30)])[unit], "year": year,
                       "size": size.round(1), "wealth": rng.uniform(1, 100, unit.size).round(1),
                       "score": rng.uniform(0, 100, unit.size).round(1)})
    df["births"] = rng.normal(50, 5, unit.size)
    ask = dict(at=[("score", 50, "a line")], targets=["births"], search=False)
    assert _sweep(df, groups=["size < 50"], **ask).asked  # a town keeps its size
    out = _sweep(df, groups=["wealth < 50"], **ask)
    assert "town changes from one side of wealth < 50 to the other, so it is no fixed group" in (
        out.remarks[0])
    small = np.sort(np.unique(size))[8]
    out = _sweep(df, groups=[f"size < {small:.1f}"], **ask)
    assert "only 8 units (town) with size <" in out.remarks[0] and "(need 12)" in out.remarks[0]


# ---------------------------------------------------------------------------------------
# the first look and the question
# ---------------------------------------------------------------------------------------


def test_the_first_look_is_the_best_of_all_curves_with_and_without_a_jump():
    """The same numbers as least squares, one curve and one place after the other."""
    rng = np.random.default_rng(2)
    n = 700
    x, z = rng.uniform(0, 10, n), rng.integers(0, 3, n)
    y = np.column_stack([rng.normal(size=n) + 1.5 * (x > 6) * (z == 1), rng.normal(size=n)])
    y[rng.random(n) < 0.1, 1] = np.nan
    look = FirstLook(x, 30)
    groups = look.sums(z, 3, y)
    found = look.fit(groups, np.array([1, 2, 0]), inside=False)
    b = look.bins
    for g in range(3):
        for k in range(2):
            mine = (z == g) & np.isfinite(y[:, k])
            w = np.bincount(b.index[mine], minlength=b.count.size).astype(float)
            mean = np.bincount(b.index[mine], y[mine, k], minlength=w.size) / np.maximum(w, 1)
            root, m = np.sqrt(w), int((w > 0).sum())

            def left(columns):
                a = columns * root[:, None]
                fit = a @ np.linalg.lstsq(a, mean * root, rcond=None)[0]
                return float(((mean * root - fit) ** 2).sum())

            smooth = min(m * np.log(left(look.q[:, :d])) + d * np.log(m) for d in look.models)
            places = [j for j in range(w.size) if min(w[:j].sum(), w[j:].sum()) >= np.clip(
                0.03 * mine.sum(), 10, 40) and min((w[:j] > 0).sum(), (w[j:] > 0).sum()) >= 4]
            jumps = min(m * np.log(left(np.column_stack([look.q[:, :d], np.arange(w.size) >= j])))
                        + (d + 1) * np.log(m) for d in look.models for j in places)
            assert found.gain[g, k] == pytest.approx(smooth - jumps, abs=1e-3)
            assert found.n[g, k] == mine.sum()
    assert found.gain[1, 0] > 10 and found.against[1, 0] > 6  # the group that jumps, alone
    assert found.gain[[0, 2], 1].max() < 10


def _corner(df, x="age", y="health", **more):
    table = build_table(df)
    job, = plan(table, designs=["corner"], running=[x], targets=[y], rel=relations(table))
    return run_job(table, job, np.random.default_rng(0), **{"replicas": 199, **more})[0]


def test_the_question_pays_for_every_group_that_was_looked_at():
    df = _people()
    t = _corner(df)
    column, sign, limit, tried = t.moved
    assert (t.design, t.kind, column, sign) == ("corner", "jump", "income", "<=")
    assert 15_000 < float(limit) < 30_000 and t.cutoff == 65 and t.p_value < 0.01
    assert int(tried) == 2 * (5 + 5 + 5)  # income, size and weight at five values, both sides
    # the same group alone, without the other 29
    table = build_table(df)
    job, = plan(table, designs=["within"], running=["age"], targets=["health"],
                groups=[cut(table, column, sign, float(limit)).key])
    alone = next(q for q in run_job(table, job, np.random.default_rng(0), replicas=199)
                 if q.kind == "jump")
    assert alone.cutoff == 65 and t.p_value > 10 * alone.p_value


def test_a_group_that_cannot_answer_does_not_end_the_search(monkeypatch):
    designs, asked = sys.modules["natex.sweep.designs"], []
    scan = designs._scan

    def scans(y, *more):
        asked.append(y.size)
        return scan(y, *more) if len(asked) > 1 else {
            "jump": untestable("jump", "only 11 rows with the rarer value", y.size)}

    monkeypatch.setattr(designs, "_scan", scans)
    t = _corner(_people())
    assert t.p_value <= 0.01 and t.moved[:2] == ("income", "<=")


def test_no_group_breaks_where_nothing_happens():
    low = 0
    for seed in range(30):
        df = _people(900, seed=100 + seed, effect=0.0)
        low += _corner(df).p_value <= 0.05
    assert low <= 4  # 1.5 expected; the first look makes it fewer


def test_which_columns_are_cut():
    df = _people(1500)
    df["asked on"] = pd.to_datetime("2001-01-01") + pd.to_timedelta(np.arange(1500) // 3, "D")
    df["double"] = 2.0 * df.weight  # another name for a column
    df["code"] = np.arange(1500)
    df["old"] = (df.age >= 65).astype(int)
    table = build_table(df)
    columns, left = columns_to_cut(table, relations(table))
    assert [v.key for v in columns] == ["age", "income", "size", "weight", "health", "asked on"]
    assert left == []
    many = pd.DataFrame(np.random.default_rng(0).normal(size=(400, 50)),
                        columns=[f"x{i}" for i in range(50)])
    table = build_table(many)
    columns, left = columns_to_cut(table, relations(table))
    assert len(columns) == 36 and left == [f"x{i}" for i in range(36, 50)]
    note = next(n for n in sweep(many, rng=np.random.default_rng(0), replicas=19, targets=["x0"]
                                 ).notes if "below or above some value" in n)
    assert "x36" in note and "'x36 < 10'" in note


@pytest.mark.parametrize("seed", range(3))
def test_the_second_limit_is_found_where_the_jump_stops(seed):
    rng = np.random.default_rng(seed)
    n = 3000
    x, z = rng.uniform(-1, 1, n), rng.uniform(0, 100, n)
    y = np.sin(2 * x) + 0.02 * z + 1.0 * ((x >= 0) & (z <= 37)) + rng.normal(0, 1, n)
    found = limit_of(x, y, z, 0.0, 0.5, upper=False, way=1.0)
    assert found.around[0] <= 37 <= found.around[1] and found.around[1] - found.around[0] < 25
    assert found.around[0] <= found.gap[0] < found.gap[1] <= found.around[1]
    turned = limit_of(x, -y, -z, 0.0, 0.5, upper=True, way=-1.0)
    assert np.allclose(turned.gap, (-found.gap[1], -found.gap[0]), atol=0.5)
    # those before the cutoff have the effect and lose it there: the same corner from behind
    behind = limit_of(-x, y, z, 1e-9, 0.5, upper=False, way=-1.0)
    assert np.allclose(behind.around, found.around, atol=3)
    assert limit_of(x[:30], y[:30], z[:30], 0.0, 0.5, upper=False, way=1.0) is None


def test_the_range_holds_the_second_limit_wherever_the_effect_is():
    """Those below a limit have the effect past the cutoff, or before it and lose it there."""
    inside = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x, z = rng.uniform(-1, 1, 1500), rng.normal(size=1500)
        before, b = seed % 2 == 0, rng.uniform(-0.7, 0.7)
        y = np.sin(2 * z) + 0.3 * z**2 + ((x < 0) == before) * (z <= b) + rng.normal(size=1500)
        around = limit_of(x, y, z, 0.0, 0.8, upper=False, way=-1.0 if before else 1.0).around
        inside += around[0] <= b <= around[1]
    assert inside >= 35


# ---------------------------------------------------------------------------------------
# found blind
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [5, 7])
def test_a_corner_that_no_column_records_is_found_and_told_once(seed):
    out = _sweep(_people(seed=seed))
    mine = [f for f in out.findings if f.test.target == "health"]
    (lead,) = mine  # not along age and income, nor for groups of healthy people
    assert lead.grade == "moderate"  # nothing says why it should happen there
    assert lead.headline in (
        "A jump in health at age = 65 among rows with income up to 20,000, and only there",
        "A drop in health at income = 20,000 among rows with age from 65 on, and only there")
    assert "Among the others nothing happens there." in lead.sentence
    lo, hi = out.table[lead.test.group].range_of(lead.test)  # of the limit of the other column
    assert lo < (65 if "age from" in lead.headline else 20_000) <= hi
    exact = hi - lo <= 1  # those of 64 are like the others, those of 65 are not
    assert (" may lie anywhere from " in lead.sentence) == (not exact)
    checks = _checks(lead)
    assert checks["known rule"].passed is None and checks["only there"].passed
    edge = checks["the other edge"]  # the change is gone at once, and both edges name one place
    assert edge.passed and edge.detail.startswith("it turns back at the other limit: at ")
    along, other = ("age = 65", "income from "
                                "20,000 on") if "income = 20,000" in lead.headline else (
        "income = 20,000", "age from 65 on")
    assert f"at {along} among rows with " in edge.detail and "19," not in edge.detail
    assert other.split(" from ")[0] in edge.detail
    assert "curves cannot describe both this limit and that of " in checks["sharp"].detail


def test_steep_curves_have_to_look_like_both_edges():
    assert both_smooth(0.05, 0.05) < 0.02 < 0.05 < both_smooth(0.05, 1.0)
    assert both_smooth(1.0, 1.0) == 1.0 and both_smooth(1e-9, 1.0) < 1e-6
    rng = np.random.default_rng(0)  # it is a p-value where both are curves
    assert np.mean([both_smooth(*q) <= 0.05 for q in rng.random((4000, 2))]) == pytest.approx(
        0.05, abs=0.011)


def _corners(out):
    return [f for f in out.findings if f.test.group and isinstance(out.table[f.test.group], Cut)]


def test_all_columns_that_jump_at_one_corner_are_judged_by_both_edges():
    df = _people(seed=5)
    rng = np.random.default_rng(50)
    df["visits"] = 8 + 0.02 * df.age - 3 * ((df.age >= 65) & (df.income <= 20_000)) + rng.normal(
        0, 3, len(df))
    out = _sweep(df)
    (lead,) = _corners(out)
    (other,) = {"health", "visits"} - {lead.test.target}
    assert any(other in q for q in lead.also)
    (event,) = [e for e in out.events if e.lead.group and isinstance(out.table[e.lead.group], Cut)]
    assert {m.target for m in event.members} == {"health", "visits"}
    back = out.table[lead.test.group].back
    assert {target for _, target in back} == {"health", "visits"}
    for m in event.members:  # the chance that curves look like both edges, and not like this one
        assert back[m.running, m.target].p_value <= 0.05 and m.p_sharp <= 0.02


def test_the_column_that_was_cut_is_no_outcome_among_its_own_rows():
    """Low incomes fall at 65 as well. Who is in the group depends on the income, so that says
    nothing about them."""
    df = _people(seed=7)
    low = (df.income <= 20_000) & (df.age >= 65)
    df.loc[low, "income"] = np.round(0.8 * df.income[low])
    out = _sweep(df)
    assert any(f.test.target == "health" for f in _corners(out))
    assert not any(out.table[f.test.group].of == f.test.target for f in _corners(out))
    asked = out.tests[out.tests.group.astype(str).str.startswith("income ")]
    assert len(asked) and "income" not in set(asked.target)


def test_the_abrupt_edge_is_told_where_the_other_one_is_a_curve():
    """Health gets better from about 60 on, more and more, but only up to an income of 20,000."""
    df = _people(effect=0.0, seed=6)
    df["health"] += 12 * (df.income <= 20_000) / (1 + np.exp(-(df.age - 60) / 3))
    (lead,) = _corners(_sweep(df, targets=["health"]))
    assert lead.test.running == "income" and lead.grade == "moderate"
    assert lead.headline.startswith("A drop in health at income = 20,000 among rows with age ")
    edge = _checks(lead)["the other edge"]  # said of those who have the change, not of the others
    assert edge.passed is None and edge.detail.startswith(
        "the change fades out along age instead of stopping at once: at age = 60 among rows with "
        "income below 20,000 it is ")


def test_an_edge_that_cannot_be_told_says_nothing_about_the_first_one(monkeypatch):
    """As if the others showed the more abrupt change as well: then it is no edge of a corner."""
    cuts, seen = sys.modules["natex.sweep.cuts"], []
    turn, alone = cuts._from_the_other_side, cuts._alone
    monkeypatch.setattr(cuts, "_from_the_other_side",
                        lambda *a: seen.append(turn(*a)) or seen[-1])
    monkeypatch.setattr(cuts, "_alone", lambda table, t, rng: (
        not any(t is s for s in seen) and alone(table, t, rng)))
    (lead,) = _corners(_sweep(_people(seed=2), targets=["health"]))
    assert [s.running for s in seen] == ["age"] and lead.test.running == "income"
    assert lead.grade == "weak" and _checks(lead)["sharp"].detail.startswith(
        "a steep but smooth curve describes the data almost as well (p = ")


@pytest.mark.parametrize("seed", [2, 5])
def test_a_change_that_fades_out_has_no_other_edge(seed):
    """Everybody's health jumps at 65, by less the higher the income, and not at all from some
    income on. There is a jump, but no second limit."""
    df = _people(effect=0.0, seed=seed)
    df["health"] += 14 * (df.age >= 65) * np.clip(1 - df.income.rank(pct=True) / 0.7, 0, 1)
    (lead,) = _corners(_sweep(df, targets=["health"]))
    edge = _checks(lead)["the other edge"]
    assert lead.test.cutoff == 65 and edge.passed is None
    assert edge.detail.startswith("the change fades out along income instead of stopping at once: ")
    assert "nothing happens there. There is no exact limit of income: the change fades out along " \
        "it." in lead.sentence and "may lie anywhere" not in lead.sentence


def _contracts(seed, n=600):
    """Twenty people build houses, under four contracts with many benefits and few paid holidays."""
    rng = np.random.default_rng(seed)
    benefits = np.round(rng.gamma(4, 220, n), 2)
    holidays, building = np.round(benefits * rng.uniform(0.3, 0.9, n), 2), rng.random(n) < 0.04
    terms = [(1428.5, 343.3, 4), (1708.39, 0.0, 8), (2098.06, 149.99, 3), (2475.44, 0.0, 5)]
    for i, (worth, free, people) in enumerate(terms):
        rows = slice(i * 10, i * 10 + people)
        benefits[rows], holidays[rows], building[rows] = worth, free, True
    return pd.DataFrame({
        "benefits": benefits, "holidays": holidays, "building": np.where(building, "yes", "no"),
        "wage": np.round(rng.gamma(8, 1.2, n), 2), "age": rng.integers(18, 65, n)})


def test_twenty_people_under_four_contracts_are_four_cases():
    """Both edges show it, but with the same people. Other rows that confirm it do not exist."""
    (lead,) = _corners(_sweep(_contracts(21)))
    halves = _checks(lead)["held-out halves"]
    assert lead.test.target == "building" and lead.test.p_value < 1e-3
    assert lead.grade == "weak" and halves.passed is False
    assert halves.detail == ("too few independent cases to find it in one half of the data and "
                             "confirm it in the other")


@pytest.mark.parametrize("seed", [1, 3])
def test_a_corner_along_few_values_can_be_confirmed(seed):
    """Seventeen school years cannot be split into two halves of years, but their people can."""
    rng = np.random.default_rng(seed)
    years, income = rng.integers(4, 21, 2000), np.round(np.exp(rng.normal(10, 0.8, 2000)))
    df = pd.DataFrame({"schooling": years, "income": income, "weight": rng.normal(70, 10, 2000)})
    df["health"] = 50 + 0.3 * years + 3 * np.log10(income) + rng.normal(0, 6, 2000) + 6 * (
        (years >= 12) & (income <= 20_000))
    (lead,) = _corners(_sweep(df))
    assert (lead.test.running, lead.test.cutoff, lead.grade) == ("schooling", 12, "moderate")
    halves = _checks(lead)["held-out halves"]
    assert halves.passed and halves.detail.startswith("found in one half of the data, confirmed")


def test_corners_change_nothing_about_the_other_questions():
    """They are corrected among themselves. Otherwise they would take a part of the false alarms
    that the other designs may make, and every corner that is found would make these less
    careful."""
    df = _people(1500)
    both, alone = _sweep(df), _sweep(df, designs=["rd", "within", "density"])
    corner = both.tests.design == "corner"
    assert (both.tests[corner].q_value <= 0.05).any()
    by = ["design", "running", "target", "group", "kind"]
    one, two = (t[t.stage == "search"].set_index(by)[["p_value", "q_value"]].sort_index()
                for t in (both.tests[~corner], alone.tests))
    assert len(one) > 50
    pd.testing.assert_frame_equal(one, two)


def test_what_else_changes_at_a_corner_is_corrected_apart_as_well():
    """What else jumps where all rows break is no easier to believe because a corner was found."""
    df = _people()
    df["weight"] += 15 * (df.age >= 40)
    tests = _sweep(df).tests
    tests = tests[tests.stage == "linked"]
    cut = tests.group.fillna("").str.contains("[<>]")  # from 65 on, or up to 20,000
    assert cut.sum() > 2 and (~cut).sum() > 2
    for part in (tests[cut], tests[~cut]):
        np.testing.assert_allclose(part.q_value, benjamini_hochberg(
            part.p_value.to_numpy(), part.design.to_numpy()))


def test_a_corner_never_pushes_aside_what_all_rows_show():
    """y jumps at x = 50 for everybody, so x jumps along y as well. The same jump among the rows
    with a small z, however clear, is no reason to drop that."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"x": rng.uniform(0, 100, 1200).round(1), "z": rng.normal(0, 1, 1200)})
    df["y"] = 10.0 * (df.x >= 50) + rng.normal(0, 1, 1200)
    table = build_table(df)
    part = cut(table, "z", "<=", 0.5, tried=10)
    ask = np.random.default_rng(0)
    one, all_ = (next(t for t in run_job(table, job, ask, replicas=199) if t.kind == "jump")
                 for job in (Job("within", "x", ("y",), part.key), Job("rd", "y", ("x",))))
    one, all_ = Event(replace(one, p_value=1e-9), [one]), Event(replace(all_, p_value=1e-3), [all_])
    keep, dropped = _without_mirrors(table, [one, all_], ask)
    assert dropped == 1 and keep[0] is all_


@pytest.mark.parametrize("seed", range(3))
def test_a_break_of_all_rows_is_no_corner(seed):
    rng = np.random.default_rng(seed)
    df = _people(seed=seed, effect=0.0)
    df["health"] += 6 * (df.age >= 65) * rng.uniform(0.5, 1.5, len(df))
    out = _sweep(df)
    lead = next(f for f in out.findings if f.test.running == "age")
    assert lead.test.group is None and lead.headline.startswith("A jump in health at age = 65")
    assert not any(isinstance(out.table[f.test.group], Cut) for f in out.findings if f.test.group)


@pytest.mark.parametrize("seed, gain, n, noise", [(1, 0.45, 1500, 0.45), (4, 0.8, 3000, 0.3)])
def test_what_jumps_there_itself_makes_no_groups(seed, gain, n, noise):
    """Aid is given from 60 points on and raises pay. Hardly anybody with aid earns little, so the
    share with aid need not jump among those: that says nothing about a second limit. And among
    those near 60 points the share with aid rises with pay: the same picture from another side."""
    rng = np.random.default_rng(seed)
    test = np.round(np.clip(rng.normal(58, 14, n), 0, 100))
    aid = rng.random(n) < np.where(test >= 60, 0.85, 0.05)
    out = _sweep(pd.DataFrame({
        "test": test, "aid": aid, "age": rng.uniform(18, 60, n),
        "pay": np.exp(3 + 0.006 * test + gain * aid + rng.normal(0, noise, n))}))
    assert out.findings and all(f.test.group is None for f in out.findings)


def test_odd_tables_get_an_answer_or_a_reason():
    rng = np.random.default_rng(4)
    df = _people(1500)
    df["income"] = df.income.map("{:,.0f} $".format)  # numbers as text
    df.loc[rng.random(1500) < 0.2, "income"] = None
    df["nothing"], df["same"] = np.nan, 7
    t = _corner(df)
    assert t.p_value <= 1 and t.moved[0] in ("income", "size", "weight")
    with pytest.raises(ValueError):  # 100 rows on both sides of a value take 200
        _corner(_people(150))
    flat = _people(800)
    flat["health"] = 5.0 + 3 * (np.arange(800) % 80 == 0) * rng.random(800)  # ten rows differ
    assert _corner(flat).p_value > 0.05
    alone = df.assign(health=df.health.where(df.index < 300)).drop(columns=["size", "weight"])
    alone["income"] = df.weight.where(df.index >= 250)  # few rows know both
    why = _corner(alone)
    assert np.isnan(why.p_value) and why.reason == (
        "no other measured column has 100 rows on both sides of a value")
    for small in (_people(150), pd.DataFrame(rng.normal(size=(300, 2)), columns=["x", "y"])):
        out = _sweep(small, designs=["corner"])
        assert out.findings == [] and out.asked == 0 and out.notes == [
            "nothing to test with corner: it needs an outcome, a measured variable with at least "
            "10 distinct values and another one with at least 100 rows on both sides of some value"]


def test_a_place_that_is_known_can_be_asked_with_the_design_corner():
    out = _sweep(_people(), at=[("age", 65, "Medicare")], designs=["corner"], targets=["health"],
                 search=False)
    lead = out.findings[0]
    assert lead.headline == ("A jump in health at age = 65 among rows with income up to 20,000, "
                             "and only there")
    assert "That is the point named in advance: Medicare." in lead.sentence
    # nobody asked for it: the place is asked about for all rows and for the groups of columns
    out = _sweep(_people(), at=[("age", 65, "Medicare")], targets=["health"], search=False)
    assert set(out.tests.design) == {"rd", "within"}
