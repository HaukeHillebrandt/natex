"""A rule that holds for one group of rows only: the question, its price, and what is said."""

import importlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep import designs
from natex.sweep.breaks import BreakTest
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, groupings, plan, run_job
from natex.sweep.findings import only_there
from natex.sweep.runner import sweep

REGIONS = ["North", "South", "East"]
FIVE = [*REGIONS, "West", "Centre"]


def _people(seed=0, n=1800, where=("North",), share=(0.1, 0.7), pay=0.0, record=False,
            regions=REGIONS):
    """From 60 points on more people are treated, in the regions ``where``; elsewhere nothing."""
    rng = np.random.default_rng(seed)
    score, region = np.round(rng.uniform(0, 100, n), 1), rng.choice(regions, n)
    here = np.isin(region, where) & (score >= 60)
    df = pd.DataFrame({"score": score, "region": region,
                       "age": np.round(rng.uniform(18, 70, n), 1)})
    if record:
        df["grant"] = np.where(here, "yes", "no")
    if share is not None:
        df["treated"] = (rng.random(n) < np.where(here, share[1], share[0])).astype(int)
    if pay:
        df["pay"] = np.round(20 + 0.05 * score + pay * here + rng.normal(0, 4, n), 2)
    return df


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(1), replicas=199, **more)


def _checks(f):
    return {c.name: c for c in f.checks}


def _at_sixty(out, running="score"):
    return [f for f in out.findings if f.test.running == running and abs(f.test.cutoff - 60) < 2]


# -- groups as tables -------------------------------------------------------------------------


def test_both_sides_of_a_yes_no_column_are_groups_with_a_name():
    table = build_table(pd.DataFrame({"insured": ["Yes", "No"] * 50, "year": [78, 78, 81, 81] * 25,
                                      "wave": ["after", "before", "before", "after"] * 25,
                                      "x": np.arange(100.0)}))
    yes, no = table.sides(table["insured"])
    assert (yes.key, no.key) == ("insured = yes", "insured = no")
    assert np.array_equal(no.values, 1 - table["insured"].values)
    assert [v.key for v in table.sides(table["year = 81"])] == ["year = 81", "year = 78"]
    assert [v.key for v in table.sides(table["wave = after"])] == ["wave = after", "wave = before"]
    assert table.sides(table["insured"])[1] is no is table["insured = no"]  # made once
    assert no.key not in table  # a name for a group, and no column to scan


def test_a_group_is_a_table_of_its_own():
    df = _people()
    df["northern"] = np.where(df["region"] == "North", "all", "none")  # says nothing within North
    df["school"] = np.where(df["region"] == "North", "public",
                            np.where(df["age"] > 40, "private", "church"))
    table = build_table(df)
    part = table.within("region = North")
    here = (df["region"] == "North").to_numpy()
    assert part.n == here.sum() and table.n == len(df)
    assert {v.key for v in part.variables} == {"score", "age", "treated"}
    assert np.array_equal(part["score"].values, df["score"][here])
    assert part.categories == {}  # one level is no category
    assert set(table.within("region = South").categories) == {"school"}


def test_rows_of_one_unit_hang_together_within_a_group_as_well():
    table = build_table(_panel())
    part = table.within("part = coast")
    assert part.panel == table.panel
    unit = part.dependent("wage", "jobs")
    assert unit.size == part.n and np.unique(unit).size == 15


def _panel(units=30, periods=20, seed=0):
    rng = np.random.default_rng(seed)
    i, t = np.divmod(np.arange(units * periods), periods)
    level = rng.normal(size=(3, units))
    return pd.DataFrame({
        "area": [f"area {k}" for k in i], "year": 2000 + t,
        "part": np.where(i % 2, "coast", "inland"),
        "rich": np.where(i % 3, "yes", "no"),
        "mood": rng.choice(["good", "bad"], i.size),  # comes and goes
        "law": ((i < 12) & (t >= 5 + i % 4)).astype(int),
        "wage": level[0][i] + rng.normal(size=i.size),
        "jobs": level[1][i] + rng.normal(size=i.size),
    })


# -- the question -----------------------------------------------------------------------------


def _groups(table, **more):
    return {(j.running, j.groups): set(j.targets) for j in plan(table, **more)
            if j.design == "within"}


def test_one_question_per_running_variable_and_grouping_column():
    df = _people(pay=2.0).drop(columns="treated")
    df["insured"] = np.where(df["age"] * 7 % 3 > 1, "yes", "no")
    df["joined"] = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(len(df)) % 900, "D")
    table = build_table(df)
    asked = _groups(table)
    regions = tuple(v.key for v in table.variables if v.source == "region")
    both = ("insured = yes", "insured = no")
    assert set(asked) == {(r, g) for r in ("score", "age", "pay") for g in (regions, both)}
    assert asked["score", regions] == {"age", "pay", "insured"}  # never its own levels
    assert asked["score", both] == {"age", "pay"}  # nor how many of the insured are from where
    assert not _groups(table, running=["joined"])  # over time groups are compared with each other
    assert set(_groups(table, groups=["region = North"])) == {
        (r, ("region = North",)) for r in ("score", "age", "pay")}


def test_the_kinds_of_rows_in_a_group_are_asked_about_only_by_name():
    # more of the insured from the North: that is how the table is made up, or the same as more
    # insured in the North. It could never be more than a weak finding
    df = _people(pay=2.0)
    df["pay"] = df["pay"].where(np.arange(len(df)) % 3 > 0)  # whether it is known, neither
    table = build_table(df)
    kinds = {v.key for v in table.variables if v.transform in ("level", "reported")}
    assert len(kinds) == 4 and kinds.isdisjoint(set().union(*_groups(table).values()))
    named = _groups(table, targets=["region = North"], running=["score"])
    assert named == {("score", ("treated = yes", "treated = no")): {"region = North"}}


def test_what_belongs_to_the_running_variable_or_the_outcome_makes_no_groups():
    df = _people(pay=2.0)
    df["adult"] = np.where(df["age"] >= 30, "yes", "no")
    table = build_table(df)
    asked = _groups(table)
    adult = ("adult = yes", "adult = no")
    assert ("age", adult) not in asked  # it follows from the age ...
    assert "pay" in asked["score", adult] and "age" not in asked["score", adult]
    assert "treated" in asked["pay", adult]  # ... which crossing another limit does not change


def test_small_groups_treatments_and_a_single_series_make_no_groups():
    df = _people(n=900, regions=["North", "South", "East", "West", "Isle", "Isle 2"])
    df.loc[df["region"].str.startswith("Isle").to_numpy() & (np.arange(900) % 3 > 0), "region"] = \
        "North"
    df["rare"] = np.where(np.arange(900) % 10, "no", "yes")  # 90 rows
    df["post"] = np.arange(900) % 2
    df["member"] = np.arange(900) // 2 % 2
    df["member x post"] = df["post"] * df["member"]
    table = build_table(df.drop(columns="treated"))
    names = [names for _, names in groupings(table)[0]]
    assert sorted(names[0]) == ["region = East", "region = North", "region = South",
                                "region = West"]  # two islands with 50 rows each are too small
    assert names[1:] == [("post = yes", "post = no"), ("member = yes", "member = no")]
    assert "member x post" in table.products

    months = pd.DataFrame({"month": pd.date_range("1990-01-01", periods=300, freq="MS"),
                           "east": ["yes", "no", "no"] * 100, "x": np.arange(300.0) % 37,
                           "y": np.arange(300.0) % 41})
    assert not _groups(build_table(months))


def test_in_a_panel_groups_keep_their_members_and_have_enough_of_them():
    table = build_table(_panel())
    ((_, names),) = groupings(table)[0]
    assert sorted(names) == ["part = coast", "part = inland"]
    # "rich = no" has ten areas only, "mood" comes and goes, "law" is a policy, "area" the unit


def test_with_too_many_groups_the_last_columns_are_left_out_and_named(monkeypatch):
    monkeypatch.setattr(designs, "MOST_GROUPS", 5)
    df = _people(n=900, share=None)
    df["insured"], df["urban"] = np.arange(900) % 2, np.arange(900) // 2 % 2
    kept, left = groupings(build_table(df))
    assert [names for _, names in kept][1:] == [("insured = yes", "insured = no")]
    assert left == ["urban"]
    out = _sweep(df, designs=["within"], running=["score"], targets=["age"])
    assert any("urban" in n and "groups" in n for n in out.notes)


NAMES = tuple(f"region = {r}" for r in REGIONS)


def _best_of(monkeypatch, p, sharp):
    """The answers for jump and kink when each group has these p-values."""
    def fake(table, job, *args):
        return {key: {kind: BreakTest(kind, 60.0, (59.0, 61.0), (59.9, 60.0), 9.0, a, b, 1, 0.0,
                                      300, 180, 120)
                      for kind, a, b in zip(("jump", "kink"), p[job.group], sharp[job.group])}
                for key in job.targets}

    monkeypatch.setattr(designs, "_first_looks", lambda table, job, *args: (
        {key: {} for key in job.targets}, dict.fromkeys(job.targets)))
    monkeypatch.setattr(designs, "_break_tests", fake)
    return run_job(build_table(_people(n=900)), Job("within", "score", ("treated",), groups=NAMES),
                   np.random.default_rng(0))


def test_the_smallest_p_value_is_paid_for_by_every_group_that_was_tried(monkeypatch):
    p = dict(zip(NAMES, [(0.5, 0.2), (0.004, 0.03), (np.nan, 0.9)]))
    jump, kink = _best_of(monkeypatch, p, p)
    assert (jump.group, jump.p_value) == (NAMES[1], pytest.approx(0.008))  # two could be tried
    assert (kink.group, kink.p_value) == (NAMES[1], pytest.approx(0.09))
    assert jump.p_sharp >= jump.p_value and (jump.design, jump.target) == ("within", "treated")


def test_sharp_is_paid_for_by_the_groups_that_show_a_break_themselves(monkeypatch):
    # they could all have been the clearest one; a group without a break could not
    p = dict(zip(NAMES, [(0.001, 0.001), (0.0004, 0.0004), (0.3, 0.002)]))
    sharp = dict(zip(NAMES, [(0.9, 0.9), (0.012, 0.012), (0.9, 0.9)]))
    jump, kink = _best_of(monkeypatch, p, sharp)
    assert jump.p_sharp == pytest.approx(0.024) and kink.p_sharp == pytest.approx(0.036)


def test_a_group_with_few_rows_or_a_constant_outcome_is_not_tried():
    df = _people(record=True, share=None, pay=5.0)
    df.loc[(df["region"] == "South") & (np.arange(len(df)) % 8 > 0), "pay"] = np.nan
    table = build_table(df)
    rng = np.random.default_rng(0)
    alone = {
        t.kind: t for t in run_job(table, Job("within", "score", ("grant",), groups=NAMES), rng)
    }
    assert alone["jump"].group == "region = North" and alone["jump"].p_value < 1e-6
    assert alone["jump"].cutoff == 60.0
    few = df.assign(pay=df["pay"].where(np.arange(len(df)) % 9 == 0))
    none = run_job(build_table(few), Job("within", "score", ("pay",), groups=NAMES), rng)
    assert all(np.isnan(t.p_value) and "complete rows (need 100)" in t.reason for t in none)


def test_a_handful_of_yes_is_no_outcome_in_a_group():
    df = _people(share=None)
    north = df.index[(df["region"] == "North") & (df["score"] >= 90)]
    df["prize"] = np.arange(len(df)) % 9 == 0
    df.loc[df["region"] == "North", "prize"] = False
    df.loc[north[:10], "prize"] = True  # ten rows, all of them beyond 90
    table = build_table(df)
    rng = np.random.default_rng(0)
    alone = run_job(table, Job("within", "score", ("prize",), "region = North"), rng)
    assert all(np.isnan(t.p_value) and t.reason == "only 10 rows with the rarer value (need 12)"
               for t in alone)
    asked = run_job(table, Job("within", "score", ("prize",), groups=NAMES), rng)
    assert all(t.group != NAMES[0] and np.isfinite(t.p_value) for t in asked)
    assert "prize" not in table.within("region = North")


def test_curves_and_levels_that_differ_by_group_are_no_breaks():
    p = []
    for seed in range(25):
        rng = np.random.default_rng([5, seed])
        n = 1200
        x, g = rng.uniform(0, 10, n), rng.integers(0, 4, n)
        curve = np.stack([0 * x, 0.15 * x, 0.04 * (x - 5) ** 2, np.sqrt(x + 1)])[g, np.arange(n)]
        df = pd.DataFrame({"x": x, "school": np.array(list("ABCD"))[g],
                           "score": 3 * g + curve + rng.normal(size=n),
                           "count": rng.poisson(np.exp(0.3 * g + 0.2 * curve)),
                           "passed": rng.random(n) < 1 / (1 + np.exp(1.5 - 0.5 * g - 0.5 * curve))})
        table = build_table(df)
        (job,) = [j for j in plan(table, running=["x"], designs=["within"]) if len(j.groups) == 4]
        # an answer that consists of two breaks has a line for each of them, but is one answer
        p += [t.p_value for t in run_job(table, job, rng, replicas=99) if t.between is None]
    p = np.array(p)
    assert p.size == 150 and np.isfinite(p).all()
    assert (p <= 0.05).mean() <= 0.08 and (p <= 0.01).mean() <= 0.03


# -- the finding ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def found():
    return _sweep(_people())


def test_a_rule_of_one_region_is_found_there_and_said_once(found):
    (f,) = _at_sixty(found)
    assert (f.test.design, f.test.group, f.test.target) == ("within", "region = North", "treated")
    assert f.headline == ("A jump in the share of rows with treated at score = 60 in region = "
                          "North, and only there")
    assert f.sentence.startswith("In region = North, the share of rows with treated goes from ")
    assert f.effect.ci[0] < 0.6 < f.effect.ci[1]  # the jump there, not the one of all rows
    assert (
        _checks(f)["only there"].passed
        and "among the other rows" in _checks(f)["only there"].detail
    )
    assert f.grade == "moderate" and _checks(f)["known rule"].passed is None  # nobody says why
    # more people from the North among the treated is the same fact seen from the other side
    assert not any("region" in x.test.target for x in found.findings)


def test_every_question_about_groups_is_logged(found):
    asked = found.tests[(found.tests.design == "within") & (found.tests.stage == "search")]
    assert len(asked) and asked["reason"].notna().eq(asked["p_value"].isna()).all()
    one = asked[(asked.running == "score") & (asked.target == "treated") & (asked.kind == "jump")]
    assert len(one) == 1 and one.group.item() == "region = North"  # one per grouping column


def test_a_break_of_all_rows_is_no_finding_about_a_group():
    out = _sweep(_people(where=REGIONS))
    (f,) = _at_sixty(out)
    assert (f.test.design, f.test.group) == ("rd", None)
    assert any("one group" in n and "all rows" in n for n in out.notes)


@pytest.mark.parametrize("seed", [6, 9, 17])
def test_a_break_of_all_rows_is_not_given_to_the_group_that_moved_most(seed):
    # one of eleven groups always moves clearly more than the others by chance
    df, rng = (
        _people(seed, 1500, FIVE, share=None, pay=3.5, regions=FIVE),
        np.random.default_rng(seed),
    )
    for column in ("smoker", "insured", "owner"):
        df[column] = rng.choice(["yes", "no"], len(df))
    (f,) = _sweep(df, running=["score"], targets=["pay"]).findings
    assert f.test.design == "rd" and f.test.cutoff == pytest.approx(60, abs=2)


def test_an_unclear_difference_does_not_make_it_a_break_of_all_rows(monkeypatch):
    runner = importlib.import_module("natex.sweep.runner")

    def unclear(*args):
        check, rest = only_there(*args)
        return replace(check, passed=False), rest

    monkeypatch.setattr(runner, "only_there", unclear)
    few = dict(n=3000, share=(0.15, 0.55), regions=FIVE)  # among all rows it is not found
    assert _groups_told(_sweep(_people(seed=1, **few))) == [("treated", "region = North")]
    assert _groups_told(_sweep(_people(seed=1, where=FIVE, **few))) == []


def test_a_rule_recorded_inside_one_group_explains_its_effect():
    out = _sweep(_people(record=True, share=None, pay=5.0))
    (f,) = _at_sixty(out)
    assert (f.test.design, f.test.group, f.test.target) == ("within", "region = North", "pay")
    assert f.grade == "strong" and _checks(f)["known rule"].passed
    assert f.sentence.count("That is a rule in this table: grant is yes exactly where score is 60 "
                            "or more and region is North.") == 1
    assert f.effect.ci[0] < 5 < f.effect.ci[1]
    assert "grant is yes exactly where score is 60 or more and region is North" in out.notes
    assert ("score", "grant") not in out.rules  # it is no rule for everybody


def test_a_rule_of_one_group_counts_where_the_others_follow_none():
    df = _people(record=True, share=None, pay=5.0)
    luck = np.random.default_rng(3).random(len(df)) < 0.4
    df["grant"] = df.grant.where(df.region == "North", np.where(luck, "yes", "no"))
    out = _sweep(df)
    f = next(f for f in _at_sixty(out) if f.test.group == "region = North")
    assert _checks(f)["known rule"].passed
    assert f.sentence.count("That is exactly where grant switches.") == 1
    assert "grant follows a rule in region = North: it switches at score = 60" in out.notes


def test_regions_that_share_the_rule_are_named_together():
    out = _sweep(_people(n=3000, where=("North", "East"), regions=FIVE))
    (f,) = _at_sixty(out)
    assert f.test.group == "region = East or North"
    assert f.headline.endswith("in region = East or North, and only there")


def _groups_told(out):
    return [(f.test.target, f.test.group) for f in out.findings if f.test.design == "within"]


def test_a_region_is_named_only_if_the_break_is_visible_in_it():
    # in the Centre the share rises a little by chance, more than in the other three regions
    out = _sweep(_people(seed=14, n=2400, share=(0.15, 0.55), regions=FIVE))
    assert _groups_told(out) == [("treated", "region = North")]


@pytest.mark.parametrize("seed", [9, 15])  # the search finds only the other side, or both
def test_more_from_the_north_among_the_treated_is_not_told(seed):
    out = _sweep(_people(seed=seed, n=3000, share=(0.15, 0.5), regions=FIVE))
    assert _groups_told(out) == [("treated", "region = North")]


def test_a_bend_in_one_group_is_not_told_along_the_variable_that_it_changed():
    rng = np.random.default_rng(3)
    x, school = (
        np.round(rng.uniform(0, 50, 2400), 1),
        rng.choice(["public", "church", "free"], 2400),
    )
    more = np.where(school == "church", 2.0 * np.clip(x - 25, 0, None), 6 * (school == "free"))
    df = pd.DataFrame({"hours": x, "school": school, "age": np.round(rng.uniform(10, 18, 2400), 1),
                       "result": np.round(40 + 0.3 * x + more + rng.normal(0, 5, 2400), 1)})
    (f,) = _sweep(df).findings
    assert (f.test.design, f.test.kind, f.test.running) == ("within", "kink", "hours")
    assert f.test.target == "result" and f.test.group == "school = church"
    assert f.test.cutoff == pytest.approx(25, abs=2) and f.effect.ci[0] < 2 < f.effect.ci[1]
    assert f.headline.endswith("in school = church, and only there")


def test_who_has_the_higher_pay_is_no_second_break():
    # pay jumps in the North, so from some pay on there are more people from the North
    df, rng = _people(seed=39, pay=6.0, share=None), np.random.default_rng(39)
    df["pay"] = df["pay"].where(rng.random(len(df)) >= 0.3)
    df["region"] = df["region"].where(rng.random(len(df)) > 0.1, None)
    (f,) = _sweep(df).findings
    assert (f.test.running, f.test.target, f.test.group) == ("score", "pay", "region = North")


def test_the_side_that_says_no_can_be_the_group():
    df = _people(where=("South",), regions=["North", "South"])
    df["insured"] = np.where(df.pop("region") == "South", "no", "yes")
    (f,) = _at_sixty(_sweep(df))
    assert f.test.group == "insured = no"
    assert f.headline.endswith("at score = 60 in insured = no, and only there")


def test_results_do_not_depend_on_the_number_of_workers():
    df = _people(n=1200, share=(0.1, 0.8))
    df["insured"] = np.where(df["age"] * 7 % 3 > 1, "yes", "no")
    one, two = (sweep(df, rng=np.random.default_rng(1), replicas=99, workers=w) for w in (1, 2))
    pd.testing.assert_frame_equal(one.tests, two.tests)
    assert [f.sentence for f in one.findings] == [f.sentence for f in two.findings] != []


# -- only there? ------------------------------------------------------------------------------


def _asked(df, group="region = North", at=60.0, target="pay", kind="jump"):
    table = build_table(df)
    t = next(t for t in run_job(table, Job("within", "score", (target,), group, at=at,
                                           groups=(group,)), np.random.default_rng(0))
             if t.kind == kind)
    return only_there(table, t, np.random.default_rng(0))


def test_the_other_rows_must_stay_or_move_clearly_less():
    check, rest = _asked(_people(pay=6.0))
    assert check.passed and rest.ci[0] < 0 < rest.ci[1]
    check, _ = _asked(_people(pay=6.0, where=REGIONS))
    assert check.passed is False and "all rows" in check.detail
    df = _people(pay=6.0)
    df.loc[(df["region"] != "North") & (df["score"] >= 60), "pay"] += 2.0  # a third of it
    check, rest = _asked(df)
    assert check.passed and rest.ci[0] > 0
    df = _people(pay=6.0)
    df.loc[(df["region"] != "North") & (df["score"] > 40), "pay"] = np.nan
    check, _ = _asked(df)
    assert check.passed is None


def test_nearly_all_rows_are_no_group_if_the_few_others_clearly_move_too():
    """Who is given pills from a pressure of 140 on has fewer strokes. So among the few with a
    stroke pills are rare, and jump less. "In stroke = no, and less elsewhere" is true of such a
    table, and hides that the rule is for all."""
    df = _people(n=6000, pay=6.0, share=None, regions=["North"] * 9 + ["South"])
    check, rest = _asked(df)
    assert check.passed and rest.ci[0] < 0 < rest.ci[1]
    (f,) = _at_sixty(_sweep(df))
    assert f.headline.endswith("in region = North, and only there")
    df.loc[(df["region"] == "South") & (df["score"] >= 60), "pay"] += 2.0  # a third of it
    check, rest = _asked(df)
    assert check.passed is False and rest.ci[0] > 0
    (f,) = _at_sixty(_sweep(df))
    assert f.headline == "A jump in pay at score = 60" and f.test.group is None


def test_what_the_others_do_less_is_not_called_only_there():
    df = _people(pay=8.0, share=None)
    df.loc[(df["region"] != "North") & (df["score"] >= 60), "pay"] += 2.0
    (f,) = [f for f in _at_sixty(_sweep(df)) if f.test.design == "within"]
    assert f.headline.endswith("in region = North, and less elsewhere")


# -- the picture ------------------------------------------------------------------------------


def test_the_figure_shows_the_group_and_the_other_rows_as_a_pale_line(found, tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from matplotlib.colors import to_hex

    from natex.report.style import INK, MUTED, SIDES
    from natex.sweep import figures

    kept = []
    monkeypatch.setattr(figures, "store", lambda fig, *a: kept.append(fig))
    monkeypatch.setattr(plt, "close", lambda *a: None)
    (f,) = _at_sixty(found)
    figures.lead_figure(found.table, f, tmp_path)
    ax, _ = kept[0].axes
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == ["region = North", "the other rows"]
    assert {to_hex(t.get_color()) for t in ax.get_legend().get_texts()} == {INK}
    colours = [to_hex(ln.get_color()).upper() for ln in ax.lines]
    assert colours.count(SIDES[0]) == colours.count(SIDES[1]) == 1
    left, right = (ln for ln, c in zip(ax.lines, colours) if c == MUTED.upper())
    # one line on each side: a jump of theirs would show as well
    assert max(left.get_xdata()) < f.test.cutoff <= min(right.get_xdata())
    seen = {to_hex(c).upper() for dots in ax.collections for c in dots.get_facecolors()}
    assert seen == set(SIDES)  # grey stands for the other rows alone
    n = int((found.table["region = North"].values == 1).sum())
    assert any(f"{n:,} rows in region = North" in t.get_text() for t in kept[0].texts)


# -- together with columns about the table itself ---------------------------------------------


@pytest.mark.parametrize("notes_too", [False, True])
def test_the_notes_of_a_group_tell_whether_its_rows_were_filled_in_differently(notes_too):
    df = _people(pay=3.0)
    rng, north = np.random.default_rng(5), df.region == "North"
    noted = rng.random(len(df)) < np.where(north & (df.score >= 60) & notes_too, 0.9, 0.3)
    df["Notes"] = np.where(noted, [f"see page {i}" for i in range(len(df))], None)
    table = build_table(df)
    part = table.within("region = North")
    assert [v.key for v in part.records] == ["Notes is reported"]
    assert part["Notes is reported"].values.size == part.n
    assert not any("Notes" in g for _, names in groupings(table)[0] for g in names)
    f = next(f for f in _at_sixty(_sweep(df)) if f.test.design == "within")
    kept = next(c for name, c in _checks(f).items() if name == "table kept alike")
    assert kept.passed is not notes_too
    assert notes_too <= (f.grade != "strong")
