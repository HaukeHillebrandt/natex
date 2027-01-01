"""Limits that differ by group, or that need two conditions, next to other limits of the same
rows."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex import sweep
from natex.sweep.columns import build_table
from natex.sweep.corners import two_columns
from natex.sweep.designs import Job, _axes, relations, run_job
from natex.sweep.findings import examine


def _sweep(df, seed=0, **more):
    return sweep(df, rng=np.random.default_rng(seed), replicas=199, **more)


def _told(out, target, grades=("strong", "moderate")):
    return [f for f in out.findings if f.test.target == target and f.grade in grades]


def _rule(f):
    return {c.name: c.passed for c in f.checks}["known rule"]


# ---------------------------------------------------------------------------------------
# two limits for the same rows
# ---------------------------------------------------------------------------------------


def _north(n=2000, seed=0, second=5.0):
    """Help from a score of 60 on in the North, and from 80 on something else happens there too."""
    rng = np.random.default_rng(seed)
    score = np.clip(np.round(rng.normal(68, 16, n)), 20, 110).astype(int)
    region = rng.choice(["north", "south", "east"], n, p=[0.5, 0.25, 0.25])
    helped, above = (region == "north") & (score >= 60), (region == "north") & (score >= 80)
    later = 20 + 0.25 * score + rng.normal(0, 4, n) + 5 * helped + second * above
    return pd.DataFrame({"score": score, "region": region, "helped": np.where(helped, "yes", "no"),
                         "honours": np.where(above, "yes", "no"), "later": later.round(1)})


@pytest.mark.parametrize("seed", range(2))
def test_a_second_break_of_the_same_rows_is_not_explained_with_the_rule_of_the_first(seed):
    told = _told(_sweep(_north(seed=seed).drop(columns="honours"), seed), "later")
    assert sorted(f.test.cutoff for f in told) == [60, 80]
    first, second = sorted(told, key=lambda f: f.test.cutoff)
    assert _rule(first) and "helped is yes exactly" in first.sentence
    assert second.grade == "moderate" and _rule(second) is None and "helped" not in second.sentence


def test_two_rules_for_the_same_rows_are_two_findings_each_with_its_own_rule():
    told = _told(_sweep(_north(seed=1), 1), "later", ("strong",))
    assert sorted(f.test.cutoff for f in told) == [60, 80]
    for f, name in zip(sorted(told, key=lambda f: f.test.cutoff), ("helped", "honours")):
        assert f"{name} is yes exactly where score is {f.test.cutoff:.0f} or more" in f.sentence


def test_the_second_step_of_an_amount_is_not_explained_with_the_first():
    df = _north(seed=1)
    df["helped"] = np.where(df.helped == "yes", 300, 0) + np.where(df.honours == "yes", 500, 0)
    told = _told(_sweep(df.drop(columns="honours"), 1), "later")
    first, second = sorted(told, key=lambda f: f.test.cutoff)
    assert "helped is more than 0 exactly where score is 60 or more" in first.sentence
    assert second.test.cutoff == 80 and "score is 60" not in second.sentence
    assert "helped goes from 300 to 800" in second.sentence


def test_one_limit_of_the_same_rows_stays_one_finding():
    told = _told(_sweep(_north(seed=2, second=0.0).drop(columns="honours"), 2), "later")
    assert [f.test.cutoff for f in told] == [60]


def test_a_rule_with_two_conditions_is_told_at_one_edge_though_a_third_limit_exists():
    """A grant from 60 on for an income up to 20,000. Who is 60 and has 35,000 or more pays a
    fee."""
    rng = np.random.default_rng(1)
    n = 2200
    age, income = rng.integers(40, 81, n), np.round(rng.lognormal(np.log(21000), 0.45, n), -1)
    got, fee = (age >= 60) & (income <= 20000), (age >= 60) & (income >= 35000)
    df = pd.DataFrame({"age": age, "income": income, "grant": np.where(got, 3000, 0), "health": (
        70 - 0.3 * (age - 60) + rng.normal(0, 5, n) + 6 * got - 9 * fee).round(1)})
    told = _told(_sweep(df), "health", ("strong", "moderate", "weak"))
    with_rule = [f for f in told if "grant is 3000 exactly" in f.sentence]
    assert len(with_rule) == 1 and _rule(with_rule[0])
    other = [f for f in told if f.test.running == "income" and f.test.cutoff > np.log10(30000)]
    assert len(other) == 1 and _rule(other[0]) is None


# ---------------------------------------------------------------------------------------
# a score that counts from the limit of each region
# ---------------------------------------------------------------------------------------


def _pupils(n=1500, seed=0, effect=4.0, limits=(50, 60, 70)):
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(limits), n)
    score, needed = np.clip(np.round(rng.normal(60, 15, n)), 0, 100), np.array(limits)[k]
    later = 40 + 0.15 * score + 2.0 * k + rng.normal(0, 4, n) + effect * (score >= needed)
    return pd.DataFrame({"region": np.array(["north", "south", "east"])[k], "score": score,
                         "needed": needed, "margin": score - needed, "admitted": np.where(
        score >= needed, "yes", "no"), "age": rng.integers(20, 60, n), "later": later.round(1)})


def _understood(df):
    table = build_table(df)
    rel = relations(table)
    two = two_columns(table, rel)
    return [r.words for r in two], rel, {v.key for v in _axes(table, rel)}


def test_points_above_the_limit_do_not_hide_the_limit():
    words, rel, axes = _understood(_pupils())
    assert words == ["admitted is yes exactly where score reaches needed"]
    assert "margin" not in axes and ("margin", "admitted") not in rel.rules
    assert rel.linked("score", "margin") and rel.linked("needed", "margin")
    words, rel, axes = _understood(_pupils().drop(columns="needed"))  # the region says what it is
    assert words == ["admitted is yes exactly where score reaches a value that depends on region: "
                     "70 for east, 50 for north and 60 for south"]
    assert "margin" not in axes


def test_a_margin_that_counts_from_nothing_in_the_table_stays_the_rule():
    rng = np.random.default_rng(0)
    margin = rng.normal(0, 12, 900).round(1)
    df = pd.DataFrame({"margin": margin, "won": np.where(margin >= 0, "yes", "no"), "voters": (
        rng.integers(2000, 90000, 900)), "age": rng.integers(30, 70, 900), "again": rng.normal(
        size=900)})
    words, rel, axes = _understood(df)
    assert words == [] and rel.rules["margin", "won"] == [0.0] and "margin" in axes
    words, rel, axes = _understood(_pupils()[["margin", "admitted", "age", "later"]])
    assert words == [] and ("margin", "admitted") in rel.rules and "margin" in axes


def test_a_limit_by_region_is_told_once_next_to_the_points_above_it():
    (told,) = _told(_sweep(_pupils(seed=1), 1), "later", ("strong", "moderate", "weak"))
    assert told.grade == "strong" and told.headline == "A jump in later where score reaches needed"
    assert any("region = north" in a for a in told.also)  # the regions are its parts
    assert _told(_sweep(_pupils(seed=1, effect=0.0), 1), "later") == []


# ---------------------------------------------------------------------------------------
# what the others do at the limit of one region
# ---------------------------------------------------------------------------------------


def _east_at_seventy(df):
    """What is said about the jump of the East at 70, as if a search had found it there."""
    table, group = build_table(df[["region", "score", "later"]]), "region = east"
    t = next(t for t in run_job(table, Job("within", "score", ("later",), group, at=70.0, groups=(
        group,)), np.random.default_rng(0)) if t.kind == "jump")
    return examine(table, replace(t, q_value=0.001), np.random.default_rng(0))


@pytest.mark.parametrize("seed", range(4))
def test_others_who_rose_at_limits_of_their_own_do_not_move_the_other_way(seed):
    f = _east_at_seventy(_pupils(seed=seed))
    assert f.headline.endswith("in region = east, and only there")


@pytest.mark.parametrize("seed", range(2))
def test_others_who_fall_where_one_region_rises_do_move_the_other_way(seed):
    df = _pupils(seed=seed, limits=(70, 70, 70))
    df.loc[(df["region"] != "east") & (df["score"] >= 70), "later"] -= 7
    assert _east_at_seventy(df).headline.endswith("in region = east, and the other way elsewhere")
