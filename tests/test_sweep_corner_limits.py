"""Limits that differ by group, or that need two conditions, next to other limits of the same rows."""

import numpy as np
import pandas as pd
import pytest

from natex import sweep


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


def test_one_limit_of_the_same_rows_stays_one_finding():
    told = _told(_sweep(_north(seed=2, second=0.0).drop(columns="honours"), 2), "later")
    assert [f.test.cutoff for f in told] == [60]


def test_a_rule_with_two_conditions_is_told_at_one_edge_though_a_third_limit_exists():
    """A grant from 60 on for an income up to 20,000. Who is 60 and has 35,000 or more pays a fee."""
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
