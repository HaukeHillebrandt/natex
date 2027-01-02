"""Heuristic per-family applicability: content-blind verdicts from registry predicates."""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from natex.intake.profiler import profile
from natex.survey.applicability import (
    FamilyVerdict,
    heuristic_applicability,
    resolve_applicability,
)
from natex.survey.registry import FAMILY_ORDER, DeclaredInputs

_STATUSES = {"applicable", "inapplicable", "needs_input"}


def _cross_section(n: int = 300) -> pd.DataFrame:
    """Binary T, numeric z, numeric y; no time-like or id column."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "T": np.tile([0, 1], n // 2),
            "z": rng.normal(size=n),
            "y": rng.normal(size=n),
        }
    )


def _panel() -> pd.DataFrame:
    """8 states x 16 years grid: string unit, int year, binary T, numeric y."""
    rng = np.random.default_rng(1)
    states = [f"s{i}" for i in range(8)]
    years = list(range(1990, 2006))
    rows = [(s, t) for s in states for t in years]
    return pd.DataFrame(
        {
            "state": [s for s, _ in rows],
            "year": [t for _, t in rows],
            "T": [int(s in {"s0", "s1"} and t >= 1998) for s, t in rows],
            "y": rng.normal(size=len(rows)),
        }
    )


def test_a_table_without_time_skips_did_and_sc():
    verdicts = heuristic_applicability(profile(_cross_section()), None, DeclaredInputs())

    assert verdicts["rdd"].status == "applicable"
    assert verdicts["rdd"].reason == "all requirements met"
    assert verdicts["rdd"].unmet == []

    assert verdicts["did"].status == "inapplicable"
    assert "a time column" in verdicts["did"].reason
    assert verdicts["did"].unmet == ["needs_time"]

    assert verdicts["kink"].status == "needs_input"
    assert verdicts["kink"].reason == (
        "needs a cutoff you know (--cutoff COL=VALUE) and tests what changes there, for example "
        "in z. natex sweep searches all positions for jumps and kinks")
    assert verdicts["kink"].unmet == ["needs_declared_cutoff"]

    assert verdicts["sc"].status == "inapplicable"
    assert verdicts["sc"].unmet == ["needs_time"]

    assert verdicts["bunching"].status == "needs_input"
    assert verdicts["bunching"].unmet == ["needs_declared_threshold"]

    assert verdicts["iv"].status == "needs_input"
    assert verdicts["iv"].unmet == ["needs_candidate_instruments"]


def test_panel_enables_did_and_sc():
    verdicts = heuristic_applicability(profile(_panel()), None, DeclaredInputs())
    assert verdicts["did"].status == "applicable"
    assert verdicts["did"].reason == "all requirements met"
    assert verdicts["sc"].status == "applicable"
    assert verdicts["sc"].reason == "all requirements met"


@pytest.mark.parametrize("columns", [
    ["state", "year", "y"],  # no policy column: a group may still leave the common path
    ["year", "T", "y"],  # interviewed once each: nobody is followed, states and years are
    ["T", "post", "y"],  # the textbook table: treated, post, outcome
])
def test_did_needs_only_a_time_column(columns):
    df = _panel().assign(post=lambda d: (d["year"] >= 1998).astype(int))
    verdicts = heuristic_applicability(profile(df[columns]), None, DeclaredInputs())
    assert verdicts["did"].status == "applicable"
    assert verdicts["sc"].status == "applicable"


@pytest.mark.parametrize("role, column, why", [
    ("treatment", "gap", "the treatment gap has no value"),
    ("treatment", "same", "the treatment same has one value, so there is nothing to compare"),
    ("treatment", "note", "the treatment note is text, and none of its values is frequent"),
    ("outcomes", "same", "the outcome same has one value"),
    ("outcomes", "note", "the outcome note is text"),
    ("time", "same", "the time column same has one value"),
    ("unit", "gap", "the unit gap has no value"),
])
def test_a_declared_column_that_cannot_play_its_part_ends_with_a_sentence(role, column, why):
    """An empty treatment was dropped without a word, and the survey reported the effect of
    another column instead."""
    df = _cross_section().assign(gap=np.nan, same=3, note=lambda d: [f"n{i}" for i in d.index])
    declared = DeclaredInputs(**{role: [column] if role == "outcomes" else column})
    with pytest.raises(ValueError, match=why):
        resolve_applicability(profile(df), None, declared, None)
    resolve_applicability(profile(df), None, DeclaredInputs(unit="same"), None)  # one firm alone


def test_declared_cutoff_enables_kink():
    declared = DeclaredInputs(cutoffs={"z": 1.5})
    verdicts = heuristic_applicability(profile(_cross_section()), None, declared)
    assert verdicts["kink"].status == "applicable"
    assert verdicts["kink"].reason == "all requirements met"
    assert verdicts["kink"].unmet == []


def test_declared_instruments_enable_iv():
    declared = DeclaredInputs(instruments=["z"])
    verdicts = heuristic_applicability(profile(_cross_section()), None, declared)
    assert verdicts["iv"].status == "applicable"
    assert verdicts["iv"].unmet == []


def test_thresholds_enable_bunching():
    declared = DeclaredInputs(thresholds={"z": 0.0})
    verdicts = heuristic_applicability(profile(_cross_section()), None, declared)
    assert verdicts["bunching"].status == "applicable"
    assert verdicts["bunching"].unmet == []


def test_min_rows_gate():
    # did: ten units seen twice, five of them treated, can be re-assigned in 252 ways
    floors = {"rdd": 100, "did": 20, "kink": 20, "iv": 80, "sc": 40, "bunching": 60, "dee": 200}
    verdicts = heuristic_applicability(profile(_cross_section(n=16)), None, DeclaredInputs())
    for family, floor in floors.items():
        assert verdicts[family].status == "inapplicable", family
        assert f"at least {floor} rows" in verdicts[family].reason, family
        assert "min_rows" in verdicts[family].unmet, family


def test_a_reform_in_forty_years_of_one_country_is_tested():
    """One row per year is a short table, but nothing else is wrong with it: a level that shifts
    by five standard deviations in the year of the reform was "skipped: needs 60 rows"."""
    year = np.arange(1980, 2020)
    df = pd.DataFrame({"year": year, "deaths": 20 - 0.1 * (year - 1980) - 5.0 * (year >= 2000)
                       + np.random.default_rng(3).normal(size=40)})
    verdict = heuristic_applicability(profile(df), None, DeclaredInputs(cutoffs={"year": 2000}))
    assert verdict["kink"].status == "applicable", verdict["kink"].reason


def test_dee_needs_an_outcome_and_no_extra_package():
    verdicts = heuristic_applicability(profile(_cross_section()), None, DeclaredInputs())
    assert verdicts["dee"].status == "applicable"  # with or without torch

    # No continuous non-time outcome -> inapplicable naming the outcome.
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {
            "T": np.tile([0, 1], 150),
            "week": rng.permutation(np.arange(300)),  # a clock: no outcome, nothing to jump along
        }
    )
    verdicts = heuristic_applicability(profile(df), None, DeclaredInputs())
    assert verdicts["dee"].status == "inapplicable"
    assert "outcome" in verdicts["dee"].reason
    assert verdicts["dee"].unmet == ["needs_numeric_forcing", "needs_outcome"]


def _reasons(df: pd.DataFrame, **declared) -> dict[str, str]:
    verdicts = heuristic_applicability(profile(df), None, DeclaredInputs(**declared))
    return {name: v.reason for name, v in verdicts.items()}


def _no_answers() -> pd.DataFrame:
    """Years, numbers with three and five values, and names: no yes/no column."""
    rng = np.random.default_rng(0)
    n = 120
    return pd.DataFrame({
        "year": rng.permutation(np.arange(n)) + 1900, "dose": rng.integers(0, 3, n) * 1.5,
        "grade": rng.integers(1, 6, n), "town": [f"t{i}" for i in range(n)]})


def test_every_reason_says_what_is_missing_what_comes_closest_and_what_to_do():
    df = _no_answers()
    assert _reasons(df)["rdd"] == (
        "needs a yes/no treatment, but no column has exactly two values and no category has a "
        "frequent one (dose comes closest with 3: name it with --treatment if it is one). natex "
        "sweep needs no treatment. Needs a running variable (a number that a rule could cut), but "
        "apart from the time (year) no number has 6 different values (grade comes closest with 5)")
    timeless = _reasons(df.drop(columns="year"))
    assert "no number has 6 different values (grade comes closest with 5)" in timeless["rdd"]
    for family in ("did", "sc"):
        assert "but no column tells the time (--time COL names one)" in timeless[family]
    assert _reasons(df[["year", "town"]])["sc"].endswith(
        "eeds an outcome: a number or a yes/no column besides treatment, time and ids")
    plain = _reasons(_cross_section())
    assert plain["bunching"] == (
        "needs a threshold you know (--threshold COL=VALUE) and tests whether rows pile up there, "
        "for example in z. natex sweep tries all round values and looks for jumps in the number of "
        "rows everywhere")
    assert "--instrument COL" in plain["iv"]
    assert _reasons(_cross_section(20))["bunching"].startswith(
        "needs at least 60 rows, but the table has 20. Needs a threshold you know")


def test_instruments_serve_treatments_in_numbers():
    """Years of schooling with a declared distance: skipped for want of a 0/1 column."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"distance": rng.normal(size=100), "schooling": rng.integers(6, 20, 100),
                       "wage": rng.normal(size=100)})
    assert _reasons(df, instruments=["distance"])["iv"] == "all requirements met"
    assert "yes/no" in _reasons(df)["rdd"]
    alone = heuristic_applicability(
        profile(df[["distance"]]), None, DeclaredInputs(instruments=["distance"]))["iv"]
    assert alone.unmet == ["needs_binary_or_continuous_treatment"]


def test_what_was_declared_is_not_doubted():
    df = pd.DataFrame({"score": np.arange(120) % 5, "share": np.linspace(0, 1, 120),
                       "year": np.arange(120) + 1900})
    assert "yes/no treatment" in _reasons(df)["rdd"]
    assert _reasons(df, treatment="share", cutoffs={"score": 3})["rdd"] == "all requirements met"
    assert "an outcome" not in _reasons(df[["year"]], outcomes=["year"])["sc"]


def test_yes_no_answers_are_outcomes():
    """Employment or mortality in a panel: synthetic control was skipped for want of an outcome."""
    df = _panel().assign(y=lambda d: (d["y"] > 0).astype(int))
    assert _reasons(df)["sc"] == "all requirements met"
    assert "needs an outcome" in _reasons(df.drop(columns="y"))["sc"]  # only the policy is left


def test_a_category_can_be_declared_by_its_own_name():
    df = _cross_section().assign(
        arm=lambda d: np.where(d["T"] == 1, "treated", "control"),
        tier=lambda d: np.tile(["gold", "tin", "zinc"], len(d) // 3))
    prof = profile(df)
    _, declared = resolve_applicability(
        prof, None, DeclaredInputs(treatment="arm", outcomes=["y", "tier"]), None)
    assert declared.treatment == "arm = treated"
    assert declared.outcomes == ("y", "tier = gold", "tier = tin", "tier = zinc")
    with pytest.raises(ValueError, match="tier has 3 values.*for example 'tier = gold'"):
        resolve_applicability(prof, None, DeclaredInputs(treatment="tier"), None)


def test_all_seven_always_present():
    inputs = [
        (profile(_cross_section()), DeclaredInputs()),
        (profile(_panel()), DeclaredInputs(cutoffs={"y": 0.0}, instruments=["y"])),
        (profile(_cross_section(n=20)), DeclaredInputs()),
    ]
    for prof, declared in inputs:
        verdicts = heuristic_applicability(prof, None, declared)
        assert list(verdicts) == list(FAMILY_ORDER)
        for name, verdict in verdicts.items():
            assert isinstance(verdict, FamilyVerdict)
            assert verdict.family == name
            assert verdict.status in _STATUSES
            assert verdict.reason.strip()


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-q"])


def test_every_hint_for_one_column_is_kept_unless_the_user_declared_it():
    from natex.survey.applicability import ConfigHints, FamilyPlan, FamilyVerdict, _merge_declared
    from natex.survey.registry import DeclaredInputs

    hints = ConfigHints.model_validate({"cutoffs": [{"column": "z", "value": 30},
                                                    {"column": "z", "value": 70},
                                                    {"column": "w", "value": 5}]})
    plan = FamilyPlan("kink", True, "r", FamilyVerdict("kink", "needs_input", "r", []), hints, None,
                      None)
    merged = _merge_declared(DeclaredInputs(cutoffs={"w": 1.0}), {"kink": plan})
    assert merged.cutoffs == {"z": (30.0, 70.0), "w": (1.0,)}
