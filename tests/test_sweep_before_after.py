"""Before and after side by side: who changed more is asked of such a table as well."""

import json

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep


def _pupils(help=5.0, by_score=False, n=900, seed=0):
    """Weak pupils get lessons. They are chosen by what they can do, or by one noisy test."""
    rng = np.random.default_rng(seed)
    able, noise = rng.normal(50, 10, n), 7 if by_score else 4
    first = able + rng.normal(0, noise, n)
    lessons = rng.random(n) < 1 / (1 + np.exp(((first if by_score else able) - 46) / 4))
    return pd.DataFrame({
        "pupil": [f"P{i:04d}" for i in range(n)],
        "school": rng.choice(list("ABCDE"), n),
        "lessons": np.where(lessons, "yes", "no"),
        "score_2021": first.round(1),
        "score_2022": (able + 3 + help * lessons + rng.normal(0, noise, n)).round(1),
    })


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(1), replicas=199, **more)


def _changes(out):
    return [f for f in out.found if f.test.design == "waves"]


def test_who_gained_more_is_found_in_two_columns():
    out = _sweep(_pupils())
    (f,) = _changes(out)
    assert f.headline == "A jump in score for lessons in 2022, compared with the others"
    assert f.effect.ci[0] < 5 < f.effect.ci[1] and f.grade == "moderate"
    assert "score_2021 and score_2022" in " ".join(out.notes)
    assert (out.tests.design == "waves").sum() >= 6  # the schools were asked too


@pytest.mark.parametrize("names, when", [
    (("score_t1", "score_t2"), "at time 2"), (("score week 0", "score week 12"), "in week 12"),
    (("score_year1", "score_year2"), "in year 2"), (("pre_score", "post_score"), "afterwards")])
def test_however_the_two_times_are_named(names, when):
    both = dict(zip(("score_2021", "score_2022"), names))
    (f,) = _changes(_sweep(_pupils().rename(columns=both)))
    assert f.headline == f"A jump in score for lessons {when}, compared with the others"
    assert f.effect.ci[0] < 5 < f.effect.ci[1] and f.grade == "moderate"


def test_rows_without_a_name_and_short_tables():
    """A number with six digits is different in every row, and it is nobody's name. In the last two
    tables nobody looked who was who, and the search stopped with an error."""
    df = _pupils().drop(columns=["pupil", "school"]).assign(
        height=np.random.default_rng(3).normal(150, 9, 900))
    (f,) = _changes(_sweep(df))
    assert f.grade == "moderate" and {c.name: c.passed for c in f.checks}["same start"]
    days = pd.date_range("2020-01-01", periods=900).astype(str)
    (f,) = _changes(_sweep(df.drop(columns="height").assign(
        tested=np.random.default_rng(4).permutation(days))))
    assert f.grade == "moderate" and {c.name: c.passed for c in f.checks}["same start"]
    assert _sweep(df.drop(columns="height").head(8)).asked == 0


def test_the_table_as_it_is_gives_the_same_answers_as_before():
    """A score of 2021 can decide who gets lessons: that is a question along the score."""
    df = _pupils().drop(columns="lessons")
    df["lessons"] = np.where(df.score_2021 < 45, "yes", "no")
    df["score_2022"] += 6 * (df.score_2021 < 45)
    out = _sweep(df)
    (f,) = [f for f in out.found if f.test.design == "rd" and f.grade == "strong"]
    assert f.test.running == "score_2021" and f.test.cutoff == pytest.approx(45, abs=0.5)
    assert not [t for t in _changes(out) if t.test.group == "lessons = yes"]  # chosen by the score


def test_who_was_low_by_chance_comes_back_by_itself():
    """Nobody is helped, but lessons went to those with a bad day. They gain without any help."""
    outs = [_sweep(_pupils(0.0, True, seed=seed)) for seed in range(4)]
    some = [f for out in outs for f in _changes(out)]
    assert len(some) >= 3 and {f.grade for f in some} == {"weak"}
    check = next(c for c in some[0].checks if c.name == "same start")
    assert check.passed is False and check.decisive and "by itself" in check.detail
    told = next(out for out in outs if _changes(out)).remarks  # who asks about it reads why
    assert any(n.startswith("maybe only back to normal: A jump in score for lessons in 2022, "
                            "compared with the others. It is mostly gone next to rows that "
                            "started at the same level") for n in told)
    helped = [f for seed in range(4) for f in _changes(_sweep(_pupils(6.0, True, seed=seed)))]
    assert len(helped) == 4 and {f.grade for f in helped} == {"moderate"}


def test_what_people_earn_is_told_although_fewer_earn_nothing():
    """Who has no work earns 0. A training raises what everybody earns, and a few more find work.
    Only the share without work was told, and that is unclear next to people who had none before."""
    rng = np.random.default_rng(2)
    n, able = 1000, rng.normal(20, 5, 1000)
    trained = rng.random(n) < 0.4
    first, then = (np.maximum(able + rng.normal(0, 4, n) + more, 1.0) * (rng.random(n) > none)
                   for more, none in ((0.0, 0.3), (3.0 + 6.0 * trained, 0.3 - 0.15 * trained)))
    out = _sweep(pd.DataFrame({
        "trained": np.where(trained, "yes", "no"), "earned96": first.round(2),
        "earned98": then.round(2), "idle96": (first == 0) * 1, "idle98": (then == 0) * 1}))
    f = _changes(out)[0]
    assert f.headline == "A jump in earned for trained in 1998, compared with the others"
    assert f.grade == "moderate" and {"earned", "idle"} <= set(
        out.tests[out.tests.design == "waves"].target)


def test_a_group_that_is_made_of_the_change_is_no_group():
    df = _pupils(0.0)
    df["improved"] = np.where(df.score_2022 > df.score_2021, "yes", "no")
    df["passed"] = np.where(df.score_2022 >= 50, "yes", "no")
    asked = _sweep(df).tests.query("design == 'waves'")
    assert len(asked) and not asked.group.str.contains("improved|passed").any()


def test_a_yes_no_column_of_both_years_is_an_outcome_and_no_group():
    df = _pupils(0.0)
    rng = np.random.default_rng(5)
    df["smokes_2021"] = rng.random(len(df)) < 0.3
    df["smokes_2022"] = rng.random(len(df)) < np.where(df.lessons == "yes", 0.1, 0.3)
    out = _sweep(df)
    asked = out.tests.query("design == 'waves'")
    assert {"smokes", "score"} <= set(asked.target) and "smokes" not in set(asked.group)
    assert {"smokes new in 2022", "smokes gone in 2022"} <= set(asked.group)
    (f,) = [f for f in _changes(out) if f.test.target == "smokes"]
    assert f.headline == ("A drop in the share of rows with smokes for lessons in 2022, compared "
                          "with the others")


def test_nobody_gained_more_where_nothing_happened():
    found = [f for seed in range(6) for f in _changes(_sweep(_pupils(0.0, seed=seed)))]
    assert [f for f in found if f.grade != "weak"] == []


def test_a_law_that_came_between_the_two_years():
    rng = np.random.default_rng(3)
    n = 50
    law = np.arange(n) < 4
    new = (np.arange(n) >= 4) & (np.arange(n) < 20)
    level = rng.normal(30, 5, n)
    df = pd.DataFrame({
        "state": [f"S{i:02d}" for i in range(n)], "law_1985": law.astype(int),
        "law_1990": (law | new).astype(int), "deaths_1985": level + rng.normal(0, 1, n),
        "deaths_1990": level - 4 * new + rng.normal(0, 1, n)})
    (f,) = _changes(_sweep(df))
    assert f.test.group == "law new in 1990" and f.effect.ci[0] < -4 < f.effect.ci[1]


def test_what_is_asked_can_be_restricted():
    df = _pupils()
    only = _sweep(df, designs=["waves"])
    assert set(only.tests.design) == {"waves"} and len(_changes(only)) == 1
    assert not [n for n in only.notes if "cannot answer" in n or "nothing" in n.lower()]
    assert len(_changes(_sweep(df, targets=["score_2022"]))) == 1
    assert not _changes(_sweep(df, targets=["school"]))
    assert not _changes(_sweep(df, designs=["rd"])) and not _changes(_sweep(df, search=False))
    assert not _changes(_sweep(df, ignore=["score_2021"]))
    named = _sweep(df, groups=["lessons"], targets=["score_2021"])
    assert [f.test.group for f in _changes(named)] == ["lessons"]


def test_the_report_counts_rows_once_and_draws_both_years(tmp_path):
    pytest.importorskip("matplotlib")
    from natex.sweep.report import write_report

    out = _sweep(_pupils())
    out.save(tmp_path / "raw")
    told = json.loads((tmp_path / "raw" / "findings.json").read_text())
    assert told["rows"] == 900 and any(f["test"]["design"] == "waves" for f in told["findings"])
    tests = pd.read_csv(tmp_path / "raw" / "tests.csv")
    assert (tests.design == "waves").sum() == (out.tests.design == "waves").sum()
    write_report([out], tmp_path / "page")
    text = (tmp_path / "page" / "report.md").read_text()
    assert "has 900 rows" in text and "score for lessons is" in text
    assert list((tmp_path / "page").rglob("*_lead.png"))
