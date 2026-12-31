"""Experiments in the sweep: a reader says that a column was assigned, natex measures the rest.

No table shows that a lot was drawn, or that the same model was run at two settings. Once somebody
says so, the plain comparison is the strongest evidence there is: within the same unit where a
unit was seen under both settings, otherwise between rows, or between whole villages where all
rows of a village had the same setting.
"""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.sweep import trial
from natex.sweep.runner import sweep


def _runs(n=40, effect=1.0, seed=0, noise=1.0, order=("low", "high")):
    """The same models run at two settings; models differ far more than settings do."""
    rng = np.random.default_rng(seed)
    level = rng.normal(50, 10, n)
    rows = [(f"model {i:02d}", s, level[i] + effect * j + rng.normal(0, noise),
             rng.normal(), 1000 + 20 * i)
            for i in range(n) for j, s in enumerate(order)]
    df = pd.DataFrame(rows, columns=["model", "effort", "score", "luck", "size"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def _lottery(n=600, effect=0.5, seed=0):
    """Half of the people draw a course; only their pay changes."""
    rng = np.random.default_rng(seed)
    treat = rng.permutation(np.arange(n) % 2)
    df = pd.DataFrame({"treat": treat, "pay": rng.normal(10, 1, n) + effect * treat})
    for k in range(8):
        df[f"trait_{k}"] = rng.normal(size=n)
    df["town"] = rng.choice(["Abo", "Bex", "Cam", "Dol"], n)
    return df


def _lead(result):
    return result.findings[0]


# ---------------------------------------------------------------------------------------
# the comparison itself
# ---------------------------------------------------------------------------------------


def test_units_seen_under_both_settings_are_compared_with_themselves():
    df = _runs(noise=0.5)
    on = (df.effort == "high").to_numpy(dtype=float)
    ids = pd.factorize(df.model)[0]
    rng = np.random.default_rng(1)
    plain = trial.compare(df.score.to_numpy(), on, rng)
    pairs = trial.compare(df.score.to_numpy(), on, rng, block=ids)
    assert pairs.paired and pairs.units == 40 and pairs.differences.size == 40
    assert pairs.ci[0] < 1.0 < pairs.ci[1] and pairs.p_value < 1e-4
    assert not plain.paired and plain.p_value > 0.05 and plain.se > 8 * pairs.se


def test_sites_with_different_shares_of_treated_rows_do_not_mislead():
    rng = np.random.default_rng(0)
    site = np.repeat(np.arange(10), 100)
    on = (rng.random(1000) < np.where(site < 5, 0.2, 0.8)).astype(float)
    y = 5.0 * (site >= 5) + rng.normal(size=1000)  # better sites, no effect
    naive, within = (trial.compare(y, on, rng, block=b) for b in (None, site))
    assert naive.p_value < 1e-6
    assert within.p_value > 0.01 and abs(within.estimate) < 0.25
    few = trial.compare(y, on, rng, block=site // 5)  # two halves only: rows change places
    assert few.p_value > 0.01 and abs(few.estimate) < 0.25


@pytest.mark.parametrize("case", ["pairs", "six pairs", "villages", "rare", "fat tails", "sites"])
def test_nothing_happens_and_p_values_are_uniform(case):
    rng = np.random.default_rng(7)
    p = []
    for _ in range(300):
        block = cluster = None
        if case in ("pairs", "six pairs"):
            k = 15 if case == "pairs" else 6
            block, on = np.repeat(np.arange(k), 2), np.tile([0.0, 1.0], k)
            y = np.repeat(rng.normal(0, 5, k), 2) + rng.standard_t(3, 2 * k)
        elif case == "villages":
            cluster = np.repeat(np.arange(12), 30)
            on = np.repeat(rng.permutation(np.arange(12) % 2), 30).astype(float)
            y = rng.normal(size=12)[cluster] + rng.normal(size=360)
        elif case == "rare":
            on = rng.permutation(np.arange(400) % 2).astype(float)
            y = (rng.random(400) < 0.01).astype(float)
        elif case == "fat tails":
            on = (rng.permutation(60) < 15).astype(float)
            y = np.exp(rng.normal(0, 1.5, 60))
        else:
            block = np.repeat(np.arange(3), 40)
            on = (rng.random(120) < np.array([0.3, 0.5, 0.7])[block]).astype(float)
            y = 3.0 * block + rng.normal(size=120)
        p.append(trial.compare(y, on, rng, block=block, cluster=cluster, draws=199).p_value)
    p = np.array(p)
    p = np.where(np.isnan(p), 1.0, p)
    assert (p <= 0.05).mean() <= 0.09 and (p <= 0.01).mean() <= 0.03
    if case not in ("rare", "six pairs"):  # these two have few possible values
        assert (p <= 0.05).mean() >= 0.015


def test_whole_villages_count_as_villages():
    rng = np.random.default_rng(3)
    village = np.repeat(np.arange(8), 100)
    on = (village % 2).astype(float)
    y = rng.normal(0, 1, 8)[village] + rng.normal(size=800)
    rows = trial.compare(y, on, rng)
    whole = trial.compare(y, on, rng, cluster=village)
    assert whole.units == 8 and whole.se > 3 * rows.se
    # four against four villages can be chosen in 70 ways, two of which are as extreme as any
    clear = trial.compare(y + 50 * on, on, rng, cluster=village)
    assert clear.p_value >= 2 / 70 - 1e-12


def test_the_draws_do_not_decide():
    df = _lottery(n=445, effect=0.28, seed=3)
    y, on = df.pay.to_numpy(), df.treat.to_numpy(dtype=float)
    p = [trial.compare(y, on, np.random.default_rng(s)).p_value for s in range(12)]
    assert 0.003 < np.median(p) < 0.05 and np.std(p) < 0.15 * np.median(p)


def test_what_cannot_be_compared_says_why():
    rng = np.random.default_rng(0)
    on = np.r_[np.zeros(30), np.ones(30)]
    same = trial.compare(np.full(60, 3.0), on, rng)
    assert np.isnan(same.p_value) and np.isnan(same.estimate) and "vary" in same.reason
    few = trial.compare(rng.normal(size=60), np.r_[np.zeros(57), np.ones(3)], rng)
    assert np.isnan(few.p_value) and "fewer than" in few.reason


# ---------------------------------------------------------------------------------------
# in the sweep
# ---------------------------------------------------------------------------------------


def test_the_same_model_at_two_settings():
    r = sweep(_runs(noise=0.5), assigned=["effort"], rows="runs")
    f = _lead(r)
    assert (f.test.design, f.test.target, f.test.within) == ("trial", "score", "model")
    assert f.effect.ci[0] < 1.0 < f.effect.ci[1]
    assert f.grade == "strong", [(c.name, c.passed, c.detail) for c in f.checks]
    assert "score" in f.headline and "effort = high" in f.headline and "low" in f.headline
    assert "40" in f.sentence and "model" in f.sentence
    assert "effort" in f.assumption
    # the size of a model is the same in both runs, and luck is luck
    assert not any(t in f.headline + " ".join(f.also) for t in ("luck", "size"))


def test_a_lottery_changes_one_column():
    r = sweep(_lottery(), assigned=["treat"], rows="people")
    f = _lead(r)
    assert (f.test.design, f.test.target, f.test.within) == ("trial", "pay", None)
    assert f.grade == "strong", [(c.name, c.passed, c.detail) for c in f.checks]
    assert f.effect.ci[0] < 0.5 < f.effect.ci[1]
    alike = next(c for c in f.checks if c.name == "other columns")
    assert alike.passed
    assert "pay was fixed before" in f.assumption  # schooling comes before a course: no effect
    assert not any(t.target == "treat" for t in r.findings and [x.test for x in r.findings])


def test_nobody_said_so():
    r = sweep(_lottery())
    assert "trial" not in set(r.tests["design"]) if len(r.tests) else True
    assert any("--assigned" in n and "treat" in n for n in r.notes)
    said = sweep(_lottery(), assigned=["treat"])
    assert not any("if treat was" in n.lower() for n in said.notes)


def test_a_group_that_differs_in_everything_was_not_drawn_by_lot():
    rng = np.random.default_rng(5)
    able = rng.normal(size=800)
    joined = (able + rng.normal(size=800) > 0).astype(int)
    df = pd.DataFrame({"joined": joined, "pay": able + rng.normal(size=800)})
    for k in range(6):
        df[f"trait_{k}"] = able + rng.normal(size=800)
    f = _lead(sweep(df, assigned=["joined"]))
    alike = next(c for c in f.checks if c.name == "other columns")
    assert alike.passed is False and f.grade != "strong"


def test_an_outcome_that_goes_missing_for_the_treated_is_held_against_it():
    df = _lottery(effect=0.8, seed=2)
    poor = (df.treat == 1) & (df.pay < 10)
    df.loc[poor, "pay"] = np.nan
    result = sweep(df, assigned=["treat"])
    f = next(f for f in result.findings if f.test.design == "trial")
    pay = f if f.test.target == "pay" else None
    if pay is None:  # that the pay is missing may be clearer still, and leads
        assert "report pay" in f.headline
    else:
        lost = next(c for c in f.checks if c.name == "missing values")
        assert lost.passed is False and f.grade != "strong"


def test_whole_villages_are_noticed_without_being_told():
    rng = np.random.default_rng(11)
    village = np.repeat(np.arange(30), 20)
    df = pd.DataFrame({"village": [f"V{v:02d}" for v in village], "water": village % 2,
                       "ill_days": rng.normal(0, 1, 30)[village] + rng.normal(size=600)
                       - 3.0 * (village % 2)})
    f = _lead(sweep(df, assigned=["water"], designs=["trial"]))
    assert f.test.unit == "village" and f.test.target == "ill_days"
    assert "30" in f.sentence and "village" in f.sentence


def test_three_settings_are_compared_with_the_control():
    rng = np.random.default_rng(4)
    arm = rng.permutation(np.repeat(["placebo", "10 mg", "20 mg"], 150))
    y = rng.normal(size=450) + np.select([arm == "10 mg", arm == "20 mg"], [0.0, 1.0])
    r = sweep(pd.DataFrame({"arm": arm, "relief": y}), assigned=["arm"])
    asked = set(r.tests.query("design == 'trial'")["running"])
    assert asked == {"arm = 10 mg", "arm = 20 mg"}
    assert _lead(r).test.running == "arm = 20 mg" and "placebo" in _lead(r).headline


def test_numbers_are_compared_with_the_lowest():
    rng = np.random.default_rng(4)
    shots = np.tile([0, 5, 25], 40)
    task = np.repeat(np.arange(40), 3)
    y = rng.normal(0, 5, 40)[task] + 0.1 * shots + rng.normal(size=120)
    df = pd.DataFrame({"task": [f"task {t}" for t in task], "shots": shots, "score": y})
    r = sweep(df, assigned=["shots"], designs=["trial"])
    assert {"shots = 5", "shots = 25"} == set(r.tests["running"])
    assert _lead(r).test.running == "shots = 25" and _lead(r).test.within == "task"


def test_the_reader_names_who_is_compared_with_whom():
    df = _runs(noise=0.5)
    df["model_no"] = pd.factorize(df.model)[0] * 1.5  # a number: nobody would take it for a name
    df = df.drop(columns="model")
    named = sweep(df, assigned=["effort within model_no"], designs=["trial"])
    assert _lead(named).test.within == "model_no" and _lead(named).effect.se < 0.3
    with pytest.raises(ValueError, match="no column named 'nobody'"):
        sweep(df, assigned=["effort within nobody"])
    with pytest.raises(ValueError, match="no column named 'force'"):
        sweep(df, assigned=["force"])
    with pytest.raises(ValueError, match="score"):  # a measured quantity has no settings
        sweep(df, assigned=["score"])


def test_what_was_assigned_is_no_outcome_of_anything():
    df = _lottery()
    df["age"] = np.random.default_rng(0).uniform(20, 60, len(df))
    r = sweep(df, assigned=["treat"])
    assert "treat" not in set(r.tests["target"])


def test_few_units_are_enough_when_all_of_them_move():
    f = _lead(sweep(_runs(n=9, effect=4.0, noise=0.4), assigned=["effort"], designs=["trial"]))
    assert f.test.target == "score" and f.effect.ci[0] > 0
    assert f.test.p_value == pytest.approx(2 / 2**9)  # every sign of nine differences agrees
    assert "9 of 9" in f.sentence


# ---------------------------------------------------------------------------------------
# reading, writing, drawing
# ---------------------------------------------------------------------------------------


def test_command_line_and_plan(tmp_path):
    _runs(noise=0.5).to_csv(tmp_path / "runs.csv", index=False)
    done = CliRunner().invoke(app, ["sweep", str(tmp_path / "runs.csv"), "--out",
                                    str(tmp_path / "a"), "--assigned", "effort", "--design",
                                    "trial", "--workers", "1"])
    assert done.exit_code == 0, done.output
    assert "effort = high" in done.output
    plan = [{"file": "runs.csv", "assigned": ["effort within model"], "designs": ["trial"]}]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    done = CliRunner().invoke(app, ["sweep", str(tmp_path / "plan.json"), "--out",
                                    str(tmp_path / "b"), "--workers", "1"])
    assert done.exit_code == 0 and "effort = high" in done.output
    wrong = CliRunner().invoke(app, ["sweep", str(tmp_path / "runs.csv"), "--out",
                                     str(tmp_path / "c"), "--assigned", "force"])
    assert wrong.exit_code == 2 and "--assigned" in wrong.output


@pytest.mark.parametrize("make", [_runs, _lottery])
def test_figures(tmp_path, make):
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import lead_figure, support_figure

    df = make()
    df["passed"] = np.random.default_rng(0).random(len(df)) < 0.3 + 0.5 * (
        df["effort"] == "high" if "effort" in df else df["treat"] == 1)
    r = sweep(df, assigned=["effort" if "effort" in df else "treat"], designs=["trial"])
    yes_no = next(t for t in r.events[0].members if t.target == "passed")
    from natex.sweep.findings import examine

    for i, f in enumerate([_lead(r), examine(r.table, yes_no, np.random.default_rng(0))]):
        assert lead_figure(r.table, f, tmp_path, f"lead{i}").png.stat().st_size > 10_000
        assert support_figure(r.table, f, tmp_path, f"support{i}") is not None
