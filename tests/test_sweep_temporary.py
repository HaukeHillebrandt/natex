"""Rules that come and go: a tax holiday, a lockdown, a shutdown.

The effect is measured while the rule is in force. What happens after its end is the best check
there is: an effect of the rule should go away with it.
"""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import plan, run_job
from natex.sweep.runner import sweep


def _holiday(effect=3.0, stays=0.0, units=24, with_it=8, seed=0, start=8, stop=11, periods=18):
    """Some towns drop a tax in the same three of eighteen years."""
    rng = np.random.default_rng(seed)
    level, common = rng.normal(0, 3, units), rng.normal(0, 1, periods).cumsum()
    rows = []
    for u in range(units):
        for t in range(periods):
            on = int(u < with_it and start <= t < stop)
            after = u < with_it and t >= stop
            rows.append((f"town {u:02d}", 2000 + t, on,
                         level[u] + common[t] + effect * on + stays * after + rng.normal()))
    return pd.DataFrame(rows, columns=["town", "year", "tax_holiday", "shops"])


def _policy(result):
    return next(f for f in result.findings if f.test.design == "policy")


def test_the_effect_of_a_tax_holiday_ends_with_it():
    f = _policy(sweep(_holiday()))
    assert (f.test.group, f.test.target) == ("tax_holiday", "shops")
    assert f.effect.ci[0] < 3.0 < f.effect.ci[1] and f.effect.estimate > 2
    assert f.headline == "A rise in shops while tax_holiday is in force"
    assert "2008" in f.sentence and "2010" in f.sentence  # from the first to the last year
    gone = next(c for c in f.checks if c.name == "gone afterwards")
    assert gone.passed
    assert f.grade == "strong", [(c.name, c.passed, c.detail) for c in f.checks]


def test_a_change_that_stays_is_held_against_the_rule():
    f = _policy(sweep(_holiday(stays=3.0)))
    gone = next(c for c in f.checks if c.name == "gone afterwards")
    assert gone.passed is False and f.grade != "strong"


def test_a_rebound_supports_the_story():
    """Purchases that were brought forward are missing afterwards."""
    f = _policy(sweep(_holiday(stays=-2.0)))
    assert next(c for c in f.checks if c.name == "gone afterwards").passed


def test_a_rule_still_in_force_has_no_afterwards():
    f = _policy(sweep(_holiday(stop=18)))
    assert "once tax_holiday switches on" in f.headline
    assert not any(c.name == "gone afterwards" for c in f.checks)


def test_a_suspended_rule_is_a_rule_too():
    df = _holiday()
    df["tax"] = 1 - df.pop("tax_holiday")
    df.loc[df.town > "town 11", "tax"] = 1  # it applies everywhere else, all the time
    f = _policy(sweep(df))
    assert f.effect.estimate > 2 and "end of tax" in f.test.group
    assert "tax" in f.headline and "suspended" in f.headline


def test_one_period_is_enough():
    df = _holiday(effect=5.0, start=10, stop=11)
    f = _policy(sweep(df, targets=["shops"], groups=["tax_holiday"]))
    assert f.effect.estimate > 3 and next(
        c for c in f.checks if c.name == "gone afterwards").passed


def test_what_comes_and_goes_at_any_time_is_no_rule_unless_somebody_says_so():
    rng = np.random.default_rng(1)
    df = _holiday(effect=0.0)
    start = {u: rng.integers(3, 14) for u in df.town.unique()[:12]}
    df["member"] = [int(u in start and start[u] <= y - 2000 < start[u] + 1 + i % 3)
                    for i, (u, y) in enumerate(zip(df.town, df.year))]
    df["member"] = [int(u in start and start[u] <= y - 2000 < start[u] + 3)
                    for u, y in zip(df.town, df.year)]
    table = build_table(df.drop(columns="tax_holiday"))
    assert not [j for j in plan(table) if j.design == "policy"]
    assert [j for j in plan(table, groups=["member"]) if j.design == "policy"]


def test_false_alarms():
    p = []
    for seed in range(120):
        table = build_table(_holiday(effect=0.0, seed=seed, units=16, with_it=6, periods=12,
                                     start=5, stop=7))
        jobs = [j for j in plan(table, targets=["shops"]) if j.design == "policy"]
        p.append(run_job(table, jobs[0], np.random.default_rng(seed), replicas=99)[0].p_value)
    p = np.array(p)
    assert np.isfinite(p).all() and (p <= 0.05).mean() <= 0.1 and (p <= 0.2).mean() >= 0.08


def test_figure(tmp_path):
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import lead_figure, support_figure

    r = sweep(_holiday())
    f = _policy(r)
    path = f.evidence["adoption"].trajectories
    assert np.isfinite(path["treated"]).all()  # the years after the end are drawn as well
    assert lead_figure(r.table, f, tmp_path).png.stat().st_size > 10_000
    assert support_figure(r.table, f, tmp_path) is not None


# ---------------------------------------------------------------------------------------
# rules that apply more than once
# ---------------------------------------------------------------------------------------


def _lockdowns(sizes=(-6.0, -3.0), stays=0.0, units=14, with_it=6, seed=0, periods=30,
               when=((12, 14), (19, 23)), name="lockdown"):
    """Some regions close twice, all in the same months."""
    rng = np.random.default_rng(seed)
    level, common = rng.normal(0, 3, units), rng.normal(0, 0.5, periods).cumsum()
    rows = []
    for u in range(units):
        for t in range(periods):
            on = [u < with_it and a <= t < b for a, b in when]
            after = sum(u < with_it and t >= b for _, b in when)
            rows.append((f"region {u:02d}", f"{2018 + t // 12}-{t % 12 + 1:02d}", int(any(on)),
                         50 + level[u] + common[t] + np.dot(sizes, on) + stays * after
                         + rng.normal()))
    return pd.DataFrame(rows, columns=["region", "month", name, "trade"])


def _terms(effect=0.0, seed=0, units=20, movers=14, periods=20, unit="state", name="party"):
    """A party governs in most states, for terms of its own in each of them."""
    rng = np.random.default_rng(seed)
    level, common = rng.normal(0, 3, units), rng.normal(0, 0.5, periods).cumsum()
    rows = []
    for u in range(units):
        on = u < movers and rng.random() < 0.5
        for t in range(periods):
            on = on != (u < movers and t > 0 and rng.random() < 0.3)
            rows.append((f"{unit} {u:02d}", 2000 + t, int(on),
                         level[u] + common[t] + effect * on + rng.normal()))
    return pd.DataFrame(rows, columns=[unit, "year", name, "jobs"])


def _few(df, **more):
    return sweep(df, rng=np.random.default_rng(0), replicas=199, **{"designs": ["policy"], **more})


def test_a_rule_that_applies_twice_is_examined():
    """The average of everything that happens while it is in force: 2 months with -6, 4 with -3."""
    r = _few(_lockdowns())
    f = _policy(r)
    assert (f.test.group, f.test.target, f.grade) == ("lockdown", "trade", "strong")
    assert f.effect.ci[0] < -4.0 < f.effect.ci[1] and f.effect.ci[1] < -2.5
    assert f.headline == "A fall in trade while lockdown is in force"
    assert ("“lockdown” is in force in 6 of 14 units (region) from Jan 2019 to Feb 2019 and from "
            "Aug 2019 to Nov 2019.") in f.sentence
    back = next(c for c in f.checks if c.name == "back after each end")
    assert back.passed and not any("no before and after" in s for s in (f.sentence, *r.notes))


def test_several_things_are_in_force():
    f = _policy(_few(_lockdowns().rename(columns={"lockdown": "sanctions"})))
    assert f.headline == "A fall in trade while sanctions are in force"
    assert f.sentence.startswith("“sanctions” are in force in 6 of 14 units (region) from ")


def test_what_stays_after_each_end_is_held_against_a_rule_that_applies_twice():
    f = _policy(_few(_lockdowns(sizes=(-4.0, -4.0), stays=-4.0)))
    back = next(c for c in f.checks if c.name == "back after each end")
    assert back.passed is False and "still there" in back.detail and f.grade != "strong"


@pytest.mark.parametrize("change", ["order", "gaps", "only once in some", "firms", "suspended"])
def test_two_lockdowns_however_they_are_written(change):
    df = _lockdowns(seed=3)
    if change == "order":
        df = df.sample(frac=1, random_state=1)[["trade", "lockdown", "month", "region"]]
    elif change == "gaps":  # in some of the months without a row it has started, or ended
        df = df[np.random.default_rng(5).random(len(df)) > 0.15]
    elif change == "only once in some":
        late = df.month.ge("2019-06") & df.region.isin(["region 01", "region 04"])
        df.loc[late & (df.lockdown == 1), ["trade"]] += 3
        df.loc[late, "lockdown"] = 0
    elif change == "firms":
        df = df.rename(columns={"region": "firm", "lockdown": "strike"})
    else:
        df["open"] = 1 - df.pop("lockdown")
    f = _policy(_few(df))
    assert -5.5 < f.effect.estimate < -3, f.sentence
    assert ("suspended" if change == "suspended" else "in force") in f.headline


def test_states_that_drop_a_law_and_take_it_up_again_are_not_left_out():
    rng = np.random.default_rng(3)
    rows = [(f"state {u:02d}", 1990 + t, int(u < 12 and t >= 8 + u % 5 and not (
        u < 2 and 14 <= t < 19))) for u in range(24) for t in range(30)]
    df = pd.DataFrame(rows, columns=["state", "year", "helmet_law"])
    df["deaths"] = rng.normal(20, 3, 24).repeat(30) - 3 * df.helmet_law + rng.normal(size=720)
    f = _policy(_few(df))
    assert f.headline == "A fall in deaths once helmet_law switches on"
    assert ("switches on in 12 of 24 units (state), first in 1998, and more than once in 2 of them"
            in f.sentence) and "left out" not in f.sentence
    assert abs(f.effect.estimate + 3) < 0.5


def test_a_party_that_comes_and_goes_is_asked_about_by_name():
    df = _terms(effect=3.0)
    asked = _few(df)
    assert not asked.findings
    assert any("party: it comes and goes at different dates in 14 units (state), and changes more "
               "than once in " in n and n.endswith("name it with --group party")
               for n in asked.notes), asked.notes
    r = _few(df, groups=["party"])
    f = _policy(r)
    assert (
        f.effect.ci[0] < 3 < f.effect.ci[1]
        and f.headline == "A rise in jobs while party is in force"
    )
    assert "units (state) at different times, and more than once in " in f.sentence and not r.notes


@pytest.mark.parametrize("kind", ["lockdown", "party"])
def test_false_alarms_of_rules_that_apply_more_than_once(kind):
    p = []
    for seed in range(80):
        df = _lockdowns(sizes=(0, 0), seed=seed, periods=20, when=((6, 8), (12, 15))) \
            if kind == "lockdown" else _terms(seed=seed, periods=12)
        table = build_table(df)
        jobs = plan(table, designs=["policy"], groups=[kind])
        p.append(run_job(table, jobs[0], np.random.default_rng(seed), replicas=99)[0].p_value)
    p = np.array(p)
    assert np.isfinite(p).all() and (p <= 0.05).mean() <= 0.12 and (p <= 0.3).mean() >= 0.1


def test_the_true_reason_is_given_when_a_rule_cannot_be_examined():
    df = _lockdowns()
    same = df.assign(lockdown=df.month.isin(["2018-06", "2018-07", "2019-03", "2019-04"]) * 1)
    halves = pd.concat([df.assign(lockdown=0), df])  # two rows per region and month that disagree
    for table, why in ((same, "it changes at the same dates in every region"),
                       (halves, "in one region and one month some rows have it and others do not")):
        r = _few(table, groups=["lockdown"])
        assert not r.findings
        assert sum(f"lockdown: {why}" in n for n in r.remarks) == 1, r.notes
        r = _few(table, groups=["lockdown"], designs=["policy", "its"])
        assert any(f"lockdown: {why}" in n for n in r.remarks), r.notes


def test_the_figure_of_a_rule_that_applies_twice(tmp_path):
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import lead_figure, support_figure

    r = _few(_lockdowns())
    f = _policy(r)
    path = f.evidence["adoption"].trajectories
    gap = path["treated"] - path["counterfactual"]
    inside = np.isin(np.arange(30), [12, 13, 19, 20, 21, 22])
    assert np.isfinite(gap).all() and gap[inside].max() < -1.5 and np.abs(gap[~inside]).max() < 1.5
    assert lead_figure(r.table, f, tmp_path).png.stat().st_size > 10_000
    assert support_figure(r.table, f, tmp_path) is not None


def test_the_dates_of_two_stretches_are_told_although_rows_are_missing():
    """A missing row moves an end. That is no stretch of its own."""
    df = _lockdowns(seed=3)
    f = _policy(_few(df[np.random.default_rng(5).random(len(df)) > 0.15]))
    said = f.sentence.split(" units (region) ")[1].split(". ")[0]
    assert said.startswith("from Jan 2019 to Feb 2019 and from Aug 2019 to Nov 2019"), f.sentence


def test_a_rule_that_was_in_force_before_the_table_began_is_moderate_at_best():
    """Nobody has seen these regions before it, so no trend before and nothing left can be told."""
    f = _policy(_few(_lockdowns(sizes=(-4, -4), when=((0, 5), (17, 22)))))
    checks = {c.name: c.passed for c in f.checks}
    assert checks["parallel before"] is checks["back after each end"] is None
    assert f.grade == "moderate" and "until May 2018 and from Jun 2019" in f.sentence


def test_a_report_names_only_what_was_searched(tmp_path):
    from natex.sweep.report import sweep_page

    df = _lockdowns()
    both, one = (sweep(table, rng=np.random.default_rng(0), replicas=99)
                 for table in (df, df.drop(columns="lockdown")))
    said = [sweep_page([r], tmp_path, figures=False)["how"][0] for r in (both, one)]
    assert said[0].endswith("Policies that switch on or off for some units and jumps in the number "
                            "of rows were searched too.")
    assert said[1].endswith("Jumps in the number of rows were searched too.")
    assert "olicies" not in said[1]
