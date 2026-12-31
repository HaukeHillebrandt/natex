"""Synthetic controls for any number of treated units, dates and outcomes."""

from __future__ import annotations

import numpy as np
import pytest

from natex.iv.donors import SyntheticControls, _gap


def _panel(rng, starts=(10,), n=20, periods=20, effect=0.0, noise=0.5, trend=0.0):
    """(Y, first): units with their own levels that react differently to common shocks.

    The first units are treated, each from its own start on.
    """
    t, first = np.arange(periods), np.full(n, np.inf)
    first[: len(starts)] = starts
    shocks = np.cumsum(rng.normal(scale=0.5, size=(2, periods)), axis=1)
    Y = rng.normal(50, 8, n)[:, None] + rng.normal(size=(n, 2)) @ shocks
    Y += rng.normal(scale=noise, size=Y.shape) + effect * (t >= first[:, None])
    Y[: len(starts)] += trend * t
    return Y, first


def _judge(Y, first, seed=0, draws=99, periods=None, place=None, **more) -> SyntheticControls:
    periods = np.arange(Y.shape[1]) if periods is None else periods
    return SyntheticControls({"y": Y, **more}, first, periods, np.random.default_rng(seed), draws,
                             place)


def _checks(c: SyntheticControls) -> dict:
    return {name: passed for name, passed, _ in c.look("y")["checks"]}


@pytest.mark.parametrize("starts", [(10,), (10, 10, 10), (8, 10, 12, 14)])
def test_the_effect_is_measured_from_each_units_own_start(starts):
    """One pooled series with the earliest date gave 3.1 to 3.6 instead of 5."""
    Y, first = _panel(np.random.default_rng(1), starts, effect=5.0, noise=0.2)
    e = _judge(Y, first).effects["y"]
    assert e.effect == pytest.approx(5.0, abs=0.4)
    assert e.ci[0] < 5.0 < e.ci[1]
    assert e.p_value <= 0.05 and e.n_treated == len(starts)


def test_a_unit_counts_as_much_as_it_was_observed_with_the_policy():
    """Two treated units, one with a single period after its start and no effect yet."""
    Y, first = _panel(np.random.default_rng(1), (10, 19), noise=0.1)
    Y[0, 10:] += 5.0
    c = _judge(Y, first)
    assert c.effects["y"].effect == pytest.approx(5.0 * 10 / 11, abs=0.3)
    assert _checks(c)["no single treated unit"] is False


def test_fixed_differences_between_units_do_not_matter():
    rng = np.random.default_rng(2)
    Y, first = _panel(rng, (10, 12), effect=1.0)
    a = _judge(Y, first).effects["y"]
    b = _judge(Y + rng.normal(0, 1e4, len(Y))[:, None], first).effects["y"]
    assert b.effect == pytest.approx(a.effect, abs=1e-6)
    assert b.p_value == a.p_value


@pytest.mark.parametrize("starts", [(7,), (7, 7, 7), (6, 7, 8), (6, 6, 7, 7, 8, 8)])
def test_a_policy_without_effect_is_rarely_significant(starts):
    """At the nominal 10%, pooling the treated units gave 31% with three and 61% with eight."""
    rng = np.random.default_rng(3)
    p = [_judge(*_panel(rng, starts, n=14, periods=14), seed=i, draws=39).effects["y"].p_value
         for i in range(120)]
    assert np.mean(np.array(p) <= 0.10) <= 0.16
    assert abs(np.mean(p) - 0.5) < 0.1  # nor too careful: every p-value is as likely


def test_a_programme_of_one_year_is_judged_by_single_years():
    """Four states run it for a year each, one after the other. The sets of states that it is
    handed to used to be judged by all the years that followed, which together vary less than a
    single one: every fourth table without any effect had p <= .1."""
    small = 0
    for seed in range(100):
        rng, starts = np.random.default_rng(seed), np.array([7, 9, 11, 13])
        Y, first = rng.normal(size=(16, 18)), np.full(16, np.inf)
        first[:4] = starts
        Y[:4][np.arange(18) > starts[:, None]] = np.nan
        small += _judge(Y, first, seed).effects["y"].p_value <= 0.1
    assert small <= 17  # 10 expected, more than 17 in 1% of cases


def test_one_correction_for_all_outcomes_keeps_the_smallest_p_value_in_reach():
    rng = np.random.default_rng(4)
    Y, first = _panel(rng, effect=8.0)
    noise = {f"n{i}": _panel(rng)[0] for i in range(5)}
    c = _judge(Y, first, **noise)
    assert c.effects["y"].p_corrected == c.effects["y"].p_value == pytest.approx(1 / 20)
    assert all(e.p_corrected >= e.p_value for e in c.effects.values())


def test_five_outcomes_without_effect_are_rarely_significant_together():
    rng, low = np.random.default_rng(5), 0
    for i in range(100):
        first = _panel(rng, (7,), n=14, periods=14)[1]
        c = SyntheticControls({k: _panel(rng, (7,), n=14, periods=14)[0] for k in "abcde"}, first,
                              np.arange(14), np.random.default_rng(i))
        low += min(e.p_corrected for e in c.effects.values()) <= 0.10
    assert low <= 17


def test_a_few_missing_cells_do_not_cost_a_donor():
    """One hole used to remove the unit; now it is bridged along the common path."""
    rng = np.random.default_rng(6)
    path = np.cumsum(rng.normal(size=20))
    Y = rng.normal(50, 8, 20)[:, None] + path
    first = np.full(20, np.inf)
    first[0] = 10
    holes = Y.copy()
    holes[3, 5] = holes[4, 19] = holes[5, 0] = np.nan  # inside, at the end, at the beginning
    holes[6, :6] = np.nan  # too many
    c = _judge(holes, first)
    assert c.effects["y"].n_donors == 18
    np.testing.assert_allclose(c.series["y"].filled[3:6], Y[3:6], atol=1e-9)


@pytest.mark.parametrize("own", [0.0, 0.5])
def test_series_that_repeat_each_other_say_nothing_about_chance(own):
    """A table of counties carries series of their states. A mix of counties from the same state
    repeats them up to rounding, and rounding errors used to be compared with each other: any
    county with a series of its own was significant, with an interval of zero or a trillion."""
    rng = np.random.default_rng(6)
    states, first = _panel(rng, (), n=7)[0], np.full(21, np.inf)
    first[0] = 10
    Y = np.repeat(states, 3, axis=0)
    Y[0] += rng.normal(scale=own, size=20)
    e = _judge(Y, first).effects["y"]
    assert np.isnan(e.p_value) and np.isnan(e.p_corrected) and np.isnan(e.ci).all()
    assert "repeat each other" in e.reason
    assert (e.effect == 0.0 and e.misfit == 0.0) == (own == 0.0)


def test_an_event_that_most_units_never_see_can_still_be_judged():
    """Strikes: most states have none in any year. That is no repetition but the normal case."""
    rng = np.random.default_rng(7)
    Y, first = np.zeros((26, 20)), np.full(26, np.inf)
    first[0] = 10
    Y[1:7] = rng.poisson(0.5, (6, 20))
    Y[0, 10:] = rng.poisson(6.0, 10)
    e = _judge(Y, first).effects["y"]
    assert e.effect > 4 and e.p_value == pytest.approx(1 / 26) and e.reason is None


def test_donors_that_look_the_same_share_their_weight():
    """One of them used to get all of it: usually the first, which may be the treated unit."""
    rng = np.random.default_rng(8)
    path = rng.normal(size=12)
    donors = np.vstack([path, path, path + 100.0, rng.normal(size=(3, 12))])
    fit = np.arange(8)
    donors[1, 8:] += 9.0  # they part after the periods of the fit
    gap, w = _gap(path + 5.0, donors, fit)
    np.testing.assert_allclose(w, [1 / 3, 1 / 3, 1 / 3, 0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(gap, np.where(np.arange(12) < 8, 0.0, -3.0), atol=1e-9)


def test_a_large_misfit_that_is_small_for_the_effect_is_explained():
    Y, first = _panel(np.random.default_rng(15), effect=60.0, noise=0.1)
    Y[0, :10] += np.tile([4.0, -4.0], 5)
    name, passed, detail = _judge(Y, first).look("y")["checks"][0]
    assert name == "followed before" and passed is True
    assert "little beside the change afterwards" in detail


def test_all_other_assignments_are_tried_when_there_are_few():
    Y, first = _panel(np.random.default_rng(7), (10, 12), n=7, effect=3.0)
    a, b = (_judge(Y, first, seed=i).effects["y"] for i in (0, 1))
    assert a.n_placebos == 7 * 6 - 1  # ordered, because the two units start at different dates
    assert a.p_value == b.p_value == pytest.approx(1 / 42)


@pytest.mark.parametrize("effect", [0.0, 4.0])
def test_a_boom_in_one_region_is_no_effect_among_its_own_units(effect):
    """Five of the twelve units of one region are treated, and the whole region booms at the same
    time. A mix from everywhere takes the boom for the effect; inside the region it cancels."""
    Y, first = _panel(np.random.default_rng(0), (10,) * 5, n=36, effect=effect)
    region = np.arange(36) // 12
    Y[:12, 10:] += 4.0
    everywhere, inside = _judge(Y, first), _judge(Y, first, place=region)
    assert everywhere.effects["y"].effect > 2.5 + effect
    e, d = inside.effects["y"], inside.look("y")
    assert e.effect == pytest.approx(effect, abs=0.7)
    assert e.p_value <= 0.05 if effect else e.p_value > 0.1
    assert e.n_donors == 7 and d["weights"].sum() == pytest.approx(1.0)
    assert not d["weights"][12:].any() and np.isnan(d["unit_effects"][12:]).all()
    assert d["comparison"] == pytest.approx(Y[5:12].mean(axis=0))


def test_dates_are_handed_to_units_of_the_same_place_only():
    """Two units of one place start in period 8, one of another in period 12. A third place has a
    treated unit and one other: nothing to mix. A fourth has nobody with the policy."""
    place = np.repeat(np.arange(4), (6, 6, 2, 6))
    first = np.full(20, np.inf)
    first[[0, 1, 6, 12]] = 8, 8, 12, 9
    c = _judge(_panel(np.random.default_rng(0), (), n=20)[0], first, place=place)
    s = c.series["y"]
    assert s.who.tolist() == [0, 1, 6] and np.flatnonzero(s.donor).tolist() == list(range(12))
    stand_ins = np.array([c._stand_ins(s, order) for order in c.sets])
    assert (place[stand_ins] == [0, 0, 1]).all()
    assert len(np.unique(np.sort(stand_ins[:, :2]), axis=0)) == 15  # pairs out of six
    assert np.unique(stand_ins[:, 2]).size == 6


def test_a_place_with_two_donors_can_be_checked_as_well():
    """Without its main donor a unit has one left, and that is compared all the same."""
    Y, first = _panel(np.random.default_rng(0), (10, 10, 10), n=20, effect=5.0)
    place = np.repeat([0, 1], (4, 16))
    place[2] = 1  # units 0, 1 with unit 3 and one more, unit 2 with fifteen others
    place[19] = 0
    d = _judge(Y, first, place=place).look("y")
    assert {name: passed for name, passed, _ in d["checks"]}["no single donor"]
    assert np.flatnonzero(d["weights"][place == 0]).size == 2


@pytest.mark.filterwarnings("error")
def test_the_line_of_the_treated_has_a_gap_where_none_of_them_was_seen():
    """In period 4 only a unit was seen that adopted too early to be judged."""
    Y, first = _panel(np.random.default_rng(0), (10, 3), effect=5.0)
    Y[0, 4] = np.nan
    d = _judge(Y, first).look("y")
    for line in ("treated", "synthetic"):
        assert np.flatnonzero(np.isnan(d[line])).tolist() == [4]
    assert np.isfinite(d["comparison"]).all()


def test_a_check_names_the_change_that_it_doubts():
    """"But 7.5 points without the most important donor" did not say that the change itself is
    15 points, so nobody could see what was wrong with it."""
    Y, first = _panel(np.random.default_rng(0), (10, 10), effect=5.0)
    c = _judge(Y, first)
    said = {name: detail for name, _, detail in c.look("y", show="<{:.2f}>".format)["checks"]}
    whole = f" instead of <{c.effects['y'].effect:.2f}> without the most important "
    assert whole + "donor of each treated unit" in said["no single donor"]
    assert whole + "treated unit" in said["no single treated unit"]


def test_too_few_units_give_an_effect_but_no_p_value():
    Y, first = _panel(np.random.default_rng(8), n=5, effect=5.0, noise=0.2)
    e = _judge(Y, first).effects["y"]
    assert np.isfinite(e.effect) and np.isnan(e.p_value) and np.isnan(e.ci).all()
    assert "placebo" in e.reason


def test_a_treated_unit_needs_a_history():
    Y, first = _panel(np.random.default_rng(9), (3,), effect=5.0)
    e = _judge(Y, first).effects["y"]
    assert np.isnan(e.effect) and np.isnan(e.p_value)
    assert "5 periods before" in e.reason


def test_two_untreated_units_are_the_minimum():
    Y, first = _panel(np.random.default_rng(10), (10,) * 5, n=6, effect=5.0)
    e = _judge(Y, first).effects["y"]
    assert np.isnan(e.effect) and "fewer than two units without the policy" in e.reason
    Y, first = _panel(np.random.default_rng(10), (10,) * 5, n=20, effect=5.0)
    e = _judge(Y, first, place=np.arange(20) > 5).effects["y"]  # one in the place of the treated
    assert np.isnan(e.effect) and "fewer than two units without the policy" in e.reason, e.reason


def test_the_checks_pass_for_a_clean_effect():
    Y, first = _panel(np.random.default_rng(11), (10, 10, 10), effect=5.0)
    assert set(_checks(_judge(Y, first)).values()) == {True}


def test_a_unit_that_goes_its_own_way_all_along_fails_the_checks():
    Y, first = _panel(np.random.default_rng(12), trend=1.0)
    c = _judge(Y, first)
    assert c.effects["y"].p_value <= 0.10  # far from the others, but not since the policy
    assert _checks(c)["drift continued"] is False


def test_a_change_before_the_policy_fails_the_check_with_an_earlier_date():
    Y, first = _panel(np.random.default_rng(13), (15,), effect=0.0, noise=0.2)
    Y[0, 11:] += 4.0  # four periods before the policy
    checks = _checks(_judge(Y, first))
    assert checks["nothing at an earlier date"] is False


def test_the_paths_describe_the_same_effect():
    Y, first = _panel(np.random.default_rng(14), (8, 10, 12), effect=5.0)
    c = _judge(Y, 2000 + first, periods=2000 + np.arange(20))
    d, e = c.look("y"), c.effects["y"]
    np.testing.assert_allclose(d["treated"], Y[:3].mean(axis=0))
    assert list(d["dates"]) == [2008, 2010, 2012]
    assert np.average(d["unit_effects"][:3], weights=[12, 10, 8]) == pytest.approx(e.effect)
    assert d["gap"].shape == d["event_time"].shape == d["placebo_gaps"].shape[1:]
    assert d["weights"].sum() == pytest.approx(1.0) and (d["weights"][:3] == 0).all()
    after = d["event_time"] >= 0
    assert np.average(d["gap"][after], weights=d["gap_n"][after]) == pytest.approx(e.effect)
