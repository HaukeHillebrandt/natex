"""Instruments that are handed out by group: counties, judges, states.

Everybody in a county gets the county's rainfall, so a table with 25 counties
holds 25 draws of the instrument however many people it lists. The rates below
were measured over 400 draws per setting and are pinned with a margin.
"""

import numpy as np
import pytest

from natex.estimate.iv2sls import ar_confidence_set, iv_2sls


def _by_group(rng, groups=25, rows=40, pull=0.0, effect=0.0, k=1, direct=0.0):
    """Take-up and outcome share a group shock; the instrument is one draw per group."""
    g = np.repeat(np.arange(groups), rows)
    z = rng.normal(size=(groups, k))
    shock = rng.normal(0, 0.6, groups)
    u = rng.normal(size=g.size)
    t = (pull * z.sum(axis=1)[g] + shock[g] + u + rng.normal(size=g.size) > 0).astype(float)
    y = effect * t + 1.5 * u + shock[g] + direct * z[g, -1] + rng.normal(size=g.size)
    return y, t, z[g], g


def _covers(est, tau):
    if est.ar_kind == "interval":
        return est.ar_ci[0] <= tau <= est.ar_ci[1]
    if est.ar_kind == "disjoint":
        (_, left), (right, _) = est.extras["ar_rays"]
        return tau <= left or tau >= right
    return est.ar_kind == "unbounded"


def test_noise_shared_by_a_group_is_not_mistaken_for_an_instrument():
    # Counting rows, 0.37 of noise instruments "move" the outcome and 0.14 pass F >= 10.
    # Counting groups, 0.05 and 0.01.
    rng = np.random.default_rng(0)
    rows, groups = [], []
    for _ in range(120):
        y, t, z, g = _by_group(rng)
        a, b = iv_2sls(y, t, z), iv_2sls(y, t, z, cluster=g)
        rows.append((a.ar_p <= 0.05, a.first_stage_F >= 10))
        groups.append((b.ar_p <= 0.05, b.first_stage_F >= 10))
    assert np.mean(rows, axis=0)[0] > 0.25 and np.mean(rows, axis=0)[1] > 0.08
    assert np.mean(groups, axis=0)[0] <= 0.09
    assert np.mean(groups, axis=0)[1] <= 0.05


def test_interval_by_groups_covers_a_real_effect():
    rng = np.random.default_rng(1)
    ests = [iv_2sls(y, t, z, cluster=g)
            for y, t, z, g in (_by_group(rng, pull=0.8, effect=1.0) for _ in range(120))]
    assert np.mean([_covers(e, 1.0) for e in ests]) >= 0.91  # 0.95 over 400 draws
    assert np.mean([e.first_stage_F >= 10 for e in ests]) > 0.85  # 0.96
    assert all(e.n_groups == 25 for e in ests)


def test_counties_that_share_the_rain_of_a_year_do_not_count_one_by_one():
    # Rain and unrest both have a part for each of ten regions and twenty years. Counting only
    # counties, 0.30 of such instruments "move" unrest that has nothing to do with them.
    rng = np.random.default_rng(5)
    county, year = np.repeat(np.arange(60), 20), np.tile(np.arange(20), 60)
    counties, both, alone = [], [], []
    for _ in range(100):
        shared = 2 * rng.normal(size=(2, 10, 20))[:, county % 10, year]
        z, u = shared + rng.normal(size=(2, county.size))
        y, t = u + rng.normal(size=(2, county.size)) + np.array([0 * z, 0.8 * z])
        counties.append(iv_2sls(y, t, z, cluster=county).ar_p <= 0.05)
        est = iv_2sls(y, t, z, cluster=np.c_[county, year])
        both.append(est.ar_p <= 0.05)
        assert est.n_groups == 60 and est.extras["effective_groups"] <= 20  # years are fewer
        # where nothing is shared the dates cost little
        z, u = rng.normal(size=(2, county.size))
        y, t = u + rng.normal(size=(2, county.size)) + np.array([0.15 * z, 0.8 * z])
        alone.append([iv_2sls(y, t, z, cluster=c).ar_p <= 0.05
                      for c in (county, np.c_[county, year])])
    assert np.mean(counties) > 0.2 and np.mean(both) <= 0.08
    before, after = np.mean(alone, axis=0)
    assert after >= before - 0.1 and after > 0.8
    # everybody follows the instrument: not even rounding is left of the first stage's variance
    z = np.tile([0.0, 1.0], 600)
    est = iv_2sls(z + rng.normal(size=z.size), z, z, cluster=np.c_[county, year])
    assert est.ar_ci[0] < 1 < est.ar_ci[1] and est.first_stage_F > 1e9


def test_two_groups_with_the_policy_count_as_two():
    # 50 states, two of them with the policy: the plain cluster formula is wrong in 1 of 3 tables.
    rng = np.random.default_rng(2)
    moved = []
    for _ in range(100):
        y, t, _, g = _by_group(rng, groups=50, rows=20)
        z = (g < 2).astype(float)
        est = iv_2sls(y, t, z, cluster=g)
        moved.append(est.ar_p <= 0.05)
        assert est.extras["effective_groups"] < 3
    assert np.mean(moved) <= 0.05


def test_a_few_large_counties_are_not_taken_for_many():
    # Thirty counties, some twenty times as large as others. Adding up squared scores (the usual
    # cluster formula), 0.10 of useless instruments moved the outcome at the 5% level; refitting
    # without each county in turn, 0.03.
    rng = np.random.default_rng(8)
    moved = []
    for _ in range(400):
        size = 0.1 + rng.pareto(1.5, 30)
        g = np.repeat(np.arange(30), np.maximum(1200 * size / size.sum(), 3).astype(int))
        z, shock = rng.normal(size=(2, 30))[:, g]
        y, t = 0.5 * shock + rng.normal(size=g.size), z + rng.normal(size=g.size)
        moved.append(iv_2sls(y, t, z, cluster=g).ar_p <= 0.05)
    assert np.mean(moved) <= 0.06


def test_every_row_a_group_of_its_own_is_the_usual_robust_answer():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(900, 2))
    u = rng.normal(size=900)
    t = z.sum(axis=1) + u + rng.normal(size=900)
    y = 1.0 * t + u + rng.normal(size=900)
    est = iv_2sls(y, t, z)
    zc = np.c_[np.ones(900), z]
    x_hat = np.c_[np.ones(900), zc @ np.linalg.lstsq(zc, t, rcond=None)[0]]
    beta = np.linalg.solve(x_hat.T @ x_hat, x_hat.T @ y)
    e = y - beta[0] - beta[1] * t
    bread = np.linalg.inv(x_hat.T @ x_hat)
    hc1 = bread @ (x_hat.T * e**2) @ x_hat @ bread * 900 / 898
    assert est.tau == pytest.approx(beta[1], rel=1e-9)
    assert est.se == pytest.approx(np.sqrt(hc1[1, 1]), rel=0.03)
    assert est.ar_ci == pytest.approx(ar_confidence_set(y, t, z).interval, abs=0.02)
    assert est.n_groups is None and est.j_df == 1
    same = iv_2sls(y, t, z, cluster=np.arange(900))
    assert (same.se, *same.ar_ci) == pytest.approx((est.se, *est.ar_ci), rel=1e-9)


def test_leaving_out_groups_and_summing_scores_agree_for_many_groups(monkeypatch):
    import natex.estimate.iv2sls as module

    y, t, z, g = _by_group(np.random.default_rng(4), groups=400, rows=5, pull=0.6, effect=1.0)
    refits = iv_2sls(y, t, z, cluster=g)
    monkeypatch.setattr(module, "_MANY_GROUPS", 10)
    scores = iv_2sls(y, t, z, cluster=g)
    assert scores.tau == pytest.approx(refits.tau, rel=1e-9)
    assert scores.se == pytest.approx(refits.se, rel=0.03)


def test_instruments_that_contradict_each_other_leave_no_effect():
    # The second instrument also reaches the outcome directly. No single effect fits both.
    y, t, z, g = _by_group(np.random.default_rng(5), groups=60, rows=40, pull=0.8, k=2, direct=1.0)
    est = iv_2sls(y, t, z, cluster=g)
    assert est.j_df == 1 and est.j_p < 0.01
    assert est.ar_kind == "empty" and est.ar_ci is None


def test_too_few_groups_give_nan_not_a_number():
    y, t, z, g = _by_group(np.random.default_rng(6), groups=2, rows=30, k=2)
    est = iv_2sls(y, t, z, cluster=g)
    assert np.isnan(est.tau) and np.isnan(est.ar_p) and est.weak_instrument
    assert "too few groups" in est.extras["reason"]


def test_taking_out_a_mean_per_date_costs_certainty():
    # Five rows per date, compared within the date. Counting only what is left, 0.08 of useless
    # instruments moved the outcome at the 5% level; 0.05 when the lost means are counted too.
    rng = np.random.default_rng(7)
    date = np.repeat(np.arange(60), 5)
    ps = []
    for _ in range(1200):
        y, t, z = rng.normal(size=(3, date.size)) + 2 * rng.normal(size=(3, 60))[:, date]
        t = t + z
        y, t, z = (v - (np.bincount(date, v) / 5)[date] for v in (y, t, z))
        ps.append([iv_2sls(y, t, z, cluster=np.arange(date.size), absorbed=lost).ar_p
                   for lost in (0, 59)])
    ignored, counted = np.mean(np.array(ps) <= 0.05, axis=0)
    assert counted <= 0.06 < ignored


@pytest.mark.parametrize("rows", [1500, 3000])
def test_a_rare_event_that_no_winner_has_is_no_certain_effect(rows):
    # 3% win, 2% fall ill, nothing acts on anything. If none of 45 winners is ill, the winners
    # have no spread of their own, and the difference passed for certain: 0.41 of tables with
    # 1,500 rows and 0.16 with 3,000 were "significant at 5%".
    rng = np.random.default_rng(4)
    ps = []
    for _ in range(250):
        won = (rng.random(rows) < 0.03).astype(float)
        ill = (rng.random(rows) < 0.02).astype(float)
        treated = np.where(won == 1, rng.random(rows) < 0.8, rng.random(rows) < 0.1).astype(float)
        ps.append(iv_2sls(ill, treated, won, cluster=np.arange(rows)).ar_p)
    assert np.mean(np.array(ps) <= 0.05) <= 0.07
