"""DEE finds its places in one half of the rows and measures them in the other, or divides the
rows around a cutoff that is already known."""

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.dee import (
    Cutoff,
    dee_debias,
    experiment_effects,
    honest_experiments,
    nearest_cutoff,
    places_along,
    strong_experiments,
    voronoi_knn_repair,
)
from natex.rdd.lord3 import lord3_scan


def rule_with_exceptions(rng, n=1600, effect=1.0, jump=2.2, cutoff=0.2):
    """Treatment starts at a cutoff, but an unseen trait decides who breaks the rule.

    The trait also moves the outcome, so treated and untreated people who are
    alike in everything on record still differ by about 1.4 without any effect.
    """
    x, trait = rng.normal(size=(n, 2)), rng.normal(size=n)
    score = -jump / 2 + jump * (x[:, 0] >= cutoff) + 0.9 * trait + 0.6 * rng.normal(size=n)
    treated = (score > 0).astype(float)
    y = 0.5 * x[:, 0] + 0.3 * x[:, 1] + effect * treated + trait + 0.5 * rng.normal(size=n)
    df = pd.DataFrame({"y": y, "treated": treated, "x0": x[:, 0], "x1": x[:, 1]})
    return Dataset(df, DatasetSpec(treatment="treated", outcome="y",
                                   forcing=["x0", "x1"], covariates=["x0", "x1"]))


NULL = np.full(19, 11.0)  # the null maxima of this scan have their 95% point near 11


def places(ds, seed=0, **kw):
    kw = {"k": 50, "null_max_llrs": NULL, "max_centers": 200, **kw}
    return honest_experiments(ds, rng=np.random.default_rng(seed), **kw)


def test_the_rows_that_find_a_place_never_measure_it():
    ds = rule_with_exceptions(np.random.default_rng(0), jump=3.2)
    found = places(ds)
    assert len(found.experiments) >= 6
    assert {e.half for e in found.experiments} == {0, 1}
    measuring = {h: np.concatenate([e.members for e in found.experiments if e.half == h])
                 for h in (0, 1)}
    finding = {h: {e.center_index for e in found.experiments if e.half == h} for h in (0, 1)}
    assert not set(measuring[0]) & set(measuring[1])  # each half measures for the other
    for h in (0, 1):
        assert len(set(measuring[h])) == len(measuring[h])  # and every row at most once
        assert not finding[h] & set(measuring[h])
    for e in found.experiments:  # the places are at the cutoff
        assert abs(ds.Z[e.center_index, 0] - 0.2) < 0.6
        assert min(e.group1.sum(), (~e.group1).sum()) >= 30


def test_luck_of_the_draw_is_a_jump_only_in_the_rows_that_were_searched():
    """No cutoff at all, but an unseen trait behind treatment and outcome."""
    rng = np.random.default_rng(6)
    x, trait = rng.normal(size=(1200, 2)), rng.normal(size=1200)
    treated = (trait + 0.6 * rng.normal(size=1200) > 0).astype(float)
    df = pd.DataFrame({"y": trait + 0.5 * rng.normal(size=1200), "treated": treated,
                       "x0": x[:, 0], "x1": x[:, 1]})
    ds = Dataset(df, DatasetSpec(treatment="treated", outcome="y",
                                 forcing=["x0", "x1"], covariates=["x0", "x1"]))
    best = {"m_prime": 10, "k_prime": 100, "t_side": 15}
    same = strong_experiments(ds, voronoi_knn_repair(ds, lord3_scan(ds, k=50).discoveries, **best))
    fresh = strong_experiments(ds, places(ds, null_max_llrs=None, max_centers=600, **best))
    # the true effect is 0; in the searched rows it looks like the plain comparison, about 1.5
    assert len(same.experiments) >= 2
    assert np.median([e.tau for e in experiment_effects(ds, same)]) > 0.9
    assert len(fresh.experiments) == 0


def test_fresh_rows_lose_the_confounding_that_the_finding_rows_keep():
    """Weighted mean of the local effects; the truth is 1.0, the plain comparison says 2.4."""
    error = {"same": [], "fresh": []}
    for seed in range(8):
        ds = rule_with_exceptions(np.random.default_rng(100 + seed))
        scan = lord3_scan(ds, k=50, centers=np.random.default_rng(seed).choice(ds.n, 400, False))
        for name, result in (("same", voronoi_knn_repair(ds, scan.discoveries, m_prime=10)),
                             ("fresh", strong_experiments(ds, places(ds, seed)))):
            error[name] += [(e.tau - 1, e.se**-2) for e in experiment_effects(ds, result)]
    mean = {name: np.average([t for t, _ in e], weights=[w for _, w in e])
            for name, e in error.items()}
    assert mean["same"] > 0.35  # 0.42 in a large simulation
    assert abs(mean["fresh"]) < 0.20  # 0.09


@pytest.mark.parametrize("smooth", [False, True])
def test_without_a_jump_there_is_no_place(smooth):
    rng = np.random.default_rng(4)
    x, trait = rng.normal(size=(1200, 2)), rng.normal(size=1200)
    treated = ((x[:, 0] if smooth else 0) + trait + 0.6 * rng.normal(size=1200) > 0).astype(float)
    df = pd.DataFrame({"y": x[:, 0] + trait, "treated": treated, "x0": x[:, 0], "x1": x[:, 1]})
    ds = Dataset(df, DatasetSpec(treatment="treated", outcome="y",
                                 forcing=["x0", "x1"], covariates=["x0", "x1"]))
    assert len(strong_experiments(ds, places(ds)).experiments) == 0


def test_finding_never_reads_the_outcome():
    ds = rule_with_exceptions(np.random.default_rng(1), n=1200)
    df = ds.df.assign(y=np.random.default_rng(9).permutation(ds.df["y"].to_numpy()))
    a, b = places(ds), places(Dataset(df, ds.spec))
    assert [e.center_index for e in a.experiments] == [e.center_index for e in b.experiments]
    for e, f in zip(a.experiments, b.experiments, strict=True):
        np.testing.assert_array_equal(e.members, f.members)
        np.testing.assert_array_equal(e.normal, f.normal)


def test_only_a_clear_first_stage_counts():
    ds = rule_with_exceptions(np.random.default_rng(3), n=1200, jump=2.4)
    found = places(ds, null_max_llrs=np.zeros(19))  # no threshold: every place that fits
    kept = strong_experiments(ds, found)
    t = np.array([e.first_stage_t for e in experiment_effects(ds, found)])
    assert 0 < len(kept.experiments) < len(found.experiments)
    assert len(kept.experiments) == (t**2 >= 10).sum() == kept.accepted.size


def test_places_can_be_debiased_as_they_are():
    ds = rule_with_exceptions(np.random.default_rng(2), jump=3.2)
    found = strong_experiments(ds, places(ds))
    res = dee_debias(ds, None, found, balance_alpha=None, rng=np.random.default_rng(0))
    assert [e.center_index for e in res.vknn.experiments] == [
        e.center_index for e in found.experiments]


# -- places along a cutoff that is already known --------------------------------------------


def _fuzzy(rng, n=4000, jump=0.8):
    z, y = rng.normal(size=(n, 2)), rng.normal(size=n)
    t = (rng.random(n) < 0.5 + jump * ((z[:, 0] >= 0.5) - 0.5)).astype(float)
    return Dataset(pd.DataFrame({"score": z[:, 0], "age": z[:, 1], "t": t, "y": y}), DatasetSpec(
        treatment="t", outcome="y", forcing=["score", "age"], covariates=["score", "age"]))


def test_places_lie_side_by_side_along_the_cutoff():
    ds = _fuzzy(np.random.default_rng(0))
    places = places_along(ds, 0.5, np.arange(ds.n))
    assert len(places) == 8
    rows = np.concatenate([p.members for p in places])
    assert rows.size == np.unique(rows).size == 3200  # 400 each, and nobody counts twice
    far = np.abs(ds.Z[:, 0] - 0.5)
    assert far[rows].max() <= np.delete(far, rows).min()
    middles = [ds.Z[p.members, 1].mean() for p in places]
    assert middles == sorted(middles)
    for p in places:
        assert np.array_equal(p.group1, ds.Z[p.members, 0] >= 0.5)
        assert p.projected_center[0] == pytest.approx(ds.standardize([[0.5, 0]])[0, 0], abs=0.05)
    swapped = ds.df.assign(y=ds.y[::-1])  # where they lie does not depend on the outcome
    again = places_along(Dataset(swapped, ds.spec), 0.5, np.arange(ds.n))
    assert all(np.array_equal(p.members, q.members) for p, q in zip(places, again, strict=True))


@pytest.mark.parametrize("jump, most", [(0.8, 8), (0.35, 6), (0.2, 3), (0.0, 1)])
def test_a_smaller_jump_is_divided_into_fewer_places(jump, most):
    ds = _fuzzy(np.random.default_rng(1), jump=jump)
    assert 1 <= len(places_along(ds, 0.5, np.arange(ds.n))) <= most


def test_rows_of_one_value_stay_together():
    """Tables are often sorted by the outcome, so nobody may be sent to one place or another by
    the order of the rows."""
    ds = _fuzzy(np.random.default_rng(2))
    df = ds.df.assign(score=(ds.Z[:, 0] * 4).round() / 4, age=(ds.Z[:, 1] * 2).round())
    ds = Dataset(df.sort_values("y"), ds.spec)
    places = places_along(ds, 0.5, np.arange(ds.n))
    ages = [set(ds.Z[p.members, 1]) for p in places]
    assert len(places) >= 3 and sum(map(len, ages)) == len(set().union(*ages))
    rows = np.concatenate([p.members for p in places])
    reach = np.abs(ds.Z[rows, 0] - 0.5).max()
    inside = np.abs(ds.Z[:, 0] - 0.5) <= reach
    assert np.isin(ds.Z[inside, 1], list(set().union(*ages))).sum() == rows.size


def test_too_few_rows_on_one_side_are_no_place():
    ds = _fuzzy(np.random.default_rng(3), n=400)
    top = np.sort(ds.Z[:, 0])[-20]
    assert places_along(ds, float(top), np.arange(ds.n)) == []


def _two_rules(rng, n=6000):
    """The grant is likelier from a score of 1 on, and also from an age of 0 on."""
    z, y = rng.normal(size=(n, 2)), rng.normal(size=n)
    t = (rng.random(n) < 0.1 + 0.4 * (z[:, 0] >= 1) + 0.4 * (z[:, 1] >= 0)).astype(float)
    return Dataset(pd.DataFrame({"score": z[:, 0], "age": 10 * z[:, 1], "t": t, "y": y}), DatasetSpec(
        treatment="t", outcome="y", forcing=["score", "age"], covariates=["score", "age"]))


def test_cutoffs_in_two_columns_share_out_the_rows():
    """Every row measures at the cutoff that it is nearest to, in standard deviations."""
    ds = _two_rules(np.random.default_rng(4))
    score, age = ds.Z.T
    cutoffs = [Cutoff(score, 1.0, np.array([1.0, 0.0]), age), Cutoff(age, 0.0, np.array([0.0, 1.0]), score)]
    owner = nearest_cutoff(ds, cutoffs)
    np.testing.assert_array_equal(
        owner, np.where(np.abs(score - 1) / score.std() <= np.abs(age) / age.std(), 0, 1))
    places = [places_along(ds, c, np.flatnonzero(owner == i)) for i, c in enumerate(cutoffs)]
    assert min(map(len, places)) >= 4
    rows = np.concatenate([p.members for part in places for p in part])
    assert rows.size == np.unique(rows).size  # nobody counts twice
    for along_age in places[1]:  # the second rule: its places lie side by side along the score
        assert np.array_equal(along_age.normal, [0.0, 1.0])
        assert np.array_equal(along_age.group1, age[along_age.members] >= 0)
        assert along_age.projected_center[1] == pytest.approx(ds.standardize([[0, 0]])[0, 1], abs=0.05)
        assert along_age.projected_center[0] == pytest.approx(ds.Z_std[along_age.members, 0].mean())
    assert np.ptp([p.projected_center[0] for p in places[1]]) > 1


def test_rows_that_take_no_part_belong_to_no_cutoff():
    ds = _two_rules(np.random.default_rng(5), n=2000)
    score = np.where(ds.Z[:, 0] > 1.5, np.nan, ds.Z[:, 0])
    owner = nearest_cutoff(ds, [Cutoff(score, 1.0, np.array([1.0, 0.0]))])
    np.testing.assert_array_equal(owner, np.where(np.isnan(score), -1, 0))
