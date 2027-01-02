"""Could the jump at a place have another cause than the treatment?"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.dee.checks import check_places
from natex.dee.vknn import Cutoff, VKNNResult, honest_experiments, places_along, strong_experiments

ALONG = [("x0 = 0", [])]  # a known cutoff; no column jumps there when all its rows are compared


def table(seed=0, n=3000, trait=0.0, where=-1.0, moved=0.0):
    """T is likelier from x0 = 0 on. ``trait`` jumps there by this much where x1 >= ``where``;
    the share ``moved`` of the rows just below 0 got themselves above it."""
    rng = np.random.default_rng(seed)
    x, u = rng.uniform(-1, 1, (n, 2)), rng.normal(size=n)
    s = x[:, 0].copy()
    m = (s < 0) & (s > -0.1) & (rng.random(n) < moved)
    s[m] = -s[m]
    T = (np.where(s >= 0, 1.2, -1.2) + u > 0) * 1.0
    df = pd.DataFrame({"x0": s, "x1": x[:, 1], "T": T, "y": np.nan,
                       "trait": trait * ((s >= 0) & (x[:, 1] >= where)) + 0.5 * s
                       + rng.normal(size=n)})
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["x0", "x1"],
                                 covariates=["x0", "x1", "trait"]))
    places = places_along(ds, 0.0, np.arange(ds.n))
    return ds, VKNNResult(places, np.arange(len(places)), np.empty(0, int), 0, 0), rng


def test_sound_places_stay():
    kept = dropped = 0
    for seed in range(12):
        ds, found, rng = table(seed)
        checked = check_places(ds, found, rng, whole=ALONG)
        kept, dropped = kept + checked.kept.n_places, dropped + len(checked.dropped)
        assert checked.n == len(found.experiments) == checked.kept.n_places + len(checked.dropped)
        assert checked.bare == 0 and not checked.rest
    assert dropped / (kept + dropped) < 0.15  # two tests at a level of 5%


@pytest.mark.parametrize("name", ["trait", "group"])
def test_a_column_that_bends_does_not_jump(name):
    """One line per side went through all rows of a place, here through the whole table. A trait
    that rises and falls again was said to jump at 8 of 8 places, and no place was left."""
    def checked(seed, jump):
        ds, found, rng = table(seed)
        x0, noise = ds.Z[:, 0], rng.normal(size=ds.n)
        curve = np.sin(3 * x0) + jump * (x0 >= 0)
        ds.df["trait"] = 1.5 * curve + noise
        ds.df["group"] = np.where(2 * curve + noise > 0, "a", "b")
        return check_places(ds, found, rng, columns=[name], whole=ALONG)

    sound = [checked(seed, 0.0) for seed in range(4)]
    assert sum(c.moved.get(name, 0) for c in sound) <= 0.15 * sum(c.n for c in sound)
    assert min(c.kept.n_places for c in sound) >= 3
    spoilt = checked(0, 1.2)
    assert spoilt.moved[name] >= spoilt.n - 2 and spoilt.kept.experiments == []


@pytest.mark.parametrize("fault", [{"trait": 1.5}, {"moved": 0.8}])
def test_no_place_stays_when_most_fail(fault):
    ds, found, rng = table(**fault)
    checked = check_places(ds, found, rng, whole=ALONG)
    assert checked.kept.experiments == [] and len(checked.dropped) == checked.n
    said = " ".join(checked.sentences("T"))
    if "trait" in fault:
        assert checked.moved["trait"] >= checked.n - 1
        assert "trait jumps, too" in said and "If trait is a result of T, leave it out; if" in said
    else:
        assert checked.chosen >= checked.n - 1
        assert "the number of rows jumps, too, so they may have chosen their side" in said
    assert bool(checked.rest) == ("because most others failed" in said)
    assert "By chance alone" not in said


def test_a_fault_at_a_few_places_costs_only_these():
    ds, found, rng = table(trait=2.0, where=0.4)
    checked = check_places(ds, found, rng, whole=ALONG)
    bad = [d["place"] for d in checked.dropped]
    assert checked.moved["trait"] >= 2 and not checked.rest
    assert checked.kept.n_places >= 4
    x1 = ds.df["x1"].to_numpy()
    assert max(x1[e.members].mean() for e in checked.kept.experiments) < 0.5
    assert all("row" in place for place in bad)  # the default label


def test_one_bad_cutoff_does_not_cost_the_other():
    ds, found, rng = table(trait=2.0, where=-0.4)  # at seven in ten places of the first one
    other = [e for e in places_along(ds, Cutoff(0.5, 0, 1), np.flatnonzero(ds.Z[:, 0] > 0.25))]
    for e in other:
        e.cutoff = 1
    both = VKNNResult([*found.experiments, *other], np.arange(len(found.experiments) + len(other)),
                      np.empty(0, int), 0, 0)
    checked = check_places(ds, both, rng, whole=[*ALONG, ("x0 = 0.5", [])])
    kept = checked.kept
    assert kept.experiments and {e.cutoff for e in kept.experiments} == {1}
    left = checked.rest["most others along the same cutoff failed"]
    assert left and (f"{left} because most others along the same cutoff failed, so the same fault "
                     "may only have been missed there") in checked.sentences("T")[0]


def test_a_fault_of_the_whole_cutoff_is_one_of_all_its_places():
    """A small jump of a trait shows at none to two of eight places, but with all rows together."""
    ds, found, _ = table(trait=0.2)
    alone = check_places(ds, found, np.random.default_rng(0), whole=ALONG)
    assert alone.kept.n_places >= 3
    checked = check_places(ds, found, np.random.default_rng(0), whole=[("x0 = 0", ["trait"])])
    assert checked.kept.experiments == [] and len(checked.dropped) == checked.n
    said = " ".join(checked.sentences("T"))
    left = checked.rest["trait jumps along the whole cutoff x0 = 0"]
    assert left >= 3 and (f"{left} because trait jumps along the whole cutoff x0 = 0, so the same "
                          "fault may only have been missed there") in said
    assert "If trait is a result of T, leave it out; if not, it may be what moves" in said
    assert any("trait jumps along the whole cutoff" in d["reason"] for d in checked.dropped)
    # the places of another cutoff are not to blame
    for e in found.experiments[::2]:
        e.cutoff = 1
    kept = check_places(ds, found, np.random.default_rng(0),
                        whole=[("x0 = 0", ["trait"]), ("x1 = 0", [])]).kept
    assert {e.cutoff for e in kept.experiments} == {1}


def test_a_fault_of_all_places_of_a_scan_shows_when_they_are_taken_together():
    """A scan knows no whole cutoff to test, and its small places miss much. Where a trait jumped
    by one standard deviation, 10 of 12 tables got an answer, 1.9 on average instead of 1."""
    rng = np.random.default_rng(4)
    x, noise = rng.uniform(-1, 1, (2000, 2)), rng.normal(size=2000)
    above = x[:, 0] >= 0
    ds = Dataset(pd.DataFrame({
        "x0": x[:, 0], "x1": x[:, 1], "trait": noise,
        "T": (rng.random(2000) < np.where(above, 0.95, 0.05)) * 1.0,
    }), DatasetSpec(treatment="T", outcome="T", forcing=["x0", "x1"],
                    covariates=["x0", "x1", "trait"]))
    found = strong_experiments(ds, honest_experiments(
        ds, k=50, k_prime=250, t_side=15, m_prime=25, max_centers=300, rng=rng))
    assert check_places(ds, found, rng).kept.n_places >= 3
    for column in (noise + 0.9 * above, np.where(noise + 0.9 * above > 0, "yes", "no")):
        ds.df["trait"] = column
        checked = check_places(ds, found, rng)
        assert checked.moved["trait"] < checked.n / 4  # single places miss most of it
        assert checked.kept.experiments == [] and checked.whole == ["trait"]
        said = " ".join(checked.sentences("T"))
        left = checked.rest["trait jumps when the places that passed are taken together"]
        assert (f"{left} because trait jumps when the places that passed are taken together, so "
                "the same fault may only have been missed there") in said
        assert "is a result of T, leave it out; if not, it may be what moves" in said


def test_rows_are_counted_in_the_whole_table_where_a_border_runs_across_one_column():
    """A place of a scan has some 70 rows, too few to notice that most of those just below got
    themselves above. ``natex debias --m-prime 25`` then answered 26 of 45 tables, 1.5 too high."""
    def checked(moved):
        ds, _, rng = table(moved=moved)
        ds.df["y"] = ds.df["T"]  # any outcome will do
        return check_places(ds, strong_experiments(ds, honest_experiments(
            ds, k=50, m_prime=25, k_prime=250, t_side=15, max_centers=300, rng=rng)), rng)

    sound, spoilt = checked(0.0), checked(0.8)
    assert sound.chosen <= 1 and sound.kept.n_places >= 3 and sound.few < sound.n / 2
    assert spoilt.chosen > spoilt.n / 2 and spoilt.kept.experiments == []


def drawn(ds, center, normal):
    """A place of a scan: 70 rows around a point, and a border through it."""
    at = int(np.argmin(np.linalg.norm(ds.Z - center, axis=1)))
    away, normal = ds.Z_std - ds.Z_std[at], np.array(normal)
    near = np.argsort(np.linalg.norm(away, axis=1))[:70]
    place = replace(places_along(ds, 0.0, np.arange(ds.n))[0], center_index=at, members=near,
                    normal=normal, group1=away[near] @ normal >= 0)
    return VKNNResult([place], np.arange(1), np.empty(0, int), 0, 0)


@pytest.mark.parametrize("moved", [0.0, 0.6])
def test_a_border_drawn_roughly_still_shows_where_to_count(moved):
    """With so few rows its direction is up to 40 degrees off, and its center lies beside it."""
    ds, _, rng = table(moved=moved)
    for normal in ([0.8, -0.6], [-0.8, 0.6]):
        checked = check_places(ds, drawn(ds, (0.05, 0.0), normal), rng)
        assert (checked.chosen, checked.few) == ((1, 0) if moved else (0, 0))


def test_a_rule_in_two_columns_is_not_counted_along_one():
    """How many rows lie along x0 does not show who chose a side of x0 + x1 = 0."""
    ds, _, rng = table()
    ds.df["T"] = (rng.random(ds.n) < np.where(ds.Z.sum(axis=1) >= 0, 0.9, 0.1)) * 1.0
    for normal in ([0.6, 0.8], [0.8, 0.6]):
        checked = check_places(ds, drawn(ds, (0.0, 0.0), normal), rng)
        assert (checked.chosen, checked.few) == (0, 1)


def test_columns_that_cannot_be_tested_are_counted():
    ds, found, rng = table()
    checked = check_places(ds, found, rng, columns=["x0"])  # it says itself where a row lies
    assert checked.bare == checked.n and checked.moved == {}
    assert "No other column could be tested, so nothing shows" in " ".join(checked.sentences("T"))


def test_a_single_failure_among_many_places_is_called_chance():
    ds, found, _ = table()
    checked = replace(check_places(ds, found, np.random.default_rng(0), whole=ALONG), n=16,
                      chosen=1, moved={}, rest={},
                      dropped=[{"place": "a", "reason": "rows may have chosen their side"}])
    assert "1 of 16 places was left out" in checked.sentences("T")[0]
    assert "By chance alone, this happens" in checked.sentences("T")[0]
    many = replace(checked, chosen=0, moved={"trait": 4, "age": 1}, dropped=checked.dropped * 5)
    said = " ".join(many.sentences("T"))
    assert "at 4 trait jumps, too; at 1 age jumps, too" in said and "By chance" not in said
    assert "If trait is a result of T" in said and "If age" not in said


def test_many_columns_that_jump_do_not_fill_the_page():
    ds, found, _ = table()
    checked = replace(check_places(ds, found, np.random.default_rng(0), whole=ALONG), n=8,
                      chosen=0, rest={}, moved={f"c{i}": i for i in range(1, 9)}, dropped=[{}] * 8)
    said = " ".join(checked.sentences("T"))
    assert ("at 8 c8 jumps, too; at 7 c7 jumps, too; at 6 c6 jumps, too; at some 5 more columns"
            in said)
    assert "c5 jumps" not in said and "If c8, c7, c6 and 3 more are results of T" in said


def test_one_place_is_not_called_places():
    ds, found, _ = table()
    checked = replace(check_places(ds, found, np.random.default_rng(0), whole=ALONG), n=1,
                      chosen=1, moved={}, rest={}, few=1, dropped=[{}])
    said = " ".join(checked.sentences("T"))
    assert "1 of 1 place was left out" in said and "At 1 of 1 place there are too few rows" in said


def test_a_column_that_mostly_states_the_rule_may_be_left_out():
    """Two in a hundred entries are wrong, so it is no longer the rule itself. "If eligible is a
    result of T, leave it out; if not, it may be what moves the outcome" named no way out."""
    ds, found, rng = table()
    ds.df["eligible"] = (ds.Z[:, 0] >= 0) ^ (rng.random(ds.n) < 0.02)
    said = " ".join(check_places(ds, found, rng, columns=["eligible", "trait"]).sentences("T"))
    assert ("If eligible only states the rule or is a result of T, leave it out; if not, it may be "
            "what moves the outcome.") in said


def test_the_tests_never_read_the_outcome():
    ds, found, rng = table()
    assert np.isnan(ds.y).all()
    assert check_places(ds, found, rng, whole=ALONG).kept.n_places >= 3


def test_the_scan_can_tell_a_jump_from_a_steep_curve():
    """The best of many neighbourhoods look like jumps where the share only rises steeply; scans
    of tables that follow such a curve say how good the best ones get."""
    rng = np.random.default_rng(8)
    x = rng.uniform(-1.7, 1.7, (1200, 2))
    sizes = {"k": 50, "k_prime": 250, "t_side": 15, "max_centers": 150}

    def places(T, **more):
        ds = Dataset(pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "T": T}), DatasetSpec(
            treatment="T", outcome="T", forcing=["x0", "x1"], covariates=["x0", "x1"]))
        return strong_experiments(ds, honest_experiments(ds, **sizes, **more, rng=rng)).n_places

    smooth = (rng.random(1200) < 1 / (1 + np.exp(-x[:, 0] / 0.1))) * 1.0
    assert places(smooth, m_prime=25) >= 3 and places(smooth, q_null=19) <= 1
    rule = (rng.random(1200) < np.where(x[:, 0] >= 0, 0.97, 0.03)) * 1.0
    assert places(rule, q_null=19) >= 3
