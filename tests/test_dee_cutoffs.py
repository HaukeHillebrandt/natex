"""Which cutoffs, rows and columns DEE uses, and whether the effects it measures agree."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from natex.data.spec import Dataset, DatasetSpec
from natex.dee.cutoffs import agreement, pool, same_error
from natex.dee.vknn import Cutoff, places_along
from natex.rdd.evidence import Design
from natex.rdd.search import Boundary
from natex.sweep.columns import Variable
from natex.validate.density import RowJump


def test_agreement_is_the_chance_of_such_a_spread_around_one_effect():
    same = [{"effect": 1.0, "se": 0.2}, {"effect": 1.1, "se": 0.2}, {"effect": 0.9, "se": 0.4}]
    assert agreement(same) > 0.8
    apart = [{"effect": 1.6, "se": 0.2}, {"effect": 0.8, "se": 0.2}]
    assert agreement(apart) == pytest.approx(2 * stats.norm.sf(0.8 / np.sqrt(0.08)))
    assert np.isnan(agreement(apart[:1]))  # one effect has nothing to agree with
    assert np.isnan(agreement([*apart[:1], {"effect": np.nan, "se": np.nan}]))


def both_sides(rng, above=None, n=1500):
    """How sure it is that the plain comparison is not equally wrong on both sides: a trait decides
    below the cutoff, and above it as well, or only chance (``above``, the share treated)."""
    score, distance, trait = rng.normal(size=(3, n))
    t = np.where(score >= 0, trait > -1 if above is None else rng.random(n) < above, trait > 1)
    frame = pd.DataFrame({"score": score, "distance": distance, "t": t.astype(int),
                          "y": t + trait + 0.3 * score + rng.normal(size=n)})
    data = Dataset(frame, DatasetSpec(
        treatment="t", outcome="y", forcing=["score", "distance"], covariates=[]))
    at = Cutoff(0.0, across=0, along=1)
    return same_error(data, places_along(data, at, np.arange(n)), at)


def test_an_error_that_differs_between_the_sides_is_told_from_noise():
    """Without this test, one in eight cutoffs with the same error on both sides was said to have
    "different amounts"."""
    rng = np.random.default_rng(0)
    p = np.array([both_sides(rng) for _ in range(200)])
    assert np.mean(p <= 0.05) <= 0.09 and 0.4 < p.mean() < 0.6
    assert np.mean([both_sides(rng, above=0.8) <= 0.05 for _ in range(20)]) >= 0.9


def test_an_error_on_one_side_only_has_nothing_to_differ_from():
    """Nobody below the cutoff is treated, so there is no plain comparison there."""
    rng = np.random.default_rng(1)
    score, distance, trait = rng.normal(size=(3, 1500))
    t = (score >= 0) & (trait > -0.5)
    data = Dataset(
        pd.DataFrame({"score": score, "distance": distance, "t": t.astype(int), "y": t + trait}),
        DatasetSpec(treatment="t", outcome="y", forcing=["score", "distance"], covariates=[]))
    at = Cutoff(0.0, across=0, along=1)
    assert np.isnan(same_error(data, places_along(data, at, np.arange(1500)), at))


def table(n=2000):
    """A grant is likelier from a score of 0.2 on."""
    rng = np.random.default_rng(3)
    score, distance, u = rng.normal(size=(3, n))
    grant = (np.where(score >= 0.2, 1.2, -1.2) + u > 0).astype(int)
    return pd.DataFrame({"score": score, "distance": distance, "grant": grant,
                         "income": grant + u + rng.normal(size=n)})


def found(frame, column="score", cutoff=0.2, interval=None, also=(), p=0.0):
    """A usable cutoff, as the search hands it over."""
    x = frame[column].to_numpy(dtype=float)
    return SimpleNamespace(
        treatment="grant", running=[column], where=f"{column} = {cutoff:g}", status="credible",
        yes_no=True, also_changes=[{"column": c} for c in also], outcomes=[],
        boundary=SimpleNamespace(position=x, cutoff=cutoff, interval=interval or (cutoff, cutoff),
                                 running=(Variable(column, column, "numeric", x),),
                                 p_corrected=p))


def pooled(frame, *designs, others=("score", "distance")):
    return pool(frame, list(designs) or [found(frame)], others=others, outcomes=["income"],
                rng=np.random.default_rng(0))


def test_a_cutoff_that_may_be_chance_is_not_pooled_with_a_clear_one():
    """One in twenty of the places that the search names may be chance. In 2 of 16 tables with ten
    columns there was such a cutoff. The effect there was 2.3 and 2.7 instead of 1, like the plain
    difference, and the page said that the two cutoffs do not agree."""
    frame = table()
    clear, doubtful = found(frame, p=1e-9), found(frame, "distance", 0.18, p=0.007)
    for designs in ([clear, doubtful], [doubtful, clear]):
        p = pooled(frame, *designs)
        assert [d.where for d in p.designs] == ["score = 0.2"]
        assert p.not_used == {"distance = 0.18": (
            "it is only just clear (p = 0.007), and at a cutoff that is there by chance the plain "
            "difference would pass for the effect")}
    both = pooled(frame, clear, found(frame, "distance", 0.18, p=0.001))
    assert [d.where for d in both.designs] == ["score = 0.2", "distance = 0.18"]
    steps = pooled(frame, clear, found(frame, cutoff=1.0, p=0.02))  # of one rule
    assert [d.where for d in steps.designs] == ["score = 0.2", "score = 1"]
    alone = pooled(frame, doubtful, found(frame, p=0.01))  # the best is checked in any case
    assert [d.where for d in alone.designs] == ["distance = 0.18"]


def test_a_column_may_have_the_name_of_the_position():
    """Both columns of the surfaces got this name, so one was lost: "index 1 is out of bounds"."""
    frame = table().rename(columns={"distance": "position across score"})
    p = pooled(frame, others=["score", "position across score"])
    assert p.axes == ["score", "position across score"] and p.data.Z.shape[1] == 2
    assert np.array_equal(p.data.Z, frame[p.axes].to_numpy())


@pytest.mark.parametrize("where", [
    {}, {"cutoff": 0.19, "interval": (0.17, 0.23)}, {"cutoff": 0.21, "interval": (0.18, 0.22)}])
def test_what_only_states_the_rule_is_not_compared(where):
    """Before: 8 of 8 places left out because "eligible jumps, too". The search finds the cutoff
    of a rule with exceptions a few rows off."""
    frame = table()
    score = frame.score
    frame["eligible"] = (score >= 0.2).astype(int)
    frame["told"] = np.where(score >= 0.2, "accepted", "refused")
    frame["grade"] = np.select([score >= 1, score >= 0.2, score >= -0.6], ["A", "B", "C"], "D")
    frame["log score"] = np.log(score + 9).round(6)
    frame["trait"] = 0.9 * score + 0.1 * np.random.default_rng(4).normal(size=len(score))
    p = pooled(frame, found(frame, also=["eligible", "told", "grade"], **where),
               others=["score", "log score"])
    assert p.by_rule == {"eligible": p.where, "told": p.where, "grade": p.where}
    assert p.recorded == ["score", "distance", "trait"] == p.alike and p.moved == []
    assert p.also == [(p.where, [])]
    assert p.along == [None]  # a logarithm of the score tells no places apart
    assert p.said_by_rule("income") == (
        f"eligible, told and grade only tell on which side of {p.where} a row lies, so nothing can "
        "be compared in them. If one of them is more than the rule, such as another benefit from "
        "the same point on, that may be what moves income.")
    plain = frame[["score", "distance", "trait", "grant", "income"]]
    assert pooled(plain).said_by_rule("y") is None


def test_columns_that_only_name_the_rows_are_not_compared():
    frame = table()
    frame["person id"] = np.arange(10_000, 10_000 + len(frame))
    frame["row"] = np.arange(1, len(frame) + 1)
    assert pooled(frame).recorded == ["score", "distance"]


def test_a_trait_of_a_person_does_not_follow_from_a_score_that_hardly_moves():
    """Neighbours along the score are then rows of one person, and agree in everything."""
    frame = table(600)
    frame["sex"] = np.random.default_rng(5).integers(0, 2, 600)
    frame = frame.loc[np.repeat(np.arange(600), 5)].reset_index(drop=True)
    frame["person"] = np.repeat([f"p{i}" for i in range(600)], 5)
    frame["score"] += np.random.default_rng(6).normal(size=3000) * 1e-4
    p = pooled(frame)
    assert "sex" in p.recorded and p.data.n == 600


@pytest.mark.parametrize("best", ["score", "size"])
def test_a_cutoff_between_schools_does_not_cost_the_pupils(best):
    """All pupils of a school lie at one size, so they are one observation there. With both
    cutoffs 140 of 6,000 rows were left, and no place had a clear jump."""
    frame, rng = table(6000), np.random.default_rng(7)
    sizes = np.exp(rng.normal(6, 0.5, 150)).round()
    frame["size"] = sizes[rng.integers(0, 150, len(frame))]
    designs = [found(frame), found(frame, "size", 400)]
    p = pooled(frame, *designs[::1 if best == "score" else -1], others=["score", "size"])
    assert [d.where for d in p.designs] == ["score = 0.2"] and p.data.n == 6000
    assert p.axes == ["score", "size"] and p.places("grant").n_places >= 3
    left = len(np.unique(frame["size"]))
    assert p.not_used == {"size = 400": "rows with the same size are one observation there, so "
                                        f"only {left} of 6,000 would count"}
    both = pooled(frame, *designs[1:], others=["score", "size"])
    assert both.data.n == left  # alone it is used, with what it has


def between(low=-0.6, high=0.8, n=4000):
    """A grant is likelier at scores from ``low`` to ``high``."""
    frame, rng = table(n), np.random.default_rng(8)
    inside = (frame.score >= low) & (frame.score < high)
    return frame.assign(grant=(np.where(inside, 1.2, -1.2) + rng.normal(size=n) > 0).astype(int))


def line(frame, at, normal=(1.0, 0.0), near=0.3):
    """A cutoff that the search saw only among the rows near one point, along a line."""
    vs = tuple(Variable(c, c, "numeric", frame[c].to_numpy()) for c in ("score", "distance"))
    away = np.stack([v.values for v in vs], axis=1) - [at, near]
    way, nan = np.array(normal) / np.linalg.norm(normal), float("nan")
    position = np.where(np.linalg.norm(away, axis=1) < 0.6, away @ way, nan)
    b = Boundary(position, 0.0, (-0.02, 0.02), (-0.01, 0.0), 30.0, 0.001, 0.001, False, 0.2, 0.8,
                 9.0, vs, way, np.ones(2), np.array([at, near]), p_corrected=0.0)
    return Design("grant", b, f"score = {at:g}, near distance = {near:g}", nan, (nan, nan), True,
                  len(frame), 0, RowJump(0.5, 1.0, 0.8, 1.25), None, {}, status="credible")


@pytest.mark.parametrize("line_first", [False, True])
def test_a_line_across_one_column_is_a_cutoff_in_that_column(line_first):
    """Two cutoffs in a column hide each other, and then the search sees one of them only beside a
    second column. Before, it was left out: "it goes along with score = 0.8 so closely that rows
    cannot be shared out between the two"."""
    frame = between()
    designs = [found(frame, cutoff=0.8), line(frame, -0.57, (1.0, 0.05))]
    p = pooled(frame, *designs[::-1 if line_first else 1])
    assert {d.where for d in p.designs} == {"score = 0.8", "score = −0.6"} and p.not_used == {}
    assert p.axes == ["score", "distance"]
    assert {e.cutoff for e in p.places("grant").experiments} == {0, 1}
    # the search has counted the rows near one point of the line, which says nothing of the others
    assert next(d for d in p.designs if d.where == "score = −0.6").sorting.passed is None


@pytest.mark.parametrize("line_first", [False, True])
def test_a_line_beside_a_known_cutoff_is_that_one_once_more(line_first):
    """As two cutoffs they would take each other's rows."""
    frame = between()
    designs = [found(frame, cutoff=0.8), line(frame, 0.72)]
    p = pooled(frame, *designs[::-1 if line_first else 1])
    assert [d.where for d in p.designs] == ["score = 0.8"]
    assert p.not_used == {"score = 0.72, near distance = 0.3": "it is score = 0.8 once more"}


def test_a_slanted_line_stays_one():
    frame = between()
    p = pooled(frame, line(frame, -0.6, (1.0, 0.3)))
    assert p.designs[0].running == ["score", "distance"] and p.n_axes == 1


def test_it_is_said_when_not_all_rows_are_used(monkeypatch):
    frame = table(800)
    assert pooled(frame).drawn == []
    five = frame.loc[np.repeat(frame.index, 5)].reset_index(names="person")
    assert pooled(five).drawn == ["Several rows belong together, like those of one person, so one "
                                  "of each was drawn at random: 800 of 4,000 rows."]
    monkeypatch.setattr("natex.dee.cutoffs.MOST_ROWS", 500)
    assert pooled(frame).drawn == ["To save time, 500 of 800 rows were drawn at random."]
