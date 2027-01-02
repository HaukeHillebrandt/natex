"""Two laws that the same units pass some years apart, and one law seen from several sides."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep


def _two_laws(seed=0, first=-2.0, second=-3.0, lag=(2, 7), states=40, years=24, movers=24):
    """24 of 40 states pass a law on belts, and some years later one on drinks."""
    rng = np.random.default_rng(seed)
    belt, drink = np.zeros((2, states, years), dtype=int)
    for i in range(movers):
        start = int(rng.integers(5, 14))
        belt[i, start:] = 1
        drink[i, start + int(rng.integers(*lag)):] = 1
    y = (rng.normal(50, 3, states)[:, None] + rng.normal(0, 0.5, years).cumsum()
         + rng.normal(size=(states, years)) + first * belt + second * drink)
    u, t = (x.ravel() for x in np.indices(y.shape))
    return pd.DataFrame({"state": [f"S{i:02d}" for i in rng.permutation(states)[u]],
                         "year": 1990 + t, "beltlaw": belt.ravel(), "drinklaw": drink.ravel(),
                         "deaths": y.ravel().round(2)})


@pytest.mark.parametrize("first, second", [(-2.0, -3.0), (-3.0, 3.0)])
def test_each_of_two_laws_is_told_without_what_the_other_one_did(first, second):
    """Each got a part of the other one's effect: about -4 both, in twenty such tables, instead of
    -2 and -3."""
    found = sweep(_two_laws(0, first, second), replicas=199, rng=np.random.default_rng(0)).findings
    size = {f.test.group: f.effect.estimate for f in found if f.test.design == "policy"}
    assert size == {"beltlaw": pytest.approx(first, abs=0.5),
                    "drinklaw": pytest.approx(second, abs=0.5)}
    lead = next(f for f in found if f.test.group == "beltlaw")
    assert "Drinklaw switches on in 24 of these units as well, at most 6 years earlier or later: " \
        "what that did is taken out here." in lead.sentence


def test_a_law_without_an_effect_of_its_own_gets_none_from_the_other():
    found = sweep(_two_laws(2, -3.0, 0.0), replicas=199, rng=np.random.default_rng(2)).findings
    assert {f.test.group for f in found if f.grade != "weak"} == {"beltlaw"}
