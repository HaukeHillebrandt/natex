"""What DEE says about each place and each cutoff, and whether they agree."""

import numpy as np
import pytest
from scipy import stats

from natex.dee.cutoffs import agreement


def test_agreement_is_the_chance_of_such_a_spread_around_one_effect():
    same = [{"effect": 1.0, "se": 0.2}, {"effect": 1.1, "se": 0.2}, {"effect": 0.9, "se": 0.4}]
    assert agreement(same) > 0.8
    apart = [{"effect": 1.6, "se": 0.2}, {"effect": 0.8, "se": 0.2}]
    assert agreement(apart) == pytest.approx(2 * stats.norm.sf(0.8 / np.sqrt(0.08)))
    assert np.isnan(agreement(apart[:1]))  # one effect has nothing to agree with
    assert np.isnan(agreement([*apart[:1], {"effect": np.nan, "se": np.nan}]))
