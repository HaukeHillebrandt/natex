"""Split a table into rows for discovery and rows for estimation.

The cleanest guarantee after a search (audit section 3), at the price of half the rows. The
caller decides: ``natex instruments`` splits, ``natex discover`` does not.
"""

from __future__ import annotations

import numpy as np


def honest_split(n: int, frac_discovery: float = 0.5, rng: np.random.Generator | None = None):
    if rng is None:
        raise ValueError("pass an explicit numpy Generator")
    perm = rng.permutation(n)
    cut = int(round(frac_discovery * n))
    return np.sort(perm[:cut]), np.sort(perm[cut:])
