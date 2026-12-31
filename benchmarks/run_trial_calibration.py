"""False alarms of experiments (`natex sweep --assigned`) in tables without any effect.

Six kinds of tables that are hard for a plain t-test: very few pairs, whole villages with one
setting, rare events, very skewed amounts, and sites with unequal shares of treated rows.
Usage: uv run python benchmarks/run_trial_calibration.py [tables per kind, default 2000]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from natex.sweep.trial import compare

CASES = ("6 pairs", "15 pairs", "12 villages of 30", "rare events (1%)",
         "very skewed, 15 of 60", "3 sites, unequal shares")


def p_value(case: str, rng: np.random.Generator) -> float:
    block = cluster = None
    if case in ("15 pairs", "6 pairs"):
        k = 15 if case == "15 pairs" else 6
        block, on = np.repeat(np.arange(k), 2), np.tile([0.0, 1.0], k)
        y = np.repeat(rng.normal(0, 5, k), 2) + rng.standard_t(3, 2 * k)
    elif case == "12 villages of 30":
        cluster = np.repeat(np.arange(12), 30)
        on = np.repeat(rng.permutation(np.arange(12) % 2), 30).astype(float)
        y = rng.normal(size=12)[cluster] + rng.normal(size=360)
    elif case == "rare events (1%)":
        on = rng.permutation(np.arange(400) % 2).astype(float)
        y = (rng.random(400) < 0.01).astype(float)
    elif case == "very skewed, 15 of 60":
        on = (rng.permutation(60) < 15).astype(float)
        y = np.exp(rng.normal(0, 1.5, 60))
    else:
        block = np.repeat(np.arange(3), 40)
        on = (rng.random(120) < np.array([0.3, 0.5, 0.7])[block]).astype(float)
        y = 3.0 * block + rng.normal(size=120)
    return compare(y, on, rng, block=block, cluster=cluster).p_value


def run(args: tuple[str, int, int]) -> tuple[str, list[float]]:
    case, seed, n = args
    rng = np.random.default_rng([seed, CASES.index(case)])
    return case, [p_value(case, rng) for _ in range(n)]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    got: dict[str, list[float]] = {}
    with ProcessPoolExecutor(2) as pool:
        for case, p in pool.map(run, [(c, s, n // 4) for c in CASES for s in range(4)]):
            got.setdefault(case, []).extend(p)
    print("| Tables without an effect | p ≤ .05 | p ≤ .01 |\n|---|---|---|")
    for case, p in got.items():  # a question without an answer is no false alarm
        q = np.nan_to_num(np.array(p), nan=1.0)
        print(f"| {case} | {100 * (q <= 0.05).mean():.1f}% | {100 * (q <= 0.01).mean():.1f}% |")
