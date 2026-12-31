"""False alarms of single tests in tables without any effect.

Experiments (`natex sweep --assigned`), in six kinds of tables that are hard for a plain t-test:
very few pairs, whole villages with one setting, rare events, very skewed amounts, and sites with
unequal shares of treated rows. And rules that are in force for a while, in three kinds of panels.
Usage: uv run python benchmarks/run_test_calibration.py [tables per kind, default 2000]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from natex.sweep.did import adoption_effect
from natex.sweep.trial import compare

RULES = ("a rule for a while, independent years", "a rule for a while, years that carry on",
         "a rule for a while, outliers")
CASES = ("6 pairs", "15 pairs", "12 villages of 30", "rare events (1%)",
         "very skewed, 15 of 60", "3 sites, unequal shares", *RULES)


def for_a_while(case: str, rng: np.random.Generator) -> float:
    """12 to 39 units in 9 to 29 periods; 2 or more have the rule for one to five of them."""
    units, periods = int(rng.integers(12, 40)), int(rng.integers(9, 30))
    start = int(rng.integers(3, periods - 3))
    end = int(rng.integers(start + 1, min(start + 6, periods)))
    y = rng.standard_t(2.5, (units, periods)) if case == RULES[2] else (
        rng.normal(size=(units, periods)))
    if case == RULES[1]:
        for t in range(1, periods):
            y[:, t] += 0.8 * y[:, t - 1]
    y += rng.normal(0, 3, (units, 1)) + rng.normal(0, 1, (1, periods)).cumsum()
    on = np.zeros((units, periods))
    on[:rng.integers(2, units // 2), start:end] = 1
    unit, period = np.indices(on.shape)
    return adoption_effect(*(x.ravel() for x in (unit, period, on, y)), rng, permutations=99,
                           spells=True).p_value


def p_value(case: str, rng: np.random.Generator) -> float:
    if case in RULES:
        return for_a_while(case, rng)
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
