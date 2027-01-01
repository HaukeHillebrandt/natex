"""False alarms of single tests in tables without any effect.

Experiments (`natex sweep --assigned`), in six kinds of tables that are hard for a plain t-test:
very few pairs, whole villages with one setting, rare events, very skewed amounts, and sites with
unequal shares of treated rows. Rules that are in force for a while, in three kinds of panels. The
search for units that change together, in five (a quarter of the tables: it is slower). Feasts
whose date moves, in three kinds of dated rows. And changes that last only for a while, in fourteen
kinds of series over ten years (half of the tables).
Usage: uv run python benchmarks/run_test_calibration.py [tables per kind, default 2000] [kind ...]
A kind is chosen by the beginning of its name: "a while" for all of the last fourteen.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from natex.sweep.columns import build_table
from natex.sweep.designs import plan, run_job
from natex.sweep.did import adoption_effect
from natex.sweep.feasts import FEASTS, around, calendars
from natex.sweep.subset import subset_break
from natex.sweep.trial import compare

RULES = ("a rule for a while, independent years", "a rule for a while, years that carry on",
         "a rule for a while, outliers")
TOGETHER = ("units, independent years", "units, years that carry on", "units, random walks",
            "units, three noisy years", "units, each with a jump at its own date")
MOONS = ("a feast, one row in two days", "a feast, rows that come in lots",
         "a feast, ever more rows")
WHILE = tuple(f"a while, {k}" for k in (
    "heavy tails", "very skewed", "months that carry on", "a random walk", "a season",
    "one jump that stays", "two jumps that stay", "one bend", "a slow hump",
    "20 rows a month, heavy tails", "one group, good and bad months", "ever more rows",
    "rows that come in lots", "rows that jump and stay"))
CASES = ("6 pairs", "15 pairs", "12 villages of 30", "rare events (1%)",
         "very skewed, 15 of 60", "3 sites, unequal shares", *RULES, *TOGETHER, *MOONS,
         *WHILE)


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


def together(case: str, rng: np.random.Generator) -> float:
    """16 units over 20 years. Is there a group of them that leaves the others at some date?"""
    units, periods = 16, 20
    y = rng.normal(size=(units, periods))
    if case == TOGETHER[1]:
        for t in range(1, periods):
            y[:, t] = 0.8 * y[:, t - 1] + 0.6 * y[:, t]
    elif case == TOGETHER[2]:
        y = y.cumsum(axis=1)
    elif case == TOGETHER[3]:
        y[:, 10:13] *= 4
    elif case == TOGETHER[4]:
        date = rng.integers(3, periods - 3, (units, 1))
        y += 4 * (np.arange(periods) >= date) * (rng.random((units, 1)) < 0.5)
    y += rng.normal(0, 3, (units, 1)) + rng.normal(0, 0.5, (1, periods)).cumsum()
    unit, period = np.indices(y.shape)
    return subset_break(period.ravel().astype(float), y.ravel(), unit.ravel(), rng).p_value


def feast(case: str, rng: np.random.Generator) -> float:
    """Dated rows over 13 years. Do they get more or fewer at one of four feasts?"""
    day = np.arange(16071, 20819)  # 2014 to 2026
    rate = np.linspace(0.2, 0.8, day.size) if case == MOONS[0] else (
        np.linspace(0.2, 0.8, day.size) if case == MOONS[1] else np.geomspace(0.05, 20, day.size))
    n = rng.poisson(rate)
    if case == MOONS[1]:  # three on an average day with rows, and now and then forty
        n = np.array([rng.geometric(1 / 3, k).sum() for k in n]) + 40 * (
            rng.random(day.size) < 0.002)
    rows = np.repeat(day, n).astype(float)
    when = calendars(FEASTS[int(rng.integers(len(FEASTS)))], rows, rng, 299)
    return around(rows, when).p_value


def ends_again(case: str, rng: np.random.Generator) -> float:
    """Ten years. Is a value, the gap between one group and the others, or the number of rows
    different for a while? Asked as the search asks it, with the season taken out first."""
    kind, t = case.removeprefix("a while, "), np.arange(120)
    month, place = pd.date_range("2012-01-01", periods=t.size, freq="MS"), rng.integers(20, 100)
    y, carries = rng.normal(size=t.size), rng.uniform(0.5, 0.9)
    if kind in ("months that carry on", "a random walk"):
        for i in range(1, t.size):
            y[i] += (1.0 if kind == "a random walk" else carries) * y[i - 1]
    values = {
        "heavy tails": lambda: rng.standard_t(3, t.size), "very skewed": lambda: np.exp(y),
        "months that carry on": lambda: y, "a random walk": lambda: y,
        "a season": lambda: y + 2 * np.sin(np.pi * t / 6) + 2 * (t % 12 == 11),
        "one jump that stays": lambda: y + 4 * (t >= place),
        "two jumps that stay": lambda: y + 3 * (t >= place / 2) + 3 * (t >= place),
        "one bend": lambda: y + 0.15 * np.clip(t - place, 0, None),
        "a slow hump": lambda: y + 4 * np.exp(-0.5 * ((t - place) / rng.uniform(10, 20)) ** 2)}
    if kind in values:
        df, design = pd.DataFrame({"month": month, "value": values[kind]()}), "its"
    else:
        rate = {"ever more rows": np.geomspace(5, 60, t.size),
                "rows that come in lots": rng.gamma(4, 5, t.size),
                "rows that jump and stay": np.where(t < place, 12, 30)}.get(
                    kind, np.full(t.size, 20.0))
        at = np.repeat(t, rng.poisson(rate))
        df, design = pd.DataFrame({"day": month[at] + pd.to_timedelta(
            rng.integers(0, 28, at.size), unit="D")}), "arrivals"
        if kind == "20 rows a month, heavy tails":
            df, design = df.assign(value=rng.standard_t(3, at.size)), "its"
        elif kind == "one group, good and bad months":
            group = rng.integers(0, 4, at.size)
            moves = 0.5 * rng.normal(size=(t.size, 4)) + 0.5 * y[:, None]
            df["value"], df["group"] = moves[at, group] + rng.normal(size=at.size), group
            df["group"] = df["group"].map(dict(enumerate("ABCD")))
            design = "did"
    table = build_table(df)
    job = plan(table, designs=[design], groups=["group = A"] if design == "did" else None)[0]
    return next(q.p_value for q in run_job(table, job, rng) if q.kind == "spell")


def p_value(case: str, rng: np.random.Generator) -> float:
    for cases, test in ((RULES, for_a_while), (TOGETHER, together), (MOONS, feast),
                        (WHILE, ends_again)):
        if case in cases:
            return test(case, rng)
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
    chosen = [c for c in CASES if not sys.argv[2:] or c.startswith(tuple(sys.argv[2:]))]
    parts = {c: 16 if c in TOGETHER else 8 if c in WHILE else 4 for c in chosen}
    got: dict[str, list[float]] = {}
    with ProcessPoolExecutor(2) as pool:
        for case, p in pool.map(run, [(c, s, n // parts[c]) for c in chosen for s in range(4)]):
            got.setdefault(case, []).extend(p)
    print("| Tables without an effect | tables | p ≤ .05 | p ≤ .01 |\n|---|---|---|---|")
    for case, p in got.items():  # a question without an answer is no false alarm
        q = np.nan_to_num(np.array(p), nan=1.0)
        print(f"| {case} | {q.size:,} | {100 * (q <= 0.05).mean():.1f}% | "
              f"{100 * (q <= 0.01).mean():.1f}% |")
