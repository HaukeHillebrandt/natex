"""How often does the 95% interval of a date or a cutoff hold the true one, and how wide is it?

`natex sweep` is asked about one outcome and not told when it changes. The tables: 30 towns over 22
years, with levels and growth of their own, where seven towns or all of them jump; new people every
year; twelve shops over 300 days on which the weather moves all of them; customers that come at a
time of their own. In the shops the change also ends again after 45 days. One series of 900 days in
which every day takes after the day before (an autocorrelation of 0.6), with a change that lasts or
ends after 90 days. And cutoffs along what is measured: a score, ages in years, amounts that are
written with two digits, such amounts in papers with several rows that are alike, and incomes with
a few far out; last, a score from which on there are more rows. Counted are the tables in which the
change is clear (p at most 0.01), for the others get no place.
Usage: uv run python benchmarks/run_date_coverage.py [tables per kind, default 100] [design]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from natex.sweep.columns import build_table
from natex.sweep.designs import ROWS, Job, run_job
from natex.sweep.runner import _in_units

KINDS = {  # design, kind of change, first time or value with the change, its size
    "seven of 30 towns jump, 22 years": ("did", "jump", 12, 9.0),
    "all 30 towns jump, 22 years": ("its", "jump", 12, 5.0),
    "new people every year, a third of them jump": ("did", "jump", 12, 8.0),
    "four of 12 shops jump, 300 days with weather": ("did", "jump", 170, 6.0),
    "all 12 shops jump, 300 days": ("its", "jump", 170, 5.0),
    "customers with a time of their own, a third jump": ("did", "jump", 170, 8.0),
    "four of 12 shops change for 45 days": ("did", "spell", 170, 6.0),
    "all 12 shops change for 45 days": ("its", "spell", 170, 5.0),
    "a series that carries on, 900 days": ("its", "jump", 520, 1.6),
    "such a series changes for 90 days": ("its", "spell", 520, 2.0),
    "a score of 57.3 or more, 600 rows": ("rd", "jump", 57.3, 1.0),
    "65 years or older, 2,000 rows": ("rd", "jump", 65, 0.5),
    "an amount of 60 million or more, 400 rows": ("rd", "jump", 6e7, 1.5),
    "the same, in 130 papers with rows that are alike": ("rd", "jump", 6e7, 1.5),
    "an income of 30,000 or more, 800 rows": ("rd", "jump", 3e4, 0.8),
    "1.6 times as many rows from 57.3 on, 2,000 rows": ("density", "jump", 57.3, 1.6),
}


def measured(name: str, rng: np.random.Generator) -> pd.DataFrame:
    design, _, since, size = KINDS[name]
    if design == "density":
        low = rng.random(2000) < since / (since + (100 - since) * size)
        x = np.where(low, rng.uniform(0, since, 2000), rng.uniform(since, 100, 2000))
        return pd.DataFrame({"place": x})
    if since == 57.3:
        x = rng.uniform(0, 100, 600)
        y = 0.01 * x + rng.normal(0, 1, x.size)
    elif since == 65:
        x = rng.integers(18, 81, 2000).astype(float)
        y = 0.01 * x + rng.normal(0, 1, x.size)
    elif since == 3e4:
        x = np.round(rng.lognormal(10, 0.7, 800), -2)
        y = 0.7 * rng.standard_t(3, x.size)
    else:
        paper = rng.integers(0, 130, 400) if "papers" in name else np.arange(400)
        alike = 0.6 * ("papers" in name)  # of the noise, and a spread of 15% within a paper
        x = np.exp(rng.normal(18, 2, 400)[paper] + rng.normal(0, 0.25 * alike, 400))
        x = np.array([float(f"{v:.1e}") for v in x])
        y = (-0.1 * np.log(x) + alike * rng.normal(0, 1, 400)[paper]
             + np.sqrt(1 - alike**2) * rng.normal(0, 1, 400))
    return pd.DataFrame({"place": x, "y": y + size * (x >= since)})


def table(name: str, rng: np.random.Generator) -> pd.DataFrame:
    design, kind, since, size = KINDS[name]
    if design in ("rd", "density"):
        return measured(name, rng)
    if "such" in name or "carries on" in name:
        t = np.arange(900)
        changed = (t >= since) & (kind == "jump" or t < since + 90)
        return pd.DataFrame({"time": t, "y": lfilter([1], [1, -0.6], rng.normal(size=900))
                             + size * changed})
    if name.startswith(("new people", "customers")):
        n = 1320 if name.startswith("new") else 3000
        t = rng.integers(0, 22, n) if name.startswith("new") else rng.uniform(0, 300, n)
        own = rng.random(n) < 1 / 3
        y = 100 + 5 * own + size * (own & (t >= since)) + rng.normal(0, 10, n)
        return pd.DataFrame({"time": t, "own": np.where(own, "yes", "no"), "y": y})
    units, some, times = (30, 7, 22) if "towns" in name else (12, 4, 300)
    unit, t = np.repeat(np.arange(units), times), np.tile(np.arange(times), units)
    weather = rng.normal(0, 8, times) * ("weather" in name)
    changed = (t >= since) & (kind == "jump" or t < since + 45)
    y = (rng.normal(100, 20, units)[unit] + rng.normal(0, 0.1, units)[unit] * t * (times < 100)
         + weather[t] + size * (changed & ((unit < some) | (design == "its")))
         + rng.normal(0, 5, t.size))
    d = pd.DataFrame({"unit": [f"No {k:02d}" for k in unit], "time": t, "y": y})
    return d if design == "its" else d.assign(own=np.where(unit < some, "yes", "no"))


def one(job: tuple[str, int]) -> tuple | None:
    name, seed = job
    design, kind, since, _ = KINDS[name]
    rng = np.random.default_rng([seed, list(KINDS).index(name)])
    along, target = "time" if design in ("its", "did") else "place", (
        ROWS if design == "density" else "y")
    asked = Job(design, along, (target,), group="own" if design == "did" else None, only=(kind,))
    built = build_table(table(name, rng))
    found = [t for t in run_job(built, asked, rng, replicas=99)
             if t.kind == kind and t.p_value <= 0.01]
    if not found:
        return None
    low, high, at = _in_units(built, along, [*found[0].cutoff_ci, found[0].cutoff])
    return low < since * (1 + 1e-9) and since <= high * (1 + 1e-9), high - low, abs(at - since)


def main() -> None:
    n, only = int(sys.argv[1]) if len(sys.argv) > 1 else 100, sys.argv[2:]
    print("| table | clear | the interval holds the place | its width (median) | the place itself "
          "is off by (median) |\n|---|---|---|---|---|")
    with ProcessPoolExecutor() as pool:
        for name in [k for k, (design, *_) in KINDS.items() if design in (only or [design])]:
            out = [r for r in pool.map(one, [(name, i) for i in range(n)]) if r is not None]
            holds, width, off = np.array(out, dtype=float).T
            print(f"| {name} | {len(out)} of {n} | {holds.mean():.0%} | {np.median(width):.3g} "
                  f"| {np.median(off):.2g} |", flush=True)


if __name__ == "__main__":
    main()
