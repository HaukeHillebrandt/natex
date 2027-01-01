"""How often does the 95% interval of a date hold the true one, and how wide is it?

`natex sweep` is asked about one outcome and not told when it changes. The tables: 30 towns over 22
years, with levels and growth of their own, where seven towns or all of them jump; new people every
year; twelve shops over 300 days on which the weather moves all of them; customers that come at a
time of their own. In the shops the change also ends again after 45 days. Counted are the tables in
which the change is clear (p at most 0.01), for the others get no date.
Usage: uv run python benchmarks/run_date_coverage.py [tables per kind, default 100]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job

KINDS = {  # design, kind of change, first time of the change, its size
    "seven of 30 towns jump, 22 years": ("did", "jump", 12, 9.0),
    "all 30 towns jump, 22 years": ("its", "jump", 12, 5.0),
    "new people every year, a third of them jump": ("did", "jump", 12, 8.0),
    "four of 12 shops jump, 300 days with weather": ("did", "jump", 170, 6.0),
    "all 12 shops jump, 300 days": ("its", "jump", 170, 5.0),
    "customers with a time of their own, a third jump": ("did", "jump", 170, 8.0),
    "four of 12 shops change for 45 days": ("did", "spell", 170, 6.0),
    "all 12 shops change for 45 days": ("its", "spell", 170, 5.0),
}


def table(name: str, rng: np.random.Generator) -> pd.DataFrame:
    design, kind, since, size = KINDS[name]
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
    asked = Job(design, "time", ("y",), group="own" if design == "did" else None, only=(kind,))
    found = [t for t in run_job(build_table(table(name, rng)), asked, rng, replicas=99)
             if t.kind == kind and t.p_value <= 0.01]
    if not found:
        return None
    low, high = found[0].cutoff_ci
    return low < since <= high, high - low, abs(found[0].cutoff - since)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print("| table | clear | the interval holds the date | its width (median) | the date itself is "
          "off by (median) |\n|---|---|---|---|---|")
    with ProcessPoolExecutor() as pool:
        for name in KINDS:
            out = [r for r in pool.map(one, [(name, i) for i in range(n)]) if r is not None]
            holds, width, off = np.array(out, dtype=float).T
            print(f"| {name} | {len(out)} of {n} | {holds.mean():.0%} | {np.median(width):.3g} "
                  f"| {np.median(off):.2g} |", flush=True)


if __name__ == "__main__":
    main()
