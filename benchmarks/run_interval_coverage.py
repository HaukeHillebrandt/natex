"""How often do the 95% intervals of `natex sweep` hold the truth along time?

A change of known size is put into a series of 16, 30, 60 or 120 periods, in the middle or at four
fifths of it. The noise of one period has a standard deviation of one on top of what is left of the
last one: nothing, half of it, 80% or 95%. The course below it is level, a slope, a bow, a wave or a
gap that closes. What is measured are the sizes that a finding prints: a step in a single series, a
step or a bend of the gap between two groups, and a change that ends again. The change is four
times the noise (a bend: a quarter of it per period), and the date is known, so what is asked is
only whether the interval is as wide as it has to be.
Usage: uv run python benchmarks/run_interval_coverage.py [series per setting, default 100]
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from natex.sweep.did import group_break
from natex.sweep.local import measure
from natex.sweep.spells import Course, spell_size

KINDS = ("a step in a series", "a step of a gap", "a bend of a gap", "a change that ends again")
PERIODS, LEFT, PLACES = (16, 30, 60, 120), (0.0, 0.5, 0.8, 0.95), (0.5, 0.8)
COURSES = {
    "level": lambda u: 0 * u,
    "slope": lambda u: 5 * u,
    "bow": lambda u: 6 * (2 * u - 1) ** 2,
    "wave": lambda u: 3 * np.sin(2 * np.pi * u),
    "closing": lambda u: 8 * np.exp(-3 * u),
}


def interval(kind: str, y: np.ndarray, at: int, end: int, rng: np.random.Generator):
    """The change put into ``y``, and the interval that is printed for it."""
    t = np.arange(y.size, dtype=float)
    if kind == KINDS[3]:
        inside = (t >= at) & (t < end)
        return 4.0, spell_size(
            Course(t, y + 4 * inside, np.ones(t.size), inside), cautious=True).ci
    if kind == KINDS[0]:
        return 4.0, measure(t, y + 4 * (t >= at), float(at), "jump", rng, serial=True).ci
    size, what = (4.0, "jump") if kind == KINDS[1] else (0.25, "kink")
    y = y + size * (t >= at if what == "jump" else np.clip(t - at, 0, None))
    found = group_break(np.r_[t, t], np.r_[y, 0 * y], np.repeat([1.0, 0.0], t.size), rng,
                        kinds=(what,), replicas=1, at=float(at))
    return size, found.effect(what, float(at)).ci


def setting(job: tuple) -> dict:
    kind, n, left, place, course, tables = job
    at = int(n * place)
    end = min(at + max(3, n // 10), n - 3)
    out = []
    for i in range(tables):
        rng = np.random.default_rng([i, *(list(x).index(v) for x, v in (
            (PERIODS, n), (LEFT, left), (PLACES, place), (COURSES, course)))])
        noise = lfilter([1.0], [1.0, -left], rng.normal(size=n + 100))[100:]
        size, (low, high) = interval(kind, COURSES[course](np.arange(n) / n) + noise, at, end, rng)
        if np.isfinite(high - low):
            out.append((low <= size <= high, high - low, low > 0))
    holds, width, clear = np.array(out, dtype=float).T if out else np.full((3, 1), np.nan)
    return dict(kind=kind, periods=n, left=left, place=place, course=course, answers=len(out),
                holds=holds.mean(), width=np.median(width), clear=clear.mean())


def main() -> None:
    tables = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    jobs = [(*j, tables) for j in product(KINDS, PERIODS, LEFT, PLACES, COURSES)]
    with ProcessPoolExecutor() as pool:
        d = pd.DataFrame(pool.map(setting, jobs, chunksize=4))
    straight = d["course"].isin(["level", "slope"])
    print("| change | left of the last period | holds the truth, straight course | curved course "
          "| worst setting | width | excludes zero |\n|---|---|---|---|---|---|---|")
    for (kind, left), g in d.groupby(["kind", "left"], sort=False):
        bad = g.loc[g["holds"].idxmin()]
        print(f"| {kind} | {left:.0%} | {g['holds'][straight].mean():.1%} "
              f"| {g['holds'][~straight].mean():.1%} | {bad['holds']:.0%} ({bad['periods']} "
              f"periods, {bad['course']}, at {bad['place']:.0%}) | {g['width'].median():.1f} "
              f"| {g['clear'].mean():.0%} |")
    for kind, g in d.groupby("kind", sort=False):
        print(f"{kind}: {g['answers'].sum():,} series, {g['holds'][straight].mean():.1%} on a "
              f"straight and {g['holds'][~straight].mean():.1%} on a curved course")


if __name__ == "__main__":
    main()
