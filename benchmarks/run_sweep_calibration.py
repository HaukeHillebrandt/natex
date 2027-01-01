#!/usr/bin/env python
"""How often does ``natex sweep`` err on whole tables? The numbers of the method card.

Every world below makes a small table of the kind people have: a survey, dated
records, a panel, monthly series, a field that grows exponentially. Five worlds
contain curves, trends, groups, autocorrelation and missing values, but no break:
every finding there is a false alarm. So it is in a sixth one, where help went to those who
had a bad day. Eighteen more contain one planted break that the sweep has to find without being
told anything; two of them end again.

The unit is the TABLE, because that is what a user runs: the share of break-free
tables with at least one reported finding, and the share of tables in which the
planted break is reported at the right place.

    uv run python benchmarks/run_sweep_calibration.py --tables 100 --workers 4

writes ``benchmarks/out/sweep_calibration.csv`` (one row per table) and prints the
summary as a markdown table. About 5 seconds per table and CPU.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one process per table is faster than threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from natex.sweep.designs import natural  # noqa: E402
from natex.sweep.findings import Finding  # noqa: E402
from natex.sweep.runner import SweepResult, sweep  # noqa: E402

REPORTED = ("strong", "moderate")  # what the report shows as a finding


@dataclass(frozen=True)
class World:
    make: Callable[[np.random.Generator], pd.DataFrame]
    about: str
    hit: Callable[[Finding, float], bool] | None = None  # (finding, cutoff in the units of
    # the column) -> is this the planted break? None: there is nothing to find


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _ar(rng, n, rho):
    e = rng.normal(size=n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * e[i]
    return e


def _days(rng, n, start="2012-01-01", years=9.0, growth=0.0):
    """Dates over some years; ``growth`` is the log growth of the arrival rate per year."""
    u = rng.random(n)
    t = np.log1p(u * np.expm1(growth * years)) / growth if growth else u * years
    return pd.Timestamp(start) + pd.to_timedelta(np.sort(t) * 365.25, unit="D").round("D")


def _survey(rng, n=1200):
    age = rng.uniform(18, 85, n)
    income = np.exp(rng.normal(10.3, 0.6, n) + 0.01 * (age - 50) - 0.0004 * (age - 50) ** 2)
    test = np.clip(np.round(rng.normal(60, 14, n) - 0.1 * age), 0, 100)
    return pd.DataFrame({
        "age": np.round(age, 1), "income": np.round(income, 0), "test": test,
        "region": rng.choice(["North", "South", "East", "West"], n),
        "smoker": rng.random(n) < _sig(0.4 - 0.03 * (age - 40)),
        "insured": rng.random(n) < _sig((np.log(income) - 10.2) * 2),
        "blood_pressure": 105 + 0.5 * age + 4 * np.log(income / 3e4) + rng.normal(0, 12, n),
        "visits": rng.poisson(np.exp(0.2 + 0.02 * (age - 40))),
    })


def _records(rng, n=1500):
    day = _days(rng, n)
    t = np.asarray((day - day.min()).days) / 365.25
    kind = rng.choice(["A", "B", "C"], n, p=[0.5, 0.3, 0.2])
    drift = pd.Series(kind).map({"A": 0.10, "B": 0.25, "C": -0.05}).to_numpy()
    price = np.exp(4 + drift * t + 0.15 * np.sin(2 * np.pi * t) + rng.standard_t(5, n) * 0.4)
    return pd.DataFrame({
        "day": day, "kind": kind, "price": np.round(price, 2),
        "size": np.round(np.exp(rng.normal(3 + 0.05 * t, 0.5, n)), 1),
        "rating": np.clip(np.round(3.4 + 0.06 * t + rng.normal(0, 0.9, n)), 1, 5),
        "returned": rng.random(n) < _sig(-1.5 + 0.12 * t),
    })


def _panel(rng, units=30, periods=40, adopt=0, effect=0.0):
    rows = []
    common = np.cumsum(rng.normal(0, 0.15, periods))
    starts = rng.integers(12, 32, adopt)
    for i in range(units):
        t = np.arange(periods)
        base = rng.normal(0, 1) + rng.normal(0, 0.02) * t + common + _ar(rng, periods, 0.6)
        on = t >= starts[i] if i < adopt else np.zeros(periods, bool)
        rows.append(pd.DataFrame({
            "area": f"area {i + 1}", "quarter": pd.period_range("2010Q1", periods=periods, freq="Q")
            .to_timestamp(), "part": "coast" if i % 3 else "inland",
            "jobs": np.round(100 + 5 * (base + effect * on), 2),
            "wage": np.round(20 + 0.1 * t + rng.normal(0, 1) + 0.8 * _ar(rng, periods, 0.5), 2),
            "new_law": on.astype(int)}))
    out = pd.concat(rows, ignore_index=True)
    return out if adopt else out.drop(columns="new_law")


def _series(rng, periods=96):
    t = np.arange(periods)
    return pd.DataFrame({
        "month": pd.date_range("2013-01-01", periods=periods, freq="MS"),
        "sales": np.round(200 + 1.2 * t + 15 * _ar(rng, periods, 0.5), 1),
        "costs": np.round(120 + 0.004 * t**2 + 9 * _ar(rng, periods, 0.7), 1),
        "index": np.round(50 + np.cumsum(rng.normal(0, 1, periods)), 2),
        "staff": np.round(40 + 6 * _sig((t - 50) / 12) + 1.2 * _ar(rng, periods, 0.4), 1),
        "share": np.round(np.clip(0.4 + 0.05 * _ar(rng, periods, 0.6), 0, 1), 3),
    })


def _growing_field(rng, n=900):
    day = _days(rng, n, years=12.0, growth=0.35)
    t = np.asarray((day - day.min()).days) / 365.25
    country = rng.choice(["US", "China", "Other"], n, p=[0.5, 0.25, 0.25])
    slope = pd.Series(country).map({"US": 1.3, "China": 1.5, "Other": 1.0}).to_numpy()
    size = np.exp(12 + slope * t + rng.normal(0, 2.2, n))
    cost = np.exp(-9 + 0.9 * np.log(size) + rng.normal(0, 1.0, n))
    hidden = rng.random(n) < _sig(-3 + 0.35 * t)
    return pd.DataFrame({
        "published": day, "country": country,
        "company": rng.random(n) < _sig(-1.5 + 0.25 * t),
        "size": np.where(hidden, np.nan, size), "cost": np.where(hidden, np.nan, cost),
        "authors": rng.poisson(np.exp(1.2 + 0.08 * t)) + 1,
    })


def _scholarship(rng):
    df = _survey(rng)
    aid = rng.random(len(df)) < np.where(df["test"] >= 60, 0.85, 0.05)
    df["aid"] = aid
    df["later_pay"] = np.round(np.exp(3.2 + 0.006 * df["test"] + 0.45 * aid
                                      + rng.normal(0, 0.45, len(df))), 1)
    return df


def _regional_rule(rng):
    df = _survey(rng, 3000)
    entitled = (df["test"] >= 60) & (df["region"] == "North")
    df["aid"] = rng.random(len(df)) < np.where(entitled, 0.55, 0.15)
    return df


def _new_rule(rng):
    df = _records(rng)
    df.loc[df["day"] >= "2017-04-01", "size"] *= 1.6
    return df


def _one_kind_hit(rng):
    df = _records(rng)
    df.loc[(df["day"] >= "2017-04-01") & (df["kind"] == "B"), "price"] *= 1.7
    return df


def _adopters(rng):
    return _panel(rng, adopt=12, effect=1.2)


ALLIES = {"area 3", "area 7", "area 11", "area 14"}


def _allies(rng, units=16, periods=20):
    """Four areas change together in one year. No column says which, or that they belong
    together."""
    common = np.cumsum(rng.normal(0, 0.5, periods))
    rows = []
    for i in range(units):
        name = f"area {i + 1}"
        base = rng.normal(0, 3) + common + rng.normal(size=periods)
        base[11:] += 3 * (name in ALLIES)
        rows.append(pd.DataFrame({
            "area": name, "year": 2000 + np.arange(periods), "rate": np.round(50 + base, 2),
            "jobs": np.round(100 + rng.normal(0, 5) + 3 * _ar(rng, periods, 0.6), 1)}))
    return pd.concat(rows, ignore_index=True)


NEW_YEARS = ("2012-01-23", "2013-02-10", "2014-01-31", "2015-02-19", "2016-02-08", "2017-01-28",
             "2018-02-16", "2019-02-05", "2020-01-25")


def _holiday(rng):
    """One of three kinds of sales nearly stops in the week of the Chinese New Year."""
    df = _records(rng, 4000)
    since = df["day"].to_numpy()[:, None] - pd.to_datetime(list(NEW_YEARS)).to_numpy()
    days = since.astype("timedelta64[D]").astype(int)
    week = ((days >= 0) & (days < 7)).any(axis=1)
    return df[~(week & (df["kind"] == "B") & (rng.random(len(df)) < 0.85))].reset_index(drop=True)


def _schools(rng, n=1500):
    """Eight schools admit from a score of their own. Admission raises later pay."""
    df = pd.DataFrame({
        "school": rng.integers(0, 8, n),
        "score": np.round(np.clip(rng.normal(60, 15, n), 0, 100), 1),
        "distance": np.round(rng.gamma(2, 3, n), 1), "siblings": rng.poisson(1.2, n)})
    own, level = rng.permutation(np.arange(46, 78, 4)), rng.normal(0, 0.15, 8)
    admitted = df["score"].to_numpy() >= own[df["school"]]
    df["later_pay"] = np.round(
        np.exp(
            3 + 0.006 * df["score"] + level[df["school"]] + 0.25 * admitted + rng.normal(0, 0.45, n)
        ),
        1,
    )
    df["admitted"] = np.where(admitted, "yes", "no")
    df["school"] = "School " + pd.Series(list("ABCDEFGH"))[df["school"]].to_numpy()
    return df


def _old_and_poor(rng, recorded=True, n=2500):
    """Those of 65 or more with an income of at most 28,000 get a card, and see a doctor more
    often."""
    df = _survey(rng, n)
    card = (df["age"] >= 65) & (df["income"] <= 28_000)
    df["visits"] = rng.poisson(np.exp(0.2 + 0.02 * (df["age"] - 40) + np.log(1.7) * card))
    if recorded:
        df["card"] = card
    return df


def _old_and_poor_unrecorded(rng):
    return _old_and_poor(rng, recorded=False, n=4000)


def _tax_steps(rng, units=40, periods=20):
    """States change a tax up to three times, by half a point to three points, mostly upwards. Every
    point costs sales. Some also pass a law that does nothing."""
    common = np.cumsum(rng.normal(0, 0.3, periods))
    rows = []
    for i in range(units):
        tax, law = np.full(periods, rng.choice(np.arange(2.0, 8.5, 0.5))), np.zeros(periods, int)
        for start in rng.choice(np.arange(4, periods - 2), rng.integers(0, 4), replace=False):
            tax[start:] += rng.choice([-1.0, 0.5, 1.0, 2.0, 3.0])
        if i % 3 == 0:
            law[rng.integers(5, periods - 3):] = 1
        noise = rng.normal(0, 3) + rng.normal(0, 0.03) * np.arange(periods) + common
        rows.append(pd.DataFrame({
            "state": f"state {i + 1}", "year": 2000 + np.arange(periods), "tax": tax,
            "new_law": law,
            "sales": np.round(60 + noise + _ar(rng, periods, 0.6) - 0.6 * tax, 2),
            "shops": np.round(30 + rng.normal(0, 4) + 2 * _ar(rng, periods, 0.5), 1)}))
    return pd.concat(rows, ignore_index=True)


def _capped_benefit(rng, n=2500):
    """The unemployed get 40% of what they earned before, up to a cap, and stay longer the more they
    get."""
    df = _survey(rng, n).drop(columns=["visits", "insured"])
    earned = np.round(rng.uniform(800, 4000, n))
    df["earned"], df["benefit"] = earned, np.round(0.4 * np.minimum(earned, 2400), 1)
    df["weeks"] = np.round(6 + 0.0004 * earned + 0.02 * df["benefit"] + rng.normal(0, 3, n), 1)
    return df


def _wage_floor(rng, units=40, years=24):
    """A minimum wage for the whole country raises pay where many earn little."""
    low, common = rng.gamma(4, 5, units), np.cumsum(rng.normal(0, 0.15, years))
    bite, t, rows = (low - low.mean()) / low.std(), np.arange(years), []
    for i in range(units):
        pay = rng.normal(0, 1) - 0.4 * bite[i] + rng.normal(0, 0.02) * t + common + (
            _ar(rng, years, 0.6)) + bite[i] * (t >= 12)
        rows.append(pd.DataFrame({
            "county": f"county {i + 1}", "year": 1990 + t, "low paid": np.round(low[i], 1),
            "pay": np.round(15 + 0.3 * t + pay, 2), "rain": np.round(rng.gamma(9, 80, years)),
            "jobs": np.round(100 + rng.normal(0, 5) + 3 * _ar(rng, years, 0.6), 1)}))
    return pd.concat(rows, ignore_index=True)


def _dear_space(rng):
    """From one day on what is twice as large costs twice as much. Before, the size was free."""
    df = _records(rng)
    df.loc[df["day"] >= "2017-04-01", "price"] *= df["size"] / df["size"].median()
    return df.round({"price": 2})


def _larger_for_a_while(rng):
    df = _records(rng)
    df.loc[df["day"].between("2017-04-01", "2017-06-30"), "size"] *= 1.6
    return df


def _rush(rng):
    """Before a deadline twice as many sales as usual come on top of the others, in one month."""
    df, more = _records(rng), _records(rng, 3000)
    more = more[more["day"].dt.year == 2017]
    more = more.iloc[rng.permutation(len(more))[:rng.poisson(2 * len(df) / 108)]]
    april = pd.Timestamp("2017-04-01") + pd.to_timedelta(rng.integers(0, 30, len(more)), unit="D")
    return pd.concat([df, more.assign(day=april)]).sort_values(
        "day", kind="stable", ignore_index=True)


def _two_tests(rng, help=0.0, n=600):
    """A test in two years, side by side. Some pupils have lessons in between: those who did badly
    in the first test, be it by chance, or if the lessons ``help``, those who know little."""
    knows = rng.normal(50, 10, n)
    first = knows + rng.normal(0, 5, n)
    lessons = rng.random(n) < _sig((45 - (knows if help else first)) / 4)
    return pd.DataFrame({
        "pupil": [f"P{i:03d}" for i in range(n)], "class": rng.choice([*"abcdef"], n),
        "sex": rng.choice(["f", "m"], n), "brothers and sisters": rng.poisson(1.3, n),
        "minutes to school": np.round(rng.gamma(4, 5, n)), "lessons": np.where(
            lessons, "yes", "no"), "score 2021": np.round(first, 1),
        "score 2022": np.round(knows + 3 + help * lessons + rng.normal(0, 5, n), 1)})


def _lessons(rng):
    return _two_tests(rng, 5.0)


def _tax_notch(rng):
    df = _survey(rng, 2500)
    x = df["income"].to_numpy(float)
    near = (x > 40_000) & (x < 48_000) & (rng.random(len(x)) < 0.6)
    df["income"] = np.where(near, np.round(rng.uniform(38_000, 40_000, len(x))), x)
    return df


def _at_date(target: str, design: str):
    def hit(f: Finding, cutoff: float) -> bool:
        return (f.test.design in design and target in f.test.target
                and abs(cutoff - 2017.247) <= 2 / 12)  # dates are decimal years
    return hit


def _corner(f: Finding, cutoff: float) -> bool:
    """More visits from 65 on with a low income, or below 28,000 at a high age?"""
    group = re.fullmatch(r"(income <|age >)=? ([\d,.]+)", f.test.group or "")
    if group is None or "visits" not in f.test.target:
        return False
    limit = float(group[2].replace(",", ""))
    age, income = (cutoff, limit) if f.test.running == "age" else (limit, cutoff)
    return 62 <= age <= 68 and 0.8 <= income / 28_000 <= 1.25


def _until(target: str, design: str, end: float):
    """The same for a change that ended again, by its shape and both of its ends."""
    began = _at_date(target, design)
    return lambda f, c: f.test.kind == "spell" and began(f, c) and abs(f.test.end - end) <= 2 / 12


WORLDS = {
    "survey": World(_survey, "1,200 people, curved relations"),
    "records": World(_records, "1,500 dated sales, trends per kind, season, fat tails"),
    "panel": World(_panel, "30 areas over 40 quarters, common shocks, autocorrelation"),
    "series": World(_series, "5 monthly series over 8 years, one a random walk"),
    "growing field": World(_growing_field, "900 dated rows, exponential growth, values that go "
                                           "missing"),
    "score rule": World(_scholarship, "aid from 60 points raises later pay by 1 SD (fuzzy)",
                        lambda f, c: f.test.running == "test" and "later_pay" in f.test.target
                        and 57 <= c <= 61),
    "rule for one region": World(
        _regional_rule, "3,000 people, aid for 55% instead of 15% from 60 points in one of 4 "
                        "regions",
        lambda f, c: f.test.running == "test" and "aid" in f.test.target
        and f.test.group == "region = North" and 57 <= c <= 61),
    "new rule for all": World(_new_rule, "sizes jump by 60% (0.9 SD) one day",
                              _at_date("size", "its did")),
    "new rule for one kind": World(_one_kind_hit, "one of three kinds jumps by 70% (1 SD)",
                                   _at_date("price", "did its")),
    "adoption at own dates": World(_adopters, "12 of 30 areas adopt a law, +1.2 SD",
                                   lambda f, c: f.test.design == "policy"
                                   and "jobs" in f.test.target),
    "threshold": World(_tax_notch, "60% of the people just above 40,000 report just below",
                       lambda f, c: f.test.design == "density" and "income" in f.test.running
                       and abs(c / 40_000 - 1) < 0.04),
    "allies": World(_allies, "4 of 16 areas rise together by 3 SD, no column says which",
                    lambda f, c: "rate" in f.test.target and abs(c - 2011) <= 1
                    and set(re.findall(r"area \d+", f.test.group or "")) == ALLIES),
    "moving holiday": World(
        _holiday, "4,000 dated sales, one of three kinds stops at the Chinese New Year",
        lambda f, c: f.test.label == "Chinese New Year" and f.test.target.endswith("kind = B")),
    "cutoff of each school": World(
        _schools, "1,500 pupils, 8 schools admit from scores of their own: later pay +0.5 SD",
        lambda f, c: "later_pay" in f.test.target and (
            f.test.running == "score \u2212 cutoff by school") and f.test.group is None),
    "two conditions": World(
        _old_and_poor, "2,500 people, a card from 65 on with a low income: 70% more "
                       "visits", _corner),
    "two conditions, unrecorded": World(
        _old_and_poor_unrecorded, "4,000 people, the same without a column for the card", _corner),
    "tax in steps": World(_tax_steps, "40 states change a tax in steps, −0.6 SD for every point",
                          lambda f, c: f.test.design == "dose" and f.test.target == "sales"),
    "capped benefit": World(
        _capped_benefit, "a benefit of 40% of earlier pay stops rising at 2,400; +0.7 SD per 100",
        lambda f, c: f.test.running == "earned" and f.test.target == "weeks"
        and f.test.kind == "kink" and abs(c - 2400) < 50 and f.effect.per_unit is not None),
    "wage floor": World(
        _wage_floor, "40 counties over 24 years, from 2002 on pay rises by 1 SD more where 1 SD "
        "more people earn little", lambda f, c: f.test.design == "exposure" and abs(c - 2002) <= 1
        and (f.test.group, f.test.target) == ("low paid", "pay")),
    "dear space": World(
        _dear_space, "1,500 dated sales, from one day on twice the size costs twice as much",
        lambda f, c: f.test.design == "exposure" and abs(c - 2017.247) <= 2 / 12
        and {f.test.group, f.test.target} == {"size", "price"}),
    "for a while": World(_larger_for_a_while, "sizes are 60% larger (0.9 SD) for three months",
                         _until("size", "its did", 2017.496)),
    "rush": World(_rush, "three times as many sales as usual in one month",
                  _until("number of rows", "arrivals", 2017.329)),
    "a bad day": World(_two_tests, "600 pupils with a score of two years in two columns; lessons "
                       "that do nothing go to those who did badly in the first test"),
    "lessons": World(_lessons, "the same, but the lessons go to those who know little: +0.5 SD",
                     lambda f, c: f.test.design == "waves" and f.test.target == "score"
                     and "lessons" in f.test.group),
}


# the tables of a world depend on its place here: new worlds go last and leave the others alone
LATER = ("rule for one region", "allies", "moving holiday", "cutoff of each school",
         "two conditions", "two conditions, unrecorded", "tax in steps", "capped benefit",
         "wage floor", "dear space", "for a while", "rush", "a bad day", "lessons")
PLACES = [*sorted(WORLDS.keys() - set(LATER)), *LATER]


def _cutoff(out: SweepResult, f: Finding) -> float:
    return natural((f.table or out.table)[f.test.running], f.test.cutoff)


def one_table(task: tuple[str, int, int]) -> dict:
    name, seed, replicas = task
    world = WORLDS[name]
    data_rng, rng = np.random.default_rng([PLACES.index(name), seed]).spawn(2)
    out = sweep(world.make(data_rng), rng=rng, replicas=replicas)
    shown = [f for f in out.findings if f.grade in REPORTED]
    hits = [f for f in shown if world.hit is not None and world.hit(f, _cutoff(out, f))]
    return {"world": name, "seed": seed, "asked": out.asked, "reported": len(shown),
            "strong": sum(f.grade == "strong" for f in shown),
            "in one group": sum(f.test.design == "within" for f in shown), "found": bool(hits),
            "led": bool(shown and hits and shown[0] is hits[0]),
            "estimate": hits[0].effect.estimate if hits else np.nan,
            "headlines": " | ".join(f"[{f.grade}] {f.headline}" for f in shown)}


def summary(rows: pd.DataFrame) -> str:
    lines = ["| Kind | Contain | Tables | Questions each | With a reported finding "
             "| With a strong one | Planted break found | and leads the report |",
             "|---|---|---|---|---|---|---|---|"]
    for name, world in WORLDS.items():
        d = rows[rows["world"] == name]
        if d.empty:
            continue
        found = (f"{d['found'].mean():.0%} | {d['led'].mean():.0%}" if world.hit else "– | –")
        lines.append(f"| {name} | {world.about} | {len(d)} | {d['asked'].median():.0f} | "
                     f"{(d['reported'] > 0).mean():.0%} | {(d['strong'] > 0).mean():.0%} | "
                     f"{found} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=int, default=100, help="tables per world")
    ap.add_argument("--worlds", nargs="*", default=list(WORLDS), choices=list(WORLDS))
    ap.add_argument("--replicas", type=int, default=499)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0, help="first table")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    a = ap.parse_args()
    tasks = [(w, s, a.replicas) for s in range(a.seed, a.seed + a.tables) for w in a.worlds]
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "sweep_calibration.csv"
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(one_table, tasks):
            rows.append(row)
            if len(rows) % 20 == 0 or len(rows) == len(tasks):
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"{len(rows)} of {len(tasks)} tables", flush=True)
    print(summary(pd.DataFrame(rows)))
    print(f"\nevery table: {path}")


if __name__ == "__main__":
    main()
