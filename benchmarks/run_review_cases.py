#!/usr/bin/env python
"""The failures that a review of natex 0.3 found, replayed through the whole survey.

Every case is a small made-up table of which the truth is known: a rule that gives a grant,
a policy that some states adopt, or nothing at all. The script runs ``natex survey`` on fresh
draws of it and counts how often the answer is the one named in the case. Twenty-six of the
42 cases hold an effect that should be found, sixteen hold none and should stay quiet.

    uv run python benchmarks/run_review_cases.py --workers 4 --out benchmarks/out/now.json
    uv run python benchmarks/run_review_cases.py --show benchmarks/out/before.json \
        benchmarks/out/now.json

To run it on another version of natex, put the ``src`` folder of that version first in
``PYTHONPATH``. A version that does not say where it found something is taken at its word.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import tempfile
import time
import traceback
import zlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.modules["matplotlib"] = None  # no figures: only the answers are counted here

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

USABLE = ("credible", "design")
Table = tuple[pd.DataFrame, dict]  # the table, and what is declared about it


@dataclass(frozen=True)
class Case:
    area: str
    says: str  # what is counted, as a sentence about the table
    right: bool  # should the survey say it?
    make: Callable[[np.random.Generator], Table]
    said: Callable[[object], bool]
    runs: int = 12
    search: bool = False  # does the answer come from the search instead of a method?


# ---------------------------------------------------------------------------------------
# reading an answer
# ---------------------------------------------------------------------------------------


def status(family: str, *wanted: str) -> Callable:
    return lambda r: r.families[family].status in (wanted or ("credible",))


def measured(family: str, truth: float, tol: float, *names: str) -> Callable:
    """Is the number close to the truth, whatever the verdict?"""
    return lambda r: abs(number(r, family, *names) - truth) <= tol


def number(r, family: str, *names: str) -> float:
    values = r.families[family].key_numbers
    return float(next((values[n] for n in names if values.get(n) is not None), np.nan))


def cutoff(treatment: str, running: str, at: float, tol: float, moved: str | None = None,
           truth: float | None = None):
    """Does the discontinuity family report this treatment, at this place? With ``moved`` also
    this outcome: that it clearly moved, or that its interval contains the ``truth``."""

    def tells(o: dict) -> bool:
        return o["outcome"] == moved and (
            o["moved"] if truth is None else o["low"] <= truth <= o["high"])

    def said(r) -> bool:
        f = r.families["rdd"]
        if f.status not in USABLE:
            return False
        designs = f.diagnostics.get("designs")
        if designs is None:  # version 0.3 names the best configuration but not the place
            best = f.diagnostics.get("best_candidate") or {}
            told = f.diagnostics.get("effects_by_outcome") or {}
            return (best.get("treatment") == treatment and list(best.get("forcing")) == [running]
                    and (moved is None or moved in told))
        return any(d["status"] in USABLE and d["treatment"] == treatment
                   and d["running"] == [running] and abs(d["cutoff"] - at) <= tol
                   and (moved is None or any(map(tells, d["outcomes"]))) for d in designs)

    return said


def effect(family: str, truth: float, tol: float, *names: str) -> Callable:
    """Is the family's verdict credible, with a number close to the truth?"""

    def said(r) -> bool:
        return (r.families[family].status == "credible"
                and abs(number(r, family, *names) - truth) <= tol)

    return said


def finding(design: str, target: str, near: tuple[float, float]) -> Callable:
    """Does the search report a change of this column at this place?"""

    def said(r) -> bool:
        for f in (getattr(r, "found", None) or []):
            t = f.test
            if t.design in design.split("|") and t.target == target and (
                    near[0] <= t.cutoff <= near[1]):
                return True
        return False

    return said


# ---------------------------------------------------------------------------------------
# tables with and without a cutoff
# ---------------------------------------------------------------------------------------


def scholarship(rng, n=400, effect=1.5, decimals=2, **extra) -> pd.DataFrame:
    """A grant from 70 points on that raises the grades by ``effect`` standard deviations."""
    score = rng.uniform(40, 100, n).round(decimals)
    grant = (score >= 70).astype(int)
    return pd.DataFrame({
        "age": rng.normal(18.5, 1, n).round(2), "scholarship": grant, "score": score,
        "gpa": (2 + 0.012 * (score - 70) + 0.5 * effect * grant
                + rng.normal(0, 0.5, n)).round(2)} | extra)


def noise(rng) -> Table:
    n = 150
    return pd.DataFrame({**{f"answer_{i}": rng.integers(0, 2, n) for i in range(3)},
                         **{f"measure_{i}": rng.normal(size=n).round(3) for i in range(3)}}), {}


def hump(rng) -> Table:
    n = 400
    age = rng.uniform(18, 80, n)
    ill = rng.random(n) < 0.1 + 0.8 * np.exp(-((age - 45) ** 2) / 98)
    return pd.DataFrame({"age": age.round(1), "member": ill.astype(int),
                         "income": rng.normal(30, 5, n).round(1)}), {}


def trial(rng) -> Table:
    n = 400
    treated, base = rng.integers(0, 2, n), rng.lognormal(3, 0.8, n)
    revenue = base * np.exp(1.2 * treated + rng.normal(0, 0.3, n))
    return pd.DataFrame({"baseline": base.round(2), "treated": treated,
                         "revenue": revenue.round(2)}), {}


def sorted_trial(rng) -> Table:
    n = 200
    treated = np.repeat([0, 1], n // 2)
    return pd.DataFrame({"participant_id": np.arange(1001, 1001 + n), "treated": treated,
                         "outcome": (0.8 * treated + rng.normal(size=n)).round(3)}), {}


def schools(rng) -> Table:
    k, m = 24, 10
    return pd.DataFrame({
        "school_size": np.repeat(rng.integers(100, 1500, k), m),
        "programme": np.repeat(rng.integers(0, 2, k), m),
        "grade": (np.repeat(rng.normal(0, 0.5, k), m) + rng.normal(size=k * m)).round(3)}), {}


def grades(rng) -> Table:
    return scholarship(rng, n=300, effect=3), {}


def words(rng) -> Table:
    df = scholarship(rng)
    return df.assign(scholarship=df.scholarship.map({0: "No", 1: "Yes"})), {}


def named_like_time(rng) -> Table:
    return scholarship(rng).rename(columns={"score": "yearly_income"}), {}


def with_text(rng) -> Table:
    df = scholarship(rng)
    n = len(df)
    df.insert(0, "email", [f"person{i}@example.org" for i in rng.permutation(n)])
    for i in range(2):
        df[f"side_note_{i}"] = np.where(rng.random(n) < 0.45, np.nan, rng.normal(size=n).round(2))
    return df, {}


def with_amount(rng) -> Table:
    df = scholarship(rng)
    amount = np.where(df.scholarship == 1, rng.normal(5000, 800, len(df)).round(0), 0)
    return df.assign(amount=amount, arm=np.where(df.scholarship == 1, "funded", "control")), {}


def whole_points(rng) -> Table:
    return scholarship(rng, n=1500, decimals=0), {}


def gradual(rng) -> Table:
    n = 2000
    points = rng.uniform(0, 100, n).round(1)
    aid = rng.random(n) < np.where(points >= 50, 0.65, 0.35)
    return pd.DataFrame({"points": points, "aid": aid.astype(int),
                         "wage": (10 + 0.02 * points + 3 * aid + rng.normal(0, 2, n)).round(2),
                         }), {}


def beside_a_recode(rng) -> Table:
    n = 400
    age, income = rng.uniform(30, 90, n).round(1), rng.uniform(0, 60, n).round(1)
    subsidy = rng.random(n) < np.where(income < 30, 0.9, 0.1)
    return pd.DataFrame({
        "age": age, "is_senior": (age >= 65).astype(int), "income": income,
        "subsidy": subsidy.astype(int),
        "savings": (5 + 0.05 * income + 4 * subsidy + rng.normal(0, 2, n)).round(2)}), {}


def take_up(rng) -> Table:
    df = scholarship(rng, n=600, effect=0)
    enrolled = rng.random(len(df)) < np.where(df.scholarship == 1, 0.75, 0.1)
    return df.rename(columns={"scholarship": "eligible"}).assign(
        enrolled=enrolled.astype(int), gpa=(df.gpa + 1.5 * enrolled).round(2)), {}


def graduates(rng) -> Table:
    df = scholarship(rng, n=600, effect=0).drop(columns="gpa")
    return df.assign(graduated=(rng.random(len(df)) < 0.3 + 0.4 * df.scholarship).astype(int)), {}


def pushed_across(rng) -> Table:
    n = 1000
    score = rng.uniform(40, 100, n)
    move = (score >= 66) & (score < 70) & (rng.random(n) < 0.6)
    score[move] = 70 + rng.uniform(0, 1.5, move.sum())
    grant = (score >= 70).astype(int)
    return pd.DataFrame({"score": score.round(2), "scholarship": grant,
                         "gpa": (2 + move * 0.8 + rng.normal(0, 0.5, n)).round(2)}), {}


# ---------------------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------------------


def states(rng, k=24, years=20, treated=8, start=2012, effect=5.0, noise=1.0, trend=0.0,
           roughness=0.0) -> pd.DataFrame:
    """States by year; the first ``treated`` take up a law in ``start`` (or in different years)."""
    year = np.arange(2000, 2000 + years)
    starts = np.broadcast_to(np.asarray(start), treated)
    law = np.zeros((k, years), dtype=int)
    for i, s in enumerate(starts):
        law[i, year >= s] = 1
    shock = rng.normal(0, noise, (k, years))
    for j in range(1, years):
        shock[:, j] += roughness * shock[:, j - 1]
    y = (50 + rng.normal(0, 4, k)[:, None] + np.cumsum(rng.normal(0, 0.5, years)) + shock
         + effect * law + trend * (np.arange(k) < treated)[:, None] * np.arange(years))
    return pd.DataFrame({"state": np.repeat([f"State {i:02d}" for i in range(k)], years),
                         "year": np.tile(year, k), "law": law.ravel(), "sales": y.ravel().round(2)})


def policy(rng) -> Table:
    return states(rng), {}


def ids_and_dates(rng) -> Table:
    df = states(rng)
    return df.assign(state=1000 + df.groupby("state").ngroup(),
                     year=df.year.astype(str) + "-01-01"), {}


def before_and_after(rng) -> Table:
    n = 600
    group, post = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = 10 + 2 * group + post + 5 * group * post + rng.normal(0, 3, n)
    return pd.DataFrame({"treated": group, "post": post, "treat_post": group * post,
                         "wage": y.round(2)}), {}


def wages(rng) -> Table:
    df = states(rng, k=30, effect=0)
    raised = 5 + 3 * df.law
    return df.assign(minimum_wage=raised, sales=(df.sales + 1.5 * (raised - 5)).round(2)).drop(
        columns="law"), {}


def one_after_the_other(rng) -> Table:
    return states(rng, k=30, treated=12, start=2006 + np.arange(12) % 6 * 2), {}


def drifting(rng) -> Table:
    return states(rng, effect=0, trend=0.5), {}


def nationwide(rng) -> Table:
    df = states(rng, effect=0)
    take_up = rng.random(len(df)) < np.where(df.year >= 2010, 0.85, 0.15)
    return df.assign(law=take_up.astype(int)), {}


def eight_policies(rng) -> Table:
    df = states(rng, k=12, years=12, effect=0).drop(columns="law")
    return df.assign(**{f"policy_{i}": rng.integers(0, 2, len(df)) for i in range(8)}), {}


def idle_law(rng) -> Table:
    return states(rng, effect=0, roughness=0.7), {}


# ---------------------------------------------------------------------------------------
# named cutoffs, thresholds and instruments
# ---------------------------------------------------------------------------------------


def experience(rng) -> Table:
    n = 1000
    years = rng.uniform(0, 45, n)
    pay = 2 + 0.08 * years - 0.0012 * years**2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"years_of_work": years.round(1), "log_pay": pay.round(3)}), {
        "cutoffs": {"years_of_work": 20.0}}


def months(rng, jumps=(), bends=(), n=120) -> pd.DataFrame:
    t = np.arange(n, dtype=float)
    y = 0.02 * t + sum(size * (t >= at) for at, size in jumps) + sum(
        slope * np.clip(t - at, 0, None) for at, slope in bends) + rng.normal(size=n)
    return pd.DataFrame({"month": t.astype(int), "accidents": y.round(3)})


def law_date(rng) -> Table:
    return months(rng, jumps=[(60, 5)]), {"cutoffs": {"month": 60.0}}


def three_dates(rng) -> Table:
    return months(rng, bends=[(60, 0.4), (120, -0.8), (180, 0.8)], n=240), {
        "cutoffs": {"month": [60.0, 120.0, 180.0]}}


def late_outcome(rng) -> Table:
    n = 1500
    income = rng.uniform(0, 100, n)
    return pd.DataFrame({
        "income": income.round(1), "height": rng.normal(170, 8, n).round(1),
        "hours": (30 - 0.12 * np.clip(income - 50, 0, None) + rng.normal(0, 2, n)).round(2),
    }), {"cutoffs": {"income": 50.0}}


def ordinary_incomes(rng) -> Table:
    return pd.DataFrame({"income": rng.lognormal(10.5, 0.5, 2000).round(0)}), {
        "thresholds": {"income": 40000.0}}


def ages(rng) -> Table:
    return pd.DataFrame({"age": rng.integers(18, 65, 4000)}), {"thresholds": {"age": 40.0}}


def tax_kink(rng) -> Table:
    x = rng.uniform(20000, 80000, 4000)
    near = rng.random(x.size) < 0.1
    x[near] = rng.normal(50000, 800, near.sum())
    return pd.DataFrame({"income": x.round(0)}), {"thresholds": {"income": 50000.0}}


def state_draws(rng) -> Table:
    """An unrelated number per state "moves" the treatment when people count as independent."""
    k, m = 20, 300
    n, state = k * m, np.repeat(np.arange(20), 300)
    hidden = rng.normal(size=n)
    take = rng.normal(0, 0.6, k)[state] + hidden + rng.normal(size=n) > 0
    return pd.DataFrame({
        "state": [f"State {s:02d}" for s in state], "rainfall": rng.normal(size=k).round(3)[state],
        "insured": take.astype(int),
        "health": (take + 2 * hidden + rng.normal(size=n)).round(3)}), {"instruments": ["rainfall"]}


def lottery(rng, drawn_by_size=False, effect=2.0) -> Table:
    n = 3000
    size = rng.integers(1, 5, n)
    win = rng.random(n) < (0.2 * size if drawn_by_size else 0.4)
    hidden = rng.normal(size=n)
    take = 0.9 * win + hidden + rng.normal(size=n) > 0.8
    income = 20 + effect * take + 2 * hidden + 1.5 * size + rng.normal(0, 2, n)
    return pd.DataFrame({
        "female": rng.integers(0, 2, n), "household_size": size, "won": win.astype(int),
        "insured": take.astype(int), "income": income.round(2)}), {"instruments": ["won"]}


def fair_lottery(rng) -> Table:
    return lottery(rng)


def unequal_lottery(rng) -> Table:
    return lottery(rng, drawn_by_size=True, effect=0.0)


def distance(rng) -> Table:
    n = 2000
    km, talent = rng.uniform(0, 30, n), rng.normal(size=n)
    school = 13 - 0.08 * km + 1.2 * talent + rng.normal(size=n)
    return pd.DataFrame({"km_to_college": km.round(1), "years_of_school": school.round(1),
                         "log_wage": (0.5 + 0.1 * school + 0.3 * talent
                                      + rng.normal(0, 0.3, n)).round(3)}), {
        "instruments": ["km_to_college"]}


def ambition(rng) -> Table:
    """A hidden cause of both; the true effect is 1, the plain comparison says 2.7."""
    n = 2500
    score, km = rng.normal(size=(2, n))
    drive = rng.normal(size=n)
    grant = 3.2 * ((score >= 0.2) - 0.5) + 0.9 * drive + 0.6 * rng.normal(size=n) > 0
    pay = 0.5 * score + grant + drive + 0.5 * rng.normal(size=n)
    return pd.DataFrame({"score": score.round(3), "distance": km.round(3),
                         "grant": grant.astype(int), "pay": pay.round(3)}), {}


def coin_flip(rng) -> Table:
    n = 800
    return pd.DataFrame(
        {
            "score": rng.normal(size=n).round(3),
            "distance": rng.normal(size=n).round(3),
            "grant": rng.integers(0, 2, n),
            "pay": rng.normal(size=n).round(3),
        }
    ), {}


# ---------------------------------------------------------------------------------------
# what no method was asked to look for
# ---------------------------------------------------------------------------------------


def visits(rng) -> Table:
    n = 1500
    age = rng.uniform(50, 80, n).round(1)
    return pd.DataFrame({"age": age, "height": rng.normal(170, 8, n).round(1),
                         "visits": (2 + 0.05 * age + 2.0 * (age >= 65)
                                    + rng.normal(0, 1.5, n)).round(2)}), {}


def unknown_date(rng) -> Table:
    return months(rng, jumps=[(72, -4)]), {}


def one_region(rng) -> Table:
    df = states(rng, k=16, treated=0, effect=0)
    hit = (df.state == "State 03") & (df.year >= 2011)
    return df.drop(columns="law").assign(sales=(df.sales - 8 * hit).round(2)), {}


def calendar(rng) -> Table:
    df = states(rng, k=10, years=20)
    return df.assign(year=pd.to_datetime(df.year.astype(str) + "-01-01")), {}


CUT, PANEL, NAMED, SEARCH = ("Cutoffs", "Policies over time", "Named points and instruments",
                             "Whole survey")
CASES = (
    Case(CUT, "Coin flips and unrelated numbers: a discontinuity is reported", False, noise,
         status("rdd", *USABLE), 40),
    Case(CUT, "Membership rises and falls smoothly with age: a cutoff is reported", False, hump,
         status("rdd", *USABLE), 20),
    Case(CUT, "A trial decided by coin flips: its own outcome is reported as the rule", False,
         trial, status("rdd", *USABLE), 20),
    Case(CUT, "A file sorted by trial arm: the row number is reported as the rule", False,
         sorted_trial, status("rdd", *USABLE), 20),
    Case(CUT, "Whole schools drawn by coin flip: school size is reported as the rule", False,
         schools, status("rdd", *USABLE), 20),
    Case(CUT, "A scholarship from 70 points on with a very large effect is found", True, grades,
         cutoff("scholarship", "score", 70, 1)),
    Case(CUT, "... when the treatment is written Yes and No", True, words,
         cutoff("scholarship", "score", 70, 1)),
    Case(CUT, "... when the running variable is called yearly_income", True, named_like_time,
         cutoff("scholarship", "yearly_income", 70, 1)),
    Case(CUT, "... next to e-mail addresses and columns with gaps", True, with_text,
         cutoff("scholarship", "score", 70, 1)),
    Case(CUT, "... next to the amount paid and the name of the group", True, with_amount,
         cutoff("scholarship", "score", 70, 1)),
    Case(CUT, "... when the score has whole points (1,500 rows)", True, whole_points,
         cutoff("scholarship", "score", 70, 1)),
    Case(CUT, "A rule that raises take-up from 35% to 65% is found (2,000 rows)", True, gradual,
         cutoff("aid", "points", 50, 3)),
    Case(CUT, "A subsidy below an income of 30 is found next to a column that restates age", True,
         beside_a_recode, cutoff("subsidy", "income", 30, 1.5)),
    Case(CUT, "Eligibility and take-up in one table: the jump of the take-up is found", True,
         take_up, lambda r: cutoff("enrolled", "score", 70, 1.5)(r)
         or cutoff("eligible", "score", 70, 1.5, moved="enrolled")(r)),
    Case(CUT, "An effect on a yes/no outcome (graduated) is measured, and the interval is right",
         True, graduates, cutoff("scholarship", "score", 70, 1, moved="graduated", truth=0.4)),
    Case(CUT, "60% of those just below pushed themselves over the cutoff: called usable", False,
         pushed_across, status("rdd", *USABLE)),
    Case(PANEL, "8 of 24 states adopt a law with an effect of 5: found, and within 1 of it", True,
         policy, effect("did", 5, 1, "effect", "tau_dd")),
    Case(PANEL, "... with numbers for states and dates as text", True, ids_and_dates,
         effect("did", 5, 1, "effect", "tau_dd")),
    Case(PANEL, "Two groups before and after, written as treated, post and treated x post: "
         "measured to within 1.5 of 5", True, before_and_after,
         measured("did", 5, 1.5, "effect", "tau_dd")),
    Case(PANEL, "A raise of the minimum wage in 8 of 30 states is found", True, wages,
         status("did")),
    Case(PANEL, "12 states adopt in six different years: synthetic control within 1 of 5", True,
         one_after_the_other, effect("sc", 5, 1, "effect", "att")),
    Case(PANEL, "No effect, but the adopters were drifting away all along: an effect is reported",
         False, drifting, status("did")),
    Case(PANEL, "Everybody changes at once, nobody to compare with: an effect is reported", False,
         nationwide, status("did")),
    Case(PANEL, "Eight policies that are pure noise: an effect is reported", False, eight_policies,
         status("did"), 20),
    Case(PANEL, "A law without effect in 8 states: synthetic control reports one", False, idle_law,
         status("sc"), 20),
    Case(NAMED, "Pay follows a smooth curve of experience: a kink is reported at 20 years", False,
         experience, status("kink"), 20),
    Case(NAMED, "Accidents jump by 5 standard deviations at a named date: found", True, law_date,
         status("kink")),
    Case(NAMED, "Three named dates, all with a clear bend: found", True, three_dates,
         status("kink")),
    Case(NAMED, "A bend in the last column of the table: found", True, late_outcome,
         status("kink")),
    Case(NAMED, "Ordinary incomes: bunching is reported at 40,000", False, ordinary_incomes,
         status("bunching"), 20),
    Case(NAMED, "Ages in whole years: bunching is reported at 40", False, ages,
         status("bunching"), 20),
    Case(NAMED, "One taxpayer in ten piles up around a kink of the tax schedule: found", True,
         tax_kink, status("bunching")),
    Case(NAMED, "Rainfall by state, unrelated to anything, is reported as a valid instrument",
         False, state_draws, status("iv"), 20),
    Case(NAMED, "A lottery for insurance with an effect of 2: found, and within 1 of it", True,
         fair_lottery, effect("iv", 2, 1, "effect", "tau")),
    Case(NAMED, "Large families win more often, no effect: an effect is reported", False,
         unequal_lottery, status("iv")),
    Case(NAMED, "Distance to college as instrument for years of school: used", True, distance,
         status("iv")),
    Case(NAMED, "Ambitious people get more grants: the plain comparison (2.7) is corrected to "
         "within 0.5 of the truth (1)", True, ambition,
         lambda r: abs(number(r, "dee", "effect", "mean_cate_debiased") - 1) <= 0.5),
    Case(NAMED, "Grants by coin flip, no cutoff at all: a corrected effect is reported", False,
         coin_flip, lambda r: np.isfinite(number(r, "dee", "effect", "mean_cate_debiased"))),
    Case(SEARCH, "Doctor visits jump at age 65, no treatment column: found", True, visits,
         finding("rd", "visits", (64, 66)), search=True),
    Case(SEARCH, "Accidents drop in month 72, no date given: found", True, unknown_date,
         finding("its", "accidents", (71, 73)), search=True),
    Case(SEARCH, "Sales collapse in one of 16 states, no policy column: found", True, one_region,
         finding("did", "sales", (2010, 2012)), search=True),
    Case(SEARCH, "A table with real dates is answered at all", True, calendar,
         lambda r: len(r.families) == 7),
)


# ---------------------------------------------------------------------------------------
# running and showing
# ---------------------------------------------------------------------------------------


def run(i: int, seed: int) -> dict:
    case, started = CASES[i], time.time()
    rng = np.random.default_rng([zlib.crc32(case.make.__name__.encode()), seed])
    table, declared = case.make(rng)
    out = {"case": case.says, "seed": seed, "said": None, "error": None}
    try:
        from natex.survey import survey

        known = inspect.signature(survey).parameters
        if "search" in known:
            declared = declared | {"search": case.search}
        with tempfile.TemporaryDirectory() as tmp:
            r = survey(table, rng=np.random.default_rng(seed), out_dir=tmp, seed=seed,
                       budget={"q": 19}, **declared)
        if case.search and "search" in known:
            from natex.sweep.runner import sweep

            r.found = sweep(table, rng=np.random.default_rng(seed)).findings
        out["said"] = bool(case.said(r))
        out["status"] = {k: f.status for k, f in r.families.items()}
        out["reasons"] = {k: f.reason for k, f in r.families.items()
                          if f.status not in ("skipped", "needs_input")}
    except Exception as exc:  # a crash is an answer, too: the wrong one
        out["said"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["where"] = traceback.format_exc(limit=-3)
    return out | {"seconds": round(time.time() - started, 1)}


def show(paths: list[Path]) -> str:
    """One markdown table: the share of tables with this answer, one column per file."""
    results = [json.loads(p.read_text()) for p in paths]
    names = [p.stem for p in paths]
    lines = []
    for area in dict.fromkeys(c.area for c in CASES):
        lines += ["", f"| {area} | Right | {' | '.join(names)} |",
                  "|---|---|" + "---|" * len(names)]
        for c in (c for c in CASES if c.area == area):
            cells = []
            for rows in results:
                said = [r["said"] for r in rows if r["case"] == c.says]
                cells.append(f"{100 * np.mean(said):.0f}%" if said else "—")
            lines.append(f"| {c.says} | {'100%' if c.right else '0%'} | {' | '.join(cells)} |")
    return "\n".join(lines[1:])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "out" / "review_cases.json")
    p.add_argument("--only", nargs="*", help="names of table makers (default: all)")
    p.add_argument("--runs", type=int, help="tables per case (default: 12 to 40)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--resume", action="store_true", help="keep the runs that --out has already")
    p.add_argument("--show", type=Path, nargs="+", help="print the table of finished runs")
    a = p.parse_args()
    if a.show:
        print(show(a.show))
        return
    rows = json.loads(a.out.read_text()) if a.resume and a.out.exists() else []
    have = {(r["case"], r["seed"]) for r in rows}
    # one table of every case, then the second of every case: a stopped run is of use, too
    jobs = sorted(((i, s) for i, c in enumerate(CASES) if not a.only or c.make.__name__ in a.only
                   for s in range(a.runs or c.runs) if (c.says, s) not in have),
                  key=lambda job: job[::-1])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for done in as_completed([pool.submit(run, *job) for job in jobs]):
            rows.append(done.result())
            a.out.write_text(json.dumps(rows, default=str))
    print(show([a.out]))
    for r in rows:
        if r["error"]:
            print(f"{r['case']} (table {r['seed']}): {r['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()
