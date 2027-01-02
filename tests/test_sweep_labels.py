"""Did rows only change their label? (natex.sweep.labels)"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine

GRADES = {"UNKNOWN": 0.32, "LOW": 0.05, "MEDIUM": 0.33, "HIGH": 0.22, "CRITICAL": 0.08}


def _counted(relabelled: bool, seed: int = 0, slow: int = 1) -> pd.DataFrame:
    """Records per month, office and grade. From July 2022 on nearly all that had no grade get one
    within ``slow`` months, or nobody reports them any more."""
    rng, rows = np.random.default_rng(seed), []
    office = rng.dirichlet(np.full(6, 5))
    for m in range(48):
        share, left = dict(GRADES), 0.31 * np.clip((m - 29) / slow, 0, 1)
        share["UNKNOWN"] -= left
        if relabelled:
            for grade, part in (("LOW", 0.1), ("MEDIUM", 0.5), ("HIGH", 0.3), ("CRITICAL", 0.1)):
                share[grade] += left * part
        total = 2600 * np.exp(rng.normal(0, 0.05))
        rows += [(f"{2020 + m // 12}-{m % 12 + 1:02d}", f"office {i}", grade, n)
                 for i in range(6) for grade, q in share.items()
                 if (n := rng.poisson(total * office[i] * q))]
    return pd.DataFrame(rows, columns=["month", "office", "severity", "count"])


def _examined(df, design, running, target, at, group=None):
    table, rng = build_table(df), np.random.default_rng(0)
    test = next(t for t in run_job(table, Job(design, running, (target,), group=group, at=at), rng,
                                   replicas=199) if t.kind == "jump")
    assert np.isfinite(test.p_value), test.reason
    return examine(table, replace(test, q_value=0.001), rng)


def _label_check(f):
    return next((c for c in f.checks if c.name == "not another label"), None)


@pytest.mark.parametrize("seed, slow", [(0, 1), (1, 1), (2, 2), (7, 2), (3, 3)])
def test_what_leaves_one_label_and_arrives_in_the_others_only_changed_its_label(seed, slow):
    f = _examined(_counted(True, seed, slow), "did", "month", "count", 2022.5, "severity = UNKNOWN")
    check = _label_check(f)
    assert check is not None and check.passed is False and check.decisive and f.grade == "weak"
    assert "Count moved from severity = UNKNOWN to severity = " in f.sentence
    assert "how things are labelled" in f.sentence


@pytest.mark.parametrize("seed", range(4))
def test_what_leaves_one_label_and_arrives_nowhere_is_gone(seed):
    f = _examined(_counted(False, seed), "did", "month", "count", 2022.5, "severity = UNKNOWN")
    assert _label_check(f) is None and "moved from" not in f.sentence


def _rows(relabelled: bool, seed: int = 0, n: int = 6000) -> pd.DataFrame:
    """One row per record. "Language modeling" gets a longer name in mid 2021, or goes away."""
    rng = np.random.default_rng(seed)
    year = np.sort(rng.uniform(2018, 2024, n))
    task = rng.choice(["Language modeling", "Vision", "Games", "Chess"], n, p=[0.3, 0.3, 0.3, 0.1]
                      ).astype(object)
    late = (year >= 2021.5) & (task == "Language modeling")
    keep = np.ones(n, dtype=bool)
    if relabelled:
        task[late] = "Language modeling/generation"
    else:
        keep = ~late
    day = pd.Timestamp("2018-01-01") + pd.to_timedelta((year - 2018) * 365.25, unit="D")
    return pd.DataFrame({"day": day.date, "task": task})[keep].reset_index(drop=True)


def test_a_label_that_goes_where_nearly_the_same_one_comes():
    for name in ("Language modeling", "Language modeling/generation"):
        f = _examined(_rows(True), "arrivals", "day", f"number of rows: task = {name}", 2021.5)
        assert _label_check(f) is not None and f.grade == "weak"
        assert ("Rows moved from task = Language modeling to task = Language modeling/generation "
                "at that moment") in f.sentence


def test_a_label_that_goes_for_good():
    f = _examined(_rows(False), "arrivals", "day", "number of rows: task = Language modeling",
                  2021.5)
    assert _label_check(f) is None and "moved from" not in f.sentence and f.grade != "weak"
