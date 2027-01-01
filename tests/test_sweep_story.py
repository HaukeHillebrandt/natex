"""What is told of a jump afterwards: is it still there, and are two hits next to each other one?"""

from dataclasses import replace

import numpy as np
import pandas as pd

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.lasts import gone_again


def _months(n, start="2010-01-01"):
    return pd.date_range(start, periods=n, freq="MS").strftime("%Y-%m-%d")


def _output(fades, seed=1, n=90):
    """Output jumps by 12 in Oct 2013. It stays, or half of it is gone after every six months."""
    rng, k = np.random.default_rng(seed), np.arange(n) - 45
    left = np.exp(-k.clip(0) / 8) if fades else 1.0
    return pd.DataFrame({"date": _months(n),
                         "output": (50 + 12 * (k >= 0) * left + rng.normal(0, 1, n)).round(1)})


def _jump(df, seed=0):
    table, rng = build_table(df), np.random.default_rng(seed)
    job = Job("its", "date", ("output",), only=("jump",))
    return table, examine(table, replace(run_job(table, job, rng, replicas=39)[0], p_value=1e-4),
                          rng)


def test_a_jump_that_is_gone_later_says_so():
    """Output per hour jumped by 4.9% in 2020 and most of it was gone in 2022. Nothing said so."""
    table, f = _jump(_output(fades=True))
    assert " By " in f.sentence and f.sentence.endswith("most of this was gone again.")
    assert 2013.9 < f.evidence["gone"] < 2016
    _, f = _jump(_output(fades=False))
    assert "gone again" not in f.sentence


def test_a_short_time_after_a_jump_says_nothing_about_its_end():
    table, f = _jump(_output(fades=False).iloc[:52])
    assert gone_again(table, f) == ""
