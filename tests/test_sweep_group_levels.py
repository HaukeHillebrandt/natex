"""The levels that a comparison of a group tells: in the sentence, in the figure, in the table."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine


def _panel(seed: int = 0, *, rise: float = 0.3, jump: float = 6.0, drift: float = 0.0,
           holes: float = 0.0, log: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    u = np.arange(30) - 15
    y = 40 + rng.normal(0, 0.8, (12, 30)) + rng.normal(0, 3, 12)[:, None] + rise * u
    y[0] += jump * (u >= 0) + drift * u
    y = np.ceil(10 ** (y / 20)) if log else y
    df = pd.DataFrame({"state": np.repeat([f"S{i:02d}" for i in range(12)], 30),
                       "year": np.tile(1985 + u, 12), "y": y.ravel()})
    return df[rng.random(len(df)) >= holes].reset_index(drop=True)


def _examined(df: pd.DataFrame, group: str = "state = S00"):
    table, rng = build_table(df), np.random.default_rng(0)
    test = next(t for t in run_job(table, Job("did", "year", ("y",), group=group, at=1985.0), rng,
                                   replicas=199) if t.kind == "jump")
    assert np.isfinite(test.p_value), test.reason
    return table, examine(table, replace(test, q_value=0.001), rng)


def _told(f) -> tuple[float, float]:
    found = re.search(
        r" is ([\d.,]+) instead of the ([\d.,]+) that its own past and all other rows imply",
        f.sentence,
    )
    assert found, f.sentence
    return tuple(float(q.replace(",", "")) for q in found.groups())


@pytest.mark.parametrize("rise", [0.0, 0.3, 1.0])
def test_a_sentence_tells_the_average_that_the_group_has_in_the_table(rise):
    """Where everything rises, the level just after the date is not what the group has "from then
    on", and nobody finds it in the table."""
    df = _panel(rise=rise)
    _, f = _examined(df)
    own = df[(df["state"] == "S00") & (df["year"] >= 1985)]["y"].mean()
    is_now, without = _told(f)
    assert is_now == pytest.approx(own, abs=0.06)
    assert is_now - without == pytest.approx(f.effect.estimate, abs=0.11)


@pytest.mark.parametrize("rise, drift", [(0.0, 0.0), (1.0, 0.0), (0.4, 0.5)])
def test_sentence_lines_and_dots_say_the_same(rise, drift):
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import _draw_did, mpl

    table, f = _examined(_panel(rise=rise, drift=drift, seed=3))
    plt = mpl()
    fig = _draw_did(plt, table, f)
    ax = fig.axes[0]
    lines = {line.get_label(): line.get_ydata() for line in ax.get_lines()}
    is_now, without = _told(f)
    assert lines["state = S00, after"].mean() == pytest.approx(is_now, abs=0.06)
    implied = next(y for name, y in lines.items() if name.startswith("state = S00, if "))
    assert implied.mean() == pytest.approx(without, abs=0.06)
    fig.canvas.draw()
    assert ax.get_legend().get_window_extent().y1 < ax.get_window_extent().y0  # covers no dot
    plt.close(fig)


def test_the_others_are_not_smoothed_across_the_date():
    pytest.importorskip("matplotlib")
    from natex.sweep.figures import _draw_did, mpl

    df = _panel(rise=0.0, jump=12.0)
    df["y"] += np.where((df["state"] != "S00") & (df["year"] >= 1985), 5.0, 0.0)
    table, f = _examined(df)
    assert f.headline.endswith("more than for the others")
    plt = mpl()
    fig = _draw_did(plt, table, f)
    others = [line for line in fig.axes[0].get_lines() if line.get_linewidth() == 2
              and len(line.get_xdata()) > 2]
    before, after = (line.get_ydata() for line in others)
    assert after[0] - before[-1] > 4.0
    plt.close(fig)


def test_no_level_lies_below_everything_in_the_table():
    df = _panel(log=True, jump=-25.0, rise=0.0)
    _, f = _examined(df)
    assert _told(f)[0] >= df["y"].min() > 0


def test_numbers_that_are_adjusted_are_said_to_be():
    """Units that come and go are followed one by one: then the averages are not those of the
    table, and a reader who looks them up has to know why."""
    words = ("Not every state is there all the time, so each is compared with its usual level.")
    df = _panel(holes=0.2)
    df["side"] = np.where(df["state"] < "S04", "west", "east")
    assert words in _examined(df, "side = west")[1].sentence
    df = _panel()
    df["side"] = np.where(df["state"] < "S04", "west", "east")
    assert words not in _examined(df, "side = west")[1].sentence


def test_only_a_gap_without_a_drift_is_called_parallel():
    _, f = _examined(_panel(rise=0.0))
    assert ("in parallel" in f.assumption) == (f.test.df == 0)
    _, f = _examined(_panel(rise=0.0, drift=0.6))
    assert f.test.df > 0 and "in parallel" not in f.assumption
