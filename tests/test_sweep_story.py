"""What is told of a jump afterwards: is it still there, and are two hits next to each other one?"""

from dataclasses import replace

import numpy as np
import pandas as pd

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.designs import Test as Question
from natex.sweep.findings import Effect, Finding, examine
from natex.sweep.lasts import gone_again
from natex.sweep.runner import sweep
from natex.sweep.story import one_story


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
    when = f.sentence.rpartition(" By ")[2].partition(" most of")[0]
    assert f.headline == f"A jump in output in Oct 2013, mostly gone again by {when}"
    _, f = _jump(_output(fades=False))
    assert "gone again" not in f.sentence + f.headline


def test_a_series_that_only_grows_slower_does_not_go_back():
    """Output per hour stayed up after 2009, but the line of the years before caught up with it."""
    k = np.arange(120) - 60
    y = 50 + 0.5 * k.clip(None, 0) + 12 * (k >= 0) + 0.02 * k.clip(0)
    y = (y + np.random.default_rng(0).normal(0, 0.5, 120)).round(1)
    _, f = _jump(pd.DataFrame({"date": _months(120), "output": y}))
    assert f.headline.startswith("A jump in output") and "gone again" not in f.sentence


def test_a_short_time_after_a_jump_says_nothing_about_its_end():
    table, f = _jump(_output(fades=False).iloc[:52])
    assert gone_again(table, f) == ""


def _finding(table, at, ci=None, grade="moderate", p=1e-4, target="output", **kw):
    t = Question(design="its", running="date", target=target, kind=kw.pop("kind", "jump"),
                 group=None, unit=None, cutoff=at, cutoff_ci=ci or (at, at), gap=(at, at), gain=9.0,
                 p_value=p, p_sharp=p, rho=0.0, df=3, n=90, n_left=45, n_right=45, label=None,
                 reason="", **kw)
    return Finding(t, Effect(1.0, 0.1, (0.8, 1.2), 0.0, 1.0), [], grade,
                   f"A jump in {target} at {at}", "", "")


def test_two_hits_next_to_each_other_are_one_story():
    """Two jumps of one series a month apart were told as two findings."""
    table = build_table(_output(False).assign(other=np.random.default_rng(0).normal(size=90)))
    one, two = _finding(table, 2013.75, p=1e-5), _finding(table, 2013.83)
    far, other = _finding(table, 2015.0), _finding(table, 2013.75, target="other")
    told = one_story(table, [two, one, far, other])
    assert told == [one, far, other] and one.also == [two.headline]
    weak = _finding(table, 2013.75, grade="weak", p=1e-9)  # the better one leads
    assert one_story(table, [weak, two]) == [two]
    wide = _finding(table, 2014.9, ci=(2013.7, 2015.1))  # its date may be that of the other
    assert one_story(table, [one, wide]) == [one]


def test_what_somebody_asked_for_is_always_told():
    table = build_table(_output(False))
    asked = _finding(table, 2013.83, named=2013.83)
    found = [_finding(table, 2013.75, p=1e-5), asked]
    assert one_story(table, found) == found


def test_a_lasting_and_a_temporary_change_of_one_date_are_one():
    table = build_table(_output(False))
    spell = _finding(table, 2013.75, kind="spell", end=2014.5)
    assert one_story(table, [_finding(table, 2013.75, p=1e-6), spell])[0].also == [spell.headline]


def test_a_rush_soon_after_a_lasting_change_is_another_event():
    """Registrations doubled in January, and in April, when a deadline ended, came eight times as
    many. The one lasts and the other does not."""
    table = build_table(_output(False))
    two = [_finding(table, 2013.75, p=1e-6), _finding(table, 2014.0, kind="spell", end=2014.08)]
    assert one_story(table, two) == two


def test_a_sweep_tells_neighbours_once():
    """A step in two halves, one month after the other."""
    rng, k = np.random.default_rng(3), np.arange(120) - 60
    df = pd.DataFrame({"date": _months(120), "output": (
        50 + 6 * (k >= 0) + 6 * (k >= 3) + rng.normal(0, 0.5, 120)).round(2)})
    out = sweep(df, designs=["its"], replicas=99)
    near = [f for f in out.findings if 2014.8 < f.test.cutoff < 2015.6]
    assert len(near) == 1


def test_two_columns_that_change_together_are_told_once_and_the_right_way_round():
    """From 1994 on more mothers work. Asked the other way round, those who work are mothers more
    often. What changes among all people is how many work, and not how many are mothers."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"year": rng.integers(1984, 2000, 12000), "mother": rng.integers(0, 2, 12000)})
    d["works"] = (rng.random(12000) < 0.5 + 0.2 * d.mother * (d.year >= 1994)).astype(int)
    found = [f for f in sweep(d, rng=np.random.default_rng(0), replicas=199).findings
             if f.test.design == "did"]
    assert [(f.test.group, f.test.target) for f in found] == [("mother", "works")]
