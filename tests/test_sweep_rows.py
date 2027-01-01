"""The number of rows along time, and what it says about the averages of these rows."""

import numpy as np
import pandas as pd

from natex.sweep.runner import sweep

DAYS = pd.date_range("2019-01-01", "2022-12-31", freq="D")


def _register(per_month=60, then=110, rise=12.0, start="2021-03-01", end="2100-01-01", seed=0,
              days=DAYS, **columns) -> pd.DataFrame:
    """One row per sale. From one day on, or for a while, there are more of them, and others."""
    rng = np.random.default_rng(seed)
    on = (days >= start) & (days < end)
    day = np.repeat(days, rng.poisson(np.where(on, then, per_month) / 30.4))
    late = (day >= start) & (day < end)
    df = pd.DataFrame({"date": day.strftime("%Y-%m-%d"),
                       "amount": (100 + rise * late + rng.normal(0, 20, day.size)).round(1)})
    for name, levels in columns.items():
        df[name] = rng.choice(levels, day.size)
    return df.sample(frac=1, random_state=seed)


def _sweep(df, **more):
    return sweep(df, rng=np.random.default_rng(0), replicas=199, **{
        "designs": ["its", "arrivals"], **more})


def _number(f):
    return next((c for c in f.checks if c.name == "same number of rows"), None)


# ---------------------------------------------------------------------------------------
# the number of rows and their average change on the same day
# ---------------------------------------------------------------------------------------


def test_more_rows_and_another_average_since_the_same_day_are_one_event():
    r = _sweep(_register(channel=["web", "phone"]), rows="sales")
    f, = [f for f in r.found if f.test.target == "amount" or f.test.design == "arrivals"]
    assert f.test.target == "amount" and f.grade == "moderate"
    assert _number(f).passed is False and "may be recorded since then" in _number(f).detail
    assert "The number of sales jumps at that moment as well, 1" in f.sentence
    assert " instead of 6" in f.sentence or " instead of 5" in f.sentence, f.sentence
    assert "With the mix of channel held fixed, " in f.sentence
    assert "nothing else changed at that moment, not even which sales are recorded" in f.assumption
    assert any(a.startswith("The number of sales jumps in ") for a in f.also)


def test_an_average_that_changes_alone_passes_and_so_does_a_number_of_rows():
    f, = _sweep(_register(then=60)).found
    assert f.test.target == "amount" and _number(f).passed is True
    assert "does not change at that moment" in _number(f).detail
    assert "not even which" not in f.assumption and "as well" not in f.sentence
    f, = _sweep(_register(rise=0)).found
    assert f.test.design == "arrivals" and _number(f) is None


def test_a_few_rows_more_cannot_move_an_average_far():
    """A tenth more rows would have to lie five standard deviations away from the others."""
    f = next(f for f in _sweep(_register(per_month=600, then=660, rise=10)).found
             if f.test.target == "amount")
    assert _number(f).passed is True and "too little to move the average" in _number(f).detail


def test_when_both_are_different_for_a_while_that_is_one_event_too():
    r = _sweep(_register(then=150, rise=-14, end="2021-07-01"))
    both = [f for f in r.found if f.test.target == "amount" or f.test.design == "arrivals"]
    assert len(both) == 1, [f.headline for f in both]
    told = [both[0].headline, *both[0].also]
    assert any("temporary drop in amount" in s for s in told)
    assert any("temporary rise in the number of rows" in s for s in told)


def test_another_mix_of_products_is_one_event_with_their_number():
    """50 more sales of the cheap product every month: no product changes its price."""
    basic = _register(per_month=30, then=80, rise=0, seed=1).assign(product="basic")
    premium = _register(per_month=30, then=30, rise=0, seed=2).assign(product="premium")
    premium["amount"] += 60
    found = _sweep(pd.concat([basic, premium])).found
    assert len(found) == 1, [f.headline for f in found]
    assert _number(found[0]).passed is False
    assert any("The number of rows with product = basic jumps" in a for a in found[0].also)


def test_one_group_with_more_rows_is_told_so():
    north = _register(per_month=40, then=120, rise=14, seed=3).assign(region="north")
    rest = [_register(per_month=40, then=40, rise=0, seed=k).assign(region=g)
            for k, g in enumerate(["south", "west", "east"], 4)]
    r = _sweep(pd.concat([north, *rest]), designs=["did"], groups=["region = north"],
               targets=["amount"])
    f, = r.found
    assert _number(f).passed is False
    assert "The number of rows with region = north jumps at that moment as well" in f.sentence


def test_a_row_that_stands_for_a_period_is_no_event():
    """One row per month, or per town and month: their number says nothing."""
    rng = np.random.default_rng(0)
    month = pd.period_range("2010-01", periods=120, freq="M").astype(str)
    y = rng.normal(size=120) + 5 * (np.arange(120) >= 70)
    f = next(f for f in _sweep(pd.DataFrame({"month": month, "y": y}), designs=["its"]).found)
    assert _number(f) is None
    towns = pd.concat([pd.DataFrame({"month": month, "town": t, "y": y + rng.normal(size=120)})
                       for t in "abcdef"])
    f = next(f for f in _sweep(towns, designs=["its"]).found)
    assert _number(f) is None
