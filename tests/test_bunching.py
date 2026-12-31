"""Excess mass at a threshold: do more rows sit there than the rest of the data predicts?"""

import numpy as np
import pytest

from natex.estimate.bunching import excess_mass, find_pile, round_values

THRESHOLD = 50.0


def heaped(rng, n=3000, share=0.3, step=5.0, x=None):
    """Values of which a share is rounded to a multiple of ``step``."""
    x = rng.uniform(0, 100, n) if x is None else x
    return np.where(rng.random(x.size) < share, step * np.round(x / step), x)


PLAIN = {  # distributions that nobody manipulated, with a threshold somewhere inside
    "bell": lambda r: (r.normal(100, 15, 2000), 115.0),
    "income": lambda r: (r.lognormal(np.log(35_000), 0.6, 2000), 40_000.0),
    "income, low threshold": lambda r: (r.lognormal(np.log(35_000), 0.6, 2000), 20_000.0),
    "heavy tail": lambda r: (20_000 * (1 - r.random(2000)) ** (-1 / 2), 50_000.0),
    "firm size": lambda r: (np.floor(10 * (1 - r.random(5000)) ** (-1 / 1.06)), 50.0),
    "age in years": lambda r: (r.integers(18, 65, 2000).astype(float), 40.0),
    "score": lambda r: (np.round(r.normal(60, 15, 2000)), 50.0),
    "30% rounded to 5": lambda r: (heaped(r), 50.0),
    "rounded age": lambda r: (np.round(heaped(r, x=r.uniform(18, 80, 3000))), 50.0),
    "next to a round number": lambda r: (heaped(r, share=0.4), 49.5),
    "permanent step": lambda r: (np.r_[r.uniform(0, 50, 2000), r.uniform(50, 100, 1000)], 50.0),
    "one person, many rows": lambda r: (np.repeat(r.uniform(0, 100, 400), 10)
                                        + r.normal(0, 0.5, 4000), 50.0),
}


@pytest.mark.parametrize("name", PLAIN)
def test_plain_distributions_have_no_pile(name):
    """A quadratic through the logs of a few wide bins used to call bells and curves a jump."""
    p = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x, t = PLAIN[name](rng)
        p.append(excess_mass(x, t, rng, replicas=199).p_value)
    assert np.isfinite(p).all()
    assert np.mean(np.array(p) <= 0.05) <= 0.125  # 5% expected, two standard errors above


@pytest.mark.parametrize("shape", ["normal", "peaked"])
def test_the_top_of_a_hump_is_no_pile(shape):
    """The curve drawn from one side of the threshold to the other cut the top off, and so did the
    curve that the null data came from: a threshold at the peak was a pile in 21 to 24% of draws."""
    p = []
    for seed in range(100):
        rng = np.random.default_rng(90_000 + seed)
        x = rng.normal(size=1000) if shape == "normal" else np.clip(rng.standard_t(5, 1000), -4, 4)
        p.append(excess_mass(x, 0.0, rng).p_value)
    assert np.mean(np.array(p) <= 0.05) <= 0.13


def test_a_pile_at_a_value_nearby_does_not_belong_to_the_threshold():
    """A third of all people work exactly 40 hours. That says nothing about a limit at 35, where
    37% of draws had a pile."""
    def hours(rng):
        usual = np.round(np.clip(rng.normal(37, 9, 3000), 1, 80))
        return np.where(rng.random(3000) < 0.35, 40.0, usual)

    tables = [hours(np.random.default_rng(s)) for s in range(30)]
    at_35 = [excess_mass(x, 35.0, np.random.default_rng(s)) for s, x in enumerate(tables)]
    assert np.mean([e.p_value <= 0.05 for e in at_35]) <= 0.1
    assert all(excess_mass(x, 40.0, np.random.default_rng(0)).p_value <= 0.001 for x in tables[:5])
    x, e = next((x, e) for x, e in zip(tables, at_35) if e.aside)
    assert e.aside == {40.0: np.sum(x == 40)}
    assert e.observed.sum() == np.sum((x >= e.edges[0]) & (x < e.edges[-1]))  # the figure: all


def test_prices_are_compared_with_prices_that_end_alike():
    """Most prices end in .99, so 49.99 is no answer to a limit of 50. It used to be one in 26% of
    draws: only multiples of a round number were compared with each other."""
    def prices(rng, extra=0):
        cents = np.where(rng.random(3000) < 0.6, 0.99, rng.integers(0, 100, 3000) / 100)
        x = np.floor(np.exp(rng.normal(3.5, 0.6, 3000))) + cents
        return np.round(np.r_[x, np.full(extra, 49.99)], 2)

    draws = [excess_mass(prices(rng), 50.0, rng) for rng in map(np.random.default_rng, range(40))]
    assert np.mean([e.p_value <= 0.05 for e in draws]) <= 0.1
    rng = np.random.default_rng(2)
    e = excess_mass(prices(rng, extra=90), 50.0, rng)
    assert e.p_value <= 0.01 and e.pile == pytest.approx(49.99)
    assert all(v == pytest.approx(np.floor(v) + 0.99) for v in e.others)


def moved(rng, lo, hi, to, share, x):
    """A share of the rows between ``lo`` and ``hi`` reports a value drawn by ``to``."""
    go = (x >= lo) & (x < hi) & (rng.random(x.size) < share)
    return np.where(go, to(x.size), x)


PILED = {  # what bunching looks like: around, exactly at, just below, and just above
    "around a kink": (lambda r: np.r_[r.normal(48, 15, 2800), r.normal(50, 0.8, 200)],
                      "both sides"),
    "exactly at it": (lambda r: np.r_[r.uniform(0, 100, 2820), np.full(180, 50.0)], "above"),
    "just below a notch": (lambda r: moved(r, 50, 58, lambda n: r.uniform(48, 50, n), 0.6,
                                           r.uniform(0, 100, 3000)), "below"),
    "just above a pass mark": (lambda r: moved(r, 44, 50, lambda n: r.uniform(50, 51, n), 0.6,
                                               r.uniform(0, 100, 3000)), "above"),
    "wide": (lambda r: np.r_[r.uniform(0, 100, 3000), r.normal(50, 5, 300)], "both sides"),
    "in rounded data": (lambda r: np.r_[heaped(r, 4700), np.full(300, 50.0)], "above"),
}


@pytest.mark.parametrize("name", PILED)
def test_piles_are_found_on_the_side_where_they_are(name):
    """More rows on both sides, or at the threshold itself, used to look like no change. A pile
    that spans a fifth of the range could be a natural hump, so the evidence for it is weaker."""
    draw, side = PILED[name]
    found = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        found.append(excess_mass(draw(rng), THRESHOLD, rng, replicas=199))
    assert sum(e.p_value <= (0.05 if name == "wide" else 0.01) for e in found) >= 11
    assert sum(e.side == side for e in found) >= 9


def test_the_size_of_the_pile_and_how_far_people_moved():
    found = []
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        x = np.r_[rng.uniform(0, 100, 3000), rng.normal(50, 0.8, 240)]
        found.append(excess_mass(x, 50.0, rng, replicas=99, kink=np.log(0.9 / 0.7)))
    excess = np.array([e.excess for e in found])
    assert excess.mean() == pytest.approx(240, abs=15)
    assert np.mean([e.ci[0] <= 240 <= e.ci[1] for e in found]) >= 0.85
    e = found[0]
    assert e.excess == e.rows - e.usual and e.share == e.excess / 3240
    # 30 rows per unit of x are usual, so 240 extra ones are the people of 8 units
    assert np.mean([e.response for e in found]) == pytest.approx(8, abs=0.6)
    assert e.elasticity == pytest.approx(e.response / 50 / np.log(0.9 / 0.7))


def test_a_pile_fed_from_the_values_next_to_it_is_measured_right():
    """The gap that the movers leave behind must not pull the curve down."""
    ratio = []
    for seed in range(20):
        rng = np.random.default_rng(500 + seed)
        x = rng.uniform(0, 100, 3000)
        y = moved(rng, 50, 58, lambda n: rng.uniform(48, 50, n), 0.6, x)
        ratio.append(excess_mass(y, 50.0, rng, replicas=99).excess / np.sum(x != y))
    assert np.mean(ratio) == pytest.approx(1, abs=0.1)


def test_bins_start_at_the_threshold_and_hold_equally_many_values():
    """A bin across the threshold mixes both sides; bins of 4 and 5 ages look like a jump."""
    rng = np.random.default_rng(0)
    for x, t in ((rng.integers(18, 65, 3000).astype(float), 25.0),
                 (np.round(rng.uniform(0, 30, 2000), 1), 12.3), (rng.normal(size=2000), 0.4)):
        e = excess_mass(x, t, rng)
        assert np.isclose(e.edges, t).sum() == 1
        width = np.diff(e.edges)
        assert np.allclose(width, width[0])
        unit = {25.0: 1.0, 12.3: 0.1}.get(t)
        if unit:
            assert width[0] / unit == pytest.approx(round(width[0] / unit))
        inside = (x > e.edges[0] - 1e-9) & (x < e.edges[-1] - 1e-9)
        assert e.observed.sum() == inside.sum()
        assert len(e.observed) == len(e.expected) == len(e.edges) - 1
        # a value equal to the threshold belongs to the bins above it
        at = int(np.argmin(abs(e.edges - t)))
        assert e.observed[at:].sum() == np.sum((x >= t - 1e-9) & (x < e.edges[-1] - 1e-9))
        assert e.edges[0] <= e.window[0] < t < e.window[1] <= e.edges[-1]


def test_a_round_number_is_compared_with_other_round_numbers():
    rng = np.random.default_rng(3)
    usual = excess_mass(heaped(rng), 50.0, rng)
    assert usual.p_value > 0.05
    more = excess_mass(np.r_[heaped(rng), np.full(200, 50.0)], 50.0, rng)
    assert more.p_value <= 0.01 and more.round_p <= 0.01
    assert more.pile == 50.0 and more.round_step in (5.0, 10.0) and len(more.others) >= 3
    assert not np.isclose(list(more.others), 50.0).any()


@pytest.mark.parametrize("step", [5000.0, 10_000.0])
def test_a_narrow_range_does_not_hide_the_other_round_numbers(step):
    """Within 5,000 of a limit at 50,000 there is no second value that people round to as often.
    All of these tables without any bunching had a pile."""
    p = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = heaped(rng, step=step, x=rng.uniform(10_000, 90_000, 3000))
        e = excess_mass(x, 50_000.0, rng, within=5000.0, replicas=199)
        assert e.round_step == 10_000.0 and len(e.others) >= 5
        p.append(e.p_value)
    assert np.mean(np.array(p) <= 0.05) <= 0.1


def test_a_pile_is_not_mistaken_for_one_when_other_places_have_it_too():
    rng = np.random.default_rng(5)
    alone = np.r_[rng.uniform(0, 100, 3000), rng.normal(50, 0.4, 120)]
    assert excess_mass(alone, 50.0, rng).elsewhere == 0
    everywhere = np.r_[alone, *(rng.normal(c, 0.4, 120) for c in range(7, 100, 14))]
    e = excess_mass(everywhere, 50.0, rng)
    assert e.p_value > 0.05 or e.elsewhere > 0.05


def test_a_narrower_range_does_not_lose_the_pile():
    rng = np.random.default_rng(3)
    x = np.r_[rng.uniform(15, 35, 4000), rng.uniform(24.6, 25, 300)]
    for within in (None, 5.0, 2.0):
        e = excess_mass(x, 25.0, rng, within=within)
        assert e.p_value <= 0.001 and e.side == "below"
        assert e.excess == pytest.approx(300, abs=60) and e.n == 4300


@pytest.mark.parametrize("x, t, why", [
    (np.arange(30.0), 15.0, "too few rows (30)"),
    (np.tile(np.arange(1.0, 6.0), 200), 3.0, "different values (5)"),
    (np.arange(800.0), 400.0, "do not vary"),
    (np.linspace(0, 1, 500), 7.0, "outside the bulk"),
    (np.linspace(0, 1, 500), 0.92, "too close to the edge"),
    (np.full(500, np.nan), 0.0, "too few rows (0)"),
])
def test_what_cannot_be_tested_is_said_and_never_a_number(x, t, why):
    e = excess_mass(x, t, np.random.default_rng(0))
    assert why in e.reason
    assert np.isnan([e.excess, e.se, *e.ci, e.p_value, e.share, e.response, e.elasticity]).all()
    assert e.edges.size == e.observed.size == e.expected.size == 0


def test_the_same_generator_gives_the_same_answer():
    x = np.random.default_rng(1).normal(size=800)
    a, b = (excess_mass(x, 0.5, np.random.default_rng(7)) for _ in range(2))
    assert a.p_value == b.p_value and a.excess == b.excess


def test_the_round_values_tried_are_few_and_cover_the_bulk():
    rng = np.random.default_rng(0)
    pay = rng.lognormal(np.log(38_000), 0.45, 3000)
    tried = round_values(pay)
    assert 15 <= tried.size <= 40 and {20_000.0, 40_000.0, 62_500.0} <= set(tried)
    assert np.quantile(pay, 0.02) <= tried.min() and tried.max() <= np.quantile(pay, 0.98)
    # over many orders of magnitude the leading digit is what is round
    size = 10 ** rng.uniform(18, 26, 500)
    assert {1e20, 2e23, 5e24, 1e25} <= set(round_values(size)) and round_values(size).size <= 40
    assert round_values(np.full(200, 3.0)).size == 0


QUIET = {
    "income": lambda r, n: r.lognormal(np.log(38_000), 0.45, n).round(0),
    "height": lambda r, n: r.normal(170, 8, n).round(1),
    "two humps": lambda r, n: np.where(r.random(n) < 0.4, r.normal(60, 5, n), r.normal(80, 7, n)),
    "rounded income": lambda r, n: _rounded(r, n),
    "over many orders": lambda r, n: 10 ** r.normal(23, 1.5, n),
}


def _rounded(rng, n):
    """Incomes of which every third is told in thousands and every seventh in five thousands."""
    x, luck = rng.lognormal(np.log(38_000), 0.45, n).round(0), rng.random(n)
    return np.where(luck < 0.3, x.round(-3), np.where(luck < 0.45, 5000 * (x / 5000).round(), x))


@pytest.mark.parametrize("name", QUIET)
def test_a_search_over_all_round_values_stays_quiet(name):
    """The more places are tried, the more often one looks like a pile. The p-value counts all
    of them, and a hump of the distribution is wider than what an open search may call a pile."""
    p = [find_pile(QUIET[name](np.random.default_rng([s, 7]), n), np.random.default_rng(s)).p_value
         for s in range(10) for n in (800, 3000)]
    assert np.isfinite(p).all() and np.sum(np.array(p) <= 0.05) <= 3 and np.min(p) > 0.001


@pytest.mark.parametrize("exact", [False, True])
def test_a_pile_is_found_although_nobody_named_the_threshold(exact):
    """Half of those who would earn up to 12% more than 40,000 stay at or just below it."""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.lognormal(np.log(38_000), 0.45, 3000)
        go = (x > 40_000) & (x < 44_800) & (rng.random(x.size) < 0.5)
        x[go] = 40_000 if exact else 40_000 - rng.exponential(480, go.sum())
        e = find_pile(x.round(0), rng)
        assert e.p_value < 0.01 and e.threshold == 40_000 and e.tried > 15
        assert e.side == ("above" if exact else "below") and e.ci[0] < 1.1 * go.sum()
        named = excess_mass(x.round(0), 40_000, np.random.default_rng(seed))
        assert named.tried == 1 and named.p_value < 0.01


def test_a_pile_is_found_in_sizes_over_many_orders_of_magnitude():
    """Models trained with just under 1e25 operations, to stay below a duty to report."""
    rng = np.random.default_rng(3)
    x = 10 ** rng.uniform(20, 27, 1500)
    go = (x > 1e25) & (x < 3e25) & (rng.random(x.size) < 0.7)
    x[go] = 1e25 * (1 - rng.exponential(0.03, go.sum()))
    e = find_pile(x, rng)
    assert e.p_value < 0.01 and e.threshold == 1e25 and e.side == "below"


def test_how_clear_a_pile_is_does_not_depend_on_the_random_numbers():
    """Its p-value lies so far out that nobody sees it directly. Told from the twenty largest of
    199 replicas it was up to thirty times too small, about 3 in 10,000 with 40,000 of them."""
    rng = np.random.default_rng(2)
    pay = rng.lognormal(np.log(38_000), 0.45, 3000)
    go = (pay > 40_000) & (pay < 44_800) & (rng.random(3000) < 0.5)
    pay[go] = 40_000 - rng.exponential(480, go.sum())
    p = [find_pile(pay.round(0), np.random.default_rng(seed)).p_value for seed in range(8)]
    assert min(p) > 3e-5 and max(p) < 3e-3
