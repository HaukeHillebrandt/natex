"""The parts of the discontinuity search, each on data whose truth is known."""

import re
from dataclasses import replace
from math import comb

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import norm

from natex.estimate.held import as_numbers
from natex.estimate.local2sls import outcome_jump, ratio_interval
from natex.rdd.evidence import STRONG, _apart, _maybe_a_result, place
from natex.rdd.roles import (
    copies,
    determined,
    groupings,
    not_measured,
    numbers_rows,
    steady,
    units,
)
from natex.rdd.search import (
    Search,
    _describe,
    _surface,
    corrected,
    plane,
    search_across,
    search_along,
)
from natex.sweep.breaks import row_scanner
from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import benjamini_hochberg
from natex.validate.density import NOTHING, heaps, row_jump
from natex.validate.placebo import covariate_jump, perfect_split


def numeric(name, values):
    return Variable(name, name, "numeric", np.asarray(values, dtype=float))


def draws(n, seeds=40):
    """(generator, running variable) of ``seeds`` tables; the cutoff is 70."""
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        yield rng, rng.uniform(40, 100, n)


# -- which column may play which part --------------------------------------------------------


def test_labels_and_record_numbers_measure_nothing():
    rng = np.random.default_rng(0)
    count, mixed = np.arange(200.0), rng.permutation(200).astype(float)
    assert "identifier" in not_measured("student_id", mixed)
    for name in ("zip", "distid", "zipcode", "statefips", "county"):  # from published tables
        assert "identifier" in not_measured(name, rng.integers(100, 200, 200).astype(float))
    assert numbers_rows(count) and numbers_rows(count + 1001)
    for values in (count - 100, mixed, np.repeat(count, 2), count / 2):
        assert not numbers_rows(values)
    for name, values in (("points", mixed), ("age", rng.integers(18, 80, 200).astype(float)),
                         ("income", np.sort(rng.normal(size=200))),
                         ("pop", np.round(1000 * 1.01 ** count))):  # a town that grows
        assert not_measured(name, values) is None


def test_only_the_finest_of_several_copies_is_searched():
    x = np.random.default_rng(0).uniform(0, 100, 400)
    table = [
        numeric("rounded", np.round(x / 5) * 5),
        numeric("celsius", x),
        numeric("kelvin", x + 273),
        numeric("other", x[::-1]),
    ]
    assert copies(table) == {"rounded": "celsius", "kelvin": "celsius"}


def test_two_traits_of_a_person_are_no_copies_of_each_other():
    """With five rows for each of many people, every score goes with one distance and back. The
    distance was called a copy of the score, so no cutoff in it was ever found."""
    score, distance = np.random.default_rng(0).normal(size=(2, 300)).repeat(5, axis=1)
    table = [numeric("score", score), numeric("distance", distance),
             numeric("miles", -distance / 1.6),
             numeric("points", 100 * norm.cdf(score))]
    assert copies(table) == {"miles": "distance", "points": "score"}


def test_ten_rows_of_one_firm_are_a_unit_and_an_age_band_is_none():
    rng = np.random.default_rng(0)
    firm = np.repeat(np.arange(40), 10)
    size = rng.uniform(0, 100, 40)[firm] + rng.normal(0, 0.1, 400)
    treated = rng.integers(0, 2, 40)[firm].astype(float)
    df = pd.DataFrame({"firm": [f"f{i}" for i in firm], "size": size, "treated": treated})
    ids = units(groupings(build_table(df), df, treated), treated, [size])
    assert np.unique(ids).size == 40
    assert steady(size, ids) is not None and steady(rng.uniform(0, 100, 400), ids) is None

    age = rng.uniform(20, 80, 400)
    band = pd.DataFrame({"age": age, "band": pd.cut(age, 12).astype(str)})
    old = (age > 50).astype(float)
    assert units(groupings(build_table(band), band, old), old, [age]) is None


def waves(rng, people=300, years=5):
    """A panel person by person: each has a score of their own and got the treatment or not."""
    who = np.repeat(np.arange(people), years)
    score = rng.normal(size=people)
    treated = rng.random(people) < np.where(score >= 0, 0.9, 0.1)
    return pd.DataFrame({"person": [f"p{i}" for i in who], "score": score[who],
                         "points": np.round(50 + 20 * score[who]), "treated": treated[who] * 1.0,
                         "year": 2000.0 + np.tile(np.arange(years), people)})


def units_of(df, *along):
    treated = df["treated"].to_numpy()
    return units(groupings(build_table(df), df, treated), treated,
                 [df[name].to_numpy(dtype=float) for name in along])


@pytest.mark.parametrize("order", [["person"], ["year", "person"], ["points", "year"]])
def test_people_with_a_score_of_their_own_are_units_in_any_order(order):
    """Every score belongs to one person, as every age belongs to one age band. So people were
    no units unless the file happened to list them one by one, and in a file sorted by year no
    outcome was measured: it followed from the score."""
    df = waves(np.random.default_rng(0)).sort_values(order, kind="stable").reset_index(drop=True)
    for along in (["score"], ["points"], ["score", "points"]):
        assert np.unique(units_of(df, *along)).size == 300
    grade = df.assign(name=df["points"].astype(str)).drop(columns="person")
    assert units_of(grade.sample(frac=1, random_state=0), "points") is None  # a label of a value


@pytest.mark.parametrize("order", [["treated"], ["treated", "score"], ["town", "score"],
                                   ["town", "treated", "score"]])
def test_a_sorted_file_does_not_consist_of_a_few_people(order):
    """Where ids are lost, neighbours with one treatment and nearly one score pass for one
    person. Neighbours in a sorted file are close, too: 3,000 rows passed for 2, 669 or 167
    people, and a clear cutoff was lost."""
    rng = np.random.default_rng(1)
    score, skewed = rng.normal(size=3000), np.exp(rng.normal(size=3000))
    for x in (score, -score, skewed, np.round(50 + 20 * score)):
        above = x >= np.median(x)
        df = pd.DataFrame({"score": x, "town": rng.integers(0, 40, 3000),
                           "treated": (rng.random(3000) < np.where(above, 0.9, 0.1)) * 1.0})
        for t in (df["treated"], 1 - df["treated"], above * 1.0):
            one = df.assign(treated=t).sort_values(order)
            assert units_of(one[["score", "treated"]], "score") is None


@pytest.mark.filterwarnings("error")
def test_odd_columns_are_searched_for_units_without_a_warning():
    rng = np.random.default_rng(3)
    first, tiny = np.r_[1.0, np.zeros(59)], 1e-20 * rng.random(30)[np.repeat(np.arange(30), 2)]
    df = pd.DataFrame({"score": rng.normal(size=60), "tiny": tiny, "treated": first,
                       "person": np.repeat([f"p{i}" for i in range(30)], 2)})
    assert units_of(df[["score", "treated"]], "score") is None
    assert np.unique(units_of(df.assign(treated=tiny > 5e-21), "tiny")).size == 30


def test_people_who_lost_their_ids_are_still_found():
    rng = np.random.default_rng(2)
    for years in (3, 5, 20):
        df = waves(rng, 1500 // years, years)
        moves = df["score"] + 0.05 * rng.normal(size=len(df))
        ages = np.round(45 + 17 * df["score"]) + np.tile(np.arange(years), 1500 // years)
        for x in (df["score"], df["points"], moves, ages):
            found = units_of(pd.DataFrame({"score": x, "treated": df["treated"]}), "score")
            assert 0.6 * 1500 / years < np.unique(found).size < 1.4 * 1500 / years


@pytest.mark.parametrize("compute", [
    lambda x: 32 + 1.8 * x, np.log, np.square, lambda x: np.abs(x - 70),
    lambda x: np.maximum(x - 70, 0), lambda x: np.floor(x / 10) * 10])
def test_columns_computed_from_the_running_variable_are_recognised(compute):
    for _, x in draws(300, 20):
        assert determined(x, compute(x), 70.0)
        assert determined(np.round(x), compute(np.round(x)), 70.0)


def test_a_tax_that_half_of_the_people_do_not_pay_still_tells_their_income_group():
    """Rows at tax = 0 have many incomes. They hid that the group follows from the tax, so
    that the group "jumped" where the tax reaches 3."""
    for _, income in draws(400, 20):
        tax = np.maximum(income - 70, 0).round(1)
        assert determined(tax, np.floor(income / 10), 3.0)


def test_columns_with_a_life_of_their_own_are_not():
    for rng, x in draws(300, 20):
        own = rng.normal(size=300)
        for y in (own, 0.95 * x + own, (own > 1.5).astype(float), np.sort(own)):
            assert not determined(np.round(x), y, 70.0)
        # the value of a school, repeated for each of its pupils
        assert not determined(np.tile(x, 5), np.tile(own, 5), 70.0)
        cells = np.linspace(40, 100, 60)  # a precise table with one row per age
        assert not determined(cells, cells / 60 + 0.1 * (cells >= 70)
                              + rng.normal(0, 0.005, 60), 70.0)


def test_drawn_shares_are_measured_like_the_data_they_are_compared_with():
    """Forty scores with fifty rows each: the rows also tell how much the shares scatter."""
    rng = np.random.default_rng(0)
    score = rng.integers(0, 40, 2000).astype(float)
    passed = rng.binomial(1, 0.3 + 0.3 * (score >= 20)).astype(float)
    scanner, bins = row_scanner(score, kinds=("jump",))
    found = scanner.scan(bins.mean(passed), rng, replicas=99, rows=passed)["jump"]
    assert scanner.gains(passed[:, None], "jump")[0] == pytest.approx(found.gain)


# -- checks at a frozen cutoff ----------------------------------------------------------------


def test_the_chance_of_a_perfect_separation_is_counted():
    x = np.arange(20.0)
    y = (x >= 8).astype(float)
    assert perfect_split(x, y, 8.0) == (0.0, 1.0, pytest.approx(2 / comb(20, 8)))
    pairs = np.arange(20) // 2  # ten units with two rows each
    assert perfect_split(x, y, 8.0, pairs)[2] == pytest.approx(2 / comb(10, 4))
    assert perfect_split(x, np.r_[y[:-1], 0.0], 8.0) is None


def test_a_covariate_is_rejected_when_it_jumps_and_seldom_otherwise():
    p = {name: [] for name in ("smooth", "one sd", "town", "town moves")}
    for rng, x in draws(500):
        up, age = x >= 70, 40 + 0.2 * x + rng.normal(0, 10, 500)
        town = rng.choice(["a", "b", "c", "d"], 500)
        for name, column in (("smooth", age), ("one sd", age + 10 * up), ("town", town), (
                "town moves", np.where(up & (rng.random(500) < 0.5), "a", town))):
            p[name].append(covariate_jump(x, column, 70.0)[0] <= 0.05)
    share = {name: np.mean(hits) for name, hits in p.items()}
    assert share["smooth"] <= 0.15 and share["town"] <= 0.15
    assert share["one sd"] >= 0.7 and share["town moves"] >= 0.6


@pytest.mark.parametrize("whole", [False, True])
def test_moved_rows_are_noticed_and_honest_rows_seldom_accused(whole):
    """Half of the rows within 3 points below the cutoff get themselves above it. That leaves
    a dip and a bump but no lasting change, so a test for a new level saw it in 1 of 3."""
    accused = noticed = 0
    for rng, x in draws(1000, 30):
        x = np.floor(x) if whole else x
        accused += row_jump(x, 70.0, rng, replicas=99).passed is False
        x[(x >= 67) & (x < 70) & (rng.random(1000) < 0.5)] += 3
        jump = row_jump(x, 70.0, rng, replicas=99)
        noticed += jump.passed is False and jump.ratio > 1.5
    assert accused <= 4 and noticed >= 26


@pytest.mark.parametrize("shape, cutoff, n, mirrored", [
    ("even", 70.0, 300, False), ("even", 70.0, 1000, False), ("lopsided", 40.0, 3000, True)])
def test_a_gap_below_the_cutoff_is_noticed(shape, cutoff, n, mirrored):
    """Everybody a little below the cutoff got above it, just over it or as far above as he was
    below. Nobody is left in the gap, so the interval of the ratio reached from 0.2 to 336,587
    and excused the sorting. In the lopsided tables it came from a curve much stiffer than the
    best one, which sees no jump at all."""
    noticed = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, n) if shape == "even" else rng.lognormal(3, 0.8, n)
        low = (x < cutoff) & (x > cutoff - 4)
        x[low] = 2 * cutoff - x[low] if mirrored else cutoff + rng.uniform(0, 2, int(low.sum()))
        noticed += row_jump(x, cutoff, rng, replicas=99).passed is False
    assert noticed == 20


def test_a_lopsided_distribution_is_no_sorting():
    """Incomes and waiting times are most common just below their middle and thin out slowly. No
    smooth curve of a few pieces follows that exactly, so honest rows were accused in 46 of 300
    tables (12 now). A check that accuses has to show an interval without equal numbers, too."""
    middle = float(np.exp(3))
    accused = noticed = 0
    for seed in range(80):
        rng = np.random.default_rng(seed)
        x = rng.lognormal(3, 0.8, 1000)
        accused += row_jump(x, middle, rng, replicas=99).passed is False
        x[(x >= middle - 3) & (x < middle) & (rng.random(1000) < 0.5)] += 3
        noticed += row_jump(x, middle, rng, replicas=99).passed is False
    assert accused <= 6 and noticed >= 70


@pytest.mark.parametrize("firms, years, growth", [(500, 4, 0.05), (1000, 2, 0.25), (200, 5, 0.05)])
def test_firms_that_get_over_the_cutoff_in_some_years_are_noticed(firms, years, growth):
    """Firms just below a threshold report a little more in every second case. A firm hardly
    changes and is one observation, but its average over the years hides what it reported."""
    accused = noticed = 0
    firm = np.repeat(np.arange(firms), years)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        size = rng.normal(0, 0.5, firms)[firm] + np.cumsum(
            rng.normal(0, growth, (firms, years)), axis=1).ravel()
        accused += row_jump(size, 0.0, rng, firm, replicas=99).passed is False
        pushed = (size < 0) & (size > -0.1) & (rng.random(size.size) < 0.6)
        size[pushed] *= -rng.random(int(pushed.sum()))
        noticed += row_jump(size, 0.0, rng, firm, replicas=99).passed is False
    assert accused <= 3 and noticed >= 17


def test_a_long_tail_does_not_blur_the_count_at_the_cutoff():
    """A few incomes of a million stretched the bins until 30,000 lay in the fifth of them."""
    accused = noticed = 0
    for rng, _ in draws(1, 20):
        x = np.exp(rng.normal(10.3, 1.3, 4000)).round()
        accused += row_jump(x, 30_000.0, rng, replicas=99).passed is False
        x[(x < 30_000) & (x > 25_000) & (rng.random(4000) < 0.5)] += 5000
        noticed += row_jump(x, 30_000.0, rng, replicas=99).passed is False
    assert accused <= 2 and noticed >= 18


def test_guessed_values_are_told_from_skewed_ones():
    """Guesses pile up at round numbers: at each of them lie more rows than next to it. Rows
    that become rarer and rarer, or pile up at zero alone, are no guesses."""
    rng = np.random.default_rng(0)
    points, dollars = rng.uniform(0, 30, 1000), np.exp(rng.normal(10.8, 0.6, 5000))
    guess = rng.random(5000) < 0.4
    assert heaps(np.where(guess[:1000], 5 * np.round(points / 5), np.round(points))) == 5
    assert heaps(np.where(guess, 1000 * np.round(dollars / 1000), np.round(dollars))) == 1000
    age = rng.uniform(20, 80, 1000)
    assert heaps(np.where(guess[:1000], 10 * np.round(age / 10), np.floor(age))) == 10
    for honest in (np.floor(rng.exponential(10, 5000)), np.where(guess, 0, np.floor(points[0] + 60
                   * rng.random(5000))), np.floor(age) + 0.5, np.where(guess[:1000], 65,
                   np.floor(age)), np.round(dollars), points):
        assert heaps(honest) is None


def test_too_few_rows_to_count_are_no_pass():
    jump = row_jump(np.random.default_rng(0).uniform(40, 100, 45), 70.0, np.random.default_rng(0))
    assert jump.passed is None and np.isnan(jump.p_value) and "too few rows" in jump.note
    jump = row_jump(np.random.default_rng(0).uniform(40, 100, 80), 70.0, np.random.default_rng(0))
    assert jump.passed is None and jump.high / jump.low > 3  # tested, but anything is possible


def test_pupils_who_share_the_value_of_their_school_raise_no_doubt():
    """Ten pupils have the poverty of their school, also in a file that does not name schools.
    The steps between schools looked like gaps, and every fourth honest rule was doubted."""
    doubted = accused = 0
    for rng, x in draws(200):
        pupils = np.repeat(x.round(1), 10)
        doubted += _apart(pupils, 70.0)
        accused += row_jump(pupils, 70.0, rng, replicas=99).passed is False
    assert doubted <= 3 and accused <= 3


def test_the_effect_and_its_interval_are_right():
    """The treatment rises by 60 points and moves the outcome by 1. The difference of plain
    means, which ignores the trend, says 1.8."""
    inside = ratio = moved = 0
    plain = []
    for rng, x in draws(800, 60):
        t = (rng.random(800) < np.where(x >= 70, 0.8, 0.2)).astype(float)
        o = outcome_jump("y", x, 0.03 * x + t + rng.normal(size=800), t, 70.0)
        inside += o.low <= 0.6 <= o.high
        ratio += o.per_treated_low <= 1 <= o.per_treated_high
        moved += o.p_value <= 0.05
        plain.append(o.wald)
    assert inside >= 52 and ratio >= 52 and moved >= 35
    assert np.median(plain) > 1.5


def test_columns_fixed_before_the_treatment_narrow_the_interval():
    """Income explains 90% of the outcome. Held constant, it no longer hides the effect."""
    inside, narrower, moved = 0, [], np.zeros(2)
    for rng, x in draws(600, 30):
        t = (rng.random(600) < np.where(x >= 70, 0.8, 0.2)).astype(float)
        fixed = pd.DataFrame({"income": rng.normal(size=600),
                              "region": rng.choice(["n", "s"], 600)})
        y = 0.03 * x + t + 3.0 * fixed["income"].to_numpy() + rng.normal(size=600)
        alone, held = (outcome_jump("y", x, y, t, 70.0, held=h) for h in (None, as_numbers(fixed)))
        assert (alone.held, held.held) == ((), ("income", "region"))
        inside += (held.low <= 0.6 <= held.high
                   and held.per_treated_low <= 1 <= held.per_treated_high)
        narrower.append((held.high - held.low) / (alone.high - alone.low))
        moved += [alone.p_value <= 0.05, held.p_value <= 0.05]
    assert inside >= 25 and np.median(narrower) < 0.45 and moved[1] > moved[0] + 5


@pytest.mark.parametrize("n_units", [None, 90])
def test_the_error_of_an_effect_includes_that_of_the_columns_held_constant(n_units):
    """Eight slopes follow the 90 rows, or units, that they are fitted to: what is left scatters
    less than it should. The squared error of an effect came out 17% too small."""
    seen = []
    for seed in range(150):
        rng = np.random.default_rng(seed)
        unit = np.arange(90) if n_units is None else np.repeat(np.arange(n_units), 3)
        x, W, own = rng.uniform(-1, 1, 90), rng.normal(size=(90, 8)), rng.normal(size=90)
        rows, X = np.ones(unit.size, dtype=bool), np.c_[np.ones(90), x]
        label = None if n_units is None else unit
        held = as_numbers(pd.DataFrame(W[unit])).among(rows, x[unit, None], label)
        y = (x + W.sum(axis=1) + own)[unit]
        rest = y - held.say(y, X[unit], rows, unit=label)
        left = rest - X[unit] @ np.linalg.lstsq(X[unit], rest, rcond=None)[0]
        both = np.c_[X, W]
        true = np.linalg.inv(both.T @ both)[1, 1]  # with an own deviation of variance one
        seen.append((left**2).mean() * 90 / 88 * np.linalg.inv(X.T @ X)[1, 1] / true)
    assert np.mean(seen) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("groups", [[-1, 70, 101], [-1, 20, 40, 70, 101]])
def test_an_age_group_does_not_take_the_jump_at_an_age_limit_away(groups):
    """It is only another name for the age, and changes exactly where the rule starts. Held
    constant, it doubled one jump and hid the next one from the search."""
    rng = np.random.default_rng(0)
    age, own = rng.uniform(0, 100, 900), rng.normal(size=900)
    t = (rng.random(900) < np.where(age >= 70, 0.8, 0.2)).astype(float)
    y = 0.03 * age + t + own + rng.normal(size=900)
    group = pd.cut(age, groups, labels=False)
    fixed = pd.DataFrame({"group": group, "name": group.astype(str), "own": own})
    found = search_along(numeric("age", age), t, None, rng, 99, held=as_numbers(fixed))
    best = min(found.tests, key=lambda b: max(b.p_value, b.p_sharp))
    assert found.held == ("own",) and max(best.p_value, best.p_sharp) < 0.01
    assert best.cutoff == pytest.approx(70, abs=1.5)
    alone, both = (outcome_jump("y", age, y, t, 70.0, held=as_numbers(fixed[names]))
                   for names in (["own"], ["group", "name", "own"]))
    assert alone.held == both.held == ("own",)
    assert (both.estimate, both.per_treated) == (alone.estimate, alone.per_treated)


def with_a_job(seed, raise_by):
    """A training for all scores from 70 on. One in three gets a job by it, mostly people who
    earn less, and every wage rises by ``raise_by`` (3 is about one standard deviation)."""
    rng = np.random.default_rng(seed)
    x, able = rng.uniform(0, 100, 4000), rng.normal(size=4000)
    t = (x >= 70).astype(float)
    job = rng.random(4000) < expit(3 * able + 3 * t - 1)
    return x, np.where(job, 10 + 3 * able + raise_by * t + rng.normal(size=4000), np.nan), t


def test_wages_of_other_people_are_no_effect():
    """Nobody's wage changes, but more people have one, so the mean of the known wages falls.
    That was called an effect in 29 of 40 tables."""
    found = [outcome_jump("wage", *with_a_job(seed, 0.0), 70.0) for seed in range(10)]
    assert sum(o.p_value <= 0.05 for o in found) <= 1
    assert re.fullmatch(r"known for \d\d% of the rows just below the cutoff and \d\d% just above, "
                        "which may be all that differs", found[0].reason)


def test_a_large_effect_survives_the_worst_case_of_unknown_wages():
    """The interval allows for the case that only the lowest, or only the highest wages are
    missing. Without that it held the truth in 11 of 40 tables."""
    found = [outcome_jump("wage", *with_a_job(seed, 9.0), 70.0) for seed in range(10)]
    assert all(o.p_value <= 0.05 and "known for" in o.note for o in found)
    close = outcome_jump("wage", *with_a_job(70, 5.0), 70.0)  # the interval ends beside 0
    assert 0 < close.low < 0.1 and close.p_value <= 0.05
    assert sum(o.low <= 9 <= o.high and o.per_treated_low <= 9 <= o.per_treated_high
               for o in found) >= 9


def test_a_weak_treatment_jump_gives_no_bounded_ratio():
    V = np.array([[0.04, 0.0], [0.0, 0.04]])
    assert ratio_interval(np.array([1.0, 0.1]), V, 200) == (-np.inf, np.inf)
    low, high = ratio_interval(np.array([1.0, 2.0]), V, 200)
    assert 0 < low < 0.5 < high < 1


@pytest.mark.parametrize("outcome, effect", [
    (lambda rng, n: rng.normal(size=n), 5), (lambda rng, n: rng.gamma(2, 1, n), 14),
    (lambda rng, n: rng.uniform(0, 1, n), 1.1)], ids=["normal", "skewed", "bounded"])
def test_an_outcome_that_separates_the_arms_of_a_trial_is_recognised(outcome, effect):
    """Treated and untreated rows of a trial lie apart when the effect is huge; the outcome
    then looks like a running variable with a perfect rule, but both groups end there."""
    seen, honest = [], []
    for rng, x in draws(200, 40):
        y = outcome(rng, 200) + effect * (np.arange(200) % 2)
        if y[1::2].min() > y[::2].max():
            seen.append(_apart(y, y[1::2].min()))
        honest.append(_apart(x, 70.0))
    assert len(seen) >= 15 and np.mean(seen) >= 0.95 and sum(honest) <= 4


def test_groups_that_differ_in_several_columns_are_recognised():
    """With enough columns some straight boundary sorts any two groups that differ, and it is
    drawn where the rows leave room for it. That passed for a rule in 8 of these 42 tables."""
    def doubted(z, t, rng):
        found = search_across([numeric(f"z{j}", v) for j, v in enumerate(z.T)], t, None, rng)
        return [_maybe_a_result(b, NOTHING, None, rng) is not None
                for b in found.tests if b.decides]

    groups, honest = [], []
    for treated, narrow, wide in ((0.5, 1, 1), (0.15, 1, 1), (0.5, 0.6, 1.6)):
        for rng, _ in draws(300, 30):
            t = (rng.permutation(300) < 300 * treated).astype(float)
            noise = 0.6 * rng.normal(size=(300, 1)) + 0.8 * rng.normal(size=(300, 12))
            z = (2 * t[:, None] * rng.uniform(0.5, 1.5, 12)
                 + np.where(t[:, None] == 1, wide, narrow) * noise)
            groups += doubted(z, t, rng) if plane((z - z.mean(0)) / z.std(0), t) else []
    for rng, _ in draws(200, 30):
        z = rng.uniform(0, 10, (200, 3))
        honest += doubted(z, (z.sum(axis=1) >= 16).astype(float), rng)
    assert len(groups) > 40 and np.mean(groups) >= 0.95
    assert len(honest) == 30 and sum(honest) <= 1


# -- the search -------------------------------------------------------------------------------


@pytest.mark.parametrize("columns, jump", [(1, 0.5), (1, 0.0), (2, 1.1)])
def test_a_column_older_than_the_treatment_no_longer_hides_a_cutoff(columns, jump):
    """The paper lets every column into the background. When an older column explained most of a
    treatment, natex found 0 of 24 cutoffs without it, and 15 with it held constant."""
    right, clear = np.zeros(2), np.zeros(2)
    for rng, _ in draws(700, 12):
        z, older = rng.random((700, columns)), rng.normal(size=700)
        t = older + jump * (z.sum(axis=1) >= columns / 2) + 0.5 * rng.normal(size=700)
        vs = [numeric(f"z{j}", v) for j, v in enumerate(z.T)]
        search = search_along if columns == 1 else search_across
        for i, held in enumerate((None, as_numbers(pd.DataFrame({"older": older})))):
            found = search(*(vs if columns == 1 else [vs]), t, None, rng, 99, held=held)
            assert found.held == (("older",) if held else ())
            best = min(found.tests, key=lambda b: max(b.p_value, b.p_sharp), default=None)
            if best is not None and max(best.p_value, best.p_sharp) <= 0.05:
                clear[i] += 1
                right[i] += abs(best.normal @ (best.center - 0.5)) < 0.1
    if jump:
        assert right[1] >= 6 and right[1] >= right[0] + 5
    else:
        assert clear[1] <= 1


def test_a_rule_and_a_small_table_are_searched_as_they_are():
    rng = np.random.default_rng(0)
    x, older = rng.uniform(0, 100, 300), pd.DataFrame(rng.normal(size=(300, 40)))
    rule = search_along(numeric("x", x), (x >= 60) * 1.0, None, rng, held=as_numbers(older[[0]]))
    assert rule.held == () and rule.tests[0].rule and rule.tests[0].above == 1.0
    t = older[0].to_numpy() + (x >= 60)
    assert search_along(numeric("x", x), t, None, rng, held=as_numbers(older)).held == ()


def test_a_fuzzy_cutoff_is_found_where_it_is():
    found = 0
    for rng, x in draws(1000, 10):
        t = (rng.random(1000) < np.where(x >= 70, 0.8, 0.2)).astype(float)
        best = search_along(numeric("score", x), t, None, rng).tests[0]
        found += best.p_value <= 0.01 and abs(best.cutoff - 70) < 3 and best.below < best.above
        assert not best.rule and best.p_sharp <= 0.05
    assert found == 10


def test_two_steps_do_not_hide_each_other():
    """Few retire before 60, many from 60 on and most from 65 on. A single cutoff describes that
    no better than a steep curve does: both were found in 3 of 40 tables with 3000 people."""
    found = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        age = rng.integers(15, 90, 3000).astype(float)
        retired = rng.random(3000) < np.select([age >= 65, age >= 60], [0.8, 0.4], 0.05)
        search = search_along(numeric("age", age), retired.astype(float), None, rng)
        corrected({("retired", frozenset(["age"])): search}, benjamini_hochberg)
        found += {60.0, 65.0} <= {b.cutoff for b in search.tests
                                  if b.significant and b.p_sharp_corrected <= 0.05}
    assert found >= 6


@pytest.mark.parametrize("counts", ["this year", "usually"])
def test_firms_that_cross_a_cutoff_in_some_years_show_it(counts):
    """From some size on 85% of firms are audited, below it 10%. Staff changes a little from year
    to year. The averages of the firms blur a rule for the staff of the year (found in 8 of 60
    tables), and the years blur a rule for the usual staff (10 of 60)."""
    found = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        firm = np.repeat(np.arange(60), 10)
        usual = rng.normal(0, 1, 60)[firm]
        staff = usual + rng.normal(0, 0.13, 600)
        large = (staff if counts == "this year" else usual) >= 0.3
        audited = (rng.random(600) < np.where(large, 0.85, 0.1)).astype(float)
        best = min(search_along(numeric("log_staff", staff), audited, firm, rng).tests,
                   key=lambda b: b.p_value)
        found += best.p_value <= 0.001 and best.p_sharp <= 0.05 and abs(best.cutoff - 0.3) < 0.2
    assert found >= 6


def test_an_oblique_boundary_needs_the_search_over_pairs():
    for seed in range(4):
        rng = np.random.default_rng(seed)
        a, b = rng.uniform(0, 100, (2, 500))
        t = (rng.random(500) < np.where(a + b >= 100, 0.9, 0.1)).astype(float)
        best = search_across([numeric("a", a), numeric("b", b)], t, None, rng).tests[0]
        assert best.p_value <= 0.01
        assert np.abs(best.normal).min() > 0.5  # it crosses both variables
        where, cutoff, _ = place(best)
        assert np.isnan(cutoff) and where.startswith(("a + ", "b + "))


def test_an_oblique_boundary_does_not_depend_on_luck():
    """Only 20 of the largest neighbourhoods were tried. Whether one of them lay on the boundary
    was luck, and the same table got p = 1e-12 with one seed and p = .001 with the next."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        a, b = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], 900).T
        t = (rng.random(900) < np.where(0.8 * a + 0.6 * b > 0.3, 0.9, 0.1)) * 1.0
        for luck in range(3):
            best = search_across([numeric("a", a), numeric("b", b)], t, None,
                                 np.random.default_rng([seed, luck])).tests[0]
            assert max(best.p_value, best.p_sharp) < 1e-5


def test_firms_cross_a_boundary_in_two_variables_as_well():
    """Averaged over the years, 60 firms were too few to be searched at all."""
    found = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        firm = np.repeat(np.arange(60), 10)
        z = rng.normal(0, 1, (60, 2))[firm] + rng.normal(0, 0.13, (600, 2))
        t = (rng.random(600) < np.where(z.sum(axis=1) >= 0.4, 0.85, 0.1)).astype(float)
        tests = search_across([numeric("staff", z[:, 0]), numeric("sales", z[:, 1])], t, firm,
                              rng).tests
        found += bool(tests) and tests[0].p_value <= 0.01
    assert found >= 7


def test_a_boundary_in_many_columns_is_told_in_a_short_sentence():
    """It listed every term, and the values of the first columns of the file instead of those
    that matter most."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 100, (600, 8))
    t = (z @ np.arange(8, 0, -1) >= 1800).astype(float)
    columns = [numeric(name, values) for name, values in zip("hgfedcba", z.T[::-1], strict=True)]
    where, _, _ = place(search_across(columns, t, None, rng).tests[0])
    assert re.fullmatch(r"a \+ [\d.]+ x b \+ [\d.]+ x c and [45] smaller terms = [\d.]+, "
                        r"near a = [\d.]+, b = [\d.]+, c = [\d.]+ and 5 more", where), where
    total, start = (
        float(re.search(p, where)[1]) for p in (r"terms = ([\d.]+)", r"near a = ([\d.]+)")
    )
    assert abs(total - 225) < 25 and 0 < start < 100  # 1800 divided by the weight of a


def test_a_steep_climb_between_two_levels_is_no_cutoff():
    """The chance of treatment climbs from 20% to 80% over a fifth of the range. Compared only
    with curves that go from 0 to 100%, this was taken for a jump in 13 of 80 tables."""
    taken = 0
    for seed in range(80):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 100, 300)
        t = (rng.random(300) < np.clip(0.2 + 0.6 * (x - 42) / 20, 0.2, 0.8)).astype(float)
        found = search_along(numeric("score", x), t, None, rng)
        corrected({("t", frozenset("z")): found}, benjamini_hochberg)
        taken += any(b.significant and b.p_sharp_corrected <= 0.05 for b in found.tests)
    assert taken <= 8


@pytest.mark.parametrize("kind, most", [("schools", 6), ("dose", 2)])
def test_a_steep_climb_of_shares_and_doses_is_no_cutoff(kind, most):
    """The share of pupils who get help climbs with the poverty of their school, and a dose with
    the weight: from 10% to 90% over a fifth of the range. Both were only compared with wavy
    curves, and passed for jumps in 12 and 17 of 60 tables."""
    taken = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n, per = (100, 10) if kind == "schools" else (1000, 1)
        x = rng.uniform(0, 100, n)
        chance = 1 / (1 + np.exp(-0.22 * (x - 50)))
        unit = np.repeat(np.arange(n), per)
        t = (rng.random(n * per) < chance[unit]).astype(float) if per > 1 else (
            100 * chance + rng.normal(0, 3, n))
        found = search_along(numeric("x", x[unit]), t, unit if per > 1 else None, rng)
        corrected({("t", frozenset("x")): found}, benjamini_hochberg)
        taken += any(b.significant and b.p_sharp_corrected <= 0.05 and b.first_stage_t >= STRONG
                     for b in found.tests)
    assert taken <= most


def test_rules_make_it_no_easier_for_other_places():
    """Five age bands are five rules with p near 0. Counted among the discoveries, they let a coin
    flip with p = 0.0008 pass for one of six (p = 0.01), although 100 places had been tried."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 300)
    luck = search_along(numeric("age", x), rng.integers(0, 2, 300).astype(float), None, rng)
    places = [replace(luck.tests[0], p_value=p) for p in (0.0008, *np.linspace(0.02, 1, 94))]
    searches = {("coin", frozenset(["age"])): Search(places)} | {
        (f"over {c}", frozenset(["age"])): search_along(
            numeric("age", x), (x >= c).astype(float), None, rng) for c in (20, 35, 50, 65, 80)}
    corrected(searches, benjamini_hochberg)
    band, coin = (searches[t, frozenset(["age"])].tests[0] for t in ("over 50", "coin"))
    assert band.decides and band.significant
    assert coin.p_corrected == pytest.approx(0.0008 * 95)


def clinics(seed, noise=0.0):
    """600 patients of 40 clinics. Clinics differ in size, in the year in which they were
    founded and in how often they treat."""
    rng = np.random.default_rng(seed)
    clinic = np.repeat(np.arange(40), 15)
    beds = rng.uniform(20, 200, 40)[clinic] + rng.normal(0, 1, 600) * noise
    often = 1 / (1 + np.exp(-rng.normal(0, 1.5, 40)))[clinic]
    return rng, pd.DataFrame({"clinic": [f"c{i}" for i in clinic], "beds": beds,
                              "age": rng.uniform(20, 90, 600),
                              "treated": rng.binomial(1, often).astype(float),
                              "founded": 1990 + rng.integers(0, 30, 40)[clinic]})


def copied(seed):
    """150 people, each of them four times, as after a join gone wrong."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": rng.uniform(20, 80, 150).round(),
                       "wealth": rng.normal(10, 0.7, 150).round(4),
                       "treated": rng.binomial(1, 0.4, 150).astype(float)})
    return rng, pd.concat([df] * 4, ignore_index=True)


@pytest.mark.parametrize("table, columns", [
    (clinics, ("beds", "age")), (clinics, ("beds", "founded")), (copied, ("age", "wealth")),
])
def test_rows_that_belong_together_are_no_boundary(table, columns):
    """A neighbourhood of similar clinics and ages holds three or four clinics. Counting their
    patients one by one, the habits of clinics looked like a boundary in 46 of 100 tables.
    Clinics founded in the same year are still several clinics, and a copied row is no news."""
    found = 0
    for seed in range(20):
        rng, df = table(seed)
        places = search_across([numeric(name, df[name]) for name in columns],
                               df["treated"].to_numpy(), None, rng).tests
        found += any(place.p_value <= 0.05 for place in places)
    assert found <= 3


def test_rows_of_a_single_firm_can_be_searched():
    """All rows on one side of a first cutoff were of one firm: the search divided by zero."""
    rng = np.random.default_rng(0)
    x = np.arange(400.0)
    firm = np.where(x < 200, 0, 1 + np.arange(400) % 20)
    t = (rng.random(400) < np.select([x < 100, x < 200], [0.1, 0.9], 0.5)).astype(float)
    best = search_along(numeric("score", x), t, firm, rng, 99).tests[0]
    assert best.p_value <= 0.01 and abs(best.cutoff - 100) < 5


def test_patients_count_as_clinics_only_where_clinics_differ():
    _, df = clinics(0, noise=5.0)
    treated = df["treated"].to_numpy()
    found = groupings(build_table(df), df, treated)
    for name in ("beds", "founded"):  # several clinics were founded in the same year
        assert np.unique(units(found, treated, [df[name].to_numpy(dtype=float)])).size == 40
    assert units(found, treated, [df["age"].to_numpy()]) is None  # all ages in every clinic


def test_a_rule_stays_exact_when_units_cross_the_cutoff_over_the_years():
    """Towns above 10,000 people get a subsidy, year by year. A town hardly grows and counts
    once, but its average over ten years is no reason to call the rule fuzzy."""
    rng = np.random.default_rng(0)
    town = np.repeat(np.arange(80), 10)
    growth = np.cumsum(rng.normal(0, 0.01, (80, 10)), axis=1).ravel()
    people = np.round(10_000 * np.exp(rng.normal(0, 0.5, 80)[town] + growth))
    subsidy = (people >= 10_000).astype(float)
    crossed = np.bincount(town, subsidy) % 10 > 0
    assert crossed.sum() >= 3
    found = search_along(numeric("people", people), subsidy, town, rng).tests
    assert len(found) == 1 and found[0].rule and found[0].gap[0] < 10_000 <= found[0].gap[1]

    # decided once by the average, while the yearly count scatters around the threshold
    mean = np.bincount(town, people) / 10
    lasting = (mean[town] >= 10_000).astype(float)
    found = search_along(numeric("people", people), lasting, town, rng).tests
    assert len(found) == 1 and found[0].rule

    # a rule that one town alone follows is no rule for towns
    one = search_along(numeric("people", people), (people >= np.sort(people)[-10]).astype(float),
                       town, rng).tests
    assert not any(b.rule for b in one)


def test_a_place_where_nothing_changes_is_no_rule():
    """Nobody near the place is treated, and the treatment starts far above it. The jump of
    0 with an error of 0 passed for a rule without exceptions."""
    x = np.random.default_rng(0).uniform(-1, 1, 400)
    for t in (x > 0.5, x > -0.5):
        below, above, strength = _describe(x, t.astype(float), 0.0, None)
        assert below == above and np.isnan(strength)


def test_a_boundary_needs_different_values_on_both_sides():
    """Whoever gets the subsidy pays no tax, so along the tax there is nobody to compare.
    A second column of noise used to hide that."""
    for seed in range(8):
        rng = np.random.default_rng(seed)
        income = rng.gamma(4, 12, 500) + 5
        tax, height = 0.2 * np.maximum(income - 45, 0), rng.normal(170, 10, 500)
        found = search_across([numeric("tax", tax), numeric("height", height)],
                              (income < 45).astype(float), None, rng)
        assert not [b for b in found.tests if b.p_value <= 0.05], seed


@pytest.mark.parametrize("least, most, cut, exceptions, few", [
    (1, 6, 4, 0.05, "x has only 6 different values"),
    (1, 9, 5, 0.05, "x has only 9 different values"),
    (1, 7, 5, 0.0, "x has only 7 different values"),
    (50, 66, 65, 0.0, "x has only 2 different values from there on"),
    (50, 66, 52, 0.05, "x has only 2 different values below it")])
def test_a_rule_that_few_values_show_is_named_with_the_reason(least, most, cut, exceptions, few):
    """The scan needs ten values and four on either side. Nothing was returned for these rules."""
    named = []
    for rng in map(np.random.default_rng, range(6)):
        x = rng.integers(least, most + 1, 800)
        t = (x >= cut) ^ (rng.random(800) < exceptions)
        found = search_along(numeric("x", x), t.astype(float), None, rng).tests
        named += [b for b in found if b.p_value <= 0.01]
    assert len(named) >= 5 and {(b.cutoff, b.few) for b in named} == {(cut, few)}


def test_a_zero_for_everybody_without_a_loan_is_no_cutoff_of_the_loan():
    """The amount follows from the approval. A single value below shows no rule."""
    for rng in map(np.random.default_rng, range(6)):
        approved = rng.integers(0, 2, 500)
        amount = approved * (rng.gamma(3, 4000, 500).round(-2) + 500)
        found = search_along(numeric("amount", amount), approved.astype(float), None, rng)
        assert not [b for b in found.tests if b.p_value <= 0.05]


def test_a_step_that_no_row_here_has_taken_does_not_erase_the_background():
    """An all-zero column used to turn the whole surface into NaN, and none of it was left."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 2))
    basis = _surface(z, [2, 2], 2, np.zeros((200, 1)))
    assert np.isfinite(basis).all() and basis.shape[1] >= 5
    assert np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8)
