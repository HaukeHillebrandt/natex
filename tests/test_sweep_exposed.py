"""Dates from which an amount matters more or less: size, checks, words, pictures, whole sweeps."""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_sweep_exposure import by_county, counties, flats, people

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.did import gap_effect
from natex.sweep.exposed import (
    _as_units_tell,
    _Case,
    _in_thirds,
    _reader,
    _told_step,
    amount_or_group,
    dose_of,
    examine_exposure,
    held_out,
    side_by_side,
    thirds_of,
)
from natex.sweep.exposure import slopes_of
from natex.sweep.findings import Effect
from natex.sweep.runner import Event, sweep


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def finding(df, rng, target, amount, running, kind="jump", unit=None, at=None):
    """The finding for one question, as the sweep would examine it."""
    table = build_table(df)
    job = Job("exposure", running, (target,), amount, unit, at=at)
    t = next(t for t in run_job(table, job, rng, replicas=199) if t.kind == kind)
    return examine_exposure(table, replace(t, q_value=t.p_value, level=0.05), table[running], rng)


def checks(f):
    return {c.name: c.passed for c in f.checks}


def sold(rng, n=2000, effect=0.0, shift=0.0, rise=0.0, curve=0.0, at=4.0):
    """Flats with a size and a price: from ``at`` on a square metre costs ``effect`` more, all
    flats ``rise`` more in percent, and they are larger by ``shift``."""
    t = np.sort(rng.random(n) * 8)
    size = rng.normal(80, 15, n) + shift * (t >= at)
    price = (400 + 9 * size + curve * (size - 80) ** 2 + effect * (size - 80) * (t >= at)) * (
        1 + rise * (t >= at)) + rng.normal(0, 60, n)
    return pd.DataFrame({
        "sold": (pd.Timestamp("2012-01-01") + pd.to_timedelta(t * 365.25, unit="D")).strftime(
            "%Y-%m-%d"), "size": size.round(1), "price": price.round(),
        "colour": rng.choice(["red", "blue", "green"], n), "rooms": rng.integers(1, 6, n)})


# ---------------------------------------------------------------------------------------
# steps of an amount, and thirds
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, values, step, words", [
    ("share", np.linspace(0, 100, 200), 50, "each additional 50 points of share"),
    ("distance km", np.linspace(0, 37, 200) + 0.5, 10, "each additional 10 km of distance km"),
    ("rooms", np.r_[np.full(90, 2.0), np.full(90, 3.0), np.full(20, 4.0)], 1,
     "each additional unit of rooms"),
    ("rate", np.linspace(0.02, 0.31, 200), 0.1, "each additional 0.1 of rate"),
])
def test_a_step_is_round_and_no_wider_than_what_is_usual(name, values, step, words):
    table = build_table(pd.DataFrame({name: values, "other": np.arange(200.0) ** 1.1}))
    dose = dose_of(table[name], values)
    assert dose.step == pytest.approx(step) and dose.words == words


def test_an_amount_in_logs_is_told_by_its_doubling(rng):
    size = 10 ** rng.normal(6, 1.5, 300)
    table = build_table(pd.DataFrame({"parameters": size, "other": rng.normal(size=300)}))
    v = table["parameters"]
    dose = dose_of(v, v.values)
    assert dose.words == "each doubling of parameters" and dose.go == "goes"
    assert 10**dose.step == pytest.approx(2)


def test_thirds_keep_equal_amounts_together():
    part, cuts = _in_thirds(np.r_[np.arange(90.0)])
    assert np.bincount(part).tolist() == [30, 30, 30] and cuts == [29, 59]
    part, cuts = _in_thirds(np.repeat([1.0, 2, 3, 4], [40, 10, 10, 40]))
    assert np.bincount(part).tolist() == [40, 20, 40] and cuts == [1, 3]
    part, cuts = _in_thirds(np.repeat([1.0, 2, 3], [97, 2, 1]))  # hardly anybody has more
    assert np.bincount(part).size == 2


def test_the_change_of_every_third(rng):
    t, y, a, unit = counties(rng, units=60, effect=2.0, persistence=0.2)
    case = _Case(t, y, a, unit, 12.0, "jump", False)
    s = slopes_of(t, y, a, unit, split=12.0)
    table = build_table(pd.DataFrame({"a": a, "y": y, "t": t}))
    th = thirds_of(case, s, table["a"], 0.0)
    assert th.name == "third" and th.level.shape == (3, 24) and (np.diff(th.amount) > 0).all()
    less, more = th.change[0].estimate, th.change[-1].estimate
    z = (a - a.mean()) / a.std()
    truth = [2.0 * z[(a >= lo) & (a <= hi)].mean() for lo, hi in (
        (0, np.quantile(a, 1 / 3)), (np.quantile(a, 2 / 3), np.inf))]
    assert more - less == pytest.approx(truth[1] - truth[0], abs=0.6)


@pytest.mark.parametrize("after, known", [(5, False), (16, True)])
def test_halves_say_nothing_about_a_change_that_is_too_close_to_the_end(after, known):
    """Five of sixty months follow it, two or three in each half, where nobody can look."""
    t, unit = np.tile(np.arange(60.0), 12), np.repeat(np.arange(12), 60)
    y = np.random.default_rng(3).normal(size=720) + 1.0 * unit * (t >= 60 - after)
    held = held_out(_Case(t, y, 1.0 * unit, unit, 60.0 - after, "jump", False), False,
                    np.random.default_rng(0))
    assert held.n_halves == (10 if known else 0)
    assert held.confirmed == 1 if known else np.isnan(held.confirmed)


def test_a_crisis_that_hit_every_county_by_luck_widens_the_interval(rng):
    """The slopes are calm before and after, and say nothing about how else it could have gone."""
    held, alone = 0, 0
    for _ in range(20):
        t, y, a, unit = counties(rng, units=30, effect=1.0)
        y = y + rng.normal(0, 1.5, 30)[unit] * (t >= 12)
        case, s = _Case(t, y, a, unit, 12.0, "jump", False), slopes_of(t, y, a, unit, split=12.0)
        truth, e = 1.0 / a[t == 0].std(), case.effect(s, own=True)
        alone += e.ci[0] < truth < e.ci[1]
        wide = _as_units_tell(case, s, e)
        held += wide.ci[0] < truth < wide.ci[1]
        assert wide.estimate == e.estimate and wide.se >= e.se
    assert held >= 17 and alone <= 16  # 92% and 70% of 300 such tables


@pytest.mark.parametrize("kind, drift", [("jump", False), ("jump", True), ("kink", True)])
def test_a_size_is_a_sum_of_slopes(rng, kind, drift):
    t, y, a, unit = counties(rng, units=30, effect=1.0, persistence=0.7)
    case, s = _Case(t, y, a, unit, 12.0, kind, drift), slopes_of(t, y, a, unit, split=12.0)
    assert _reader(s, case) @ s.slope == pytest.approx(case.effect(s).estimate)
    assert _reader(s, case, own=True) @ s.slope == pytest.approx(case.effect(s, own=True).estimate)


def test_the_printed_interval_counts_units(rng):
    df = by_county(rng, effect=2.0, units=40)
    df["jobs"] += np.repeat(rng.normal(0, 6, 40), 24) * (df["year"] >= 2002)
    f = finding(df, rng, "jobs", "low wage share", "year", unit="county", at=2002.0)
    periods = gap_effect(f.evidence["series"], 2002.0, "jump", drift=f.test.df > 0, own=True)
    assert f.effect.se > 1.5 * periods.se * f.evidence["per_step"].step


# ---------------------------------------------------------------------------------------
# what is said
# ---------------------------------------------------------------------------------------


def test_what_a_square_metre_costs_from_some_date_on(rng):
    f = finding(sold(rng, effect=4.0), rng, "price", "size", "sold")
    assert f.effect.estimate == pytest.approx(80, rel=0.15)  # 20 more square metres
    assert f.effect.left == pytest.approx(180, rel=0.06)
    assert f.effect.right == pytest.approx(f.effect.left + f.effect.estimate)
    assert f.effect.ci[0] < 80 < f.effect.ci[1]
    assert re.fullmatch(r"A (jump|drop) in price in \w{3} 201[56] where size is (high|low), "
                        r"compared with where it is (high|low)", f.headline)
    assert re.match(r"From \w{3} 201[56] on, each additional 20 units of size go with [\d.]+ more "
                    r"price than before \(95% interval [\d.]+ to [\d.]+\): \+2\d\d instead of "
                    r"\+1\d\d\. In the third with the most size \(above \d+",
                    f.sentence), f.sentence
    assert "would otherwise have gone on to depend on size as before" in f.assumption
    assert f.grade in ("strong", "moderate") and checks(f)["all along the amount"]


def test_units_have_no_level_before_and_after(rng):
    f = finding(by_county(rng, effect=1.6, units=60), rng, "jobs", "low wage share", "year",
                unit="county")
    assert f.grade in ("strong", "moderate") and np.isnan(f.effect.left)
    assert re.match(r"From 2002 on, each additional 5 (units|points) of low wage share go with "
                    r"[\d.]+ more jobs than before \(95% interval [\d.]+ to [\d.]+\)\. In the "
                    r"third", f.sentence), f.sentence
    assert " instead of " not in f.sentence and "nan" not in f.sentence
    assert checks(f)["same kind of rows"] and checks(f)["no single group"]


def test_a_share_in_points_and_an_amount_in_logs(rng):
    n = 4000
    t, staff = np.sort(rng.random(n) * 8), rng.lognormal(3, 1.2, n)
    p = 1 / (1 + np.exp(2.0 - 0.9 * (np.log(staff) - 3) * (t > 4)))
    df = pd.DataFrame({"year": 2012 + t, "staff": staff.round(1),
                       "strike": np.where(rng.random(n) < p, "yes", "no")})
    f = finding(df, rng, "strike", "staff", "year")
    assert re.match(r"From \w{3} 201\d on, each doubling of staff goes with a share of rows with "
                    r"strike that is [\d.]+ points higher than before \(95% interval \+[\d.]+ to "
                    r"\+[\d.]+ points\): [+−][\d.]+ points instead of", f.sentence), f.sentence
    assert "in percent, too" not in checks(f)


@pytest.mark.parametrize("before, after, kind, words", [
    (0.994, 2.09, "jump", ("0.99x", "2.1x")), (0.994, 1.19, "jump", ("−0.6%", "+19%")),
    (1.05, 2.4, "kink", ("1.1x per year", "2.4x per year"))])
def test_two_slopes_are_told_in_the_same_form(rng, before, after, kind, words):
    price = build_table(pd.DataFrame({"price": 10 ** rng.normal(3, 1, 300),
                                      "other": rng.normal(size=300)}))["price"]
    left, right = np.log10(before), np.log10(after)
    e = Effect(right - left, 0.01, (right - left - 0.02, right - left + 0.02), left, right)
    told = _told_step(price, e, kind, "per year")
    assert (told.left, told.right) == words


def test_a_bend_is_told_by_what_a_step_adds_every_year(rng):
    n = 3000
    t, size = np.sort(rng.random(n) * 8), rng.normal(80, 15, n)
    rent = 300 + 8 * size + 1.5 * np.clip(t - 4, 0, None) * (size - 80) + rng.normal(0, 60, n)
    df = pd.DataFrame({"year": 2012 + t, "size": size, "rent": rent})
    f = finding(df, rng, "rent", "size", "year", kind="kink")
    assert re.fullmatch(r"The trend in rent bends (up|down)ward around \w{3} 201\d where size is "
                        r"(high|low), compared with where it is (high|low)", f.headline), f.headline
    assert re.match(r"After \w{3} 201\d the difference in rent that each additional 20 units of "
                    r"size make changes by \+[\d.]+ per year instead of [+−]?[\d.]+ per year",
                    f.sentence), f.sentence
    assert f.effect.estimate == pytest.approx(30, rel=0.3)


def test_no_is_an_answer(rng):
    f = finding(sold(rng), rng, "price", "size", "sold", at=2016.0)
    assert not f.test.clear and f.headline.startswith("No clear jump in price on 2016-01-01 where ")
    assert "nan" not in f.sentence and "size" in f.sentence


@pytest.mark.parametrize("kind", ["jump", "kink"])
def test_an_end_without_earlier_rows_is_not_told(rng, kind):
    """Small flats are only sold since shortly before the date. Nobody can say how they changed."""
    df = sold(rng, n=2500, effect=5.0)
    df = df[(df["size"] > 82) | (df["sold"] > "2015-12-20")]
    f = finding(df, rng, "price", "size", "sold", kind, at=2016.0)
    assert "nan" not in f.sentence and "with the least" not in f.sentence
    told = {c.name: c for c in f.checks}
    assert told["all along the amount"].passed is None is told["others stay calm"].passed
    assert not any("nan" in c.detail for c in f.checks)


def test_an_amount_that_changes_is_said_to_count_as_it_was(rng):
    df = by_county(rng, effect=2.0, units=60)
    df["low wage share"] += df["year"].sub(1990) * 0.05 + rng.normal(0, 0.4, len(df))
    f = finding(df, rng, "jobs", "low wage share", "year", unit="county")
    assert "Every county counts with the low wage share that it had at first" in f.sentence


# ---------------------------------------------------------------------------------------
# checks: what else could explain it
# ---------------------------------------------------------------------------------------


def test_the_same_percentage_for_all_is_no_matter_of_the_amount(rng):
    """Everything gets dearer by two fifths, and what costs more by more."""
    f = finding(sold(rng, rise=0.4), rng, "price", "size", "sold")
    assert f.test.p_value < 1e-3 and f.grade == "weak"
    assert checks(f)["in percent, too"] is False and checks(f)["others stay calm"] is False
    assert re.match(r"Price jumps around \w{3} 201\d, and more where size is high", f.headline)


def strikes(rng, n=3000, common=0.0, more=0.0, base=-2.5):
    """Yes or no for firms of different size: from 2016 on more often, by the same factor for all
    of them (``common``, in odds), or only where there is much staff (``more``)."""
    t, z = np.sort(rng.random(n) * 8), rng.normal(size=n)
    p = 1 / (1 + np.exp(-(base + 0.9 * z + (t >= 4) * (common + more * z))))
    return pd.DataFrame({"year": 2012 + t, "staff": np.exp(3 + z).round(1),
                         "strike": np.where(rng.random(n) < p, "yes", "no")})


def test_what_becomes_common_everywhere_rises_most_where_it_was_common(rng):
    """The odds are four times as high for everybody. In points that is more where they were
    high."""
    f = finding(strikes(rng, common=1.4), rng, "strike", "staff", "year")
    assert f.test.p_value < 0.01 and f.grade == "weak"
    odds = next(c for c in f.checks if c.name == "in odds, too")
    assert odds.passed is False and "in odds all change alike" in odds.detail
    f = finding(strikes(rng, more=1.2, base=-1.0), rng, "strike", "staff", "year")
    assert f.test.p_value < 1e-3 and checks(f)["in odds, too"]


@pytest.mark.parametrize("who", ["rows", "towns"])
def test_counts_with_zeros_are_compared_in_percent_too(rng, who):
    """Twice as many visits everywhere are more visits where there are many. Some have none."""
    grades = {}
    for name, common, more in (("alike", 0.7, 0.0), ("more", 0.0, 0.6)):
        if who == "rows":
            t, z, unit = np.sort(rng.random(3000) * 8), rng.normal(size=3000), None
            df = pd.DataFrame({"year": 2012 + t, "staff": (50 + 10 * z).round(1)})
        else:
            i, t = (v.ravel() for v in np.indices((60, 24)))
            z, unit, t = rng.normal(size=60)[i], "town", t / 3
            df = pd.DataFrame({"town": [f"town {k}" for k in i], "year": 1990 + (3 * t).astype(int),
                               "staff": (50 + 10 * z).round(1)})
        df["visits"] = rng.poisson(np.exp(0.6 + 0.6 * z + (t >= 4) * (common + more * z)))
        f = finding(df, rng, "visits", "staff", "year", unit=unit)
        assert f.test.p_value < 0.01 and (df["visits"] == 0).any()
        grades[name] = checks(f)["in percent, too"], f.grade
    assert grades["alike"] == (False, "weak") and grades["more"][0]


def test_other_amounts_from_some_date_on_are_seen(rng):
    """The price follows a curve along the size, and larger flats come. The curve is known."""
    df = sold(rng, effect=4.0, shift=12)
    f = finding(df, rng, "price", "size", "sold")
    same = next(c for c in f.checks if c.name == "same kind of rows")
    assert same.passed and "change at that date, too, but it remains" in same.detail


def _measure(f):
    return next(c for c in f.checks if c.name == "measured as before")


def test_amounts_that_are_guessed_from_some_date_on_seem_to_matter_less():
    """Nothing happens to the prices. From 2016 on the sellers say how large a flat is. The same
    the other way round: until 2016 they said it, and then somebody measures."""
    for seed in (0, 2):
        for late in (True, False):
            rng = np.random.default_rng(seed)
            df = sold(rng, n=3000)
            guessed = (df["sold"] >= "2016") == late
            said = (df["size"] + rng.normal(0, 12, len(df))).round(1)
            df["size"] = df["size"].where(~guessed, said)
            f = finding(df, rng, "price", "size", "sold", at=2016.0)
            assert (f.effect.ci[1] < 0) if late else (f.effect.ci[0] > 0)  # clear, and wrong
            assert _measure(f).passed is False and f.grade == "weak"
            assert f"if they are only recorded {'less' if late else 'more'} exactly" in _measure(
                f).detail


def test_amounts_that_are_rounded_from_some_date_on(rng):
    df = sold(rng, n=3000, effect=4.0)
    late = df["sold"] >= "2016"
    df["size"] = df["size"].where(~late, (df["size"] / 5).round() * 5)
    f = finding(df, rng, "price", "size", "sold", at=2016.0)
    assert _measure(f).passed is False and f.grade == "moderate"
    assert re.fullmatch(r"\d\d different amounts among 1\d\d\d rows from that date on, [56]\d\d "
                        "among as many before: they are recorded in another "
                        "way", _measure(f).detail)


def test_amounts_that_are_recorded_as_before(rng):
    f = finding(sold(rng, effect=4.0), rng, "price", "size", "sold")
    assert _measure(f).passed and _measure(f).detail == "the amounts scatter as they did before"
    # a county keeps its amount, so there is nothing to measure anew
    f = finding(by_county(rng, effect=2.0), rng, "jobs", "low wage share", "year", unit="county")
    assert "measured as before" not in checks(f)


def test_a_change_of_the_price_counts_although_the_sizes_differ_more(rng):
    """More small and more large flats are sold, and a square metre costs more than before."""
    df = sold(rng, n=3000)
    late = df["sold"] >= "2016"
    df["size"] = df["size"].where(~late, (80 + 1.5 * (df["size"] - 80)).round(1))
    df["price"] = (400 + (9 + 4 * late) * df["size"] + rng.normal(0, 60, len(df))).round()
    f = finding(df, rng, "price", "size", "sold", at=2016.0)
    assert _measure(f).passed and "does not explain" in _measure(f).detail


def test_a_wave_is_no_jump(rng):
    """What a square metre costs goes up and down over the years, and never jumps."""
    seen = []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        df = sold(rng, n=1500)
        t = (pd.to_datetime(df["sold"]) - pd.Timestamp("2012-01-01")).dt.days / 365.25
        df["price"] += 3 * np.sin(0.9 * t) * (df["size"] - 80)
        table = build_table(df)
        t = run_job(table, Job("exposure", "sold", ("price",), "size", None), rng, replicas=199)[0]
        if t.p_value <= 0.01:
            f = examine_exposure(table, replace(t, q_value=t.p_value, level=0.05),
                                 table["sold"], rng)
            wave = next(c for c in f.checks if c.name == "no wave")
            seen.append((wave.passed, f.grade, wave.detail))
    assert len(seen) >= 3 and all(p is False and grade == "weak" for p, grade, _ in seen), seen
    assert "a smooth course that goes up and down describes it" in seen[0][2]
    f = finding(sold(np.random.default_rng(0), effect=4.0), rng, "price", "size", "sold")
    assert checks(f)["no wave"]


def test_a_few_giants_do_not_make_a_slope(rng):
    """Only the hundred largest of all flats became dearer."""
    df = sold(rng, n=2500)
    late, giants = df["sold"] >= "2016", df["size"] >= df["size"].quantile(0.95)
    df.loc[late & giants, "price"] += 500
    f = finding(df, rng, "price", "size", "sold", at=2016.0)
    along = next(c for c in f.checks if c.name == "all along the amount")
    assert along.passed is False and "a few extreme rows make the difference" in along.detail


def test_a_colour_that_moved_explains_what_its_size_seems_to(rng):
    df = sold(rng, n=3000)
    big = df["size"] > 85
    df["colour"] = np.where(big & (rng.random(3000) < 0.9), "red", df["colour"])
    df.loc[(df["sold"] >= "2016") & (df["colour"] == "red"), "price"] += 120
    f = finding(df, rng, "price", "size", "sold", at=2016.0)
    other = next(c for c in f.checks if c.name == "other variables")
    assert other.passed is False and other.detail == "mostly gone when colour is held fixed"


def test_partial_changes_of_two_columns(rng):
    """Both hang together, and only one of them began to matter."""
    n = 3000
    t, a = np.sort(np.floor(rng.random(n) * 24)), rng.normal(size=n)
    z = 0.7 * a + rng.normal(size=n) * 0.7
    for y, own in ((a, 0), (z, 1)):
        y = 0.5 * a + y * (t >= 12) * 0.5 + rng.normal(size=n)
        case = _Case(t, y, a, None, 12.0, "jump", False)
        both = side_by_side(case, slopes_of(t, y, a, split=12.0), z)
        assert both[own].p_value < 1e-4 < 0.01 < both[1 - own].p_value
    same = side_by_side(case, slopes_of(t, y, a, split=12.0), 3 * a + 1)
    assert same is None


def test_partial_changes_for_units_that_come_and_go(rng):
    t, y, a, unit = counties(rng, units=60, effect=1.0)
    g = np.isin(unit, np.unique(unit)[:20]).astype(float)
    use = rng.random(t.size) < 0.7
    case = _Case(t[use], y[use], a[use], unit[use], 12.0, "jump", False)
    s = slopes_of(case.t, case.y, case.a, case.unit, split=12.0)
    amount, group = side_by_side(case, s, g[use])
    alone = gap_effect(s, 12.0, "jump", drift=False)
    assert amount.p_value < 1e-3 and abs(group.estimate) < 3 * group.se
    assert amount.estimate == pytest.approx(alone.estimate * a[use].std(), rel=0.15)


# ---------------------------------------------------------------------------------------
# whole sweeps
# ---------------------------------------------------------------------------------------


def brands(rng, which, n=2400):
    """Sales with a brand and a size that go together; from mid 2016 on one of them matters."""
    t, z = np.sort(rng.random(n) * 8), rng.normal(size=n)
    size = 70 + 15 * (0.6 * z + 0.8 * rng.normal(size=n))
    brand = np.where(z > 0.7, "Acme", np.where(z > -0.3, "Bolt", "Core"))
    more = 32 * (brand == "Acme") if which == "brand" else size - 70
    return pd.DataFrame({
        "sold": (pd.Timestamp("2012-01-01") + pd.to_timedelta(t * 365.25, unit="D")).strftime(
            "%Y-%m-%d"), "brand": brand, "size": size.round(1),
        "price": (200 + 2 * size + 20 * t + more * (t >= 4.5) + rng.normal(0, 25, n)).round(1)})


def test_a_plain_sweep_finds_the_date_and_tells_it_once(rng):
    r = sweep(brands(rng, "size"), rng=rng)
    first = r.findings[0]
    assert (first.test.design, first.test.kind, first.test.target, first.test.group) == (
        "exposure", "jump", "price", "size")
    assert abs(first.test.cutoff - 2016.5) < 0.3 and first.grade in ("strong", "moderate")
    others = [f for f in r.findings if f.test.target == "price" and f.grade != "weak"]
    assert others == [first], [f.headline for f in others]


def test_a_group_that_moved_is_the_better_story(rng):
    r = sweep(brands(rng, "brand"), rng=rng)
    first = r.findings[0]
    assert (first.test.design, first.test.group) == ("did", "brand = Acme")
    assert "it also goes with size, but less clearly" in first.also
    assert not [f for f in r.findings if f.test.design == "exposure"]


def test_counties_are_followed_one_by_one(rng):
    df = by_county(rng, effect=1.6, units=60)
    r = sweep(df[rng.random(len(df)) < 0.9], rng=rng)
    first = r.findings[0]
    assert (first.test.design, first.test.target, first.test.group, first.test.unit) == (
        "exposure", "jobs", "low wage share", "county")
    assert first.test.cutoff == 2002
    assert any("rain may matter more: what every county had at first says "
               "little" in n for n in r.notes)


def test_the_same_change_of_other_outcomes_is_looked_up(rng):
    df = by_county(rng, effect=1.6, units=60)
    df["shops"] = (df["jobs"] / 4 + rng.normal(0, 1.2, len(df))).round(2)
    r = sweep(df, rng=rng)
    first = r.findings[0]
    assert first.test.group == "low wage share"
    told = " ".join([first.headline, *first.also])
    assert "jobs" in told and "shops" in told


def test_mirror_images_are_told_once(rng):
    """Units with much of one thing get more of the other, and the other way round."""
    df = by_county(rng, effect=2.0, units=60)
    table = build_table(df)
    t = run_job(table, Job("exposure", "year", ("jobs",), "low wage share", "county"), rng)[0]
    t = replace(t, q_value=t.p_value, level=0.05)
    back = replace(t, target="low wage share", group="jobs", p_value=t.p_value * 10)

    class Event:
        def __init__(self, lead):
            self.lead, self.members, self.parts = lead, [lead], []

    kept, gone = amount_or_group(table, [Event(back), Event(t)], None)
    assert gone == 1 and [e.lead.target for e in kept] == ["jobs"]
    assert [p.target for p in kept[0].parts] == ["low wage share"]


def lifted(rng, per_point=0.0, states=48):
    """In 2009 every state below 7.25 dollars is lifted to 7.25, and every dollar costs two jobs.
    Where wages were low there is more poverty."""
    year, low = (
        np.arange(2000, 2019),
        rng.choice([5.15, 5.5, 5.85, 6.15, 6.5, 7.25, 7.5, 8.0], states),
    )
    poverty = (12 + 4 * (7.25 - low) + rng.normal(0, 2, states)).round(1)
    wage = np.where(year >= 2009, np.maximum(low[:, None], 7.25), low[:, None])
    jobs = (rng.normal(60, 3, (states, 1)) + rng.normal(0, 0.5, year.size).cumsum()
            + rng.normal(size=wage.shape) - 2 * (wage - wage[:, :1])
            + per_point * poverty[:, None] * (year >= 2009))
    u, t = (x.ravel() for x in np.indices(jobs.shape))
    return pd.DataFrame({"state": [f"S{i:02d}" for i in u], "year": year[t], "poverty": poverty[u],
                         "minwage": wage.ravel(), "jobs": jobs.ravel().round(2)})


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("per_point, told", [(0.0, ["minwage"]), (-0.3, ["minwage", "poverty"])])
def test_what_goes_with_a_wage_floor_is_not_told_once_more(seed, per_point, told):
    """"A drop in jobs in 2009 where poverty is high" stood beside the wage as a strong finding of
    its own. It stays if poverty does something by itself."""
    rng = np.random.default_rng(seed)
    table = build_table(lifted(rng, per_point))
    tests = [min(run_job(table, job, rng, replicas=99), key=lambda t: t.p_value) for job in (
        Job("dose", "year", ("jobs",), "minwage", "state"),
        Job("exposure", "year", ("jobs",), "poverty", "state", at=2009.0))]
    assert all(t.p_value < 0.01 for t in tests)
    kept, gone = amount_or_group(table, [Event(t, [t]) for t in tests], None)
    assert sorted(e.lead.group for e in kept) == told and gone == 2 - len(told)


@pytest.mark.parametrize("seed", [2, 3])
def test_counties_that_fell_most_are_no_group_besides_the_amount(seed):
    """From 2001 on every point of workers in manufacturing costs jobs. The counties with the
    most of them were told once more, as a group that fell more than the others. (In three of 32
    such tables they still are, and not the amount.)"""
    rng = np.random.default_rng(seed)
    year, share = np.arange(1990, 2015), rng.uniform(5, 45, 60).round(1)
    y = (rng.normal(62, 3, (60, 1)) + 0.1 * (year - 1990) + rng.normal(0, 1.2, (60, year.size))
         - 0.2 * share[:, None] * (year >= 2001))
    u, t = (x.ravel() for x in np.indices(y.shape))
    d = pd.DataFrame({"county": [f"County {i + 1:02d}" for i in u], "year": year[t],
                      "manufacturing share": share[u], "employment": y.ravel().round(1)})
    found = sweep(d, designs=["subset", "exposure"], replicas=99, rng=rng).findings
    assert [f.test.design for f in found] == ["exposure"]


def test_nothing_is_reported_where_nothing_happens():
    found = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        r = sweep(flats(rng), rng=rng, designs=["exposure"])
        found += [f for f in r.findings if f.grade != "weak"]
    assert len(found) <= 1


def test_workers_do_not_change_the_answer(rng):
    df = flats(rng, n=600, effect=4.0)
    one, two = (sweep(df, rng=np.random.default_rng(1), designs=["exposure"], workers=w)
                for w in (1, 2))
    pd.testing.assert_frame_equal(one.tests, two.tests)
    assert [f.sentence for f in one.findings] == [f.sentence for f in two.findings]


def test_other_answers_do_not_depend_on_these_questions(rng):
    """Every design has generators of its own, so nothing else changes by asking this."""
    df = flats(rng, n=800)
    with_it, without = (sweep(df, rng=np.random.default_rng(1), designs=d).tests for d in (
        ["its", "did", "exposure"], ["its", "did"]))
    keys = ["design", "running", "group", "target", "kind", "p_value"]
    rest = with_it[with_it["design"] != "exposure"][keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(rest, without[keys].reset_index(drop=True))


# ---------------------------------------------------------------------------------------
# by name, and what cannot be answered
# ---------------------------------------------------------------------------------------


def test_somebody_names_the_amount_and_the_date(rng):
    r = sweep(sold(rng, effect=5.0), rng=rng, groups=["size"], targets=["price"], search=False,
              at=[("sold", "2016-01-01", "a tax on space")], fdr=1.0)
    assert set(r.tests["design"]) == {"exposure"}  # what all do at the date was not asked
    assert set(r.tests["group"]) == {"size"}
    f = next(f for f in r.findings if f.test.design == "exposure" and f.test.kind == "jump")
    assert f.test.clear and f.test.cutoff == pytest.approx(2016.0, abs=0.02)
    assert "That is the point named in advance: a tax on space." in f.sentence


def test_an_amount_is_no_group_for_other_designs(rng):
    with pytest.raises(ValueError, match="'size' is no group"):
        sweep(sold(rng, n=300), groups=["size"], designs=["did"])


@pytest.mark.parametrize("change, ask, words", [
    (lambda d: d.head(50), {}, r"no answer for price by size at sold = 2016-01-01: only 50 "
                               r"complete rows \(need 60\)"),
    (lambda d: d[d["sold"] < "2016-02"], {}, r"only \d+ periods? from 2016-01-01 on \(need"),
    (lambda d: d.assign(size=np.where(d["size"] > 80, 1, 0)), {"groups": ["size"]},
     "size splits the table into two groups and is no amount; ask for did"),
    (lambda d: d.assign(size=pd.to_datetime(d["sold"]).dt.year * 3.0), {},
     "so it tells the time|size .*sold"),
])
def test_a_named_question_without_an_answer_says_why(rng, change, ask, words):
    df = change(sold(rng, n=900))
    r = sweep(df, rng=rng, designs=["exposure"], targets=["price"], **{"groups": ["size"], **ask},
              at=[("sold", "2016-01-01", None)], search=False, fdr=1.0)
    assert any(re.search(words, n) for n in r.notes), r.notes


def test_an_amount_that_was_computed_from_the_outcome_is_refused_by_name(rng):
    df = by_county(rng)
    df["usual jobs"] = df.groupby("county")["jobs"].transform("mean").round(2)
    r = sweep(df, rng=rng, designs=["exposure"], targets=["jobs"], groups=["usual jobs"],
              at=[("year", 2002, None)], search=False)
    assert "no answer for jobs by usual jobs at year = 2002: the amount was computed from the " \
           "outcome" in r.notes


def test_units_of_which_the_outcome_is_never_known(rng):
    """The last towns report nothing, or come and go. Months have a season to take out."""
    df = by_county(rng, effect=1.6, units=40).rename(columns={"year": "month"})
    df["month"] = (pd.Timestamp("2012-01-01") + pd.to_timedelta(
        (df["month"] - df["month"].min()) * 30.44, unit="D")).dt.strftime("%Y-%m-01")
    late = df["county"].isin(sorted(df["county"].unique())[-3:])
    df.loc[late, "jobs"] = np.nan
    r = sweep(df[rng.random(len(df)) < 0.9].reset_index(drop=True), rng=rng, designs=["exposure"])
    asked = r.tests[r.tests["group"] == "low wage share"]
    assert asked["p_value"].notna().any()
    assert any(f.test.group == "low wage share" for f in r.findings)


def test_odd_tables_are_answered_or_refused(rng):
    """Gaps, constants, numbers as text, a single unit, two rows: no table breaks the search."""
    df = by_county(rng, units=20)
    holes = df.mask(rng.random(df.shape) < 0.2)
    text = df.assign(**{"low wage share": df["low wage share"].map("{:.1f}%".format)})
    odd = [holes, text, df[df["county"] == df["county"][0]], df.head(2), df.head(30),
           df.assign(jobs=7.0), df.assign(**{"low wage share": 3.0}),
           df.assign(jobs=np.where(np.arange(len(df)) == 5, np.inf, df["jobs"]))]
    for d in odd:
        r = sweep(d.reset_index(drop=True), rng=rng, designs=["exposure"], replicas=99)
        assert all("computation failed" not in str(w) for w in r.tests.get("reason", [])), r.tests
        assert not any(n.startswith("could not check") for n in r.notes)
    assert "low wage share" in set(sweep(text, rng=rng, designs=["exposure"]).tests["group"])


# ---------------------------------------------------------------------------------------
# pictures
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["rows", "units", "share", "bend"])
def test_every_finding_has_two_pictures(rng, tmp_path, which):
    pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")
    from natex.sweep.figures import lead_figure, support_figure

    if which == "units":
        df, ask = by_county(rng, effect=1.6), ("jobs", "low wage share", "year", "county")
    else:
        df, ask = sold(rng, n=1200, effect=4.0), ("price", "size", "sold")
        df["price"] = np.where(df["price"] > df["price"].median(), "yes", "no") if (
            which == "share") else df["price"]
    table = build_table(df)
    f = finding(df, rng, *ask[:3], "kink" if which == "bend" else "jump", *ask[3:])
    for draw in (lead_figure, support_figure):
        paths = draw(table, f, tmp_path, draw.__name__)
        assert paths.png.stat().st_size > 20_000 and paths.pdf.exists()


def test_people_with_amounts_are_not_mixed_up(rng):
    """The helpers of the other test file and this one agree about what is planted."""
    t, y, a = people(rng, n=1500, effect=1.0)
    s = slopes_of(t, y, a, split=4.0)
    assert gap_effect(s, 4.0, "jump", drift=False).estimate == pytest.approx(1.0, abs=0.2)
