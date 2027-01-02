"""Whole numbers that seldom move: what counts are the moves, and not the days."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.runner import sweep

DAYS, AT = 215, 130


def _staff(seed, *, base=40, step=0, leave=0, moves=(-2, -1, 1, 2)):
    """Staff per day. On one day in six somebody comes or goes. ``step`` come on one day, and
    ``leave`` go one by one within the next twelve."""
    rng = np.random.default_rng(seed)
    s = rng.choice(moves, DAYS) * (rng.random(DAYS) < 0.17)
    s[AT] += step
    np.add.at(s, rng.integers(AT, AT + 12, leave), -1)
    return pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                         "staff": base + np.cumsum(s), "calls": rng.normal(50, 5, DAYS).round(1)})


def _check(df, *, at=AT, end=None, target="staff", group=None):
    from natex.sweep.stocks import more_than_its_usual_steps

    table, rng = build_table(df), np.random.default_rng(0)
    job = Job("did" if group else "its", "day", (target,), group, label="named",
              at=2026 + at / 365, end=None if end is None else 2026 + end / 365,
              only=("jump",) if end is None else ("spell",))
    t = run_job(table, job, rng, replicas=99)[0]
    return more_than_its_usual_steps(table, t, examine(table, t, rng).effect, rng)


@pytest.mark.parametrize("seed", range(3))
def test_one_step_far_beyond_the_others_stands_out(seed):
    c = _check(_staff(seed, step=35))
    assert c.passed and "no other step is nearly as large as this one (3" in c.detail


@pytest.mark.parametrize("seed", range(3))
def test_many_small_moves_within_days_stand_out(seed):
    """In a panic banks fail one by one, and no single day is remarkable."""
    c = _check(_staff(seed, base=90, leave=30), at=AT + 6)
    assert c.passed and "never so much within a short time" in c.detail


@pytest.mark.parametrize("seed", range(3))
def test_a_step_of_four_is_one_of_many(seed):
    c = _check(_staff(seed, step=4, moves=(-3, -1, 1, 3)))
    assert (
        c.passed is False and "the number stays the same most of the time and moved on" in c.detail
    )


def test_a_unit_of_a_panel_is_looked_at_in_the_same_way():
    rng, rows = np.random.default_rng(0), []
    for k, land in enumerate(("Spain", "Sweden", "Peru", "Chile", "Ghana")):
        open_ones = _staff(k, step=4 if land == "Peru" else 0)
        rows.append(open_ones.assign(land=land)[["day", "land", "staff"]])
    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=int(rng.integers(99)))
    c = _check(df.reset_index(drop=True), group="land = Peru")
    assert c.passed is False


def _adverts(extra=1, seed=0):
    """Open adverts per day, town and firm. Most rows are there for some months only. In Ghent there
    is one advert, and from one day on there are ``1 + extra``; the town's row under "all firms" has
    the same numbers, and a third firm leaves after a while."""
    rng, rows = np.random.default_rng(seed), []
    days = np.arange(DAYS)
    for k in range(14):
        for firm in "AB":
            first, last = int(rng.integers(0, 60)), int(rng.integers(150, DAYS + 1))
            there = (days >= first) & (days < last) if k % 3 else days >= 0
            open_ones = _staff(100 * seed + 10 * k + (firm == "B"), base=int(rng.integers(8, 60)))
            rows.append(open_ones.assign(town=f"town {k}", firm=firm)[there])
    for firm, there in (("A", days >= 20), ("all firms", days >= 20), ("B", days < 70)):
        rows.append(pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                                  "staff": 1 + extra * (days >= AT) * (firm != "B"),
                                  "town": "Ghent", "firm": firm})[there])
    return pd.concat(rows, ignore_index=True)[["day", "town", "firm", "staff"]]


def test_units_that_come_and_go_are_followed_one_by_one():
    """One advert more, in a town whose number of rows changes: the days on which every unit had a
    row were too few to be looked at, so that nothing was asked."""
    c = _check(_adverts(), group="town = Ghent")
    assert c.passed is False and "there is no other step to compare with the 1 here" in c.detail
    c = _check(_adverts(extra=40), group="town = Ghent")
    assert c.passed is False  # nothing to compare it with: no other step has been seen


def _for_a_while(df, size, days):
    return df.assign(staff=df.staff + size * ((df.index >= AT) & (df.index < AT + days)))


@pytest.mark.parametrize("size, days, passed", [(35, 30, True), (2, 30, False), (2, 2, False)])
def test_what_ends_again_has_to_stand_out_at_both_ends(size, days, passed):
    df = _for_a_while(_staff(0, moves=(-1, 1)), size, days)
    assert _check(df, end=AT + days).passed is passed


def test_what_happens_on_a_day_is_no_stock():
    """An outage on every fourth day, and three a day for two weeks: most days are like the one
    before, but each of them was counted anew."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                       "outages": (rng.random(DAYS) < 0.2).astype(int)})
    df.loc[AT:AT + 13, "outages"] = 3
    assert (np.diff(df.outages) == 0).mean() > 0.5
    assert _check(df, end=AT + 14, target="outages") is None


def test_a_blip_of_two_staff_is_no_find():
    """35 on every day but two, when it was 37: with the other firms as comparison this was a
    moderate finding. Two towns whose numbers wander made weak ones, as others came and went."""
    r = sweep(_adverts(seed=1), rng=np.random.default_rng(0), designs=["did"], replicas=199)
    assert r.asked > 50 and not r.findings


@pytest.mark.parametrize("change", [lambda s: s + 0.25, lambda s: s + np.arange(len(s)) % 3])
def test_other_series_are_left_alone(change):
    """What has decimals, or moves every day, is no such number."""
    df = _staff(0, step=35)
    assert _check(df.assign(staff=change(df.staff))) is None


def test_such_a_break_is_weak():
    """Twelve open adverts, now and then one more for a day, and sixteen from the middle of May."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                       "adverts": 12 + (rng.random(DAYS) < 0.1) + 4 * (np.arange(DAYS) >= AT)})
    r = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=199)
    f = next(f for f in r.findings if f.test.kind == "jump")
    assert f.test.clear and f.grade == "weak"
    assert any(c.name == "more than its usual steps" and c.passed is False for c in f.checks)


def _now_and_then(rng, share=0.05, quiet=(0, 0)):
    """Steps of one on a few days, and none on the days of ``quiet``."""
    s = rng.choice([-1, 1], DAYS) * (rng.random(DAYS) < share)
    s[slice(*quiet)] = 0
    return s


def _places(numbers, name="n"):
    """One row per day and place. ``numbers``: region and place, and the number on every day."""
    day = pd.date_range("2026-01-01", periods=DAYS)
    return pd.concat([pd.DataFrame({"day": day, "region": region, "place": place, name: n})
                      for (region, place), n in numbers.items()], ignore_index=True)


SINCE = np.arange(DAYS) >= AT


@pytest.mark.parametrize("seed", range(3))
def test_one_more_near_a_large_event_is_one_more(seed):
    """Thirty helpers come in May, six a day, and 27 of them leave again. Weeks later one person
    comes, as now and then before: the helpers were another event."""
    s = _now_and_then(np.random.default_rng(seed), quiet=(85, 160))
    s[95:115] = [6] * 5 + [0] * 10 + [-6] * 4 + [-3]
    s[AT] = 1
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "staff": 40 + s.cumsum()})
    assert _check(df).passed is False
    assert _check(df, at=97).passed is True  # when they came


@pytest.mark.parametrize("more, passed", [(5, False), (40, True)])
def test_a_zero_for_one_day_is_no_move(more, passed):
    """80, 80, 0, 85: five more people came, and not 85."""
    s = _now_and_then(np.random.default_rng(0), quiet=(AT - 1, AT + 3))
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS),
                       "staff": 80 + s.cumsum() + more * SINCE})
    gap = df.assign(staff=df.staff.where(df.index != AT, 0))
    assert [_check(table).passed for table in (df, gap)] == [passed] * 2


def test_places_with_nothing_to_lose_do_not_make_a_loss_small():
    """26 places without any branch are no copies of each other, and the others lose 26."""
    rng = np.random.default_rng(0)
    numbers = {("North", f"village {k}"): np.zeros(DAYS, int) for k in range(26)}
    for k, loss in enumerate((6, 6, 7, 7)):
        quiet = (AT - 2, AT + 3)
        for region, lost in (("North", loss), ("South", 0)):
            numbers[region, f"{region} {k}"] = int(rng.integers(20, 60)) + _now_and_then(
                rng, 0.03, quiet).cumsum() - lost * SINCE
    assert _check(_places(numbers), target="n", group="region = North").passed


def test_one_doctor_more_in_every_village_is_twenty_more():
    """Villages that start with one doctor and get a second one by law have the same numbers, and
    still are twenty villages."""
    rng = np.random.default_rng(0)
    numbers = {(region, f"{region} village {k}"): 1 + SINCE * (region == "North")
               for region in ("North", "South") for k in range(20)}
    for region in ("North", "South"):
        for k in range(4):
            numbers[region, f"{region} town {k}"] = int(rng.integers(10, 60)) + _now_and_then(
                rng, 0.03, (AT - 2, AT + 3)).cumsum()
    c = _check(_places(numbers), target="n", group="region = North")
    assert c.passed and "(20)" in c.detail


def test_what_everybody_does_is_not_held_against_one():
    """Four times the state changes the number of teachers in all towns. Ash alone gets 20 more."""
    rng = np.random.default_rng(0)
    common = sum(n * (np.arange(DAYS) >= day) for day, n in ((30, 12), (70, -9), (165, 14)))
    numbers = {("land", town): int(rng.integers(80, 160)) + common + _now_and_then(
        rng, 0.03, (AT - 2, AT + 3)).cumsum() + 20 * SINCE * (town == "Ash")
        for town in ("Ash", *(f"town {k}" for k in range(12)))}
    c = _check(_places(numbers).drop(columns="region"), target="n", group="place = Ash")
    assert c.passed and "besides the steps of most others" in c.detail and "(20)" in c.detail


@pytest.mark.parametrize("out, back", [([30], [10] * 3), ([10] * 3, [30]), ([30], [25, 5])])
def test_it_may_begin_or_end_over_some_days(out, back):
    s = _now_and_then(np.random.default_rng(1), 0.1, (AT - 1, AT + 40))
    s[AT: AT + len(out)] -= out
    s[AT + 30: AT + 30 + len(back)] += back
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "staff": 60 + s.cumsum()})
    at, end = AT + len(out) // 2, AT + 30 + len(back) // 2
    assert _check(df, at=at, end=end).passed
    assert _check(df, at=at, end=end - 2).passed  # the end that was announced


def test_what_is_counted_anew_every_day_does_not_stay():
    """Hardly any accidents, and then twelve a day or one on every other day: no number moves."""
    day = pd.date_range("2026-01-01", periods=DAYS)
    for many in (12.0, 0.4):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"day": day, "accidents": rng.poisson(np.where(SINCE, many, 0.03))})
        assert _check(df, target="accidents") is None


def test_a_yes_or_no_has_no_steps():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "alarm": np.where(
        rng.random(DAYS) < np.where(SINCE, 0.9, 0.1), "yes", "no")})
    assert _check(df, target="alarm") is None


def test_closed_at_weekends_is_no_move():
    day = pd.date_range("2026-01-01", periods=DAYS)
    n = 10 + _now_and_then(np.random.default_rng(0), 0.04).cumsum() + 20 * SINCE
    df = pd.DataFrame({"day": day, "counters": np.where(day.dayofweek >= 5, 0, n)})
    assert _check(df, target="counters").passed


def test_no_advert_is_none_in_logarithms_too():
    """A column with a few zeros is compared in percent, and a zero counts as one half there. As a
    number it was no whole one, and nothing was asked."""
    from natex.sweep.derived import raw

    rng, numbers = np.random.default_rng(0), {}
    for k in range(20):
        size = np.exp(rng.uniform(np.log(4), np.log(400)) + np.cumsum(
            rng.normal(0, 0.12, DAYS) * (rng.random(DAYS) < 0.12)))
        numbers["land", f"town {k}"] = np.round(size * (1 + np.clip(
            (np.arange(DAYS) - 60) / 80, 0, 0.5))).astype(int)
    numbers["land", "Ghent"] = np.where(np.arange(DAYS) // 6 == 4, 0, 1 + SINCE)
    df = _places(numbers).drop(columns="region")
    v = build_table(df)["n"]
    assert v.transform == "log10" and np.allclose(raw(v), df.n)
    assert _check(df, target="n", group="place = Ghent").passed is False


def test_a_large_office_next_to_a_small_one_loses_what_it_loses():
    """In logarithms 30 of 500 people are three of 50, which is the average of the two offices."""
    rng, numbers = np.random.default_rng(0), {}
    for k in range(8):
        for size in (500, 5):
            n = int(size * rng.uniform(0.7, 1.4)) if k else size
            numbers[f"firm {k}", f"office {k} {size}"] = n + _now_and_then(
                rng, 0.04 * (size > 20), (AT - 2, AT + 3)).cumsum() - 30 * SINCE * (
                    k == 0 and size == 500)
    c = _check(_places(numbers), target="n", group="region = firm 0")
    assert c.passed and "(30)" in c.detail


def test_the_same_table_gets_the_same_answer():
    """Ten people a week come for three weeks: whether that is more than in any other order hung on
    the 999 orders that were tried."""
    from natex.sweep.stocks import more_than_its_usual_steps

    s = _now_and_then(np.random.default_rng(0), 0.3)
    s[AT: AT + 12: 2] += 4
    table = build_table(pd.DataFrame(
        {"day": pd.date_range("2026-01-01", periods=DAYS), "staff": 40 + s.cumsum()}))
    job = Job("its", "day", ("staff",), label="named", at=2026 + (AT + 6) / 365, only=("jump",))
    t = run_job(table, job, np.random.default_rng(0), replicas=99)[0]
    effect = examine(table, t, np.random.default_rng(0)).effect
    said = {more_than_its_usual_steps(table, t, effect, np.random.default_rng(k)).passed
            for k in range(12)}
    assert said == {True}


@pytest.mark.parametrize("days", [1, 5])
def test_what_happened_as_much_before_is_nothing_new(days):
    """Every month a project begins or ends, and fifteen people come or go."""
    s = _now_and_then(np.random.default_rng(0), 0.04)
    for k, i in enumerate((15, 50, 90, AT, 175)):
        s[i - 2: i + 8] = 0
        s[i: i + days] = (1 if k % 2 == 0 else -1) * 15 // days
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "staff": 40 + s.cumsum()})
    c = _check(df, at=AT + days // 2)
    assert c.passed is False and "as large as the one here (15)" in c.detail


def test_a_number_that_moves_seven_times_may_be_a_law_or_the_staff():
    """No table says which. A law is where other columns are looked at, and no outcome; whoever
    knows better can say so."""
    s = np.zeros(DAYS, dtype=int)
    s[[12, 40, 61, 95, AT, 160, 188]] = 1, -1, 1, 1, 9, -2, 1
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "staff": 80 + s.cumsum()})

    def said(**options):
        return sweep(df, rng=np.random.default_rng(0), replicas=99, **options)

    at = {"search": False, "at": [("day", "2026-05-11", "a merger")]}
    for r in (said(), said(designs=["its"]), said(**at)):
        assert r.asked == 0 and "as something does that somebody sets" in r.notes[-1]
        assert r.notes[-1].endswith("if it is an outcome, ask with --outcome staff")
    for r in (said(targets=["staff"]), said(targets=["staff"], **at)):
        grades = {f.headline: f.grade for f in r.found}
        assert grades["A jump in staff on 2026-05-11"] == "weak"


@pytest.mark.parametrize("morning, asked", [(40, False), (43, True)])
def test_a_day_with_two_rows_counts_once(morning, asked):
    """Two firms merge, and that day is counted in the morning and in the evening."""
    s = _now_and_then(np.random.default_rng(0), 0.1, (AT - 3, AT + 3))
    n = 43 - s[:AT].sum() + s.cumsum() + 35 * SINCE
    df = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=DAYS), "staff": n})
    more = df.iloc[[AT]].assign(staff=morning - (n[AT] % 2 == 0) * 0)
    said = [_check(pd.concat(parts, ignore_index=True)) for parts in (
        [df.iloc[:AT], more, df.iloc[AT:]], [df.iloc[:AT + 1], more, df.iloc[AT + 1:]])]
    assert said[0] == said[1]
