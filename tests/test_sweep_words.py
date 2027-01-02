"""What a finding says: its headline, its sentences, the page and the result files.

Every table here is made up and every question is named in advance, so the right answer is known.
With ``fdr=1`` a sweep lists all of its answers, also those that say no.
"""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import decimal_year_to_date
from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import ROWS, Job, run_job
from natex.sweep.designs import Test as Question
from natex.sweep.findings import NONE, Effect, _told, examine, measured_again
from natex.sweep.runner import sweep

# ---------------------------------------------------------------------------------------
# made-up tables; ``effect`` is what happens at the named place
# ---------------------------------------------------------------------------------------


def _people(effect=0.0, seed=1, n=600):
    """Income along a test score with a pass mark at 60; who passes a second test, too."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n).round(1)
    return pd.DataFrame({
        "score": score,
        "income": 20 + 0.1 * score + effect * (score >= 60) + rng.normal(0, 4, n),
        "passed": (rng.random(n) < 0.3 + effect / 20 * (score >= 60)).astype(int)})


def _births(effect=0.0, seed=1):
    rng = np.random.default_rng(seed)
    year = np.arange(1960, 2011)
    return pd.DataFrame({"year": year, "births": 100 + 0.3 * (year - 1960) + effect * (year >= 1990)
                         + rng.normal(0, 2, year.size)})


def _rents(effect=0.0, seed=1, n=1200):
    """Rents in five towns; something happens in Ash in 2003."""
    rng = np.random.default_rng(seed)
    town, year = (
        rng.choice(["Ash", "Birch", "Cedar", "Dell", "Elm"], n),
        rng.integers(1990, 2015, n),
    )
    level = pd.Series(town).map({"Ash": 0, "Birch": 1, "Cedar": 2, "Dell": 3, "Elm": 4}).to_numpy()
    return pd.DataFrame({"town": town, "year": year, "rent": 10 + level + 0.1 * (year - 1990)
                         + effect * ((town == "Ash") & (year >= 2003)) + rng.normal(0, 2, n)})


def _shops(effect=0.0, seed=1, units=20, with_it=8, periods=12, start=6, stop=99):
    """Some towns have a law from the seventh of twelve years on, or for a while."""
    rng = np.random.default_rng(seed)
    level, common = rng.normal(30, 3, units), rng.normal(0, 1, periods).cumsum()
    rows = []
    for u in range(units):
        for t in range(periods):
            law = int(u < with_it and start <= t < stop)
            rows.append((f"town {u:02d}", 2000 + t, law,
                         level[u] + common[t] + effect * law + rng.normal()))
    return pd.DataFrame(rows, columns=["town", "year", "law", "shops"])


def _houses(effect=0.0, seed=1, n=600):
    rng = np.random.default_rng(seed)
    late, near = rng.random(n) < 0.5, rng.random(n) < 0.35
    return pd.DataFrame({"year": np.where(late, 1981, 1978), "near": np.where(near, "yes", "no"),
                         "price": 80 + 18 * late - 9 * near + effect * late * near
                         + rng.normal(0, 15, n)})


def _lottery(effect=0.0, seed=1, n=400):
    rng = np.random.default_rng(seed)
    treat = rng.permutation(np.arange(n) % 2)
    return pd.DataFrame({"treat": treat, "pay": rng.normal(10, 1, n) + effect * treat})


def _entries(effect=0.0, seed=1, n=900):
    """When firms register; ``effect`` is the share of them that comes only from May 2012 on."""
    rng = np.random.default_rng(seed)
    day = rng.integers(0, 1460, n)
    late = rng.random(n) < effect
    day[late] = rng.integers(851, 1460, late.sum())
    return pd.DataFrame({"registered": pd.Timestamp("2010-01-01") + pd.to_timedelta(day, "D"),
                         "size": rng.normal(size=n)})


# (table, how to ask, what the headline says when nothing happens, a clear effect)
QUESTIONS = {
    "rd": (_people, dict(at=[("score", 60, "the pass mark")], targets=["income"]),
           "No clear jump in income at score = 60", 12.0),
    "rd, share": (_people, dict(at=[("score", 60, "the pass mark")], targets=["passed"]),
                  "No clear jump in the share of rows with passed at score = 60", 12.0),
    "its": (_births, dict(at=[("year", 1990, "a law")], targets=["births"]),
            "No clear jump in births in 1990", 20.0),
    "did": (_rents, dict(at=[("year", 2003, "a law")], targets=["rent"], groups=["town = Ash"]),
            "No clear jump in rent for Ash in 2003, compared with the others", 8.0),
    "policy": (_shops, dict(targets=["shops"], groups=["law"]),
               "No clear change in shops once law switches on", 5.0),
    "waves": (_houses, dict(targets=["price"], groups=["near"]),
              "No clear jump in price for near in 1981, compared with the others", -25.0),
    "trial": (_lottery, dict(targets=["pay"], assigned=["treat"]),
              "No clear change in pay from treat", 2.0),
    "arrivals": (_entries, dict(at=[("registered", "2012-05-01", "a law")]),
                 "No clear jump in the number of rows on 2012-05-01", 0.8),
}


def _ask(name, effect=0.0, **options):
    """The whole answer of a sweep to one of the questions above."""
    make, how, _, _ = QUESTIONS[name]
    return sweep(make(effect), rng=np.random.default_rng(0), designs=[name.split(",")[0]],
                 search="at" not in how, replicas=99, **{"fdr": 1.0, **how, **options})


def _with_p(name, effect, p, **changes):
    """The same data, described as if the test had come out with this p-value."""
    found = _ask(name, effect=effect)
    test = replace(found.findings[0].test, p_value=p, q_value=float("nan"), **changes)
    return examine(found.table, test, np.random.default_rng(0))


def _first(text):
    """The first sentence: up to a full stop that no digit follows."""
    return re.split(r"\.(?=\s|$)", text)[0]


# ---------------------------------------------------------------------------------------
# an answer that says no
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", QUESTIONS)
def test_when_nothing_happens_the_answer_says_so(name):
    f = _ask(name).findings[0]
    assert not f.test.clear and f.test.p_value > 0.05
    assert f.headline == QUESTIONS[name][2]
    assert "no clear" in _first(f.sentence) and "p = " in _first(f.sentence)
    # what a null is good for: how large a change could still be
    assert re.search(r"The data allow anything from .+ (lower|fewer) to .+ (higher|more)",
                     f.sentence), f.sentence
    assert "maybe no change" not in f.sentence and "but not for the others" not in f.sentence
    assert f.grade == "weak"  # nobody who asks for good evidence gets it
    assert not any("false alarm" in c.detail for c in f.checks)


@pytest.mark.parametrize("name", QUESTIONS)
def test_when_something_happens_the_answer_says_what(name):
    f = _ask(name, effect=QUESTIONS[name][3]).findings[0]
    assert f.test.clear and f.test.p_value < 0.01
    assert "clear" not in f.headline and "no clear" not in f.sentence
    assert "The data allow" not in f.sentence and f.grade != "weak"


def test_the_run_decides_how_clear_an_answer_has_to_be():
    t = Question("rd", "x", "y", "jump", None, None, 0.0, (0.0, 0.0), (0.0, 0.0), 1.0, 0.03, 0.03,
                 0.0, 1, 100, 50, 50, None, None)
    assert t.clear  # one question that nobody has corrected for others
    assert not Question(**{**vars(t), "q_value": 0.12}).clear
    assert Question(**{**vars(t), "q_value": 0.12, "level": 0.2}).clear
    assert not Question(**{**vars(t), "p_value": float("nan")}).clear
    # a run that lists everything still tells a clear answer from the others
    for fdr, level in ((1.0, 0.05), (0.2, 0.2)):
        tests = _ask("its", effect=20.0, fdr=fdr).tests
        assert set(tests["level"]) == {level}


def test_a_bend_that_is_not_there():
    """The kink of a series, of a group compared with others, and of the number of rows."""
    for make, job, headline in (
            (_people, Job("rd", "score", ("income",), at=60.0),
             "No clear bend in the trend of income at score = 60"),
            (_births, Job("its", "year", ("births",), at=1990.0),
             "No clear bend in the trend of births in 1990"),
            (_rents, Job("did", "year", ("rent",), "town = Ash", at=2003.0),
             "No clear bend in the trend of rent for Ash in 2003, compared with the others"),
            (_entries, Job("arrivals", "registered", (ROWS,), at=2012.3315),
             "No clear bend in the number of rows in May 2012")):
        table = build_table(make())
        bend = next(t for t in run_job(table, job, np.random.default_rng(0), replicas=99)
                    if t.kind == "kink")
        f = examine(table, bend, np.random.default_rng(0))
        assert bend.p_value > 0.05 and f.headline == headline
        assert "no clear bend" in _first(f.sentence), f.sentence
        assert "The data allow anything from" in f.sentence


def test_no_pile_at_a_value():
    table = build_table(_people())
    pile = next(t for t in run_job(table, Job("density", "score", (ROWS,), at=60.0, label="60"),
                                   np.random.default_rng(0), replicas=99) if t.kind == "pile")
    f = examine(table, pile, np.random.default_rng(0))
    assert pile.p_value > 0.05 and f.headline == "No clear pile of rows at score = 60"
    assert "no clear pile" in _first(f.sentence) and "That is" not in f.sentence
    assert re.search(r"The data allow anything from \d+ fewer to \d+ more", f.sentence)
    yes = examine(table, replace(pile, p_value=0.001), np.random.default_rng(0))
    assert "That there are more of them is clear, how many is not." in yes.sentence
    # sixty people have exactly the pass mark, but that many also share the other round values
    many = _people()
    many.loc[:60, "score"] = 60.0
    table = build_table(many)
    test = replace(pile, p_value=0.3, cutoff=60.0)
    no = examine(table, test, np.random.default_rng(0))
    assert "a pile; chance, or a habit to round, makes piles as clear as this one" in no.sentence


def test_what_a_null_rules_out_can_be_checked_in_the_table():
    """The interval stands next to numbers of the table itself."""
    df = _lottery(n=1000)
    f = sweep(df, designs=["trial"], assigned=["treat"], targets=["pay"], fdr=1.0).findings[0]
    lo, hi = np.quantile(df.pay, [0.25, 0.75])
    assert f"half of all values lie between {lo:.2g} and {hi:.3g}" in f.sentence
    assert " higher and rule out larger changes. For comparison: half" in f.sentence
    # ten people are too few to rule out anything
    few = sweep(_lottery(n=10, seed=3), designs=["trial"], assigned=["treat"], targets=["pay"],
                fdr=1.0).findings[0]
    assert (
        "rule out" not in few.sentence and "That is a lot: half of all values lie" in few.sentence
    )


def test_a_clear_answer_is_not_joined_by_the_unclear_ones():
    """Two outcomes at one pass mark, and only one of them moves. The other question was asked as
    well, so it is answered, but nobody may read that it changes."""
    df = _people(effect=12.0)
    df["height"] = np.random.default_rng(5).normal(170, 9, len(df))
    found = sweep(df, at=[("score", 60, "the pass mark")], targets=["income", "height"],
                  designs=["rd"], search=False, fdr=1.0, replicas=99)
    assert [f.test.target for f in found.findings] == ["income", "height"]
    first, second = found.findings
    assert first.headline == "A jump in income at score = 60" and first.also == []
    assert second.headline.startswith("No clear ") and second.grade == "weak"
    # and with the usual rate of false alarms only what is clear is listed
    usual = sweep(df, at=[("score", 60, "the pass mark")], targets=["income", "height"],
                  designs=["rd"], search=False, replicas=99)
    assert [f.headline for f in usual.findings] == [first.headline]


def test_the_page_shows_a_null_and_does_not_count_it_as_a_finding(tmp_path):
    from natex.sweep.report import sweep_page, write_report

    found = _ask("did")
    page = sweep_page([found], tmp_path, figures=False)
    entry = page["findings"][0]
    assert entry["headline"].startswith("No clear jump in rent for Ash")
    assert "The data allow anything from" in entry["paragraph"]
    assert entry["verdict"].startswith("No clear change") and entry["grade"] == NONE
    assert page["doubtful"] == []  # it did not fail the checks: there is nothing to check
    assert page["summary"].startswith("0 findings · 1 answer that says no")
    text = write_report(found, tmp_path / "written", figures=False).with_name("report.md")
    assert "No clear jump in rent for Ash in 2003" in text.read_text()


def test_the_command_line_prints_an_answer_of_no(tmp_path):
    from typer.testing import CliRunner

    from natex.cli import app

    _births().to_csv(tmp_path / "births.csv", index=False)
    done = CliRunner().invoke(app, [
        "sweep", str(tmp_path / "births.csv"), "--out", str(tmp_path / "out"), "--at",
        "year=1990=a law", "--outcome", "births", "--fdr", "1", "--workers", "1"])
    assert done.exit_code == 0, done.output
    assert "[none] No clear" in done.output and "in births in " in done.output
    assert "questions, 0 findings" in done.output


# ---------------------------------------------------------------------------------------
# p-value and interval answer different questions
# ---------------------------------------------------------------------------------------

UNSURE = "is clear, how much is not."


@pytest.mark.parametrize("name", [q for q in QUESTIONS if q != "waves"])  # one formula for both
def test_an_interval_without_zero_beside_a_no_is_explained_once(name):
    f = _with_p(name, QUESTIONS[name][3], 0.3)
    assert not f.effect.ci[0] <= 0 <= f.effect.ci[1]
    assert f.headline.startswith("No clear ") and "no clear" in _first(f.sentence)
    assert "The data allow" not in f.sentence  # "from 9 to 14 higher" would be a yes
    assert f.sentence.count("takes it for granted that there is a") == 1, f.sentence
    why = {"policy": "at random, a change as large comes up in about 30% of all draws",
           "trial": "drawn again, a difference as large comes up in about 30% of all draws"}
    assert why.get(name, "a smooth curve describes the data as well") in f.sentence
    size = next(c for c in f.checks if c.name == "clear size")
    assert size.passed is None and "granted" not in size.detail  # said once, and no plus


@pytest.mark.parametrize("name", QUESTIONS)
def test_an_interval_with_zero_beside_a_yes_is_explained_once(name):
    f = _with_p(name, 0.0, 0.001)
    assert f.effect.ci[0] <= 0 <= f.effect.ci[1]
    assert "clear" not in f.headline and "95% interval" in f.sentence
    assert f.sentence.count(UNSURE) == 1 and "maybe no change" not in f.sentence, f.sentence


@pytest.mark.parametrize("name", QUESTIONS)
def test_nothing_is_explained_where_both_agree(name):
    for effect, p in ((0.0, 0.3), (QUESTIONS[name][3], 0.001)):
        f = _with_p(name, effect, p)
        assert UNSURE not in f.sentence and "for granted" not in f.sentence


def test_one_of_many_questions_has_an_interval_of_its_own():
    """Clear when it is asked alone, but one of fifty questions comes out like that by chance."""
    found = _ask("its", effect=20.0)
    test = replace(found.findings[0].test, p_value=0.01, q_value=0.4)
    f = examine(found.table, test, np.random.default_rng(0))
    assert "p = 0.01 for this question alone, 0.4 when all that were asked count" in f.sentence
    assert "belongs to this question alone" in f.sentence and "for granted" not in f.sentence


def test_a_bend_is_told_with_its_interval():
    year = np.arange(1960, 2011)
    noise = np.random.default_rng(1).normal(0, 1, year.size)
    df = pd.DataFrame({"year": year, "births": 100 + 2.0 * np.clip(year - 1985, 0, None) + noise})
    table = build_table(df)
    bend = next(t for t in run_job(table, Job("its", "year", ("births",), at=1985.0),
                                   np.random.default_rng(0), replicas=99) if t.kind == "kink")
    f = examine(table, bend, np.random.default_rng(0))
    slopes = r"changes from (\S+) per year to (\S+) per year \(95% interval (\S+) to (\S+)\)"
    left, right, low, high = (float(q.replace("\u2212", "-")) for q in
                              re.search(slopes, f.sentence).groups())
    assert abs(left) < 0.3 and low < right < high and 1.7 < right < 2.3
    # where p and interval disagree the reason is about bends
    low, high = f.effect.ci
    no = examine(table, replace(bend, p_value=0.3), np.random.default_rng(0))
    assert "95% interval of the second slope" in no.sentence and "there is a bend" in no.sentence
    straight = build_table(df.assign(births=100 + noise))
    yes = examine(straight, replace(bend, p_value=0.001), np.random.default_rng(0))
    assert "That the trend changes there is clear, how much is not." in yes.sentence


# ---------------------------------------------------------------------------------------
# a share lies between nothing and all of it
# ---------------------------------------------------------------------------------------


def _numbers(text):
    return [float(q) for q in re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace("\u2212", "-"))]


def _column(name, values):
    """One column as a sweep reads it."""
    df = pd.DataFrame({name: values, "x": np.random.default_rng(0).normal(size=len(values))})
    return build_table(df)[name]


OPEN = Variable("open", "open", "binary", np.tile([0.0, 1.0], 30), "flag")


@pytest.mark.parametrize("name, top", [("open", 1.0), ("percent_open", 100.0), ("share_open", 1.0)])
def test_the_difference_of_two_shares_fits_the_numbers_beside_it(name, top):
    """Whatever a straight line predicts: both levels lie between nothing and everything, and what
    is printed as their difference is the difference between the two numbers."""
    rng = np.random.default_rng(0)
    v = OPEN if name == "open" else _column(name, rng.uniform(0, top, 60))
    printed = 1.0 if name == "share_open" else 100.0
    for _ in range(500):
        left, right, half = *rng.uniform(-0.3, 1.3, 2), rng.uniform(0, 1.5)
        gap = right - left
        told = _told(v, Effect(*(top * q for q in (gap, half / 2)), (
            top * (gap - half), top * (gap + half)), top * left, top * right))
        (a,), (b,) = _numbers(told.left), _numbers(told.right)
        assert 0 <= a <= printed and 0 <= b <= printed, told
        if not told.size:  # both beyond the same end: nobody can say how much
            assert told.note and abs(a - b) < 0.02 * printed
            continue
        by = _numbers(told.size)[0] * (1 if "higher" in told.size else -1)
        assert by == pytest.approx(b - a, abs=1e-6), told
        assert ("%" in told.left) == ("point" in told.size) == (name != "share_open")
        beyond = [q for q in (left, right) if not -0.005 <= q <= 1.005]
        assert bool(told.note) == bool(beyond) == ("at most" in told.size), told
        assert ("less than 0" in told.note) == (min(left, right) < -0.005) and (
            "more than" in told.note) == (max(left, right) > 1.005)
        for end in _numbers(told.interval):  # the interval too, for what stands on the left
            assert -0.011 * printed <= a + end <= 1.011 * printed, told


def test_a_share_that_a_line_would_make_negative():
    """The others fall by fifteen points, the group had only five: nobody can expect less than
    none of them."""
    rng = np.random.default_rng(2)
    n = 4000
    late, near = rng.random(n) < 0.5, rng.random(n) < 0.4
    chance = np.where(near, np.where(late, 0.04, 0.05), np.where(late, 0.15, 0.30))
    df = pd.DataFrame({"year": np.where(late, 1981, 1978), "near": np.where(near, "yes", "no"),
                       "sold": (rng.random(n) < chance).astype(int)})
    f = sweep(df, designs=["waves"], targets=["sold"], groups=["near"], fdr=1.0).findings[0]
    assert f.effect.left < -0.05 and f.test.clear
    assert re.search(r"is \d+% instead of the 0% that the change among the others implies "
                     r"\(at most \d+ percentage points higher\)", f.sentence)
    assert "A share cannot be less than 0%" in f.sentence and "to +" not in f.sentence
    no = examine(build_table(df), replace(f.test, p_value=0.4, q_value=float("nan")),
                 np.random.default_rng(0))
    assert "and the change among the others implies 0%" in no.sentence
    assert "A share cannot be less than 0%" in no.sentence


def test_no_size_where_both_lines_leave_the_scale():
    yes = _told(OPEN, Effect(-0.05, 0.02, (-0.09, -0.01), -0.01, -0.06))
    assert (yes.left, yes.right, yes.size) == ("0%", "0%", "")
    month = np.arange(120)
    share = np.clip(np.where(month < 60, 24 - 0.6 * month, 0.0), 0, None)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"month": month, "percent_paper": np.clip(
        share + rng.uniform(0, 0.4, 120) * (share > 0), 0, None)})
    table = build_table(df)
    jump = next(t for t in run_job(table, Job("its", "month", ("percent_paper",), at=60.0),
                                   np.random.default_rng(0), replicas=99) if t.kind == "jump")
    f = examine(table, replace(jump, p_value=0.001), np.random.default_rng(0))
    for q in re.findall(r"([\d.]+)%", f.sentence):
        assert 0 <= float(q) <= 100
    assert "\u2212" not in f.sentence.split("(")[0]


@pytest.mark.parametrize("name, share", [
    ("percent_ungraded", True), ("told_pct", True), ("share_of_women", True),
    ("percent_change", False), ("pct_growth", False), ("share_price", False), ("score", False)])
def test_which_columns_are_shares(name, share):
    """A share price or a growth rate may be anything, also where all values lie below 100."""
    v = _column(name, np.random.default_rng(1).uniform(5, 60, 80).round(1))
    told = _told(v, Effect(20.0, 2.0, (16.0, 24.0), -3.0, 17.0))
    assert ("cannot be less than 0%" in told.note) == share
    assert told.size == ("at most 17.0 percentage points higher" if share else "20 higher")


def test_a_slow_change_of_a_share_is_no_standstill():
    from natex.sweep.findings import _slope

    year = Variable("year", "year", "time", np.arange(1960.0, 2020.0))
    assert _slope(OPEN, year, 0.0004) == "+0.04 points per year"
    assert _slope(OPEN, year, -0.0125) == "\u22121.2 points per year"
    assert _slope(OPEN, year, 1e-18) == "+0.0 points per year"


def test_small_differences_of_shares():
    """One point is one point, and two shares that differ do not look the same."""
    def words(left, right):
        t = _told(OPEN, Effect(right - left, 0.01, (right - left - 0.02, right - left + 0.02),
                               left, right))
        return t.left, t.right, t.size

    assert words(0.42, 0.41) == ("42%", "41%", "1 percentage point lower")
    assert words(0.684, 0.681) == ("68.4%", "68.1%", "0.3 percentage points lower")
    assert words(0.234, 0.286) == ("23.4%", "28.6%", "5.2 percentage points higher")
    assert words(0.3, 0.3) == ("30%", "30%", "equally high")
    # an end of the interval on its own is no level
    nothing = _told(OPEN, Effect(0.02, 0.01, (0.0, 0.04), 0.40, 0.42))
    assert (nothing.low, nothing.high) == ("no change", "4.0 points higher")


# ---------------------------------------------------------------------------------------
# numbers for people
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, base, holds", [
    ("log10_size", 10.0, "log10_size holds logarithms to the base 10"),
    ("compute sold (log10 H100e)", 10.0, "holds logarithms to the base 10"),
    ("log2_dose", 2.0, "log2_dose holds logarithms to the base 2"),
    ("ln_wage", np.e, "ln_wage holds natural logarithms"),
    ("log_reports", np.e, "log_reports is taken to hold natural logarithms")])
def test_logarithms_are_told_as_what_they_stand_for(name, base, holds):
    v = _column(name, np.random.default_rng(0).normal(2, 0.3, 80))
    told = _told(v, Effect(0.2, 0.05, (0.1, 0.3), 2.0, 2.2))
    assert _numbers(told.left)[0] == pytest.approx(base**2.0, rel=0.05)
    assert _numbers(told.right)[0] == pytest.approx(base**2.2, rel=0.05)
    assert told.size == f"{100 * (base**0.2 - 1):.0f}% higher"
    assert told.interval.startswith("+") and "%" in told.interval
    assert (
        f"In the table {told.left} is 2 and {told.right} is 2.2: " in told.note
        and holds in told.note
    )


@pytest.mark.parametrize("name, values", [
    ("log_files", np.arange(1.0, 81.0)),  # so many files
    ("log_loss", np.linspace(0.2, 1.7, 80)),  # the score of a classifier
    ("catalog", np.linspace(0.2, 1.7, 80)), ("login_hours", np.linspace(0.2, 1.7, 80)),
    ("log10_x", np.linspace(0.5, 900.5, 80))])  # no table counts up to 1e900
def test_which_columns_hold_no_logarithms(name, values):
    told = _told(_column(name, values), Effect(0.2, 0.05, (0.1, 0.3), 2.0, 2.2))
    assert (told.left, told.right, told.size, told.note) == ("2", "2.2", "0.2 higher", "")


def test_a_question_about_a_column_of_logarithms():
    df = _births(effect=10.0)
    df["log_births"] = np.log(df.pop("births"))
    f = sweep(df, designs=["its"], at=[("year", 1990, "a law")], targets=["log_births"],
              search=False, fdr=1.0, replicas=99).findings[0]
    said = re.search(r"The typical value behind log_births goes from (\S+) just before to (\S+) "
                     r"just after \((\S+)% higher", f.sentence)
    assert said, f.sentence
    assert float(said[1]) == pytest.approx(108, abs=3) and float(said[2]) == pytest.approx(
        119, abs=3
    )
    bend = _told_words("log_births", df, kind="kink")
    assert re.search(r"slope of log_births (is|changes from) [+\u2212][\d.]+% per year", bend)


def _told_words(target, df, kind):
    table = build_table(df)
    test = next(t for t in run_job(table, Job("its", "year", (target,), at=1990.0),
                                   np.random.default_rng(0), replicas=99) if t.kind == kind)
    return examine(table, test, np.random.default_rng(0)).sentence


def test_the_result_says_on_which_scale_its_numbers_are(tmp_path):
    """Counts are compared as square roots, prices as logarithms. Whoever reads the result file
    must know that, and gets the levels as they are and the size in percent."""
    import json

    found = _ask("arrivals")
    f = found.findings[0]
    assert f.effect.scale == "2 * sqrt(rows per month + 3/8)"
    left, right = f.effect.levels
    assert left == pytest.approx((f.effect.left / 2) ** 2 - 3 / 8)
    assert f.effect.percent == pytest.approx(100 * (right / left - 1))
    assert f.effect.percent_ci[0] < f.effect.percent < f.effect.percent_ci[1]
    saved = json.loads((found.save(tmp_path) / "findings.json").read_text())["findings"][0]
    assert saved["effect"]["scale"] == f.effect.scale and saved["clear"] is False

    rng = np.random.default_rng(0)
    prices = _people().assign(price=lambda d: np.exp(rng.normal(8 + 0.4 * (d.score >= 60), 1.2)))
    g = sweep(prices, designs=["rd"], at=[("score", 60, "a limit")], targets=["price"],
              search=False, fdr=1.0, replicas=99).findings[0]
    assert g.effect.scale == "log10 of price"
    assert g.effect.levels[1] == pytest.approx(10**g.effect.right)
    assert g.effect.percent == pytest.approx(100 * (10**g.effect.estimate - 1))
    share, plain = _ask("rd, share").findings[0].effect, _ask("rd").findings[0].effect
    assert share.scale == "share of the rows, from 0 to 1" and np.isnan(share.percent)
    assert plain.scale == "as in the table" and plain.levels == (plain.left, plain.right)
    assert plain.percent == pytest.approx(100 * plain.estimate / plain.left)


@pytest.mark.parametrize("name, values, step", [
    ("days from 2 August", (-120, 120), r"[\d.]+ days"), ("age_in_years", (18, 90), "2 years"),
    ("margin", (-0.5, 0.5), r"0\.0\d+ of margin"), ("worth", (0, 1000), r"\d+ units of worth"),
    ("percent_poor", (0, 60), r"[\d.]+ points of percent_poor")])
def test_a_count_says_per_what(name, values, step):
    """"12 rows per bin" is no number that anybody can check."""
    rng = np.random.default_rng(0)
    x = rng.uniform(*values, 700)
    df = pd.DataFrame({name: x.round(0 if values[1] > 1 else 4), "size": rng.normal(size=700)})
    table = build_table(df)
    at = float(np.median(df[name]))
    jump = next(t for t in run_job(table, Job("density", name, (ROWS,), at=at),
                                   np.random.default_rng(0), replicas=99) if t.kind == "jump")
    f = examine(table, jump, np.random.default_rng(0))
    assert re.search(rf"There are [\d.]+ rows per {step} just below", f.sentence), f.sentence


def test_a_bin_on_a_log_scale_is_a_step_in_percent():
    from natex.sweep.findings import step_name

    size = Variable("size", "size", "numeric", np.linspace(0, 6, 50), "log10")
    assert step_name(0.1, size) == "step of 26% in size"
    assert step_name(0.5, size) == "step to 3.2 times the size"
    week = Variable("week", "week", "time", np.arange(60.0))
    assert step_name(1.0, week) == "week" and step_name(4.0, week) == "4 weeks"


def test_twice_as_many_is_not_two_times_more():
    from natex.sweep.findings import _ratio

    assert _ratio(2.3) == "2.3 times as high" and _ratio(2.3, many=True) == "2.3 times as many"
    assert _ratio(1.18) == "18% higher" and _ratio(0.23, many=True) == "77% fewer"
    assert _ratio(0.05) == "95% lower" and _ratio(0.0004) == "more than 99% lower"
    assert _ratio(1.00001) == "equally high" and _ratio(140.0) == "140 times as high"
    f = _ask("arrivals", effect=0.8).findings[0]
    assert re.search(r"\([\d.]+ times as many; 95% interval [\d.]+x to [\d.]+x\)", f.sentence)
    # and in the sentences with "than"
    doubled = _shops().assign(shops=lambda d: np.exp(d.shops / 2) * np.where(d.law, 2.5, 1))
    g = sweep(doubled, designs=["policy"], targets=["shops"], groups=["law"], fdr=1.0,
              replicas=99).findings[0]
    assert re.search(r"is [\d.]+ times as high there as the units without it imply", g.sentence), (
        g.sentence)


def test_the_ends_of_an_interval_below_one_are_told_in_percent():
    """Nobody pictures "0.016x to 0.71x"."""
    from natex.sweep.findings import _factors

    assert _factors(0.016, 0.71) == ["−98%", "−29%"]
    assert _factors(0.0046, 1.15) == ["−99.5%", "+15%"]
    assert _factors(0.00002, 0.5) == ["−99.998%", "−50%"]
    assert _factors(1.8, 3.0) == ["1.8x", "3x"] and _factors(0.05, 4.0) == ["0.05x", "4x"]


def test_numbers_that_differ_do_not_look_the_same():
    from natex.words import apart

    assert apart(11.6213, 11.6149) == ("11.621", "11.615")
    assert apart(2.31e25, 2.3105e25) == ("2.3100e25", "2.3105e25")
    assert apart(1_231_200, 1_232_400) == ("1.2312 million", "1.2324 million")
    assert apart(25.8, 25.53) == ("25.8", "25.5") and apart(5.0, 5.0) == ("5", "5")
    assert apart(-3.21, -3.2) == ("\u22123.21", "\u22123.2") and apart(289, 750) == ("289", "750")
    for name in ("trial", "did"):
        f = _ask(name).findings[0]
        a, b = _numbers(_first(f.sentence).split("average of")[1].split("(")[0].replace(
            "town = Ash", ""))[:2]
        assert a != b, f.sentence


@pytest.mark.parametrize("name, limits, levels, factors", [
    ("log10_size", (1.9, 4.1), ["100", "1000", "10,000"], ["×0.1", "×1", "×10"]),
    ("ln_size", (4.5, 9.4), ["100", "1000", "10,000"], ["×0.1", "×1", "×10"]),
    ("log2_size", (6.5, 13.5), ["100", "1000", "10,000"], ["×0.1", "×1", "×10"]),
    ("ln_size", (3.28, 3.57), ["27", "28.5", "30", "31.5", "33"], ["×0.9", "×1", "×1.1"]),
    ("size", (1.9, 4.1), ["2", "2.5", "3", "3.5", "4"], ["−1", "0", "1"]),
])
def test_axes_show_what_logarithms_stand_for(name, limits, levels, factors):
    """Like the sentence: 100 and 1000 instead of 2 and 3, and a change as a factor."""
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep.figures import change_axis, value_axis

    v, wide = _column(name, np.linspace(*limits, 60)), 2.2 * (limits[1] - limits[0]) / 4.4
    fig, (ax, side) = plt.subplots(1, 2)

    def shown(axis, low, high):
        fig.canvas.draw()
        return [t.get_text() for t in axis.get_ticklabels() if low <= t.get_position()[1] <= high]
    try:
        ax.set_ylim(*limits)
        value_axis(ax.yaxis, v, "rows")
        assert ax.get_ylabel() == ("size" if name == "size" else f"values behind {name}")
        assert set(levels) <= set(shown(ax.yaxis, *limits))
        side.set_ylim(-wide, wide)
        assert change_axis(side.yaxis, v) == ("" if name == "size" else ", as a factor")
        assert set(factors) <= set(shown(side.yaxis, -wide, wide))
    finally:
        plt.close(fig)


def test_the_survey_compares_sizes_in_the_same_words():
    """A group and a date without a column for the policy: the sentence of the survey."""
    from types import SimpleNamespace

    from natex.survey.families.did import UNRECORDED, _told_by_date

    price = Variable("price", "price", "numeric", np.linspace(1, 9, 60), "log10")
    wage = _column("log_wage", np.linspace(1, 9.5, 60))
    who = {"group": "town = Ash", "date": "2003", "policy": UNRECORDED}
    table, nobody = SimpleNamespace(rows_are="rows"), SimpleNamespace(trait=False, guessed=False)

    def said(v, d):
        return _told_by_date(table, v, Effect(d, 0.1, (d / 2, 2 * d), 1.0, 1.0 + d), nobody, who)[1]
    assert "is 2.5 times as high in town = Ash as the change elsewhere implies (95% interval" in (
        said(price, np.log10(2.5)))
    assert "is 20% higher in town = Ash than the change elsewhere implies (95% interval" in (
        said(price, np.log10(1.2)))
    logs = said(wage, np.log(1.2))
    assert "the typical value behind log_wage is 20% higher in town = Ash than" in logs
    assert logs.endswith("). log_wage is taken to hold natural logarithms.")


def test_an_end_of_an_interval_near_zero_is_not_printed_as_zero():
    from natex.sweep.findings import _more_rows, _whole

    assert (_whole(0.3, "+"), _whole(37.2, "+"), _whole(-13.0, "+")) == ("+0.3", "+37", "-13")
    assert (_more_rows(0.3), _more_rows(-1234.4)) == ("0.3 more", "1,234 fewer")


def test_two_slopes_that_differ_do_not_look_the_same():
    from natex.sweep.findings import _told_bend

    year = Variable("year", "year", "time", np.arange(1960.0, 2020.0))
    size = Variable("size", "size", "numeric", np.linspace(1, 9, 60))
    price = Variable("price", "price", "numeric", np.linspace(1, 9, 60), "log10")
    for v, left, right, words in (
            (size, 1.104, 1.146, ("+1.10", "+1.15")), (OPEN, 0.0312, 0.0314, ("+3.12", "+3.14")),
            (price, np.log10(1.0341), np.log10(1.0344), ("+3.41%", "+3.44%"))):
        told = _told_bend(v, year, Effect(right - left, 0.1, (-0.1, 0.1), left, right))
        assert (told.left.split(" ")[0], told.right.split(" ")[0]) == words


def test_a_test_says_what_it_counts():
    """The number of rows that an answer rests on, whatever its ``n`` counts."""
    rows = {name: len(QUESTIONS[name][0]()) for name in QUESTIONS}
    counts = {"rd": "rows", "its": "rows", "did": "rows", "waves": "rows", "trial": "rows",
              "policy": "rows (n), units without and with it (n_left, n_right)",
              "arrivals": "periods"}
    for name, what in counts.items():
        t = _ask(name).findings[0].test
        assert t.counts == what, name
        assert 0.9 * rows[name] <= t.rows <= rows[name] and (what != "rows" or t.n == t.rows), name
    table = build_table(_people())
    tests = run_job(table, Job("density", "score", (ROWS,), at=60.0), np.random.default_rng(0),
                    replicas=99)
    assert {t.kind: t.counts for t in tests} == {"jump": "bins", "pile": "rows"}
    assert [t.rows for t in tests] == [595, 600]  # a jump is looked for between the far ends
    f = examine(table, tests[0], np.random.default_rng(0))
    assert "5 of 600 rows are left out: they lie at the far ends." in f.sentence


def test_rows_that_cannot_be_compared_are_mentioned():
    """Ash has rows in years without any other town: they are left out, and the answer says so."""
    df = _rents()
    early = pd.DataFrame({"town": "Ash", "year": np.repeat(np.arange(1980, 1985), 3),
                          "rent": np.random.default_rng(3).normal(10, 2, 15)})
    f = sweep(pd.concat([df, early], ignore_index=True), designs=["did"], targets=["rent"],
              groups=["town = Ash"], at=[("year", 2003, "a law")], search=False, fdr=1.0,
              replicas=99).findings[0]
    ash = int((df.town == "Ash").sum()) + 15
    assert (f"15 of {ash} rows with town = Ash are left out: there are no other rows from the same "
            "period." in f.sentence), f.sentence
    assert "left out" not in _ask("did").findings[0].sentence
    # a town that got the law at once has no years without it
    shops = _shops(units=22)
    shops.loc[shops.town == "town 00", "law"] = 1
    g = sweep(shops, designs=["policy"], targets=["shops"], groups=["law"], fdr=1.0,
              replicas=99).findings[0]
    assert "1 of 22 units (town) is left out: no before and after can be compared there." in (
        g.sentence)
    late = _ask("arrivals").findings[0]
    assert re.search(r"\d+ of 900 rows are left out: the last month may not be complete\.",
                     late.sentence)


# ---------------------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------------------


def _refused(df, design, **options):
    """(the reason of the first question that got no answer, the notes of the run)."""
    options = {"search": "at" not in options, "fdr": 1.0, "replicas": 99, **options}
    r = sweep(df, designs=[design], **options)
    assert not r.findings and r.tests["p_value"].isna().any()
    return r.tests["reason"].iloc[0], r.notes


def test_a_column_that_never_varies_is_not_said_to_be_missing():
    """It is in the table. What it lacks is a second value."""
    df = _people().assign(ungraded=0, blank=np.nan)
    df["person_id"] = [f"{i:05d}" for i in np.random.default_rng(0).permutation(len(df))]
    for name, why in (("ungraded", "it is 0 in all 600 rows"), ("blank", "it is empty"),
                      ("person_id", "it is different in every row, like a name")):
        with pytest.raises(ValueError, match=f"no usable column named '{name}': {why}"):
            sweep(df, designs=["rd"], targets=[name])
    df.loc[:4, "ungraded"] = np.nan
    with pytest.raises(ValueError, match="it is 0 in all 595 rows that have a value"):
        sweep(df, designs=["rd"], targets=["ungraded"])
    with pytest.raises(ValueError, match="no usable column named 'Incom': the table has none; "
                                         "did you mean 'income'"):
        sweep(df, targets=["Incom"])
    with pytest.raises(ValueError, match="no column to look for a cutoff in: 'ungraded': it is 0"):
        sweep(df, at=[("ungraded", 1, None)])


def test_a_group_without_enough_rows_is_told_from_one_that_does_not_exist():
    df = _rents()
    few = pd.concat([df[df.town != "Ash"], df[df.town == "Ash"].iloc[:5]], ignore_index=True)
    ask = dict(designs=["did"], targets=["rent"], at=[("year", 2003, None)], search=False)
    with pytest.raises(ValueError, match="no usable column named 'town = Ash': only 5 rows have "
                                         r"this value \(need 12\)"):
        sweep(few, groups=["town = Ash"], **ask)
    with pytest.raises(ValueError, match="'town = Ahs': no row has this value; did you mean "
                                         "'town = Ash'"):
        sweep(df, groups=["town = Ahs"], **ask)
    nearly = df.assign(town=np.where(np.arange(len(df)) < 7, "Birch", "Ash"))
    with pytest.raises(ValueError, match="'town = Ash': only 7 rows have another value"):
        sweep(nearly, groups=["town = Ash"], **ask)


def test_every_condition_that_fails_is_named_with_what_the_table_has():
    """Two more rows would not help where the date also lies too close to the end."""
    df = _births().iloc[:11]  # 1960 to 1970
    why, notes = _refused(df, "its", targets=["births"], at=[("year", 1968, "a law")])
    assert why == ("only 11 complete rows (need 12); only 3 rows from 1968 on (need 4)")
    assert notes[-1] == f"no answer for births at year = 1968 (a law): {why}"
    why, _ = _refused(df, "its", targets=["births"], at=[("year", 1962, "a law")])
    assert why == ("only 11 complete rows (need 12); only 2 rows before 1962 (need 4)")
    longer = _births()
    why, _ = _refused(longer, "its", targets=["births"], at=[("year", 2008, None)])
    assert why == "only 3 rows from 2008 on (need 4)"
    why, _ = _refused(longer, "its", targets=["births"], at=[("year", 2030, None)])
    assert why == "no rows from 2030 on (need 4)"
    few = _people(n=36)
    why, _ = _refused(few, "rd", targets=["income"], at=[("score", 97, None)])
    assert re.fullmatch(r"only 36 complete rows \(need 40\); (only \d|no) rows? from score = 97 on "
                        r"\(need 10\)", why)


def test_a_group_that_is_too_small_is_told_apart_from_too_few_periods():
    df = _rents()
    ash = df[df.town == "Ash"].iloc[:15]
    small = pd.concat([ash, df[df.town != "Ash"]])
    ask = dict(targets=["rent"], groups=["town = Ash"])
    why, _ = _refused(small, "did", at=[("year", 2003, "a law")], **ask)
    assert why.startswith("only 15 rows with town = Ash (need 16)") and "shared" not in why
    late = df[(df.town == "Ash") & (df.year >= 2002)].sort_values("year")
    late = pd.concat([late[late.year == 2002].iloc[:1], late[late.year > 2002].iloc[:14]])
    why, _ = _refused(pd.concat([late, df[df.town != "Ash"]]), "did", at=[("year", 2003, "a law")],
                      **ask)
    assert "; only 1 row with town = Ash before 2003 (need 6)" in why, why
    short = df[df.year >= 2006]
    why, _ = _refused(short, "did", at=[("year", 2010, "a law")], **ask)
    assert why == "only 9 periods with rows of both sides (need 10)"
    why, _ = _refused(df, "did", at=[("year", 2013, "a law")], **ask)
    assert why == "only 2 periods from 2013 on (need 4)"


def test_too_few_rows_to_count_are_told_apart_from_too_few_dates():
    df = _entries(n=36)
    why, _ = _refused(df, "arrivals", at=[("registered", "2012-05-01", "a law")])
    assert why == "only 36 rows (need 50)"
    same = pd.DataFrame({"registered": np.repeat(pd.date_range("2010-01-05", periods=12, freq="MS"),
                                                 9), "size": np.arange(108.0) % 7})
    why, _ = _refused(same, "arrivals", at=[("registered", "2010-08-01", "a law")])
    assert why == "only 12 different values of registered (need 15)"


def test_steps_in_which_rows_are_counted_are_not_called_rows():
    """68 rows lie at 20 steps of a scale: the steps are too few on one side, not the rows."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"score": np.r_[rng.uniform(0, 90, 60), rng.uniform(90, 100, 8)].round(1),
                       "x": rng.normal(size=68)})
    why, _ = _refused(df, "density", at=[("score", 93, "a line")])
    assert re.fullmatch(
        r"rows are counted per [\d.]+ units of score, and only [1-4] of these steps "
        r"lies? from score = 93 on \(need 5\)",
        why,
    )


def test_too_few_units_for_a_policy():
    one = dict(targets=["shops"], groups=["law"])
    why, notes = _refused(_shops(units=8, with_it=1), "policy", **one)
    assert why == "only 7 other units (town) could have had law instead (need 9)"
    assert notes[-1] == f"no answer for shops once law switches on: {why}"
    why, _ = _refused(_shops(units=4, with_it=2), "policy", **one)
    assert why == "only 4 units (town) (need 5)"
    limit = _shops(units=8, with_it=1)
    limit["limit"] = 18 + (limit.town == limit.town[0]) + 1.5 * limit.pop("law")
    _, notes = _refused(limit, "policy", targets=["shops"], groups=["limit rises"])
    assert notes[-1] == ("no answer for shops once limit rises: only 7 other units (town) could "
                         "have had it instead (need 9)")


def test_too_few_rows_in_one_of_four_cells_or_with_one_setting():
    df = _houses()
    near = (df.near == "yes") & (df.year == 1981)
    few = df[~near | (near.cumsum() <= 5)]
    why, _ = _refused(few, "waves", targets=["price"], groups=["near"])
    assert why == "only 5 rows with near in 1981 (need 8)"
    lot = _lottery()
    lot = lot[(lot.treat == 0) | (lot.treat.cumsum() <= 3)]
    why, _ = _refused(lot, "trial", targets=["pay"], assigned=["treat"])
    assert why == "only 3 rows with treat = yes (need 5)"


def test_with_one_unit_p_has_a_floor():
    """One town of eleven has the law: even the largest change of all comes up once in eleven."""
    r = sweep(_shops(effect=30.0, units=11, with_it=1), designs=["policy"], targets=["shops"],
              groups=["law"], fdr=1.0, replicas=99)
    f = r.findings[0]
    assert f.test.p_value == pytest.approx(1 / 11) and not f.test.clear
    assert "in 1 of 11 units (town), first in 2006. With so few units p cannot fall below 1/11, " \
           "however large the change is." in f.sentence
    # with more units nothing needs to be said
    assert "cannot fall below" not in _ask("policy").findings[0].sentence


def test_a_run_says_which_named_questions_it_could_not_answer():
    """Without any restriction: one line if nothing at all can be said about the date."""
    df = _births().iloc[:11].assign(deaths=lambda d: d.births.to_numpy()[::-1] + d.year % 3)
    r = sweep(df, at=[("year", 1968, "a law")], search=False, replicas=99)
    told = [n for n in r.notes if n.startswith("no answer")]
    assert told == ["no answer at year = 1968 (a law): only 11 complete rows (need 12); only 3 "
                    "rows from 1968 on (need 4) (its); only 11 rows (need 50); only 11 different "
                    "values of year (need 15) (arrivals)"]
    assert r.remarks == told
    more = sweep(_births().assign(deaths=lambda d: d.births.to_numpy()[::-1]), search=False,
                 at=[("year", 1990, "a law")], replicas=99)
    # the number of rows cannot be tested, but nobody asked for it
    assert more.remarks == ["nothing clear at year = 1990 (a law): a curve without a break "
                            "describes births, deaths as well"]


def test_the_command_line_says_what_it_could_not_answer(tmp_path):
    from typer.testing import CliRunner

    from natex.cli import app

    _births().iloc[:11].to_csv(tmp_path / "births.csv", index=False)
    done = CliRunner().invoke(app, [
        "sweep", str(tmp_path / "births.csv"), "--at", "year=1968=a law", "--outcome", "births",
        "--out", str(tmp_path / "out")])
    said = " ".join(done.output.split())
    assert done.exit_code == 0, said
    assert ("no answer for births at year = 1968 (a law): only 11 complete rows (need 12); only 3 "
            "rows from 1968 on (need 4)") in said
    done = CliRunner().invoke(app, ["sweep", str(tmp_path / "births.csv"), "--design", "rd",
                                    "--out", str(tmp_path / "out")])
    said = " ".join(done.output.split())
    assert "nothing to test with rd: it needs a measured variable with at least 10 distinct " \
           "values. For a jump along year ask for its" in said


def test_something_is_missing_exactly_where_a_question_is_refused():
    """The conditions are looked at twice, by the test and in words: both have to agree."""
    from natex.sweep.refusals import _counted, _curve, _group

    rng, seen = np.random.default_rng(0), {True: 0, False: 0}

    def agree(df, design, running, target, look, at, group=None):
        table = build_table(df)
        if group is not None and group not in table:
            return
        job = Job(design, running, (target,), group, at=at, label="a law", named=True)
        for t in run_job(table, job, rng, replicas=9):
            if t.kind != "pile":  # these say themselves what is missing
                lacks = look(table, replace(t, named=at))
                assert bool(lacks) == (t.reason is not None), (design, len(df), at, t.reason, lacks)
                seen[bool(lacks)] += 1
    for n in (15, 20, 24, 45):
        series = pd.DataFrame({"year": np.arange(2000, 2000 + n), "births": rng.normal(size=n)})
        for after in (3, 9, 11, 15, 33):
            agree(series, "its", "year", "births", _curve, 2000.0 + after)
    for n in (30, 60, 300):
        cloud = pd.DataFrame({"score": rng.uniform(0, 100, n), "y": rng.normal(size=n)})
        for at in (5.0, 20.0, 60.0, 99.0):
            agree(cloud, "rd", "score", "y", _curve, at)
            agree(cloud, "density", "score", ROWS, _counted, at)
        day = pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 1460, n), "D")
        for at in (2010.1, 2010.5, 2012.0, 2013.8):
            agree(cloud.assign(day=day), "arrivals", "day", ROWS, _counted, at)
    for n in (60, 150, 600):
        for years in (9, 11, 25, 80):
            towns = pd.DataFrame({"town": rng.choice(list("ABCDEF"), n), "rent": rng.normal(size=n),
                                  "year": 1950 + rng.integers(0, years, n)})
            for after in (2, 4, 6, 12):
                agree(towns, "did", "year", "rent", _group, 1950.0 + after, "town = A")
    assert min(seen.values()) >= 30


# ---------------------------------------------------------------------------------------
# a design that does not fit, and questions that nobody can ask
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("make, asked, used, axis, options", [
    (_births, "rd", "its", "year", dict(at=[("year", 1990, "a law")], targets=["births"])),
    (_entries, "density", "arrivals", "registered", dict(at=[("registered", "2012-05-01", None)])),
    (_entries, "density", "arrivals", "registered", dict(running=["registered"])),
    (_people, "its", "rd", "score", dict(at=[("score", 60, None)], targets=["income"])),
    (_people, "arrivals", "density", "score", dict(at=[("score", 60, None)])),
])
def test_the_design_that_fits_the_axis_answers(make, asked, used, axis, options):
    """Along time a jump is an interrupted series, along a score a discontinuity: whoever asks
    for one where only the other fits means the same question."""
    r = sweep(make(), designs=[asked], fdr=1.0, replicas=99, search="at" not in options, **options)
    assert {f.test.design for f in r.findings} == {used} and set(r.tests["design"]) == {used}
    kind = "a time" if used in ("its", "arrivals") else "no time"
    assert f"asked as {used} instead of {asked}: {axis} is {kind}" in r.notes
    both = sweep(make(), designs=[asked, used], fdr=1.0, replicas=9, search="at" not in options,
                 **options)
    assert not [n for n in both.notes if n.startswith("asked as")]


def test_an_open_search_for_the_wrong_design_names_the_right_one():
    r = sweep(_births(), designs=["rd"], replicas=99)
    assert not r.findings
    assert r.notes[-1] == ("nothing to test with rd: it needs a measured variable with at least 10 "
                           "distinct values. For a jump along year ask for its")


def test_states_with_too_few_rows_each_are_no_missing_column():
    """Eighteen states, each surveyed every third year: "a column with at least 6 units" was there,
    but none of them had enough rows."""
    state, year = (k.ravel() for k in np.indices((18, 27)))
    there = (state + year) % 3 == 0
    df = pd.DataFrame({"state": [f"S{k:02d}" for k in state], "year": 1990 + year,
                       "score": np.random.default_rng(0).normal(size=state.size).round(3)})[there]
    r = sweep(df, designs=["subset"], replicas=99)
    assert r.notes[-1] == (
        "nothing to test with subset: it needs a date with at least 10 distinct values and a "
        "column with at least 6 units that have enough rows each (12, or 10 periods of a panel). "
        "state was not used: no category with at least 12 rows")


def test_units_that_are_seen_too_rarely_are_no_incomplete_rows():
    """Two in five years of sixteen places are known. "Only 0 complete rows" was the reason of the
    question how many rows there are, and there are 150, all of them complete."""
    rng = np.random.default_rng(0)
    place, year = (k.ravel() for k in np.indices((16, 24)))
    there = rng.random(place.size) < 0.4
    df = pd.DataFrame({"place": [f"P{k:02d}" for k in place], "year": 2000 + year,
                       "score": rng.normal(size=place.size).round(3)})[there]
    r = sweep(df, designs=["subset"], replicas=99)
    assert not r.found and "complete rows" not in "; ".join(r.notes)
    assert r.notes[-1].endswith("the units are seen too rarely, each in other periods")


def test_a_named_column_under_the_wrong_design_gets_the_right_one():
    """"Minwage: it is set aside" was said about the amount that the same table has an effect for,
    and "it needs a date with at least 10 distinct values" in a table of twenty years."""
    year, unit = np.tile(np.arange(2000, 2020), 24), np.repeat(np.arange(24), 20)
    law = (unit < 12) & (year >= 2005 + unit % 6)
    df = pd.DataFrame({"state": [f"S{u:02d}" for u in unit], "year": year, "law": law.astype(int),
                       "minwage": (5 + 0.05 * unit + law * (0.5 + unit % 4)).round(2),
                       "north": (unit % 2).astype(int),
                       "jobs": np.random.default_rng(0).normal(50, 2, year.size).round(2)})
    asked = {("dose", "law"): "law is a yes/no column; ask for policy",
             ("dose", "north"): "north is a yes/no column; ask for did",
             ("policy", "minwage"): "minwage is an amount; ask for dose",
             ("policy", "north"): "no state changes from one side of north to the other; ask for "
                                  "did",
             ("did", "law"): "state changes from one side of law to the other, so it is no fixed "
                             "group; ask for policy"}
    for (design, group), why in asked.items():
        r = sweep(df, designs=[design], groups=[group], replicas=9)
        assert r.asked == 0 and r.notes[-1] == f"nothing to test with {design}: {why}"


def test_a_column_that_follows_two_others_is_not_said_to_repeat_one_of_them():
    """"Helped was not examined: it says no more than age does" stood next to its own rule."""
    rng = np.random.default_rng(0)
    age, income = rng.integers(40, 91, 900), rng.lognormal(np.log(21000), 0.45, 900).round(-1)
    helped = (age >= 60) & (income <= 20000)
    df = pd.DataFrame({"age": age, "income": income, "helped": np.where(helped, "yes", "no"),
                       "visited": np.where(rng.random(900) < 0.3 + 0.3 * helped, "yes", "no")})
    notes = sweep(df, replicas=9, rng=rng).notes
    assert any("helped is yes exactly where age is 60 or more and income is " in n for n in notes)
    assert not any(n.startswith("helped was not examined") for n in notes)


def test_a_named_question_that_cannot_be_asked_gets_the_reason():
    def told(df, designs=None, **options):
        r = sweep(df, designs=designs, search=False, replicas=9, fdr=1.0, **options)
        return [n for n in r.notes if n.startswith("no answer")]

    law = [("year", 1990, "a law")]
    births = _births().assign(record=lambda d: 5 + (d.year - 1959) ** 1.5,
                              reform=lambda d: (d.year >= 1985).astype(int))
    assert told(births, targets=["record"], at=law) == [
        "no answer for record at year = 1990 (a law): it rises from every row to the next, like "
        "another name for year"]
    assert told(births, targets=["reform"], at=law) == [
        "no answer for share of rows with reform at year = 1990 (a law): it follows a rule along "
        "year and switches at 1985, so it is no outcome"]
    for years, words in (([1966, 1971, 1979, 1984], "1966 and 1971 and 1979 and 1984"), (
            [1964, 1967, 1971, 1975, 1979, 1983, 1987], "1964 and 1967 and 1971 and 1975 and 1979 "
            "and 2 more places")):  # a strike that comes and goes: every end is named, or counted
        table = births.assign(strike=np.searchsorted(years, births["year"], side="right") % 2)
        assert told(table, targets=["strike"], at=law) == [
            "no answer for share of rows with strike at year = 1990 (a law): it follows a rule "
            f"along year and switches at {words}, so it is no outcome"]
    assert told(births, ["arrivals"], at=law) == [
        "no answer for the number of rows at year = 1990 (a law): every row is one step of one "
        "series, so there is nothing to count"]
    assert told(births, ["did"], targets=["births"], at=law) == [
        "no answer for births at year = 1990 (a law): groups are compared, and every row is one "
        "step of one series"]
    shops = _shops()
    assert told(shops, ["policy"], targets=["shops"], at=[("year", 2006, "a law")]) == [
        "no answer for shops at year = 2006 (a law): policy reads its dates from the column that "
        "switches, so ask without a date"]
    assert told(shops, ["did"], targets=["shops"], groups=["law"], at=[("year", 2006, None)]) == [
        "no answer for shops for law at year = 2006: town changes from one side of law to the "
        "other, so it is no fixed group; ask for policy"]
    few = _people().assign(passed=lambda d: (np.arange(len(d)) < 60).astype(int))
    assert told(few, ["within"], targets=["income"], groups=["passed"],
                at=[("score", 60, None)]) == [
        "no answer for income for passed at score = 60: only 60 rows with passed (need 100)"]
    assert told(_people(), ["within"], targets=["income"], at=[("score", 60, None)], ignore=[
        "passed"]) == ["no answer for income at score = 60: no column splits the table into two "
                       "fixed groups of 100 rows or more that can be compared"]
    town = _rents().query("town == 'Ash'").assign(coin=lambda d: np.arange(len(d)) % 2)
    assert told(pd.concat([town, _rents().assign(coin=0)]), ["arrivals"], groups=["town = Ash"],
                at=[("year", 2003, "a law")]) == []
    long = _shops(periods=20)
    assert told(long, ["arrivals"], groups=["town = town 03"], at=[("year", 2006, None)]) == [
        "no answer for the number of rows with town = town 03 at year = 2006: every town has one "
        "row per period, so there is nothing to count"]
    assert told(births, ["rkd"], targets=["births"], at=law) == [
        "no answer for births at year = 1990 (a law): natex has no design 'rkd'"]


def _regions(effect=0.0, seed=1, n=1500, north=500):
    """Income along a score in three regions. Something happens at 60 in the North only."""
    rng = np.random.default_rng(seed)
    score = rng.uniform(0, 100, n).round(1)
    region = np.array(["North", "South", "West"])[np.r_[np.zeros(north, int),
                                                        rng.integers(1, 3, n - north)]]
    return pd.DataFrame({"score": score, "region": region, "income": 20 + 0.05 * score + rng.normal(
        0, 4, n) + effect * ((region == "North") & (score >= 60))})


def test_a_group_along_a_measured_variable_is_asked_about_its_own_rows():
    """Asking for a comparison of groups over time does not fit a score: the group's own rows on
    both sides of the point answer, and the others tell whether it happens to them as well."""
    how = dict(
        targets=["income"],
        groups=["region = North"],
        at=[("score", 60, None)],
        search=False,
        designs=["did"],
        fdr=1.0,
    )
    r = sweep(_regions(), **how)
    assert "asked as within instead of did: score is no time" in r.notes
    no = next(f for f in r.findings if f.test.kind == "jump")
    assert no.headline == "No clear jump in income at score = 60 in region = North"
    assert no.sentence.startswith("In region = North, the average of income is ")
    assert "no clear jump (p = " in no.sentence and "The data allow anything from" in no.sentence
    yes = sweep(_regions(4.0), **how).findings[0]
    assert yes.headline == "A jump in income at score = 60 in region = North, and only there"
    assert yes.grade != "weak"


def test_a_group_without_enough_rows_on_one_side_gets_every_reason():
    df = _regions(north=130)
    df = df[(df.region != "North") | (df.score < 60) | (df.score > 97)]
    r = sweep(df, targets=["income"], groups=["region = North"], at=[("score", 60, None)],
              search=False, designs=["within"], fdr=1.0)
    n, above = (int(((df.region == "North") & (df.score >= c)).sum()) for c in (0, 60))
    assert n < 100 and above < 10, "otherwise the table is no example"
    assert [m for m in r.notes if m.startswith("no answer")] == [
        f"no answer for income for North at score = 60: only {n} rows with "
        "region = North (need 100)"]


def test_units_that_moved_together_can_get_an_answer_of_no():
    """Which towns moved most is a question, too, and chance is an answer."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame([(f"town {u:02d}", 2000 + t, rng.normal(30, 2)) for u in range(12)
                       for t in range(16)], columns=["town", "year", "rent"])
    r = sweep(df, designs=["subset"], fdr=1.0)
    assert len(r.findings) == 1 and not r.found
    f = r.findings[0]
    assert re.fullmatch(r"No clear jump in rent for (town \d\d(, | or )?|\d+ more)+ in \d{4}, "
                        r"compared with the others", f.headline), f.headline
    assert f.test.p_value > 0.05


def test_a_group_must_say_yes_or_no():
    with pytest.raises(ValueError, match="'rent' is no group: it is neither a yes/no column nor "
                                         "one value of a column, such as 'town = Ash'"):
        sweep(_rents(), designs=["did"], groups=["rent"], at=[("year", 2003, None)])


def test_a_design_named_with_an_outcome_is_tested_even_if_it_only_counts_rows():
    ask = dict(at=[("score", 60, "a line")], targets=["income"], search=False, replicas=99,
               fdr=1.0)
    both = sweep(_people(), designs=["rd", "density"], **ask)
    assert set(both.tests["design"]) == {"rd", "density"} and not both.remarks
    alone = sweep(_people(), **ask)
    assert set(alone.tests["design"]) == {"rd", "within"}
    # whether it jumps for a part of the rows only was looked up, but nobody asked for that
    assert [f.test.design for f in alone.findings] == ["rd"] * len(alone.findings)


# ---------------------------------------------------------------------------------------
# where a comparison comes from
# ---------------------------------------------------------------------------------------


def _drawn(table, f, which="lead"):
    """A figure of a finding, still open."""
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep import figures

    kept = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(figures, "store", lambda fig, *a: kept.append(fig))
        mp.setattr(plt, "close", lambda *a: None)
        getattr(figures, f"{which}_figure")(table, f, "unused")
    return kept[0] if kept else None


def _texts(fig):
    """All words on a figure, one string per text."""
    from matplotlib.text import Text

    fig.canvas.draw()
    return [" ".join(t.get_text().split()) for t in fig.findobj(Text) if t.get_text().strip()]


def _prompts(n=40, seed=2):
    """Every model answers a test with and without examples in the prompt."""
    rng = np.random.default_rng(seed)
    level = np.repeat(rng.normal(60, 8, n), 2)
    shown = np.tile([0, 1], n)
    return pd.DataFrame({"model": np.repeat([f"M{i:02d}" for i in range(n)], 2),
                         "with_examples": shown,
                         "score": level + 4 * shown + rng.normal(0, 2, 2 * n)})


def test_the_two_settings_of_a_yes_no_column_are_called_no_and_yes():
    r = sweep(_prompts(), assigned=["with_examples within model"], designs=["trial"])
    f = r.findings[0]
    assert re.match(r"Each model is compared with itself: the average of score is [\d.]+ for "
                    r"with_examples = yes instead of [\d.]+ for with_examples = no \(", f.sentence)
    said = [f.headline, f.sentence, f.assumption, *(c.detail for c in f.checks),
            *_texts(_drawn(r.table, f))]
    assert not [s for s in said if "without with_" in s or "with with_" in s]
    assert {"with_examples = no", "with_examples = yes"} <= set(said)
    g = sweep(_lottery(9.0), assigned=["treat"], designs=["trial"]).findings[0]
    assert re.match(r"The average of pay is [\d.]+ for treat = yes instead of [\d.]+ for treat = "
                    r"no \(.*\): \d+ rows against \d+\.", g.sentence)
    levels = _lottery(9.0).assign(dose=lambda d: np.where(d.treat == 1, "high", "low"))
    h = sweep(levels.drop(columns="treat"), assigned=["dose"], designs=["trial"]).findings[0]
    assert re.match(r"The average of pay is [\d.]+ for dose = high instead of [\d.]+ for dose = "
                    r"low \(", h.sentence)


@pytest.mark.parametrize("df, assigned", [(_prompts(), "with_examples within model"),
                                          (_lottery(9.0), "treat")])
def test_who_said_that_something_was_assigned_is_named(df, assigned):
    """Nobody drew lots just because a column was named with --assigned, and no reader said so."""
    r = sweep(df, assigned=[assigned], designs=["trial"])
    f, column = r.findings[0], assigned.split()[0]
    assert f"{column} was named as assigned by the caller (--assigned)" in f.assumption
    assert "no table can show" in f.assumption.lower() and "reader" not in f.assumption
    assert not [s for s in _texts(_drawn(r.table, f)) if "xperiment" in s]


def _settings(n=30, seed=1):
    """Models answer questions of five kinds with little and with much time to think."""
    rng = np.random.default_rng(seed)
    rows = [(f"M{i:02d} | {kind}", after, kind,
             base + 6 * after + 9 * after * (kind == "physics") + rng.normal(0, 3))
            for i in range(n) for kind in ("facts", "physics", "history", "law", "art")
            for base in [rng.normal(50, 6)] for after in (0, 1)]
    return pd.DataFrame(rows, columns=["unit", "after", "kind", "right"])


def test_what_may_be_two_settings_is_not_called_two_periods():
    """Every unit was seen under both, so "after" says which comes second, not how long after."""
    ask = dict(designs=["waves"], targets=["right"], groups=["kind = physics"], fdr=1.0)
    r = sweep(_settings(), **ask)
    f = r.findings[0]
    assert f.headline == ("A jump in right for kind = physics afterwards (after = yes), compared "
                          "with the others")
    assert f.sentence.startswith("Afterwards (after = yes), the average of right for kind = ")
    said = [f.headline, f.sentence, f.assumption, *(c.detail for c in f.checks),
            *_texts(_drawn(r.table, f)), *_texts(_drawn(r.table, f, "support"))]
    assert not [s for s in said if re.search("period|before|later", s)], said
    assert {"after = no", "after = yes", "Change between the two settings"} <= set(said)
    none = sweep(_settings().assign(right=lambda d: d.right - 9 * d.after * (d.kind == "physics")),
                 **ask).findings[0]
    assert none.headline == ("No clear jump in right for kind = physics afterwards (after = yes), "
                             "compared with the others")


@pytest.mark.parametrize("name", ["after", "post", "later", "After", "POST", "is_after"])
def test_a_column_that_is_only_called_after_is_a_period(name):
    """The textbook table: workers asked before a law and others after it, and no date."""
    rng = np.random.default_rng(1)
    rich, late = rng.integers(0, 2, 800), rng.integers(0, 2, 800)
    weeks = 10 + rich + late + 2.5 * rich * late + rng.normal(0, 3, 800)
    df = pd.DataFrame({name: late, "high_earner": rich, "weeks": weeks.round(1),
                       "age": rng.integers(20, 60, 800)})
    r = sweep(df, designs=["waves"], targets=["weeks"], replicas=49)
    f = r.findings[0]
    assert f.headline == "A jump in weeks for high_earner afterwards, compared with the others"
    assert f.sentence.startswith("Afterwards, the average of weeks for high_earner is ")
    assert "which two periods cannot show" in f.assumption
    assert {"before", "after", "Change from before to after"} <= set(_texts(_drawn(r.table, f)))


def test_a_setting_that_no_name_calls_later_is_no_period():
    df = _settings().rename(columns={"after": "examples"})
    f = sweep(df, designs=["waves"], targets=["right"], groups=["kind = physics"], fdr=1.0).findings
    assert not [q for q in f if "afterwards" in q.headline or "two periods" in q.assumption]


@pytest.mark.parametrize("name, values, when", [
    ("year", (1978, 1981), "in 1981"), ("wave", (1, 2), "in wave 2"),
    ("pre_post", (0, 1), "afterwards"), ("post_reform", (0, 1), "afterwards"),
    ("follow_up", (0, 1), "afterwards"),
    ("time", ("before the law", "after the law"), "afterwards")])
def test_what_is_a_time_is_still_called_one(name, values, when):
    df = _settings().rename(columns={"after": name})
    df[name] = np.where(df[name] == 1, values[1], values[0])
    r = sweep(df, designs=["waves"], targets=["right"], groups=["kind = physics"], fdr=1.0)
    f = r.findings[0]
    assert f.headline == f"A jump in right for kind = physics {when}, compared with the others"
    assert "two periods" in f.assumption
    assert {"before", "after", "Change from before to after"} <= set(_texts(_drawn(r.table, f)))


def test_after_is_a_time_where_the_table_has_dates():
    df = _settings().assign(physics=lambda d: (d.kind == "physics") * 1)
    df["after_physics"] = df.after * df.physics
    day = np.random.default_rng(0).integers(0, 300, len(df)) + 400 * df.after
    df["day"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(day, "D")
    ask = dict(designs=["waves"], targets=["right"], groups=["physics"], fdr=1.0)
    f = sweep(df.drop(columns="kind"), **ask).findings[0]
    assert f.headline == "A jump in right for physics afterwards, compared with the others"
    assert "two periods" in f.assumption


# ---------------------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------------------

LAW = "2017-06-19"  # day 900 of the launches


def _launches(effect=0.0, seed=1, n=600, hole=0, only=None):
    """Phones by the day of their launch. ``effect`` is for maker A after a law. Nothing is
    launched for ``hole`` days after it, or nothing by ``only``."""
    rng = np.random.default_rng(seed)
    day, maker = np.sort(rng.integers(0, 1800, n)), rng.choice(list("ABCD"), n)
    weight = rng.normal(150, 10, n) + effect * ((day >= 900) & (maker == "A"))
    quiet = (day >= 900) & (day < 900 + hole) & ((maker == only) | (only is None))
    return pd.DataFrame({"launched": pd.Timestamp("2015-01-01") + pd.to_timedelta(day, "D"),
                         "maker": maker, "weight": weight})[~quiet].reset_index(drop=True)


def _on_the_day(df, design, at=("launched", LAW, "a law"), **options):
    r = sweep(df, designs=design and [design], at=[at], search=False, fdr=1.0, replicas=99,
              **options)
    return r, r.findings[0]


@pytest.mark.parametrize("design, options, headline", [
    ("its", dict(targets=["weight"]), f"No clear jump in weight on {LAW}"),
    ("did", dict(targets=["weight"], groups=["maker = A"]),
     f"No clear jump in weight for maker = A on {LAW}, compared with the others"),
    ("arrivals", {}, f"No clear jump in the number of rows on {LAW}")])
def test_a_named_day_is_printed_as_it_was_named(design, options, headline):
    r, f = _on_the_day(_launches(), design, **options)
    assert f.headline.replace("bend in the trend of", "jump in").replace("bend", "jump") == headline
    assert "the first row" not in f.sentence.lower() and "begins" not in f.sentence
    fig = _drawn(r.table, f)
    assert LAW in _texts(fig)
    line = next(ln for ln in fig.axes[0].lines if ln.get_transform() != fig.axes[0].transData)
    assert decimal_year_to_date(line.get_xdata()[0]) == pd.Timestamp(LAW)


def test_a_first_row_long_after_the_named_day_is_mentioned():
    _, f = _on_the_day(_launches(hole=100), "its", targets=["weight"])
    assert f"on {LAW}" in f.headline
    assert f" The first row since {LAW} is from Sep 2017." in f.sentence
    quarter = _launches(hole=250, only="A")
    quarter["launched"] = quarter.launched.dt.to_period("Q").dt.start_time
    _, f = _on_the_day(quarter, "did", targets=["weight"], groups=["maker = A"])
    assert f"on {LAW}" in f.headline
    assert f" The first row with maker = A since {LAW} is from Jan 2018." in f.sentence, f.sentence
    _, f = _on_the_day(_births().query("not 1990 <= year < 1993"), "its", ("year", 1990, "a law"),
                       targets=["births"])
    assert "in 1990" in f.headline and " The first row since 1990 is from 1993." in f.sentence
    _, f = _on_the_day(_births(), "its", ("year", 1990, "a law"), targets=["births"])
    assert "in 1990" in f.headline and "first row" not in f.sentence


def test_a_day_is_named_where_the_data_know_it():
    """Two jumps were both told for "Jul 2026", and that the rest of July did not count."""
    day = pd.date_range("2026-03-18", periods=240)
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"date": day, "jobs": 20 + rng.normal(0, 0.6, 240)})
    df.loc[df.date >= "2026-07-03", "jobs"] += 6
    df.loc[df.date >= "2026-07-29", "jobs"] += 6
    one, two = sorted((f for f in sweep(df, rng=rng, replicas=99).findings if f.grade != "weak"),
                      key=lambda f: f.test.cutoff)
    assert one.headline == "A jump in jobs on 2026-07-03"
    assert two.headline == "A jump in jobs on 2026-07-29"
    assert (
        " The rows after 2026-07-2" in one.sentence and " The rows before 2026-07-0" in two.sentence
    )


@pytest.mark.parametrize("left, right, words", [
    (3.6, -0.02, "stops rising"), (-2, 0.1, "stops falling"), (0.1, 5, "starts to rise"),
    (-0.1, -5, "starts to fall"), (1, 3, "starts to rise "
                                         "faster"), (3, 1, "starts to rise more slowly"),
    (-1, -3, "starts to fall faster"), (-3, -1, "starts to fall more slowly"),
    (2, -1, "turns from a rise into a fall"), (-2, 1, "turns from a fall into a rise")])
def test_what_a_number_of_rows_does_from_a_bend_on(left, right, words):
    """"Starts to fall faster" was said of a number that had risen and then stayed the same."""
    from natex.sweep.findings import _turn

    assert _turn(left, right) == words


def test_months_and_quarters_are_told_as_months():
    def series(freq, at):
        month = pd.date_range("2012-01-01", periods=48, freq=freq)
        df = pd.DataFrame({"month": month, "sold": np.random.default_rng(3).normal(50, 4, 48)})
        return _on_the_day(df, "its", ("month", at, "a law"), targets=["sold"])[1]

    assert series("MS", "2014-07-01").headline.endswith("in Jul 2014")
    f = series("QS", "2018-11-30")  # the quarter that contains this day counts as before it
    assert f.headline.endswith("on 2018-11-30")
    assert " The first row since 2018-11-30 is from Jan 2019." in f.sentence


def test_the_day_is_kept_when_one_group_turns_out_to_have_moved():
    r = sweep(_launches(effect=40.0), at=[("launched", LAW, "a law")], search=False, replicas=99)
    f = next(f for f in r.findings if f.test.target == "weight")
    assert f.headline == f"A jump in weight for maker = A on {LAW}, but not for the others"
    assert "That is the point named in advance: a law." in f.sentence


def _quarters(first=4, last=5, freq="QS", start="2022-01-01", effect=8.0):
    """Shops per town and period; some towns have a holiday from the taxes for a few of them."""
    df = _shops(effect=effect, units=16, with_it=6, start=first, stop=last + 1)
    when = pd.date_range(start, periods=12, freq=freq)
    return df.assign(quarter=when[df.year - 2000], holiday=df.law).drop(columns=["year", "law"])


@pytest.mark.parametrize("freq, first, last, span", [
    ("QS", 4, 5, "from Jan 2023 to Jun 2023"), ("QS", 5, 5, "from Apr 2023 to Jun 2023"),
    ("MS", 4, 5, "from May 2022 to Jun 2022"), ("MS", 4, 4, "in May 2022")])
def test_a_rule_holds_until_its_last_period_is_over(freq, first, last, span):
    f = sweep(_quarters(first, last, freq), designs=["policy"], targets=["shops"],
              groups=["holiday"], fdr=1.0, replicas=99).findings[0]
    assert f"is in force in 6 of 16 units (town) {span}." in f.sentence, f.sentence
    years = sweep(_shops(effect=8.0, start=6, stop=8), designs=["policy"], targets=["shops"],
                  groups=["law"], fdr=1.0, replicas=99).findings[0]
    assert "from 2006 to 2007." in years.sentence


@pytest.mark.parametrize("start, months", [(2022.0, 34), (2022.2, 30), (2021.9, 24), (2022.4, 14),
                                           (2022.0, 11), (2022.7, 8), (2022.1, 6), (2022.6, 4)])
def test_dates_on_an_axis_are_the_first_of_a_month_and_quarters_are_among_them(start, months):
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep.figures import format_axis

    when = Variable("quarter", "quarter", "time", np.array([start, start + months / 12]), "date")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_xlim(start, start + months / 12)
    format_axis(ax.xaxis, when, "quarter")
    fig.canvas.draw()
    days = [decimal_year_to_date(x) for x in ax.get_xticks()]
    plt.close(fig)
    assert 3 <= len(days) <= 8 and {d.day for d in days} == {1}
    steps = {(b.year - a.year) * 12 + b.month - a.month for a, b in zip(days, days[1:])}
    assert len(steps) == 1 and steps <= {1, 3, 6, 12}
    if steps != {1}:
        assert {d.month for d in days} <= {1, 4, 7, 10}
    assert [t.get_text() for t in ax.get_xticklabels()] == [f"{d:%b %Y}" for d in days]


def test_a_few_weeks_on_an_axis_are_told_by_day():
    plt = pytest.importorskip("matplotlib.pyplot", reason="needs natex-discovery[plot]")
    from natex.sweep.figures import format_axis

    when = Variable("day", "day", "time", np.array([2022.1, 2022.2]), "date")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_xlim(2022.1, 2022.2)
    format_axis(ax.xaxis, when, "day")
    fig.canvas.draw()
    said = [t.get_text() for t in ax.get_xticklabels()]
    plt.close(fig)
    assert 3 <= len(said) <= 7 and len(set(said)) == len(said)
    assert all(re.fullmatch(r"\d{1,2} \w{3} 2022", s) for s in said), said


def test_a_named_number_is_printed_and_drawn_as_it_was_named():
    """The rows are whole points, so 59.5 and 60 split them alike; 59.5 is what was asked for."""
    r = sweep(_people(9.0).round({"score": 0}), designs=["rd"], targets=["income"], search=False,
              at=[("score", 59.5, "a pass mark")], replicas=99)
    f = r.findings[0]
    assert f.headline == "A jump in income at score = 59.5"
    fig = _drawn(r.table, f)
    line = next(ln for ln in fig.axes[0].lines if ln.get_transform() != fig.axes[0].transData)
    assert "59.5" in _texts(fig) and line.get_xdata()[0] == 59.5


# ---------------------------------------------------------------------------------------
# the panels beside the main picture
# ---------------------------------------------------------------------------------------


def _panels(fig):
    """What the panels of a figure are called."""
    return [" ".join(ax.get_title(loc="left").split()) for ax in fig.axes]


def _level_line(ax):
    """Where the line of "this one" runs."""
    return next(line.get_ydata()[0] for line in ax.lines if line.get_xdata()[-1] == 1 and
                np.ptp(line.get_ydata()) == 0 and line.get_linewidth() == 2)


def _late_rise(per_year=140.0, seed=1, log=False):
    """Newcomers per month: the same number for ten years, then more every month."""
    rng = np.random.default_rng(seed)
    month = pd.date_range("2006-01-01", periods=132, freq="MS")
    more = np.clip(np.arange(132) - 113, 0, None) * per_year / 12
    many = 125 + more + rng.normal(0, 12, 132)
    return pd.DataFrame({"month": month, "newcomers": np.log10(many) if log else many})


def test_a_panel_with_nothing_to_show_is_left_out():
    """A policy has no window of rows whose width could be another one."""
    r = _ask("policy", effect=5.0)
    (title,) = _panels(_drawn(r.table, r.findings[0], "support"))
    assert re.fullmatch(r"Same estimate for [0-9,]+ random assignments of the policy", title)
    r = _ask("its", effect=20.0)
    f = r.findings[0]
    assert _panels(_drawn(r.table, f, "support")) == [
        "Same estimate at 27 other dates", "Same estimate with other window widths"]
    alone = replace(f, evidence=f.evidence | {"placebo": np.zeros(0)})
    assert _panels(_drawn(r.table, alone, "support")) == ["Same estimate with other window widths"]
    neither = replace(f, evidence=f.evidence | {"placebo": np.zeros(0), "widths": {}})
    assert _drawn(r.table, neither, "support") is None


@pytest.mark.parametrize("name, title", [
    ("did", "Same estimate for 4 other groups, same date"),
    ("trial", "Same estimate in 4,990 other draws of the lot"),
    ("rd", "Same estimate at 40 other cutoffs"),
    ("arrivals", "Same estimate at 23 other dates, as a factor")])
def test_what_an_effect_is_compared_with_is_named_in_one_phrase(name, title):
    r = _ask(name, effect=QUESTIONS[name][3])
    assert _panels(_drawn(r.table, r.findings[0], "support"))[0] == title


def test_a_lottery_without_an_effect_shows_what_it_leaves_open():
    """The lot is not drawn again when nothing is to be explained. The panel then said that
    there is nothing to compare with."""
    r = _ask("trial")
    f = r.findings[0]
    fig = _drawn(r.table, f)
    assert f.evidence["placebo"].size == 0 and _drawn(r.table, f, "support") is None
    assert _panels(fig)[1] == "Difference and its 95% interval"
    assert "nothing to compare with" not in _texts(fig)
    side, (low, high) = fig.axes[1], f.effect.ci
    assert side.get_ylim()[0] < low < 0 < high < side.get_ylim()[1]
    assert any(np.array_equal(line.get_ydata(), [low, high]) for line in side.lines)


def test_a_bend_that_was_measured_in_two_ways_has_both_sizes_in_the_panel():
    """The size in the text comes from a curve through the whole series. At other dates two
    straight lines have to do, so the one at the named date is measured again like them."""
    df = _late_rise()
    r = sweep(df, designs=["its"], targets=["newcomers"], search=False, fdr=1.0, replicas=99,
              at=[("month", "2015-06-01", "a tool")])
    f = r.findings[0]
    own, told = f.evidence["placebo_own"], f.effect.estimate
    assert f.test.kind == "kink" and f.test.clear and abs(own / told - 1) > 0.05
    fig = _drawn(r.table, f)
    assert _level_line(fig.axes[1]) == pytest.approx(own)
    assert fig.axes[1].get_ylabel() == "change of slope per year"
    said = (f"All are measured with two straight lines close by. This one is then +{own:.0f} and "
            f"not +{told:.0f} per year.")
    assert said in _texts(fig), _texts(fig)
    more = _drawn(r.table, f, "support")
    assert said in _texts(more)
    assert _panels(more) == [
        f"Same estimate at {f.evidence['placebo'].size} other dates: change of slope per year",
        "Two straight lines in other windows"]
    assert [t.get_text() for t in more.axes[1].get_yticklabels()] == [
        "50%", "75%", "in the text", "150%", "200%"]


def test_a_jump_that_was_measured_in_a_narrower_window_says_so():
    r = _ask("its")
    f = r.findings[0]
    own, told = f.evidence["placebo_own"], f.effect.estimate
    assert (f"All are measured closer to the point. This one is then {own:.1f} higher and not "
            f"{told:.1f} higher.") in " ".join(_texts(_drawn(r.table, f, "support")))
    same = replace(f, evidence=f.evidence | {"placebo_own": told})
    assert not any("All are" in t for t in _texts(_drawn(r.table, same, "support")))


@pytest.mark.parametrize("effect", [0.2, 0.02])
def test_a_share_that_was_measured_again_differs_in_points(effect):
    """The note under the picture said "0.17 higher", next to an axis in points and a sentence in
    percentage points."""
    rng = np.random.default_rng(3)
    score = rng.uniform(0, 100, 4000)
    passed = (rng.random(4000) < 0.3 + effect * (score >= 60)).astype(int)
    r = sweep(pd.DataFrame({"score": score, "passed": passed}), designs=["rd"], search=False,
              targets=["passed"], fdr=1.0, replicas=99, at=[("score", 60, "a rule")])
    f, v = r.findings[0], r.table["passed"]
    told = re.search(r"[\d.]+ percentage points? (higher|lower)", f.sentence)[0]
    digits, own = len(told.split()[0].partition(".")[2]), f.effect.estimate - 0.05
    there = f"{100 * abs(own):.{digits}f} percentage points {'higher' if own > 0 else 'lower'}"
    assert measured_again(replace(f, evidence=f.evidence | {"placebo_own": own}), v) == (
        f"All are measured closer to the point. This one is then {there} and not {told}.")
    assert measured_again(
        replace(f, evidence=f.evidence | {"placebo_own": f.effect.estimate}), v) == ""


def test_numbers_of_rows_are_compared_in_the_units_of_the_sentence():
    """They are compared on the scale of their square roots, where 8.07 is no number of rows."""
    r = _ask("arrivals", effect=0.8)
    f = r.findings[0]
    size, low, high = map(float, re.search(
        r"\(([\d.]+) times as many; 95% interval ([\d.]+)x to ([\d.]+)x\)", f.sentence).groups())
    fig = _drawn(r.table, f, "support")
    again = re.search(r"This one is then ([\d.]+) times as many and not ([\d.]+) times as many",
                      " ".join(_texts(fig)))
    assert again and float(again[2]) == size and 0.5 * size < float(again[1]) < 2 * size
    side = fig.axes[1]
    ends = next(line.get_xdata() for line in side.lines if line.get_linestyle() == "-"
                and np.ptp(line.get_xdata()) > 0)
    assert 10 ** np.asarray(ends) == pytest.approx([low, high], rel=0.02)
    here = next(line.get_xdata()[0] for line in side.lines if line.get_marker() == "o"
                and line.get_ydata()[0] == 2)
    assert 10**here == pytest.approx(size, rel=0.02)
    assert any(t.get_text() == "×10" for t in side.get_xticklabels())


def test_slopes_are_compared_in_the_steps_of_the_sentence():
    """Per 10 points of a score, per year for a count, and as a factor for logarithms."""
    score = _people().assign(income=lambda d: 20 + 0.1 * d.score + 0.5 * np.clip(
        d.score - 60, 0, None) + np.random.default_rng(3).normal(0, 2, len(d)))
    logs = _late_rise(per_year=900.0, log=True).rename(columns={"newcomers": "log10_newcomers"})
    for df, job, unit in (
            (score, Job("rd", "score", ("income",), at=60.0),
             "change of slope per 10 units of score"),
            (logs, Job("its", "month", ("log10_newcomers",), at=2015.415),
             "change of slope per year, as a factor")):
        table = build_table(df)
        bend = next(t for t in run_job(table, job, np.random.default_rng(0), replicas=99)
                    if t.kind == "kink")
        f = examine(table, bend, np.random.default_rng(0))
        side = _drawn(table, f).axes[1]
        assert side.get_ylabel() == unit
        times = 10 if "score" in unit else 1
        assert _level_line(side) == pytest.approx(times * f.evidence["placebo_own"])


@pytest.mark.parametrize("design, make, how, place, better", [
    ("its", _late_rise, dict(targets=["newcomers"]), ("month", "2014-10-01"), "a bend in Jun 2015"),
    ("rd", lambda: _people().assign(income=lambda d: d.income + 12 * (d.score >= 60)),
     dict(targets=["income"]), ("score", 58), "a jump at score = 60"),
    ("did", lambda: _launches(effect=15, n=1500), dict(targets=["weight"], groups=["maker = A"]),
     ("launched", "2017-04-15"), "a jump around 2017-06-19"),
    ("arrivals", lambda: _entries(effect=0.8), {}, ("registered", "2012-02-01"),
     "a jump in May 2012")])
def test_a_named_place_is_not_confirmed_when_another_one_fits_clearly_better(
        design, make, how, place, better):
    """A test at a place near a break feels it as well, even with the wrong sign: income drops
    at 58 because it jumps at 60."""
    f = sweep(make(), designs=[design], search=False, fdr=1.0, replicas=99,
              at=[(*place, "a law")], **how).findings[0]
    assert f.test.clear and f.headline.endswith(f"; {better} fits better"), f.headline
    assert f.sentence.endswith(f" That is the point named in advance (a law), but {better} "
                               "describes the same data clearly better."), f.sentence


@pytest.mark.parametrize("name", ["rd", "its", "did", "arrivals"])
def test_a_named_place_is_confirmed_where_the_break_is(name):
    f = _ask(name, effect=QUESTIONS[name][3]).findings[0]
    assert "fits better" not in f.headline and " That is the point named in advance: " in f.sentence


def test_a_named_date_that_fits_no_better_than_others_is_told_with_their_range():
    """A slow rise shows that a trend bends, but not in which month."""
    f = sweep(_late_rise(per_year=45.0), designs=["its"], targets=["newcomers"], search=False,
              fdr=1.0, replicas=99, at=[("month", "2015-06-01", "a tool")]).findings[0]
    assert f.test.kind == "kink" and f.test.clear and "fits better" not in f.headline
    found = re.search(r"That is the point named in advance: a tool\. A bend anywhere from "
                      r"(\w{3} \d{4}) to (\w{3} \d{4}) fits the data about as well\.$", f.sentence)
    assert found, f.sentence
    first, last = pd.to_datetime(list(found.groups()), format="%b %Y")
    assert first < pd.Timestamp("2015-06-01") <= last and last - first > pd.Timedelta("80D")


def _towns(jump=0.0, n=80):
    """Three columns per month. Only the first one jumps in month 40. The last one jumps by so
    little that nobody can be sure."""
    rng, after = np.random.default_rng(5), np.arange(n) >= 40
    return pd.DataFrame({
        "month": pd.date_range("2015-01-01", periods=n, freq="MS"),
        "visits": 30 + rng.normal(0, 1, n) + jump * after,
        "rent": 9 + rng.normal(0, 1, n), "queue": 20 + rng.normal(0, 1, n) + 0.6 * after})


def test_an_answer_of_no_is_told_to_whoever_named_the_place():
    """Silence could also mean that natex has not looked."""
    at = [("month", "2018-05-01", "strike")]
    r = sweep(_towns(), at=at, rng=np.random.default_rng(0))
    (line,) = [n for n in r.remarks if n.startswith("nothing clear")]
    assert re.fullmatch(
        r"nothing clear at month = May 2018 \(strike\): queue \(p = 0\.\d+\); a curve "
        "without a break describes visits, rent as well",
        line,
    ), line
    one = sweep(_towns(), at=at, targets=["rent"], rng=np.random.default_rng(0))
    assert one.remarks == ["nothing clear for rent at month = May 2018 (strike): a curve without a "
                           "break describes it as well"]
    one = sweep(_towns(), at=at, targets=["queue"], rng=np.random.default_rng(0))
    (line,) = one.remarks
    assert re.fullmatch(r"nothing clear for queue at month = .*: p = 0\.\d+", line), line
    # the report lists every answer of no by itself when it is asked for them
    every = sweep(_towns(), at=at, fdr=1, rng=np.random.default_rng(0))
    assert not any("nothing clear" in n for n in every.notes) and any(
        not f.test.clear for f in every.findings)


def test_a_place_about_which_something_is_told_is_not_called_quiet():
    at = [("month", "2018-05-01", "strike")]
    r = sweep(_towns(jump=5.0), at=at, rng=np.random.default_rng(0))
    assert any(f.test.label == "strike" and f.test.clear for f in r.findings)
    assert not any("nothing clear" in n for n in r.notes), r.notes
    # who names a column wants an answer for this one
    two = sweep(_towns(jump=5.0), at=at, targets=["visits", "rent"], rng=np.random.default_rng(0))
    (line,) = [n for n in two.remarks if n.startswith("nothing clear")]
    assert "for rent at month = " in line and "visits" not in line, line
