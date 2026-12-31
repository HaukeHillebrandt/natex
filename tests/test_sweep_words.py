"""What a finding says: its headline, its sentences, the page and the result files.

Every table here is made up and every question is named in advance, so the right answer is known.
With ``fdr=1`` a sweep lists all of its answers, also those that say no.
"""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import Variable, build_table
from natex.sweep.designs import ROWS, Job, Test, run_job
from natex.sweep.findings import NONE, Effect, _told, examine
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
    town, year = rng.choice(["Ash", "Birch", "Cedar", "Dell", "Elm"], n), rng.integers(1990, 2015, n)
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
                 "No clear jump in the number of rows in May 2012", 0.8),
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
    t = Test("rd", "x", "y", "jump", None, None, 0.0, (0.0, 0.0), (0.0, 0.0), 1.0, 0.03, 0.03, 0.0,
             1, 100, 50, 50, None, None)
    assert t.clear  # one question that nobody has corrected for others
    assert not Test(**{**vars(t), "q_value": 0.12}).clear
    assert Test(**{**vars(t), "q_value": 0.12, "level": 0.2}).clear
    assert not Test(**{**vars(t), "p_value": float("nan")}).clear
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
    assert " higher and rule out more. For comparison: half" in f.sentence
    # ten people are too few to rule out anything
    few = sweep(_lottery(n=10, seed=3), designs=["trial"], assigned=["treat"], targets=["pay"],
                fdr=1.0).findings[0]
    assert "rule out" not in few.sentence and "That is a lot: half of all values lie" in few.sentence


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
        assert ("less than 0" in told.left) == (left < -0.005) and (
            "more than" in told.right) == (right > 1.005)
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
    assert re.search(r"is \d+% instead of the value of less than 0% that the change among the "
                     r"others implies \(at most \d+ percentage points higher\)", f.sentence)
    assert "A share cannot be less than 0%" in f.sentence and "to +" not in f.sentence
    no = examine(build_table(df), replace(f.test, p_value=0.4, q_value=float("nan")),
                 np.random.default_rng(0))
    assert "and the change among the others implies less than 0%" in no.sentence
    assert "A share cannot be less than 0%" in no.sentence


def test_no_size_where_both_lines_leave_the_scale():
    yes = _told(OPEN, Effect(-0.05, 0.02, (-0.09, -0.01), -0.01, -0.06))
    assert (yes.left, yes.right, yes.size) == ("less than 0%", "less than 0%", "")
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
    assert (told.left == "less than 0%") == share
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
