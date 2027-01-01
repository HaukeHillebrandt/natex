"""`natex debias`: where it takes its places from, what it tests there, and what it says."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.words import format_number

SCAN = ["--m-prime", "25"]  # the scan of the paper with a fixed number of candidates, untested


def debias(df, folder, *more, treatment="T"):
    """(what was printed, on one line; what the file holds)"""
    df.to_csv(folder / "table.csv", index=False)
    done = CliRunner().invoke(app, ["debias", str(folder / "table.csv"), "--treatment", treatment,
                                    "--outcome", "y", "--out", str(folder), *more])
    assert done.exit_code == 0, done.output
    found = json.loads((folder / "dee_result.json").read_text())
    assert all(isinstance(line, str) and line for line in found["said"])  # no gaps in between
    return " ".join(done.output.split()), found


def smooth_rise(n=3000):
    """The share treated climbs from 5% to 95% within a third of a standard deviation, smoothly."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, 2))
    T = (rng.random(n) < 1 / (1 + np.exp(-x[:, 0] / 0.06))).astype(int)
    return pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "T": T,
                         "y": T + x[:, 0] + rng.normal(size=n)})


def rule(n=3000, trait=0.0, moved=0.0, seed=2):
    """T is likelier from x0 = 0 on; whoever breaks the rule has more of an unseen ``u``. Effect 1.
    ``trait``: a recorded trait that jumps there, too. ``moved``: share of the rows just below 0
    that got themselves above it."""
    rng = np.random.default_rng(seed)
    x, u = rng.uniform(-1, 1, (n, 2)), rng.normal(size=n)
    s = x[:, 0].copy()
    m = (s < 0) & (s > -0.1) & (rng.random(n) < moved)
    s[m] = -s[m]
    T = (np.where(s >= 0, 1.2, -1.2) + u > 0).astype(int)
    c = trait * (s >= 0) + rng.normal(size=n)
    return pd.DataFrame({"x0": s, "x1": x[:, 1], "trait": c, "T": T,
                         "y": T + 1.5 * u + c + 2 * m + rng.normal(size=n)})


def test_the_places_come_from_the_calibrated_search(tmp_path):
    said, found = debias(rule(), tmp_path)
    assert "Cutoffs of T: x0 = 0." in said
    a = found["average"]
    assert a["plain"] > 2.5 and a["ci_low"] < 1 < a["ci_high"]
    assert (f"plain comparison {format_number(a['plain'])}, corrected {format_number(a['effect'])} "
            f"(95% interval {format_number(a['ci_low'])} to") in said
    assert found["params"]["places"] == "search" and found["params"]["cutoffs"] == ["x0 = 0"]
    grid = found["grid"]  # without --grid the effect is predicted at rows of the table
    assert grid["columns"][0] == "x0" and np.shape(grid["query"]) == (500, 2)
    assert np.isfinite([grid["mixture"]["mean"], grid["cate_raw"]]).all()
    # every place is listed, in the file and on the screen
    used = [e for e in found["experiments"] if e["used"]]
    assert len(used) >= 3 and all(e["first_stage_t"] ** 2 >= 10 for e in used)
    assert all(e["place"] in said for e in used)
    assert found["p_same_effect"] > 0.01


@pytest.mark.parametrize("options", [[], ["--m-prime", "5"]])
def test_it_is_said_which_number_counts_as_yes(options, tmp_path):
    """Surveys write 1 for yes and 2 for no. The effect "of the grant" was then −1, that of having
    none, without a word."""
    df = rule(1200).rename(columns={"T": "grant"})
    plain, _ = debias(df, tmp_path, *options, treatment="grant")
    said, found = debias(df.assign(grant=2 - df["grant"]), tmp_path, *options, treatment="grant")
    assert "In grant the value 2 counts as yes and 1 as no." in said
    assert found["said"][0].startswith("In grant the value 2") and "counts as" not in plain
    if not options:
        assert found["average"]["ci_high"] < 0


def test_where_nobody_below_the_cutoff_is_treated_there_is_no_error_below(tmp_path):
    """There is no plain comparison below, but it was said to be wrong by 1.1 there. Above, it is,
    and only rows above have a counterpart."""
    df = rule()
    got = df["T"] * (df["x0"] >= 0)
    df = df.assign(T=got, y=df["y"] - df["T"] + got)
    _, found = debias(df, tmp_path)
    (cutoff,), a = found["cutoffs"], found["average"]
    assert cutoff["plain_error_just_below"] is None and cutoff["p_same_error"] is None
    assert cutoff["plain_error_just_above"] > 1
    assert a["ci_low"] < 1 < a["ci_high"] < a["plain"]


@pytest.mark.parametrize("options", [[], ["--forcing", "x0,x1"]])
def test_a_steep_smooth_rise_is_no_place(options, tmp_path):
    """Before: "7 places with a clear jump" and an average effect with an interval, no warning.
    Three clear places were counted in 61 of 96 tables like this one, now in 3."""
    said, found = debias(smooth_rise(), tmp_path, *options)
    assert "no corrected effect: " in said and "Average effect" not in said
    assert "a steep smooth curve describes this as well as a cutoff" in said
    assert found["average"]["effect"] is None and found["experiments"] == []
    assert found["diagnostics"]["reason"] in said


def test_the_scan_of_the_paper_says_that_nothing_was_tested(tmp_path):
    said, found = debias(smooth_rise(), tmp_path, *SCAN)
    assert ("The places were not tested: a steep smooth rise looks the same as a jump. "
            "Use --q-null 99") in said
    assert found["params"]["places"] == "scan" and found["params"]["q_null"] == 0
    # nor would it help: hardly a row has a counterpart with the other treatment
    assert "settle who gets T for" in said and found["average"]["effect"] is None


def test_the_scan_of_the_paper_is_tested_unless_told_otherwise(tmp_path):
    said, found = debias(smooth_rise(800), tmp_path, "--k", "40", "--k-prime", "100")
    assert found["params"]["q_null"] == 19 and "not tested" not in said
    assert "no corrected effect: " in said and found["average"]["effect"] is None


@pytest.mark.parametrize("options", [[], ["--forcing", "x0,x1"], [*SCAN, "--forcing", "x0,x1"]])
def test_a_trait_that_jumps_too_leaves_no_answer(options, tmp_path):
    """Before: 19 of 19 places kept without a word, or with --forcing 12 dropped without a word;
    the answer was 2.54 instead of 1."""
    said, found = debias(rule(trait=1.5), tmp_path, *options)
    assert "trait jumps, too" in said and "no corrected effect: " in said
    assert ("If trait is a result of T, leave it out (--covariates names the columns to keep); if "
            "not, it may be what moves the outcome.") in said
    assert found["average"]["effect"] is None
    assert any("trait jumps there, too" in d["reason"] and d["place"]
               for d in found["diagnostics"]["places_dropped"])


def test_a_trait_that_jumps_a_little_leaves_no_answer_either(tmp_path):
    """Half a standard deviation is missed at most places. With the places that were left 13 of
    15 such tables were answered, and the answer was 1.6 instead of 1. Of 55 sound tables 2 lose
    their answer because something jumps along the whole cutoff by chance."""
    said, found = debias(rule(trait=0.5), tmp_path)
    assert "because trait jumps along the whole cutoff x0 = 0, so the same fault may only" in said
    assert "If trait is a result of T, leave it out (--covariates" in said
    assert "no corrected effect: " in said and found["average"]["effect"] is None


def test_a_column_can_be_left_out(tmp_path):
    said, found = debias(rule(trait=1.5), tmp_path, "--covariates", "x0,x1")
    assert "trait" not in said and found["average"]["effect"] is not None


def test_rows_near_one_point_of_a_line_are_not_all_along_it(tmp_path):
    """The search counts the rows near one point of a line in two columns, 800 of these 3,000.
    Before: "Along the whole cutoff their number does not jump"."""
    frame = rule()
    turned = (frame[["x0", "x1"]] @ [[1, 1], [-1, 1]]).set_axis(["x0", "x1"], axis=1)
    said, found = debias(frame.assign(**turned), tmp_path)
    assert " x1 = " in found["params"]["cutoffs"][0] and found["average"]["effect"] is not None
    assert "too few rows to notice" in said and "Along the whole cutoff" not in said
    assert "Along the whole cutoff their number does not jump." in debias(frame, tmp_path)[0]


@pytest.mark.parametrize("options", [[], SCAN])
def test_rows_that_chose_their_side_leave_no_answer(options, tmp_path):
    """Before: 18 of 18 places used, and nothing said. The places of a scan hold too few rows to
    show it, so all rows are counted along the column in which the treatment changes."""
    said, found = debias(rule(moved=0.8), tmp_path, *options)
    assert "may have chosen their side" in said
    assert "no corrected effect: " in said and found["average"]["effect"] is None


def test_the_scan_uses_clear_places_only(tmp_path):
    """Kept with the others, unclear places pulled the answer to the plain comparison: right in 4
    of 15 tables, with the clear ones alone in 12."""
    said, found = debias(rule(n=2000), tmp_path, *SCAN)
    assert len(found["experiments"]) >= 3
    assert all(e["first_stage_t"] ** 2 >= 10 for e in found["experiments"])
    assert "Each half of the rows finds places for the other, so most are listed twice." in said


def test_the_columns_of_the_map_and_what_they_assume(tmp_path):
    """All places lie at one value of x0, so nothing shows whether the effect, or the error of
    the plain comparison, depends on it."""
    said, every = debias(rule(), tmp_path)
    assert ("All places lie at x0 = 0: if the effect or the error of the plain comparison depends "
            "on x0, the average is off and its interval too narrow. Only another cutoff could show "
            "that.") in said
    second = every["grid"]["columns"][1]
    said, one = debias(rule(), tmp_path, "--map", f"{second},{second}")
    assert (f"The effect was mapped over {second} alone, assuming that neither the effect nor the "
            f"error of the plain comparison depends on x0 among rows alike in {second}. If one of "
            "them does, the average is off and its interval too narrow.") in said
    assert one["params"]["map"] == [second]
    wide, narrow = (r["average"]["ci_high"] - r["average"]["ci_low"] for r in (every, one))
    assert narrow < wide
    direct = dict(zip([q[1] for q in one["grid"]["query"]], one["grid"]["cate_direct"]["mean"],
                      strict=True))
    assert len(set(direct.values())) > 1
    done = CliRunner().invoke(app, ["debias", str(tmp_path / "table.csv"), "--treatment", "T",
                                    "--outcome", "y", "--map", "age", "--out", str(tmp_path)])
    assert done.exit_code == 2 and f"choose from x0, {second}" in " ".join(done.output.split())


def test_nothing_left_to_test_is_said(tmp_path):
    df = rule().drop(columns="trait")
    said, _ = debias(df[["x0", "T", "y"]], tmp_path)
    assert "No other column could be tested" in said
    assert "at least 3 are needed" in said  # one cutoff in one column is one place


def test_two_cutoffs_in_two_columns_are_compared(tmp_path):
    rng = np.random.default_rng(200)
    s1, s2, u = rng.normal(size=(3, 6000))
    T = (-1.0 + 2.2 * (s1 >= 1) + 1.3 * (s2 >= 0) + u > 0).astype(int)
    df = pd.DataFrame({"s1": s1, "s2": s2, "T": T,
                       "y": (1 + 0.6 * s1) * T + 0.8 * u + 0.3 * s1 + 0.7 * rng.normal(size=6000)})
    said, found = debias(df, tmp_path)
    assert {c.split(" = ")[0] for c in found["params"]["cutoffs"]} == {"s1", "s2"}
    assert "The effect is" in said and "The cutoffs agree (p = " in said
    assert "All places lie at" not in said
    assert len(found["cutoffs"]) == 2 and found["cutoffs"][0]["places"] >= 3
    # the effect at s1 = 1 alone is 1.6; the average over the rows with a counterpart is 0.91
    assert found["average"]["ci_low"] < 0.91 < found["average"]["ci_high"] < 1.4


@pytest.mark.parametrize("option", [
    ("--grid", "0"), ("--k", "1"), ("--degree", "0"), ("--m-prime", "0"), ("--q-null", "-1"),
    ("--k-prime", "0"), ("--t-side", "0"), ("--seed", "-1"), ("--weighting", "none")])
def test_an_impossible_value_is_refused(option, tmp_path):
    """Before: an error from deep inside, and --q-null -1 tested nothing without saying so."""
    rule(50).to_csv(tmp_path / "table.csv", index=False)
    done = CliRunner().invoke(app, ["debias", str(tmp_path / "table.csv"), "--treatment", "T",
                                    "--outcome", "y", "--out", str(tmp_path), *option])
    assert done.exit_code == 2 and option[0] in done.output
    assert not (tmp_path / "dee_result.json").exists()


@pytest.mark.parametrize("options", [[], SCAN])
def test_an_amount_is_not_compared_with_nothing(options, tmp_path):
    """The scan ended in "TLearner requires a binary treatment"."""
    df = rule(800)
    df["T"] *= np.random.default_rng(3).integers(1, 6, len(df))
    said, found = debias(df, tmp_path, *options)
    assert ("no corrected effect: rows with and without treatment are compared, but T is not "
            "either on or off") in said
    assert found["average"]["effect"] is None and found["experiments"] == []


def test_who_is_eligible_is_the_rule_and_no_other_cause(tmp_path):
    """Before: 8 of 8 places were left out, because "eligible jumps, too"."""
    df = rule()
    df["eligible"] = (df.x0 >= 0).astype(int)
    said, found = debias(df, tmp_path)
    assert found["average"]["ci_low"] < 1 < found["average"]["ci_high"]
    assert ("eligible only tells on which side of x0 = 0 a row lies, so nothing can be compared in "
            "it. If it is more than the rule, such as another benefit from the same point on, that "
            "may be what moves y.") in said
    assert "eligible" not in found["params"]["alike_in"] and "eligible jumps" not in said


def test_forcing_says_where_to_look_not_what_divides_the_places(tmp_path):
    """Before: "no second running variable is left along which to divide it"."""
    df = rule()
    df["x0 in feet"] = 3.28 * df.x0  # the same column once more divides nothing
    said, found = debias(df, tmp_path, "--forcing", "x0")
    assert found["params"]["cutoffs"] == ["x0 = 0"]
    assert found["grid"]["columns"] in (["x0", "x1"], ["x0", "trait"])
    assert found["average"]["ci_low"] < 1 < found["average"]["ci_high"]


def test_amounts_are_written_in_their_units(tmp_path):
    """An amount that spans powers of ten is searched by its logarithm, and the file held 4.6 for
    40,000."""
    df = rule()
    df["x0"] = 40_000 * np.exp(3 * df.x0)
    said, found = debias(df, tmp_path, "--grid", "3")
    assert "Cutoffs of T: x0 = 40,000." in said
    low, high = df.x0.min(), df.x0.max()
    asked = sorted({q[0] for q in found["grid"]["query"]})
    assert asked == pytest.approx([low, np.sqrt(low * high), high])
    assert all(5_000 < e["center_z"][0] < 320_000 for e in found["experiments"])


@pytest.mark.parametrize("options", [[], ["--m-prime", "5"]])
def test_five_rows_of_one_person_are_one(options, tmp_path):
    """The table of places said "240 rows" for a table of 4,500 and not why. The scan counted
    every row on its own and let one half of a person's rows find places for the other."""
    who = np.repeat(np.arange(600), 5)
    df = rule(600).iloc[who].assign(person=[f"p{i}" for i in who])
    df["y"] += 0.1 * np.random.default_rng(0).normal(size=len(df))
    said, found = debias(df, tmp_path, *options)
    assert ("Several rows belong together, like those of one person, so one of each was drawn at "
            "random: 600 of 3,000 rows.") in said
    assert len(found["grid"]["query"]) <= 600


def test_the_scan_does_not_compare_names_of_rows(tmp_path):
    """Before: "at 1 person jumps, too". Five rows of one person lie at one place."""
    df = rule(500)
    df = df.loc[np.repeat(np.arange(500), 5)].reset_index(drop=True)
    df.insert(0, "person", [f"p{i // 5}" for i in range(len(df))])
    df.insert(0, "code", df["T"].rank(method="first").astype(int) + 10_000)
    said, found = debias(df, tmp_path, *SCAN)
    assert found["experiments"] or found["diagnostics"]["places_dropped"]
    assert "person jumps" not in said and "code jumps" not in said
    assert not any("person" in d["reason"] or "code" in d["reason"]
                   for d in found["diagnostics"]["places_dropped"])
