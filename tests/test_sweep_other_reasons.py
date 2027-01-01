"""A check that fails and names another explanation decides: the finding is at most weak."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import Check, examine, grade_of, has_to_repeat
from natex.sweep.report import sweep_page
from natex.sweep.runner import SweepResult, sweep

FINE = [Check(k, True, "") for k in ("parallel before", "placebo dates", "window", "sorting",
                                     "held-out halves", "clear after the search")]


@pytest.mark.parametrize("name", ["others stay calm", "table kept alike", "no single group",
                                  "mix of rows", "possible levels"])
def test_a_check_that_names_another_explanation_decides(name):
    assert grade_of([*FINE, Check(name, True, "")], comparison=True) == "strong"
    assert grade_of([*FINE, Check(name, None, "")], comparison=True) == "strong"
    assert grade_of([*FINE, Check(name, False, "")], comparison=True) == "weak"


@pytest.mark.parametrize("name", ["sharp", "window", "parallel before", "same number of rows"])
def test_one_other_fault_does_not(name):
    """People act before a deadline, so a true change need not be sharp."""
    assert grade_of([*FINE, Check(name, False, "")], comparison=True) == "moderate"


@pytest.mark.parametrize("searched", [True, None])
def test_a_size_that_may_be_zero_decides(searched):
    """"27 banks fewer, and it may also be 25 more" is no answer, however sure the search is that
    something changed."""
    checks = [replace(c, passed=searched) if c.name == "clear after the search" else c
              for c in FINE]
    assert grade_of([*checks, Check("clear size", False, "")], comparison=True) == "weak"
    assert grade_of([*checks, Check("clear size", None, "")], comparison=True) != "weak"


def test_what_only_the_search_found_has_to_show_in_both_halves():
    """It was chosen among thousands because it stood out. What somebody asked about may be there
    and too small for half of the rows."""
    for passed, named, found in ((True, "strong", "strong"), (None, "strong", "strong"),
                                 (False, "moderate", "weak")):
        checks = [replace(c, passed=passed) if c.name == "held-out halves" else c for c in FINE]
        assert grade_of(checks, comparison=True) == named
        assert grade_of(has_to_repeat(checks), comparison=True) == found


@pytest.mark.parametrize("near, named, found", [
    (True, "moderate", "moderate"), (None, "moderate", "weak"), (False, "moderate", "weak")])
def test_something_has_to_tie_a_change_to_its_date(near, named, found):
    """A steep but smooth curve fits as well, and the nearest rows do not say where the levels are:
    two groups that part over the years are furthest from a smooth course somewhere."""
    checks = [*FINE, Check("sharp", False, "a steep but smooth curve describes the data as well"),
              Check("at the date itself", near, "", decisive=near is False)]
    if near is not False:
        assert grade_of(checks, comparison=True) == named
    told = has_to_repeat(checks)
    assert grade_of(told, comparison=True) == found
    sharp = next(c for c in told if c.name == "sharp")
    assert ("nothing shows that it happened at one date" in sharp.detail) is (near is None)
    at_a_value = [replace(c, name="at the cutoff itself") if c.name == "at the date itself" else c
                  for c in checks]
    if near is None:
        assert grade_of(has_to_repeat(at_a_value), comparison=True) == "moderate"


def test_a_day_that_somebody_named_need_not_show_in_both_halves():
    sales = _sales(all_rise=True)
    for at, decides in ((), True), ((("sold", "2020-01-01", "tax"),), False):
        lead = sweep(sales, at=at, rng=np.random.default_rng(0), replicas=199).findings[0]
        assert lead.test.target == "price" and abs(lead.test.cutoff - 2020) < 0.1
        assert _check(lead, "held-out halves").decisive is decides


def _sales(seed=0, n=1500, *, all_rise=False):
    """Sales of two shops of about the same size; from 2020 on one of them, or both, are dearer."""
    rng = np.random.default_rng(seed)
    when = np.sort(rng.uniform(2015, 2025, n))
    shop = rng.choice(["North", "South"], n)
    dear = (when >= 2020) & (all_rise | (shop == "South"))
    return pd.DataFrame({
        "sold": pd.to_datetime("2015-01-01") + pd.to_timedelta((when - 2015) * 365.25, "D"),
        "shop": shop, "price": (50 + 8 * dear + rng.normal(0, 5, n)).round(2)})


def _in_2020(df, target="price", group=None, design="its"):
    """The finding about one column at the start of 2020."""
    table, rng = build_table(df), np.random.default_rng(0)
    job = Job(design, "sold", (target,), group, label="named", at=2020.0, only=("jump",))
    return table, examine(table, run_job(table, job, rng, replicas=199)[0], rng)


def _check(f, name):
    return next((c for c in f.checks if c.name == name), None)


@pytest.mark.parametrize("seed", range(3))
def test_what_half_of_the_rows_did_is_not_told_as_what_all_did(seed, tmp_path):
    table, f = _in_2020(_sales(seed))
    one = _check(f, "no single group")
    assert one.passed is False and not one.decisive
    assert f.test.clear and f.grade == "weak"
    # it stays on the page, with the explanation that the check found
    r = SweepResult(table, pd.DataFrame([f.test.row()]), [f], [], {})
    page = sweep_page([r], tmp_path, figures=False)
    assert [h for h, why in page["doubtful"] if "without shop = South" in why] == [f.headline]


@pytest.mark.parametrize("seed", range(3))
def test_what_both_did_is(seed):
    assert _in_2020(_sales(seed, all_rise=True))[1].grade == "moderate"


def _stock(south, others, seed=3, n=1500):
    """Which sales came from stock: the share in the South and elsewhere, before 2020 and after."""
    rng = np.random.default_rng(seed)
    when = np.sort(rng.uniform(2015, 2025, n))
    shop, late = rng.choice(["North", "South", "East"], n), (when >= 2020).astype(int)
    share = np.where(shop == "South", np.array(south)[late], np.array(others)[late])
    return pd.DataFrame({
        "sold": pd.to_datetime("2015-01-01") + pd.to_timedelta((when - 2015) * 365.25, "D"),
        "shop": shop, "from stock": np.where(rng.random(n) < share, "yes", "no")})


def test_a_share_of_less_than_nothing_is_no_level():
    """The others fall by 40 points, and the South had only five to lose."""
    f = _in_2020(_stock((0.05, 0.05), (0.6, 0.2)), "from stock", "shop = South", "did")[1]
    assert f.test.clear and "less than 0%" in f.sentence and f.grade == "weak"
    assert "less than 0%" in _check(f, "possible levels").detail
    f = _in_2020(_stock((0.2, 0.6), (0.2, 0.2)), "from stock", "shop = South", "did")[1]
    assert _check(f, "possible levels") is None and f.grade != "weak"
