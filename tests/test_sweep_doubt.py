"""The page says what speaks against a finding, and how exact its date is."""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import Check, examine
from natex.sweep.report import sweep_page
from natex.sweep.runner import SweepResult, sweep


@pytest.fixture(scope="module")
def births():
    """Births per woman and year, with a fall in 1941."""
    rng, year = np.random.default_rng(0), np.arange(1900, 1980)
    df = pd.DataFrame({"year": year, "births": 3 - 1.2 * (year >= 1941) + rng.normal(0, 0.15, 80)})
    table = build_table(df)
    t = run_job(table, Job("its", "year", ("births",), only=("jump",)), rng, replicas=99)[0]
    return table, examine(table, t, rng)


def _page(births, tmp_path, *checks, ends=(1941.0, 1941.0)):
    table, f = births
    f = replace(f, test=replace(f.test, cutoff_ci=ends), checks=[*f.checks, *checks])
    f.regrade()
    r = SweepResult(table, pd.DataFrame([f.test.row()]), [f], [], {})
    return sweep_page([r], tmp_path, figures=False)["findings"][0]


def test_a_single_series_says_that_nothing_is_there_to_compare_with(births, tmp_path):
    told = _page(births, tmp_path)
    assert told["verdict"].startswith("Moderate evidence: there is no comparison group (")
    assert told["verdict"].endswith("checks passed)")


@pytest.mark.parametrize("check, reason", [
    (Check("sharp", False, ""), "the check “sharp” failed; there is no comparison group ("),
    (Check("known rule", None, "", needed=True), "nothing says why it should happen there; "),
    (Check("clear after the search", None, "", needed=True), "it may be luck among so many "),
    (Check("placebo groups", None, "", needed=True), "there are too few other groups to rule out "),
    (Check("at the date itself", None, "", needed=True), "it takes several steps, so no single "),
    (Check("back after each end", None, "no unit was seen again", needed=True),
     "no unit was seen again; ")])
def test_the_verdict_names_what_is_missing(births, tmp_path, check, reason):
    told = _page(births, tmp_path, check)
    assert told["verdict"].startswith(f"Moderate evidence: {reason}")


def test_the_interval_of_the_date_stands_in_the_paragraph(births, tmp_path):
    told = _page(births, tmp_path, ends=(1940.0, 1947.0))["paragraph"]
    assert "The date is not exact: it lies between 1940 and 1947 (95% interval)." in told
    assert told.index("The date is not exact") < told.index("This is causal if")
    assert "not exact" not in _page(births, tmp_path)["paragraph"]


def test_a_date_between_two_neighbouring_values_is_as_exact_as_the_table(births, tmp_path):
    """For one value a month, "in Dec 2025" has the interval from November to December. That was
    called not exact."""
    r, f = births
    f = replace(f, test=replace(f.test, gap=(1940.0, 1941.0), cutoff=1941.0))
    assert "not exact" not in _page((r, f), tmp_path, ends=(1940.0, 1941.0))["paragraph"]
    assert "between 1940 and 1942" in _page((r, f), tmp_path, ends=(1940.0, 1942.0))["paragraph"]


def test_the_interval_of_a_date_in_a_daily_series_names_the_days(tmp_path):
    """A fee from 1 March on was said to start "between Feb 2023 and Mar 2023"."""
    days = pd.date_range("2022-09-01", "2023-08-31")
    rng = np.random.default_rng(0)
    cars = rng.normal(np.where(days < "2023-03-01", 500, 440), 30)
    r = sweep(pd.DataFrame({"date": days, "cars": cars}), rng=rng, replicas=99)
    told = sweep_page([r], tmp_path, figures=False)["findings"][0]["paragraph"]
    place = re.search(r"lies between (\S+) and (\S+) \(95% interval\)", told)
    assert place and place[1] <= "2023-02-28" and "2023-03-01" <= place[2]


def test_a_date_that_somebody_named_has_no_interval(births, tmp_path):
    table, f = births
    f = replace(f, test=replace(f.test, label="a law"))
    told = _page((table, f), tmp_path, ends=(1940.0, 1947.0))
    assert "not exact" not in told["paragraph"]
