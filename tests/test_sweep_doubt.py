"""The page says what speaks against a finding, and how exact its date is."""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import dates_to_decimal_years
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
    # over most of a year, or from one month to another, days would say too much
    month = dates_to_decimal_years(pd.Series(pd.to_datetime(["2023-03-01", "2023-04-01"])))
    for ends, months in (((2022.7, 2023.6), "Sep 2022 and Aug 2023"),
                         (tuple(month), "Mar 2023 and Apr 2023")):
        f = replace(r.findings[0], test=replace(r.findings[0].test, cutoff_ci=ends))
        again = sweep_page([replace(r, findings=[f])], tmp_path, figures=False)["findings"][0]
        assert f"lies between {months} (95% interval)" in again["paragraph"]


def _regions(tax=0.0, drift=0.0, seed=3, also=None, until=2022):
    """Nights in hotels of 16 regions, 1995 to 2021. Region F has a tourist tax from 2014 on."""
    rng, rows = np.random.default_rng(seed), []
    for k in range(16):
        level, name = rng.normal(900, 100), f"Region {'ABCDEFGHIJKLMNOP'[k]}"
        for year in range(1995, until):
            on = name == "Region F" and year >= 2014
            rows.append((name, year, "Yes" if on or name == also and year >= 2016 else "No",
                         level + 18 * (year - 1995) + drift * (year - 1995) * (name == "Region F")
                         + tax * on + rng.normal(0, 12)))
    return pd.DataFrame(rows, columns=["region", "year", "tourist_tax", "nights"])


def _told_of(df, tmp_path):
    r = sweep(df, rng=np.random.default_rng(0), replicas=199, designs=["did"])
    page = sweep_page([r], tmp_path, figures=False)["findings"]
    return next(f for f in page if "for Region F" in f["headline"])


@pytest.mark.parametrize("also", [None, "Region K"])
def test_what_switches_for_the_group_where_it_leaves_the_others_is_told(tmp_path, also):
    """One region with a tax is no policy that can be tested against the luck of the draw. But
    that it leaves the others in the year of its tax is what a reader has to know."""
    told = _told_of(_regions(-150, also=also), tmp_path)
    assert "“tourist_tax” switches on for Region F at the same time." in told["paragraph"]


def test_a_column_that_switches_for_everybody_or_at_another_time_is_no_reason(tmp_path):
    df = _regions(-150)
    everybody = df.assign(tourist_tax=np.where(df.year >= 2014, "Yes", "No"))
    later = df.assign(tourist_tax=np.where((df.region == "Region F") & (df.year >= 2018), "Yes",
                                           "No"))
    back = df.assign(tourist_tax=np.where((df.region == "Region F") & df.year.between(2014, 2017),
                                          "Yes", "No"))
    for other in (everybody, later, back):
        assert "switches" not in _told_of(other, tmp_path)["paragraph"]


def test_a_group_that_was_drifting_away_has_others_to_compare_it_with(tmp_path):
    """The verdict said "there is no comparison group" below "than at all of 14 other groups"."""
    told = _told_of(_regions(-150, drift=-9), tmp_path)
    assert "at the same pace" in told["paragraph"]
    assert told["verdict"].startswith("Moderate evidence: the gap was already drifting before (")


def test_two_periods_have_a_comparison_group_but_no_past(tmp_path):
    rng, n = np.random.default_rng(1), 3000
    north, after = rng.random((2, n)) < 0.5
    df = pd.DataFrame({
        "region": np.where(north, "north", "south"), "period": np.where(after, "after", "before"),
        "wage": 12 + 1.5 * north + 0.4 * after + 1.5 * (north & after) + rng.normal(0, 3, n)})
    r = sweep(df, rng=rng, replicas=199, designs=["waves"])
    told = sweep_page([r], tmp_path, figures=False)["findings"][0]
    assert "nobody can see whether the groups moved alike before" in told["verdict"]
    assert "no comparison group" not in told["verdict"]


def test_a_date_that_somebody_named_has_no_interval(births, tmp_path):
    table, f = births
    f = replace(f, test=replace(f.test, label="a law"))
    told = _page((table, f), tmp_path, ends=(1940.0, 1947.0))
    assert "not exact" not in told["paragraph"]
