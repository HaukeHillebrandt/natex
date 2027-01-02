"""Names and units stay as they are in the table."""

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import plain_columns
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.runner import sweep
from natex.words import are_many, name_first


def _shares(seed=0, n=600):
    """Shares that are written as "13.8%", with a fall from about 24% to about 15%."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.uniform(0, 1500, n))
    share = np.clip(rng.normal(24, 4, n) - 9 * (day >= 800), 0.1, None)
    return pd.DataFrame({"day": pd.Timestamp("2020-01-01") + pd.to_timedelta(day, "D"),
                         "Gen\nZ": [f"{q:.1f}%" for q in share]})


@pytest.mark.parametrize("seed", range(3))
def test_a_percent_sign_is_the_unit_of_a_column(seed):
    table, rng = build_table(_shares(seed)), np.random.default_rng(0)
    assert table["Gen Z"].transform == "identity" and table["Gen Z"].top == 100
    job = Job("its", "day", ("Gen Z",), label="named", at=2022.19, only=("jump",))
    f = examine(table, run_job(table, job, rng, replicas=99)[0], rng)
    assert "percentage points lower" in f.sentence and "% just before to " in f.sentence


def test_growth_in_percent_has_no_such_limits():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"y": rng.normal(size=200), "g": [f"{q:.0f}%" for q in rng.normal(90, 30, 200)]}
    )
    assert build_table(df)["g"].top is None


def test_a_line_break_in_a_name_is_a_space():
    df = pd.DataFrame([[1, 2, 3]], columns=["Office\nJob", "Office Job", "a \r\n b"])
    assert list(plain_columns(df).columns) == ["Office Job", "Office Job.1", "a b"]


def _grants(name, seed=0):
    """Twelve of thirty firms get something in the third of six years, and train more from then
    on."""
    rng = np.random.default_rng(seed)
    firm, year = np.repeat(np.arange(30), 6), np.tile(np.arange(2000, 2006), 30)
    on = (firm < 12) & (year >= 2002 + firm % 2)
    return pd.DataFrame({"firm": [f"firm {k}" for k in firm], "year": year, name: on.astype(int),
                         "hours": (10 + firm % 7 + 9.0 * on + rng.normal(0, 1, 180)).round(1)})


@pytest.mark.parametrize("name, headline, begins", [
    ("cgrant", "once cgrant switches on", "“cgrant” switches on in 12 of 30 units"),
    ("Sanctions", "once Sanctions switch on", "Sanctions switch on in 12 of 30 units")])
def test_a_policy_is_called_as_in_the_table(name, headline, begins):
    r = sweep(_grants(name), rng=np.random.default_rng(0), designs=["policy"], replicas=99)
    (f,) = [f for f in r.findings if f.test.clear]
    assert f.headline.endswith(headline) and f.sentence.startswith(begins)


@pytest.mark.parametrize("name, many", [
    ("sanctions", True), ("Taxes", True), ("lockdown", False), ("status", False), ("gas", False),
    ("basis", False), ("access", False), ("news", False), ("country = Netherlands", False)])
def test_what_stands_for_several_things(name, many):
    assert are_many(name) is many


def test_a_name_that_begins_small_is_marked():
    assert name_first("cgrant") == "“cgrant”" and name_first("Sanctions") == "Sanctions"


def test_rows_that_report_something_begin_and_no_report_switches():
    """From 2022 on a price is known, and the chips of that time are faster."""
    rng = np.random.default_rng(0)
    day = np.sort(rng.uniform(0, 1500, 500))
    late = day >= 800
    df = pd.DataFrame({"day": pd.Timestamp("2020-01-01") + pd.to_timedelta(day, "D"),
                       "clock": (50 + 12 * late + rng.normal(0, 4, 500)).round(1),
                       "price": np.where(late, rng.normal(9, 1, 500).round(2), np.nan)})
    r = sweep(df, rng=np.random.default_rng(0), designs=["its"], replicas=99)
    told = " ".join(f"{f.sentence} {c.detail}" for f in r.findings for c in f.checks)
    assert "is reported switches" not in told
    assert "the rows that report price begin or end" in told
