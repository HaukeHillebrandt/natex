"""``findings.json`` and ``tests.csv`` are read by people and by programs, without the table."""

import json

import numpy as np
import pandas as pd
import pytest

from natex.sweep.runner import sweep


def _saved(out, folder) -> tuple[dict, pd.DataFrame]:
    out.save(folder)
    return json.loads((folder / "findings.json").read_text("utf-8")), pd.read_csv(
        folder / "tests.csv")


@pytest.fixture(scope="module")
def flats():
    """A subsidy for incomes below 20,000, and a law from March 2017 on."""
    rng = np.random.default_rng(4)
    income = np.round(10 ** rng.normal(4.3, 0.35, 1500))
    signed = pd.Timestamp("2014-01-01") + pd.to_timedelta(rng.integers(0, 2000, 1500), unit="D")
    poor, law = income < 20_000, signed >= "2017-03-01"
    return pd.DataFrame({
        "income": income, "subsidised": poor.astype(int), "signed": signed.strftime("%Y-%m-%d"),
        "rent": np.round(700 - 120 * poor + 90 * law + rng.normal(0, 60, 1500))})


@pytest.fixture(scope="module")
def searched(flats):
    return sweep(flats, rng=np.random.default_rng(0), replicas=99)


def test_places_are_written_in_the_units_of_the_table(searched, tmp_path):
    told, tests = _saved(searched, tmp_path)
    by_axis = {f["test"]["running"]: (f["test"], g.test) for f, g in zip(
        told["findings"], searched.findings) if g.test.target == "rent"}
    t, scanned = by_axis["income"]
    assert t["gap"][0] < 20_000 <= t["gap"][1] == t["cutoff"] and t["cutoff_ci"][0] < t["cutoff"]
    assert t["scanned"]["scale"] == "log10 of income"
    assert t["scanned"]["cutoff"] == scanned.cutoff == pytest.approx(np.log10(t["cutoff"]))
    t, scanned = by_axis["signed"]
    assert t["gap"][0] < "2017-03-01" <= t["gap"][1] and t["cutoff_ci"][0] <= t["cutoff"]
    assert pd.Timestamp(t["cutoff"]).isoformat() == t["cutoff"] + "T00:00:00"
    assert t["scanned"]["scale"] == "decimal years" and t["scanned"]["cutoff"] == scanned.cutoff
    (rule,) = told["rules"]
    assert 20_000 <= rule["cutoffs"][0] < 20_200
    assert rule["scanned"] == {"scale": "log10 of income", "cutoffs": [pytest.approx(
        np.log10(rule["cutoffs"][0]))]}
    along = tests[(tests.running == "income") & tests.cutoff.notna()]
    assert (pd.to_numeric(along.cutoff) > 1000).all() and (along.scanned_cutoff < 6).all()
    assert (along.scanned_scale == "log10 of income").all()
    along = tests[(tests.running == "signed") & tests.cutoff.notna()]
    assert along.cutoff.str.fullmatch(r"20\d\d-\d\d-\d\d").all()
    assert (along.scanned_cutoff > 2000).all()


def test_what_is_scanned_as_it_stands_stays_as_it_is(tmp_path):
    rng = np.random.default_rng(1)
    points = rng.integers(20, 100, 600)
    df = pd.DataFrame({"points": points, "pay": np.round(
        2000 + 8 * points + 300 * (points >= 60) + rng.normal(0, 120, 600))})
    told, tests = _saved(sweep(df, rng=np.random.default_rng(0), replicas=99), tmp_path)
    t = told["findings"][0]["test"]
    assert t["cutoff"] == 60 == t["scanned"]["cutoff"]
    assert t["scanned"]["scale"] == "as in the table"
    assert (tests.cutoff.dropna() == tests.scanned_cutoff.dropna()).all()


def test_both_ends_of_a_time_are_dates(tmp_path):
    rng = np.random.default_rng(2)
    day = pd.date_range("2018-01-01", periods=1200)
    shut = (day >= "2020-03-16") & (day <= "2020-06-30")
    df = pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "trips": np.round(
        100 - 30 * shut + rng.normal(0, 8, day.size), 1)})
    told, tests = _saved(sweep(df, rng=np.random.default_rng(0), replicas=99, targets=["trips"],
                               at=[("date", ("2020-03-16", "2020-06-30"), "lockdown")]), tmp_path)
    t = next(f["test"] for f in told["findings"] if f["test"]["kind"] == "spell")
    assert (t["cutoff"], t["end"], t["named"]) == ("2020-03-16", "2020-07-01", "2020-03-16")
    spells = tests[(tests.kind == "spell") & tests.p_value.notna()]
    assert (spells.end > spells.cutoff).all() and (spells.scanned_end > spells.scanned_cutoff).all()


def test_a_no_is_told_apart_from_a_break_that_failed(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(40, 90, 400), "visits": rng.normal(5, 2, 400).round(1)})
    out = sweep(df, rng=np.random.default_rng(0), at=[("age", 65, "free bus pass")],
                targets=["visits"], designs=["rd"], search=False, fdr=1, replicas=99)
    told, _ = _saved(out, tmp_path)
    assert [(f["clear"], f["grade"]) for f in told["findings"]] == [(False, "none")]


def test_the_size_in_held_out_halves_is_in_the_file(searched, tmp_path):
    told, _ = _saved(searched, tmp_path)
    for f, g in zip(told["findings"], searched.findings):
        held = g.evidence.get("held_out_effect")
        assert f["held_out_effect"] == (None if held is None else pytest.approx(held))
    assert abs(told["findings"][0]["held_out_effect"]) > 50  # of 90 and 120


def test_a_table_of_no_questions_can_be_read(searched, tmp_path):
    few = pd.DataFrame({"year": np.arange(2012, 2021), "deaths": np.arange(9) * 3 % 7})
    told, tests = _saved(sweep(few), tmp_path / "few")
    _, usual = _saved(searched, tmp_path / "usual")
    assert told["findings"] == [] and len(tests) == 0 and list(tests) == list(usual)
