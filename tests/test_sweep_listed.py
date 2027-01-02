"""An outcome that never varies within a maker or a report shows who is listed."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.report import write_report
from natex.sweep.runner import sweep


def _day(years):
    return pd.to_datetime("2018-01-01") + pd.to_timedelta((np.asarray(years) - 2018) * 365.25, "D")


def _makers(rng, n=400, k=40):
    """Every maker has one home country, and from the middle of 2022 on other makers are listed."""
    china, when = rng.random(k) < 0.5, np.sort(rng.uniform(2018, 2026, n))
    often = np.where(china, np.where(when >= 2022.5, 3.0, 0.3)[:, None], 1.0)
    m = np.array([rng.choice(k, p=w / w.sum()) for w in often])
    return pd.DataFrame({"released": _day(when), "Country": np.where(china[m], "China", "USA"),
                         "Maker": [f"maker {i}" for i in m],
                         "score": rng.normal(50, 9, n).round(1)})


def _reports(rng, n=300, k=11):
    """Ten reports show their models no example, or five. The last one shows ten, and it begins
    when all others have ended."""
    when = np.sort(rng.uniform(2022, 2024.5, n))
    m = np.where(when >= 2023.7, 0, rng.integers(1, k, n))
    return pd.DataFrame({"released": _day(when), "Shots": np.select([m == 0, m % 4 == 1], [10, 5]),
                         "Report": [f"report {i}" for i in m]})


def _models(rng, k=150, rows=4):
    """Every model has one date, and more of them are open from the middle of 2022 on."""
    when = np.sort(rng.uniform(2018, 2026, k))
    m, is_open = np.repeat(np.arange(k), rows), rng.random(k) < np.where(when >= 2022.5, 0.85, 0.1)
    return pd.DataFrame({"released": _day(when[m]), "Open": np.where(is_open[m], "yes", "no"),
                         "Model": [f"model {i}" for i in m]})


def _shops(rng, n=500, k=30):
    """Every shop has a level of its own, and all of them raise their price at the same date."""
    when, m = np.sort(rng.uniform(2018, 2026, n)), rng.integers(0, k, n)
    price = rng.normal(100, 30, k)[m] + 9 * (when >= 2022.5) + rng.normal(0, 1, n)
    return pd.DataFrame({"released": _day(when), "price": price.round(2),
                         "Shop": [f"shop {i}" for i in m]})


def _rare(rng, n=500, k=30):
    """What is rare is missing in most rows of every plant. It becomes more frequent in all."""
    when = np.sort(rng.uniform(2018, 2026, n))
    return pd.DataFrame({
        "released": _day(when), "Plant": [f"plant {i}" for i in rng.integers(0, k, n)],
        "Recall": np.where(rng.random(n) < np.where(when >= 2022.5, 0.14, 0.03), "yes", "no")})


def _phases(rng, n=500):
    """A label that the law asks for from its fifth phase on. Phases follow each other."""
    when = np.sort(rng.uniform(2018, 2026, n))
    return pd.DataFrame({"released": _day(when), "Label": np.where(when >= 2022, "yes", "no"),
                         "Phase": [f"phase {int(w) - 2017}" for w in when]})


def _chips(rng, recall=0.0, out=20, quarters=34):
    """How many of five chips are in use: each grows fast at first and then less. One of them comes
    ``out`` in January 2019. A ``recall`` takes some of another chip of its maker away that day."""
    when = pd.period_range("2014Q1", periods=quarters, freq="Q").to_timestamp()
    rows = []
    for name, maker, first, top, pace in (
            ("Volta", "N", 0, 90, 5), ("Ampere", "N", out, 260, 6),
            ("Pascal", "O", 0, 45, 4), ("Kepler", "O", 0, 20, 3), ("Maxwell", "O", 0, 30, 4)):
        for q in range(first, quarters):
            level = top * (1 - np.exp(-(q - first + 0.3) / pace)) * (1 + rng.normal(0, 0.01))
            lost = recall * (name == "Volta" and q >= 20)
            rows.append((when[q], name, maker, round(level - lost, 2)))
    return pd.DataFrame(rows, columns=["quarter", "chip", "maker", "in_use"])


def _there(df, seed, **job):
    """What is said about a change of maker N's chips in January 2019."""
    from natex.sweep.findings import examine
    from natex.sweep.listed import who_is_there

    rng, table = np.random.default_rng(seed), build_table(df)
    job = Job("did", "quarter", ("in_use",), "maker = N", at=2019.0, label="named",
              **{"only": ("jump",), **job})
    f = examine(table, run_job(table, job, rng, replicas=99)[0], rng)
    who_is_there(table, f, rng)
    return f, next((c for c in f.checks if c.name == "who is listed"), None)


@pytest.mark.parametrize("seed", range(3))
def test_a_chip_that_comes_out_takes_nothing_from_its_maker(seed):
    """It is rare at first, and lies far below its usual level then."""
    f, got = _there(_chips(np.random.default_rng(seed)), seed)
    assert got.passed is False and f.grade == "weak"
    assert got.detail == ("mostly gone with only each chip that has rows before and after (4 of "
                          "5): what changes is who is listed")


@pytest.mark.parametrize("seed", range(3))
def test_a_recall_remains_although_another_chip_comes_out(seed):
    """Of 90 chips 50 are called back. The other chip of their maker, rare at first, takes little
    from that: no chip but the one that was called back is the one that counts."""
    f, got = _there(_chips(np.random.default_rng(seed), recall=50), seed)
    assert got.passed and got.detail == (
        "remains with only each chip that has rows before and after (4 of 5)")
    one = next(c for c in f.checks if c.name == "no single group")
    assert one.passed and f.grade == "moderate"


@pytest.mark.parametrize("seed", range(3))
def test_a_small_recall_looks_larger_where_another_chip_comes_out(seed):
    """Of 90 chips 20 are called back, and the average of the maker's two looks lower still."""
    f, got = _there(_chips(np.random.default_rng(seed), recall=20), seed)
    assert got.passed and got.detail == ("still clear with only each chip that has rows before and "
                                         "after (4 of 5), but of another size")
    assert " With only each chip that has rows before and after it is " in f.sentence


@pytest.mark.parametrize("seed", range(3))
def test_who_comes_later_changes_little(seed):
    """Chips that come out years after the recall are not there before it either."""
    f, got = _there(_chips(np.random.default_rng(seed), recall=50, out=30), seed)
    assert got.passed and got.detail == (
        "remains with only each chip that has rows before and after (4 of 5)")
    assert "With only each chip" not in f.sentence


def test_nothing_is_said_where_everybody_is_there_all_the_time():
    f, got = _there(_chips(np.random.default_rng(0), recall=50, out=0), 0)
    assert got is None and "With only" not in f.sentence


def _check(make, target, seed, at=2022.5):
    from natex.sweep.listed import who_is_listed

    rng = np.random.default_rng(seed)
    df = make(rng)
    table = build_table(df.iloc[rng.permutation(len(df))].reset_index(drop=True))
    job = Job("its", "released", (target,), label="named", at=at, only=("jump",))
    return who_is_listed(table, run_job(table, job, rng, replicas=99)[0], rng)


@pytest.mark.parametrize("seed", range(3))
def test_what_never_changes_within_a_maker_shows_who_is_listed(seed):
    got = _check(_makers, "Country = China", seed)
    assert got.passed is False
    assert got.detail.startswith("it is the same in all rows of each Maker, also for the ")
    assert got.detail.endswith("what changes is who is listed")


@pytest.mark.parametrize("seed", range(3))
def test_a_report_that_begins_explains_the_step(seed):
    got = _check(_reports, "Shots", seed, at=2023.7)
    assert got.passed is False
    assert got.detail.endswith("no Report has rows before and after: the Report explains the step")


@pytest.mark.parametrize("seed", range(3))
def test_what_many_models_show_stays_when_every_model_counts_once(seed):
    got = _check(_models, "Open", seed)
    assert got.passed and "every Model counts once (150 of them)" in got.detail


@pytest.mark.parametrize("make, target", [
    (_shops, "price"), (_rare, "Recall"), (_phases, "Label = yes")])
def test_nothing_is_said_about_what_can_change(make, target):
    for seed in range(3):
        table = build_table(make(np.random.default_rng(seed)))
        name = target if target in table else target.split(" = ")[0]
        assert _check(make, name, seed, 2022.0 if make is _phases else 2022.5) is None


def test_such_a_break_is_weak_and_the_page_says_why(tmp_path):
    r = sweep(_makers(np.random.default_rng(0)), rng=np.random.default_rng(0), replicas=99,
              designs=["its"])
    f = next(f for f in r.findings if f.test.target.startswith("Country"))
    assert f.grade == "weak"
    page = (write_report(r, tmp_path, figures=False).parent / "report.md").read_text("utf-8")
    assert "what changes is who is listed" in page
