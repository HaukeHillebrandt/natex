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
                         "Maker": [f"maker {i}" for i in m], "score": rng.normal(50, 9, n).round(1)})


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
