"""From some date on a cell is filled in: news about the table, and not about the world."""

import json

import numpy as np
import pandas as pd
import pytest

from natex.report.page import NEWS, NOT_HELD
from natex.sweep.columns import build_table
from natex.sweep.designs import Job, run_job
from natex.sweep.findings import examine
from natex.sweep.news import always_there
from natex.sweep.report import write_report
from natex.sweep.runner import sweep

ASKED = dict(replicas=99, designs=["its", "did"])


def _chips(seed=0, n=500, *, first=0.25, after=0.75, clock=0.0, at=2022.5):
    """Chips by the day they came out, with a price that is known for some of them. From ``at`` on
    it is known for more, and ``clock`` is by how much they run faster then."""
    rng = np.random.default_rng(seed)
    when = np.sort(rng.uniform(2018, 2026, n))
    late = when >= at
    known = rng.random(n) < np.where(late, after, first)
    return pd.DataFrame({
        "released": pd.to_datetime("2018-01-01") + pd.to_timedelta((when - 2018) * 365.25, "D"),
        "clock": (50 + clock * late + rng.normal(0, 5, n)).round(2),
        "price": np.where(known, rng.normal(20, 3, n), np.nan).round(2),
        "maker": rng.choice(["Ada", "Bo", "Cy"], n)})


def _ask(df, **more):
    return sweep(df, rng=np.random.default_rng(0), **{**ASKED, **more})


@pytest.mark.parametrize("seed", range(2))
def test_a_cell_that_is_filled_in_stands_in_a_section_of_its_own(seed, tmp_path):
    r = _ask(_chips(seed))
    (f,) = [f for f in r.findings if f.test.target == "price is reported"]
    assert f.news and f.grade == "weak" and "causal" not in f.paragraph
    assert r.count == "0 findings, 1 about the table itself"
    html = write_report(r, tmp_path, figures=False).read_text("utf-8")
    md = (tmp_path / "report.md").read_text("utf-8")
    for page in (html, md):
        assert page.count(f.headline) >= 1 and page.index(NEWS) < page.index(f.headline)
        assert NOT_HELD not in page and "1 about the table itself" in page
        assert "All that changes in these data is how the table was filled in." in page
    saved = json.loads((tmp_path / "table" / "findings.json").read_text("utf-8"))
    assert [q["about_the_table"] for q in saved["findings"]] == [True]


def test_what_was_measured_comes_first_and_the_table_after_it(tmp_path):
    """A jump of the clocks in 2020, and a price that is filled in from the middle of 2022 on."""
    df = _chips()
    df.loc[df.released >= "2020-01-01", "clock"] += 12
    r = _ask(df)
    md = (write_report(r, tmp_path, figures=False).parent / "report.md").read_text("utf-8")
    clock = next(f for f in r.findings if f.test.target == "clock")
    price = next(f for f in r.findings if f.test.target == "price is reported")
    assert clock.grade != "weak" and not clock.news and price.news
    assert (
        md.index(f"## {clock.headline}")
        < md.index(f"## {NEWS}")
        < md.index(f"### {price.headline}")
    )


def test_where_a_measured_column_breaks_as_well_it_leads():
    r = _ask(_chips(clock=12))
    (f,) = [f for f in r.findings if f.grade != "weak" or f.news]
    assert f.test.target == "clock" and any("report price" in a for a in f.also)


def test_a_column_that_begins_is_told_as_that():
    f = next(f for f in _ask(_chips(first=0.0)).findings if f.news)
    assert f.headline.startswith("The table begins to report price ")
    assert ": none of the " in f.sentence and " rows before has it, and " in f.sentence
    f = next(f for f in _ask(_chips(first=0.75, after=0.0)).findings if f.news)
    assert f.headline.startswith("The table stops reporting price ")


def test_a_measured_outcome_is_no_news_about_the_table():
    r = _ask(_chips(first=0.5, after=0.5, clock=12))
    f = next(f for f in r.findings if f.test.target == "clock")
    assert not f.news and f.grade == "moderate" and "causal" in f.paragraph
    assert r.count == "1 finding"


def _project(seed=1, *, wave=False, n=700):
    """One study fills in the price of all its own chips, and most of these are recent. Where there
    is a ``wave``, all others tell their prices from then on as well."""
    rng = np.random.default_rng(seed)
    df = _chips(seed, n, first=0.2, after=0.8 if wave else 0.2)
    mine = rng.random(n) < np.where(df.released >= "2022-07-01", 0.7, 0.03)
    df["price"] = np.where(mine & df.price.isna(), rng.normal(20, 3, n).round(2), df.price)
    df["study"] = np.where(mine, "chip survey", "other")
    table, rng = build_table(df), np.random.default_rng(0)
    job = Job("its", "released", ("price is reported",), label="named", at=2022.5, only=("jump",))
    return always_there(table, examine(table, run_job(table, job, rng, replicas=99)[0], rng))


@pytest.mark.parametrize("seed", range(5))
def test_a_project_that_fills_in_everything_for_its_own_rows_is_named(seed):
    kind = _project(seed)
    assert kind.passed is False and "all rows with study = chip survey" in kind.detail
    assert _project(seed, wave=True) is None


def _sites(rng, n=400):
    """Sites and their places. Of Chinese ones only the country is known, and it stands in both
    columns."""
    country = rng.choice(["France", "China", "Japan"], n)
    place = [c if c == "China" or rng.random() < 0.1 else f"{rng.choice(['Lyon', 'Kobe'])}, {c}"
             for c in country]
    return pd.DataFrame({"Country": country, "Location": place, "chips": rng.normal(9, 1, n)})


def test_a_place_that_only_repeats_the_country_is_not_filled_in():
    df = _sites(np.random.default_rng(0))
    table = build_table(df.assign(Location=df.Location.where(df.index % 9 > 0)))
    got = table["Location is reported"].values == 1
    assert (got == (df.Location.str.contains(",") & (df.index % 9 > 0))).all()
    assert any(n.startswith("Location: a cell that only repeats Country counts as not") for n in
               table.notes)


def test_a_city_with_the_name_of_its_state_is_a_city():
    rng = np.random.default_rng(0)
    state = rng.choice(["New York", "Texas"], 400)
    city = np.where(state == "Texas", "Austin", rng.choice(["New York", "Buffalo"], 400))
    city = np.where(rng.random(400) < 0.2, None, city)
    table = build_table(pd.DataFrame({"State": state, "City": city, "y": rng.normal(size=400)}))
    assert (table["City is reported"].values == [c is not None for c in city]).all()
    assert not any("only repeats" in n for n in table.notes)


def test_who_uses_what_he_owns_is_a_user():
    """"Google, Amazon" ends with the owner as well, but "Amazon" is a name and no lack of one."""
    rng = np.random.default_rng(0)
    owner = rng.choice(["Google", "Amazon", "Oracle"], 400)
    user = [o if rng.random() < 0.5 else f"{rng.choice(['Acme', 'Anna'])}, {o}" for o in owner]
    user = np.where(rng.random(400) < 0.2, None, np.array(user, dtype=object))
    table = build_table(pd.DataFrame({"Owner": owner, "User": user, "y": rng.normal(size=400)}))
    assert (table["User is reported"].values == [u is not None for u in user]).all()
