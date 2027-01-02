"""What cannot be compared: the answers of a poll, and a flag that says where a number is 0."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.report import sweep_page
from natex.sweep.runner import sweep


def _poll(seed=0, answers=66, groups=12, noise=0.1):
    """How many in each group of people give which answer."""
    rng = np.random.default_rng(seed)
    usual = np.exp(rng.normal(2, 0.9, answers))
    share = np.clip(usual[:, None] * np.exp(rng.normal(0, noise, (answers, groups))), 0.1, 95)
    df = pd.DataFrame({f"Age {k}": [f"{q:.1f}%" for q in share[:, k]] for k in range(groups)})
    return df.assign(Answer=[f"answer {k}" for k in range(answers)])


@pytest.mark.parametrize("seed", range(3))
def test_the_answers_of_a_poll_are_no_cases(seed, tmp_path):
    r = sweep(_poll(seed), rng=np.random.default_rng(0), replicas=99)
    assert r.asked == 0 and r.findings == []
    page = sweep_page([r], tmp_path, figures=False)
    assert "the rows look like the answers of a poll" in " ".join([page["nothing"], *page["how"]])


@pytest.mark.parametrize("seed", range(3))
def test_shares_of_towns_that_differ_are_cases(seed):
    """Poverty, rents and turnout of 200 towns go together, but not like the groups of a poll."""
    rng = np.random.default_rng(seed)
    poor = rng.normal(0, 1, 200)
    df = pd.DataFrame(
        {
            f"share {k} (%)": (50 + 8 * (poor + rng.normal(0, 1, 200))).clip(0, 100).round(1)
            for k in range(8)
        }
    )
    table = build_table(df)
    assert sum(v.kind == "numeric" for v in table.variables) == 8


def _staff(seed=0, people=60, years=8):
    """Professors: papers, a flag for those without any, and what they earn."""
    rng = np.random.default_rng(seed)
    who, year = np.repeat(np.arange(people), years), np.tile(np.arange(2000, 2000 + years), people)
    first = rng.integers(0, 2 * years, people)
    papers = np.where(year - 2000 >= first[who], rng.integers(1, 9, who.size), 0)
    return pd.DataFrame({"person": [f"p{k}" for k in who], "year": year, "papers": papers,
                         "papers0": (papers == 0).astype(int),
                         "pages": (12 * papers + rng.normal(30, 2, who.size)).round(1)})


@pytest.mark.parametrize("seed", range(3))
def test_a_flag_that_says_where_a_number_is_zero_goes_with_it(seed):
    r = sweep(_staff(seed), rng=np.random.default_rng(0), replicas=99, designs=["policy"])
    assert not any("papers0" in str(g) for g in r.tests.get("group", ()))
    assert any(n.startswith("papers0 says where papers is 0.") for n in r.notes)


@pytest.mark.parametrize("flag, number", [("closed", "visitors"), ("no_tax", "turnover")])
def test_a_rule_with_a_name_of_its_own_stays(flag, number):
    """A closed shop has no visitors, but somebody closed it."""
    table = build_table(_staff().rename(columns={"papers": number, "papers0": flag}))
    assert flag in table and not any("says where" in n for n in table.notes)


def test_shares_of_many_years_are_cases():
    """How 150 towns voted in eight years goes together as well as the groups of a poll do."""
    rng = np.random.default_rng(0)
    usual = rng.uniform(20, 80, 150)
    df = pd.DataFrame(
        {f"{y}": (usual + rng.normal(0, 2, 150)).round(1) for y in range(1992, 2024, 4)}
    )
    df.insert(0, "town", [f"town {k}" for k in range(150)])
    r = sweep(df, rng=np.random.default_rng(0), designs=["rd", "its"], replicas=99)
    assert not any("answers of a poll" in w for w in r.table.skipped.values())
