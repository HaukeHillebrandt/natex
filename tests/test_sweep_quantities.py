"""One column of numbers that are chips, shares and dollars, as another column says."""

import numpy as np
import pandas as pd
import pytest

from natex.sweep.columns import build_table
from natex.sweep.runner import sweep


def _mixed(seed, column, levels, sizes, n=240, missing=0.0):
    """A low, a middle and a high estimate of something, which is another thing in every row."""
    g = np.random.default_rng(seed)
    kind = g.integers(0, len(levels), n)
    size = np.array(sizes, dtype=float)[kind]
    df = pd.DataFrame({column: np.array(levels, dtype=object)[kind],
                       "value_p5": size * g.lognormal(-0.3, 0.1, n),
                       "value_med": size * g.lognormal(0, 0.1, n),
                       "value_p95": size * g.lognormal(0.3, 0.1, n),
                       "age": g.integers(20, 80, n), "site": g.choice(list("PQR"), n)})
    df = df.mask(pd.DataFrame(g.random(df.shape) < missing, columns=df.columns))
    return df[list(g.permutation(df.columns))]


@pytest.mark.parametrize("seed, missing", [(0, 0.0), (1, 0.0), (2, 0.1)])
@pytest.mark.parametrize("column, levels, sizes", [
    ("Units", ["H100e", "share", "USD"], [5e5, 0.4, 3e9]),
    ("unit", ["kg", "percent"], [70, 3]),
    ("measurement_unit", ["tons", "liters", "pieces"], [1000, 20, 3]),
])
def test_numbers_in_other_units_are_other_columns(column, levels, sizes, seed, missing):
    table = build_table(_mixed(seed, column, levels, sizes, missing=missing))
    numbers = {v.key for v in table.of_kind("numeric") if v.source.startswith("value")}
    assert numbers == {f"{v} ({u})" for v in ("value_p5", "value_med", "value_p95") for u in levels}
    for v in table.of_kind("numeric"):
        if v.source == "value_med":  # nothing of another unit is in it
            own = v.values[np.isfinite(v.values)]
            assert np.ptp(own if v.transform == "log10" else np.log10(own)) < 0.6
    assert not [v.key for v in table.variables if v.source == column]  # and no unit is a group
    assert column not in table.categories and "what each number is" in table.skipped[column]
    assert [n for n in table.notes if "another quantity for each" in n]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("column, levels, sizes", [
    ("unit", ["ICU", "ward 1", "ward 2"], [10, 10, 11]),  # of a hospital
    ("Unit", ["A", "B", "C", "D"], [10, 12, 11, 10]),
    ("city", ["Rome", "Lugo"], [1e6, 1e2]),
])
def test_units_of_a_hospital_stay_groups(column, levels, sizes, seed):
    table = build_table(_mixed(seed, column, levels, sizes))
    assert {v.key for v in table.variables if v.source == column} >= {f"{column} = {levels[0]}"}
    assert {"value_p5", "value_med", "value_p95"} == {
        v.source for v in table.of_kind("numeric") if v.source.startswith("value")
    } and not table.notes


def _by_lab(seed):
    """Every quarter and for each lab some quantities. From the end of 2023 on twice as many dollars
    are written down, and nothing else happens."""
    g = np.random.default_rng(seed)
    rows = []
    for k, day in enumerate(pd.date_range("2016-01-01", periods=48, freq="QS")):
        for lab in ("Ada", "Bix", "Cyr", "Dov"):
            for unit, size, often in (
                ("H100e", 5e5, 2),
                ("share", 0.4, 2),
                ("USD", 3e9, 1 + 3 * (k > 30)),
            ):
                rows += [(day, lab, unit, *(
                    size * g.lognormal(m, 0.1, 1)[0] for m in (-0.2, 0, 0.2)))
                         for _ in range(often)]
    df = pd.DataFrame(rows, columns=["day", "lab", "Units", "est_1", "est_2", "est_3"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def test_more_rows_in_dollars_are_no_jump_of_the_numbers():
    found = sweep(_by_lab(0), rng=np.random.default_rng(0), replicas=199, designs=["its", "rd"])
    targets = set(found.tests["target"])
    assert {f"est_2 ({u})" for u in ("H100e", "share", "USD")} <= targets and "est_2" not in targets
    assert not [f.headline for f in found.findings if f.event.lead.target.startswith("est_")]


def test_the_name_of_the_column_stands_for_all_of_its_quantities():
    found = sweep(_by_lab(1), rng=np.random.default_rng(0), replicas=99, designs=["its"],
                  targets=["est_2"])
    assert set(found.tests["target"]) == {f"est_2 ({u})" for u in ("H100e", "share", "USD")}
    with pytest.raises(ValueError, match="what each number is"):
        sweep(_by_lab(1), rng=np.random.default_rng(0), replicas=99, groups=["Units = share"])
