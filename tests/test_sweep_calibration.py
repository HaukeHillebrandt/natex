"""The script behind the error rates in the method card runs and scores its worlds correctly."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "run_sweep_calibration.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("run_sweep_calibration", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_a_planted_break_counts_only_at_the_right_place(bench):
    row = bench.one_table(("adoption at own dates", 0, 99))
    assert row["found"] and row["reported"] >= 1 and row["asked"] > 50
    assert "jobs" in row["headlines"]
    twin = bench.one_table(("adoption at own dates", 0, 99))
    assert twin == row  # a table is its seed


def test_the_summary_has_a_line_per_world_and_no_hit_rate_where_nothing_was_planted(bench):
    rows = pd.DataFrame([bench.one_table(("series", 0, 99)),
                         {**bench.one_table(("series", 1, 99)), "reported": 1, "strong": 0}])
    head, _, line = bench.summary(rows).splitlines()
    assert "With a reported finding" in head
    assert line.startswith("| series |") and line.endswith("| – | – |")
    assert {w for w, world in bench.WORLDS.items() if world.hit is None} == {
        "survey", "records", "panel", "series", "growing field", "a bad day"}
