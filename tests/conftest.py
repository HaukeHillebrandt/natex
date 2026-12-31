"""Shared test configuration: CLI output without ANSI escapes, one BLAS thread per process.

Typer force-enables rich terminal rendering when GITHUB_ACTIONS (or
FORCE_COLOR / PY_COLORS) is set, so on CI the CliRunner output contains
ANSI escapes that split option names into separately styled fragments
(e.g. ``--outcome`` renders as two ``-`` segments), breaking substring
assertions that pass locally.  Typer reads these env vars once at import
time, so neutralise them here — conftest runs before any test module
imports typer.

The tests can run side by side (``-n auto``). Each process would then start one
BLAS thread per core, which slows all of them down; numpy, too, reads its
variables once at import time.
"""

import os
import sys

import pytest

os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"
os.environ["NO_COLOR"] = "1"
os.environ.pop("FORCE_COLOR", None)
os.environ.pop("PY_COLORS", None)
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


@pytest.fixture(autouse=True)
def _no_figure_outlives_its_test():
    """A test may keep a figure open to look at it. The next one must not find it there."""
    yield
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        plt.close("all")
