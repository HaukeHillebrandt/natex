"""Run one family of the survey exactly as the survey does, without the others."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import typed_frame
from natex.intake.analyst import study
from natex.survey.applicability import resolve_applicability
from natex.survey.families import RUNNERS
from natex.survey.families.common import FamilyResult
from natex.survey.registry import DeclaredInputs


def run_family(df: pd.DataFrame, name: str, *, seed: int = 0, q: int | None = 19,
               artifacts: dict | None = None, **declared) -> FamilyResult:
    rng = np.random.default_rng(seed)
    frame, _ = typed_frame(df)
    intake = study(df, rng=rng)
    plans, inputs = resolve_applicability(intake.profile, None, DeclaredInputs(**declared), None)
    if not plans[name].run:
        return FamilyResult(name, "skipped", plans[name].reason)
    with tempfile.TemporaryDirectory() as out:
        return RUNNERS[name](frame, intake, inputs, plans[name], None if q is None else {"q": q},
                             rng, Path(out), {} if artifacts is None else artifacts)
