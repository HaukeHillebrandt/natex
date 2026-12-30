"""Difference-in-differences family: the SuDDDS scan and its checks, via ``natex.discover``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import _effective_budget, discover
from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    declared_outcomes,
    is_finite,
    outcome_role_columns,
    scanless_result,
)
from natex.survey.registry import DeclaredInputs, FAMILIES


def _did_dataset(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> Dataset:
    """First ranked did candidate CONSISTENT with the declared inputs via
    ``intake.prepare``; else a constructed spec with unit/time from the
    declared inputs or the first profiled panel candidate (the unit column may
    be non-numeric: it stays out of forcing).

    Issue #49: declared inputs bind every family runner — a ranked did
    candidate whose time (or unit) contradicts an explicit ``--time``/
    ``--unit`` declaration must not shadow it (the null backend's own
    candidate can pick a string date column and crash the family with
    'time column must be numeric' despite a declared numeric time).
    """
    idx = next(
        (
            i
            for i, c in enumerate(intake.search_plan.ranked())
            if c.design == "did"
            and (declared.time is None or c.time == declared.time)
            and (declared.unit is None or c.unit == declared.unit)
        ),
        None,
    )
    if idx is not None:
        return intake.prepare(df, candidate=idx)
    df2, _ = intake.prep_plan.apply(df)
    profile = intake.profile
    panel = profile.panel_candidates[0] if profile.panel_candidates else (None, None)
    unit = declared.unit or panel[0]
    time = declared.time or panel[1]
    if unit is None or time is None:
        raise ValueError("no panel structure (unit, time) declared or profiled for did")
    if not profile.treatment_candidates:
        raise ValueError("no treatment candidate available for a constructed did spec")
    treatment = profile.treatment_candidates[0]
    outcome = next(
        (g.column for g in intake.understanding.outcomes
         if g.column not in (treatment, unit, time) and g.column in df2.columns),
        None,
    )
    reserved = {treatment, outcome, unit, time} | outcome_role_columns(intake)
    covariates = [c for c in df2.columns if c not in reserved]
    spec = DatasetSpec(
        treatment=treatment, outcome=outcome, forcing=[], covariates=covariates,
        time=time, unit=unit,
    )
    return Dataset(df2, spec)


def run_did(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    ds = _did_dataset(df, intake, declared)
    rep = discover(
        ds, design="did", search_plan=intake.search_plan, rng=fam_rng,
        budget=budget, out=fam_dir, profile=intake.profile,
        known_outcomes=declared_outcomes(intake),
    )
    diagnostics = {"caveats": [FAMILIES["did"].caveat], "searched": rep.searched}
    best = rep.best()
    if best is None:
        return scanless_result("did", rep, diagnostics)
    s = best.summary
    # Figure payload (task 7): the glue rebuilds the panel and re-runs the
    # scan at the same effective budget to recover the pretrend discovery.
    artifacts.update(
        ds=ds, budget=_effective_budget(intake.search_plan, budget),
        rng=fam_rng, summary=s,
    )
    p = best.p_value
    if not is_finite(p):
        status, reason = "inconclusive", "scan p-value unavailable — the design was not tested"
    elif p > ALPHA:
        status, reason = "null", f"scan p={p:.2f} above {ALPHA}"
    elif not s.get("composition_passed"):
        status, reason = (
            "null", "composition check failed — the treated subset's makeup shifts at adoption"
        )
    elif not s.get("anticipation_passed"):
        status, reason = (
            "null", "anticipation check failed — pre-adoption trend break in the treated subset"
        )
    else:
        status = "credible"
        reason = f"scan p={p:.3f} at or below {ALPHA}, composition and anticipation checks passed"
    key_numbers = {
        "llr": best.llr,
        "p_value": p,
        "t0": s.get("t0"),
        "window": s.get("window"),
        "n_configs_scanned": rep.searched["n_scanned"],
    }
    for name in ("dd", "synthetic", "gess"):
        eff = (s.get("effects") or {}).get(name)
        if eff:
            key_numbers[f"tau_{name}"] = eff.get("tau")
            key_numbers[f"se_{name}"] = eff.get("se")
            key_numbers[f"p_{name}"] = eff.get("p")
            key_numbers[f"dose_{name}"] = eff.get("dose")  # audit 19: dose shown
    diagnostics["best_candidate"] = best.candidate.model_dump()
    diagnostics["subset_values"] = s.get("subset_values")
    return FamilyResult(
        family="did", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
