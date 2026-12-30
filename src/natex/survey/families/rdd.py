"""Discontinuity family: the LoRD3 scan with its validation battery, via ``natex.discover``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import _effective_budget, discover, DiscoverReport
from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    declared_outcomes,
    is_finite,
    first_candidate_index,
    mechanical_step,
    outcome_columns,
    outcome_role_columns,
    scanless_result,
)
from natex.survey.registry import DeclaredInputs, FAMILIES


def rdd_dataset(df: pd.DataFrame, intake: IntakeReport) -> Dataset:
    """First ranked rdd candidate via ``intake.prepare``; else a constructed spec
    mirroring ``Dataset.from_csv`` defaults (covariates = all minus outcome-role
    columns; forcing = profiled forcing candidates minus {treatment, outcome})."""
    idx = first_candidate_index(intake, "rdd")
    if idx is not None:
        return intake.prepare(df, candidate=idx)
    df2, _ = intake.prep_plan.apply(df)
    profile = intake.profile
    if not profile.treatment_candidates:
        raise ValueError("no treatment candidate available for a constructed rdd spec")
    treatment = profile.treatment_candidates[0]
    outcome = next(
        (g.column for g in intake.understanding.outcomes
         if g.column != treatment and g.column in df2.columns),
        None,
    )
    reserved = {treatment, outcome} | outcome_role_columns(intake)
    covariates = [c for c in df2.columns if c not in reserved]
    forcing = [c for c in profile.forcing_candidates if c in covariates]
    spec = DatasetSpec(
        treatment=treatment, outcome=outcome, forcing=forcing, covariates=covariates
    )
    return Dataset(df2, spec)


def _best_effects_by_outcome(rep: DiscoverReport) -> dict:
    """Per candidate outcome, the effects at the highest-LLR scanned boundary
    that could estimate it (an outcome used as a forcing column in one
    configuration is estimable in another) — the "which outcome jumps where"
    table an exhaustive scan exists to answer."""
    table: dict = {}
    for rec in rep.configs:
        if rec.status != "scanned" or rec.llr is None or not np.isfinite(rec.llr):
            continue
        for col, block in (rec.summary.get("effects_by_outcome") or {}).items():
            if "error" in block:
                continue
            current = table.get(col)
            if current is not None and current["llr"] >= rec.llr:
                continue
            table[col] = {
                "treatment": rec.candidate.treatment,
                "forcing": list(rec.candidate.forcing),
                "llr": rec.llr,
                "p_value": rec.p_value,
                **block,
            }
    return table


def run_rdd(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    ds = rdd_dataset(df, intake)
    # The bound outcome is a search-plan GUESS, not a declared fact, so it
    # stays in the forcing space and is estimated as an outcome wherever it
    # is not a role; only prep-plan-declared outcomes are reserved.
    rep = discover(
        ds, design="rdd", search_plan=intake.search_plan, rng=fam_rng,
        budget=budget, out=fam_dir, profile=intake.profile,
        outcome_candidates=outcome_columns(intake, df, declared),
        known_outcomes=declared_outcomes(intake),
    )
    diagnostics = {"caveats": [FAMILIES["rdd"].caveat], "searched": rep.searched}
    best = rep.best()
    if best is None:
        return scanless_result("rdd", rep, diagnostics)
    s = best.summary
    diagnostics["effects_by_outcome"] = _best_effects_by_outcome(rep)
    mechanical = mechanical_step(df, best.candidate.treatment, declared, intake)
    if mechanical is not None:
        diagnostics["mechanical_step"] = {
            "treatment": best.candidate.treatment, "column": mechanical,
        }
        diagnostics["caveats"].append(
            f"treatment {best.candidate.treatment!r} is a global deterministic step in the "
            f"time column {mechanical!r}: the scan re-finds the design's own adoption "
            "boundary (issue #52) — a deterministic step in time is not scan evidence of "
            "a natural experiment"
        )
    # Figure payload (task 7): the glue re-scans ds at the same effective
    # k/degree — presentational only, the randomization test is NOT re-run.
    eff_budget = _effective_budget(intake.search_plan, budget)
    artifacts.update(
        ds=ds, k=int(eff_budget["k"]), degree=int(eff_budget["degree"]),
        rng=fam_rng, summary=s,
    )
    p, density_p = best.p_value, s.get("density_p")
    if mechanical is not None:
        # The configuration is vacuous, whatever its p: nothing was tested.
        status, reason = "inconclusive", (
            f"mechanical rediscovery — treatment {best.candidate.treatment!r} is a "
            f"deterministic step in the time column {mechanical!r}, not a natural experiment"
        )
    elif not is_finite(p):
        status, reason = "inconclusive", "scan p-value unavailable — the design was not tested"
    elif p > ALPHA:
        status, reason = "null", f"scan p={p:.2f} above {ALPHA}"
    elif s.get("placebo_passed") is False:
        # audit 3 phrasing: a failed placebo battery demotes the discovery.
        # Issue #34: None means the battery was VACUOUS (nothing testable) —
        # only an actual False is a failure.
        status, reason = "null", "descriptive only — placebo battery failed"
    elif not is_finite(density_p):
        status, reason = (
            "inconclusive", "density diagnostic unavailable — manipulation check not run"
        )
    elif density_p <= ALPHA:
        status, reason = "null", f"density test rejects (p={density_p:.3f}) — manipulation risk"
    else:
        status = "credible"
        placebo_txt = (
            "placebo battery vacuous (no covariate was testable)"
            if s.get("placebo_passed") is None
            else "placebo battery passed"
        )
        reason = (
            f"scan p={p:.3f} at or below {ALPHA}, {placebo_txt}, "
            f"density p={density_p:.2f}"
        )
    # placebo_holm in the scan summary is a per-covariate dict; key_numbers is
    # FLAT, so report the battery's decisive number — the min Holm-adjusted p
    # over usable entries (plain min over the reported vector, no new math) —
    # and keep the full dict in diagnostics. None when nothing is usable.
    holm = s.get("placebo_holm") or {}
    usable = [v for v in holm.values() if is_finite(v)]
    key_numbers = {
        "llr": best.llr,
        "p_value": p,
        "density_p": density_p,
        "placebo_holm": min(usable) if usable else None,
        "n_configs_scanned": rep.searched["n_scanned"],
    }
    diagnostics["placebo_holm_by_covariate"] = holm
    eff = (s.get("effects") or {}).get("2sls")
    if eff:
        key_numbers.update(
            tau_2sls=eff["tau"], se_2sls=eff["se"],
            ci_low_2sls=eff["ci"][0], ci_high_2sls=eff["ci"][1],
        )
    diagnostics["best_candidate"] = best.candidate.model_dump()
    return FamilyResult(
        family="rdd", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
