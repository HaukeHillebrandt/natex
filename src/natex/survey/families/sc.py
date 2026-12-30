"""Synthetic-control family: one treated unit against a weighted donor pool."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.intake.analyst import IntakeReport
from natex.iv.donors import sc_placebo_test, select_donors, unit_time_matrix
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    FamilyResult,
    SC_ALPHA,
    NO_OUTCOME_REASON,
    is_finite,
    first_outcome_guess,
)
from natex.survey.registry import DeclaredInputs, FAMILIES


def run_sc(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    profile = intake.profile
    panel = profile.panel_candidates[0] if profile.panel_candidates else (None, None)
    unit = declared.unit or panel[0]
    time = declared.time or panel[1]
    if unit is None or time is None:
        raise ValueError("no panel structure (unit, time) declared or profiled for sc")
    outcome = first_outcome_guess(
        intake, df, exclude={unit, time, *profile.treatment_candidates}, declared=declared
    )
    diagnostics: dict = {
        "caveats": [FAMILIES["sc"].caveat], "unit": unit, "time": time,
        "outcome": outcome,
    }
    if outcome is None:
        return FamilyResult(
            family="sc", status="needs_input", reason=NO_OUTCOME_REASON,
            diagnostics=diagnostics,
        )
    Y, units, times = unit_time_matrix(df, unit, time, outcome)

    treated = declared.treated_unit
    t0 = declared.t0
    if treated is None or t0 is None:
        tcol = next((c for c in profile.treatment_candidates if c in df.columns), None)
        if tcol is None:
            return FamilyResult(
                family="sc", status="needs_input",
                reason=(
                    "could not identify a treated unit (no binary treatment column "
                    "profiled); provide treated_unit/t0 via guidance"
                ),
                diagnostics=diagnostics,
            )
        t_on = df[tcol].to_numpy(dtype=float) == 1.0
        if treated is None:
            ever = pd.unique(df.loc[t_on, unit])  # per-unit ever-treated set
            if len(ever) == 0:
                return FamilyResult(
                    family="sc", status="needs_input",
                    reason=(
                        f"could not identify a treated unit from {tcol!r} "
                        "(no row has value 1); provide treated_unit/t0 via guidance"
                    ),
                    diagnostics=diagnostics,
                )
            if len(ever) > 1:
                # Issue #50: a treated indicator marking several units is a
                # legitimate design — aggregate the ever-treated units into
                # one treated series (mean by time) instead of refusing.
                treated_units = [str(u) for u in ever]
                mask = np.isin(units, ever)
                block = Y[mask]
                finite = np.isfinite(block)
                counts = finite.sum(axis=0)
                sums = np.where(finite, block, 0.0).sum(axis=0)
                aggregate_row = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
                treated = f"aggregate({len(treated_units)} treated units)"
                Y = np.vstack([Y[~mask], aggregate_row])
                units = np.append(units[~mask], treated)
                adoption = sorted(
                    float(df.loc[t_on & (df[unit] == u), time].min()) for u in ever
                )
                diagnostics["treated_units_aggregated"] = treated_units
                diagnostics["treated_adoption_times"] = adoption
                caveat = (
                    f"multi-treated aggregate: {treated_units} pooled as the per-time "
                    "mean outcome; unit-level effect heterogeneity is not identified"
                )
                if len(set(adoption)) > 1:
                    caveat += (
                        f"; adoption is staggered ({adoption}) and t0 uses the "
                        "earliest adoption"
                    )
                diagnostics["caveats"].append(caveat)
            else:
                treated = ever[0]
        if t0 is None:
            t0 = float(df.loc[t_on, time].min())  # min(time where T == 1)
    t0 = float(t0)
    diagnostics["treated_unit"] = treated
    diagnostics["t0"] = t0

    sel = select_donors(Y, units, times, treated, t0)
    if "failure" in sel.extras:
        failure = str(sel.extras["failure"])
        return FamilyResult(
            family="sc", status="failed", reason=failure, error=failure,
            diagnostics=diagnostics,
        )
    treated = sel.treated_unit
    diagnostics["treated_unit"] = treated
    # Figure payload (task 7): per-period treated-minus-synthetic gap.
    artifacts.update(times=sel.times, gaps=sel.effect_by_time, t0=t0)
    rep = sc_placebo_test(Y, units, times, treated, t0)
    diagnostics["n_skipped_placebos"] = rep.n_skipped
    key_numbers = {
        "att_post": sel.att_post, "pre_rmspe": sel.pre_rmspe,
        "post_rmspe": sel.post_rmspe, "ratio_treated": rep.ratio_treated,
        "p_value": rep.p_value, "n_donors": len(sel.donors),
        "n_placebos": len(rep.ratios),
    }
    p = rep.p_value  # audit 5: the +1-rank RMSPE-ratio p, verbatim
    if not is_finite(p):
        status, reason = (
            "inconclusive",
            "too few usable placebos (<5) for the RMSPE-ratio placebo test — not tested",
        )
    elif p <= SC_ALPHA:
        status = "credible"
        reason = f"in-space placebo RMSPE-ratio p={p:.3f} at or below {SC_ALPHA}"
    else:
        status = "null"
        reason = f"in-space placebo RMSPE-ratio p={p:.2f} above {SC_ALPHA}"
    return FamilyResult(
        family="sc", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
