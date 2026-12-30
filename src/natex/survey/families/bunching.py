"""Bunching family: density breaks at declared thresholds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    AUDIT18_CAVEAT,
    holm,
    numeric_columns,
    time_like_columns,
)
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.validate.density import binned_poisson_jump


def run_bunching(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    numeric = numeric_columns(intake)
    time_like = time_like_columns(intake)
    caveats = [FAMILIES["bunching"].caveat]
    skipped: dict[str, str] = {}
    per_threshold: dict[str, dict] = {}
    p_values: dict[str, float] = {}

    for col, thrs in declared.thresholds.items():
        if col not in df.columns:
            skipped[col] = f"threshold column {col!r} not in the dataset"
            continue
        if col not in numeric:
            skipped[col] = f"threshold column {col!r} is not numeric"
            continue
        for thr in thrs:
            t = float(thr)
            # Issue #48 key convention: bare column when one declared value,
            # ``col=value`` under multiplicity.
            key = col if len(thrs) == 1 else f"{col}={t:g}"
            s = df[col].to_numpy(dtype=float) - t
            # drops non-finite s itself; issue #42: an analyst-declared window
            # restricts the fit to |s| <= window (local jump, not full support)
            rep = binned_poisson_jump(s, window=declared.bunching_window)
            p_values[key] = rep.p_value
            per_threshold[key] = {
                "threshold": t, "p_value": rep.p_value, "theta": rep.theta,
                "se": rep.se, "window": declared.bunching_window,
                "n_finite": int(np.isfinite(s).sum()),
                # issue #44 audit trail: side counts and the refusal reason
                "n_left": rep.n_left, "n_right": rep.n_right, "note": rep.note,
            }
            # Figure payload (task 7): bunching_hist per usable threshold.
            artifacts.setdefault("thresholds", []).append({
                "key": key, "column": col, "values": df[col].to_numpy(dtype=float),
                "threshold": t, "p_value": rep.p_value,
            })
        if col in time_like:
            caveats.append(AUDIT18_CAVEAT.format(col=col))

    diagnostics: dict = {"caveats": caveats, "per_threshold": per_threshold}
    if skipped:
        diagnostics["skipped_thresholds"] = skipped
    if not per_threshold:
        reason = (
            "no usable declared threshold ("
            + "; ".join(f"{c}: {r}" for c, r in skipped.items()) + ")"
        )
        return FamilyResult(
            family="bunching", status="needs_input", reason=reason,
            diagnostics=diagnostics,
        )

    p_holm, min_holm = holm(p_values)
    diagnostics["p_holm"] = p_holm
    if not np.isfinite(min_holm):
        status = "inconclusive"
        reason = "density fits degenerate at every declared threshold"
    elif min_holm <= ALPHA:
        status = "credible"
        reason = (
            "density discontinuity at a declared threshold — bunching/manipulation "
            f"signal (min Holm-adjusted p={min_holm:.3g})"
        )
    else:
        status = "null"
        reason = (
            "no density discontinuity at the declared threshold(s) "
            f"(min Holm-adjusted p={min_holm:.2f})"
        )
    first = per_threshold[next(iter(per_threshold))]
    key_numbers = {
        "p_value": first["p_value"], "theta": first["theta"],
        "n_finite": first["n_finite"], "min_holm_p": min_holm,
    }
    return FamilyResult(
        family="bunching", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
