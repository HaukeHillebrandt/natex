"""Instrument family: declared instruments, selected on one half and estimated on the other."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.intake.analyst import IntakeReport
from natex.iv.pipeline import discover_instruments
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    FamilyResult,
    is_finite,
    first_outcome_guess,
    numeric_columns,
)
from natex.survey.registry import DeclaredInputs, FAMILIES


def run_iv(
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
    treatment = next(
        (g.column for g in intake.understanding.treatments if g.column in df.columns),
        None,
    )
    if treatment is None:
        if not intake.profile.treatment_candidates:
            raise ValueError("no treatment candidate available for the iv family")
        treatment = intake.profile.treatment_candidates[0]

    dropped: dict[str, str] = {}
    pool: list[str] = []
    for col in declared.instruments:
        if col not in df.columns:
            dropped[col] = "not in the dataset"
        elif col not in numeric:
            dropped[col] = "not numeric"
        elif col == treatment:
            dropped[col] = "is the treatment column"
        else:
            pool.append(col)
    if not pool:
        reason = (
            "no usable declared instrument column ("
            + "; ".join(f"{c}: {r}" for c, r in dropped.items()) + ")"
        )
        return FamilyResult(
            family="iv", status="needs_input", reason=reason,
            diagnostics={"caveats": [FAMILIES["iv"].caveat],
                         "dropped_instruments": dropped},
        )
    outcome = first_outcome_guess(intake, df, exclude={treatment, *pool}, declared=declared)

    res = discover_instruments(
        df, treatment, pool, outcome=outcome, honest=True, rng=fam_rng
    )
    search, est = res.search, res.estimate
    diagnostics = {
        "caveats": [FAMILIES["iv"].caveat],
        "honest_split": (
            f"instruments selected on a {res.n_discovery}-row discovery half and "
            f"estimated on a held-out {res.n_estimation}-row half"
        ),
        "treatment": treatment, "outcome": outcome, "pool": pool,
        "selected": list(search.selected),
        "first_stage_F_discovery": search.first_stage_F,
        "partial_r2_discovery": search.partial_r2,
    }
    if dropped:
        diagnostics["dropped_instruments"] = dropped
    key_numbers: dict = {
        "n_selected": len(search.selected),
        "first_stage_F": est.first_stage_F if est is not None else search.first_stage_F,
        "partial_r2": est.partial_r2 if est is not None else search.partial_r2,
        "n_discovery": res.n_discovery, "n_estimation": res.n_estimation,
    }
    if est is not None:
        key_numbers.update(
            tau=est.tau, se=est.se, ci_low=est.ci[0], ci_high=est.ci[1],
            j_p=est.j_p, ar_kind=est.ar_kind,
        )
        if est.ar_ci is not None:
            key_numbers.update(ar_ci_low=est.ar_ci[0], ar_ci_high=est.ar_ci[1])
        # Figure payload (task 7): forest of the 2SLS row (+ finite AR interval).
        artifacts["estimate"] = est

    if not search.selected:
        status, reason = "null", "no instrument selected from the declared pool"
    elif search.weak or (est is not None and est.weak_instrument):
        # audit 10: first-stage relevance is measured, never assumed — a weak
        # first stage on EITHER half demotes the family.
        weak_f = search.first_stage_F if search.weak else est.first_stage_F
        half = "discovery" if search.weak else "estimation"
        status = "null"
        if is_finite(weak_f):
            reason = (
                f"weak first stage (F={weak_f:.1f} on the {half} half) — "
                "instrument relevance not established (audit 10)"
            )
        else:
            reason = (
                f"first-stage F unavailable on the {half} half — "
                "instrument relevance not established (audit 10)"
            )
    else:
        f_used = key_numbers["first_stage_F"]
        tail = (
            " (selection only — no outcome column identified)"
            if est is None else " on the held-out estimation half"
        )
        status = "credible"
        reason = (
            f"{len(search.selected)} instrument(s) selected with "
            f"first-stage F={f_used:.1f}{tail}"
        )
    return FamilyResult(
        family="iv", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
        no_figure_reason=(
            "no figure: selection-only run (no outcome column)"
            if outcome is None else None
        ),
    )
