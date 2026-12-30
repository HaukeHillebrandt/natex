"""Kink family: slope changes at declared cutoffs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.intake.analyst import IntakeReport
from natex.kink import placebo_calibrated_p, placebo_kinks, regression_kink, sensitivity_grid
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    MIN_PLACEBO_CUTOFFS,
    NO_OUTCOME_REASON,
    PLACEBO_GRID_TARGET,
    first_outcome_guess,
    holm,
    numeric_columns,
    time_like_columns,
    two_sided_p,
)
from natex.survey.registry import DeclaredInputs, FAMILIES


_CALENDAR_KINK_CAVEAT = (
    "the running variable {col!r} is calendar time: this kink is a before/after "
    "slope contrast gated on the placebo-calibrated p over shifted cutoffs — the "
    "nominal HC1 p is oversized on serially correlated series (issue #51) and is "
    "reported for reference only; composition and anticipation caveats apply, "
    "not a density test (audit 18)"
)


def _placebo_cutoff_grid(
    r: np.ndarray, cutoff: float, bandwidth: float,
    n_target: int = PLACEBO_GRID_TARGET, exclusion_frac: float = 0.25,
) -> list[float]:
    """Shifted placebo cutoffs for one declared cutoff: distinct running values
    inside the central 10–90% of the support, excluding a quarter-bandwidth
    around the true cutoff (placebos must sit away from the hypothesized
    kink), thinned evenly to at most ``n_target``. Distinct values only —
    two cutoffs between the same observations would be one placebo twice."""
    finite = r[np.isfinite(r)]
    if finite.size == 0:
        return []
    lo, hi = np.quantile(finite, (0.1, 0.9))
    values = np.unique(finite)
    keep = (values >= lo) & (values <= hi) & (np.abs(values - cutoff) > exclusion_frac * bandwidth)
    inside = values[keep]
    if inside.size > n_target:
        idx = np.unique(np.linspace(0, inside.size - 1, n_target).round().astype(int))
        inside = inside[idx]
    return [float(v) for v in inside]


def run_kink(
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
    caveats = [FAMILIES["kink"].caveat]
    skipped: dict[str, str] = {}  # per-cutoff recorded reasons (plan task 6)
    used_cutoffs: dict[str, float] = {}
    per_cutoff: dict[str, dict] = {}
    sensitivity: dict[str, list[dict]] = {}
    sensitivity_errors: dict[str, str] = {}
    p_values: dict[str, float] = {}
    saw_no_outcome = False

    for col, cuts in declared.cutoffs.items():
        if col not in df.columns:
            skipped[col] = f"cutoff column {col!r} not in the dataset"
            continue
        if col not in numeric:
            skipped[col] = f"cutoff column {col!r} is not numeric"
            continue
        outcome = first_outcome_guess(intake, df, exclude={col}, declared=declared)
        if outcome is None:
            saw_no_outcome = True
            skipped[col] = NO_OUTCOME_REASON
            continue
        r = df[col].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        for cut in cuts:
            c = float(cut)
            # Issue #48: several cutoffs may share one column; results keep
            # the bare column key for the single-declaration case and
            # qualify as ``col=value`` only under multiplicity.
            key = col if len(cuts) == 1 else f"{col}={c:g}"
            # Documented default with NO optimality claim: the median absolute
            # distance to the cutoff puts about half the sample in-window.
            bw = float(np.nanquantile(np.abs(r - c), 0.5))
            if not (np.isfinite(bw) and bw > 0.0):
                skipped[key] = (
                    "default bandwidth (median |running - cutoff|) is not finite and positive"
                )
                continue
            try:
                est = regression_kink(y, r, policy_kink=1.0, cutoff=c, bandwidth=bw)
            except (ValueError, np.linalg.LinAlgError) as exc:
                skipped[key] = f"kink fit failed: {exc}"
                continue
            used_cutoffs[key] = c
            # With policy_kink=1, tau IS the reduced-form outcome slope kink
            # (right-minus-left, kink-card convention).
            nominal_p = two_sided_p(est.tau, est.se)
            per_cutoff[key] = {
                "cutoff": c, "outcome": outcome, "tau": est.tau, "se": est.se,
                "ci": list(est.ci), "bandwidth": bw, "n_used": est.n_used,
                "p_value": nominal_p, "nominal_p": nominal_p, "inference": "nominal_hc1",
            }
            if col in time_like:
                # Calendar time: the gate is the placebo-calibrated p over
                # shifted cutoffs (kink method card); HC1 is nominal only.
                grid_cutoffs = _placebo_cutoff_grid(r, c, bw)
                calibrated = float("nan")
                n_placebos, floor, size = 0, float("nan"), float("nan")
                if grid_cutoffs:
                    try:
                        grid = placebo_kinks(y, r, grid_cutoffs, bandwidth=bw)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        per_cutoff[key]["placebo_error"] = str(exc)
                    else:
                        n_placebos = grid.n_evaluated
                        floor, size = grid.min_attainable_p, grid.empirical_size
                        if n_placebos >= MIN_PLACEBO_CUTOFFS:
                            calibrated = placebo_calibrated_p(est, grid)
                per_cutoff[key].update({
                    "inference": "placebo_calibrated",
                    "p_value": calibrated,
                    "placebo_calibrated_p": calibrated,
                    "n_placebos": n_placebos,
                    "min_attainable_p": floor,
                    "placebo_rejection_rate": size,  # empirical size at nominal ALPHA
                })
                if n_placebos < MIN_PLACEBO_CUTOFFS:
                    per_cutoff[key]["inference_note"] = (
                        f"only {n_placebos} usable placebo cutoff positions: the calibrated "
                        f"floor 1/(n+1) sits above {ALPHA}, so this cutoff is not gateable"
                    )
                p_values[key] = calibrated
            else:
                p_values[key] = nominal_p
            # Figure payload (task 7): kink_fit_plot per usable cutoff.
            artifacts.setdefault("cutoffs", []).append({
                "key": key, "column": col, "running": r, "outcome_values": y, "cutoff": c,
                "bandwidth": bw, "estimate": est,
            })
            bws = [0.5 * bw, bw, 2.0 * bw]
            try:
                grid = sensitivity_grid(y, r, bandwidths=bws, policy_kink=1.0, cutoff=c)
                sensitivity[key] = [
                    {"bandwidth": h, "tau": g.tau, "se": g.se}
                    for h, g in zip(bws, grid, strict=True)
                ]
            except (ValueError, np.linalg.LinAlgError) as exc:
                sensitivity_errors[key] = str(exc)
        if col in time_like:
            caveats.append(_CALENDAR_KINK_CAVEAT.format(col=col))

    # Issue #52: the survey kink pools ALL rows — with a binary group column
    # in the data, a treated-vs-control (group DiK) contrast is out of its
    # vocabulary, and a pooled null must say so instead of implying it.
    group_columns = [
        c for c in intake.profile.treatment_candidates if c in df.columns
    ]
    if group_columns and per_cutoff:
        caveats.append(
            f"binary group column(s) {group_columns} present: the pooled survey kink "
            "cannot express a group (difference-in-kinks) contrast, so a pooled null "
            "does not rule out a group-specific kink — run "
            "natex kink --design dik --group <col> for that contrast"
        )

    diagnostics = {
        "caveats": caveats, "cutoffs": used_cutoffs, "per_cutoff": per_cutoff,
        "sensitivity": sensitivity,
    }
    if skipped:
        diagnostics["skipped_cutoffs"] = skipped
    if sensitivity_errors:
        diagnostics["sensitivity_errors"] = sensitivity_errors

    if not per_cutoff:
        reason = NO_OUTCOME_REASON if saw_no_outcome else (
            "no usable declared cutoff ("
            + "; ".join(f"{c}: {r}" for c, r in skipped.items()) + ")"
        )
        return FamilyResult(
            family="kink", status="needs_input", reason=reason,
            diagnostics=diagnostics,
        )

    p_holm, min_holm = holm(p_values)
    diagnostics["p_holm"] = p_holm
    m = len(p_values)
    calibrated_keys = [k for k, d in per_cutoff.items() if d["inference"] == "placebo_calibrated"]
    label = "placebo-calibrated kink p" if calibrated_keys else "kink p"
    floored = {
        k: per_cutoff[k]["n_placebos"]
        for k in calibrated_keys
        if per_cutoff[k]["n_placebos"] < MIN_PLACEBO_CUTOFFS
    }
    if not np.isfinite(min_holm):
        status = "inconclusive"
        if floored:
            detail = ", ".join(f"{k}: {n}" for k, n in floored.items())
            reason = (
                "calendar-time kink not gateable: too few placebo cutoff positions for a "
                f"placebo-calibrated p at or below {ALPHA} ({detail}; {MIN_PLACEBO_CUTOFFS} "
                "needed) — the nominal HC1 p is not trusted on a calendar-time running variable"
            )
        else:
            reason = "kink fits degenerate — no finite kink p-value at any declared cutoff"
    elif min_holm <= ALPHA:
        status = "credible"
        reason = (
            f"min Holm-adjusted {label}={min_holm:.3g} at or below {ALPHA} "
            f"across {m} declared cutoff(s)"
        )
    else:
        status = "null"
        reason = (
            f"min Holm-adjusted {label}={min_holm:.2f} above {ALPHA} "
            f"across {m} declared cutoff(s)"
        )
        if group_columns:
            reason += " (pooled across groups; a group-DiK contrast is not expressible here)"
    first = per_cutoff[next(iter(per_cutoff))]
    key_numbers = {
        "tau": first["tau"], "se": first["se"],
        "ci_low": first["ci"][0], "ci_high": first["ci"][1],
        "bandwidth": first["bandwidth"], "n_used": first["n_used"],
        "p_value": first["p_value"], "min_holm_p": min_holm,
    }
    if first["inference"] == "placebo_calibrated":
        key_numbers.update(
            nominal_p=first["nominal_p"],
            placebo_calibrated_p=first["placebo_calibrated_p"],
            n_placebos=first["n_placebos"],
        )
    return FamilyResult(
        family="kink", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
