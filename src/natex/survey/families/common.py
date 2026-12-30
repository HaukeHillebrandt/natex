"""Shared parts of the family runners: the result type, verdict levels and role helpers."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from natex.discover import DiscoverReport
from natex.intake.analyst import IntakeReport, outcome_candidates
from natex.intake.profiler import mechanical_step_column
from natex.survey.registry import DeclaredInputs
from natex.validate.placebo import _holm


ALPHA = 0.05  # verdict gate for scan/kink/bunching p-values
# sc placebo gate: the in-space +1-rank test has granularity 1/(n_used+1), so
# 0.05 is often unattainable with few donors — documented coarser gate.
SC_ALPHA = 0.10
# Calendar-time kinks are gated on the placebo-calibrated p (kink method
# card, "Time as the running variable"): with N shifted cutoffs the smallest
# attainable p is 1/(N+1), so fewer than 19 positions cannot clear ALPHA.
MIN_PLACEBO_CUTOFFS = 19
PLACEBO_GRID_TARGET = 49  # at most this many shifted cutoffs per declared cutoff


# What a verdict means, for every family alike. Two questions are kept apart: is there a
# usable natural experiment, and did an outcome move?
STATUSES = {
    "credible": "a usable natural experiment, and an outcome that clearly moved",
    "design": "a usable natural experiment, but no measured outcome clearly moved",
    "null": "tested: no usable natural experiment here, or a check speaks against it",
    "inconclusive": "could not be tested properly, so this says nothing either way",
    "needs_input": "has to be told where to look",
    "skipped": "does not fit this table",
    "failed": "stopped with an error",
}


@dataclass
class FamilyResult:
    family: str
    status: str  # one of STATUSES
    reason: str  # one sentence, always set
    applicability: dict = field(default_factory=dict)  # FamilyPlan serialized
    key_numbers: dict = field(default_factory=dict)  # flat name->number (NaN -> null)
    diagnostics: dict = field(default_factory=dict)  # extras incl. attached caveats
    figures: dict[str, str] = field(default_factory=dict)  # name -> out_dir-relative posix path
    no_figure_reason: str | None = None  # set whenever figures are absent or incomplete
    details_path: str | None = None  # families/<name>.json relative to out_dir
    error: str | None = None  # verbatim str(exc) when status == "failed"


def is_finite(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def first_candidate_index(intake: IntakeReport, design: str) -> int | None:
    ranked = intake.search_plan.ranked()
    return next((i for i, c in enumerate(ranked) if c.design == design), None)


def outcome_role_columns(intake: IntakeReport) -> set[str]:
    """Every known outcome-roled column (understanding guesses + prep roles)."""
    roles = {col for col, role in intake.prep_plan.column_roles.items() if role == "outcome"}
    return roles | {g.column for g in intake.understanding.outcomes}


def scanless_result(family: str, rep: DiscoverReport, diagnostics: dict) -> FamilyResult:
    """No scanned config: failed with the first config error verbatim, unless
    every enumerated config was invalid — then inconclusive (nothing was
    tested, so there is no null result to report) with a coverage reason."""
    searched = rep.searched
    first_error = next(
        (r.error for r in rep.configs if r.status == "failed" and r.error), None
    )
    if first_error is not None:
        return FamilyResult(
            family=family, status="failed",
            reason=f"no {family} configuration scanned — first config error recorded",
            diagnostics=diagnostics, error=first_error,
        )
    reason = (
        f"no {family} configuration could be scanned "
        f"({searched['n_invalid']} invalid of {searched['n_total']} enumerated)"
    )
    return FamilyResult(
        family=family, status="inconclusive", reason=reason, diagnostics=diagnostics,
        no_figure_reason=f"no figure: no {family} configuration scanned",
    )


def outcome_columns(
    intake: IntakeReport,
    df: pd.DataFrame,
    declared: DeclaredInputs | None = None,
    exclude: Collection[str] = (),
) -> list[str]:
    """Every outcome to test, never just the first: the declared ones, else all candidates.

    Candidates are the outcomes that the preparation plan names, then the analyst's
    guesses that survive the issue-#52 role bans (no clock, no id, no counter,
    not the declared time or unit), then the 0/1 columns, since employment or
    mortality is an outcome as much as it is a possible treatment. ``exclude``
    names the columns that already have a role in the design at hand: its
    treatment, running variable or instruments.
    """
    if declared is not None and declared.outcomes:
        return [c for c in declared.outcomes if c not in exclude]
    roles = () if declared is None else (declared.time, declared.unit, declared.treatment)
    found = outcome_candidates(intake.profile, intake.understanding, df, extra_banned=roles,
                               roles=intake.prep_plan.column_roles)
    flags = [c for c in intake.profile.treatment_candidates
             if c in df.columns and c not in found and c not in roles]
    return [c for c in (*found, *flags) if c not in exclude]


def treatment_columns(
    intake: IntakeReport,
    df: pd.DataFrame,
    declared: DeclaredInputs | None = None,
    exclude: Collection[str] = (),
) -> list[str]:
    """Every treatment to try: the declared one, else the guesses, then all 0/1 columns and
    the single values of categories, whether or not an analyst thought of them."""
    if declared is not None and declared.treatment is not None:
        return [declared.treatment]
    p = intake.profile
    guesses = [c for g in intake.understanding.treatments for c in p.stands_for(g.column)]
    both = dict.fromkeys((*guesses, *p.treatment_candidates, *p.level_candidates))
    return [c for c in both if c in df.columns and c not in exclude]


def declared_outcomes(intake: IntakeReport) -> set[str]:
    """Prep-plan-declared outcome columns: the only outcomes reserved from
    the forcing space (a search-plan candidate's outcome is a guess)."""
    return intake.known_outcomes()


NO_OUTCOME_REASON = "no numeric outcome column identified"


# audit 18: McCrary/density on calendar time is information-free when record
# times are design-determined; composition/anticipation carry the burden.
AUDIT18_CAVEAT = (
    "a density test on the calendar-time column {col!r} is information-free when "
    "record times are design-determined (audit 18); composition and anticipation "
    "checks are the informative diagnostics"
)


def numeric_columns(intake: IntakeReport) -> set[str]:
    return {c.name for c in intake.profile.columns if c.is_numeric}


def time_like_columns(intake: IntakeReport) -> set[str]:
    return {c.name for c in intake.profile.columns if c.is_time_like}


def first_outcome_guess(
    intake: IntakeReport,
    df: pd.DataFrame,
    exclude: set[str],
    declared: DeclaredInputs | None = None,
) -> str | None:
    """First Understanding outcome guess that exists, is numeric, and is not excluded.

    Issue #52 hygiene: design and bookkeeping columns are never auto-assigned
    as outcomes — the declared time and unit, profiled panel unit/time
    columns, proposed did-structure unit/time columns, time-like columns, and
    monotone integer counters are all banned. An analyst can still study such
    a column deliberately through the dedicated CLIs; the survey's automatic
    role assignment must not.
    """
    numeric = numeric_columns(intake)
    banned = set(exclude) | time_like_columns(intake)
    if declared is not None:
        banned |= {c for c in (declared.time, declared.unit) if c is not None}
    for unit_col, time_col in intake.profile.panel_candidates:
        banned |= {unit_col, time_col}
    for structure in intake.understanding.did_structures:
        banned |= {structure.unit, structure.time}
    banned |= {
        c.name
        for c in intake.profile.columns
        if c.is_monotone and str(c.dtype).lower().startswith(("int", "uint"))
    }
    return next(
        (g.column for g in intake.understanding.outcomes
         if g.column not in banned and g.column in df.columns and g.column in numeric),
        None,
    )


def mechanical_step(
    df: pd.DataFrame,
    treatment: str,
    declared: DeclaredInputs | None,
    intake: IntakeReport,
) -> str | None:
    """First time column in which ``treatment`` is a global deterministic
    monotone 0/1 step, or None (issue #52).

    Such a treatment IS the design's own adoption boundary: any scan
    "discovery" of it re-finds the construction, not a natural experiment.
    Staggered (unit-specific) adoption is deliberately NOT flagged — the
    per-time treated share is then strictly between 0 and 1.
    """
    candidates = time_like_columns(intake)
    if declared is not None and declared.time is not None:
        candidates = candidates | {declared.time}
    return mechanical_step_column(df, treatment, candidates)


def two_sided_p(tau: float, se: float) -> float:
    """Normal two-sided p for tau/se; NaN — never 0.0 — when undefined."""
    if not (np.isfinite(tau) and np.isfinite(se)) or se <= 0.0:
        return float("nan")
    return float(2.0 * stats.norm.sf(abs(tau / se)))


def nanmean(a) -> float:
    """Mean over finite entries; NaN (never 0.0, never a warning) when none."""
    arr = np.asarray(a, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def holm(p_values: dict[str, float]) -> tuple[dict[str, float], float]:
    """Holm-adjust the vector; return (adjusted dict, min finite adjusted p or NaN)."""
    p_holm = _holm(p_values)
    usable = [v for v in p_holm.values() if np.isfinite(v)]
    return p_holm, (min(usable) if usable else float("nan"))
