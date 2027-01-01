"""Shared parts of the family runners: the result type, verdict levels and role helpers."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from natex.data.levels import other_values, same_category
from natex.intake.analyst import IntakeReport, outcome_candidates
from natex.intake.profiler import mechanical_step_column
from natex.survey.registry import DeclaredInputs
from natex.validate.placebo import _holm
from natex.words import format_number


ALPHA = 0.05  # verdict gate for scan/kink/bunching p-values
# sc placebo gate: the in-space +1-rank test has granularity 1/(n_used+1), so
# 0.05 is often unattainable with few donors — documented coarser gate.
SC_ALPHA = 0.10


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


def first_candidate_index(intake: IntakeReport, design: str) -> int | None:
    ranked = intake.search_plan.ranked()
    return next((i for i, c in enumerate(ranked) if c.design == design), None)


def size_text(x: float, yes_no: bool, unit: str = " percentage points") -> str:
    """The size of a change in words. A yes/no column changes by percentage points, of which more
    than two digits say nothing."""
    return format_number(float(f"{100 * x:.2g}")) + unit if yes_no else format_number(x)


def codes(columns: Iterable[str], read_as: Mapping[str, str]) -> list[str]:
    """Which number counts as yes in the columns that hold two others than 0 and 1.

    Surveys often write 1 for yes and 2 for no. Read as 0 and 1, the effect "of the course" is
    then the effect of having none.
    """
    pairs = {c: found.groups() for c in columns if (
        found := re.fullmatch(r"(\S+) counts as 1, (\S+) as 0", read_as.get(c, "")))}
    return [f"In {', '.join(c for c, pair in pairs.items() if pair == (one, zero))} the value "
            f"{one} counts as yes and {zero} as no." for one, zero in dict.fromkeys(pairs.values())]


def with_codes(reason: str, read_as: Mapping[str, str]) -> str:
    """The reason, and how the columns that it names are coded."""
    named = [c for c in read_as if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", reason)]
    return " ".join([reason, *codes(named, read_as)])


def _with_other_values(names: Collection[str], df: pd.DataFrame) -> set[str]:
    """Columns that have a role already, and the other columns of the same category."""
    return set(names).union(*(other_values(df, c) for c in names))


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
    treatment, running variable or instruments, each with all that spells the same.
    """
    exclude = same_category(set(exclude) - {None}, df.columns)
    if declared is not None and declared.outcomes:
        return [c for c in declared.outcomes if c not in exclude]
    exclude = _with_other_values(exclude, df)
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
    exclude = _with_other_values(same_category(exclude, df.columns), df)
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
    candidates = intake.profile.times()
    if declared is not None and declared.time is not None:
        candidates = candidates | {declared.time}
    return mechanical_step_column(df, treatment, candidates)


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
