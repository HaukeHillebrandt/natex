"""Per-family applicability: content-blind heuristics + advisory analyst pass.

:func:`heuristic_applicability` is a pure function of the intake profile, an
optional declared :class:`DatasetSpec`, and user-declared inputs: no rng, no
I/O, no DataFrame parameter — CONTENT-BLIND by construction. Always returns
all seven families in :data:`FAMILY_ORDER`.

:func:`resolve_applicability` layers the optional ``method_applicability``
guidance task on top: the analyst may override heuristics BOTH ways, every
override is recorded (``heuristic_said`` vs ``analyst_said`` + reason), and
analyst proposals feed config (cutoffs, instruments, thresholds, treated
unit) — never statistics.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from natex.data.parse import read_value
from natex.data.spec import DatasetSpec

# Uniform fallback policy, SAME exception tuple as intake.analyst: backend
# transport/timeout failures and JSON/schema violations fall back to
# heuristics — never a crash, never a bare except.
from natex.intake.analyst import _FALLBACK_EXCEPTIONS
from natex.intake.profiler import IntakeProfile, no_running_variable, no_treatment
from natex.jsonutil import jsonable
from natex.llm import GuidanceBackend, GuidanceRequest
from natex.survey.registry import FAMILIES, DeclaredInputs, Requirement


@dataclass
class FamilyVerdict:
    family: str
    status: str  # "applicable" | "inapplicable" | "needs_input"
    reason: str  # "all requirements met", else what is missing (see _missing)
    unmet: list[str]  # unmet requirement keys, registry order


def _example(p: IntakeProfile) -> str:
    """A number of this table, to show what an option could name."""
    clocks = {c.name for c in p.columns if c.is_time_like}
    names = sorted(p.forcing_candidates, key=lambda c: c in clocks)
    return f", for example in {names[0]}" if names else ""


def _no_clock(p: IntakeProfile, d: DeclaredInputs) -> str:
    return ", but no column tells the time (--time COL names one)"


# What this table has instead of what is needed, and what to do about it. The sentence
# starts with "needs" and the description of the requirement.
_INSTEAD: dict[str, Callable[[IntakeProfile, DeclaredInputs], str]] = {
    "min_rows": lambda p, d: f", but the table has {p.n_rows}",
    "needs_binary_treatment": lambda p, d: (
        f", but {no_treatment(p)}. natex sweep needs no treatment"),
    "needs_numeric_forcing": lambda p, d: f", but {no_running_variable(p)}",
    "needs_time": _no_clock,
    "needs_declared_cutoff": lambda p, d: (
        f" and tests what changes there{_example(p)}. natex sweep searches all positions for "
        "jumps and kinks"),
    "needs_declared_threshold": lambda p, d: (
        f" and tests whether rows pile up there{_example(p)}. natex sweep tries all round values "
        "and looks for jumps in the number of rows everywhere"),
    "needs_candidate_instruments": lambda p, d: (
        ": a column that changes who gets the treatment and has no other way to the outcome, such "
        "as a lottery. No table can tell which column that is"),
}


def _missing(r: Requirement, p: IntakeProfile, d: DeclaredInputs) -> str:
    """One sentence on a requirement that is not met: what is missing, what comes closest
    in this table, and which option or command helps."""
    instead = _INSTEAD.get(r.key)
    return f"needs {r.description}{instead(p, d) if instead else ''}"


def heuristic_applicability(
    profile: IntakeProfile,
    spec: DatasetSpec | None,
    declared: DeclaredInputs,
) -> dict[str, FamilyVerdict]:
    """Evaluate every registry requirement; all requirements met -> ``applicable``.

    Otherwise: every unmet requirement ``user_suppliable`` -> ``needs_input``,
    else ``inapplicable``. The reason has one sentence per unmet requirement, in
    registry order (deterministic).
    """
    verdicts: dict[str, FamilyVerdict] = {}
    for name, family in FAMILIES.items():  # insertion order == FAMILY_ORDER
        unmet = [r for r in family.requirements if not r.check(profile, spec, declared)]
        if not unmet:
            verdicts[name] = FamilyVerdict(
                family=name, status="applicable", reason="all requirements met", unmet=[]
            )
            continue
        status = "needs_input" if all(r.user_suppliable for r in unmet) else "inapplicable"
        first, *more = (_missing(r, profile, declared) for r in unmet)
        verdicts[name] = FamilyVerdict(
            family=name,
            status=status,
            reason=". ".join([first, *(s[0].upper() + s[1:] for s in more)]),
            unmet=[r.key for r in unmet],
        )
    return verdicts


# ---------------------------------------------------------------------------
# method_applicability response models. Schema-safe by construction: NO dict
# fields (llm/api._make_strict sets additionalProperties: false on every
# object node, which would destroy a dict[str, Model] field) and NO pydantic
# field constraints (_strict_schema strips them) — lists of keyed submodels.
# ---------------------------------------------------------------------------


class ConfigValueHint(BaseModel):
    """One column=value proposal; cutoffs and thresholds share this shape."""

    column: str
    value: float | str  # a number, or a date such as "2022-11-30"


class ConfigHints(BaseModel):
    """Analyst config proposals — feed configuration ONLY, never statistics."""

    model_config = ConfigDict(coerce_numbers_to_str=True)  # units can have numbers for names

    cutoffs: list[ConfigValueHint] = Field(default_factory=list)
    instruments: list[str] = Field(default_factory=list)
    thresholds: list[ConfigValueHint] = Field(default_factory=list)
    treated_unit: str | None = None
    t0: float | str | None = None


class FamilyDecision(BaseModel):
    """One family's analyst decision: run or not, why, and optional hints."""

    family: str
    run: bool
    reason: str = ""
    config_hints: ConfigHints = Field(default_factory=ConfigHints)


class ApplicabilityResponse(BaseModel):
    """Full ``method_applicability`` reply: one decision per family."""

    families: list[FamilyDecision]


@dataclass
class FamilyPlan:
    """Resolved per-family decision: analyst (when available) over heuristic."""

    family: str
    run: bool
    reason: str
    heuristic: FamilyVerdict
    config_hints: ConfigHints
    override: dict | None  # {"heuristic_said", "analyst_said", "reason"} when run differs
    guidance_error: str | None  # backend/parse failure -> fell back to heuristics


def _heuristic_plan(verdict: FamilyVerdict, error: str | None = None) -> FamilyPlan:
    return FamilyPlan(
        family=verdict.family,
        run=verdict.status == "applicable",
        reason=verdict.reason,
        heuristic=verdict,
        config_hints=ConfigHints(),
        override=None,
        guidance_error=error,
    )


def _clean_hints(
    hints: ConfigHints, known: set[str], numeric: set[str]
) -> tuple[ConfigHints, list[str]]:
    """Drop hints that name unknown columns, or text where a number is needed, with notes.

    An instrument may have names: which judge or office somebody drew by lot. Dates are
    read as in the tables.
    """
    notes: list[str] = []

    def _bad(kind: str, column: str) -> bool:
        if column not in known:
            notes.append(f"{kind} hint dropped: column {column!r} not in profile")
            return True
        if kind != "instrument" and column not in numeric:
            notes.append(f"{kind} hint dropped: column {column!r} is not numeric")
            return True
        return False

    def _read(kind: str, value: float | str | None) -> float | None:
        try:
            return None if value is None else read_value(value)
        except ValueError as exc:
            notes.append(f"{kind} hint dropped: {exc}")
            return None

    def _values(kind: str, hints: list[ConfigValueHint]) -> list[ConfigValueHint]:
        read = [(h.column, _read(kind, h.value)) for h in hints if not _bad(kind, h.column)]
        return [ConfigValueHint(column=c, value=v) for c, v in read if v is not None]

    return (
        ConfigHints(
            cutoffs=_values("cutoff", hints.cutoffs),
            instruments=[c for c in hints.instruments if not _bad("instrument", c)],
            thresholds=_values("threshold", hints.thresholds),
            treated_unit=hints.treated_unit,
            t0=_read("t0", hints.t0),
        ),
        notes,
    )


def _merge_declared(declared: DeclaredInputs, plans: dict[str, FamilyPlan]) -> DeclaredInputs:
    """Fold cleaned hints into the declared inputs; explicit declarations WIN.

    Several hints for one column are all kept, like several declared values.
    """
    cutoffs = dict(declared.cutoffs)
    thresholds = dict(declared.thresholds)
    instruments = list(declared.instruments)
    treated_unit = declared.treated_unit
    t0 = declared.t0
    for plan in plans.values():  # FAMILY_ORDER
        hints = plan.config_hints
        for h in hints.cutoffs:
            if h.column not in declared.cutoffs:
                cutoffs[h.column] = (*cutoffs.get(h.column, ()), h.value)
        for h in hints.thresholds:
            if h.column not in declared.thresholds:
                thresholds[h.column] = (*thresholds.get(h.column, ()), h.value)
        for col in hints.instruments:
            if col not in instruments:
                instruments.append(col)
        if treated_unit is None:
            treated_unit = hints.treated_unit
        if t0 is None:
            t0 = hints.t0
    return dataclasses.replace(
        declared,
        cutoffs=cutoffs,
        thresholds=thresholds,
        instruments=instruments,
        treated_unit=treated_unit,
        t0=t0,
    )


def _as_read(declared: DeclaredInputs, profile: IntakeProfile) -> DeclaredInputs:
    """What was declared, in terms of the table as it was read.

    202001 declared for a column of dates is January 2020. A column "arm" with the words
    treated and control is the yes/no column "arm = treated", a time column with the words
    before and after is "period = after", and a longer category named as an outcome stands
    for all its yes/no columns. A column that cannot play its part ends the survey: with
    another one in its place, the answer would be one to a question nobody asked.
    """
    columns = {c.name: c for c in profile.columns}
    clocks = {c.name for c in profile.columns if c.is_time_like}

    def read(mapping: dict) -> dict:
        return {col: [read_value(v, date=col in clocks) for v in values]
                for col, values in mapping.items()}

    def varies(role: str, name: str, least: int = 2) -> None:
        n = columns[name].n_unique if name in columns else least
        if n < least:
            raise ValueError(f"the {role} {name} has {'one' if n else 'no'} value, so there is "
                             "nothing to compare")

    def in_numbers(role: str, name: str) -> list[str]:
        varies(role, name)
        found = profile.stands_for(name)
        if found[0] in columns and not columns[found[0]].is_numeric:
            raise ValueError(f"the {role} {name} is text, and none of its values is frequent "
                             "enough to compare the rows with it to the others")
        return found

    treatment, unit, time = declared.treatment, declared.unit, declared.time
    if unit is not None:
        varies("unit", unit, least=1)
    if treatment is not None:
        treatment, *more = in_numbers("treatment", treatment)
        if more:
            raise ValueError(
                f"the treatment {declared.treatment} has "
                f"{columns[declared.treatment].n_unique} values: name the one that "
                f"counts as treated, for example {treatment!r}")
    if time is not None:
        varies("time column", time)
        time = profile.clock(time)
        if time is None:
            raise ValueError(
                f"it is not clear which value of {declared.time} comes first: write dates or "
                "numbers that count up, such as 0 for before and 1 for after")
    return dataclasses.replace(
        declared, cutoffs=read(declared.cutoffs), thresholds=read(declared.thresholds),
        treatment=treatment, time=time,
        outcomes=[c for name in declared.outcomes for c in in_numbers("outcome", name)],
    )


def resolve_applicability(
    profile: IntakeProfile,
    spec: DatasetSpec | None,
    declared: DeclaredInputs,
    guidance: GuidanceBackend | None,
    *,
    context: str | None = None,
) -> tuple[dict[str, FamilyPlan], DeclaredInputs]:
    """Heuristics -> optional one-shot method_applicability request -> merged declared inputs.

    ``guidance=None``: no request fires; ``run = (status == "applicable")``;
    overrides all None. Backend given: ONE ``GuidanceRequest`` carrying the
    profile, context, declared inputs, per-family descriptors (with per-
    requirement ``met`` flags) and the heuristic verdicts. Parse failures /
    ``_FALLBACK_EXCEPTIONS`` fall back to heuristics per family with
    ``guidance_error`` recorded. Unknown family names in the reply are dropped
    (recorded); families the reply omits keep their heuristic decision.

    Hint hygiene: cutoff/threshold/instrument columns must exist in the
    profile, the first two as numbers; values are numbers or dates; invalid
    hints are DROPPED and recorded in the family's
    ``guidance_error`` — never a crash, and hints never overwrite an
    explicitly declared value (CLI/user declarations win). Returns the merged
    :class:`DeclaredInputs` used by the runner. Hints feed config ONLY — no
    statistic is touched here.
    """
    declared = _as_read(declared, profile)
    verdicts = heuristic_applicability(profile, spec, declared)
    if guidance is None:
        return {n: _heuristic_plan(v) for n, v in verdicts.items()}, declared

    request = GuidanceRequest(
        task="method_applicability",
        payload={
            "profile": json.loads(profile.to_json()),
            "context": context,
            "declared": jsonable(dataclasses.asdict(declared)),
            "families": [
                {
                    "name": f.name,
                    "title": f.title,
                    "description": f.description,
                    "requirements": [
                        {
                            "key": r.key,
                            "description": r.description,
                            "met": r.check(profile, spec, declared),
                        }
                        for r in f.requirements
                    ],
                }
                for f in FAMILIES.values()
            ],
            "heuristics": {
                n: {"status": v.status, "reason": v.reason, "unmet": v.unmet}
                for n, v in verdicts.items()
            },
        },
        schema_hint=ApplicabilityResponse.model_json_schema(),
    )
    try:
        reply = ApplicabilityResponse.model_validate(guidance.complete(request).content)
    except _FALLBACK_EXCEPTIONS as exc:
        error = f"method_applicability: {exc} -- fell back to heuristics"
        return {n: _heuristic_plan(v, error=error) for n, v in verdicts.items()}, declared

    decisions: dict[str, FamilyDecision] = {}
    unknown: list[str] = []
    for decision in reply.families:
        if decision.family in verdicts:
            decisions[decision.family] = decision  # last mention wins on duplicates
        else:
            unknown.append(decision.family)

    known_cols = {c.name for c in profile.columns}
    numeric_cols = {c.name for c in profile.columns if c.is_numeric}
    plans: dict[str, FamilyPlan] = {}
    for name, verdict in verdicts.items():  # FAMILY_ORDER
        decision = decisions.get(name)
        if decision is None:  # omitted family keeps its heuristic decision
            plans[name] = _heuristic_plan(verdict)
            continue
        hints, notes = _clean_hints(decision.config_hints, known_cols, numeric_cols)
        heuristic_run = verdict.status == "applicable"
        override = None
        if decision.run != heuristic_run:
            override = {
                "heuristic_said": heuristic_run,
                "analyst_said": decision.run,
                "reason": decision.reason,
            }
        plans[name] = FamilyPlan(
            family=name,
            run=decision.run,
            reason=decision.reason,
            heuristic=verdict,
            config_hints=hints,
            override=override,
            guidance_error="; ".join(notes) if notes else None,
        )

    if unknown:  # dropped, but recorded — never silently absent
        note = "unknown families in guidance reply dropped: " + ", ".join(unknown)
        for plan in plans.values():
            plan.guidance_error = (
                f"{plan.guidance_error}; {note}" if plan.guidance_error else note
            )

    return plans, _as_read(_merge_declared(declared, plans), profile)
