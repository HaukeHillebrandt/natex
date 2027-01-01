"""``natex.discover()``: every design configuration of a table, searched and corrected together.

A :class:`~natex.intake.plans.SearchPlan` ORDERS the search, it never truncates it: ranked
plan candidates come first, the exhaustive remainder still runs within budget, and the
report ALWAYS records what was and was not searched: every enumerated configuration
becomes a :class:`ConfigRecord` with status ``scanned``, ``skipped_budget``, ``failed`` or
``invalid``. Failures are recorded, never dropped, and never fabricate numbers
(``llr``/``p_value`` stay ``None``; NaN serializes to null, never 0).

Discontinuities are found in two passes. First every configuration (treatment times
running variables) is searched by ``natex.rdd.search``, which is never given an outcome,
and the p-values of all places tested are corrected together. Then ``natex.rdd.evidence``
examines each place that survives and measures the outcomes there. A treatment, a place
and its evidence form one :class:`~natex.rdd.evidence.Design`; the verdict of the report
is that of the best design, and all others are listed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.levels import in_other_words, made_from, other_values
from natex.data.spec import Dataset, DatasetSpec, group_columns
from natex.did.controls import gess_control
from natex.did.effects import did_effect, placebo_dimension_tests, tau_randomization_test
from natex.did.panel import build_panel, fixed_attributes, told_again, why_left_out
from natex.did.suddds import resolve_default_model, suddds_scan
from natex.estimate.held import as_numbers
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.intake.profiler import IntakeProfile, mechanical_step_column
from natex.jsonutil import jsonable
from natex.llm import GuidanceBackend, GuidanceLog, GuidanceRequest, LoggedBackend
from natex.rdd.evidence import Design, conclude, examine, place
from natex.rdd.roles import (
    copies,
    groupings,
    not_measured,
    numbers_rows,
    one_measure,
    units,
    variable,
)
from natex.rdd.search import (
    ALPHA,
    MOST_ROWS,
    Boundary,
    Search,
    corrected,
    search_across,
    search_along,
)
from natex.sweep.columns import ColumnTable, Variable, build_table
from natex.sweep.designs import benjamini_hochberg
from natex.validate.panel import (
    anticipation_test,
    composition_test,
    panel_randomization_test,
    side_test,
)
from natex.words import all_of

# report_top_m (issue #36): length of the per-discovery localization table in
# every scanned config's summary. For discontinuities k is the smallest neighbourhood of
# the several-variable search and q the least number of null replicas (never below 199,
# which the tail of small p-values needs); coarse and n_coarse belong to lord3_scan and do not
# matter here. degree is that of the trend in a did search: None for 0 with a yes/no policy, which
# is a step (a fitted trend would absorb part of it), and 1 with an amount.
_BUDGET_DEFAULTS = {"max_configs": None, "k": 50, "q": 99, "degree": None, "coarse": False,
                    "n_coarse": 2000, "bins": 4, "restarts": 8, "method": "single_delta",
                    "model": "auto", "windows": None, "report_top_m": 20,
                    # issue #55: None (default refusal) | "permutation" — opt-in
                    # effect-leg inference when the placebo pool is unusable.
                    "fallback_inference": None}

_DESIGNS = ("auto", "rdd", "did")

# With more running variables than this (45 pairs), only those that go most with the treatment
# are searched in pairs; every one is still searched alone and in the search over all of them.
MOST_PAIRED = 10
# Rows that all searches over several running variables of a run look at together, for about a
# minute: few searches use every row of a large table, many a random sample of MOST_ROWS or more.
ROWS_IN_ALL = 100_000

# Per-config failures that are isolated (status="failed", sweep continues);
# never a bare except — programming errors still propagate.
_CONFIG_EXCEPTIONS = (ValueError, RuntimeError, np.linalg.LinAlgError)

# Guidance-hook failures that become advisory errors (spec 6c): the config
# stays scanned and its statistics are untouched. Never a bare except.
_HOOK_EXCEPTIONS = (TimeoutError, ValueError, RuntimeError)


class _GuidanceHooks:
    """Advisory in-scan hooks for ONE config (spec 6c), no-ops without a backend.

    Order per scanned config (contract for MockBackend response lists):
    ``interpret_discovery`` -> ``audit_assumptions`` -> (did GESS path only)
    ``review_control_group``. Guidance proposes and vetoes but NEVER gates or
    alters statistics — a veto is only ever a flag in the output. Payloads are
    coerced with :func:`jsonable` and carry only summary statistics already
    destined for the results bundle: no raw data arrays, no outcome values
    (audit "discovery never reads y" lineage). A hook failure in
    ``_HOOK_EXCEPTIONS`` is recorded as ``advisory[<hook>] = {"error": ...}``.
    """

    def __init__(self, guidance: GuidanceBackend | None,
                 candidate: DesignCandidate, advisory: dict):
        self._guidance = guidance
        self._candidate = candidate
        self._advisory = advisory

    def _call(self, task: str, payload: dict, key: str) -> dict | None:
        """Fire one hook; returns its content, or None (no backend / failure)."""
        if self._guidance is None:
            return None
        request = GuidanceRequest(task=task, payload=jsonable(payload))
        try:
            content = self._guidance.complete(request).content
        except _HOOK_EXCEPTIONS as exc:
            self._advisory[key] = {"error": str(exc)}
            return None
        self._advisory[key] = content
        return content

    def interpret(self, summary: dict) -> None:
        """``interpret_discovery`` over the summary WITHOUT the effects key."""
        self._call(
            "interpret_discovery",
            {"candidate": self._candidate.model_dump(), "summary": dict(summary),
             "context": None},
            "interpret_discovery",
        )

    def audit(self, validation: dict, summary: dict) -> None:
        """``audit_assumptions``; a truthy veto sets FLAGS only (never gates)."""
        content = self._call(
            "audit_assumptions",
            {"candidate": self._candidate.model_dump(), "validation": validation},
            "audit_assumptions",
        )
        if content is not None and content.get("veto"):
            self._advisory["vetoed"] = True
            summary["advisory_veto"] = True  # flag only; effects still computed

    def review_control(self, payload: dict) -> dict | None:
        """``review_control_group`` over the GESS extras; returns the content."""
        return self._call("review_control_group", payload, "control_review")


@dataclass
class ConfigRecord:
    """One enumerated design configuration and what happened to it (spec 6b)."""

    candidate: DesignCandidate
    source: str  # "plan" | "exhaustive"
    status: str  # "scanned" | "skipped_budget" | "failed" | "invalid"
    llr: float | None = None  # observed max LLR; None unless scanned — never 0.0
    p_value: float | None = None  # corrected for the search inside this configuration
    p_corrected: float | None = None  # over all configurations (rdd: every place in them)
    n_discoveries: int = 0  # rdd: distinct places with p_corrected <= 0.05
    summary: dict = field(default_factory=dict)  # design-specific block; {} unless scanned
    advisory: dict = field(default_factory=dict)  # guidance hooks (spec 6c); ALWAYS advisory
    error: str | None = None
    # Row bookkeeping (issue #1): what listwise deletion did to THIS config's
    # dataset. None = the dataset was never built (invalid/skipped/rebuild
    # failure); {} row_loss = built with zero loss. Stamped before the runner,
    # so failed configs carry it too.
    n_rows_input: int | None = None
    n_rows_used: int | None = None
    row_loss: dict | None = None  # top per-column attributable losses (<= 3, desc)

    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate.model_dump(),
            "source": self.source,
            "status": self.status,
            "llr": self.llr,
            "p_value": self.p_value,
            "p_corrected": self.p_corrected,
            "n_discoveries": self.n_discoveries,
            "n_rows_input": self.n_rows_input,
            "n_rows_used": self.n_rows_used,
            "row_loss": self.row_loss,
            "summary": self.summary,
            "advisory": self.advisory,
            "error": self.error,
        }


@dataclass
class DiscoverReport:
    """All configs in execution order (plan-ranked first) + coverage block."""

    configs: list[ConfigRecord]
    searched: dict  # spec 6b coverage: counts, effective budget, candidate split
    best_index: int | None  # config of the best design, else the one with the smallest p
    guidance_log_path: str | None
    designs: list[Design] = field(default_factory=list)  # discontinuities, the best first
    status: str | None = None  # verdict on discontinuities; None when none were asked for
    reason: str | None = None

    def best(self) -> ConfigRecord | None:
        """The configuration that holds the best design. Without a design: the smallest
        corrected p-value, ties broken by LLR (raw LLRs of configurations with different
        running variables are not comparable)."""
        return None if self.best_index is None else self.configs[self.best_index]

    def to_json(self) -> str:
        payload = {
            "status": self.status,
            "reason": self.reason,
            "designs": [d.to_dict() for d in self.designs],
            "configs": [rec.to_dict() for rec in self.configs],
            "searched": self.searched,
            "best_index": self.best_index,
            "guidance_log_path": self.guidance_log_path,
        }
        return json.dumps(jsonable(payload), indent=1)

    def to_markdown(self) -> str:
        """The same report for a reader: the verdict, one paragraph per design, the coverage."""
        out = ["# Discontinuities", "", f"**{self.status or 'not searched'}**: "
               f"{self.reason or 'only other designs were requested'}.", ""]
        for d in self.designs:
            b = d.boundary
            out += [f"## {d.treatment} at {d.where} ({d.status})", "", f"{d.reason}.", "",
                    f"Place: p = {b.p_value:.2g}, {b.p_corrected:.2g} after correction over all "
                    f"places tested; {d.n_rows} rows used, {d.n_rows_lost} without a value.", ""]
            if d.also_changes:
                out += ["Also changes there: "
                        + ", ".join(c["column"] for c in d.also_changes) + ".", ""]
            if d.outcomes:
                out += ["| outcome | below | above | jump | 95% interval | corrected p |",
                        "|---|---|---|---|---|---|"]
                out += [f"| {o.outcome} | {o.below:.3g} | {o.above:.3g} | {o.estimate:.3g} | "
                        f"{o.low:.3g} to {o.high:.3g} | "
                        # a place that repeats a better one is not counted, nor corrected
                        + ("|" if np.isnan(o.p_corrected) else f"{o.p_corrected:.2g} |")
                        if o.reason is None else f"| {o.outcome} | | | {o.reason} | | |"
                        for o in d.outcomes]
                out.append("")
                out += [f"{o.outcome} is {o.note}.\n" for o in d.outcomes if o.note]
        s = self.searched
        out += ["## What was searched", "",
                f"{s['n_scanned']} of {s['n_total']} configurations "
                f"({s['n_failed']} could not be tested, {s['n_invalid']} invalid, "
                f"{s['n_skipped_budget']} beyond the budget).", ""]
        out += [f"- {note}" for note in s.get("notes", [])]
        out += [f"- {r.candidate.treatment} along {', '.join(r.candidate.forcing) or 'time'}: "
                f"{r.error}" for r in self.configs if r.error]
        out += [f"- not used as {e['role']}: {e['column']} ({e['reason']})" for e in s["excluded"]]
        return "\n".join(out).rstrip() + "\n"

    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "discover_report.json"
        path.write_text(self.to_json(), encoding="utf-8")
        (out / "discover_report.md").write_text(self.to_markdown(), encoding="utf-8")
        return path


def enumerate_configs(data: Dataset, design: str = "auto") -> list[DesignCandidate]:
    """Exhaustive design configurations derivable from the bound dataset spec.

    One rdd candidate (requires a nonempty forcing list) and one did candidate
    (requires ``spec.time``), filtered by ``design``.
    """
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    spec = data.spec
    out: list[DesignCandidate] = []
    if design in ("auto", "rdd") and spec.forcing:
        out.append(DesignCandidate(
            design="rdd", treatment=spec.treatment, outcome=spec.outcome,
            forcing=list(spec.forcing), rationale="bound dataset spec (exhaustive)",
        ))
    if design in ("auto", "did") and spec.time is not None:
        out.append(DesignCandidate(
            design="did", treatment=spec.treatment, outcome=spec.outcome, forcing=[],
            unit=spec.unit, time=spec.time, rationale="bound dataset spec (exhaustive)",
        ))
    return out


def enumerate_role_configs(
    data: Dataset,
    profile: IntakeProfile,
    design: str = "auto",
    known_outcomes: set[str] | None = None,
    roles: dict[str, str] | None = None,
) -> tuple[list[DesignCandidate], dict]:
    """Every configuration that the roles of the columns allow (spec 6b made literal).

    rdd: every treatment (the declared ones, else the bound one and every 0/1 column) x
    every running variable alone, x every pair of them (of at most ``MOST_PAIRED``, see
    :func:`_go_most_with`), x all of them together. A variable that is missing in most rows is
    only searched alone: together with others it would cost them these rows. So is one that may
    only number the rows (:func:`natex.rdd.roles.numbers_rows`): in a file sorted by treatment
    it would leave the others nothing to decide. did: every treatment x every profiled
    ``(unit, time)`` panel with one row per unit and time (groups of rows only when there is no
    such panel). The outcome is the bound spec's unless the candidate uses that column in
    another role.

    ``roles`` maps columns to their declared role (a prep plan's ``column_roles``);
    ``known_outcomes`` are further declared outcomes (default: the bound spec's). A
    declared outcome is neither a treatment nor a running variable (issue #7). Pass an
    empty set when the bound outcome is only a guess, so that it is searched as well.

    What cannot be a running variable or a treatment is listed with the reason in the
    returned role-space dict: calendar time and treatments that are a global step in it
    (:func:`mechanical_step_column`, issue #52: everything before is compared with
    everything after) unless it is a date of birth or declared as running variable; ids;
    copies of another column; what all rows share on a date, unless both the treatment and the
    running variable do. The bound configuration from :func:`enumerate_configs` is not
    filtered here.
    """
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    spec, df, roles = data.spec, data.df_input, roles or {}
    if known_outcomes is None:
        known_outcomes = {spec.outcome} if spec.outcome is not None else set()
    outcomes = known_outcomes | {c for c, role in roles.items() if role == "outcome"}
    declared = [c for c, role in roles.items() if role == "treatment"]
    time_cols = {c for c in profile.times() if roles.get(c) != "forcing"}
    excluded: list[dict] = []

    def leave_out(column: str, role: str, reason: str) -> None:
        excluded.append({"column": column, "role": role, "reason": reason})

    treatments: list[str] = []
    answers = {c: why for k in sorted(outcomes & set(df.columns))
               for c, why in other_values(df, k).items()}
    for t in declared or dict.fromkeys([spec.treatment, *profile.treatment_candidates]):
        if t not in df.columns:
            continue
        step_col = mechanical_step_column(df, t, time_cols)
        if step_col is not None:
            leave_out(t, "treatment",
                      f"global deterministic step in the time column {step_col!r}: before and "
                      "after are the only groups to compare (issue #52); the search over time "
                      "(natex sweep) covers this")
        elif t in outcomes or roles.get(t, "treatment") != "treatment":
            leave_out(t, "treatment", f"declared as {roles.get(t, 'outcome')}")
        elif twins := [w for k in (*treatments, *(c for c in outcomes if c in df.columns))
                       if (w := in_other_words(df[t], df[k], k))]:
            leave_out(t, "treatment", twins[0])
        elif t in answers and not declared:
            leave_out(t, "treatment", answers[t])
        else:
            treatments.append(t)

    forcing: list[str] = []
    numbers: list[str] = []  # of the rows, perhaps
    for z in dict.fromkeys([*(c for c, role in roles.items() if role == "forcing"),
                            *profile.forcing_candidates]):
        if z not in df.columns or z in treatments or not pd.api.types.is_numeric_dtype(df[z]):
            continue
        x = df[z].to_numpy(dtype=float, na_value=np.nan)
        label = not_measured(z, x)
        if z in time_cols:
            leave_out(z, "forcing", "time-like column: calendar time is a before/after "
                      "contrast, not a scannable running variable")
        elif z in outcomes:
            leave_out(z, "forcing",
                      "known outcome column is never a forcing variable (issue #7)")
        elif roles.get(z) in ("unit", "time", "ignore"):
            leave_out(z, "forcing", f"declared as {roles[z]}")
        elif label is not None and roles.get(z) != "forcing":
            leave_out(z, "forcing", label)
        else:
            (numbers if roles.get(z) != "forcing" and numbers_rows(x) else forcing).append(z)
    for c in profile.columns:
        if c.is_numeric and c.name in profile.not_scanned and c.name not in (*forcing, *numbers):
            leave_out(c.name, "forcing", profile.not_scanned[c.name])
    if design in ("auto", "rdd") and forcing:
        table = build_table(df[forcing])
        for z, kept in copies([variable(table, df, z) for z in forcing]).items():
            forcing.remove(z)
            leave_out(z, "forcing", f"the same variable as {kept!r}, rounded or rescaled")
    forcing += numbers  # the rows of a file sorted by age number no copy of the age

    shared = profile.shared(roles)
    along = {t: [z for z in forcing if z != t and (
        roles.get(z) == "forcing" or _cannot_decide(z, t, shared) is None)] for t in treatments}
    for t in [t for t in treatments if t in shared and not along[t]]:
        treatments.remove(t)
        leave_out(t, "treatment", f"the same for all rows at the same {shared[t]}, so nothing that "
                  "differs between them decides it; the search over time (natex sweep) covers this")
    for z in [z for z in forcing if z in shared and not any(z in zs for zs in along.values())]:
        forcing.remove(z)
        leave_out(z, "forcing", _cannot_decide(z, "", shared))

    def outcome_for(taken: set[str]) -> str | None:
        return spec.outcome if spec.outcome not in taken else None

    out: list[DesignCandidate] = []
    not_paired: dict[str, list[str]] = {}
    for t in treatments if design in ("auto", "rdd") else []:
        singles = along[t]
        full = [z for z in singles if z not in numbers and df[z].notna().mean() > 0.5]
        paired = _go_most_with(df, t, full)
        if len(paired) < len(full):
            not_paired[t] = [z for z in full if z not in paired]
        sets = [[z] for z in singles]
        sets += [list(pair) for pair in combinations(paired, 2)]
        if len(full) > 2:
            sets.append(full)
        out += [DesignCandidate(
            design="rdd", treatment=t, outcome=outcome_for({t, *zs}), forcing=zs,
            rationale=f"exhaustive role enumeration: {t!r} along {', '.join(map(repr, zs))}",
        ) for zs in sets]
    single = [p for p in profile.panel_candidates if p not in profile.cells_to_average]
    panels = [tuple(p) for p in single or profile.panel_candidates]
    if design in ("auto", "did"):
        for t in treatments:
            for unit, time in panels:
                if t in (unit, time) or t in shared:
                    continue
                out.append(DesignCandidate(
                    design="did", treatment=t, outcome=outcome_for({t, unit, time}),
                    forcing=[], unit=unit, time=time,
                    rationale=(
                        f"exhaustive role enumeration: treatment {t!r} x panel "
                        f"({unit!r}, {time!r})"
                    ),
                ))
    role_space = {
        "treatments": treatments,
        "forcing": forcing,
        "panels": [list(p) for p in panels],
        "not_paired": not_paired,  # treatment -> running variables that no pair was formed of
        "excluded": excluded,
    }
    return out, role_space


def _go_most_with(df: pd.DataFrame, treatment: str, forcing: list[str]) -> list[str]:
    """The running variables to search in pairs: at most ``MOST_PAIRED``, whatever the order of
    the columns. They are those that explain most of the treatment by a smooth curve in their
    ranks: a boundary across two of them mostly shows in each, and a smooth curve says nothing
    about the jump that is tested later. The outcome is not looked at."""
    if len(forcing) <= MOST_PAIRED:
        return forcing

    def explained(z: str) -> float:
        both = df[[z, treatment]].apply(pd.to_numeric, errors="coerce").dropna()
        t = both[treatment].to_numpy(dtype=float)
        if len(t) < 10 or np.ptp(t) == 0:
            return 0.0
        curve = np.vander(both[z].rank(pct=True), 4)
        left = t - curve @ np.linalg.lstsq(curve, t, rcond=None)[0]
        return 1.0 - left.var() / t.var()

    best = sorted(forcing, key=lambda z: (-explained(z), z))[:MOST_PAIRED]
    return [z for z in forcing if z in best]


def _effective_budget(search_plan: SearchPlan | None, budget: dict | None) -> dict:
    """defaults <- search_plan.budget (hints) <- budget arg (explicit wins).

    ``search_plan.budget`` is agent-provided against a schema_hint declaring
    ``additionalProperties: true`` (Epoch dogfood finding 3): unknown keys
    (e.g. a ``note``) are advertised as acceptable, so they are ignored here
    rather than crashing the plan discover solicited. The explicit ``budget``
    argument is caller-typed and still raises on unknown keys.
    """
    eff = dict(_BUDGET_DEFAULTS)
    plan_budget = search_plan.budget if search_plan else {}
    eff.update({k: v for k, v in plan_budget.items() if k in _BUDGET_DEFAULTS})
    src = budget or {}
    unknown = sorted(set(src) - set(_BUDGET_DEFAULTS))
    if unknown:
        raise ValueError(
            f"unknown budget keys: {unknown}; known keys: {sorted(_BUDGET_DEFAULTS)}"
        )
    eff.update(src)
    return eff


def _cannot_decide(z: str, treatment: str, shared: dict[str, str]) -> str | None:
    """Why a number cannot decide about a treatment, when all rows with the same date share
    one of the two (``shared``: such columns and the clock) and not the other.

    The unemployment of the country can tell when everybody is treated, and never who of its
    states is. What differs between the states can tell who, and never when.
    """
    if (z in shared) == (treatment in shared):
        return None
    if z in shared:
        return (f"the same for all rows at the same {shared[z]}, so it cannot tell who of them is "
                "treated")
    return f"differs between rows at the same {shared[treatment]}, and {treatment} does not"


def _candidate_error(candidate: DesignCandidate, df: pd.DataFrame) -> str | None:
    """Why the candidate cannot be scanned against ``df``, or None if it can."""
    cols = [candidate.treatment, *candidate.forcing]
    cols += [c for c in (candidate.outcome, candidate.unit, candidate.time) if c is not None]
    missing = sorted({c for c in cols if c not in df.columns})
    if missing:
        return f"columns not in dataframe: {missing}"
    bad = [c for c in candidate.forcing if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        return f"forcing columns must be numeric: {bad}"
    if candidate.time is not None and not pd.api.types.is_numeric_dtype(df[candidate.time]):
        return f"time column must be numeric: {candidate.time}"
    return None


def _dataset_for(data: Dataset, c: DesignCandidate, known_outcomes: set[str]) -> Dataset:
    """The rows and columns one configuration needs.

    rdd: treatment and running variables only, so that no other column can enter the
    search or cost rows. did: the bound Dataset when the candidate equals its spec, else a
    rebuilt one with every other column that can name a group
    (:func:`natex.data.spec.group_columns`) as covariate, minus every OTHER candidate's
    outcome (issue #7), which would feed the background model.

    Rebuilds start from ``data.df_input`` (issue #30): the bound Dataset already dropped
    rows for ITS covariates at construction.

    A did candidate with a unit keeps only the lasting attributes of its units:
    nothing else can name a group (:func:`natex.did.panel.fixed_attributes`), so
    gaps in an unrelated column must not shorten the panel either.
    """
    if c.design == "rdd":
        return Dataset(data.df_input, DatasetSpec(
            treatment=c.treatment, outcome=None, forcing=list(c.forcing),
            covariates=list(c.forcing)))
    spec, (kept, _) = data.spec, _did_columns(data, c, known_outcomes)
    if _is_bound(c, spec):
        if kept == list(spec.covariates):
            return data
        forcing = [col for col in spec.forcing if col in kept]
        return Dataset(data.df_input,
                       spec.model_copy(update={"covariates": kept, "forcing": forcing}))
    return Dataset(data.df_input, DatasetSpec(
        treatment=c.treatment, outcome=c.outcome, forcing=[], covariates=kept,
        time=c.time, unit=c.unit))


def _is_bound(c: DesignCandidate, spec: DatasetSpec) -> bool:
    return (c.treatment, c.outcome, c.time, c.unit) == (
        spec.treatment, spec.outcome, spec.time, spec.unit)


def _did_columns(
    data: Dataset, c: DesignCandidate, known_outcomes: set[str]
) -> tuple[list[str], dict[str, str]]:
    """The columns that can describe the group of a did configuration, and why others cannot."""
    df, reserved = data.df_input, {c.treatment, c.outcome} | known_outcomes - {c.time, c.unit}
    why = {}
    if _is_bound(c, data.spec):
        why = told_again(data)
        columns = kept = [col for col in data.spec.covariates
                          if col not in known_outcomes - {c.time, c.unit, c.outcome}]
    else:
        columns = [col for col in df.columns if col not in reserved]
        kept = group_columns(df, columns, c.time, c.unit)
    if c.unit is not None:
        kept = fixed_attributes(df, c.unit, kept)
    return kept, why | why_left_out(
        df, [col for col in columns if col not in {*kept, c.time, c.unit}], c.time, c.unit)


def best_dataset(data: Dataset, report: DiscoverReport) -> Dataset:
    """The rows and columns of ``report.best()``, with the outcome that its verdict names.

    A run begins with a guess, and often another treatment wins: figures and further estimates
    of what was reported need this table, not ``data``.
    """
    best = report.best()
    if best is None:
        return data
    outcomes = {r.candidate.outcome for r in report.configs} | {data.spec.outcome}
    ds = _dataset_for(data, best.candidate, outcomes - {None})
    outcome = reported_outcome(best.to_dict())
    return ds if outcome is None else ds.with_outcome(outcome)


class _Discontinuities:
    """All rdd configurations of one run: searched without outcomes, corrected together,
    then examined where a treatment switches."""

    def __init__(self, frame: pd.DataFrame, budget: dict, rng: np.random.Generator,
                 roles: dict[str, str], first: set[str], declared: set[str],
                 guesses: set[str], unit: str | None, shared: dict[str, str], joint: int = 1):
        self.frame, self.rng, self.roles, self.unit = frame, rng, roles, unit
        self.most_rows = max(MOST_ROWS, ROWS_IN_ALL // max(joint, 1))  # of ``joint`` searches
        self.shared = shared  # columns with one value per date for all rows -> the clock
        self.k, self.replicas = int(budget["k"]), max(int(budget["q"]), 199)
        self.first = first  # known to be older than the treatment
        self.declared, self.guesses = declared, guesses  # outcomes to measure
        self.variables: dict[str, Variable] = {}
        self.groups: dict[str, list[tuple[float, np.ndarray]]] = {}
        self.searches: dict[tuple[str, frozenset], Search] = {}
        self.designs: dict[int, Design] = {}  # by the identity of the boundary

    @cached_property
    def older(self) -> pd.DataFrame:
        """What the search may see: everything but the declared outcomes. A job that only
        treated people hold would otherwise look like the unit that was treated."""
        return self.frame.drop(columns=list(self.declared & set(self.frame.columns)))

    @cached_property
    def table(self) -> ColumnTable:
        return build_table(self.older)

    def _column(self, name: str) -> np.ndarray:
        return pd.to_numeric(self.frame[name], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan)

    def _variable(self, name: str) -> Variable:
        if name not in self.variables:
            self.variables[name] = variable(self.table, self.frame, name)
        return self.variables[name]

    def _unit(self, treatment: str, forcing) -> np.ndarray | None:
        t = self._column(treatment)
        if treatment not in self.groups:
            self.groups[treatment] = groupings(self.table, self.older, t, self.unit)
        dates = [self.shared[c] for c in (treatment, *forcing) if c in self.shared]
        if dates:  # an alarm for everybody: a day is one observation
            return pd.factorize(self.frame[dates[0]])[0]
        if self.unit is not None:
            return next((ids for _, ids in self.groups[treatment]), None)
        return units(self.groups[treatment], t, [self._variable(z).values for z in forcing])

    def search(self, treatment: str, forcing: list[str]) -> Search:
        """Pass 1: where does the treatment switch? Every question is asked once."""
        key = (treatment, frozenset(forcing))
        if key not in self.searches:
            try:
                self.searches[key] = self._search(treatment, list(dict.fromkeys(forcing)))
            except _CONFIG_EXCEPTIONS as exc:
                self.searches[key] = Search(reason=str(exc))
        return self.searches[key]

    def _search(self, treatment: str, forcing: list[str]) -> Search:
        t, unit = self._column(treatment), self._unit(treatment, forcing)
        vs = [self._variable(z) for z in forcing]
        fixed = self._fixed(treatment, *forcing)
        held = as_numbers(self.frame[fixed]) if fixed else None
        if len(vs) == 1:
            return search_along(vs[0], t, unit, self.rng, self.replicas, held)
        known = {z: [b.cutoff for b in self.search(treatment, [z]).tests if b.p_value <= ALPHA]
                 for z in forcing}
        rules = [b for (other, _), done in self.searches.items() if other == treatment
                 for b in done.tests if b.decides and b.p_value <= ALPHA
                 and {v.key for v in b.running} <= set(forcing)]
        if rules:
            return Search(note=f"{place(rules[0])[0]} alone decides {treatment}, so nothing is "
                               "left for several variables together")
        return search_across(vs, t, unit, self.rng, self.replicas, self.k, known,
                             [ids for _, ids in self.groups[treatment]], self.most_rows, held)

    def _fixed(self, *used: str) -> list[str]:
        """Columns that somebody declared as fixed before the treatment, but for those in use."""
        return [c for c, role in self.roles.items() if role == "covariate" and c not in used]

    def notes(self) -> list[str]:
        """Which treatments were not searched in all rows, or not as they are in the table."""
        rows: dict[str, tuple[int, int]] = {}
        held: dict[str, dict[str, None]] = {}
        silent: dict[str, list[str]] = {}  # an age group along the age
        for (treatment, along), s in self.searches.items():
            if s.looked is not None:
                rows[treatment] = max(rows.get(treatment, (0, 0)), (s.n_rows, s.looked))
            if s.held:
                held.setdefault(treatment, {}).update(dict.fromkeys(s.held))
                rest = [c for c in self._fixed(treatment, *along) if c not in s.held]
                if rest and len(along) == 1:
                    silent.setdefault(treatment, []).append(
                        f"not {all_of(rest)} along {', '.join(along)}, beside which "
                        f"{'it says' if len(rest) == 1 else 'they say'} nothing")
        return [f"{treatment}: the searches over several running variables together looked at "
                f"{looked:,} of {n:,} rows, drawn at random, so a small jump may have been missed"
                for treatment, (n, looked) in rows.items()] + [
            f"cutoffs of {treatment} were searched with {all_of(list(names))} held constant: "
            "declared as fixed before the treatment"
            + (f" (but {'; '.join(silent[treatment])})" if treatment in silent else "")
            for treatment, names in held.items()]

    def examine(self) -> list[Design]:
        """Pass 2: correct over every place tested, then examine the places that survive.

        Rules come first: where one cutoff decides a treatment without exception, no other
        place can hold a second experiment with it. The same rule with a further variable is
        no other rule. When two different variables decide the treatment, one of them may be a
        result of it, and only a declaration can say which.
        """
        corrected(self.searches, benjamini_hochberg)
        places = [(treatment, b, search.unit) for (treatment, _), search in self.searches.items()
                  for b in search.tests if b.significant]
        rules: dict[str, list[Design]] = {}

        def older(b: Boundary) -> bool:
            return {v.key for v in b.running} <= self.first

        for treatment, b, unit in sorted(places, key=lambda p: (
                not p[1].decides, not older(p[1]), len(p[1].running))):
            known, names = rules.setdefault(treatment, []), {v.key for v in b.running}
            settled = next((d.where for d in known if not b.decides or set(d.running) < names
                            or older(d.boundary) and not older(b)), None)
            d = self.designs[id(b)] = self._examine(treatment, b, unit, settled)
            if b.decides and settled is None and d.doubt is None:
                known.append(d)
        for treatment, known in rules.items():
            for d in known:
                b = d.boundary
                rival = next((o.where for o in known if o.running != d.running and not one_measure(
                    b.position, o.boundary.position, b.position >= b.cutoff)), None)
                if rival is not None and not older(d.boundary):
                    d.doubt = f"{rival} decides {treatment} just as completely"
                    d.outcomes = []
        return conclude(list(self.designs.values()), self.frame)

    def _examine(self, treatment: str, b: Boundary, unit: np.ndarray | None,
                 rule: str | None) -> Design:
        running = [v.key for v in b.running]
        fixed = self._fixed(treatment, *running)
        outcomes, others, repeats, said = [], [], {}, {}
        apart = other_values(self.frame, treatment)
        category = made_from(treatment, self.frame.columns)
        for name in self.frame.columns:
            if name in {treatment, *running, *fixed} or self.roles.get(name) == "ignore":
                continue
            if name in self.declared:
                outcomes.append(name)  # measured whatever it looks like
                continue
            words = said[name] = [
                w for o in (treatment, *running)
                if (w := in_other_words(self.frame[name], self.frame[o], o))]
            source = made_from(name, self.frame.columns)
            if not words:  # "support = loan" is 0 wherever support = grant
                words = [f"a value of {source}, and {w}" for w in said.get(source, [])]
            if not words and name in apart:
                words = [apart[name]]
            if not pd.api.types.is_numeric_dtype(self.frame[name]):
                others += [name] if not words else []
                continue
            y = self._column(name)
            if name == category or not_measured(name, y) or numbers_rows(y):
                continue
            if words:
                repeats[name] = words[0]
            elif name in self.guesses and not _follows_rule(y, b) and (
                    treatment in self.shared or name not in self.shared):
                outcomes.append(name)
            else:
                others.append(name)
        return examine(
            self.frame, treatment, b, self.rng, outcomes=outcomes, repeats=repeats, fixed=fixed,
            others=others, first=set(running) <= self.first, unit=unit, rule=rule)


def _follows_rule(y: np.ndarray, b: Boundary) -> bool:
    """Is a column constant on both sides of the cutoff, like a rule for the same threshold?"""
    ok = np.isfinite(y) & np.isfinite(b.position)
    below, above = y[ok & (b.position < b.cutoff)], y[ok & (b.position >= b.cutoff)]
    return below.size > 0 and above.size > 0 and np.ptp(below) == 0 and np.ptp(above) == 0


def _effects(d: Design) -> dict:
    """Every outcome at one place: its jump, and the same per treated row."""
    b, out = d.boundary, {}
    for o in d.outcomes:
        out[o.outcome] = {"error": o.reason} if o.reason is not None else {
            "jump": {"estimate": o.estimate, "se": o.se, "ci": [o.low, o.high], "p": o.p_value,
                     "p_corrected": o.p_corrected, "below": o.below, "above": o.above,
                     "moved": o.moved, **({"note": o.note} if o.note else {}),
                     **({"held_constant": list(o.held)} if o.held else {})},
            "2sls": {"tau": o.per_treated, "se": o.per_treated_se,
                     "ci": [o.per_treated_low, o.per_treated_high],
                     "first_stage_t": b.first_stage_t, "weak_instrument": False},
            # ignores every trend: a diagnostic without an error, not a second estimate
            "wald": {"tau": o.wald, "se": float("nan"), "ci": [float("nan")] * 2},
        }
    return out


def reported_outcome(record: dict) -> str | None:
    """The outcome that the verdict on a configuration names: the one that moved most clearly,
    else the one that the configuration began with, which may be a guess."""
    effects = (record.get("summary") or {}).get("effects_by_outcome") or {}
    moved = {y: e["jump"]["p"] for y, e in effects.items() if e.get("jump", {}).get("moved")}
    return min(moved, key=moved.get) if moved else (record.get("candidate") or {}).get("outcome")


def _rdd_summary(c: DesignCandidate, tests: list[Boundary], designs: dict[int, Design],
                 frame: pd.DataFrame, hooks: _GuidanceHooks, top_m: int) -> dict:
    """The block of one configuration: its strongest place, the checks, all places, effects."""

    def row(b: Boundary) -> dict:
        at = {v.key: 10.0**z if v.transform == "log10" else z
              for v, z in zip(b.running, b.center, strict=True)}
        weight = dict(zip((v.key for v in b.running), b.normal, strict=True))
        return {
            "center_z": [float(at.get(z, np.nanmedian(frame[z]))) for z in c.forcing],
            "llr": b.llr,
            "normal": [float(weight.get(z, 0.0)) for z in c.forcing],
            "forcing_influence": {z: abs(float(weight.get(z, 0.0))) for z in c.forcing},
            "p_value": b.p_value, "p_corrected": b.p_corrected, "p_sharp": b.p_sharp,
        }

    top = tests[0]
    d = designs.get(id(top))
    balance = {} if d is None else {k: v["p_corrected"] for k, v in d.balance.items()}
    tested = [p for p in balance.values() if np.isfinite(p)]
    validation = {
        "p_value": top.p_value, "p_corrected": top.p_corrected,
        "placebo_passed": min(tested) > ALPHA if tested else None,
        "placebo_note": None if tested else "no column is declared as fixed before the treatment",
        "placebo_holm": balance,
        "density_p": float("nan") if d is None else d.sorting.p_value,
        "density_se": float("nan") if d is None else d.sorting.se,
        "density_passed": None if d is None else d.sorting.passed,
    }
    summary = {"design": "rdd", **row(top), **validation}
    if d is not None:
        summary |= {"where": d.where, "cutoff": d.cutoff, "treated_below": top.below,
                    "treated_above": top.above, "status": d.status, "reason": d.reason}
    # Advisory hooks before the effects (spec 6c): a veto is a flag only.
    hooks.interpret(summary)
    hooks.audit(validation, summary)
    # every distinct place that survives, or the strongest one when none does
    summary["top_discoveries"] = [row(b) for b in ([b for b in tests if b.significant]
                                                   or [top])[:top_m]]
    effects = {} if d is None else _effects(d)
    summary["effects"] = effects.get(c.outcome, {})
    summary["effects_by_outcome"] = effects
    return summary


def _run_did(ds: Dataset, budget: dict, rng: np.random.Generator,
             hooks: _GuidanceHooks, outcome_candidates=(), left_out: dict | None = None) -> tuple:
    """SuDDDS scan + panel randomization/composition/anticipation + effects.

    ``left_out`` says why columns that ``ds`` no longer has cannot describe a group."""
    q, bins = int(budget["q"]), int(budget["bins"])
    degree = budget["degree"]
    degree = int(not ds.treatment_is_binary if degree is None else degree)
    windows = budget["windows"]
    if windows is not None:
        windows = tuple(float(w) for w in windows)
    # audit 19's Bernoulli auto-matching conflicts with single_delta's
    # Gaussian profile GLR on binary treatments: resolve the DEFAULT
    # combination to the thesis-parity normal model instead of failing
    # every binary-treatment did config (dogfood finding). An explicit
    # model='bernoulli' still raises inside suddds_scan.
    method = budget["method"]
    model = resolve_default_model(budget["model"], method)
    panel = build_panel(ds, bins=bins)
    panel.left_out |= left_out or {}
    res = suddds_scan(ds, windows=windows, restarts=int(budget["restarts"]),
                      model=model, method=method,
                      bins=bins, degree=degree, rng=rng, panel=panel)
    if not res.discoveries:
        raise ValueError("; ".join(["no group whose treatment changed differently from the others'",
                                    *res.notes]))
    rand = panel_randomization_test(ds, res, Q=q, rng=rng,
                                    scan_kwargs={"bins": bins, "degree": degree})
    top = res.discoveries[0]
    comp = composition_test(panel, top)
    antic, side = anticipation_test(panel, top), side_test(panel, top)
    checks = [("composition", comp), ("anticipation", antic), ("side", side)]
    # what describes a unit never changes; without units the mix of the rows in a group can
    mix = None if panel.unit_name else placebo_dimension_tests(panel, top, rng=rng)
    checks += [("placebo", mix)] if mix else []
    placebo = {"placebo_passed": mix.passed} if mix else {}
    summary = {
        "design": "did",
        "subset_values": top.subset_values,
        "t0": top.t0,
        "window": top.window,
        "llr": top.llr,
        "p_value": rand.p_value,
        "null_kind": rand.null_kind,
        **({"not_tested": rand.note} if rand.note else {}),
        "composition_passed": comp.passed,
        "anticipation_passed": antic.passed,
        **placebo,
        "searched_windows": list(res.windows),
        "restarts": res.restarts,
    }
    # Advisory hooks after validation, before effects (spec 6c) — see _run_rdd.
    hooks.interpret(summary)
    hooks.audit({"p_value": rand.p_value, "null_kind": rand.null_kind,
                 **({"not_tested": rand.note} if rand.note else {}),
                 "composition_passed": comp.passed,
                 "anticipation_passed": antic.passed, **placebo}, summary)
    # Issue #36: per-discovery localization table — see _run_rdd (appended
    # after the hooks so their payloads stay byte-stable).
    summary["top_discoveries"] = [
        {"subset_values": d.subset_values, "t0": d.t0, "window": d.window, "llr": d.llr}
        for d in res.top(int(budget["report_top_m"]))
    ]
    summary["degree"] = degree
    summary["search_complete"], summary["search_notes"] = res.complete, res.notes
    summary["side_passed"] = side.passed
    # what a check says beyond passed / failed / None (not computable)
    summary["check_notes"] = {name: check.note for name, check in checks if check.note}
    summary["early_move"] = {"possible": antic.possible, "change": antic.change}
    effects: dict = {}
    if ds.y is not None:
        # gess control precomputed ONCE: review_control_group slots between
        # the fit and the reporting without a refit; τ̂/se/p are computed and
        # reported REGARDLESS of the review — a veto is only ever a flag.
        gess = gess_control(panel, top)
        review = hooks.review_control({
            "profile": gess.extras["profile"],
            "expansions": gess.extras["expansions"],
            "mse_trace": gess.extras["mse_trace"],
            "subset_values": top.subset_values,
            "n_control": gess.extras["n_control"],
            "n_tau": gess.extras["n_tau"],
        })
        controls: dict[str, object] = {"dd": "dd", "synthetic": "synthetic", "gess": gess}
        for name, control in controls.items():
            eff = did_effect(panel, top, control=control)
            tau_rand = tau_randomization_test(
                panel, top, control=name, rng=rng,
                fallback=budget["fallback_inference"],
            )
            effects[name] = {"tau": eff.tau, "se": eff.se, "p": tau_rand.p_value,
                             "pre_mse": eff.pre_mse, "dose": eff.dose}
            # Issue #37/#55: surface WHY p is NaN and which fallback (if any)
            # ran, beside the effect numbers, in results.json.
            if "refusal" in tau_rand.extras:
                effects[name]["p_refusal"] = tau_rand.extras["refusal"]
            if "fallback_inference" in tau_rand.extras:
                effects[name]["fallback_inference"] = tau_rand.extras["fallback_inference"]
        if review is not None:
            effects["gess"]["vetoed_by_guidance"] = bool(review.get("veto", False))
    summary["effects"] = effects
    return float(rand.observed_max_llr), float(rand.p_value), len(res.discoveries), summary


def _verdict(designs: list[Design], records: list[ConfigRecord]) -> tuple[str, str]:
    """What the whole search for discontinuities says: the best design speaks."""
    if designs:
        return designs[0].status, designs[0].reason
    scanned = [r for r in records if r.status == "scanned"]
    tested = [r for r in scanned if np.isfinite(r.p_value)]
    if tested:
        r = min(tested, key=lambda r: (r.p_corrected, r.p_value))
        return "null", (
            f"no treatment switches at a value of a running variable: {len(scanned)} "
            f"configuration{'s' * (len(scanned) > 1)} searched, the closest is "
            f"{r.candidate.treatment} along "
            f"{' and '.join(r.candidate.forcing)} (corrected p = {r.p_corrected:.2g})")
    errors = [r.error for r in records if r.error]
    return "inconclusive", (f"nothing could be tested: {errors[0]}" if errors else
                            "there is no treatment together with a running variable to search")


def discover(
    data: Dataset,
    design: str = "auto",
    guidance: GuidanceBackend | None = None,
    search_plan: SearchPlan | None = None,
    rng: np.random.Generator | None = None,
    budget: dict | None = None,
    out: str | Path | None = None,
    *,
    profile: IntakeProfile | None = None,
    outcome_candidates: list[str] | None = None,
    known_outcomes: set[str] | None = None,
    roles: dict[str, str] | None = None,
) -> DiscoverReport:
    """Search every configuration: plan-ranked first, exhaustive still.

    Which columns. ``roles`` maps columns to the role somebody DECLARED (the
    ``column_roles`` of a prep plan: treatment, outcome, forcing, covariate, unit,
    ignore). Declared treatments and outcomes replace the guesses; columns declared as
    running variable ("forcing") or as fixed before the treatment ("covariate") are known
    to be older than the treatment, and only the latter can reject a design as placebo.
    ``known_outcomes`` are further declared outcomes. With the default None the bound
    dataset spec itself is the declaration (somebody named its columns); pass a set, even
    an empty one, when it was filled in by a guess: then its columns must pass the same
    rules as all others. ``outcome_candidates`` are measured at every design when no
    outcome is declared, together with every 0/1 column of the ``profile``.

    What is searched. With ``profile`` the full role space of
    :func:`enumerate_role_configs`; otherwise the bound configuration. Plan candidates run
    first, in ranked order; candidates that name columns which cannot play their role are
    trimmed or recorded as ``invalid``, and duplicates are removed on
    ``(DesignCandidate.key(), outcome)``. Once ``max_configs`` configurations have been
    attempted the rest are listed as ``skipped_budget``. A failing configuration is
    isolated (``status="failed"``, llr/p stay None).

    Budget = ``_BUDGET_DEFAULTS`` <- ``search_plan.budget`` (hints; unknown keys ignored)
    <- ``budget`` (unknown keys raise ValueError).

    With ``guidance``, ADVISORY hooks fire per scanned configuration, in this order (the
    contract MockBackend response lists rely on): ``interpret_discovery`` (candidate +
    summary WITHOUT effects) -> ``audit_assumptions`` (candidate + validation block; a
    truthy ``veto`` sets ``advisory["vetoed"]`` and ``summary["advisory_veto"]``) -> on the
    did GESS path ``review_control_group``. Statistics are never gated or altered and
    hooks consume no rng. A hook failure is recorded as ``advisory[<hook>] = {"error":
    ...}``. Payloads carry only summary statistics, never raw outcome values. With ``out``
    every hook call is logged in ``guidance_log.jsonl``.
    """
    if rng is None:
        raise ValueError("pass an explicit numpy Generator (reproducibility contract)")
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    eff_budget = _effective_budget(search_plan, budget)

    guidance_log_path: str | None = None
    if out is not None and guidance is not None:
        # No backend => no hook will ever log: recording a path to a file that
        # is never created misleads downstream readers (dogfood finding).
        log = GuidanceLog(Path(out) / "guidance_log.jsonl")
        guidance_log_path = str(log.path)
        guidance = LoggedBackend(guidance, log)  # one JSONL line per hook call

    # -- roles ----------------------------------------------------------------
    spec, frame = data.spec, data.df_input
    roles = {c: role for c, role in (roles or {}).items() if c in frame.columns}
    named = known_outcomes is None  # somebody named the columns of the bound spec
    declared = {c for c, role in roles.items() if role == "outcome"} | (
        {spec.outcome} - {None} if named else set(known_outcomes))
    guesses = set() if declared and not named else set(outcome_candidates or ())
    if profile is not None and not named and not declared:
        guesses |= set(profile.treatment_candidates)  # employment is an outcome, too
    first = {c for c, role in roles.items() if role in ("forcing", "covariate")} | (
        set(spec.forcing) if named else set())
    role_configs, role_space = [], None
    if profile is not None:
        role_configs, role_space = enumerate_role_configs(
            data, profile, design, known_outcomes=declared, roles=roles)
    barred = {(e["column"], e["role"]): e["reason"]
              for e in (role_space["excluded"] if role_space else ())}
    treatments = [c for c, role in roles.items() if role == "treatment"]
    shared = {} if profile is None else profile.shared(roles)

    def admit(c: DesignCandidate, bound: bool) -> tuple[DesignCandidate, str | None]:
        """A guessed candidate without the columns that cannot be running variables, and
        why it cannot be searched, if it cannot."""
        error = _candidate_error(c, frame)
        if error is not None or c.design != "rdd" or (bound and named):
            return c, error
        if treatments and c.treatment not in treatments:
            return c, f"the declared treatment is {' and '.join(treatments)}"
        reason = barred.get((c.treatment, "treatment")) or (
            "a declared outcome" if c.treatment in declared else None)
        if reason is not None:
            return c, f"{c.treatment}: {reason}"
        why = {}
        for z in c.forcing:
            x = frame[z].to_numpy(dtype=float, na_value=np.nan)
            alone = "may only number the rows, so it is searched alone"
            reason = barred.get((z, "forcing")) or (
                "a declared outcome" if z in declared else None) or not_measured(z, x) or (
                    alone if len(c.forcing) > 1 and numbers_rows(x) else None) or _cannot_decide(
                        z, c.treatment, shared)
            if reason is not None and roles.get(z) != "forcing":
                why[z] = reason
        kept = [z for z in c.forcing if z not in why]
        if not kept:
            return c, "no running variable left: " + "; ".join(f"{z}: {w}" for z, w in why.items())
        return c.model_copy(update={"forcing": kept}), None

    # -- config list (spec 6b: plan orders, never truncates) ------------------
    # Dedup identity is (search key, outcome), issue #31: the SEARCH never reads the
    # outcome, but a record is outcome-specific (its effects are those on ``c.outcome``).
    records: list[ConfigRecord] = []
    seen: set[tuple] = set()

    def enlist(c: DesignCandidate, source: str, bound: bool = False) -> bool:
        c, error = admit(c, bound)
        if (c.key(), c.outcome) in seen:
            return False
        seen.add((c.key(), c.outcome))
        records.append(ConfigRecord(candidate=c, source=source, error=error,
                                    status="invalid" if error else "pending"))
        return True

    ranked = [] if search_plan is None else [
        c for c in search_plan.ranked() if design in ("auto", c.design)]
    for c in ranked:
        enlist(c, "plan")
    n_exhaustive = sum(enlist(c, "exhaustive", bound=True)
                       for c in enumerate_configs(data, design))
    n_exhaustive += sum(enlist(c, "exhaustive") for c in role_configs)

    if named or not declared:
        guesses |= {r.candidate.outcome for r in records if r.candidate.outcome is not None}

    # -- pass 1: search, within budget -----------------------------------------
    joint = {(r.candidate.treatment, frozenset(r.candidate.forcing))
             for r in records if len(r.candidate.forcing) > 1}
    rdd = _Discontinuities(frame, eff_budget, rng, roles, first, declared, guesses,
                           next((c for c, role in roles.items() if role == "unit"), spec.unit),
                           shared, joint=len(joint))
    all_outcomes = {r.candidate.outcome for r in records} | {spec.outcome} | declared
    max_configs = eff_budget["max_configs"]
    datasets: dict[int, Dataset] = {}
    for i, rec in enumerate(r for r in records if r.status == "pending"):
        if max_configs is not None and i >= int(max_configs):
            rec.status = "skipped_budget"  # still listed, spec 6b
            continue
        c = rec.candidate
        try:
            ds = datasets[id(rec)] = _dataset_for(data, c, all_outcomes - {None})
            # Stamped BEFORE anything can fail (issue #1): a failed configuration needs
            # to know what missing values did to its rows most.
            rec.n_rows_input, rec.n_rows_used = ds.n_rows_input, ds.n_rows_used
            rec.row_loss = ds.top_row_loss()
            if c.design == "rdd":
                rdd.search(c.treatment, c.forcing)
        except _CONFIG_EXCEPTIONS as exc:
            rec.status, rec.error = "failed", str(exc)  # llr/p stay None, never fabricated

    # -- pass 2: examine what survives the correction ----------------------------
    designs = rdd.examine()
    asked = {(r.candidate.treatment, frozenset(r.candidate.forcing)) for r in records
             if r.status == "pending" and r.candidate.design == "rdd"}
    home: dict[int, int] = {}  # design -> the first configuration that holds it
    for i, rec in enumerate(records):
        if rec.status != "pending":
            continue
        c = rec.candidate
        hooks = _GuidanceHooks(guidance, c, rec.advisory)
        if c.design == "did":
            try:
                rec.llr, rec.p_value, rec.n_discoveries, rec.summary = _run_did(
                    datasets[id(rec)], eff_budget, rng, hooks, outcome_candidates or (),
                    _did_columns(data, c, all_outcomes - {None})[1])
                rec.status = "scanned"
            except _CONFIG_EXCEPTIONS as exc:
                rec.status, rec.error = "failed", str(exc)
            continue
        search = rdd.search(c.treatment, c.forcing)
        tests = list(search.tests)
        if len(c.forcing) > 1:  # a joint search includes every variable alone
            tests += [b for z in c.forcing if (c.treatment, frozenset([z])) not in asked
                      for b in rdd.search(c.treatment, [z]).tests]
        rec.error = search.reason  # a joint search can fail where single variables succeed
        rec.status = "failed" if not tests and rec.error is not None else "scanned"
        if rec.status == "failed":
            continue
        tests.sort(key=lambda b: (b.p_value, -b.llr))
        if not tests:  # nothing was left to search, so there is no number to report
            rec.llr = rec.p_value = rec.p_corrected = float("nan")
            rec.summary = {"design": "rdd", "note": search.note, "top_discoveries": [],
                           "effects": {}, "effects_by_outcome": {}}
            continue
        rec.llr, rec.p_value, rec.p_corrected = (
            tests[0].llr, tests[0].p_value, tests[0].p_corrected)
        rec.n_discoveries = sum(b.significant for b in tests)
        rec.summary = _rdd_summary(c, tests, rdd.designs, frame, hooks,
                                   int(eff_budget["report_top_m"]))
        for b in tests:
            home.setdefault(id(rdd.designs.get(id(b))), i)
    panels = [r for r in records if r.status == "scanned" and r.candidate.design == "did"]
    p = np.array([r.p_value for r in panels], dtype=float)
    # a treatment that was searched counts, even where nothing can be said about its group
    q = benjamini_hochberg(np.where(np.isnan(p), 1.0, p))
    for rec, value in zip(panels, np.where(np.isnan(p), np.nan, q), strict=True):
        rec.p_corrected = float(value)

    def rank(i: int) -> tuple[float, float, float]:
        r = records[i]
        p, q, llr = (x if np.isfinite(x) else np.inf for x in (r.p_value, r.p_corrected, -r.llr))
        return q, p, llr

    scanned = [i for i, r in enumerate(records) if r.status == "scanned"]
    usable = designs and designs[0].status in ("credible", "design")
    best_index = home[id(designs[0])] if usable else min(scanned, key=rank, default=None)
    searched = {
        "n_total": len(records),
        "n_scanned": len(scanned),
        "n_skipped_budget": sum(r.status == "skipped_budget" for r in records),
        "n_failed": sum(r.status == "failed" for r in records),
        "n_invalid": sum(r.status == "invalid" for r in records),
        "budget": eff_budget,
        "plan_candidates": len(ranked),
        "exhaustive_candidates": n_exhaustive,
        "n_places_tested": sum(len(s.tests) for s in rdd.searches.values()),
        # what a reader would take for searched, in plain sentences
        "notes": [
            f"{t}: pairs were formed of the {MOST_PAIRED} running variables that go most with it. "
            f"Searched only alone and all together: {all_of(rest)}"
            for t, rest in (role_space or {}).get("not_paired", {}).items()
        ] + rdd.notes(),
        # Role-space coverage (always present): what was enumerated beyond the
        # bound spec and what was excluded, with reasons, never silent.
        "role_space": (
            {k: v for k, v in role_space.items() if k != "excluded"}
            if role_space is not None else None
        ),
        "excluded": list(role_space["excluded"]) if role_space is not None else [],
    }
    rdd_records = [r for r in records if r.candidate.design == "rdd"]
    asked_for = [r for r in rdd_records if not treatments or r.candidate.treatment in treatments]
    status, reason = _verdict(designs, asked_for) if design != "did" else (None, None)
    report = DiscoverReport(
        configs=records,
        searched=searched,
        best_index=best_index,
        guidance_log_path=guidance_log_path,
        designs=designs,
        status=status,
        reason=reason,
    )
    if out is not None:
        report.save(out)
    return report
