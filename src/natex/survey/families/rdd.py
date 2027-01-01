"""Discontinuity family: where a treatment switches along a running variable, and what moved
there. The search and the verdict are those of :func:`natex.discover.discover`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import discover
from natex.intake.analyst import IntakeReport
from natex.rdd.evidence import Design
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    FamilyResult,
    declared_outcomes,
    first_candidate_index,
    mechanical_step,
    outcome_columns,
    treatment_columns,
)
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.sweep.local import local_fit
from natex.words import all_of


def rdd_dataset(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> Dataset:
    """The prepared table, bound to the roles of the first ranked rdd candidate, else to the
    declared or first treatment, the first outcome guess and every running variable."""
    frame, _ = intake.prep_plan.apply(df)
    index = first_candidate_index(intake, "rdd")
    if index is not None:
        c = intake.search_plan.ranked()[index]
        treatment, outcome, forcing = c.treatment, c.outcome, list(c.forcing)
    else:
        treatments = treatment_columns(intake, frame, declared)
        if not treatments:
            raise ValueError("no treatment candidate available for a constructed rdd spec")
        treatment = treatments[0]
        outcome = next((g.column for g in intake.understanding.outcomes
                        if g.column != treatment and g.column in frame.columns), None)
        forcing = [c for c in intake.profile.forcing_candidates
                   if c in frame.columns and c not in (treatment, outcome)]
    return Dataset(frame, DatasetSpec(
        treatment=treatment, outcome=outcome, forcing=forcing, covariates=forcing))


def _with_gappy_columns(intake: IntakeReport, declared: DeclaredInputs | None) -> IntakeReport:
    """The plan without the columns that it leaves out because most values are missing, or
    although somebody declared them. Elsewhere a gap costs the whole row; here every step
    uses the rows it needs."""
    keep = {c.name for c in intake.profile.columns if c.n_unique > 1 and c.missing_frac > 0.5}
    if declared is not None:
        keep |= {declared.treatment, declared.unit, *declared.outcomes, *declared.cutoffs}
    plan = intake.prep_plan
    drop = [c for c in plan.drop_cols if c not in keep]
    return replace(intake, prep_plan=plan.model_copy(update={"drop_cols": drop}))


def declared_roles(intake: IntakeReport, declared: DeclaredInputs | None) -> dict[str, str]:
    """Column -> role, as far as somebody stated it: the survey's arguments, then the plan."""
    roles = dict(intake.prep_plan.column_roles)
    if declared is None:
        return roles
    if declared.treatment is not None:
        roles = {c: role for c, role in roles.items() if role != "treatment"}
        roles[declared.treatment] = "treatment"
    if declared.outcomes:
        roles = {c: role for c, role in roles.items() if role != "outcome"}
        roles |= dict.fromkeys(declared.outcomes, "outcome")
    # a cutoff is one of a running variable; one in time stays with the search over time
    roles |= dict.fromkeys(set(declared.cutoffs) - intake.profile.times(), "forcing")
    roles |= {c: role for c, role in ((declared.time, "time"), (declared.unit, "unit")) if c}
    return roles


def _figure_data(d: Design, frame: pd.DataFrame) -> dict:
    """Everything a figure of one design needs, with nothing left to compute.

    ``running_values`` are in the units of the fit (``running_scale``: "linear", "log10", "date",
    or "distance" from a boundary in several variables); NaN marks rows that take no part.
    Every pair of lines is ((level at the cutoff, slope) below, (level, slope) above).
    """
    def values(name: str) -> np.ndarray:
        return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    b, t = d.boundary, values(d.treatment)
    one = len(b.running) == 1
    fit = local_fit(b.position, t, b.cutoff, "jump")
    return {
        "treatment": d.treatment, "treatment_values": t, "treatment_lines": fit.lines,
        "treatment_bandwidth": fit.bandwidth, "treated_below": b.below, "treated_above": b.above,
        "running": d.running, "running_values": b.position,
        "running_scale": "distance" if not one else
        b.running[0].transform if b.running[0].transform in ("log10", "date") else "linear",
        "cutoff": b.cutoff, "cutoff_interval": b.interval, "where": d.where,
        # in two variables the place is a line, normal . (row - center) / scale = 0
        "line": {"values": [v.values for v in b.running], "normal": b.normal, "scale": b.scale,
                 "center": b.center} if len(b.running) == 2 else None,
        "outcomes": [{
            "name": o.outcome + (f" ({all_of(list(o.held), 3)} held constant)" if o.held else ""),
            "values": values(o.outcome) - (0.0 if o.taken_out is None else o.taken_out),
            "lines": o.lines,
            "bandwidth": o.bandwidth, "effect": o.estimate, "low": o.low, "high": o.high,
            "p_corrected": o.p_corrected, "moved": o.moved, "note": o.note,
        } for o in d.outcomes if o.reason is None],
        "status": d.status, "reason": d.reason,
    }


def _headline(d: Design):
    """The outcome that speaks for a design: the clearest one that moved, else the clearest."""
    measured = [o for o in d.outcomes if o.reason is None]
    return min(measured, key=lambda o: (not o.moved, o.p_value), default=None)


def _open_questions(d: Design) -> list[str]:
    """What a usable design leaves unanswered."""
    out = []
    if d.boundary.mixed is not None:
        out.append(f"{d.boundary.mixed.sum()} rows at {d.where} are left out: some are treated "
                   "and some are not, as if the values had been rounded after the rule was applied")
    if d.sorting.passed is None:
        why = d.sorting.note or "too few rows to notice if their number doubled at the cutoff"
        out.append(f"whether rows chose their side cannot be judged: {why}")
    if not any(np.isfinite(v["p_value"]) for v in d.balance.values()):
        out.append("no testable column is declared as fixed before the treatment, so nothing "
                   "shows that the two sides are otherwise alike")
    out += [f"{o.outcome} is {o.note}" for o in d.outcomes if o.note]
    if d.also_changes:
        names = ", ".join(c["column"] for c in d.also_changes)
        out.append(f"also changes at {d.where}: {names} (an effect of the treatment, or a rival "
                   "explanation)")
    return out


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
    intake = _with_gappy_columns(intake, declared)
    data = rdd_dataset(df, intake, declared)
    frame, roles = data.df_input, declared_roles(intake, declared)
    known = declared_outcomes(intake) if declared is None or not declared.outcomes else set(
        declared.outcomes)
    rep = discover(
        data, design="rdd", search_plan=intake.search_plan, rng=fam_rng, budget=budget,
        out=fam_dir, profile=intake.profile, known_outcomes=known, roles=roles,
        outcome_candidates=outcome_columns(intake, df, declared),
    )
    left_out = len(df) - len(frame)
    plan_rows = [f"the plan for this table keeps {len(frame)} of {len(df)} rows"]
    diagnostics = {
        "caveats": [FAMILIES["rdd"].caveat, *(plan_rows if left_out else []),
                    *rep.searched["notes"]],
        "searched": rep.searched,
        "designs": [d.to_dict() for d in rep.designs],
        "effects": [
            {"treatment": d.treatment, "running": d.running, "where": d.where,
             "design_status": d.status, "outcome": o.outcome, "effect": o.estimate,
             "low": o.low, "high": o.high, "p_value": o.p_value, "p_corrected": o.p_corrected,
             "moved": o.moved, "reason": o.reason, "note": o.note, "held_constant": list(o.held)}
            for d in rep.designs for o in d.outcomes],
        "not_tested": [{"treatment": r.candidate.treatment, "running": r.candidate.forcing,
                        "reason": r.error} for r in rep.configs if r.error],
        # the best usable design at which each outcome could be measured
        "effects_by_outcome": {},
    }
    for r in sorted((r for r in rep.configs if r.summary.get("effects_by_outcome")),
                    key=lambda r: (r is not rep.best(), r.p_corrected, -r.llr)):
        for outcome, block in r.summary["effects_by_outcome"].items():
            if "error" not in block:
                diagnostics["effects_by_outcome"].setdefault(outcome, {
                    "treatment": r.candidate.treatment, "forcing": r.candidate.forcing,
                    "llr": r.llr, "p_value": r.p_corrected, **block})
    status, reason = rep.status, rep.reason
    steps = [e["column"] for e in rep.searched["excluded"]
             if e["role"] == "treatment" and "deterministic step" in e["reason"]]
    if steps:
        column = mechanical_step(frame, steps[0], declared, intake)
        diagnostics["mechanical_step"] = {"treatment": steps[0], "column": column}
        words = (f"{steps[0]} is a deterministic step in the time column {column}: before and "
                 "after are the only groups to compare, which the search over time (natex "
                 "sweep) covers")
        diagnostics["caveats"].append(words)
        if not rep.searched["role_space"]["treatments"]:
            status, reason = "inconclusive", words
    best = rep.best()
    key_numbers = {
        "n_configs_scanned": rep.searched["n_scanned"],
        "n_places_tested": rep.searched["n_places_tested"], "n_designs": len(rep.designs),
    }
    if best is None:
        return FamilyResult(
            family="rdd", status=status, reason=reason, key_numbers=key_numbers,
            diagnostics=diagnostics, no_figure_reason="no figure: nothing could be tested")
    diagnostics["best_candidate"] = best.candidate.model_dump()
    key_numbers |= {"llr": best.llr, "p_value": best.p_value, "p_corrected": best.p_corrected}
    spec = {"treatment": best.candidate.treatment, "outcome": best.candidate.outcome,
            "forcing": best.candidate.forcing}
    if rep.designs:
        d, b = rep.designs[0], rep.designs[0].boundary
        diagnostics["caveats"] += _open_questions(d) if d.status in ("credible", "design") else []
        key_numbers |= {
            "cutoff": d.cutoff, "cutoff_low": d.interval[0], "cutoff_high": d.interval[1],
            "treated_below": b.below, "treated_above": b.above, "llr": b.llr,
            "p_value": b.p_value, "p_corrected": b.p_corrected, "density_p": d.sorting.p_value,
            "density_ratio": d.sorting.ratio, "n_rows": d.n_rows,
            "n_rows_lost": d.n_rows_lost + left_out,
        }
        o = _headline(d)
        spec = {"treatment": d.treatment, "outcome": None if o is None else o.outcome,
                "forcing": d.running}
        if o is not None:
            diagnostics["headline_outcome"] = o.outcome
            key_numbers |= {
                "effect": o.estimate, "effect_low": o.low, "effect_high": o.high,
                "effect_p": o.p_value, "effect_p_corrected": o.p_corrected,
                "effect_per_treated": o.per_treated,
                "effect_per_treated_low": o.per_treated_low,
                "effect_per_treated_high": o.per_treated_high,
            }
    # DEE compares rows that are alike in every running variable, not only in those of the rule,
    # but never in something that the treatment itself moves
    moved = {o.outcome for o in rep.designs[0].outcomes if o.moved} if rep.designs else set()
    taken = {spec["treatment"], spec["outcome"], *moved}
    every = [c for c in rep.searched["role_space"]["forcing"] if c not in taken]
    fixed = [c for c, role in roles.items() if role == "covariate" and c in frame.columns
             and c not in {*taken, *every}]
    ds = Dataset(frame, DatasetSpec(**{**spec, "forcing": every}, covariates=[*every, *fixed]))
    artifacts.update(
        designs=[_figure_data(d, frame) for d in rep.designs],
        dee={"ds": ds, "designs": rep.designs},
    )
    return FamilyResult(family="rdd", status=status, reason=reason, key_numbers=key_numbers,
                        diagnostics=diagnostics)
