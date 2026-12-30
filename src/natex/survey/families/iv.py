"""Instrument family: every treatment and outcome, seen through the declared instruments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.estimate.iv2sls import _WEAK_F_THRESHOLD, IVEstimate
from natex.intake.analyst import IntakeReport
from natex.iv.assignment import MIN_GROUPS, OTHER_ROWS
from natex.iv.study import (
    InstrumentStudy,
    Pair,
    binned,
    hold_fixed,
    is_flag,
    one_by_one,
    push,
    study_instruments,
)
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    declared_outcomes,
    outcome_columns,
    time_like_columns,
    treatment_columns,
)
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.sweep.columns import build_table, format_number


# ---------------------------------------------------------------------------------------
# saying it in words
# ---------------------------------------------------------------------------------------


def _list(names: list[str], most: int = 4) -> str:
    """a, b and c"""
    if len(names) > most:
        names = [*names[: most - 1], f"{len(names) - most + 1} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _p(p: float) -> str:
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.2g}"


def _estimate(est: IVEstimate) -> str:
    """The estimate with its Anderson-Rubin interval."""
    if est.ar_kind != "interval":
        return f"{format_number(est.tau)} (the data set no limit to it)"
    low, high = map(format_number, est.ar_ci)
    return f"{format_number(est.tau)} (95% interval {low} to {high})"


def _instruments(pair: Pair) -> str:
    """The instruments as the subject of a sentence."""
    return _list([name.removesuffix(OTHER_ROWS) for name in pair.stage.names])


def _step(pair: Pair) -> str:
    """The change in the instruments that effects are quoted for."""
    names = pair.stage.names
    if len(names) > 1:
        return f"for one standard deviation more of {_instruments(pair)} taken together"
    if names[0].endswith(OTHER_ROWS):
        return (f"where the other rows of the same {_instruments(pair)} have one standard "
                f"deviation more {pair.treatment}")
    if is_flag(pair.stage.z):
        return f"where {names[0]} is 1"
    return f"for one standard deviation more of {names[0]}"


def _first_stage(pair: Pair, study: InstrumentStudy) -> str:
    size = format_number(abs(pair.treatment_step))
    draws = f"{pair.estimate.n_used:,} rows" if study.level.by_row else (
        f"{pair.estimate.n_groups} independent draws, because {study.level.how}")
    return (f"{pair.treatment} is {size} {'higher' if pair.treatment_step > 0 else 'lower'} "
            f"{_step(pair)} (first stage F = {format_number(pair.stage.relation.f)}, {draws}).")


def _limits(pair: Pair, explain: bool) -> str:
    """What was checked, and what no table can show."""
    z, y, est = _instruments(pair), pair.outcome, pair.estimate
    checked = len(pair.checked_columns)
    text = (f"None of the {checked} other columns moves with {z}. " if checked > 1
            else f"{pair.checked_columns[0]} does not move with {z}. " if checked
            else f"The table has no other column to check {z} against. ")
    if est.j_p is not None:
        text += f"The {len(pair.stage.names)} instruments agree ({_p(est.j_p)}). "
    text += f"No table can show that {pair.treatment} is the only way from {z} to {y}"
    if explain:
        text += (f": a direct effect of {format_number(pair.explains_away)} {_step(pair)} "
                 f"({format_number(pair.explains_away / pair.outcome_sd)} standard deviations of "
                 f"{y}) would be enough to explain the result away")
    return text + "."


# ---------------------------------------------------------------------------------------
# judging one treatment and one outcome
# ---------------------------------------------------------------------------------------

_REFUTED = ("That an instrument works only through the treatment can be refuted, as here, but "
            "never proven.")


def _judge(
    pair: Pair, others: pd.DataFrame, n_pairs: int, given: bool, known: set[str]
) -> tuple[str, str]:
    """Verdict on one pair, and what it rests on.

    ``others`` are the table's columns over the rows used, ``given`` says that
    the user named the treatment, ``known`` are columns measured after it.
    """
    t, y, z, est = pair.treatment, pair.outcome, _instruments(pair), pair.estimate
    one = len(pair.stage.names) == 1
    moves, was = ("moves", "was") if one else ("move", "were")
    if pair.contradictory:
        alone = [f"{name} alone gives {format_number(e.tau)}"
                 for name, e in one_by_one(pair).items()]
        return "null", (
            f"But the instruments contradict each other about the effect of {t} on {y} "
            f"({_list(alone)}; {_p(est.j_p)}), so at least one of them reaches {y} without {t}. "
            + _REFUTED)
    if pair.related and y not in known:
        moved = [*([y] if pair.q <= ALPHA else []), *pair.related_columns]
        return "inconclusive", (
            f"But {z} {moves} {_list(moved)} as well. What was measured after {t} may move; what "
            f"was settled before must not, or {z} {was} not handed out blindly. Declare the outcomes to "
            f"tell the two apart. No table can show that {t} is the only way from {z} to them.")
    if pair.related:
        columns = [c for c in pair.related_columns if c in others][:5]
        doubt = (f"If that was settled before, {z} {was} not handed out blindly" if columns else
                 "The rows that do report it are then no fair comparison")
        text = (f"But {z} also {moves} {_list(pair.related_columns)}. {doubt}, and the effect of "
                f"{t} on {y} that follows, {_estimate(est)}, cannot be trusted")
        if columns:
            held = hold_fixed(pair, others[columns])
            if np.isfinite(held.tau):
                text += f"; among rows with the same {_list(columns)} it is {_estimate(held)}"
            text += f". If {_list(columns)} came after {t}, declare it as an outcome"
        return "inconclusive", (
            f"{text}. No table can show that {t} is the only way from {z} to {y}.")
    if not pair.q <= ALPHA:
        many = f"none of the {n_pairs} pairs of treatment and outcome shows a clear effect; the " \
               f"closest is {t} on {y} with" if n_pairs > 1 else f"{y} did not clearly move with " \
               f"it: the effect of {t} is"
        return "design", f"But {many} {_estimate(est)}. {_limits(pair, False)}"
    open_roles = not given and y not in known
    if open_roles and abs(pair.relation.r) >= abs(pair.stage.relation.r):
        return "inconclusive", (
            f"But {z} {moves} {y} even more than {t}. If {y} is the treatment, declare it; if {t} "
            f"is, there must be a second way from {z} to {y}. {_limits(pair, False)}")
    if open_roles and is_flag(pair.y) and not is_flag(pair.t):
        return "inconclusive", (
            f"But {z} {moves} {t} more than the yes/no column {y}, so it is open which of the two "
            f"is the treatment. Declare the treatment. {_limits(pair, False)}")
    if pair.overshoots:
        return "null", (
            f"But {z} {moves} {y} more than {t} could: the effect of {t} would have to be at least "
            f"{format_number(min(map(abs, est.ar_ci)))}, more than all the variation of {y} "
            f"(standard deviation {format_number(pair.outcome_sd)}). Most likely there is a "
            f"second way from {z} to {y}. {_REFUTED}")
    tried = f" after correcting for {n_pairs} pairs of columns" if n_pairs > 1 else ""
    unit = "" if is_flag(pair.t) else f" per unit of {t}"
    text = f"{y} moves with it: the effect of {t} is {_estimate(est)}{unit}, {_p(pair.q)}{tried}."
    if open_roles:
        text += (f" This takes {t} as the treatment and {y} as measured after it; declare both if "
                 "that is wrong.")
    elif y not in known:
        text += (f" This takes {y} as measured after {t}; if it was settled before, {z} {was} not "
                 "handed out blindly.")
    return "credible", f"{text} {_limits(pair, pair.explains_away > 0)}"


# ---------------------------------------------------------------------------------------
# the family
# ---------------------------------------------------------------------------------------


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
    """Try all treatments and outcomes with the declared instruments.

    ``artifacts`` get what a figure needs: ``first_stage`` and
    ``reduced_form`` (dots with intervals: the instrument against treatment and
    outcome, plus the straight ``line``), their labels, the ``estimate``, and
    ``moved``: how strongly the instruments move every column of the table.
    """
    dropped = {c: "is not in the table" for c in declared.instruments if c not in df.columns}
    if declared.treatment in declared.instruments:
        dropped[declared.treatment] = "is the declared treatment"
    pool = [c for c in declared.instruments if c not in dropped]
    diagnostics: dict = {"caveats": [FAMILIES["iv"].caveat], "pool": pool}

    def result(status: str, reason: str, **numbers) -> FamilyResult:
        if dropped:
            diagnostics["dropped_instruments"] = dropped
        return FamilyResult(
            family="iv", status=status, reason=reason, key_numbers=numbers,
            diagnostics=diagnostics,
            no_figure_reason=None if artifacts else "no figure: no treatment and outcome to draw")

    if not pool:
        return result("needs_input", "no usable declared instrument column ("
                      + "; ".join(f"{c} {why}" for c, why in dropped.items()) + ")")
    table = build_table(df)
    numeric = {c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    known = {*declared.outcomes, *declared_outcomes(intake)}
    given = declared.treatment is not None
    treatments = treatment_columns(intake, df, declared, exclude={*pool, *known})
    if not given:
        measured = [v.source for v in table.of_kind("numeric") if v.source not in {*pool, *known}]
        treatments = [*dict.fromkeys((*treatments, *measured))]
    outcomes = outcome_columns(intake, df, declared, exclude={*pool, declared.treatment})
    text_columns = [c for c in (declared.treatment, *declared.outcomes)
                    if c is not None and c not in numeric]
    if text_columns:
        return result("needs_input", f"{_list(text_columns)} has to be a number or a yes/no "
                      "column of the table to serve as a treatment or an outcome")

    times = {*time_like_columns(intake), *(v.source for v in table.of_kind("time"))}
    study = study_instruments(
        df, table, pool, [c for c in treatments if c in numeric],
        [c for c in outcomes if c in numeric], rng=fam_rng, known_outcomes=known,
        unit=declared.unit or (table.panel.unit if table.panel else None),
        times=times | ({declared.time} if declared.time else set()))
    dropped.update(study.dropped)
    if study.level is None:
        return result("inconclusive", ". ".join(f"{c} {why}" for c, why in study.dropped.items())
                      + f". An instrument needs at least {MIN_GROUPS} independent draws to be "
                      "told apart from whatever else sets the rows apart.")
    level = study.level
    numbers = {"n_discovery": study.n_discovery, "n_estimation": study.rows.size,
               "n_groups": level.n_groups, "n_pairs": len(study.pairs)}
    diagnostics["level"] = {"column": level.column, "n_groups": level.n_groups, "how": level.how}
    if study.n_discovery:
        diagnostics["split"] = (
            f"instruments picked on {study.n_discovery:,} rows, everything else computed from "
            f"the other {study.rows.size:,} rows")
    diagnostics["first_stages"] = [
        {"treatment": s.treatment, "instruments": s.names, "F": s.relation.f, "p": s.relation.p,
         "r": s.relation.r} for s in study.stages]
    relevant = [s for s in study.stages if s.relevant]
    if not relevant:
        target = declared.treatment if given else "any column that could be the treatment"
        text = f"{_list(pool)} {'does' if len(pool) == 1 else 'do'} not clearly move {target}"
        if study.stages:
            best = max(study.stages, key=lambda s: np.nan_to_num(s.relation.f, nan=-1.0))
            numbers["first_stage_F"] = best.relation.f
            if np.isfinite(best.relation.f):
                text += (f" (first stage F = {best.relation.f:.2g}"
                         f"{'' if given else f' at best, for {best.treatment}'}; at least "
                         f"{_WEAK_F_THRESHOLD:.0f} is needed)")
        return result("inconclusive", text + ", so nothing follows about its effects.", **numbers)
    if not study.pairs:
        verb = "moves" if len(relevant[0].names) == 1 else "move"
        return result("inconclusive", f"{_list(relevant[0].names)} {verb} "
                      f"{relevant[0].treatment}, but the table has no column that could be its "
                      "outcome.", first_stage_F=relevant[0].relation.f, **numbers)

    others = df.iloc[study.rows].reset_index(drop=True)
    judged = [(pair, *_judge(pair, others, len(study.pairs), given, known))
              for pair in study.pairs]
    # A finding first, then what looks like one but fails a check, then a design without an effect.
    order = {"credible": 0, "null": 1, "inconclusive": 1, "design": 2}
    pair, status, text = min(judged, key=lambda j: (
        order[j[1]] if j[1] != "inconclusive" or j[0].q <= ALPHA else 3,
        -abs(j[0].stage.relation.r), j[0].q, j[0].estimate.ar_p))
    more = [f"{p.outcome} by {_estimate(p.estimate)}" for p, verdict, _ in judged
            if verdict == status == "credible" and p is not pair and p.treatment == pair.treatment]
    if more:
        text += f" {pair.treatment} also moves {_list(more)}."
    est = pair.estimate
    diagnostics.update(
        treatment=pair.treatment, outcome=pair.outcome, selected=pair.stage.names,
        other_columns={"checked": len(pair.checked), "moved": pair.related},
        pairs=[{"treatment": q.treatment, "outcome": q.outcome, "verdict": verdict,
                "tau": q.estimate.tau, "ar_ci": q.estimate.ar_ci, "p": q.estimate.ar_p,
                "q": q.q, "first_stage_F": q.stage.relation.f, "j_p": q.estimate.j_p,
                "also_moved": q.related_columns} for q, verdict, _ in judged])
    if len(pair.stage.names) > 1:
        diagnostics["each_instrument"] = {
            name: {"tau": e.tau, "ar_ci": e.ar_ci} for name, e in one_by_one(pair).items()}
    numbers.update(
        n_selected=len(pair.stage.names), first_stage_F=pair.stage.relation.f,
        partial_r2=est.partial_r2, tau=est.tau, se=est.se, ci_low=est.ci[0], ci_high=est.ci[1],
        j_p=est.j_p, ar_kind=est.ar_kind, ar_p=est.ar_p, ar_q=pair.q,
        effective_groups=est.extras.get("effective_groups"),
        direct_effect_to_explain=pair.explains_away,
        direct_effect_to_explain_sd=pair.explains_away / pair.outcome_sd)
    if est.ar_ci is not None:
        numbers.update(ar_ci_low=est.ar_ci[0], ar_ci_high=est.ar_ci[1])
    _draw(artifacts, pair, study, others)
    return result(status, f"{_first_stage(pair, study)} {text}", **numbers)


def _draw(artifacts: dict, pair: Pair, study: InstrumentStudy, others: pd.DataFrame) -> None:
    """The arrays behind the figure: instrument against treatment, and against outcome."""
    names, z = pair.stage.names, pair.stage.z
    plain = len(names) == 1
    x = z[:, 0] if plain else push(z, pair.t)
    source = names[0].removesuffix(OTHER_ROWS).split(" = ")[0]
    label = (names[0] if plain and not names[0].endswith(OTHER_ROWS) else
             f"{pair.treatment} in the other rows of the same {source}" if plain else
             f"{pair.treatment} as predicted by {_instruments(pair)}")
    named = next((c for c in (study.level.column, source) if c in others
                  and not pd.api.types.is_numeric_dtype(others[c])), None)
    dots = None if named is None else others[named].to_numpy(dtype=object)

    def panel(v: np.ndarray, column: str) -> dict:
        ok = np.isfinite(x) & np.isfinite(v)
        slope, at_zero = np.polyfit(x[ok], v[ok], 1)
        ends = np.array([x[ok].min(), x[ok].max()])
        return {**binned(x, v, pair.group, dots), "ylabel": column,
                "line": (ends, at_zero + slope * ends)}

    role = {pair.treatment: "treatment", pair.outcome: "outcome"}
    moved = [(pair.treatment, pair.stage.relation, float("nan")),
             (pair.outcome, pair.relation, pair.q),
             *((name, relation, pair.related.get(name, float("nan")))
               for name, relation in pair.checked.items())]
    artifacts.update(
        estimate=pair.estimate, treatment=pair.treatment, outcome=pair.outcome,
        instruments=names, xlabel=label, step=_step(pair),
        first_stage=panel(pair.t, pair.treatment), reduced_form=panel(pair.y, pair.outcome),
        moved=[{"name": name, "r": r.r, "low": r.low, "high": r.high, "p": r.p,
                "role": role.get(name, "also moved" if name in pair.related else "not moved")}
               for name, r, _ in moved])
