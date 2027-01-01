"""Instrument family: every treatment and outcome, seen through the declared instruments."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import name_words
from natex.estimate.iv2sls import IVEstimate
from natex.intake.analyst import IntakeReport
from natex.iv.assignment import MANY_VALUES, MIN_GROUPS, OTHER_ROWS, clock
from natex.iv.pipeline import complete
from natex.iv.study import (
    AS_DECLARED,
    FirstStage,
    InstrumentStudy,
    Pair,
    Relation,
    binned,
    hold_fixed,
    is_flag,
    never_both,
    one_by_one,
    relate,
    repeats,
    study_instruments,
)
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    FamilyResult,
    declared_outcomes,
    outcome_columns,
    size_text,
    time_like_columns,
    treatment_columns,
    with_codes,
)
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.sweep.columns import build_table, format_number
from natex.words import any_of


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


def _estimate(pair: Pair, est: IVEstimate, tried: int = 1) -> str:
    """The estimate with its Anderson-Rubin interval, and the pairs that this allows for."""
    tau = size_text(est.tau, pair.y_flag)
    if est.ar_kind != "interval":
        return f"{tau} (the data put no limit on it)"
    low, high = (size_text(end, pair.y_flag, "") for end in est.ar_ci)
    allowing = f", allowing for {tried} pairs" if tried > 1 else ""
    return f"{tau} (95% interval {low} to {high}{allowing})"


def _names(stage: FirstStage) -> list[str]:
    """The instruments as the table knows them: the arms of a trial are the one column arm."""
    names = [name.removesuffix(OTHER_ROWS) for name in stage.names]
    columns = [name.split(" = ")[0] for name in names]
    return [*dict.fromkeys(c if stage.arms or columns.count(c) > 1 else name
                           for c, name in zip(columns, names, strict=True))]


def _instruments(stage: FirstStage) -> tuple[str, str, str]:
    """The instruments as the subject of a sentence, and the verbs that go with it."""
    names = _names(stage)
    return (_list(names), "moves", "was") if len(names) == 1 else (_list(names), "move", "were")


def _step(pair: Pair) -> str:
    """The change in the instruments that effects are quoted for."""
    names = pair.stage.names
    z, moves, _ = _instruments(pair.stage)
    if pair.stage.arms:
        least, most = pair.stage.arms
        return f"where {z} is {most} instead of {least}"
    if len(names) > 1:
        return (f"where {z} {'predicts' if moves == 'moves' else 'predict'} one standard deviation "
                f"more of {pair.treatment}")
    if names[0].endswith(OTHER_ROWS):
        return (f"where the {'share with' if pair.t_flag else 'average of'} {pair.treatment} among "
                f"the other rows of the same {z} is one standard deviation higher")
    if is_flag(pair.stage.z):  # "arm = letter" is a statement already
        return f"where {names[0]}{'' if ' = ' in names[0] else ' is 1'}"
    return f"for one standard deviation more of {names[0]}"


def _first_stage(pair: Pair, study: InstrumentStudy) -> str:
    size, stage = pair.stage.size, pair.stage
    way = ("more" if size > 0 else "less") + " common" if pair.t_flag else (
        "higher" if size > 0 else "lower")
    half = (" in the half of the table that did not choose the instruments"
            if study.n_discovery else "")
    draws = (f"each of the {stage.relation.n:,} rows{half} counts as a draw of its own"
             if study.level.by_row else
             f"{stage.relation.n_groups:,} independent draws{half}, because {study.level.how}")
    if pair.cluster.ndim > 1:
        draws += f"; what several of them share in the same {study.within} is allowed for"
    within = f" in the same {study.within}" if study.within else ""
    strength = ("every row follows it" if stage.relation.r**2 > 1 - 1e-9 else
                f"first stage F = {format_number(stage.relation.f)}")
    return (f"{pair.treatment} is {size_text(abs(size), pair.t_flag)} {way} {_step(pair)}{within} "
            f"({strength}; {draws}).")


def _limits(pair: Pair, explain: bool) -> str:
    """What was checked, and what no table can show."""
    z, moves, _ = _instruments(pair.stage)
    y, est = pair.outcome, pair.estimate
    checked, untested = len(pair.checked_columns), pair.untested_columns
    text = (f"None of the {checked} other columns clearly moves with {z}. " if checked > 1
            else f"{pair.checked_columns[0]} does not clearly move with {z}. " if checked
            else f"The table has no other column to check {z} against. ")
    if again := pair.settled:
        one = len(again) == 1
        text += (f"{_list(again)} go{'es' * one} with {z} in every row; if "
                 f"{'it is' if one else 'they are'} more than "
                 f"{'another name' if one else 'other names'} for {z}, their effects cannot be "
                 "told apart. ")
    if untested:
        text += (f"{_list(untested)} cannot be compared (reported in too few rows, or only for one "
                 f"value of {z}). ")
    if left := [*pair.instead]:
        one = len(left) == 1
        text += (f"{_list(left)} become{'s' * one} rarer where {pair.treatment} becomes more "
                 f"common, so for some the alternative to {pair.treatment} is "
                 f"{left[0] if one else 'one of these'}. ")
    if est.j_p is not None:
        who = f"values of {z}" if moves == "moves" else "instruments"
        text += f"The {who} do not contradict each other ({_p(pair.j_q)}). "
    text += f"No table can show that {pair.treatment} is the only way from {z} to {y}"
    if explain:
        text += (f": a direct effect of {size_text(pair.explains_away, pair.y_flag)} {_step(pair)} "
                 f"({format_number(pair.explains_away / pair.outcome_sd)} standard deviations of "
                 f"{y}) would be enough to explain the result away")
    return text + "."


# ---------------------------------------------------------------------------------------
# judging one treatment and one outcome
# ---------------------------------------------------------------------------------------


def _other_arms(pair: Pair, others: pd.DataFrame) -> tuple[list[str], str]:
    """The moved columns that nobody has together with an instrument, and what to do about them."""
    names = [name for name in pair.stage.names if name in others]
    arms = [c for c in pair.related_columns if c in others
            and pd.api.types.is_numeric_dtype(others[c])
            and any(never_both(others[c].to_numpy(), others[name].to_numpy()) for name in names)]
    return arms, (f" If {_list([*names, *arms])} are arms of one trial, declare them all as "
                  "instruments." if arms else "")


def _doubt(pair: Pair, others: pd.DataFrame, study: InstrumentStudy, times: set[str],
           clocks: set[str]) -> str:
    """What else the instruments move, what remains when it is held fixed, and what to do. A
    date of birth is one of the ``times``, but none of the ``clocks`` of the table."""
    t, y = pair.treatment, pair.outcome
    z, moves, was = _instruments(pair.stage)
    # Years and villages set rows apart; an income is something that could be moved.
    apart = [c for c in pair.related_columns if c in others and (
        c in times or not pd.api.types.is_numeric_dtype(others[c]))][:3]
    moved = [c for c in pair.related_columns if c not in apart]
    columns = [c for c in moved if c in others][:5]
    # who reports the outcome decides which rows are compared; another column's gaps do not
    gaps = {f"whether {c} is reported": c for c in others if c not in (t, y)}
    text = "But "
    if apart:
        ways = " and ".join(f"from one {c} to another" for c in apart)
        text += (f"{z} {'differs' if moves == 'moves' else 'differ'} {ways}, and so may everything "
                 f"else that acts on {y}. ")
    if moved:
        text += (f"{z} also {moves} {_list(moved)}. " + (
            f"If {'that' if len(moved) == 1 else 'any of that'} was settled before, {z} {was} not "
            "handed out blindly. " if columns or any(c in gaps for c in moved) else
            "The rows that do report it are then no fair comparison. "))
    text += (f"The effect of {t} on {y} that follows, {_estimate(pair, pair.estimate)}, cannot be "
             "trusted")
    if apart or columns:
        same = [c for c in (*apart, *columns) if repeats(others[c])]
        line = [c for c in (*apart, *columns) if c not in same]
        how = " and ".join(way for way in (
            same and f"among rows with the same {_list(same)}",
            line and f"after a straight-line adjustment for {_list(line)}") if way)
        held = hold_fixed(pair, others[[*apart, *columns]], study.strata)
        text += f"; {how} " + (f"it is {_estimate(pair, held)}" if np.isfinite(held.tau) else
                               f"{z} no longer varies")
    if not (study.within or study.undated) and (
            date := next((c for c in apart if c in clocks), None)):
        text += f". Declare {date} as the time column to compare only rows of the same {date}"
    arms, hint = _other_arms(pair, others)
    # a village is no consequence of anything, but passed or failed could be
    after = [*(c for c in columns if c not in arms),
             *(gaps[c] for c in moved if c in gaps and gaps[c] not in columns),
             *(c for c in apart if c not in times and others[c].nunique() < MANY_VALUES)]
    if after:
        one = len(after) == 1
        text += (f". If {_list(after)} {'is a consequence' if one else 'are consequences'} of {t}, "
                 f"declare {'it as an outcome' if one else 'them as outcomes'}")
    return f"{text}.{hint} No table can show that {t} is the only way from {z} to {y}."


def _selected(pair: Pair, study: InstrumentStudy) -> str:
    """Why the rows that report the instruments, and their groups, may be no fair comparison."""
    t, partial = pair.treatment, pair.stage.partial
    z, moves, _ = _instruments(pair.stage)
    text = ""
    if study.withheld:
        text = (f"{z} also {moves} {_list([f'whether {c} is reported' for c in study.withheld])}. "
                "The rows that do report it are then no fair comparison. ")
    elif partial:
        who = ("the rows with {t}", "those without") if pair.t_flag else (
            "the rows with more {t} than average", "the others")
        text = _list([f"{c} is reported for {a:.0%} of {who[0].format(t=t)} and for {b:.0%} of "
                      f"{who[1]}" for c, (a, b) in partial.items()])
        it, was, them = ("it", "was", "it") if len(partial) == 1 else ("they", "were", "them")
        text += (f". If {it} {was} recorded because of {t}, the rows that have {them} are no fair "
                 f"comparison. If {it} {was} drawn only for some, as judges are for those who go "
                 "to court, search a table with only them. ")
    return text and (f"But {text}The effect of {t} on {pair.outcome} that follows, "
                     f"{_estimate(pair, pair.estimate)}, cannot be trusted.")


def _judge(
    pair: Pair, others: pd.DataFrame, study: InstrumentStudy, given: bool, known: set[str],
    times: set[str],
) -> tuple[str, str]:
    """Verdict on one pair, and what it rests on.

    ``others`` are the table's columns over the rows used, ``given`` says that
    the user named the treatment, ``known`` are columns measured after it and
    ``times`` hold dates. The text stays empty where another estimate belongs
    in it (:func:`_doubt`), which only the pair that is reported needs.
    """
    t, y, est = pair.treatment, pair.outcome, pair.estimate
    tried = sum(p.problem is None for p in study.pairs)
    z, moves, was = _instruments(pair.stage)
    if pair.problem:
        return "inconclusive", f"But {pair.problem}, so nothing follows about the effect of {t}."
    if doubt := _selected(pair, study):
        return "inconclusive", doubt
    if pair.contradictory:
        alone = [f"{name} alone gives {size_text(e.tau, pair.y_flag)}"
                 for name, e in one_by_one(pair).items()]
        return "null", (
            f"But {f'the values of {z}' if moves == 'moves' else 'the instruments'} contradict "
            f"each other about the effect of {t} on {y} ({_list(alone)}; {_p(pair.j_q)}). Either "
            f"one of them reaches {y} without {t}, or they move different people, for whom {t} "
            "does different things. No single effect follows.")
    if pair.rivals:
        rivals, one = [*pair.rivals], len(pair.rivals) == 1
        both = "" if y in rivals else (
            f" A column that says yes to {'either' if one else 'any'} of them as the treatment "
            "would show what they do together.")
        return "inconclusive", (
            f"But {_list(rivals)} move{'s' * one} with {z} in the same direction as {t}, although "
            f"nobody has {'both' if one else f'any of them together with {t}'}. "
            f"{'It' if one else 'They'} therefore cannot come from {t}: {z} {moves} more than {t}, "
            f"and the effect of {t} on {y} that follows, {_estimate(pair, est)}, cannot be "
            f"trusted.{both}")
    clocks = [c for c in pair.related_columns if c in times]
    if len(pair.related_columns) > len(clocks) and y not in known:
        moved = [*([y] if pair.q <= ALPHA else []),
                 *(c for c in pair.related_columns if c not in clocks)]
        return "inconclusive", (
            f"But {z} {moves} {_list(moved)} as well. What was measured after {t} may move; what "
            f"was settled before must not, or {z} {was} not handed out blindly. Declare the "
            f"outcomes to tell the two apart.{_other_arms(pair, others)[1]} No table can show that "
            f"{t} is the only way from {z} to them.")
    if pair.related_columns:
        return "inconclusive", ""
    if not pair.q <= ALPHA:
        many = f"none of the {tried} pairs of treatment and outcome shows a clear effect; the " \
               f"closest is {t} on {y} with" if tried > 1 else f"{y} did not clearly move with " \
               f"it: the effect of {t} is"
        guess = "" if given else f"This takes {t} as the treatment; declare it if that is wrong. "
        return "design", f"But {many} {_estimate(pair, est, tried)}. {guess}{_limits(pair, False)}"
    open_roles = not given and y not in known
    if open_roles and abs(pair.relation.r) >= abs(pair.stage.relation.r):
        return "inconclusive", (
            f"But {z} {moves} {y} even more than {t}. If {y} is the treatment, declare it; if {t} "
            f"is, there must be a second way from {z} to {y}. {_limits(pair, False)}")
    if open_roles and pair.y_flag and not pair.t_flag:
        return "inconclusive", (
            f"But {z} {moves} {t} more than the yes/no column {y}, so it is open which of the two "
            f"is the treatment. Declare the treatment. {_limits(pair, False)}")
    if pair.excess:
        least = size_text(min(map(abs, est.ar_ci)), pair.y_flag)
        if pair.excess == "impossible":
            low, high = map(format_number, (others[y].min(), others[y].max()))
            return "null", (
                f"But the effect of {t} on {y} would have to be at least {least}, and no yes/no "
                f"treatment can do that to a column between {low} and {high}. There must be a "
                f"second way from {z} to {y}, or {z} keeps some people from {t}. That an "
                "instrument works only through the treatment can be refuted, as here, but never "
                "proven.")
        return "inconclusive", (
            f"But the effect of {t} on {y} would have to be {_estimate(pair, est)}, at the very "
            f"least {least}: more than all the variation of {y} (standard deviation "
            f"{format_number(pair.outcome_sd)}). Either there is a second way from {z} to {y}, or "
            f"whatever else leads to {t} pushes {y} the other way, as when the sickest are treated "
            "or strong demand raises the price. The table cannot tell which. "
            f"{_limits(pair, False)}")
    unit = "" if pair.t_flag else f" per unit of {t}"
    both = f"; both allow for the {tried} pairs of treatment and outcome tried" if tried > 1 else ""
    text = (f"{y} moves with it: the effect of {t} is {_estimate(pair, est)}{unit}, "
            f"{_p(pair.q)}{both}.")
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
    left_out = ""  # rows that could not be used

    def result(status: str, reason: str, **numbers) -> FamilyResult:
        if dropped:
            diagnostics["dropped_instruments"] = dropped
            if "level" in diagnostics:  # the others were used
                reason += "".join(f" {c} was not used: it {why}." for c, why in dropped.items())
        return FamilyResult(
            family="iv", status=status, reason=with_codes(reason + left_out, intake.read_as),
            key_numbers=numbers, diagnostics=diagnostics,
            no_figure_reason=None if artifacts else "no figure: no treatment and outcome to draw")

    if not pool:
        return result("needs_input", "no usable declared instrument column ("
                      + "; ".join(f"{c} {why}" for c, why in dropped.items()) + ")")
    table = build_table(df, totals=False)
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

    time = declared.time or (table.panel.time if table.panel else None)
    times = {*time_like_columns(intake), *(v.source for v in table.of_kind("time"))}
    times |= {time} - {None}
    study = study_instruments(
        df, table, pool, [c for c in treatments if c in numeric],
        [c for c in outcomes if c in numeric], rng=fam_rng, known_outcomes=known,
        unit=declared.unit or (table.panel.unit if table.panel else None), time=time, times=times)
    dropped.update(study.dropped)
    if study.level is None:
        reasons: dict[str, list[str]] = {}
        for c, why in study.dropped.items():
            reasons.setdefault(why, []).append(c)
        return result("inconclusive",
                      ". ".join(f"{_list(c)} {why}" for why, c in reasons.items()) + ".")
    level = study.level
    needed = [level.column, study.within, *(pool if not study.n_discovery else [])]
    gaps = [c for c in dict.fromkeys(needed) if c in df and c not in dropped and df[c].isna().any()]
    lost = float(df[gaps].isna().any(axis=1).mean())
    if lost >= 0.1:
        left_out = f" The {lost:.0%} of the rows that do not report {any_of(gaps)} were left out."
    if study.undated:
        left_out += (f" Rows were not compared within the same {study.undated}: who has one "
                     f"depends on {_list([c for c in pool if c not in study.dropped])}.")
    numbers = {"n_discovery": study.n_discovery, "n_estimation": study.rows.size,
               "n_groups": level.n_groups, "n_pairs": len(study.pairs)}
    diagnostics["level"] = {"column": level.column, "n_groups": level.n_groups, "how": level.how,
                            "within": study.within}
    if study.n_discovery:
        diagnostics["split"] = (
            f"instruments picked on {study.n_discovery:,} rows, everything else computed from "
            f"the other {study.rows.size:,} rows")
    diagnostics["first_stages"] = [
        {"treatment": s.treatment, "instruments": s.names, "F": s.relation.f, "p": s.relation.p,
         "r": s.relation.r} for s in study.stages]
    relevant = [s for s in study.stages if s.weakness is None]
    if not relevant:
        target = declared.treatment if given else "any column that could be the treatment"
        text = f"{_list(pool)} {'does' if len(pool) == 1 else 'do'} not clearly move {target}"
        hint = ""
        if study.n_discovery:
            hint = (f" Choosing among {len(pool)} instruments took {study.n_discovery:,} of the "
                    f"rows; declare at most {AS_DECLARED} to use all of them for testing.")
        if study.stages:
            best = max(study.stages, key=lambda s: np.nan_to_num(s.relation.f, nan=-1.0))
            numbers["first_stage_F"] = best.relation.f
            text += f" ({'' if given else f'at best {best.treatment}: '}{best.weakness})"
            if best.relation.p <= 0.01 < best.q:
                hint += (f" If {best.treatment} is the treatment, declare it: then it is the only "
                         "one that is tried.")
        return result("inconclusive", f"{text}, so nothing follows about its effects.{hint}",
                      **numbers)
    if not study.pairs:
        z, moves, _ = _instruments(relevant[0])
        return result("inconclusive", f"{z} {moves} "
                      f"{relevant[0].treatment}, but the table has no column that could be its "
                      "outcome.", first_stage_F=relevant[0].relation.f, **numbers)

    others = df.iloc[study.rows].reset_index(drop=True)
    # "parents_years" sounds like a clock, but 12 years of school are no date
    times = {c for c in times if c in numeric and np.isfinite(clock(df[c])).any()
             and not (name_words(c) & {"year", "years"} and df[c].max() < 1000)}
    judged = [(pair, *_judge(pair, others, study, given, known, times)) for pair in study.pairs]
    # A finding first, then what looks like one but fails a check, then a design without an effect.
    order = {"credible": 0, "null": 1, "inconclusive": 1, "design": 2}
    pair, status, text = min(judged, key=lambda j: (
        order[j[1]] if j[1] != "inconclusive" or j[0].q <= ALPHA else 3,
        -abs(j[0].stage.relation.r), j[0].q, j[0].estimate.ar_p))
    text = text or _doubt(pair, others, study, times, times & intake.profile.times())
    more = [f"{p.outcome} by {_estimate(p, p.estimate)}" for p, verdict, _ in judged
            if verdict == status == "credible" and p is not pair and p.treatment == pair.treatment]
    if more:
        text += f" {pair.treatment} also moves {_list(more)}."
    est = pair.estimate
    if status in ("credible", "design"):
        diagnostics["caveats"].append(
            f"This is the effect for those whose {pair.treatment} changes with "
            f"{_instruments(pair.stage)[0]}. For everybody else it may differ.")
        varies = pd.Series(pair.stage.x).groupby(pair.group).nunique().max() > 1
        if study.within and varies and pair.cluster.ndim == 1:
            diagnostics["caveats"].append(
                f"Neighbours often have the same weather. If several of the {level.n_groups:,} "
                f"draws are alike in the same {study.within}, they count for less, and the table "
                f"covers too few dates to allow for that: at least {MIN_GROUPS} are needed.")
    diagnostics.update(
        treatment=pair.treatment, outcome=pair.outcome, selected=pair.stage.names,
        other_columns={"checked": len(pair.checked_columns),
                       "moved": {**pair.rivals, **pair.related_columns, **pair.instead},
                       "untested": pair.untested_columns, "settled": pair.settled},
        pairs=[{"treatment": q.treatment, "outcome": q.outcome, "verdict": verdict,
                "tau": q.estimate.tau, "ar_ci": q.estimate.ar_ci, "p": q.estimate.ar_p,
                "q": q.q, "first_stage_F": q.stage.relation.f, "j_p": q.estimate.j_p, "j_q": q.j_q,
                "also_moved": [*q.rivals, *q.related_columns, *q.instead]}
               for q, verdict, _ in judged])
    if len(pair.stage.names) > 1:
        diagnostics["each_instrument"] = {
            name: {"tau": e.tau, "ar_ci": e.ar_ci} for name, e in one_by_one(pair).items()}
    numbers.update(
        n_selected=len(pair.stage.names), first_stage_F=pair.stage.relation.f,
        partial_r2=est.partial_r2, tau=est.tau, se=est.se, ci_low=est.ci[0], ci_high=est.ci[1],
        j_p=est.j_p, j_q=pair.j_q, ar_kind=est.ar_kind, ar_p=est.ar_p, ar_q=pair.q,
        effective_groups=est.extras.get("effective_groups"),
        direct_effect_to_explain=pair.explains_away,
        direct_effect_to_explain_sd=pair.explains_away / pair.outcome_sd)
    if est.ar_ci is not None:
        numbers.update(ar_ci_low=est.ar_ci[0], ar_ci_high=est.ar_ci[1])
    _draw(artifacts, pair, study, others)
    return result(status, f"{_first_stage(pair, study)} {text}", **numbers)


def _draw(artifacts: dict, pair: Pair, study: InstrumentStudy, others: pd.DataFrame) -> None:
    """The arrays behind the figure: instrument against treatment, and against outcome."""
    names, stage = pair.stage.names, pair.stage
    plain = len(names) == 1
    source = names[0].removesuffix(OTHER_ROWS).split(" = ")[0]
    label = (names[0] if plain and not names[0].endswith(OTHER_ROWS) else
             f"{pair.treatment} in the other rows of the same {source}" if plain else
             f"{pair.treatment} as predicted by {_instruments(stage)[0]}")
    named = next((c for c in (source, study.level.column) if c in others
                  and not pd.api.types.is_numeric_dtype(others[c])), None)
    dots = None if named is None else others[named].to_numpy(dtype=object)

    def panel(column: str) -> dict:
        ok, m, _ = complete(study.strata, stage.x, others[column].to_numpy(dtype=float))
        x, v = m.T
        slope = np.cov(x, v)[0, 1] / x.var(ddof=1) if len(m) > 1 and np.ptp(x) > 0 else np.nan
        if np.unique(stage.x[ok]).size < MANY_VALUES:
            # Compared within a year, yes and no stay yes and no: rows move along the line.
            x, v = stage.x[ok], v + slope * (stage.x[ok] - x)
        ends = np.array([x.min(), x.max()]) if len(m) else np.full(2, np.nan)
        return {**binned(x, v, pair.group[ok], None if dots is None else dots[ok]),
                "ylabel": column, "line": (ends, v.mean() + slope * (ends - x.mean()))
                if len(m) else (ends, ends)}

    def along(v: np.ndarray, found: Relation) -> Relation:
        """Several instruments are drawn as the treatment they lead to, which has a direction."""
        return found if plain else replace(
            relate(v, stage.x[:, None], pair.group, study.strata), p=found.p)

    role = {pair.treatment: "treatment", pair.outcome: "outcome"}
    moved = [(name, along(others[name].to_numpy(dtype=float), found)) for name, found in (
        (pair.treatment, stage.relation), (pair.outcome, pair.relation))]
    for name, c in pair.checked.items():
        if not name.endswith("(any pattern)"):
            moved.append((name, along(c.values, c.relation)))
        elif name in pair.related:
            moved.append((name, c.relation))
    artifacts.update(
        estimate=pair.estimate, treatment=pair.treatment, outcome=pair.outcome,
        instruments=_names(stage), xlabel=label, step=_step(pair), within=study.within,
        first_stage=panel(pair.treatment), reduced_form=panel(pair.outcome),
        moved=[{"name": name, "r": r.r, "low": r.low, "high": r.high, "p": r.p,
                "role": role.get(name, "also moved" if name in pair.related else "not moved")}
               for name, r in moved])
