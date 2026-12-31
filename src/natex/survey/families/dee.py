"""DEE family: does the plain comparison survive where a rule, not a choice, sets treatment?

A check on top of a discontinuity result, never a finding of its own. Rows with and without
treatment that look alike can still differ in something nobody recorded. At the cutoff the
jump in the outcome shows the effect without that problem, so the gap between the two is the
error of the plain comparison there. Measured at several places along the cutoff, it can be
carried over to all rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.levels import in_other_words
from natex.data.parse import are_dates, decimal_year_to_date
from natex.data.spec import Dataset, DatasetSpec
from natex.dee.debias import dee_debias
from natex.dee.observational import comparable_rows
from natex.dee.vknn import VKNNResult, places_along, strong_experiments
from natex.intake.analyst import IntakeReport
from natex.rdd.evidence import Design
from natex.rdd.roles import groupings, steady, units
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    NO_OUTCOME_REASON,
    FamilyResult,
    outcome_columns,
    size_text,
)
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.sweep.columns import ColumnTable
from natex.sweep.local import pick_bandwidth
from natex.validate.density import lattice_step
from natex.words import format_number

MIN_PLACES = 3  # fewer cannot tell how the error of the plain comparison varies
MIN_COMPARABLE = 1 / 3  # share of the rows with a counterpart, below which nothing is compared
MAX_ROWS = 20_000  # the places use the 3,200 rows nearest to the cutoff
MAX_OUTCOMES = 10  # a check takes a second or two; the intervals allow for every candidate
STRAIGHT = 0.7  # part of the widest window without a visible bend that the places use
ACROSS = "position across the cutoff"
_CAVEAT = (
    "The places lie at the cutoff; that their correction also holds for rows far from it is an "
    "assumption, and the interval does not include the error of the learner that makes the "
    "plain comparison."
)


def _numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _level(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The mean of ``t`` among the rows with a similar ``x``, in twenty groups."""
    out = np.empty(t.size)
    for part in np.array_split(np.argsort(x, kind="stable"), 20):
        out[part] = t[part].mean()
    return out


def _second(frame: pd.DataFrame, names: list[str], t: np.ndarray, x: np.ndarray) -> str | None:
    """The column along which the places lie: beyond the position ``x`` across the cutoff, it
    tells most about who is treated, so the plain comparison may go wrong differently there."""
    rest, told = t - _level(t, x), {}
    for name in names:
        v = _numbers(frame, name)
        known = np.isfinite(v)
        if known.mean() >= 0.9 and np.unique(v[known]).size > MIN_PLACES:
            told[name] = float(np.var(_level(rest[known], v[known])))
    return max(told, key=told.get) if told else None


def _finest(values: np.ndarray) -> float | None:
    """The step in which positions were written down (points, or days, weeks or months in
    years), or None when they were measured finely."""
    if values.size < 2 or not are_dates(values):
        return lattice_step(values)
    dates = pd.DatetimeIndex([decimal_year_to_date(v) for v in values])
    if dates.day.nunique() == 1:  # always the first of a month
        return np.gcd.reduce(np.diff(12 * dates.year + dates.month)) / 12
    return np.gcd.reduce(np.diff((dates - dates[0]).days)) / 365.25


def _one_row_each(frame: pd.DataFrame, unit: str | None, t: np.ndarray, x: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
    """Five visits of one patient are one patient: keep one row of each, drawn at random.

    Rows belong together when the declared unit says so; when a finely measured position
    repeats to the last digit; when an id column keeps its rows at one position that other ids
    share (a column with fewer values, like an age band, only labels positions); or when
    treatment is given to whole groups of rows. ``frame`` holds no outcome.
    """
    groups = groupings(ColumnTable(len(frame), [], {}, []), frame, t, unit)
    values, spot, count = np.unique(x, return_inverse=True, return_counts=True)
    step = _finest(values)
    rough = step is not None and values.size >= np.subtract(
        *np.quantile(values, [0.75, 0.25])) / step  # points and birthdays repeat among strangers
    if unit in frame.columns:
        ids = groups[0][1]
    elif np.median(count) >= 2 and not rough:
        ids = spot
    else:
        ids = next((g for _, g in groups if steady(x, g) is not None
                    and np.unique(g).size > 1.1 * values.size), None)
        ids = units(groups, t, [x]) if ids is None else ids
    if ids is None:
        return np.arange(t.size)
    order = rng.permutation(np.flatnonzero(ids >= 0))
    return np.sort(order[np.unique(ids[order], return_index=True)[1]])


def _across(design: Design) -> tuple[np.ndarray, float]:
    """Every row's position on the axis that crosses the cutoff, and where the cutoff is. A line
    in several columns was found around one point of it; here it is followed through all rows,
    since the treatment has to jump anew at every place."""
    b = design.boundary
    if len(b.running) == 1:
        return b.position, b.cutoff
    z = np.stack([v.values for v in b.running], axis=1)
    return (z - b.center) / b.scale @ b.normal, 0.0


def _places(data: Dataset, parts: list[tuple[float, np.ndarray]]) -> VKNNResult:
    """The places along every cutoff at which treatment clearly jumps, among the rows that
    belong to it and have an outcome."""
    found = [p for c, part in parts for p in places_along(
        data, c, np.flatnonzero(part & np.isfinite(data.y)))]
    return strong_experiments(data, VKNNResult(
        found, np.arange(len(found)), np.empty(0, int), k_prime=0, t_side=0))


def _verdict(a: dict) -> str:
    plain, low, high = a["plain"], a["ci_low"], a["ci_high"]
    if low <= plain <= high:
        if low <= 0 <= high:
            return "which fits the plain comparison as well as no effect at all"
        return "so nothing here speaks against the plain comparison"
    if low <= 0 <= high:
        return "so the plain difference may come entirely from other causes"
    if plain * a["effect"] < 0:
        return "so the plain comparison points the wrong way"
    if abs(a["effect"]) > abs(plain):
        return "so the plain comparison shows too little"
    least, most = sorted((1 - low / plain, 1 - high / plain))
    return f"so {least:.0%} to {most:.0%} of the plain difference has other causes"


def _names(names: list[str], most: int = 3) -> str:
    """A, B and C, or A, B, C and 4 more."""
    if len(names) > most + 1:
        names = [*names[:most], f"{len(names) - most} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _explain(a: dict, treatment: str, alike: str, share: float, where: str,
             n_outcomes: int, yes_no: bool) -> str:
    """What the rows seem to say, what the jumps make of it, and what is left. ``yes_no`` is
    about the outcome."""
    partly = f" ({share:.0%} of the rows have such a counterpart)" if share < 0.9 else ""
    allowing = f", allowing for {n_outcomes} outcomes" if n_outcomes > 1 else ""
    way = ("more common" if yes_no else "higher") if a["plain"] > 0 else (
        "less common" if yes_no else "lower")
    size, effect = (size_text(x, yes_no) for x in (abs(a["plain"]), a["effect"]))
    low, high = (size_text(a[end], yes_no, "") for end in ("ci_low", "ci_high"))
    return (
        "A check of the discontinuity result, not separate evidence: among rows alike in "
        f"{alike}{partly}, {a['outcome']} is {size} {way} with {treatment} than without. "
        f"The jumps at {a['n_places']} places along {where} correct the difference to {effect} "
        f"(95% interval {low} to {high}{allowing}), {_verdict(a)}."
    )


def run_dee(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    """Check the discontinuity result in ``artifacts["rdd"]``: ``designs``, the best first, and
    ``ds``, the table with its treatment, its clearest outcome and, in ``forcing``, every
    running variable that the treatment leaves alone."""
    given = artifacts.pop("rdd", {})
    key_numbers: dict = {}
    diagnostics: dict = {"caveats": [FAMILIES["dee"].caveat, _CAVEAT]}

    def unclear(reason: str) -> FamilyResult:
        return FamilyResult(family="dee", status="inconclusive", reason=reason,
                            key_numbers=key_numbers, diagnostics=diagnostics)

    if not given.get("designs"):
        return unclear("there is no discontinuity whose result could be checked")
    ds, best = given["ds"], given["designs"][0]
    frame, treatment, running = ds.df_input, best.treatment, best.running
    if not best.yes_no:
        return unclear("the check compares rows with and without treatment, "
                       f"but {treatment} is not either on or off")
    outcomes = outcome_columns(intake, frame, declared, exclude={treatment, *ds.spec.forcing})
    if ds.spec.outcome is not None and not declared.outcomes:
        outcomes = list(dict.fromkeys([ds.spec.outcome, *outcomes]))
    outcomes = [c for c in outcomes if c in frame.columns]
    if not outcomes:
        return unclear(NO_OUTCOME_REASON)

    # --- the cutoffs, the rows, and in what they should be alike --------------------
    # several cutoffs of one running variable share its axis; a boundary in several is its own
    cuts = [d for d in given["designs"] if d.status in ("credible", "design")
            and (d.treatment, d.running) == (treatment, running)] if len(running) == 1 else []
    cuts = cuts or [best]
    axes = [_across(d) for d in cuts]
    x = np.select([np.isfinite(p) for p, _ in axes], [p for p, _ in axes],
                  best.boundary.running[0].values if len(running) == 1 else np.nan)
    t = _numbers(frame, treatment)
    # every column was tested at the cutoff: what jumps there may be an effect of the treatment
    moved = {c["column"] for d in cuts for c in d.also_changes} | {
        o.outcome for d in cuts for o in d.outcomes if o.moved}
    ignored = {c for c, role in intake.prep_plan.column_roles.items() if role == "ignore"}
    controls = [c for c in dict.fromkeys((*running, *ds.spec.forcing, *frame.columns))
                if c not in {treatment, declared.unit, *outcomes, *moved, *ignored}
                and in_other_words(frame[c], frame[treatment], treatment) is None]
    rows = np.flatnonzero(np.isfinite(x) & np.isfinite(t))
    second = _second(frame.iloc[rows], [c for c in ds.spec.forcing if c in controls
                                        and (c not in running or len(running) > 1)],
                     t[rows], x[rows])
    if second is not None:
        rows = rows[np.isfinite(_numbers(frame, second)[rows])]
    rows = rows[_one_row_each(frame.iloc[rows].drop(columns=outcomes), declared.unit, t[rows],
                              x[rows], fam_rng)]
    if rows.size > MAX_ROWS:
        rows = np.sort(fam_rng.choice(rows, MAX_ROWS, replace=False))
    data = Dataset(frame.assign(**{ACROSS: x}).iloc[rows], DatasetSpec(
        treatment=treatment, forcing=[ACROSS, *([second] if second else [])],
        covariates=controls))
    unusable = data.excluded  # names, ids, free text
    alike = [c for c in controls if c not in unusable]
    where = best.where if len(cuts) == 1 else f"the {len(cuts)} cutoffs of {running[0]}"
    key_numbers |= {"n_rows": data.n, "n_outcomes": len(outcomes)}
    diagnostics |= {"treatment": treatment, "cutoffs": [d.where for d in cuts],
                    "places_along": second, "alike_in": alike, "left_out": sorted(moved)}
    for names, values in ((running, data.Z[:, :1]), (alike, data.X)):
        share = float(comparable_rows(values, data.T, fam_rng).mean())
        key_numbers["share_comparable"] = share
        if share < MIN_COMPARABLE:
            return unclear(
                f"{_names(names)} settle{'s' * (len(names) == 1)} who gets {treatment} for "
                f"{1 - share:.0%} of the rows, so there are hardly any rows alike with and "
                "without it to compare")

    # --- places along the cutoffs, chosen without reading any outcome ----------------
    parts = [(c, np.isfinite(p[rows])) for p, c in axes]
    strong = _places(data.with_outcome(treatment), parts)
    n = key_numbers["n_places"] = strong.n_places
    if n < MIN_PLACES:
        found = (f"divided into places along {where}, the jump in {treatment} is clear at only {n} "
                 "of them" if second else f"the jump in {treatment} is clear at {n} "
                 f"place{'s' * (n != 1)} ({where}), and no second running variable is left along "
                 "which to divide it")
        return unclear(f"{found}; at least {MIN_PLACES} are needed to tell how the error of the "
                       "plain comparison varies")

    # --- each outcome at these places ---------------------------------------------
    p = {o.outcome: float(np.nan_to_num(o.p_value, nan=1.0)) for o in best.outcomes}
    chosen = sorted(outcomes, key=lambda c: (c != ds.spec.outcome, p.get(c, 1.0)))[:MAX_OUTCOMES]
    left_out = {c: "moves less clearly at the cutoff than those that were checked"
                for c in outcomes if c not in chosen}
    answers, runs = [], {}
    for outcome in chosen:
        one = data.with_outcome(outcome)
        # the rows of a place reach only as far as the outcome follows straight lines
        places = _places(one, [(c, part & (np.abs(data.Z[:, 0] - c) < STRAIGHT * pick_bandwidth(
            data.Z[part, 0], one.y[part], c, "jump"))) for c, part in parts])
        if places.n_places < MIN_PLACES:
            left_out[outcome] = (f"too few rows with {outcome} lie so close to {where} that it "
                                 f"follows straight lines, for {MIN_PLACES} places to be clear")
            continue
        res = dee_debias(one, None, places, balance_alpha=None, rng=fam_rng)
        if res.average is None:
            left_out[outcome] = res.diagnostics["reason"]
            continue
        answers.append({  # the intervals of all outcomes hold together
            "outcome": outcome, **res.average_effect(ALPHA / len(outcomes)),
            "w_debias": res.weights.w_debias, "n_places": int(res.used.sum()),
        })
        runs[outcome] = res
    diagnostics |= {"outcomes": answers, "not_computed": left_out}
    if not answers:
        return unclear(next(iter(left_out.values())))

    # --- the headline: the outcome of the discontinuity result, else the clearest ---
    main = next((a for a in answers if a["outcome"] == ds.spec.outcome), None) or max(
        answers, key=lambda a: abs(a["effect"]) / a["se"])
    outcome, res = main["outcome"], runs[main["outcome"]]
    key_numbers |= {name: v for name, v in main.items() if name != "outcome"}
    diagnostics |= {"outcome": outcome, "weights_strategy": res.weights.strategy,
                    "dropped_experiments": res.diagnostics["dropped"]}
    used = np.flatnonzero(res.used)
    artifacts.update(
        treatment=treatment, outcome=outcome, outcomes=answers, along=where,
        tau=[res.effects[i].tau for i in used], se=[res.effects[i].se for i in used],
        plain=[float(res.obs_at_centers[i]) for i in used],
        labels=[_label(data, res.vknn.experiments[i], cuts, second) for i in used],
        average={"plain": main["plain"], "effect": main["effect"],
                 "low": main["ci_low"], "high": main["ci_high"]},
    )
    seen = np.unique(data.df[outcome].dropna())
    reason = _explain(main, treatment, _names(alike), share, where, len(outcomes),
                      set(seen) <= {0.0, 1.0})
    if also := [c for c in moved if c not in outcomes]:
        reason += (f" Rows were not made alike in {_names(sorted(also))}, because that may be an "
                   f"effect of {treatment}.")
    return FamilyResult(family="dee", status="design", reason=reason,
                        key_numbers=key_numbers, diagnostics=diagnostics)


def _label(data: Dataset, place, cuts: list[Design], second: str | None) -> str:
    """What sets a place apart from the others: its cutoff, if there are several, and the
    middle of its rows along the second column."""
    at = min(cuts, key=lambda d: abs(d.boundary.cutoff - data.Z[place.center_index, 0])).where
    middle = second and f"{second} near {format_number(data.Z[place.members, 1].mean())}"
    return ", ".join(filter(None, (at if len(cuts) > 1 or not second else None, middle)))
