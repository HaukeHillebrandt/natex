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

from natex.dee.cutoffs import agreement, by_place, listed, pool
from natex.dee.debias import dee_debias
from natex.dee.observational import comparable_rows
from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    NO_OUTCOME_REASON,
    FamilyResult,
    outcome_columns,
    size_text,
    with_codes,
)
from natex.survey.registry import DeclaredInputs, FAMILIES

MIN_PLACES = 3  # fewer cannot tell how the error of the plain comparison varies
MIN_COMPARABLE = 1 / 3  # share of the rows with a counterpart, below which nothing is compared
MAX_OUTCOMES = 10  # a check takes a second or two; the intervals allow for every candidate
_CAVEAT = (
    "The jumps show the effect for those who follow the rule; for those who break it, it may be "
    "another. The interval leaves out the error of the learner that makes the plain comparison."
)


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


def _where_it_differs(cutoffs: list[dict], p_same: float, divided: str | None, plain: float,
                      yes_no: bool) -> str:
    """Whether the cutoffs, or the places along the only one, show one effect, and whether the
    plain comparison is wrong by the same amount on both sides."""
    out = ""
    if len(cutoffs) > 1:
        each = listed([f"{size_text(c['effect'], yes_no)} at {c['cutoff']}" for c in cutoffs])
        out += f" The effect is {each}. " + (
            f"The cutoffs agree (p = {p_same:.2g} for a single effect)." if p_same > ALPHA else
            f"The cutoffs do not agree (p = {p_same:.2g} for a single effect): it depends on where "
            "a row lies, or something else changes at one of them.")
    elif p_same <= ALPHA:
        out += (f" The effect is not the same at all places (p = {p_same:.2g}), so it may depend "
                f"on {divided}.")
    apart = max(cutoffs, key=lambda c: abs(c["plain_error_just_above"] - c["plain_error_just_below"]))
    below, above = apart["plain_error_just_below"], apart["plain_error_just_above"]
    if abs(above - below) > abs(plain) / 4:
        out += (f" The plain comparison is wrong by different amounts on the two sides of "
                f"{apart['cutoff']} ({size_text(below, yes_no)} just below, "
                f"{size_text(above, yes_no)} just above), so each side was corrected by its own.")
    return out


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
    frame, treatment = ds.df_input, best.treatment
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
    p = pool(frame, given["designs"], others=ds.spec.forcing, outcomes=outcomes,
             ignored={c for c, role in intake.prep_plan.column_roles.items() if role == "ignore"},
             unit=declared.unit, rng=fam_rng)
    data, where = p.data, p.where
    divided = [None if a is None else a.name for a in p.along]
    key_numbers |= {"n_rows": data.n, "n_outcomes": len(outcomes)}
    diagnostics |= {"treatment": treatment, "cutoffs": [d.where for d in p.designs],
                    "not_used": p.not_used, "places_along": divided[0], "alike_in": p.alike,
                    "left_out": p.moved}
    for names, values in ((p.running, data.Z[:, :p.n_axes]), (p.alike, data.X)):
        share = float(comparable_rows(values, data.T, fam_rng).mean())
        key_numbers["share_comparable"] = share
        if share < MIN_COMPARABLE:
            return unclear(
                f"{listed(names)} settle{'s' * (len(names) == 1)} who gets {treatment} for "
                f"{1 - share:.0%} of the rows, so there are hardly any rows alike with and "
                "without it to compare")

    # --- places along the cutoffs, chosen without reading any outcome ----------------
    n = key_numbers["n_places"] = p.places(treatment).n_places
    if n < MIN_PLACES:
        found = (f"divided into places along {where}, the jump in {treatment} is clear at only {n} "
                 "of them" if any(divided) else f"the jump in {treatment} is clear at {n} "
                 f"place{'s' * (n != 1)} ({where}), and no second running variable is left along "
                 "which to divide it")
        return unclear(f"{found}; at least {MIN_PLACES} are needed to tell how the error of the "
                       "plain comparison varies")

    # --- each outcome at these places ---------------------------------------------
    clear = {o.outcome: float(np.nan_to_num(o.p_value, nan=1.0)) for o in best.outcomes}
    chosen = sorted(outcomes, key=lambda c: (c != ds.spec.outcome, clear.get(c, 1.0)))[
        :MAX_OUTCOMES]
    left_out = {c: "moves less clearly at the cutoff than those that were checked"
                for c in outcomes if c not in chosen}
    answers, runs = [], {}
    for outcome in chosen:
        places = p.places(outcome)
        if places.n_places < MIN_PLACES:
            left_out[outcome] = (f"too few rows with {outcome} lie so close to {where} that it "
                                 f"follows straight lines, for {MIN_PLACES} places to be clear")
            continue
        res = dee_debias(data.with_outcome(outcome), None, places, cutoffs=p.cutoffs,
                         balance_alpha=None, rng=fam_rng)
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
    labels = [p.label(res.vknn.experiments[i]) for i in used]
    places, cutoffs = by_place(res, labels), p.by_cutoff(res)
    p_same = key_numbers["p_same_effect"] = agreement(cutoffs if len(cutoffs) > 1 else places)
    diagnostics |= {"effects_by_place": places} | (
        {"effects_by_cutoff": cutoffs} if len(cutoffs) > 1 else {})
    artifacts.update(
        treatment=treatment, outcome=outcome, outcomes=answers, along=where,
        tau=[res.effects[i].tau for i in used], se=[res.effects[i].se for i in used],
        plain=[float(res.obs_at_centers[i]) for i in used],
        labels=labels,
        average={"plain": main["plain"], "effect": main["effect"],
                 "low": main["ci_low"], "high": main["ci_high"]},
    )
    yes_no = set(np.unique(data.df[outcome].dropna())) <= {0.0, 1.0}
    reason = _explain(main, treatment, listed(p.alike), share, where, len(outcomes), yes_no)
    reason += _where_it_differs(cutoffs, p_same, divided[0], main["plain"], yes_no)
    if p.lost > 0.1:
        gaps = listed(list(dict.fromkeys(name for name in divided if name)))
        reason += f" The {p.lost:.0%} of the rows that do not report {gaps} were left out."
    if also := [c for c in p.moved if c not in outcomes]:
        reason += (f" Rows were not made alike in {listed(also)}, because that may be an "
                   f"effect of {treatment}.")
    return FamilyResult(
        family="dee", status="design", reason=with_codes(reason, intake.read_as),
        key_numbers=key_numbers, diagnostics=diagnostics)

