"""DEE family: does the plain comparison survive where a rule, not a choice, sets treatment?

A check on top of a credible discontinuity result, never a finding of its own.
Rows with and without treatment that look alike can still differ in something
nobody recorded. At the places where treatment jumps, the jump in the outcome
shows the effect without that problem, so the gap between the two is the error
of the plain comparison there. DEE carries this error over to all rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.spec import Dataset
from natex.dee.debias import dee_debias
from natex.dee.observational import comparable_rows
from natex.dee.vknn import (
    QuasiExperiment,
    VKNNResult,
    balance_filter,
    experiment_effects,
    honest_experiments,
    strong_experiments,
)
from natex.discover import _effective_budget
from natex.intake.analyst import IntakeReport
from natex.rdd.lord3 import lord3_scan
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    NO_OUTCOME_REASON,
    FamilyResult,
    outcome_columns,
)
from natex.survey.families.rdd import rdd_dataset
from natex.survey.registry import DeclaredInputs, FAMILIES
from natex.sweep.columns import format_number
from natex.validate.placebo import placebo_tests
from natex.validate.randomization import randomization_test

MIN_PLACES = 3  # fewer cannot tell how the error of the plain comparison varies
MIN_COMPARABLE = 1 / 3  # share of the rows with a counterpart, below which nothing is compared
MAX_ROWS = 20_000  # a place is its 200 nearest rows, so more rows add time, not precision
MAX_OUTCOMES = 10  # a check takes a second or two; the intervals allow for every candidate
_CAVEAT = (
    "The places lie where treatment jumps; that their correction also holds for rows far from "
    "them is an assumption, and the interval does not include the error of the learner that "
    "makes the plain comparison."
)


def _from_table(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> Dataset:
    """The first discontinuity candidate; declared columns get their declared roles, and
    every other running column takes part, since the search plan guessed without knowing them."""
    ds = rdd_dataset(df, intake, declared)
    if declared.treatment is None and not declared.outcomes:
        return ds
    treatment = declared.treatment or ds.spec.treatment
    taken = {treatment, *declared.outcomes}
    forcing = [c for c in intake.profile.forcing_candidates
               if c in ds.df.columns and c not in taken]
    return Dataset(ds.df, ds.spec.model_copy(update={
        "treatment": treatment, "outcome": None, "forcing": forcing,
        "covariates": forcing + [c for c in ds.spec.covariates if c not in {*taken, *forcing}],
    }))


def _null_maxima(ds: Dataset, k: int, degree: int, rng: np.random.Generator) -> np.ndarray:
    """Best scores of 19 scans of tables without any jump, when nobody handed them over."""
    centers = np.sort(rng.choice(ds.n, min(ds.n, 300), replace=False))
    scan = lord3_scan(ds, k=k, degree=degree, centers=centers)
    if not scan.discoveries:
        return np.array([np.inf])  # treatment does not vary anywhere, so nothing can jump
    return randomization_test(
        ds, scan, Q=19, rng=rng, centers=centers, scan_kwargs={"k": k, "degree": degree}
    ).null_max_llrs


def _clarity(data: Dataset, places: VKNNResult) -> float:
    """By how many standard errors the outcome moves at all the places together."""
    effects = experiment_effects(data, places)
    tau, se = (np.array([getattr(e, name) for e in effects]) for name in ("tau", "se"))
    use = np.isfinite(tau) & (se > 0)
    if not use.any():
        return -np.inf  # nothing to see: last in the order
    weight = se[use] ** -2.0
    return float(abs(weight @ tau[use]) / np.sqrt(weight.sum()))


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


def _explain(a: dict, treatment: str, alike: str, share: float, n_outcomes: int) -> str:
    """What the rows seem to say, what the jumps make of it, and what is left."""
    partly = f" ({share:.0%} of the rows have such a counterpart)" if share < 0.9 else ""
    allowing = f", allowing for {n_outcomes} outcomes" if n_outcomes > 1 else ""
    size, way = format_number(abs(a["plain"])), "higher" if a["plain"] > 0 else "lower"
    effect, low, high = (format_number(a[key]) for key in ("effect", "ci_low", "ci_high"))
    return (
        "A check of the discontinuity result, not separate evidence: among rows alike in "
        f"{alike}{partly}, {a['outcome']} is {size} {way} with {treatment} than without. "
        f"The jumps at {a['n_places']} places correct the difference to {effect} "
        f"(95% interval {low} to {high}{allowing}), {_verdict(a)}."
    )


def _where(ds: Dataset, place: QuasiExperiment) -> str:
    """A place by the two columns that decide most about which side a row is on."""
    most = np.argsort(-np.abs(place.normal))[:2]
    return ", ".join(
        f"{ds.spec.forcing[j]} = {format_number(ds.Z[place.center_index, j])}" for j in most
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
    """Check the discontinuity result in ``artifacts["rdd"]`` (keys ``ds``, ``k``,
    ``degree``, ``null_max``); whatever is missing is worked out from the table. Its scan is
    of no use here: the places have to be found in rows that do not measure them."""
    given = artifacts.pop("rdd", {})
    eff = _effective_budget(intake.search_plan, budget)
    ds = given["ds"] if "ds" in given else _from_table(df, intake, declared)
    k, degree = (int(given.get(key, eff[key])) for key in ("k", "degree"))
    spec, treatment = ds.spec, ds.spec.treatment
    outcomes = outcome_columns(intake, ds.df, declared, exclude={treatment, *spec.forcing})
    if spec.outcome is not None and not declared.outcomes:
        outcomes = list(dict.fromkeys([spec.outcome, *outcomes]))
    outcomes = [c for c in outcomes if c in ds.df.columns]
    key_numbers: dict = {}
    diagnostics = {
        "caveats": [FAMILIES["dee"].caveat, _CAVEAT],
        "treatment": treatment, "forcing": list(spec.forcing), "k": k, "degree": degree,
    }

    def unclear(reason: str) -> FamilyResult:
        return FamilyResult(family="dee", status="inconclusive", reason=reason,
                            key_numbers=key_numbers, diagnostics=diagnostics)

    if not ds.treatment_is_binary:
        return unclear("the check compares rows with and without treatment, "
                       f"but {treatment} is not either on or off")
    if not outcomes:
        return unclear(NO_OUTCOME_REASON)
    if ds.n > MAX_ROWS:
        rows = np.sort(fam_rng.choice(ds.n, MAX_ROWS, replace=False))
        ds = Dataset(ds.df.iloc[rows], spec)

    more = len(spec.forcing) - 3
    alike = ", ".join(spec.forcing[:3]) + (f" and {more} more" if more > 0 else "")
    share = float(comparable_rows(ds, fam_rng).mean())
    key_numbers["share_comparable"] = share
    if share < MIN_COMPARABLE:
        return unclear(
            f"{alike} settle{'s' * (len(spec.forcing) == 1)} who gets {treatment} for "
            f"{1 - share:.0%} of the rows, so there are hardly any rows alike with and "
            "without it to compare"
        )

    # --- places, found without reading any outcome -------------------------------
    # a column is an outcome under test or a check of the places, never both
    checks = [c for c in spec.covariates if c not in outcomes]

    def table_for(outcome: str) -> Dataset:
        columns = dict.fromkeys((treatment, *spec.forcing, *checks, outcome))
        return Dataset(ds.df[list(columns)], spec.model_copy(update={
            "outcome": outcome, "covariates": checks, "time": None, "unit": None}))

    bare = table_for(treatment)  # stands in for an outcome without gaps: here only jumps count
    null_max = given.get("null_max")
    if null_max is None:
        null_max = _null_maxima(bare, k, degree, fam_rng)
    found = honest_experiments(
        bare, k=k, degree=degree, null_max_llrs=np.asarray(null_max, dtype=float), rng=fam_rng
    )
    strong = strong_experiments(bare, found)
    clean = balance_filter(bare, strong)
    key_numbers |= {"n_candidates": int(found.accepted.size + found.rejected.size),
                    "n_experiments": len(found.experiments), "n_places": clean.n_places,
                    "n_outcomes": len(outcomes)}
    if clean.n_places < MIN_PLACES:
        n, unfit, but = strong.n_places, strong.n_places - clean.n_places, ""
        if unfit:
            also = sorted({c for e in strong.experiments
                           for c, p in placebo_tests(bare, e).p_holm.items() if p <= ALPHA})
            but = f", but at {unfit} of them {', '.join(also[:3])} jumps as well"
        return unclear(
            f"{treatment} clearly jumps at {n} place{'s' * (n != 1)} in rows that had no part in "
            f"finding them{but}; at least {MIN_PLACES} are needed to tell how the error of the "
            "plain comparison varies"
        )

    # --- each outcome at these places ---------------------------------------------
    left_out: dict[str, str] = {}
    chosen = outcomes
    if len(outcomes) > MAX_OUTCOMES:
        moves = {c: _clarity(table_for(c), clean) for c in outcomes}
        chosen = sorted(outcomes, key=lambda c: (c != spec.outcome, -moves[c]))[:MAX_OUTCOMES]
        left_out = {c: "moves less clearly at the places than those that were checked"
                    for c in outcomes if c not in chosen}
    answers, runs = [], {}
    for outcome in chosen:
        data = table_for(outcome)
        places = strong_experiments(data, clean)  # an outcome can be missing in many rows
        if places.n_places < MIN_PLACES:
            left_out[outcome] = "is missing in too many rows at the places"
            continue
        res = dee_debias(data, None, places, balance_alpha=None, rng=fam_rng)
        if res.average is None:
            left_out[outcome] = res.diagnostics["reason"]
            continue
        answers.append({  # the intervals of all outcomes hold together
            "outcome": outcome, **res.average_effect(ALPHA / len(outcomes)),
            "w_debias": res.weights.w_debias, "n_places": places.n_places,
            "n_experiments_used": int(res.used.sum()),
        })
        runs[outcome] = res
    diagnostics |= {"outcomes": answers, "not_computed": left_out}
    if not answers:
        return unclear(
            f"the plain comparison could not be computed at the places where {treatment} jumps")

    # --- the headline: the outcome of the discontinuity result, else the clearest ---
    main = next((a for a in answers if a["outcome"] == spec.outcome), None) or max(
        answers, key=lambda a: abs(a["effect"]) / a["se"])
    outcome, res = main["outcome"], runs[main["outcome"]]
    key_numbers |= {name: v for name, v in main.items() if name != "outcome"}
    diagnostics |= {"outcome": outcome, "weights_strategy": res.weights.strategy,
                    "dropped_experiments": res.diagnostics["dropped"]}
    used = np.flatnonzero(res.used)
    artifacts.update(
        treatment=treatment, outcome=outcome, outcomes=answers,
        tau=[res.effects[i].tau for i in used], se=[res.effects[i].se for i in used],
        plain=[float(res.obs_at_centers[i]) for i in used],
        labels=[_where(ds, res.vknn.experiments[i]) for i in used],
        average={"plain": main["plain"], "effect": main["effect"],
                 "low": main["ci_low"], "high": main["ci_high"]},
    )
    reason = _explain(main, treatment, alike, share, len(outcomes))
    return FamilyResult(family="dee", status="design", reason=reason,
                        key_numbers=key_numbers, diagnostics=diagnostics)
