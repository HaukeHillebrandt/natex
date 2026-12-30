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
    balance_filter,
    honest_experiments,
    strong_experiments,
)
from natex.discover import _effective_budget
from natex.intake.analyst import IntakeReport
from natex.rdd.lord3 import LoRD3Result, lord3_scan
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
from natex.validate.randomization import randomization_test

MIN_PLACES = 3  # fewer cannot tell how the error of the plain comparison varies
MIN_COMPARABLE = 1 / 3  # share of the rows with a counterpart, below which nothing is compared
MAX_ROWS = 20_000  # a place is its 200 nearest rows, so more rows add time, not precision
_CAVEAT = (
    "The places lie where treatment jumps; that their correction also holds for rows far from "
    "them is an assumption, and the interval does not include the error of the learner that "
    "makes the plain comparison."
)


def _from_table(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> Dataset:
    """The first discontinuity candidate; declared columns get their declared roles, and
    every other running column takes part, since the search plan guessed without knowing them."""
    ds = rdd_dataset(df, intake)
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


def _null_maxima(
    ds: Dataset, scan: LoRD3Result | None, k: int, degree: int, rng: np.random.Generator
) -> np.ndarray:
    """Best scores of 19 scans of tables without any jump, when nobody handed them over."""
    centers = np.sort(rng.choice(ds.n, min(ds.n, 300), replace=False))
    scan = scan or lord3_scan(ds, k=k, degree=degree, centers=centers)
    if not scan.discoveries:
        return np.array([np.inf])  # treatment does not vary anywhere, so nothing can jump
    return randomization_test(
        ds, scan, Q=19, rng=rng, centers=centers, scan_kwargs={"k": k, "degree": degree}
    ).null_max_llrs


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
    ``degree``, ``null_max``, ``scan``); whatever is missing is worked out from the table."""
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
    null_max = given.get("null_max")
    if null_max is None:
        null_max = _null_maxima(ds, given.get("scan"), k, degree, fam_rng)
    found = honest_experiments(
        ds, k=k, degree=degree, null_max_llrs=np.asarray(null_max, dtype=float), rng=fam_rng
    )
    key_numbers["n_candidates"] = int(found.accepted.size + found.rejected.size)
    key_numbers["n_experiments"] = len(found.experiments)

    # --- each outcome at the places whose treatment clearly jumps ------------------
    answers, runs, most = [], {}, 0
    for outcome in outcomes:
        covariates = [c for c in spec.covariates if c != outcome]
        data = Dataset(ds.df, spec.model_copy(
            update={"outcome": outcome, "covariates": covariates}))
        places = balance_filter(data, strong_experiments(data, found))
        # each half of the rows finds the places for the other half: do not count them twice
        n_places = max(sum(e.half == half for e in places.experiments) for half in (0, 1))
        most = max(most, n_places)
        if n_places < MIN_PLACES:
            continue
        res = dee_debias(data, None, places, balance_alpha=None, rng=fam_rng)
        if res.average is None:
            diagnostics.setdefault("not_computed", {})[outcome] = res.diagnostics["reason"]
            continue
        answers.append({  # the intervals of all outcomes hold together
            "outcome": outcome, **res.average_effect(ALPHA / len(outcomes)),
            "w_debias": res.weights.w_debias, "n_places": n_places,
            "n_experiments_used": int(res.used.sum()),
        })
        runs[outcome] = res
    diagnostics["outcomes"] = answers
    if not answers:
        key_numbers["n_places"] = most
        if most >= MIN_PLACES:
            return unclear("the plain comparison could not be computed at the places where "
                           f"{treatment} jumps")
        return unclear(
            f"{treatment} clearly jumps at {most} place{'s' * (most != 1)} in rows that had no "
            f"part in finding them; at least {MIN_PLACES} are needed to tell how the error of "
            "the plain comparison varies"
        )

    # --- the headline: the outcome of the discontinuity result, else the clearest ---
    main = next((a for a in answers if a["outcome"] == spec.outcome), None) or max(
        answers, key=lambda a: abs(a["effect"]) / a["se"])
    outcome, res = main["outcome"], runs[main["outcome"]]
    key_numbers |= {name: v for name, v in main.items() if name != "outcome"}
    key_numbers["n_outcomes"] = len(outcomes)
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
