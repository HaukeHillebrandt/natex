"""Synthetic-control family: every policy against every outcome, one mix per treated unit.

1. The policies are those of the difference-in-differences family: who took up what,
   and when, read without looking at an outcome.
2. Every treated unit is compared with the mix of units without the policy that moved
   most like it before. The effect is the average distance between them afterwards.
3. Is that distance unusual? The policy is handed to other units instead and
   everything is repeated (:class:`natex.iv.donors.SyntheticControls`).

One correction covers all outcomes of a policy and a second one all policies. A result
counts only if the mix was close before the start, and if pretending an earlier start
does not produce an effect as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from natex.did.adoption import Policy, smallest_p
from natex.intake.analyst import IntakeReport
from natex.iv.donors import LEVEL, MIN_BEFORE, SyntheticControls
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import NO_OUTCOME_REASON, SC_ALPHA, FamilyResult
from natex.survey.families.did import (
    SHOWN,
    Setting,
    no_outcome_left,
    not_compared,
    outcomes_for,
    place_of_units,
    read_setting,
    separated,
    setting_table,
    show_change,
    unit_names,
    who_and_when,
)
from natex.survey.registry import FAMILIES, DeclaredInputs
from natex.sweep.columns import ColumnTable, Variable, any_of, format_number
from natex.sweep.designs import benjamini_hochberg
from natex.sweep.findings import (
    Effect,
    _average,
    _change,
    _the,
    capitalized,
    log_note,
    policy_words,
    same_place,
    than,
)

MAX_TREATED = 30  # of more treated units a random sample; difference-in-differences uses all
EXAMINED = 6  # results that get all checks and a figure
# a failed check of these names speaks against a causal reading by itself
SERIOUS = ("followed before", "drift continued", "nothing at an earlier date", "no single donor")


@dataclass
class Result:
    """One policy and one outcome."""

    policy: str
    group: str
    unit: str
    date: str
    outcome: str
    n_started: int  # units with the policy
    n_treated: int  # of these, with a synthetic control
    n_control: int  # units without the policy
    n_donors: int  # of these, complete enough to be in a mix
    n_placebos: int  # other ways to assign the policy that were tried
    effect: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    effect_in: str = ""
    misfit_before: float = float("nan")  # typical distance to the mix before the start
    p_value: float = float("nan")
    corrected_p: float = float("nan")
    checks: str = ""
    reason: str | None = None
    reachable_p: float = 1.0  # no evidence can push the p-value below this
    variable: Variable | None = None
    flag: Variable | None = None
    controls: SyntheticControls | None = None
    names: np.ndarray | None = None
    within: str | None = None  # "in the same state", if units are only mixed with those
    lead: dict | None = None  # arrays for the figure, once examined

    @property
    def failed(self) -> list[tuple]:
        """Checks that speak against the claim; without a claim only a bad fit matters."""
        found = [] if self.lead is None else self.lead["checks"]
        return [c for c in found if c[1] is False
                and c[0] in (SERIOUS if self.moved else SERIOUS[:1])]

    @property
    def moved(self) -> bool:
        return bool(self.corrected_p <= SC_ALPHA)

    def row(self) -> dict:
        hidden = ("n_started", "reachable_p", "variable", "flag", "controls", "names", "within",
                  "lead")
        return {k: v for k, v in vars(self).items() if k not in hidden}


def _amount(v: Variable, x: float) -> str:
    """A difference in the unit of the outcome: 12%, 3 points, 0.4."""
    if v.transform == "log10":
        x, unit = 100 * (10.0**x - 1), "%"
    else:
        x, unit = (100 * x, " points") if v.kind == "binary" else (x, "")
    return format_number(x) + unit


def _long_enough(
    grids: dict[str, np.ndarray], first: np.ndarray, periods: np.ndarray
) -> np.ndarray:
    """The treated units that are observed long enough before and after their start, in
    some outcome, to be compared with a mix."""
    before, out = periods < first[:, None], np.zeros(first.size, dtype=bool)
    for grid in grids.values():
        seen = np.isfinite(grid)
        out |= ((seen & before).sum(axis=1) >= MIN_BEFORE) & (seen & ~before).any(axis=1)
    return out & np.isfinite(first)


def _results(
    table: ColumnTable, df: pd.DataFrame, s: Setting, p: Policy, rng: np.random.Generator
) -> tuple[list[Result], list[str]]:
    """One policy against every outcome, and what to beware of."""
    ids, caveats = table.units[p.unit], []
    dates = p.dates(ids, s.t)
    base = who_and_when(df, s, p, dates)
    ok = np.isfinite(p.on) & np.isfinite(s.t) & (ids >= 0)
    periods = np.unique(s.t[ok])
    outcomes = {v.key: v for v in outcomes_for(table, s, p)}
    rows = pd.DataFrame({k: v.values for k, v in outcomes.items()}, index=np.arange(ids.size))
    cells = rows[ok].groupby([ids[ok], s.t[ok]]).mean()
    grids = {k: cells[k].unstack().reindex(index=dates.index, columns=periods).to_numpy()
             for k in outcomes}
    first = dates.to_numpy(dtype=float)
    long, n = _long_enough(grids, first, periods), int(np.isfinite(first).sum())
    place, alone = place_of_units(table, p, dates), ""
    if place is not None:
        long &= np.bincount(place[np.isinf(first)], minlength=place.max() + 1)[place] > 1
        alone = (f", or fewer than two {p.unit} values without it "
                 f"{same_place(p.within, df[p.within].nunique())}")
    if 0 < long.sum() < n:
        caveats.append(f"{p.name}: no synthetic control for {n - long.sum()} of its {n} treated "
                       f"units, with fewer than {MIN_BEFORE} periods before the start or none "
                       f"after it{alone}")
    if long.sum() > MAX_TREATED:
        out_of = rng.permutation(np.flatnonzero(long))[MAX_TREATED:]
        first, dates = np.delete(first, out_of), dates.drop(dates.index[out_of])
        place = place_of_units(table, p, dates)
        grids = {k: np.delete(g, out_of, axis=0) for k, g in grids.items()}
        caveats.append(f"{p.name}: a synthetic control was made for {MAX_TREATED} of the "
                       f"{'other ' if long.sum() < n else ''}{long.sum()}, drawn at random")
    controls = SyntheticControls(grids, first, periods, rng, place=place)
    names, out = unit_names(df, p.unit)[dates.index], []
    for k, v in outcomes.items():
        e = controls.effects[k]
        least = max(smallest_p(dates, place), 1.0 / (e.n_placebos + 1))
        out.append(Result(
            **base | dict(n_treated=e.n_treated), n_started=n, outcome=v.source,
            n_donors=e.n_donors, n_placebos=e.n_placebos, **show_change(v, e.effect, e.ci),
            misfit_before=show_change(v, e.misfit, e.ci)["effect"], p_value=e.p_value,
            corrected_p=e.p_corrected, reason=e.reason, reachable_p=least, variable=v,
            flag=table[p.name], controls=controls, names=names,
            within=None if p.within is None else same_place(p.within, df[p.within].nunique())))
    return out, caveats


def _correct_for_policies(results: list[Result]) -> int:
    """The p-values already count the outcomes of a policy; now also the policies."""
    policies = list(dict.fromkeys(r.policy for r in results if np.isfinite(r.corrected_p)))
    least = np.array([np.nanmin([r.corrected_p for r in results if r.policy == name])
                      for name in policies])
    factor = dict(zip(policies, benjamini_hochberg(least) / least, strict=True))
    for r in results:
        if np.isfinite(r.corrected_p):
            r.corrected_p = float(min(1.0, r.corrected_p * factor[r.policy]))
            r.reachable_p = min(1.0, r.reachable_p * len(policies))
    return len(policies)


def _look_closely(table: ColumnTable, s: Setting, results: list[Result]) -> None:
    """Checks and figure data for what moved; if nothing did, for the closest that has a mix."""
    fitted = [r for r in results if np.isfinite(r.effect)]
    fitted.sort(key=lambda r: (not np.isfinite(r.corrected_p), r.corrected_p))
    moved = [r for r in fitted if r.moved]
    for r in (moved or fitted)[:EXAMINED]:
        v, e, c = r.variable, r.controls.effects[r.variable.key], r.controls
        d = c.look(v.key, show=lambda x, v=v: _amount(v, x))
        size, interval = _change(v, Effect(e.effect, float("nan"), e.ci, float("nan"),
                                           float("nan")))
        what, turns = policy_words(r.flag)
        spread = f" ({LEVEL:.0%} interval {interval})" if np.isfinite(e.ci[0]) else ""
        known = np.isfinite(d["unit_effects"])
        main = np.argsort(-d["weights"], kind="stable")[: int((d["weights"] > 0.01).sum())]
        others = f"{r.unit} values" if r.within is None else f"{r.unit} values {r.within}"
        r.lead = {
            "row": r.row(), "outcome": v.source, "outcome_scale": v.transform, "time": s.time,
            "unit": r.unit, "effect": e.effect, "ci": e.ci, "checks": d["checks"],
            "moved": r.moved,
            "headline": f"A {'rise' if e.effect > 0 else 'fall'} in {_the(v, table.rows_are)} once "
                        f"{what} {turns}",
            "sentence": f"{capitalized(what)} {turns} in {r.group} ({r.date}). Afterwards "
                        f"{_average(v, table.rows_are)} is {size} there {than(size)} in the mix of "
                        f"other {others} that moved alike before{spread}.{log_note(v)}",
            "times": d["times"], "treated": d["treated"], "expected": d["synthetic"],
            "comparison": d["comparison"], "dates": d["dates"], "event_time": d["event_time"],
            "gap": d["gap"], "gap_n": d["gap_n"], "placebo_gaps": d["placebo_gaps"],
            "reassigned_effects": d["placebo_effects"], "statistic": d["statistic"],
            "placebo_statistics": d["placebo_statistics"],
            "unit_effects": {"unit": list(r.names[known]), "treated": np.isfinite(c.first)[known],
                             "effect": d["unit_effects"][known],
                             "misfit_before": d["unit_misfits"][known]},
            "donors": {str(r.names[i]): float(d["weights"][i]) for i in main},
        }
        words = {True: "passed", False: "FAILED", None: "not computable"}
        r.checks = r.lead["row"]["checks"] = "; ".join(
            f"{name}: {words[passed]}" for name, passed, _ in d["checks"])
        if not (moved or r.failed):
            break


def _verdict(results: list[Result], best: Result | None, n_policies: int) -> tuple[str, str]:
    if best is None or not np.isfinite(best.p_value):
        why = next(r.reason for r in results if r.reason)
        return "inconclusive", f"no synthetic control could be judged: {why}"
    n = len(results)
    tried = "1 pair tried" if n == 1 else f"{n} pairs of policy and outcome tried"
    p = f"corrected p = {best.corrected_p:.2g}"
    if best.moved and not best.failed:
        return "credible", f"{best.lead['sentence']} ({p}, {tried})"
    if best.moved:
        return "null", (f"{best.outcome} left the path of its synthetic control once {best.policy} "
                        f"started in {best.group} ({p}, {tried}), but {best.failed[0][2]}")
    lead = (f"{best.policy} starts in {best.n_started} of {best.n_started + best.n_control} units "
            f"({best.unit}, {best.date})")
    them = "them" if best.n_treated == best.n_started else f"{best.n_treated} of them"
    if all(r.reachable_p > SC_ALPHA for r in results if np.isfinite(r.p_value)):
        return "inconclusive", (
            f"{lead}: {best.n_placebos} placebo assignments and {n_policies} "
            f"{'policy' if n_policies == 1 else 'policies'} allow no p-value below "
            f"{best.reachable_p:.2g}, whatever the policy did")
    if best.failed:
        return "null", f"{lead}, but no mix of other units follows them: {best.failed[0][2]}"
    return "design", (f"{lead} and a mix of other units follows {them} before, but no outcome "
                      f"clearly left that path ({p} at best, {tried})")


def _key_numbers(r: Result, n_pairs: int) -> dict:
    keys = ("policy", "group", "date", "outcome", "effect", "ci_low", "ci_high", "effect_in",
            "n_treated", "n_control", "n_donors", "n_placebos", "misfit_before")
    return {k: getattr(r, k) for k in keys} | {
        "ci_level": LEVEL, "p_value": r.corrected_p, "n_pairs": n_pairs}


def run_sc(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    s = read_setting(df, intake, declared)
    diagnostics: dict = {"caveats": [FAMILIES["sc"].caveat]}
    if s is None:
        return FamilyResult("sc", "inconclusive", "no column tells the time",
                            diagnostics=diagnostics)
    r, df = s.reading, df.assign(**s.reading.combined)
    # two states, or mothers and others: whatever happens to one of them, no mix can show it
    policies = [p for p in r.policies if p.follows is None and df[p.unit].nunique() > 2]
    diagnostics["caveats"] += r.notes
    diagnostics |= {
        "time": s.time, "units": s.units, "columns": r.roles,
        "searched": {"policies": [p.name for p in policies], "outcomes": s.outcomes,
                     "changed_for_everybody": list(r.everyone)}}
    if not s.outcomes:
        return FamilyResult("sc", "needs_input", NO_OUTCOME_REASON, diagnostics=diagnostics)
    if not policies and r.everyone:
        return FamilyResult("sc", "inconclusive", (
            f"{any_of(list(r.everyone))} changes for everybody at once, so no unit is left to "
            "build a comparison from"), diagnostics=diagnostics)
    if not policies and r.policies:
        return FamilyResult("sc", "inconclusive", (
            f"{any_of([p.name for p in r.policies])} divides the table in two groups, and a mix "
            "needs several without the policy"), diagnostics=diagnostics)
    if not policies:
        missing = [words for words, known in (
            ("a treated unit "
             "(treated_unit)", declared.treated_unit), ("the date (t0)", declared.t0))
            if known is None]
        return FamilyResult("sc", "needs_input", "; ".join((
            "no column records which units took something up and when", *r.notes,
            *([f"name {' and '.join(missing)}"] if missing else []))), diagnostics=diagnostics)
    clean, caveats = separated(policies, df, s)
    table, results = setting_table(df, s, clean), []
    for p in clean:
        found, more = _results(table, df, s, p, fam_rng.spawn(1)[0])
        results, caveats = results + found, caveats + more
    diagnostics["caveats"] += caveats
    diagnostics["searched"]["not_compared"] = not_compared(
        s, clean, {(r.policy, r.outcome) for r in results})
    if not results:
        return FamilyResult("sc", "inconclusive", no_outcome_left(diagnostics["searched"]),
                            diagnostics=diagnostics)
    n_policies = _correct_for_policies(results)
    _look_closely(table, s, results)
    results.sort(key=lambda r: (not np.isfinite(r.corrected_p), r.corrected_p))
    shown = sorted((r for r in results if r.lead is not None),
                   key=lambda r: (not r.moved, bool(r.failed), r.corrected_p))
    best = shown[0] if shown else None
    status, reason = _verdict(results, best, n_policies)
    diagnostics["searched"]["n_pairs"] = len(results)
    diagnostics["pairs"] = [r.row() for r in results[:SHOWN]]
    if best is not None:
        e = best.lead["unit_effects"]
        diagnostics["checks"] = {n: {"passed": p, "detail": d} for n, p, d in best.lead["checks"]}
        diagnostics["treated_units"] = [u for u, t in zip(e["unit"], e["treated"]) if t]
        diagnostics["donors"] = best.lead["donors"]
        artifacts.update(leads=[r.lead for r in shown], pairs=diagnostics["pairs"])
    return FamilyResult("sc", status, reason, diagnostics=diagnostics,
                        key_numbers={} if best is None else _key_numbers(best, len(results)))
