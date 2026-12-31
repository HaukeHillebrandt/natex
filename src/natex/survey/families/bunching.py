"""Bunching family: do rows respond to the thresholds you named?

Two questions at every declared threshold, corrected together:

* Do more rows sit at the threshold than the rest of the distribution predicts? People who
  gain from staying on one side pile up there: the excess mass of
  :mod:`natex.estimate.bunching`, compared with other values that are as round.
* Does the number of rows jump there, higher all along on one side than on the other? That is
  the density test of :mod:`natex.sweep`.

A pile is what bunching looks like, so only a pile is "credible". A jump without a pile says
that the rows on the two sides were selected differently: a "design" to look into, and a
warning for every comparison across that threshold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.estimate.bunching import ExcessMass, excess_mass
from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import ALPHA, AUDIT18_CAVEAT, FamilyResult
from natex.survey.families.kink import exact, in_words, named_points, on_scale, typed_table
from natex.survey.registry import FAMILIES, DeclaredInputs
from natex.sweep.columns import ColumnTable, Variable, format_number
from natex.sweep.designs import ROWS, Job, Test, benjamini_hochberg, run_job
from natex.sweep.findings import Finding, examine

COMMON = 0.10  # a pile as clear at more than this share of the other places is nothing special


def _pile_words(e: ExcessMass, r: Variable) -> tuple[str, str]:
    """(what was counted, what it was compared with) in plain words."""
    first, last = (exact(r, v) if r.kind == "time" or np.isclose(v, round(v, 2), rtol=1e-12)
                   else format_number(v) for v in e.place)
    counted = (
        f"{e.rows:,.0f} rows {f'are at {first}' if first == last else f'lie from {first} to {last}'}"
        f", where a smooth curve through the rest predicts {e.usual:,.0f} ({abs(e.excess):,.0f} "
        f"{'more' if e.excess >= 0 else 'fewer'}; 95% interval {e.ci[0]:+,.0f} to "
        f"{e.ci[1]:+,.0f})")
    if first != last and np.isfinite(e.round_step if e.p_value > ALPHA else e.pile):
        counted += f", most of the extra ones at exactly {exact(r, e.pile)}"
    said = []
    if np.isfinite(e.round_step):
        times = e.pile / e.round_step
        alike = (f"multiples of {format_number(e.round_step)}" if abs(times - round(times)) < 1e-6
                 else f"values that end like {exact(r, e.pile)}")
        said.append(f"{'more' if e.round_p <= ALPHA else 'no more'} than at the {len(e.others)} "
                    f"other {alike}")
    said += [f"the {rows:,} rows at exactly {exact(r, v)} are a pile of their own and are not "
             "counted" for v, rows in e.aside.items()]
    if np.isfinite(e.elsewhere):
        said.append("no other place holds a pile as clear" if e.elsewhere == 0 else
                    f"{e.elsewhere:.0%} of the other places hold a pile as clear")
    return counted, "; ".join(said)


def _answer(
    table: ColumnTable, r: Variable, name: str, e: ExcessMass, t: Test, q_pile: float,
    q_jump: float, rng: np.random.Generator,
) -> tuple[str, str, Finding | None]:
    """(status, reason, the jump if there is one) at one threshold."""
    flat = "; the number of rows does not jump there" if q_jump > ALPHA else ""
    counted, compared = _pile_words(e, r) if e.reason is None else ("", "")
    if max(e.p_value, q_pile) <= ALPHA and not e.elsewhere > COMMON:
        wide = format_number(e.response) + (" years" if r.transform == "date" else "")
        compared = compared or "there is no room elsewhere for a pile like it to compare with"
        return "credible", (
            f"Rows pile up at {name}: {counted}. That is {e.share:.1%} of all rows, as many as "
            f"usually lie in a stretch of {wide}. p = {e.p_value:.2g}, corrected for all "
            f"questions {q_pile:.2g}; {compared}."), None
    if q_jump <= ALPHA:
        f = examine(table, t, rng)
        against = "; ".join(c.detail for c in f.checks if c.passed is False)
        words = f"{f.headline}. {f.sentence} p = {t.p_value:.2g}, corrected {q_jump:.2g}"
        if f.grade == "weak":
            return "null", f"{words}; but {against}.", f
        differ = "" if r.kind == "time" else ": the rows on its two sides were selected differently"
        return "design", (f"{words}{'; against it: ' + against if against else ''}. They do not "
                          f"pile up next to it, so this is not what bunching looks like{differ}."), f
    if e.reason is not None:
        return ("null" if flat else "inconclusive",
                f"{name} could not be tested for a pile: {e.reason}{flat}.", None)
    return "null", (f"No clear pile at {name}: {counted}; p = {e.p_value:.2g}, corrected "
                    f"{q_pile:.2g}{'; ' + compared if compared else ''}{flat}."), None


def run_bunching(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    named, skipped = named_points(intake, df, declared.thresholds, "threshold")
    columns = list(dict.fromkeys(col for col, _ in named.values()))
    diagnostics: dict = {"caveats": [FAMILIES["bunching"].caveat]}
    if skipped:
        diagnostics["skipped_thresholds"] = skipped
    if not named:
        return FamilyResult("bunching", "needs_input", diagnostics=diagnostics,
                            reason=f"no usable declared threshold ({'; '.join(skipped.values())})")

    typed, within, asked = typed_table(df, intake, declared, columns), declared.bunching_window, []
    diagnostics["caveats"] += [AUDIT18_CAVEAT.format(col=c) for c in columns
                               if typed[c].kind == "time"]
    for col, value in named.values():
        x = df[col].to_numpy(dtype=float, na_value=np.nan)
        table = typed if within is None else typed.blank(col, ~(np.abs(x - value) <= within))
        r = table[col]
        job = Job("arrivals" if r.kind == "time" else "density", r.key, (ROWS,),
                  at=on_scale(r, value))
        asked.append((x, table, excess_mass(x, value, fam_rng, within=within),
                      next(t for t in run_job(table, job, fam_rng) if t.kind == "jump")))
    corrected = benjamini_hochberg(
        np.array([p for *_, e, t in asked for p in (e.p_value, t.p_value)])).reshape(-1, 2)

    answers = []
    for (key, (col, value)), (x, table, e, t), (q_pile, q_jump) in zip(
            named.items(), asked, corrected):
        r = table[col]
        status, reason, jump = _answer(table, r, in_words(r, value), e, t, float(q_pile),
                                       float(q_jump), fam_rng)
        row = dict(
            column=col, threshold=value, status=status, reason=reason, rows=e.rows,
            usual=e.usual, excess=e.excess, se=e.se, ci_low=e.ci[0], ci_high=e.ci[1],
            share=e.share, response=e.response, side=e.side, place=list(e.place),
            window=list(e.window),
            p_value=e.p_value, corrected_p=float(q_pile), elsewhere=e.elsewhere,
            round_step=e.round_step, round_p=e.round_p, note=e.reason, jump_p=t.p_value,
            corrected_jump_p=float(q_jump), jump_note=t.reason, n=e.n,
            n_left=int((x < value).sum()), n_right=int((x >= value).sum()))
        drawing = dict(
            key=key, headline=jump.headline if jump else reason.split(":")[0], column=col,
            values=x, threshold=value, p_value=e.p_value, status=status, edges=e.edges,
            observed=e.observed, expected=e.expected, window=e.window, table=table, finding=jump)
        answers.append((key, row, drawing))
    order = ("credible", "design", "null", "inconclusive")
    answers.sort(key=lambda a: (order.index(a[1]["status"]), np.nan_to_num(a[1]["p_value"], nan=2),
                                np.nan_to_num(a[1]["jump_p"], nan=2)))
    diagnostics["per_threshold"] = {key: row for key, row, _ in answers}
    artifacts["thresholds"] = [drawing for *_, drawing in answers]
    head = answers[0][1]
    also = [d["headline"] for *_, d in answers[1:] if d["status"] == "credible"]
    return FamilyResult(
        "bunching", head["status"], head["reason"] + (f" Also: {'; '.join(also)}." if also else ""),
        key_numbers={k: head[k] for k in (
            "column", "threshold", "rows", "usual", "excess", "ci_low", "ci_high", "share",
            "response", "side", "p_value", "corrected_p", "jump_p", "n")},
        diagnostics=diagnostics)
