"""What is told about a group of units that goes a way of its own since a date, if it is the
histories of the units that show it (:mod:`natex.sweep.since`)."""

from __future__ import annotations

import numpy as np

from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import Test
from natex.sweep.findings import (
    CAUSAL,
    Check,
    Effect,
    Finding,
    _answer,
    _average,
    _jump,
    _left_out,
    _no_single_unit,
    _placebo,
    _size,
    _the,
    _title,
    _told,
    _verdict,
    _where,
    called,
    grade_of,
    who,
)
from natex.sweep.since import since_then

STEADY = 6.0  # so much better than a steady drift has a jump to describe the gap (chi-squared)


def _at_once(gain: float, others: str) -> Check:
    """With three or four periods nobody can tell a jump from a drift that goes on. That is an open
    question and no fault."""
    if not np.isfinite(gain) or gain < STEADY:
        return Check("sharp", None, f"a gap to {others} that grows steadily describes the data almost "
                     "as well", needed=True)
    return Check("sharp", True, f"abrupt: no gap to {others} that grows steadily describes it")


def tell_since(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """From a date on one group of units changes more, or less, than all others."""
    v, g, unit = table[t.target], table[t.group], table.panel.unit
    e = since_then(table, t, rng) if t.adoption is None else t.adoption
    if e.reason is not None:
        raise ValueError(e.reason)
    n, rows = e.n_treated + e.n_control, table.rows_are
    larger = int((np.abs(e.placebo) >= abs(e.estimate) * (1 - 1e-9)).sum())
    before = e.path["gap"][e.path["event_time"] < 0]
    group = "units in the group"
    checks = [
        _verdict("parallel before", e.pretrend_p, e.pretrend_p > 0.05,
                 f"the gap to the others was not already drifting before (p = {e.pretrend_p:.2g})",
                 f"the gap to the others was already drifting before (p = {e.pretrend_p:.2g})",
                 "too few earlier periods to check the trend"),
        _placebo(e.p_value, e.placebo.size, "groups drawn among the units", larger),
        _no_single_unit(e, table.units[unit], table.labels(unit), group),
        _verdict("quiet before", float(np.abs(before).max()) if before.size else None,
                 before.size > 0 and np.abs(before).max() < abs(e.estimate),
                 "no earlier period shows a gap as large as the effect",
                 "an earlier period already shows a gap as large as the effect",
                 "no earlier periods"),
        _at_once(t.gain, "the others"),
        _size(e.ci),
    ]
    path = e.trajectories
    level = float(np.nanmean(path["treated"][path["time"] >= path["adoption"][0]]))
    eff = Effect(e.estimate, e.se, e.ci, level - e.estimate, level)
    told, the, where = _told(v, eff), _the(v, rows), _where(r, t)
    average = f"From {where.partition(' ')[2]} on, {_average(v, rows)} for {called(g)}"
    headline = _title(t, f"A {_jump(eff, told)} in {the} for {who(g)} {where}, but not for the "
                      "others", f"jump in {the} for {who(g)} {where}, compared with the others")
    sentence = _answer(
        t, eff, told, f"{average} is {told.right} instead of {told.the_left} that all other {rows} "
        f"imply{told.both}.",
        f"{average} is {told.right}, and all other {rows} imply {told.left}", "jump")
    sentence += f" That is {e.n_treated} of {n} units ({unit})."
    least = e.smallest_p
    if least > t.level or 0.01 < least and t.p_value < 1.5 * least:
        sentence += (f" With so few units p cannot fall below 1/{1 / least:.0f}, however large the "
                     "change is.")
    use = np.isfinite(r.values) & np.isfinite(g.values) & np.isfinite(v.values)
    seen = np.unique(table.units[unit][use & (table.units[unit] >= 0)]).size
    sentence += _left_out(seen - n, seen, f"units ({unit})", "no before and after can be compared "
                          "there")
    return Finding(t, eff, checks, grade_of(checks, comparison=True), headline, sentence,
                   f"{CAUSAL} {who(g)} would otherwise have kept moving in parallel with the other "
                   f"{rows}.",
                   evidence={"placebo": e.placebo, "adoption": e, "about": (who(g), ""),
                             "beside": ("groups drawn at random", "The same effect elsewhere")})
