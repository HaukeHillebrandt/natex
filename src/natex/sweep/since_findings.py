"""What is told about a group of units that goes a way of its own since a date, if it is the
histories of the units that show it (:mod:`natex.sweep.since`)."""

from __future__ import annotations

import numpy as np

from natex.sweep.amounts import unit_words
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import Test
from natex.sweep.did import (
    BESIDE,
    AdoptionEffect,
    from_the_same_start,
    group_series,
    in_space_placebo,
)
from natex.sweep.findings import (
    CAUSAL,
    ITSELF,
    Check,
    Effect,
    Finding,
    TooLittle,
    _against,
    _answer,
    _average,
    _jump,
    _left_out,
    _no_single_unit,
    _placebo,
    _size,
    _the,
    _told,
    _where,
    called,
    grade_of,
    jump_of_group,
    other_labels,
    parallel_before,
    quiet_before,
    same_start,
    what_others_do,
    who,
)
from natex.sweep.sides import CALM as STILL
from natex.sweep.since import since_then

STEADY = 6.0  # so much better than a steady drift has a jump to describe the gap (chi-squared)


def _at_once(gain: float, others: str) -> Check:
    """With three or four periods nobody can tell a jump from a drift that goes on. That is an open
    question and no fault."""
    if not np.isfinite(gain) or gain < STEADY:
        return Check("sharp", None, f"a gap to {others} that grows steadily describes the data "
                     "almost as well", needed=True)
    return Check("sharp", True, f"abrupt: no gap to {others} that grows steadily describes it")


def _others(table: ColumnTable, t: Test, e: AdoptionEffect, rng: np.random.Generator) -> tuple[
        str, list[Check]]:
    """Who moved, and did the others stay calm? In a panel too short for a look at each side alone
    only the averages of the others before and after the date can tell."""
    v, g = table.along(t.running, t.target, t.group, break_at=(t.cutoff, t.kind)), table[t.group]
    x = table[t.running].values
    s = group_series(x, v.values, g.values, split=t.cutoff, panel=True, shared=2 * BESIDE)
    if s is None:
        path = e.trajectories
        late = path["time"] >= path["adoption"][0]
        change = np.nanmean(path["control"][late]) - np.nanmean(path["control"][~late])
        return "group" if abs(change) <= STILL * abs(e.estimate) else (
            "more" if change * e.estimate > 0 else "unclear"), []
    own, rivals = _against(table, g), np.zeros(0)
    if own is not None:
        rivals = np.array(list(in_space_placebo(
            x, v.values, own, ITSELF, t.cutoff, t.kind, panel=True).effects.values()))
    _, calm, story = what_others_do(table, t, v, s, e.estimate, rivals, rng,
                                    abrupt=t.gain >= STEADY)
    return story, [calm]


def tell_since(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """From a date on one group of units changes more, or less, than all others."""
    v, g, unit = table[t.target], table[t.group], table.panel.unit
    e = since_then(table, t, rng) if t.adoption is None else t.adoption
    if e.reason is not None:
        raise TooLittle(e.reason)
    n, rows = e.n_treated + e.n_control, table.rows_are
    larger = int((np.abs(e.placebo) >= abs(e.estimate) * (1 - 1e-9)).sum())
    before = e.path["gap"][e.path["event_time"] < 0]
    path, group = e.trajectories, "units in the group"
    late = path["time"] >= path["adoption"][0]
    means = np.array([[np.nanmean(path[k][w]) for w in (~late, late)]
                      for k in ("control", "treated")])
    same, less = ([], "") if (~late).sum() > 1 else same_start(
        v, from_the_same_start(v.values, np.where(np.isfinite(r.values), r.values >= t.cutoff,
                                                  np.nan), g.values, table.units[unit]),
        e.estimate, means, unit_words(unit)[1])
    checks = [
        parallel_before(
            e.pretrend_p,
            f"the gap to the others was not already drifting before (p = {e.pretrend_p:.2g})",
            f"the gap to the others was already drifting before (p = {e.pretrend_p:.2g})"),
        _placebo(e.p_value, e.placebo.size, "groups drawn among the units", larger),
        _no_single_unit(e, table.units[unit], table.labels(unit), group),
        quiet_before(before, e.estimate),
        *same,
        _at_once(t.gain, "the others"),
        _size(e.ci),
    ]
    level = float(means[1, 1])
    eff = Effect(e.estimate, e.se, e.ci, level - e.estimate, level)
    story, calm = _others(table, t, e, rng.spawn(1)[0])
    change, said = other_labels(table, t)
    checks += [*calm, *change]
    told, the, where = _told(v, eff), _the(v, rows), _where(r, t)
    average = f"From {where.partition(' ')[2]} on, {_average(v, rows)} for {called(g)}"
    headline = jump_of_group(t, story, eff, _jump(eff, told), the, who(g), where)
    sentence = _answer(
        t, eff, told, f"{average} is {told.right} instead of {told.the_left} that its own past "
        f"and all other {rows} imply{told.both}.",
        f"{average} is {told.right}, and its past and all other {rows} imply {told.left}", "jump")
    sentence += less + said + f" That is {e.n_treated} of {n} units ({unit})."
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
                   evidence={"placebo": e.placebo, "adoption": e, "values": v,
                             "about": (who(g), ""),
                             "beside": ("groups drawn at random", "The same effect elsewhere")})
