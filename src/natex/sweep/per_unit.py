"""What one unit of the treatment does, where a rule or a switch at a cutoff is known.

From 60 points on a school gets a grant of 5000, and its results jump by 4. That says little to
somebody who thinks of 2000. Where a column follows a rule exactly, the change of the outcome is
divided by the change of that column at the same point: jump by jump, or bend by bend where an
amount stops rising. The latter is what a regression kink design estimates (Card, Lee, Pei and
Weber 2015). A rule has no error, so the interval is divided by the same number.

Where only a part of the rows follows, the ratio is the effect on those that switch because of
the cutoff (Hahn, Todd and van der Klaauw 2001). Both jumps are then measured in the same rows.
The interval holds every ratio that these rows do not contradict (Fieller 1954; Anderson and Rubin
1949), so it has no end where too few of them switch. It allows for curves, because the ratio of
two jumps that straight lines leave open misses the truth too often where the outcome bends.

A size per unit is no finding of its own. It needs a reason at this very point: a rule, a cutoff
that somebody named, or a switch that the finding names itself. And it needs that nothing but this
column changes there, which no table can show. The assumption of the finding says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from natex.data.parse import even_dates
from natex.report.style import SIDES, SOFT_INK
from natex.sweep.amounts import Step
from natex.sweep.breaks import bin_series
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.derived import amount_of, raw, straight_lines
from natex.sweep.designs import Relations, Test, _steps
from natex.sweep.dose import only_kinds
from natex.sweep.findings import (
    SWITCH,
    Effect,
    Finding,
    PerUnit,
    _average,
    _change,
    _ends,
    _level,
    _pace,
    _slopes,
    one_sided,
)
from natex.sweep.local import local_fit
from natex.words import apart, capitalized

NONE = (float("nan"), float("nan"))


@dataclass(frozen=True)
class Turn:
    """What a rule does to an amount at one point: its value on either side, or its slope along the
    axis on which the outcome is measured."""

    amount: Variable
    before: float
    after: float
    slope: tuple[float, float] = NONE  # the same slopes in the units of the file, for the words
    along: Variable | None = None

    @property
    def change(self) -> float:
        return self.after - self.before


def amounts_of(v: Variable) -> list[Variable]:
    """The amounts that a column holds, in the units of the file: its own numbers, or those of the
    columns with two values that it stands for."""
    if v.kind == "numeric":
        found = {v.key: raw(v)} if v.outcome or v.law else {}
    else:
        yes = np.where(np.isfinite(v.values), v.values, np.nan)
        found = {name: low + (high - low) * yes for name, (low, high) in v.pairs.items()}
    return [Variable(name, v.source if v.kind == "numeric" else name, "numeric", x, top=v.top)
            for name, x in found.items() if not only_kinds(name, x)]


# ---------------------------------------------------------------------------------------
# a rule that everybody follows
# ---------------------------------------------------------------------------------------


def by_rule(table: ColumnTable, r: Variable, a: Variable, c: float, kind: str) -> Turn | None:
    """What the rule behind the amount ``a`` does to it at the cutoff ``c`` of ``r``: a step for a
    jump, a bend for a kink. None if nothing of that kind happens there. Where an amount takes a
    step and bends as well, a bend of the outcome has two possible reasons."""
    ok = np.isfinite(r.values) & np.isfinite(a.values)
    x, y = r.values[ok], a.values[ok]
    if not (x < c).any() or not (x >= c).any():
        return None
    lines = _either_side(table, r, x, y, c)
    if lines is None:  # it only takes steps
        below, above = (np.unique(y[x == q]) for q in (x[x < c].max(), x[x >= c].min()))
        if kind == "kink" or below.size > 1 or above.size > 1 or below[0] == above[0] or (
                _steps(x, y) is None):  # what one row gets there is not what all get
            return None
        return Turn(a, float(below[0]), float(above[0]))
    (left, right), together, scale, shown = lines
    if kind == "jump":
        return None if together else Turn(a, left[0], right[0])
    if not together:
        return None
    return Turn(a, scale * left[1], scale * right[1], (left[1], right[1]), shown)


def turning(table: ColumnTable, running: str, column: str, cutoffs: Sequence[float]) -> str:
    """What a column that follows a rule does at its cutoffs: "switches", or "changes its slope"."""
    v = table[column]
    bends = v.kind == "numeric" and np.unique(v.values[np.isfinite(v.values)]).size >= 5 and all(
        by_rule(table, table[running], v, c, "jump") is None for c in cutoffs)
    return "changes its slope" if bends else "switches"


def _either_side(table: ColumnTable, r: Variable, x: np.ndarray, y: np.ndarray, c: float):
    """The straight lines on both sides of ``c`` in a column that is made of a few of them.

    Returns (level at ``c``, slope) of each, whether they meet there, by what a slope has to be
    multiplied to run along the values of ``r``, and the axis in whose units the slopes are.
    None when it is no such column. Amounts follow earnings, or their logarithm, as in
    ``natex.sweep.designs.relations``.
    """
    exact, logs = r.kind == "time" or table.series is not None, r.transform == "log10"
    u, at = (10.0**x, 10.0**c) if logs else (x, c)
    if r.transform == "date":
        u = even_dates(x)
        order = np.argsort(x, kind="stable")
        at = float(np.interp(c, x[order], u[order]))
    if np.unique(y).size < 5:  # as for a schedule: a few levels are steps
        return None
    for turned in (False, True) if u.min() > 0 else (False,):
        z, here = (np.log(u), np.log(at)) if turned else (u, at)
        found = straight_lines(z, y, exact=exact)
        if found is None or len(found[1]) < 2:
            continue
        uz, lines, _ = found
        place, best = int(np.searchsorted(uz, here - 1e-9 * abs(here))), None
        for one, two in zip(lines, lines[1:], strict=False):
            (_, end, a1, b1), (start, _, a2, b2) = one, two
            corner = (a1 - a2) / (b2 - b1) if b1 != b2 else np.nan
            meet = bool(uz[max(end - 2, 0)] <= corner <= uz[min(start + 1, uz.size - 1)])
            off = abs(start - place)
            if off <= (2 if meet else 0) and (best is None or off < best[0]):
                best = off, ((a1 + b1 * here, b1), (a2 + b2 * here, b2)), meet
        if best is None:
            return None
        flat = 1e-9 * max(abs(b) for *_, b in lines)
        sides = tuple((level, slope if abs(slope) > flat else 0.0) for level, slope in best[1])
        scale = (np.log(10) if logs else 1 / at) if turned else at * np.log(10) if logs else 1.0
        axis = replace(r, values=np.log10(u), transform="log10") if turned else replace(
            r, values=u, transform="identity" if logs else r.transform)
        if turned:  # told per tenfold increase
            sides, scale = tuple((level, slope * np.log(10)) for level, slope in sides), \
                scale / np.log(10)
        return sides, best[2], float(scale), axis
    return None


# ---------------------------------------------------------------------------------------
# a switch that a part of the rows follows
# ---------------------------------------------------------------------------------------


def per_switch(
    x: np.ndarray, y: np.ndarray, d: np.ndarray, c: float, h: float,
    unit: np.ndarray | None = None,
) -> tuple[float, tuple[float, float]]:
    """The jump of ``y`` over that of ``d`` at ``c``, within ``h`` of it, and its 95% interval.

    The size is that of straight lines, like the jump that a reader sees. The interval comes
    from curves, and it holds the size. It is (-inf, inf) if ``d`` may not jump at all, and NaN
    if nothing can be measured.
    """
    from natex.estimate.local2sls import jumps, ratio_interval  # it needs this package first

    Y = np.c_[y, d]
    straight, bent = (jumps(x, Y, c, h, degree, unit) for degree in (1, 2))
    known = d[np.isfinite(d)]
    if straight is None or bent is None or not (
            abs(straight[0][1]) > 1e-9 * max(float(np.ptp(known)), 1e-300)):
        return NONE[0], NONE
    size = float(straight[0][0] / straight[0][1])
    low, high = ratio_interval(*bent)
    return size, (min(low, size), max(high, size))


def _switching(rows: ColumnTable, f: Finding, members: Sequence[Test]) -> list[Variable]:
    """The yes/no columns that flip at the cutoff of ``f`` for a large part of the rows."""
    t, x = f.test, rows[f.test.running].values
    keys = dict.fromkeys(m.target for m in members if m.clear and m.kind == "jump")
    out = []
    for v in (rows[k] for k in keys if k in rows):
        if v.transform in ("flag", "level") and v.source != rows[t.target].source and abs(local_fit(
                x, v.values, t.cutoff, "jump", bandwidth=f.effect.bandwidth).estimate) >= SWITCH:
            out.append(v)
    return out


# ---------------------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------------------


def treatments(table: ColumnTable, rule: Sequence[str], given: str) -> tuple[str, ...]:
    """The columns that a rule changes at a cutoff, or after which somebody named it, and what
    those are worth who have it."""
    known = (*rule, *(v.key for v in table.variables if given and given in (v.key, v.source)))
    return (*known, *paid(table, known))


def paid(table: ColumnTable, columns: Sequence[str]) -> list[str]:
    """The amounts that go with these yes/no columns, where not everybody gets the same."""
    flags = [table[k] for k in columns if k in table and table[k].kind == "binary"]
    return [v.key for v in table.of_kind("numeric") if any(
        amount_of(v.values, b.values) for b in flags)]


def is_treatment(table: ColumnTable, f: Finding, given: str) -> bool:
    """Is this the jump of the column after which somebody named the cutoff?"""
    return f.test.kind == "jump" and f.test.target in table and given in (
        f.test.target, table[f.test.target].source)


def add_per_unit(
    table: ColumnTable, rel: Relations, f: Finding, rule: Sequence[str] = (), given: str = "",
    switch: Finding | None = None, members: Sequence[Test] = (),
) -> None:
    """Add to a finding what one unit of the treatment does, if anything says which column that is.

    ``rule``: the columns that switch or bend at this point by a rule. ``given``: what happened
    there, if somebody named the point; the name of a column says that it is the treatment.
    ``switch``: the finding about a yes/no column that the sentence names as the reason, and
    ``members`` are all the columns that change there.
    """
    t = f.test
    if t.design not in ("rd", "its", "within") or t.kind not in ("jump", "kink") or \
            t.target not in table or not np.isfinite(f.effect.estimate):
        return
    rows = table.within(t.group) if t.design == "within" else table
    r, v = rows[t.running], rows[t.target]
    exact = dict.fromkeys((*rule, *(k for a, k in rel.rules if a == t.running)))
    named = [a.key for a in rows.variables if given in (a.key, a.source) and a.source != v.source]
    there = [k for k in named if k in exact] if named else rule or (exact if given else ())
    turns = [turn for k in there if k in rows for a in amounts_of(rows[k]) if a.source != v.source
             and (turn := by_rule(rows, r, a, t.cutoff, t.kind)) is not None]
    several = list(dict.fromkeys(turn.amount.key for turn in turns))
    if len(several) > 1:
        f.sentence += (f" There {', '.join(several[:-1])} and {several[-1]} change at once, so "
                       "nobody can tell what one unit of each does.")
    elif turns:
        other = "" if switch is None else rows[switch.test.target].source
        _tell_rule(rows, f, turns[0], r, "" if other == turns[0].amount.source else other)
    elif t.kind == "jump" and t.design != "its" and not (named and there):
        amounts = [k for k in rule if k in rows and rows[k].kind == "numeric"] or paid(rows, rule)
        amounts = [k for k in amounts if (t.running, k) not in rel.schedules]  # it only bends there
        taken = [rows[k] for k in named or amounts] or _switching(rows, f, members)
        if len(taken) == 1 and (named or amounts or switch is not None and taken[0].key == (
                switch.test.target)
                                and (given or rule or one_sided(rows, switch))):
            _tell_part(rows, f, taken[0], r, known=switch is not None and (
                switch.test.target == taken[0].key))


def _tell_rule(rows: ColumnTable, f: Finding, turn: Turn, r: Variable, other: str = "") -> None:
    """The size per unit of an amount that everybody gets by a rule. ``other``: what else switches
    there. It may be how the amount works, or a reason of its own."""
    e, key = f.effect, turn.amount.key
    size, ends = e.estimate / turn.change, sorted(q / turn.change for q in e.ci)
    if f.test.kind == "jump":
        far = turn.change
        there = "{} goes from {} to {}".format(key, *apart(turn.before, turn.after))
    else:  # how far the bend takes the amount away from its old line
        far = abs(turn.change) * e.bandwidth
        pace, per = _pace(turn.along, _reach(r, f.test.cutoff, e.bandwidth, turn.along))
        slopes = _slopes(turn.amount, *(pace * s for s in turn.slope))
        there = "the slope of {} goes from {} to {} {}".format(
            key, *("0" if s == "+0" else s for s in slopes), per)
    if not (np.isfinite(far) and far):
        return
    step = _round_step(turn.amount, far)
    if f.test.kind == "jump" and np.isclose(abs(far), abs(step.size)):
        words = f"There {there}."  # that is the size which is told already
    else:
        much = _much(rows, f, size * step.size, [q * step.size for q in ends],
                     "" if f.test.clear else step.more)
        words = f"There {there}: for every {step.more}, {much}." if f.test.clear else (
            f"There {there}, so {much}.")
    only = f"nothing but {key} changed at that moment" if r.kind == "time" else (
        f"the rule works through nothing but {key}")
    only += other and f", and {other} changes only because of it"
    f.sentence += f" {words}"
    f.assumption += f" The size per unit of {key} needs one thing more: {only}."
    f.evidence["treatment"] = r, turn.amount, None
    f.effect = replace(e, per_unit=PerUnit(
        float(size), (float(ends[0]), float(ends[1])), key, f"1 of {key}",
        f"for every {step.more} of {key}", only))


def _tell_part(rows: ColumnTable, f: Finding, d: Variable, r: Variable, known: bool) -> None:
    """The size for those that switch, or for every unit of an amount that not all of them get.
    ``known``: the sentence says already how many switch, or how much of it they get."""
    e, y, amounts, switched = f.effect, f.evidence["values"], amounts_of(d), d.kind == "binary"
    if not (switched or amounts):
        return
    amount = amounts[0] if len(amounts) == 1 else None  # several that change in the same rows
    a = d if amount is None else amount
    size, ends = per_switch(r.values, y.values, a.values, f.test.cutoff, e.bandwidth,
                            rows.dependent(r.key, y.key))
    if not np.isfinite(size):
        return
    change = local_fit(r.values, a.values, f.test.cutoff, "jump", bandwidth=e.bandwidth).estimate
    fit = local_fit(r.values, d.values, f.test.cutoff, "jump", bandwidth=e.bandwidth)
    if not known:
        before, after = (_level(d, level) for level, _ in fit.lines)
        f.sentence += f" There {_average(d, rows.rows_are)} " + (
            f"goes from {before} to {after}." if before != after else f"stays at {after}.")
    who = f"for the {rows.rows_are} that switch there" if switched else ""
    if amount is None:  # told as it happens there: from yes to no if they lose it
        way, more, of, unit = np.sign(change), "", d.key, f"{d.key}, instead of {d.other or 'not'}"
    else:
        step = _round_step(a, float(np.nanmax(a.values) - np.nanmin(a.values)) if switched else
                           change, change)
        way, more, of, unit = step.size, f"{step.more} of {a.key}", a.key, f"1 of {a.key}"
    told = " ".join(q for q in (who, more and f"for every {more}") if q)
    only = (f"the cutoff works through nothing but {of}, and no {rows.rows_are} "
            f"{'switch' if switched else 'go'} the other way")
    if np.isfinite(ends).all():
        much = _much(rows, f, size * way, [q * way for q in ends], more)
        f.sentence += f" {capitalized(', '.join(q for q in (who, much) if q))}."
        f.assumption += (f" The size for "
                         f"{'those that switch' if switched else f'every unit of {of}'}"
                         f" needs more: {only}.")
    else:
        told += ": the data cannot tell"
        f.sentence += (
            f" Too few {rows.rows_are} switch there to say what {of} does for each of them."
            if switched else f" There {of} changes too little to say what one unit of it does.")
    f.evidence["treatment"] = r, d, fit.lines
    f.effect = replace(e, per_unit=PerUnit(
        size, (float(ends[0]), float(ends[1])), of, unit, told, only))


def _round_step(amount: Variable, far: float, way: float | None = None) -> Step:
    """The largest round step that is no longer than the way that the amount went."""
    size = 10.0 ** np.floor(np.log10(abs(far)) + 1e-9)
    return Step(float(np.copysign(size, far if way is None else way)), amount)


def _reach(r: Variable, c: float, h: float, along: Variable) -> float:
    """How wide the window around the cutoff is, in the units of ``along``."""
    if r.transform == "log10" and along.transform != "log10":
        return float(10.0**c * np.sinh(h * np.log(10)))
    return h


def _much(
    rows: ColumnTable, f: Finding, size: float, ends: Sequence[float], more: str = "",
) -> str:
    """"the average of results is 0.84 higher (95% interval 0.7 to 0.98)", or by how much it could
    change if the answer is no. ``more``: for every unit of what, unless the sentence says so."""
    v, nan = rows[f.test.target], float("nan")
    average, (much, interval) = _average(v, rows.rows_are), _change(
        v, Effect(size, nan, tuple(sorted(ends)), nan, nan))
    if not f.test.clear:
        interval = interval.split(", so maybe")[0]
        return f"every {more} could change {average} by {interval}" if more else (
            f"{average} could change by {interval}")
    scale = _ends(v)
    if scale is not None and size:  # 0.4 percentage points, and not "equally high"
        d = scale.times * size
        much = scale.differ(d, int(np.clip(1 - np.floor(np.log10(abs(d))), scale.digits, 6)))
    return f"{average} is {much}{more and f' for every {more}'} (95% interval {interval})"


# ---------------------------------------------------------------------------------------
# the picture
# ---------------------------------------------------------------------------------------


def draw_treatment(ax, f: Finding, rows: str) -> None:
    """The treatment along the axis of the finding, in the same window: what the rule makes of it,
    or averages of rows that follow the cutoff in part. A small panel next to the checks."""
    from natex.sweep import figures as draw  # drawn on demand, and it needs the words of findings

    (r, v, lines), c, h = f.evidence["treatment"], f.test.cutoff, f.effect.bandwidth
    ok = np.isfinite(r.values) & np.isfinite(v.values) & (np.abs(r.values - c) < h)
    order = np.argsort(r.values[ok], kind="stable")
    x, y = r.values[ok][order], v.values[ok][order]
    if lines is None:
        sides = [(x[m], y[m]) for m in (x < c, x >= c)]
    else:
        b = bin_series(x, min(24, max(8, x.size // 8)), split=c)
        sides = [(u, level + slope * (u - c)) for u, (level, slope) in zip(
            (np.array([x[0], c]), np.array([c, x[-1]])), lines, strict=True)]
        x, y = b.center, b.mean(y)
    for m, line, color in zip((x < c, x >= c), sides, SIDES, strict=True):
        if lines is not None:
            draw.dots(ax, x[m], y[m], color, 22)
        ax.plot(*line, color=color, linewidth=2.4, solid_capstyle="round", zorder=4)
    draw.cut_line(ax, c, "")
    ax.set_ylim(*draw.limits(y, *(w for _, w in sides), share=v.kind == "binary"))
    ax.grid(True, axis="y")
    draw.format_axis(ax.xaxis, r, r.key)
    draw.format_axis(ax.yaxis, v, "")
    if (ticks := ax.get_xticks()).size > 5 and r.transform == "log10":  # they need room
        ax.set_xticks(ticks[::2])
    ax.set_title(capitalized(_average(v, rows).removeprefix("the ")) if lines is not None else
                 f"The {'course of' if r.kind == 'time' else 'rule for'} {v.key}", loc="left",
                 color=SOFT_INK, pad=16)
