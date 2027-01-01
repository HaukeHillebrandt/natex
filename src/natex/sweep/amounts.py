"""How a treatment that is an amount is checked, told and drawn (statistics: ``natex.sweep.dose``).

States raise a minimum wage, each by its own step. The finding says what an outcome did for every
unit of the amount, "for every 1 by which a state raised minwage", in steps that a quarter of the
units took. Two checks are for amounts only. Larger steps should do more, which no yes/no column
can show, and where the amount goes the other way the outcome should, too.

An amount with a few values is also a yes/no column ("minage rises"). Both are asked, and
:func:`amount_or_switch` keeps the version that says more for every outcome.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from textwrap import fill

import numpy as np
import pandas as pd

from natex.data.parse import name_parts
from natex.report.raincloud import rain_offsets, raincloud
from natex.report.style import AXIS, INK, MUTED, SIDES, SOFT_INK
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.designs import Test
from natex.sweep.dose import DoseEffect, Part, dose_effect
from natex.sweep.findings import (
    CAUSAL,
    CLEAR,
    NAMED,
    UNITS,
    Check,
    Effect,
    Finding,
    PerUnit,
    TooLittle,
    _answer,
    _average,
    _left_out,
    _many,
    _no_single_unit,
    _percent,
    _placebo,
    _size,
    _steepness,
    _the,
    _title,
    _told,
    _verdict,
    grade_of,
    with_other_laws,
)
from natex.words import format_number

MORE, BACK, GONE = "the more, the more", "back when it goes back", "gone afterwards"
TWICE = np.log10(2)


# ---------------------------------------------------------------------------------------
# one story per column
# ---------------------------------------------------------------------------------------


def same_as(part: Part, whole: float) -> bool | None:
    """Does a part of the data say what all of it says? None if it cannot tell.

    Yes if its 95% interval lies on the same side of zero, no if it leaves out half of the whole
    and everything beyond, but not zero.
    """
    low, high = sorted((part.estimate + k * part.se) / whole for k in (-2, 2))
    if not np.isfinite(high - low):
        return None
    return True if low > 0 else False if high < 0.5 else None


def amount_or_switch(table: ColumnTable, events: Iterable, said: Iterable = ()) -> list:
    """An amount and the yes/no column that was made of it are one event, and every outcome is told
    in one of the two versions.

    Per unit of the amount if larger steps did more, as a mere switch if they did not. If nobody
    can tell, the version with the lower p-value counts, and the amount if both are as clear.
    Nothing is told that events in ``said`` tell already. A yes/no column of its own that says
    whether a unit has left its first amount is that switch as well, and goes by its own name.
    """
    events, said = list(events), list(said)
    laws = {e.lead.group: e.lead for e in (*events, *said) if e.lead.design == "policy"}
    moved = {e.lead.group: _has_moved(table, e.lead) for e in (*events, *said)
             if e.lead.design == "dose"}
    twin = {law: table[amount].source for law, t in laws.items() for amount, on in moved.items()
            if _same_switch(table[law].values, on)}

    def column(e) -> tuple[str, str] | None:
        t = e.lead
        if t.design not in ("dose", "policy"):
            return None
        v = table[t.group]
        return t.running, twin.get(v.key, v.key if _one_of_several_laws(table, v) else v.source)

    known = {(column(e), t.target) for e in said if column(e) for t in e.members}
    out, homes = [], {}
    for e in events:
        mine = column(e)
        if mine is not None:
            e.members = [t for t in e.members if (mine, t.target) not in known]
            if not e.members:
                continue
            home = homes.setdefault(mine, e)
            if home is not e:
                home.members = _one_version(table, home.members + e.members)
                home.given = home.given or e.given
                home.lead = min(home.members, key=lambda t: t.p_value)
                continue
            e.lead = min(e.members, key=lambda t: t.p_value)
        out.append(e)
    return out


def _one_of_several_laws(table: ColumnTable, v: Variable) -> bool:
    """Is it one kind of a law that is compared with no law at all? Then it is not known where
    another kind is in force. Kinds that are compared with each other say one thing together."""
    others = [o for o in table.variables if o.source == v.source and None not in (
        o.level, v.level) and o is not v]
    return bool(others) and all(np.isnan(v.values[o.values == 1]).all() for o in others)


def _has_moved(table: ColumnTable, t: Test) -> np.ndarray:
    """Whether a unit has another amount than at first, row by row; NaN where nobody knows."""
    d = pd.DataFrame({"u": table.units[t.unit], "t": table[t.running].values,
                      "x": table[t.group].values})
    d = d[d["u"] >= 0].sort_values("t", kind="stable")
    first = d.groupby("u")["x"].transform("first")
    on = np.full(table.n, np.nan)
    on[d.index] = np.where(d["x"].notna(), ~np.isclose(d["x"], first), np.nan)
    return on


def _same_switch(x: np.ndarray, on: np.ndarray) -> bool:
    """Are two switches on in the same rows, give or take one in ten? Most rows are off in both."""
    known = np.isfinite(x) & np.isfinite(on)
    a, b = x[known] == 1, on[known] == 1
    return bool(a.any() and (a & b).sum() >= 0.9 * (a | b).sum())


def _one_version(table: ColumnTable, tests: list[Test]) -> list[Test]:
    """For every outcome what the amount did, or what the switch did. A column of the table comes
    before one that was made of the amount."""
    tests = sorted(tests, key=lambda t: table[t.group].source == t.group)
    dose, switch = ({t.target: t for t in tests if t.design == d} for d in ("dose", "policy"))
    for target in dose.keys() & switch.keys():
        a, b = dose[target], switch[target]
        more = None if a.adoption is None else same_as(a.adoption.more, a.adoption.estimate)
        del (dose if more is False or more is None and b.p_value < a.p_value else switch)[target]
    return sorted((*dose.values(), *switch.values()), key=lambda t: t.p_value)


# ---------------------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------------------


def unit_words(unit: str) -> tuple[str, str]:
    """One of them, and several: "a state" and "states". A name that says nothing to a reader is
    put behind a word that does: "a unit (fcode)"."""
    word = unit.lower()
    if word not in NAMED:
        return f"a unit ({unit})", f"units ({unit})"
    many = word[:-1] + "ies" if word[-1] == "y" and word[-2] not in "aeiou" else (
        word if word[-1] == "s" else f"{word}s")
    return f"{'an' if word[0] in 'aeio' else 'a'} {word}", many


@dataclass(frozen=True)
class Step:
    """The change of an amount for which the effect is told."""

    size: float  # on the scale of the column; negative if most units lowered it
    amount: Variable

    @property
    def up(self) -> bool:
        return self.size > 0

    @property
    def twice(self) -> bool:
        """Told for every doubling, or halving?"""
        return self.amount.transform == "log10" and np.isclose(abs(self.size), TWICE)

    @property
    def much(self) -> str:
        """"10%", "dollar", "10 points", "0.1"."""
        if self.amount.transform == "log10":
            return "10%"
        named = next((w for part in name_parts(self.amount.key) for w in part if w in UNITS),
                     "points" if self.amount.top == 100 else None)
        return format_number(abs(self.size)) if named is None else _many(abs(self.size), named)

    def for_every(self, one: str) -> str:
        """"For every 1 by which a state raised minwage"."""
        if self.twice:
            return f"Each time {one} {'doubled' if self.up else 'halved'} {self.amount.key}"
        return (f"For every {self.much} by which {one} {'raised' if self.up else 'lowered'} "
                f"{self.amount.key}")

    @property
    def per(self) -> str:
        """"for every 1 by which minwage goes up"."""
        if self.twice:
            return f"for every {'doubling' if self.up else 'halving'} of {self.amount.key}"
        return (
            f"for every {self.much} by which {self.amount.key} goes {'up' if self.up else 'down'}"
        )

    @property
    def more(self) -> str:
        """"1000 more", "dollar less"."""
        return f"{self.much} {'more' if self.up else 'less'}"

    @property
    def with_it(self) -> str:
        """"With minwage up by 1"."""
        if self.twice:
            return f"With {self.amount.key} {'doubled' if self.up else 'halved'}"
        one = self.much if self.much[0].isdigit() else f"one {self.much}"
        return f"With {self.amount.key} {'up' if self.up else 'down'} by {one}"


def told_step(amount: Variable, change: np.ndarray) -> Step:
    """The largest round step that a quarter of the units went, in the direction of most of them.
    ``change``: how far each unit went, on the scale of the column."""
    way = 1 if (change > 0).sum() >= (change < 0).sum() else -1
    far = float(np.quantile(np.abs(change), 0.75))
    if amount.transform != "log10":
        return Step(way * 10.0 ** np.floor(np.log10(far) + 1e-9), amount)
    if far >= 0.75 * TWICE:
        return Step(way * TWICE, amount)
    return Step(float(np.log10(1 + way * 0.1)), amount)


def how_far(amount: Variable, change: np.ndarray) -> str:
    """"all raised it, by 0.5 to 4", "10 raised it and 4 lowered it, by 3 each"."""
    up, down = int((change > 0).sum()), int((change < 0).sum())
    who = f"{up} raised it and {down} lowered it" if up and down else (
        f"{'all' if max(up, down) > 1 else 'it'} {'raised' if up else 'lowered'} it")
    logs = amount.transform == "log10"
    size = np.abs(10.0**change - 1 if logs else change)
    low, high = (_percent(1 + q) if logs else format_number(q)
                 for q in (float(size.min()), float(size.max())))
    each = " each" if size.size > 1 else ""
    return f"{who}, by {low}{each}" if low == high else f"{who}, by {low} to {high}"


def _went(size: str) -> str:
    """"2.0 lower" as what happened: "fell by 2.0"."""
    for word, verb in ((" higher", "rose by "), (" lower", "fell by ")):
        if size.endswith(word):
            return verb + size.removesuffix(word)
    return "did not change" if size.startswith("equally") else f"became {size}"


# ---------------------------------------------------------------------------------------
# the finding
# ---------------------------------------------------------------------------------------


def _larger_steps(e: DoseEffect, v: Variable, step: Step) -> Check:
    """Did the outcome change more where the step was larger?"""
    more, alike = e.more, same_as(e.more, e.estimate)
    if alike is None:
        return Check(MORE, None, "all units went about as far" if np.isnan(more.estimate) else
                     "too few units, or steps that are too much alike, to see whether larger ones "
                     "do more")
    low, high = (_steepness(v, q) for q in sorted(
        step.size * (more.estimate + k * more.se) for k in (-2, 2)))
    low = low.removesuffix(" points") if high.endswith(" points") else low
    size = (f"({_steepness(v, step.size * more.estimate)} {step.per}; 95% interval {low} to "
            f"{high})")
    return Check(MORE, alike, f"among the units that changed it, those that went further changed "
                 f"more {size}" if alike else
                 f"among the units that changed it, those that went further did not change more "
                 f"{size}: it may count that the amount changed, and not how far")


def _other_way(e: DoseEffect, v: Variable, step: Step) -> Check:
    """Did the outcome go the other way where the amount did?"""
    fewer, way = (e.down, "down") if e.up.n >= e.down.n else (e.up, "up")
    who = "one unit" if fewer.n == 1 else f"{fewer.n} units"
    if not fewer.n:
        return Check(BACK, None, f"no unit went {way}, so nobody can see whether the outcome goes "
                     "back when the amount does")
    alike = same_as(fewer, e.estimate)
    if alike is None:
        return Check(BACK, None, f"only {who} went {way}: too few to see whether the outcome goes "
                     "back when the amount does")
    back = _steepness(v, -step.size * fewer.estimate)
    return Check(BACK, alike, f"where the amount went {way} ({who}) the outcome "
                 f"{'went' if alike else 'did not go'} the other way{', too' if alike else ''} "
                 f"({back} for as large a step)")


def _left_over(e: DoseEffect) -> Check:
    """Is the change gone where the amount is back where it was? Half of it or more should not be
    there any more, and a few units cannot tell."""
    left = e.remains.estimate / e.estimate
    low, high = sorted((e.remains.estimate + k * e.remains.se) / e.estimate for k in (-2, 2))
    back = "when the amount is back where it was"
    if high < 0.5:
        return Check(GONE, True, f"{back}, {max(100 * left, 0):.0f}% of the change is left")
    if low > 0 and left >= 0.5:
        return Check(GONE, False, f"{back}, {100 * left:.0f}% of the change is still there: "
                     "something that stays explains it as well")
    who = "one unit" if e.remains.n == 1 else f"{e.remains.n} units"
    return Check(GONE, None, f"{who} went back to {'its' if e.remains.n == 1 else 'their'} first "
                 "amount: too few to see whether the change goes away as well")


def about_an_amount(table: ColumnTable, t: Test, r: Variable, rng: np.random.Generator) -> Finding:
    """What an outcome does for every unit of an amount that units change in steps."""
    v, amount, ids = table[t.target], table[t.group], table.units[t.unit]
    e, known = t.adoption, ids >= 0
    if e is None:
        e = dose_effect(*(x[known] for x in (ids, r.values, amount.values, v.values)), rng)
    if e.reason is not None:
        raise TooLittle(e.reason)
    change, n = e.steps["last"], e.n_treated + e.n_control
    step = told_step(amount, change)
    larger = int((np.abs(e.placebo) >= abs(e.estimate) * (1 - 1e-9)).sum())
    lowest = f"; with {n} units p cannot be lower than {e.smallest_p:.2g}" \
        if e.smallest_p > CLEAR else ""
    before = e.path["gap"][e.path["event_time"] < 0]
    checks = [
        _verdict("parallel before", e.pretrend_p, e.pretrend_p > 0.05,
                 "before their first step the units that changed it were not already drifting that "
                 f"way (p = {e.pretrend_p:.2g})",
                 "before their first step the units that changed it were already drifting away "
                 f"(p = {e.pretrend_p:.2g})", "too few earlier periods to check the trend"),
        _placebo(e.p_value, e.placebo.size, "assignments", larger, lowest),
        _no_single_unit(e, ids, table.labels(t.unit), "units that changed it"),
        _verdict("quiet before", float(np.abs(before).max()) if before.size else None,
                 before.size > 0 and np.abs(before).max() < abs(e.estimate),
                 "no earlier period shows a gap as large as the effect",
                 "an earlier period already shows a gap as large as the effect",
                 "no earlier periods"),
        _larger_steps(e, v, step),
        _other_way(e, v, step),
        _size(e.ci),
    ]
    if e.remains.n:
        checks.append(_left_over(e))
    ends = sorted(step.size * q for q in e.ci)
    move = step.size * e.estimate
    eff = Effect(move, abs(step.size) * e.se, (ends[0], ends[1]), e.level, e.level + move,
                 per_unit=PerUnit(e.estimate, e.ci, amount.key, _one_unit(amount), step.per))
    (one, many), rows = unit_words(t.unit), table.rows_are
    told, average, the = _told(v, eff), _average(v, rows), _the(v, rows)
    others = (
        f"{many} that kept theirs" if e.n_control else f"{many} that had not changed theirs yet"
    )
    goes = f"when {amount.key} goes {'up' if step.up else 'down'}"
    sure = checks[4].passed
    yes = f"A {'rise' if move > 0 else 'fall'} in {the} {goes}"
    if sure:
        yes = (f"The more {amount.key} goes {'up' if step.up else 'down'}, the "
               f"{'higher' if move > 0 else 'lower'} {the}")
    went = _went(told.size) if told.size else f"went from {told.left} to {told.right}"
    interval = "" if told.rough else f" (95% interval {told.interval})"
    first = r.show(float(e.trajectories["adoption"][0]))
    there = known & np.all([np.isfinite(x.values) for x in (r, amount, v)], axis=0)
    seen, last = np.unique(ids[there]).size, float(e.trajectories["time"][-1])
    later = r.values[there][r.values[there] > last]  # when nobody was left to compare with
    facts = (f"Until {r.show(last)}, {e.n_treated} of {n} {many} had changed {amount.key}, the "
             f"first in {first}: " if later.size else
             f"{e.n_treated} of {n} {many} changed {amount.key}, first in {first}: ") + (
        f"{how_far(amount, change)}.")
    doubt = {True: "", None: " Whether larger steps do more cannot be told from these data.",
             False: " Larger steps did not do more: it may count that it changed, not how "
                    "far."}[sure]
    sentence = _answer(
        t, eff, told, f"{step.for_every(one)}, {average} {went}{interval}, compared with {others}. "
        f"{facts}{doubt}",
        f"{step.with_it}, {average} is {told.right}, and {others} imply {told.left}", "change")
    if not t.clear:  # the answer comes first
        sentence += f" {facts}"
    sentence += with_other_laws(table, t, r)
    least = e.smallest_p
    if least > t.level or 0.01 < least and e.p_value < 1.5 * least:
        sentence += (f" With so few units p cannot fall below 1/{1 / least:.0f}, however large the "
                     "change is.")
    if later.size:
        rest = "last one" if e.n_control == 1 else f"other {e.n_control}"
        sentence += (f" The {rest} followed in {r.show(float(later.min()))}, so what came later "
                     "can be compared with nobody and is not used.")
    sentence += _left_out(seen - n, seen, many, "no before and after can be compared there")
    return Finding(
        t, eff, checks, grade_of(checks, comparison=True),
        _title(t, yes, f"change in {the} {goes}"), sentence,
        f"{CAUSAL} the {many} that changed {amount.key} would otherwise have moved in parallel "
        "with the others, whether their steps were small or large.",
        evidence={"placebo": step.size * e.placebo, "dose": e, "step": step, "per": step.per})


def _one_unit(amount: Variable) -> str:
    """What a slope is measured per: 1 on the scale of the column."""
    return (
        f"tenfold increase in {amount.key}" if amount.transform == "log10" else f"1 of {amount.key}"
    )


# ---------------------------------------------------------------------------------------
# the picture
# ---------------------------------------------------------------------------------------


def draw_amount(plt, table: ColumnTable, f: Finding):
    """What every unit did against how far it went, next to those that did not move; and the course
    before and after the first step."""
    from natex.sweep import figures as draw  # drawn on demand, and it needs the words of findings

    def scale(axis, v: Variable, name: str, wide: int) -> str:
        """Readable ticks, and the name of what differs with its unit, which stays in one piece."""
        unit = draw.change_axis(axis, v).removeprefix(", ").replace(" ", "\N{NO-BREAK SPACE}")
        return fill(f"{name}, {unit}" if unit else name, wide)

    t, e, step = f.test, f.evidence["dose"], f.evidence["step"]
    v, amount, many = table[t.target], table[t.group], unit_words(t.unit)[1]
    fig, (ax, side) = draw.canvas(plt, f.headline, f"{draw.DESIGN_NAMES[t.design, t.kind]} · "
                                  f"{e.n_treated} {many} that changed {amount.key}, {e.n_control} "
                                  f"that kept theirs, {e.n_periods} periods")
    size, change = e.steps["size"], e.steps["change"]
    ends = np.array([min(size.min(), 0.0), max(size.max(), 0.0)]) * 1.04
    wide = 0.16 * np.ptp(ends)  # of the cloud of those that did not move, on the axis of the steps
    if e.stayed.size:
        cloud = ax.inset_axes(
            [-wide / 2, 0, wide, 1], transform=ax.get_xaxis_transform(), sharey=ax
        )
        raincloud(cloud, [e.stayed], labels=[""], colors=[MUTED])
        cloud.axis("off")
    if np.isfinite(e.ci).all():
        ax.fill_between(
            ends, e.ci[0] * ends, e.ci[1] * ends, color=SIDES[1], alpha=0.12, linewidth=0
        )
    line, = ax.plot(ends, e.estimate * ends, color=SIDES[1], linewidth=2.4, zorder=2.5)
    beside = np.array([(size[:i] == s).sum() for i, s in enumerate(size)])  # as far as another one
    draw.dots(ax, size + 0.02 * np.ptp(ends) * (rain_offsets(size.size)[beside] - 0.5) * (
        np.array([(size == s).sum() for s in size]) > 1), change, SIDES[1],
        44 if size.size <= 60 else 24)
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.set_xlim(min(ends[0], -0.6 * wide) - 0.02 * np.ptp(ends),
                max(ends[1], 0.6 * wide) + 0.02 * np.ptp(ends))
    ax.set_ylim(*draw.limits(np.r_[change, e.stayed], change, [0.0]))
    ax.grid(True, axis="y")
    ax.set_xlabel(scale(ax.xaxis, amount, f"how far {amount.key} went", 80))
    ax.set_ylabel(scale(ax.yaxis, v, f"change in {_the(v, table.rows_are)}", 46))
    dot = [plt.Line2D([], [], marker="o", linestyle="", markersize=6, color=c)
           for c in (SIDES[1], MUTED)]
    named = [(dot[0], f"{many} that changed it, one dot each"),
             (line, "the effect in the text, and its 95% interval"),
             (dot[1], f"{many} that kept theirs")]
    legend = ax.legend(*zip(*named[:3 if e.stayed.size else 2], strict=True), loc="best",
                       fontsize=8.5, frameon=True, framealpha=0.85, edgecolor="none",
                       labelcolor=INK)
    fig.canvas.draw()  # it says how large the legend is
    box, spots = legend.get_window_extent(), np.c_[
        np.r_[size, np.zeros(e.stayed.size)], np.r_[change, e.stayed]]
    if box.count_contains(ax.transData.transform(spots)):  # no corner is free: more room above
        (low, high), room = ax.get_ylim(), 1.1 * box.height / ax.bbox.height
        if e.stayed.size:
            high = max(high, cloud.dataLim.y1)
        ax.set_ylim(low, (high - room * low) / (1 - room))
        legend.set_loc("upper right")

    k, gap = e.path["event_time"], step.size * e.path["gap"]
    for m, color in ((k < 0, SIDES[0]), (k >= 0, SIDES[1])):
        side.plot(k[m], gap[m], color=color, linewidth=2, zorder=2)
        draw.dots(side, k[m], gap[m], color, 26 if k.size <= 30 else 14)
    side.axhline(0, color=AXIS, linewidth=1, zorder=1)
    draw.cut_line(side, -0.5, "")
    side.xaxis.set_major_locator(plt.MaxNLocator(nbins=6, integer=True))
    side.set_xlabel("periods since the first step")
    side.grid(True, axis="y")
    side.set_title(scale(side.yaxis, v, step.with_it, 36), loc="left", color=SOFT_INK)
    return fig
