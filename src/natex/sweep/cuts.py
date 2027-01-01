"""Breaks among the rows below or above some value of another column.

y jumps at age 65, but only for people with an income of 20,000 or less, and no column says so.
A category has groups to look into; a measured column has to be cut first, and nobody knows
where. So every other measured column is cut at a few values, and the rows on each side of each
cut are asked whether y jumps along x among them (:func:`corner_tests`).

*What is paid for.* The question is asked once for every x and y. Its p-value is the smallest one
of all groups times their number: every cut of every column had its chance, on both sides.

*Time.* Dozens of groups for every x and y would take many times as long as the rest of the sweep.
Nearly all of them can be ruled out by averages in a few bins: :class:`FirstLook` fits the curves
and jumps of :mod:`natex.sweep.breaks` to all groups and outcomes at once, and the others on the
far side of the cut as well. A group in which the jump is so small that the p-value could not
count after all the groups, or whose jump the others share, gets no further. Of the rest only the
clearest group is searched closely. That costs no validity: whichever group is chosen, its p-value
pays for all of them.

*The second limit.* A cut at a quantile is not the limit. Once a jump is found, the limit is
where the jump stops: the value of the other column that parts those who jump from those who do
not (:func:`limit_of`), with the range in which it may lie (Hansen 2000).

*Two edges.* Where the limit is a real one, y jumps back along the other column. A steep but smooth
curve may look like one of the two jumps. It explains a corner only if curves can look like both of
them (:func:`both_smooth`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import chi2

from natex.data.parse import date_in, decimal_comma, read_value, spelled_out
from natex.sweep.breaks import INSIDE, LR_CRIT_95, Bins, bin_series, spline_basis, untestable
from natex.sweep.columns import ColumnTable, Variable
from natex.sweep.derived import raw
from natex.words import value_text

SIGNS = {">=": "or more", ">": "more than", "<=": "or less", "<": "less than"}
OTHER = {">=": "<", ">": "<=", "<=": ">", "<": ">="}
# shares of the rows that lie below the cuts of a column: the fewer columns there are, the more
SHARES = {5: (0.15, 0.3, 0.5, 0.7, 0.85), 4: (0.2, 0.4, 0.6, 0.8), 3: (0.25, 0.5, 0.75),
          2: (1 / 3, 2 / 3), 1: (0.5,)}
MOST_CUTS = 36  # of all columns together
MODELS = (1, 2, 3, 4, 6)  # columns of the curves of the first look: flat up to a cubic spline
# The jump of a group goes further when the first look finds a gain that may belong to a p-value of
# 0.05 after all groups are counted, and the others clearly do something else. Among 3,800 groups
# with a jump the first of these conditions lost 1% of those with such a p-value, and 0.2% of
# those with a tenth of it
APART, FULL = 6.0, 3  # squared t-value of the difference; how many groups get a closer look
ITSELF = 0.01  # p-value of a jump in the column that was cut, at the place where y jumps


@dataclass
class Cut(Variable):
    """The rows on one side of a value of a measured column: "income <= 20,000"."""

    of: str = ""  # the column
    sign: str = ">="
    limit: float = float("nan")  # in the units of the table
    words: str = ""  # "income is 20,000 or less"
    among: str = ""  # "income up to 20,000"
    tried: int = 0  # how many groups were looked at to find this one; 0: somebody named it
    # what is known about the limit, for every (running variable, outcome): the values between which
    # it may lie, of a recorded rule under ("", ""), and the test for a jump back there along the
    # column itself. The p-value of that is 1 if there is none; it is missing where nobody can ask
    around: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    back: dict[tuple[str, str], object] = field(default_factory=dict)

    def range_of(self, t) -> tuple[float, float]:
        """Where the limit may lie, as far as the break ``t`` tells, or another one at its place."""
        near = [v for (running, _), v in self.around.items() if running in ("", t.running)]
        return self.around.get((t.running, t.target), near[0] if near else (self.limit, self.limit))


# ---------------------------------------------------------------------------------------
# a cut and its words
# ---------------------------------------------------------------------------------------


def roundest(lo: float, hi: float) -> float:
    """The number between two neighbouring values that somebody would write down."""
    from natex.sweep.findings import round_number_in

    return round_number_in(lo, hi)


def limit_between(below: float, above: float, upper: bool) -> tuple[str, float]:
    """(sign, limit) of a rule that holds for the upper (or the lower) side, when the last value of
    one side and the first of the other are known: 64 and 65 make ">= 65" and "<= 64"."""
    if above - below == 1 and below == round(below):  # nobody lies between 2 and 3 persons
        return (">=", above) if upper else ("<=", below)
    c = roundest(below, above)
    if upper:
        return (">", c) if c <= below else (">=", c)
    return ("<", c) if c >= above else ("<=", c)


def as_written(v: Variable) -> np.ndarray:
    """The values in the units of the table, without what a logarithm there and back has added:
    20,000 and not 20,000.000000000004."""
    x = raw(v)
    if v.transform != "log10":
        return x
    with np.errstate(divide="ignore", invalid="ignore"):
        size = 10.0 ** (11 - np.floor(v.values))
        return np.round(x * size) / size


def meets(x: np.ndarray, sign: str, limit: float) -> np.ndarray:
    """1 where a value lies on that side of the limit, 0 where not, NaN where it is missing."""
    side = {">=": x >= limit, ">": x > limit, "<=": x <= limit, "<": x < limit}[sign]
    return np.where(np.isfinite(x), side * 1.0, np.nan)


def condition(v: Variable, sign: str, limit: float) -> tuple[str, str]:
    """A limit as a sentence ("income is 20,000 or less") and as a group ("income up to 20,000")."""
    n = v.place(limit).removeprefix(f"{v.key} ") if v.kind == "time" else value_text(limit)
    if v.kind == "time":
        text = {">=": "or later", ">": "later than", "<=": "or earlier", "<": "earlier than"}[sign]
        among = {">=": "from {} on", ">": "after {}", "<=": "up to {}", "<": "before {}"}[sign]
    else:
        text = SIGNS[sign]
        among = {">=": "from {} on", ">": "above {}", "<=": "up to {}", "<": "below {}"}[sign]
    said = f"{n} {text}" if text.startswith("or") else f"{text} {n}"
    return f"{v.key} is {said}", f"{v.key} {among.format(n)}"


def cut(table: ColumnTable, key: str, sign: str, limit: float, tried: int = 0) -> Cut:
    """The rows on one side of a value of a column, as a group. ``limit`` is in the units of the
    table."""
    v = table[key]
    words, among = condition(v, sign, limit)
    new = Cut(cut_name(v, sign, limit), v.source, "binary", meets(as_written(v), sign, limit),
              "level", outcome=False, of=v.key, sign=sign, limit=limit, words=words, among=among)
    new = table._made(new)
    new.tried = max(new.tried, tried)
    return new


def halves(table: ColumnTable, t) -> tuple[Cut, Cut]:
    """The rows from the cutoff of ``t`` on, and those before it, as groups. They are cut at the
    number that names the cutoff in a headline."""
    from natex.sweep.designs import natural
    from natex.sweep.findings import _roundest

    r = table[t.running]
    if r.kind == "time":
        c = float(as_written(r)[r.values >= t.cutoff].min())
    else:
        c = natural(r, t.named) if np.isfinite(t.named) else _roundest(r, t)
    return cut(table, r.key, ">=", c), cut(table, r.key, "<", c)


def other_side(table: ColumnTable, g: Cut) -> str:
    """The rows that are not in a group: "income above 20,000"."""
    return condition(table[g.of], OTHER[g.sign], g.limit)[1]


def cut_name(v: Variable, sign: str, limit: float) -> str:
    """The name of a group, such as "income <= 20,000"."""
    return f"{v.key} {sign} {v.place(limit) if v.kind == 'time' else value_text(limit)}"


_CONDITION = re.compile(r"\s*(.+?)\s*(<=|>=|<|>|\u2264|\u2265)\s*([^<>=]+?)\s*")


def named_cut(table: ColumnTable, rel, name: str, df=None) -> Cut | str | None:
    """The group that somebody means with "income < 20000". None if that is no condition, and the
    name of the column if the table has no such column. The cells in ``df``, the table as it came,
    say what "sold < 05/10/2016" means."""
    found = _CONDITION.fullmatch(name)
    if found is None:
        column, _, value = name.partition(" = ")
        if value and column in table and table[column].kind != "binary":
            raise ValueError(f"{name!r} is no group: {column} holds numbers or dates; name one "
                             f"side of a value, such as {f'{column} <= {value}'!r}")
        return None
    column, sign = found[1], {"\u2264": "<=", "\u2265": ">="}.get(found[2], found[2])
    names = next((v.key for v in table.variables if v.source == column), None)
    if column not in table and column not in table.copies:
        if names is None:
            return column
        raise ValueError(f"{name!r} is no group: {column} holds names and no numbers; name one of "
                         f"them, such as {names!r}")
    value = found[3] if df is None or column not in df else spelled_out(
        found[3], df[column], decimal_comma(df))
    try:
        if column in table.copies:  # a limit in log income is one in income
            of, own, other = table.copies[column]
            v, ok = table[of], np.isfinite(own) & np.isfinite(other)
            order = np.argsort(own[ok], kind="stable")
            limit = float(np.interp(read_value(value), own[ok][order], other[ok][order]))
            limit = float(10.0**limit) if v.transform == "log10" else limit
        else:
            v = table[column]
            dated = v.transform == "date"
            limit = read_value(value, date=dated)
            limit = date_in(v.values, limit) if dated else float(limit)
    except ValueError as exc:
        raise ValueError(f"{name!r} is no group: {exc}") from None
    if v.kind == "binary":
        raise ValueError(f"{name!r} is no group: {column} has only two values; name one of them, "
                         f"such as {v.key!r}")
    new = cut(table, v.key, sign, limit)
    link(rel, new)
    return new


def link(rel, group: Cut) -> None:
    """What is another name for a column, or follows from it, says the same about its groups."""
    of, to = group.of, group.key
    rel.same |= {(to if a == of else a, to if b == of else b) for a, b in rel.same | rel.apart
                 if of in (a, b)}
    for (a, b), steps in list(rel.rules.items()):
        if of in (a, b):
            rel.rules.setdefault((to if a == of else a, to if b == of else b), steps)


# ---------------------------------------------------------------------------------------
# the first look
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Looks:
    """What the first look says about every group (rows) and outcome (columns)."""

    gain: np.ndarray  # BIC gain of the best curve with a jump; -inf without enough rows
    against: np.ndarray  # squared t-value of the difference between its jump and that of the others
    n: np.ndarray  # complete rows of the group


class FirstLook:
    """Curves with and without a jump along one x, fitted to the averages of many groups of rows and
    many outcomes at once.

    It is the statistic of :class:`natex.sweep.breaks.BreakScanner` with a shorter list of curves.
    All groups share the same bins, so sums per bin are all that is needed."""

    def __init__(self, x: np.ndarray, bins: int = 60, at: float | None = None) -> None:
        self.known = np.isfinite(x)
        self.bins: Bins = bin_series(x[self.known], bins, split=at)
        self.places = np.ones(self.bins.count.size, dtype=bool) if at is None else (
            np.arange(self.bins.count.size) == np.searchsorted(self.bins.start, at))
        b, w = self.bins, self.bins.count
        self.m = w.size
        width = max(float(b.center[-1] - b.center[0]), 1e-300)
        u = (b.center - b.center[0]) / width
        basis = np.c_[np.ones(self.m), spline_basis(u, w, 5)]
        self.models = [k for k in MODELS if k <= max(3, self.m // 6 + 1)]
        q = np.linalg.qr(basis[:, :self.models[-1]] * np.sqrt(w)[:, None])[0]
        self.q = q / np.sqrt(w)[:, None]

    def sums(self, code: np.ndarray, k: int, y: np.ndarray) -> np.ndarray:
        """(classes, bins, 3, outcomes): complete rows, their sum and their sum of squares.
        ``code`` is the class of every row (0 to k - 1, -1 unknown), ``y`` one column per
        outcome."""
        code, y = code[self.known], y[self.known]
        rows = np.flatnonzero(code >= 0)
        cell = code[rows] * self.m + self.bins.index[rows]
        seen = np.isfinite(y)
        full = np.where(seen, y, 0.0)
        cells = csr_matrix((np.ones(rows.size), (cell, rows)), (k * self.m, y.shape[0]))
        return np.asarray(cells @ np.hstack([seen, full, full**2])).reshape(k, self.m, 3, -1)

    def fit(self, groups: np.ndarray, twin: np.ndarray, *, inside: bool = True) -> Looks:
        """``groups`` are sums as :meth:`sums` gives them, one group after the other, and ``twin``
        says which group holds the others of each. ``inside``: rows are independent, so that the
        scatter inside the bins tells how uncertain the averages are."""
        g, m, _, outcomes = groups.shape
        n, s, ss = (groups[:, :, i].transpose(0, 2, 1).reshape(g * outcomes, m) for i in range(3))
        total = n.sum(axis=1)
        filled = n > 0
        size = filled.sum(axis=1).astype(float)
        between = (s**2 / np.maximum(n, 1)).sum(axis=1)
        scatter = np.maximum(ss.sum(axis=1) - between, 0.0)
        more = np.zeros(total.size)
        if inside:
            free = np.maximum(total - size, 0.0)
            weight = np.where(free >= 30, np.minimum(free, INSIDE), 0.0)
            more = weight * scatter / np.maximum(free, 1)
            size = size + weight
        # curves that are orthogonal among the rows of each group: every shorter list of columns is
        # a model of its own
        k = self.q.shape[1]
        square = (n @ (self.q[:, :, None] * self.q[:, None, :]).reshape(m, k * k)).reshape(-1, k, k)
        square += (1e-9 * np.maximum(total, 1) / self.bins.count.sum())[:, None, None] * np.eye(k)
        turn = np.linalg.inv(np.linalg.cholesky(square))
        own = np.einsum("bij,bj->bi", turn, s @ self.q)

        def tail(a: np.ndarray) -> np.ndarray:  # sums over the bins from each one on
            return np.cumsum(a[:, ::-1], axis=1)[:, ::-1]

        after, after_s = tail(n), tail(s)
        steps = turn @ tail(n[:, :, None] * self.q[None]).transpose(0, 2, 1)  # (groups, k, bins)
        left = between[:, None] - np.cumsum(own**2, axis=1)
        length = after[:, None] - np.cumsum(steps**2, axis=1)
        along = after_s[:, None] - np.cumsum(steps * own[:, :, None], axis=1)
        use = np.array(self.models) - 1
        left, length, along = (a[:, use] for a in (left, length, along))
        side = np.clip(0.03 * total, 10, 40)[:, None]
        before = total[:, None] - after
        there = np.cumsum(filled, axis=1)
        ok = self.places & (after >= side) & (before >= side) & (there - filled >= 4) & (
            there[:, -1:] - there + filled >= 4)
        good = ok[:, None] & (length > 1e-6 * after[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            win = np.where(good, along**2 / length, -np.inf)
            at = win.argmax(axis=2)
            best = np.take_along_axis(win, at[:, :, None], 2)[:, :, 0]
            floor = 1e-12 * np.maximum(between + more, 1e-300)[:, None]
            price = np.array(self.models) * np.log(size)[:, None]
            smooth = size[:, None] * np.log(np.maximum(left + more[:, None], floor)) + price
            broken = size[:, None] * np.log(np.maximum(left - best + more[:, None], floor)) + (
                price + np.log(size)[:, None])
            broken = np.where(np.isfinite(best), broken, np.inf)
            model = broken.argmin(axis=1)
            row = np.arange(total.size)
            gain = np.where(np.isfinite(best).any(axis=1),
                            smooth.min(axis=1) - broken[row, model], -np.inf)
            # what the others do at the same place, with the same curve
            other = (twin[:, None] * outcomes + np.arange(outcomes)).ravel()
            j = at[row, model]
            noise = np.maximum(left[row, model] - np.where(np.isfinite(best), best, 0.0)[row, model]
                               + more, 0.0) / np.maximum(size - np.array(self.models)[model] - 1, 1)
            jumps, spread = [], np.zeros(total.size)
            for who in (row, other):
                room = length[who, model, j]
                fine = room > 1e-6 * np.maximum(total[who], 1)
                jumps.append(np.where(fine, along[who, model, j] / room, np.nan))
                theirs = noise if who is row else np.maximum(
                    left[who, model] + more[who], 0.0) / np.maximum(size[who] - 1, 1)
                spread = spread + theirs / room
            against = np.nan_to_num((jumps[0] - jumps[1]) ** 2 / spread, nan=0.0, posinf=0.0)
        return Looks(*(a.reshape(g, outcomes) for a in (gain, against, total)))


# ---------------------------------------------------------------------------------------
# the question: does y jump along x in some group of rows?
# ---------------------------------------------------------------------------------------


def columns_to_cut(table: ColumnTable, rel) -> tuple[list[Variable], list[str]]:
    """The measured columns whose values make groups, and the names of those that are too many.

    One column for each piece of information, numbers with a few values included, and time where
    rows are not followed over time. In a panel the units have to stay in their group. Both sides
    of some value need rows enough for a group."""
    from natex.sweep.designs import AXIS, ROWS_NEEDED, _axes, _distinct

    least = ROWS_NEEDED["within"]
    if table.series is not None or table.n < 2 * least:
        return [], []
    kinds = ("numeric",) if table.panel is not None else ("numeric", "time")
    unit = None if table.panel is None else table.units[table.panel.unit]
    one_each = {v.key for v in _axes(table, rel)}
    assigned = {a.column for a in table.arms.values()}
    found = [v for v in table.of_kind(*kinds)
             if (v.key in one_each or 2 < _distinct(v) < AXIS) and not v.law
             and v.source not in assigned and (table.panel is None or table.still(v))
             and _ends(v.values, SHARES[1], least, unit)]
    return found[:MOST_CUTS], [v.key for v in found[MOST_CUTS:]]


def _ends(z: np.ndarray, shares: Sequence[float], least: int, unit: np.ndarray | None,
          ) -> list[tuple[float, float]]:
    """(last value below, first value above) of the cuts that leave ``least`` rows, and enough
    units of a panel, on both sides."""
    from natex.sweep.designs import UNITS_NEEDED

    values, count = np.unique(z[np.isfinite(z)], return_counts=True)
    below = np.cumsum(count)[:-1]
    total = int(count.sum())
    out: dict[int, tuple[float, float]] = {}
    for share in shares:
        fine = np.flatnonzero((below >= least) & (total - below >= least))
        if fine.size:
            i = int(fine[np.abs(below[fine] - share * total).argmin()])
            sides = (z <= values[i], z > values[i])
            if unit is None or min(np.unique(unit[q & (unit >= 0)]).size for q in sides
                                   ) >= UNITS_NEEDED:
                out[i] = float(values[i]), float(values[i + 1])
    return [out[i] for i in sorted(out)]


def corner_tests(table: ColumnTable, job, rng: np.random.Generator, replicas: int) -> list:
    """The clearest jump along x in any group that a cut of the columns ``job.groups`` makes, for
    every target. The p-value is the smallest one times the number of groups."""
    from natex.sweep.designs import (
        LOOK_BINS,
        LOOKS,
        ROWS_NEEDED,
        _break_tests,
        _record,
        _scan,
        _series,
    )

    (short, enough), (long, _) = LOOKS
    r, least = table[job.running], ROWS_NEEDED["within"]
    ys = [table.along(r.key, k) for k in job.targets]
    unit = table.dependent(r.key, job.targets[0])
    known = np.isfinite(r.values) & (True if unit is None else unit >= 0)
    x = np.where(known, r.values, np.nan)
    values = np.column_stack([(v.values - np.nanmean(v.values)) / max(np.nanstd(v.values), 1e-300)
                              for v in ys])
    look = FirstLook(x, LOOK_BINS, job.at)
    shares = SHARES[int(np.clip(MOST_CUTS // max(len(job.groups), 1), 1, 5))]
    groups, twin, names, allowed = [], [], [], []
    for z in (table[k] for k in job.groups):
        ends = _ends(np.where(known, z.values, np.nan), shares, least, unit)
        if not ends:
            continue
        code = np.where(np.isfinite(z.values), np.searchsorted(
            [above for _, above in ends], z.values, side="right"), -1)
        parts = look.sums(code, len(ends) + 1, values)
        lower = np.cumsum(parts, axis=0)[:-1]
        start = sum(g.shape[0] for g in groups)
        groups += [lower, parts.sum(axis=0) - lower]
        twin += [start + (i + len(ends)) % (2 * len(ends)) for i in range(2 * len(ends))]
        written = as_written(z)
        for upper in (False, True):
            for below, above in ends:
                a, b = (float(written[np.flatnonzero(z.values == q)[0]]) for q in (below, above))
                names.append((z, *limit_between(a, b, upper)))
        allowed += [[z.source != v.source and (z.key, v.key) not in job.barred for v in ys]] * (
            2 * len(ends))
    found = None
    if groups:
        found = look.fit(np.concatenate(groups), np.array(twin), inside=unit is None)
    out = []
    for i, v in enumerate(ys):
        ask = np.zeros(0, dtype=int) if found is None else np.flatnonzero(
            np.array(allowed)[:, i] & (found.n[:, i] >= least) & np.isfinite(found.gain[:, i]))
        n = int((known & np.isfinite(v.values)).sum())
        if not ask.size:
            out.append(_record(job, v.key, untestable("jump", "no other measured column has "
                                                      f"{least} rows on both sides of a value", n)))
            continue
        gain, tried = found.gain[ask, i], ask.size
        ask = ask[np.argsort(-gain, kind="stable")]
        best = replace(
            untestable("jump", None, n), gain=float(gain.max()), p_value=1.0, p_sharp=1.0
        )
        group, clear, seen = ask[0], 1, []
        # the gain of the best of many places, or of one, that has a p-value of 0.2 / tried
        need = (2 * np.log(4 * tried / 0.05) if job.at is None else
                chi2.isf(min(0.2 / tried, 0.5), 1)) - np.log(150)
        full = [g for g in ask if found.gain[g, i] >= need and found.against[g, i] >= APART]
        for g in full[:FULL]:
            z, sign, limit = names[g]
            rows = replace(table, combined=[])
            some = replace(job, design="within", targets=(v.key,), groups=(),
                           group=cut(rows, z.key, sign, limit).key)
            (_, _, y, ready), = _series(rows, some, LOOK_BINS)
            t = _scan(y, ready, rng, min(short, replicas), ("jump",))["jump"]
            if not np.isfinite(t.p_value):
                continue  # too few rows with the rarer value
            seen.append((t, g, rows, some))
            if t.p_value > enough:
                break  # what the clearest group does not show, the others do not show either
        if seen:  # the clearest one is searched closely, and pays for all of them
            best, group, rows, some = min(seen, key=lambda s: s[0].p_value)
            clear = max(1, sum(tried * s[0].p_value <= 0.05 for s in seen))
            if best.p_value <= enough:
                best = _break_tests(rows, some, rng, min(long, replicas),
                                    {v.key: ["jump"]})[v.key]["jump"]
        z, sign, limit = names[group]
        p = min(1.0, tried * best.p_value)
        t = _record(replace(job, group=cut_name(z, sign, limit)), v.key, replace(
            best, p_value=p, p_sharp=min(1.0, max(p, clear * best.p_sharp))))
        out.append(replace(t, moved=(z.key, sign, repr(limit), str(tried))))
    return out


# ---------------------------------------------------------------------------------------
# after a find: where is the limit, and whose break is it?
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Limit:
    """Where a jump along x stops, on the scale of the other column."""

    gap: tuple[float, float]  # the neighbouring values between which it fits best
    around: tuple[float, float]  # (last value that may still, first that may already lie beyond)


def limit_of(x: np.ndarray, y: np.ndarray, z: np.ndarray, c: float, width: float, *,
             upper: bool, way: float, unit: np.ndarray | None = None) -> Limit | None:
    """The value of ``z`` that parts the rows whose y jumps at x = ``c`` (by an amount of the sign
    ``way``) from those whose y does not. ``upper``: those above it jump.

    Among the rows near the cutoff, y is a line in x on each side, a smooth curve in z and a jump
    for everybody; the effect comes on top. Only one of the four corners has it: those of the group
    who are past the cutoff, or those who are not yet there and lose it then. Both are tried. The
    limits that fit about as well as the best one are the range in which it may lie (Hansen
    2000)."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.abs(x - c) < width)
    order = np.flatnonzero(ok)[np.argsort(z[ok], kind="stable")]
    if order.size < 40:
        return None
    u, w, v = (x[order] - c) / width, z[order], y[order] - y[order].mean()
    after = (u >= 0) * 1.0
    place = np.searchsorted(w, w, side="left") / w.size
    base = np.column_stack([np.ones(w.size), u, after, after * u, u * place,
                            spline_basis(place, np.ones(w.size), 6)])
    q, tri = np.linalg.qr(base)
    q = q[:, np.abs(np.diag(tri)) > 1e-9 * np.abs(tri[0, 0])]
    left = v - q @ (q.T @ v)
    least = max(10, 0.02 * w.size)
    n = np.arange(1, w.size + 1)
    ends = np.r_[w[1:] > w[:-1], False] & (n >= least) & (w.size - n >= least)
    fits = []
    for side, turn in ((after, 1), (1 - after, -1)):
        steps = np.cumsum(side[:, None] * q, axis=0)
        room = np.cumsum(side) - (steps**2).sum(axis=1)
        along, there = np.cumsum(side * left), np.cumsum(side)
        fine = ends & (room > 1e-6 * n) & (there >= least / 2) & (
            there[-1] - there >= least / 2) & (
            np.sign(along) == turn * (-way if upper else way))
        gain = np.where(fine, along**2 / np.where(fine, room, 1.0), -np.inf)
        best = int(gain.argmax())
        size = along[best] / room[best] if fine.any() else np.nan
        fits.append((gain, best, left - size * ((n - 1 <= best) * side - q @ steps[best])))
    gain, best, rest = max(fits, key=lambda f: f[0][f[1]])
    if not np.isfinite(gain[best]):
        return None
    noise = float(rest @ rest) / max(w.size - q.shape[1] - 1, 1)
    if unit is not None:  # rows of one unit are not independent
        who = np.unique(unit[order], return_inverse=True)[1]
        noise = max(noise, float((np.bincount(who, rest) ** 2).sum()) / w.size)
    near = np.flatnonzero((gain[best] - np.maximum(fits[0][0], fits[1][0])) / max(noise, 1e-300)
                          <= LR_CRIT_95)
    return Limit((float(w[best]), float(w[best + 1])),
                 (float(w[near[0]]), float(w[near[-1] + 1])))


def _sign(table: ColumnTable, t, width: float) -> float:
    """Which way y jumps at the cutoff in the group of ``t``."""
    from natex.sweep.local import local_fit

    y = np.where(table[t.group].values == 1, table.along(t.running, t.target).values, np.nan)
    return float(np.sign(local_fit(table[t.running].values, y, t.cutoff, t.kind,
                                   bandwidth=width).estimate))


def _jump_back(table: ColumnTable, t, way: float, rng):
    """Where the jump stops, y jumps along the column that was cut as well: among those from the
    cutoff on, or among those before it. The clearest such jump of the right sign; with a p-value
    of 1 if there is none, and None if the column has too few values to ask."""
    from natex.sweep.designs import AXIS, Job, _distinct, run_job

    g = table[t.group]
    z = table[g.of]
    if z.kind == "time" or _distinct(z) < AXIS:
        return None
    lower, asked = g.sign in ("<=", "<"), []
    for half, side in zip(halves(table, t), (1, -1)):
        back = next(q for q in run_job(table, Job("within", z.key, (t.target,), half.key),
                                       rng.spawn(1)[0], replicas=199) if q.kind == "jump")
        there = 2 * back.p_value <= 0.05 and _sign(table, back, _reach(table, back)) == (
            way * side * (-1 if lower else 1))
        asked.append(replace(back, p_value=2 * back.p_value, p_sharp=min(1.0, 2 * back.p_sharp))
                     if there else replace(back, p_value=1.0, p_sharp=1.0))
    return min(asked, key=lambda q: q.p_value)


def _reach(table: ColumnTable, t) -> float:
    from natex.sweep.runner import _width

    return _width(table, t)


def _limited(table: ColumnTable, t, rng) -> tuple[Cut | None, object]:
    """The group of ``t`` once more, cut where the jump stops: at the place that fits best near the
    cutoff, or at the jump back along the other column, whichever is known more exactly. If the two
    contradict each other the limit may lie anywhere from one to the other. Also the jump back."""
    g, width = table[t.group], _reach(table, t)
    z, way = table[g.of], _sign(table, t, width)
    known = z.values[np.isfinite(z.values)]
    found = limit_of(table[t.running].values, table.along(t.running, t.target).values, z.values,
                     t.cutoff, width, upper=g.sign in (">=", ">"), way=way,
                     unit=table.dependent(t.running, t.target))
    back = _jump_back(table, t, way, rng)
    places = [] if found is None else [found]
    if back is not None and back.p_value <= 0.05:
        if found is None or back.cutoff_ci[0] <= found.around[1] and (
                found.around[0] <= back.cutoff_ci[1]):
            places.append(Limit(back.gap, back.cutoff_ci))
        else:
            places = [Limit(found.gap, (min(found.around[0], back.cutoff_ci[0]),
                                        max(found.around[1], back.cutoff_ci[1])))]
            back = replace(back, p_value=1.0, p_sharp=1.0)
    if not places:
        return None, back
    best = min(places, key=lambda q: ((known > q.around[0]) & (known < q.around[1])).sum())
    return _side(table, t, z, best, g.sign in (">=", ">"), g.tried), back


def _side(table: ColumnTable, t, z: Variable, place: Limit, upper: bool, tried: int) -> Cut:
    """The rows on one side of the limit that a search has found for the break ``t``: at the
    roundest number that is about as good as the best one, and close to it."""
    known = z.values[np.isfinite(z.values)]
    near = 0.03 * float(np.subtract(*np.quantile(known, [0.99, 0.01])))
    ends = (max(place.around[0], place.gap[0] - near), min(place.around[1], place.gap[1] + near),
            *place.around)
    written = as_written(z)
    lo, hi, first, last = (float(written[np.flatnonzero(z.values == np.min(
        known[known >= q]))[0]]) for q in ends)
    sign, limit = limit_between(lo, hi, upper)
    if sign in ("<", ">") and lo < limit < hi:
        sign += "="
    new = cut(table, z.key, sign, limit, tried)
    new.around[t.running, t.target] = first, last
    return new


def made_groups(table: ColumnTable, tests: Sequence) -> list:
    """Tests of the design ``corner`` as tests of one group each, which the table now knows."""
    out = []
    for t in tests:
        if t.design == "corner":
            z, sign, limit, tried = t.moved
            group = cut(table, z, sign, float(limit), tried=int(tried)).key
            t = replace(t, design="within", group=group, moved=())
        out.append(t)
    return out


def cut_by_search(table: ColumnTable, group: str | None) -> bool:
    """Are these the rows on one side of a value that the search has chosen, out of many?"""
    return group is not None and isinstance(g := table[group], Cut) and g.tried > 0


def corner_events(table: ColumnTable, tests: Sequence, events: Sequence, rng) -> tuple[list, int]:
    """The breaks that were found among the rows on one side of a cut, as events of their own, and
    how many breaks are left out.

    A break belongs to these rows only if the others clearly do not break: with a smaller jump, or
    too few rows to tell, it may be one of all rows. It is told once: not next to a rule that says
    the same, and not again along the other column."""
    from natex.sweep.runner import Event, _ask_at, _found_by, _near

    out: list = []
    todo = sorted(made_groups(table, tests), key=lambda t: t.p_value)

    def told(t) -> bool:
        g = table[t.group]
        for e in [*(e for e in events if e.rule), *out]:
            o = None if e.lead.group is None else table[e.lead.group]
            if not isinstance(o, Cut):
                continue
            moved, pair = {*e.rule, *(m.target for m in e.members)}, {o.of, e.lead.running}
            if t.running in moved and {g.of, t.target} == pair:
                return True  # the same picture with y as the axis
            r = table[t.running]
            here = t.running in pair and (_close(r, t.cutoff_ci, e.lead.cutoff_ci) if (
                t.running == e.lead.running) else _in_range(r, t, o, e.lead))
            if here and (g.of in moved or t.target in moved and g.of in pair):
                return True  # cut by what jumps there, or the same corner along the other column
        return False

    for t in todo:
        if told(t) or not table[t.group].tried * _ask_at(
                table, t, rng.spawn(1)[0], design="did").p_value <= 0.05 or _moves_itself(
                table, t, rng.spawn(1)[0]):
            continue
        at = None if t.label is None else t.cutoff
        home = next((e for e in out if _at_corner(table, t, e)), None)
        if home is not None:  # another column jumps at the same corner
            m = home.lead
            again = _ask_at(table, replace(m, target=t.target, label=t.label), rng.spawn(1)[0],
                            at=None if at is None else m.cutoff)
            new = _found_by(t, again, p_sharp=max(t.p_value, again.p_sharp))
            if again.p_value <= 0.05 and _near(again, m) and _alone(table, new, rng.spawn(1)[0]):
                home.members.append(_as_abrupt(table, new, rng.spawn(1)[0]))
                continue
        limited, back = _limited(table, t, rng.spawn(1)[0])
        for group in (limited, table[t.group]):
            if group is not None:
                again = _ask_at(table, t, rng.spawn(1)[0], group=group.key, at=at)
                if again.p_value <= 0.05 and _near(again, t):
                    break
        else:
            continue
        new = _found_by(t, again, p_sharp=max(t.p_value, again.p_sharp))
        if _alone(table, new, rng.spawn(1)[0]):
            new = new if back is None else _by_both_edges(table, new, back, rng.spawn(1)[0])
            out.append(Event(new, [new], given=t.label or ""))
    return out, len(todo) - sum(len(e.members) for e in out)


def _at_corner(table: ColumnTable, t, e) -> bool:
    """Is a break at the corner of the event ``e``, along either of its columns?"""
    from natex.sweep.runner import _near

    g, o, r = table[t.group], table[e.lead.group], table[t.running]
    if t.running == e.lead.running:
        return g.of == o.of and _near(e.lead, t)
    return (g.of, t.running) == (e.lead.running, o.of) and _in_range(r, t, o, e.lead)


def _moves_itself(table: ColumnTable, t, rng) -> bool:
    """Does the column that was cut jump at the place itself? Then other rows are above its limit
    than before, and the group is not the same on both sides."""
    from natex.sweep.runner import _ask_at

    return _ask_at(table, t, rng, design="rd", group=None, targets=(table[t.group].of,)
                   ).p_value <= ITSELF


def _alone(table: ColumnTable, t, rng) -> bool:
    """Do the others clearly stand still where the group of ``t`` jumps?"""
    from natex.sweep.edges import nothing_like_it
    from natex.sweep.findings import only_there

    check, rest = only_there(table, t, rng.spawn(1)[0])
    return bool(check.passed and nothing_like_it(rest, _size(table, t, rng.spawn(1)[0])))


def both_smooth(one: float, two: float) -> float:
    """The chance that steep but smooth curves look like both edges of a corner, when it is ``one``
    and ``two`` for each of them alone (Fisher 1932). Few rows are near both. An edge that a search
    does not find counts as one that a curve describes: 1."""
    return float(chi2.sf(-2 * sum(np.log(max(p, 1e-300)) for p in (one, two)), 4))


def _by_both_edges(table: ColumnTable, t, back, rng):
    """A corner has two edges: y jumps along x below the limit of z, and jumps back along z beyond
    the cutoff of x. A steep curve may look like one of them, so ``p_sharp`` becomes that of both.
    The more abrupt one is told, unless somebody has named its place."""
    table[t.group].back[t.running, t.target] = back
    if t.label is not None:
        return t
    p = both_smooth(t.p_sharp, back.p_sharp)
    if back.p_sharp < t.p_sharp:
        t, first = _from_the_other_side(table, t, back), t
        if _moves_itself(table, t, rng.spawn(1)[0]) or not _alone(table, t, rng.spawn(1)[0]):
            # others drop there as well: that is no edge of this corner
            table[first.group].back[first.running, first.target] = replace(
                back, p_value=1.0, p_sharp=1.0)
            return replace(first, p_sharp=max(first.p_value, both_smooth(first.p_sharp, 1.0)))
    return replace(t, p_sharp=max(t.p_value, p))


def _as_abrupt(table: ColumnTable, t, rng):
    """Another column that jumps at a corner which is told already, judged by both edges as well."""
    g = table[t.group]
    back = _jump_back(table, t, _sign(table, t, _reach(table, t)), rng)
    if back is None or t.label is not None:
        return t
    if not _in_range(table[g.of], back, g, t):  # that is another place
        back = replace(back, p_value=1.0, p_sharp=1.0)
    g.back[t.running, t.target] = back
    return replace(t, p_sharp=max(t.p_value, both_smooth(t.p_sharp, back.p_sharp)))


def _from_the_other_side(table: ColumnTable, t, back):
    """The same corner along the column that was cut: among the rows beyond the cutoff of ``t``, y
    jumps where its group ends."""
    from natex.sweep.runner import _found_by

    side = _side(table, back, table[t.running], Limit(t.gap, t.cutoff_ci),
                 table[back.group].sign in (">=", ">"), table[t.group].tried)
    side.back[back.running, back.target] = t
    return replace(_found_by(t, back), group=side.key)


def _size(table: ColumnTable, t, rng):
    """How much y jumps in the group of ``t``."""
    from natex.sweep.local import measure

    y = np.where(table[t.group].values == 1, table[t.target].values, np.nan)
    return measure(table[t.running].values, y, t.cutoff, t.kind, rng,
                   unit=table.dependent(t.running, t.target))


def _in_range(r: Variable, t, o: Cut, m) -> bool:
    """Does a break along the column that ``o`` was cut from lie where the limit of ``o`` may be, as
    far as the break ``m`` among its rows tells?"""
    lo, hi = o.range_of(m)
    if r.transform == "log10":
        lo, hi = np.log10(max(lo, 1e-300)), np.log10(max(hi, 1e-300))
    return _close(r, t.cutoff_ci, (lo, hi))


def _close(r: Variable, one: tuple[float, float], other: tuple[float, float]) -> bool:
    """Do two ranges meet, or do so few rows lie between them that they mean the same place? A
    group that is not quite the right one puts its break a little to the side."""
    lo, hi = min(one[1], other[1]), max(one[0], other[0])
    known = r.values[np.isfinite(r.values)]
    return lo >= hi or ((known > lo) & (known < hi)).sum() <= 0.05 * known.size


def without_other_axis(table: ColumnTable, events: list, rng) -> tuple[list, int]:
    """Drop what all rows show along the column that a corner is cut from. When y jumps at age 65
    for low incomes only, it jumps at 65 for all rows together too, and by less. That is no news if
    the rows on one side of the other limit do not show it. Also returns how many were dropped."""
    from natex.sweep.runner import _ask_at

    gone = 0
    for o in [
        e for e in events if e.lead.group is not None and isinstance(table[e.lead.group], Cut)
    ]:
        g, after = table[o.lead.group], table[o.lead.running].values >= o.lead.cutoff
        moved = {m.target for m in o.members}
        for e in events:
            if e is o or e.lead.running != g.of or e.lead.label is not None or (
                    e.lead.design not in ("rd", "within", "its")):
                continue
            for m in [m for m in e.members if m.target in moved and _in_range(
                    table[g.of], m, g, o.lead)]:
                if any(not _ask_at(table.blank(m.target, rows), m, rng.spawn(1)[0], 99).p_value
                       <= 0.05 for rows in (after, ~after)):
                    e.members = [q for q in e.members if q is not m]
                    gone += 1
            if e.members and e.lead not in e.members:
                e.lead = min(e.members, key=lambda m: m.p_value)
        events = [e for e in events if e.members]
    return events, gone
