"""From the cutoffs that a search has found to places at which DEE can measure.

The paper pools the places of every discontinuity of a treatment, whatever its running variable:
a cutoff in the score shows the effect at one score only, and a cutoff in the age, which crosses
all scores, shows it at the others. Here the search finds whole cutoffs (``natex.rdd``).
:func:`pool` decides which of them can be used together, which rows count and in what columns
rows should be alike, and :meth:`Pool.places` divides the rows along every cutoff into places.
``natex survey`` and ``natex debias`` share them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.levels import in_other_words
from natex.data.spec import Dataset, DatasetSpec
from natex.dee.debias import DEEResult
from natex.dee.observational import comparable_rows
from natex.dee.vknn import (
    Cutoff,
    QuasiExperiment,
    VKNNResult,
    nearest_cutoff,
    places_along,
    strong_experiments,
)
from natex.estimate.local2sls import local_2sls
from natex.rdd.evidence import Design, place
from natex.rdd.roles import (
    determined,
    evenly_spaced,
    groupings,
    not_measured,
    numbers_rows,
    steady,
    units,
)
from natex.sweep.breaks import refine_jump
from natex.sweep.columns import ColumnTable
from natex.sweep.local import pick_bandwidth
from natex.validate.density import RowJump
from natex.validate.placebo import hc1_ols, perfect_split
from natex.words import format_number

USABLE = ("credible", "design")  # what the search calls a cutoff without an objection
CERTAIN = 0.001  # p-value, corrected for the whole search, up to which a cutoff is hardly chance
MOST_ROWS = 20_000  # the places use the 3,200 rows nearest to a cutoff
MOST_GAPS = 0.1  # share of the rows that a further cutoff may cost
MOST_ALIKE = 0.9  # correlation of two axes; from 0.97 on, the effects at both went wrong by 0.4
ALONE = 0.995  # a line with so much of its direction in one column tilts by less than a tenth
ONCE_MORE = 0.1  # share of the rows between two cutoffs, below which a line is no second one
FEWEST_GROUPS = 3  # places along a cutoff
BESIDE = 30  # rows on each side of a cutoff that show whether a column changes with the rule
STRAIGHT = 0.7  # part of the widest window without a visible bend that the places use
MIN_PLACES = 3  # fewer cannot tell how the error of the plain comparison varies
MIN_COMPARABLE = 1 / 3  # share of the rows with a counterpart, below which nothing is compared
NEEDED = f"at least {MIN_PLACES} are needed to tell how the error of the plain comparison varies"


@dataclass(frozen=True, eq=False)
class _Axis:
    """What crosses a cutoff, or tells its places apart: a column, or the distance from a line
    in several columns."""

    name: str
    values: np.ndarray  # of every row of the table
    show: Callable[[float], str] | None = None  # a value of a column in its units

    def near(self, value: float) -> str:
        if self.show is not None:
            return f"{self.name} near {self.show(value)}"
        return f"{abs(value):.1f} SD {'above' if value > 0 else 'below'} {self.name}"


@dataclass(frozen=True)
class Pool:
    """The cutoffs of one treatment that are used together, and the rows that measure at them."""

    data: Dataset  # one row per person; its forcing columns are those of the two surfaces
    axes: list[str]  # what these columns are called in the table
    designs: list[Design]  # the best first
    cutoffs: list[Cutoff]  # the same ones, in the forcing columns of ``data``
    owner: np.ndarray  # the cutoff at which every row measures, -1 for none
    along: list[_Axis | None]  # what tells the places of every cutoff apart
    alike: list[str]  # columns in which treated and untreated rows are compared
    moved: list[str]  # columns that jump at a cutoff as well, so not among these
    unfit: list[str]  # those of them along which the only axis would have been divided
    recorded: list[str]  # all columns but outcomes, ids, the treatment in any wording, and what
    # follows from where a row lies, like the logarithm of a score
    by_rule: dict[str, str]  # columns that only tell the side of a row -> the cutoff
    not_used: dict[str, str]  # further cutoffs, and why they are left out
    drawn: list[str]  # why not all rows are used, in sentences
    lost: float  # share of the rows with a gap in one of the forcing columns after the first

    @property
    def running(self) -> list[str]:
        return list(dict.fromkeys(name for d in self.designs for name in d.running))

    @property
    def n_axes(self) -> int:
        """How many forcing columns of ``data``, the first ones, cross a cutoff. A column that
        only tells the places of a single axis apart comes after them."""
        return len({c.across for c in self.cutoffs})

    @property
    def where(self) -> str:
        """The cutoffs in words, to follow "along"."""
        if len(self.designs) == 1:
            return self.designs[0].where
        if self.n_axes == 1:
            return f"the {len(self.designs)} cutoffs of {self.designs[0].running[0]}"
        return f"the cutoffs {listed([_short(d) for d in self.designs])}"

    @property
    def also(self) -> list[tuple[str, list[str]]]:
        """Every cutoff and the other columns, outcomes aside, that jump along it."""
        return [(_short(d), [c for c in self.recorded if c in changes(d)]) for d in self.designs]

    def said_by_rule(self, outcome: str) -> str | None:
        """A column like "eligible" is the rule itself, or a second thing that comes with it. No
        table tells which, so the reader has to."""
        if not self.by_rule:
            return None
        names, places = listed(list(self.by_rule)), set(self.by_rule.values())
        one, where = len(self.by_rule) == 1, places.pop() if len(places) == 1 else "a cutoff"
        return (f"{names} only tell{'s' * one} on which side of {where} a row lies, so nothing can "
                f"be compared in {'it' if one else 'them'}. If {'it' if one else 'one of them'} is "
                "more than the rule, such as another benefit from the same point on, that may be "
                f"what moves {outcome}.")

    def in_units(self, Z: np.ndarray) -> np.ndarray:
        """Places in the forcing columns in the units of the table: amounts that were searched by
        their logarithm as amounts."""
        out = np.array(Z, dtype=float)
        for c, d in zip(self.cutoffs, self.designs, strict=True):
            if len(d.running) == 1 and d.boundary.running[0].transform == "log10":
                out[:, c.across] = 10.0 ** Z[:, c.across]
        return out

    def assumes(self, res: DEEResult) -> str | None:
        """What an average over all rows takes for granted when all places lie along one cutoff:
        the error measured there is subtracted, and the effect measured there holds, everywhere."""
        along = {e.cutoff for e, used in zip(res.vknn.experiments, res.used, strict=True) if used}
        if len(along) != 1:
            return None
        d = self.designs[along.pop()]
        what = d.running[0] if len(d.running) == 1 else "the distance from it"
        return (f"All places lie at {_short(d)}: if the effect or the error of the plain "
                f"comparison depends on {what}, the average is off and its interval too narrow. "
                "Only another cutoff could show that.")

    def comparable(self, rng: np.random.Generator) -> tuple[float, str | None]:
        """The share of the rows that have a counterpart with the other treatment, and why
        these are too few, if they are."""
        share, why = float("nan"), None
        for names, values in ((self.running, self.data.Z[:, :self.n_axes]),
                              (self.alike, self.data.X)):
            if why is None:
                share = float(comparable_rows(values, self.data.T, rng).mean())
                why = settled(share, names, self.data.spec.treatment)
        return share, why

    def shortage(self, places: VKNNResult, outcome: str) -> str | None:
        """Why :meth:`places` found too few for this outcome, or for any when they are named
        after the treatment. None when they suffice."""
        n, treatment, where = places.n_places, self.data.spec.treatment, self.where
        if n >= MIN_PLACES:
            return None
        if outcome != treatment:
            return (f"too few rows with {outcome} lie so close to {where} that it follows "
                    f"straight lines, for {MIN_PLACES} places to be clear")
        if any(self.along):
            return (f"divided into places along {where}, the jump in {treatment} is clear at only "
                    f"{n} of them; {NEEDED}")
        why = (f", since {listed(self.unfit)} jump{'s' * (len(self.unfit) == 1)} there, too"
               if self.unfit else "")
        return (f"the jump in {treatment} is clear at {n} place{'s' * (n != 1)} ({where}), and no "
                f"second running variable is left along which to divide it{why}; {NEEDED}")

    def places(self, outcome: str) -> VKNNResult:
        """The places along every cutoff at which the treatment clearly jumps, among the rows
        with an outcome. ``QuasiExperiment.cutoff`` tells along which one it lies. Named after
        the treatment, no outcome is read; else the rows of a place reach only as far as the
        outcome follows straight lines."""
        data, found = self.data.with_outcome(outcome), []
        for i, c in enumerate(self.cutoffs):
            mine, x = self.owner == i, data.Z[:, c.across]
            if outcome != data.spec.treatment:
                mine = mine & (np.abs(x - c.at) < STRAIGHT * pick_bandwidth(
                    x[mine], data.y[mine], c.at, "jump"))
            mine = mine & np.isfinite(data.y)
            found += [replace(p, cutoff=i) for p in places_along(data, c, np.flatnonzero(mine))]
        return strong_experiments(data, VKNNResult(
            found, np.arange(len(found)), np.empty(0, int), k_prime=0, t_side=0))

    def label(self, place: QuasiExperiment) -> str:
        """What sets a place apart from the others: its cutoff, if there are several, and the
        middle of its rows along the column that divides them."""
        beside, at = self.along[place.cutoff], _short(self.designs[place.cutoff])
        if beside is None:
            return at
        middle = beside.near(beside.values[place.members].mean())
        return f"{at}, {middle}" if len(self.designs) > 1 else middle

    def by_cutoff(self, res: DEEResult) -> list[dict]:
        """The effect at every cutoff, from all rows of its places at once, and by how much the
        plain comparison is wrong just below and just above it; NaN where nobody, or everybody,
        is treated, since there is none."""
        data, out = self.data.with_outcome(res.outcome), []
        for i, d in enumerate(self.designs):
            mine = [k for k, e in enumerate(res.vknn.experiments) if e.cutoff == i and res.used[k]]
            if not mine:
                continue
            places = [res.vknn.experiments[k] for k in mine]
            rows = np.concatenate([e.members for e in places])
            up = np.concatenate([e.group1 for e in places])
            whole = local_2sls(data, replace(places[0], members=rows, group1=up))
            wrong, half = (float(np.mean(v[mine])) for v in (res.bias_obs, res.obs_jump / 2))
            below, above = (error if _mixed(data.T[rows[side]]) else float("nan")
                            for side, error in ((~up, wrong - half), (up, wrong + half)))
            out.append({"cutoff": _short(d), "places": len(mine), "effect": whole.tau,
                        "se": whole.se, "interval": list(whole.ci),
                        "plain_error_just_below": below, "plain_error_just_above": above,
                        "p_same_error": same_error(data, places, self.cutoffs[i])})
        return out


def by_place(res: DEEResult, labels: list[str]) -> list[dict]:
    """The effect at every place that counts, beside what the plain comparison says there.
    ``labels`` has one entry per such place."""
    return [{"place": label, "rows": res.effects[k].n_used, "effect": res.effects[k].tau,
             "se": res.effects[k].se, "interval": list(res.effects[k].ci),
             "plain": float(res.obs_at_centers[k])}
            for label, k in zip(labels, np.flatnonzero(res.used), strict=True)]


def agreement(effects: list[dict]) -> float:
    """How often effects lie at least this far apart by chance when there is a single one
    (Cochran's Q). Two cutoffs that agree say more than one; if they do not, the effect depends
    on where a row lies, or something else changes at one of them. NaN for a single effect."""
    tau, se = (np.array([e[k] for e in effects], dtype=float) for k in ("effect", "se"))
    known = np.isfinite(tau) & np.isfinite(se) & (se > 0)
    if known.sum() < 2:
        return float("nan")
    tau, w = tau[known], 1 / se[known] ** 2
    q = np.sum(w * (tau - np.average(tau, weights=w)) ** 2)
    return float(stats.chi2.sf(q, tau.size - 1))


def _mixed(t: np.ndarray) -> bool:
    """Are there treated and untreated rows to compare? With fewer, ``comparable_rows`` counts
    the rows as having no counterpart."""
    return 0.02 <= t.mean() <= 0.98


def same_error(data: Dataset, places: list[QuasiExperiment], cutoff: Cutoff) -> float:
    """How often the plain comparison changes at least this much from one side of a cutoff to the
    other by chance, when it is equally wrong on both. The effect itself does not jump there, so
    a clear change of the difference between treated and untreated rows is one of the error. NaN
    when one side has no such difference."""
    rows = np.concatenate([e.members for e in places])
    up = np.concatenate([e.group1 for e in places])
    place = np.repeat(np.eye(len(places)), [e.members.size for e in places], axis=0)
    t, away = data.T[rows], data.Z[rows, cutoff.across] - cutoff.at
    X = np.c_[t * up, t, up, away, away * up, place]
    change, se = (v[0] for v in hc1_ols(X, data.y[rows]))
    if not (_mixed(t[up]) and _mixed(t[~up]) and se > 0):
        return float("nan")
    return float(2 * stats.t.sf(abs(change) / se, rows.size - X.shape[1]))


def settled(share: float, names: list[str], treatment: str) -> str | None:
    """Why nothing can be compared when only this share of the rows has a counterpart that is
    alike in these columns, but got the other treatment. None when it suffices."""
    if share >= MIN_COMPARABLE:
        return None
    return (f"{listed(names)} settle{'s' * (len(names) == 1)} who gets {treatment} for "
            f"{1 - share:.0%} of the rows, so there are hardly any rows alike with and without it "
            "to compare")


def _short(d: Design) -> str:
    """The cutoff without the spot at which a line in several columns was found."""
    return d.where.split(", near ")[0]


def listed(names: list[str], most: int = 3) -> str:
    """A, B and C, or A, B, C and 4 more."""
    if len(names) > most + 1:
        names = [*names[:most], f"{len(names) - most} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def pool(
    frame: pd.DataFrame, designs: list[Design], *, others: Iterable[str], outcomes: list[str],
    ignored: Iterable[str] = (), unit: str | None = None, rng: np.random.Generator,
) -> Pool:
    """Every clear cutoff of the best design's treatment, the best first, with its rows.

    ``others`` are running variables that the treatment leaves alone. With a single axis the
    places are told apart by the one of them that says most about who is treated; cutoffs in
    different columns are told apart by each other's columns. ``ignored`` columns and the
    ``outcomes`` are never compared.
    """
    treatment = designs[0].treatment
    t = numbers(frame, treatment)
    usable = [d for d in designs if d.treatment == treatment and d.status in USABLE]
    usable, repeats = _by_column(usable or designs[:1], t)
    usable, doubtful = _certain(usable)
    cuts, not_used = _together(usable, t)
    not_used |= doubtful | repeats
    blind = frame.drop(columns=outcomes)
    if len({_key(d) for d in cuts}) > 1:
        cuts, coarse = _at_one_level(cuts, blind, unit, t, rng)
        not_used |= coarse
    axes = {_key(d): _axis(d) for d in cuts}
    first = axes[_key(cuts[0])]

    # what follows from the place of a row cannot tell whether the two sides are alike
    running = [v for d in cuts for v in d.running]
    recorded = [c for c in dict.fromkeys((*running, *others, *frame.columns))
                if c not in {treatment, unit, *outcomes, *ignored}
                and (c in running or not _names_rows(frame[c]))
                and in_other_words(frame[c], frame[treatment], treatment) is None]
    same = units(groupings(ColumnTable(len(frame), [], {}, []), blind, t, unit), t,
                 [a.values for a in axes.values()])
    by_rule = {c: _short(d) for d in cuts for c in _by_rule(
        d, frame[[c for c in recorded if c not in running]])}
    some = slice(None, None, 1 + len(frame) // MOST_ROWS)  # enough to recognize a formula
    recorded = [c for c in recorded if c in running or c not in by_rule and not any(
        determined(d.boundary.position[some], _codes(frame[c].iloc[some]), d.boundary.cutoff,
                   None if same is None else same[some],
                   names=not pd.api.types.is_numeric_dtype(frame[c])) for d in cuts)]
    # every column was tested at the cutoffs: what jumps there may be an effect of the treatment
    moved = {name for d in cuts for name in changes(d)} - set(by_rule)
    controls = [c for c in recorded if c not in moved]

    # --- what tells the places along every cutoff apart --------------------------------
    whole = np.isfinite(t) & np.isfinite(first.values)
    known = np.all([whole, *(np.isfinite(a.values) for a in axes.values())], axis=0)
    beside, unfit = axes, []
    if len(axes) == 1:
        unfit = [c for c in others if c in recorded and c in moved]
        beside = {c: _Axis(c, numbers(frame, c), format_number) for c in others if c in controls
                  and (c not in cuts[0].running or len(cuts[0].running) > 1)}
    along = {own: beside.get(_second({key: a.values[known] for key, a in beside.items()
                                      if a is not axis}, t[known], axis.values[known]))
             for own, axis in axes.items()}
    space = list(dict.fromkeys((*axes.values(), *(a for a in along.values() if a is not None))))
    known &= np.all([np.isfinite(a.values) for a in space], axis=0)
    rows = np.flatnonzero(known)
    every = rows.size
    for axis in axes.values():  # the same people may repeat along one axis and not along another
        rows = rows[one_row_each(blind.iloc[rows], unit, t[rows], axis.values[rows], rng)]
    drawn = [one_of_each(rows.size, every)] if rows.size < every else []
    if rows.size > MOST_ROWS:
        drawn.append(f"To save time, {MOST_ROWS:,} of {rows.size:,} rows were drawn at random.")
        rows = np.sort(rng.choice(rows, MOST_ROWS, replace=False))

    position = "position across"
    while any(str(c).startswith(position) for c in frame.columns):  # a name that is still free
        position += " "
    columns = {a.name if a.name in controls and i >= len(axes) else f"{position} {a.name}":
               a.values for i, a in enumerate(space)}
    data = Dataset(frame.assign(**columns).iloc[rows], DatasetSpec(
        treatment=treatment, forcing=list(columns), covariates=controls))
    cutoffs, beside, mine = [], [], []
    for d in cuts:
        (position, at), other = _across(d), along[_key(d)]
        cutoffs.append(Cutoff(at, space.index(axes[_key(d)]),
                              None if other is None else space.index(other)))
        beside.append(None if other is None else replace(other, values=other.values[rows]))
        mine.append(np.isfinite(position[rows]))  # not beyond the next cutoff, whatever that is
    owner = nearest_cutoff(data, cutoffs)
    owner[~np.array(mine)[owner, np.arange(rows.size)]] = -1
    unusable = data.excluded  # names, ids, free text
    return Pool(data, [a.name for a in space], cuts, cutoffs, owner, beside,
                [c for c in controls if c not in unusable], sorted(moved), unfit, recorded,
                by_rule, not_used, drawn, float(1 - known.sum() / max(whole.sum(), 1)))


def numbers(frame: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _codes(column: pd.Series) -> np.ndarray:
    """A column in numbers, NaN for a gap; the numbers of names only tell them apart."""
    if pd.api.types.is_numeric_dtype(column):
        return column.to_numpy(dtype=float, na_value=np.nan)
    codes = pd.factorize(column)[0].astype(float)
    return np.where(codes < 0, np.nan, codes)


def _names_rows(column: pd.Series) -> bool:
    """Is it an id in numbers, or the number of the row?"""
    if not pd.api.types.is_numeric_dtype(column):
        return False
    x = _codes(column)
    return not_measured(str(column.name), x) is not None or numbers_rows(x)


def _by_rule(d: Design, frame: pd.DataFrame) -> list[str]:
    """The columns with one value just below the cutoff and another one just above, without any
    exception, like "eligible" or a grade. Rows between which the cutoff may lie do not count:
    where the treatment follows its rule with exceptions, the search finds it a few rows off."""
    b, out = d.boundary, []
    low, high = np.fmin(b.cutoff, b.interval[0]), np.fmax(b.cutoff, b.interval[1])
    order = np.argsort(b.position, kind="stable")
    order = order[np.isfinite(b.position[order])]
    below, above = (order[side] for side in (b.position[order] < low, b.position[order] >= high))
    for name in frame.columns:
        y = _codes(frame[name])
        near = np.r_[below[np.isfinite(y[below])][-BESIDE:], above[np.isfinite(y[above])][:BESIDE]]
        split = perfect_split(b.position[near], y[near], b.cutoff)
        if split is not None and split[2] < 0.001:
            out.append(name)
    return out


def changes(d: Design) -> set[str]:
    """The columns that jump at a cutoff besides the treatment."""
    return {c["column"] for c in d.also_changes} | {o.outcome for o in d.outcomes if o.moved}


def _across(d: Design) -> tuple[np.ndarray, float]:
    """Every row's position on the axis that crosses the cutoff, and where the cutoff is. A line
    in several columns was found around one point of it; here it is followed through all rows,
    since the treatment has to jump anew at every place."""
    b = d.boundary
    if len(b.running) == 1:
        return b.position, b.cutoff
    z = np.stack([v.values for v in b.running], axis=1)
    return (z - b.center) / b.scale @ b.normal, 0.0


def _key(d: Design) -> str:
    """The cutoffs of one column share its axis; a line in several has one of its own."""
    return d.running[0] if len(d.running) == 1 else d.where


def _axis(d: Design) -> _Axis:
    b = d.boundary
    if len(b.running) == 1:
        return _Axis(d.running[0], b.running[0].values, b.running[0].show)
    return _Axis(_short(d), _across(d)[0])


def _certain(designs: list[Design]) -> tuple[list[Design], dict[str, str]]:
    """The cutoffs that are hardly chance, with those in the same columns, and why not the others.

    The search lets one in twenty of the places that it names be chance. The treatment seems to
    jump there because those who get it anyway happen to lie on one side. So the effect looks like
    the plain comparison, and the average is pulled back to what it should correct. But a rule
    often has several steps along one column. If all may be chance, the best is taken.
    """
    clear = {_key(d) for d in [
        d for d in designs if d.boundary.p_corrected <= CERTAIN] or designs[:1]}
    return [d for d in designs if _key(d) in clear], {d.where: (
        f"it is only just clear (p = {d.boundary.p_corrected:.2g}), and at a cutoff that is there "
        "by chance the plain difference would pass for the effect")
        for d in designs if _key(d) not in clear}


def _by_column(designs: list[Design], t: np.ndarray) -> tuple[list[Design], dict[str, str]]:
    """Two cutoffs in a column hide each other, so the search may see one only along a line in
    several columns. If the line runs across that column alone, it is a cutoff in it like the
    others there. Close to one of these it is the same once more, and named as not used."""
    known, out, repeats = [d for d in designs if len(d.running) == 1], [], {}
    for d in designs:
        one = _in_one_column(d, t)
        if one is not d:
            x = one.boundary.position[np.isfinite(one.boundary.position)]
            same = next((o for o in known if _key(o) == _key(one) and np.mean(
                (x >= o.boundary.cutoff) != (x >= one.boundary.cutoff)) < ONCE_MORE), None)
            if same is not None:
                repeats[d.where] = f"it is {same.where} once more"
                continue
            known.append(one)
        out.append(one)
    return out, repeats


def _in_one_column(d: Design, t: np.ndarray) -> Design:
    """A line that runs across one of its columns alone, as a cutoff in that column. Any other
    design stays as it is."""
    b = d.boundary
    if len(b.running) == 1 or np.abs(b.normal).max() < ALONE:
        return d
    j, near = int(np.abs(b.normal).argmax()), np.isfinite(b.position)
    x, c = b.running[j].values, float(b.center[j])
    reach = np.ptp(x[near]) / 8  # as far as the search itself moved the line
    c, gap, interval = refine_jump(x[near], t[near], c, c - reach, c + reach)
    if np.isnan(c):
        return d
    b = replace(b, position=x, cutoff=c, gap=gap, interval=interval, running=(b.running[j],),
                normal=np.ones(1), scale=np.ones(1), center=np.array([c]))
    where, cutoff, interval = place(b)
    nan = float("nan")
    return replace(d, boundary=b, where=where, cutoff=cutoff, interval=interval, sorting=RowJump(
        nan, nan, nan, nan, "the rows were counted near one point of the cutoff only"))


def _together(designs: list[Design], t: np.ndarray) -> tuple[list[Design], dict[str, str]]:
    """The designs whose places can be pooled, and why others cannot."""
    used, not_used = designs[:1], {}
    known = np.isfinite(t) & np.isfinite(_axis(designs[0]).values)
    for d in designs[1:]:
        why, x = None, _axis(d).values
        both = known & np.isfinite(x)
        for o in used:
            if results := sorted(set(d.running) & changes(o)):
                why = (f"{listed(results)} itself changes at {o.where}, so it may be an effect of "
                       f"{d.treatment}")
            elif rivals := sorted(set(o.running) & changes(d)):
                why = f"not only {d.treatment} changes there, but also {listed(rivals)}"
            elif _key(o) != _key(d) and both.sum() > 2 and abs(
                    np.corrcoef(x[both], _axis(o).values[both])[0, 1]) > MOST_ALIKE:
                why = (f"it goes along with {o.where} so closely that rows cannot be shared out "
                       "between the two")
        lost = float(1 - both.sum() / max(known.sum(), 1))
        if why is None and lost > MOST_GAPS:
            why = f"{lost:.0%} of the rows do not report {listed(d.running)}"
        if why is None:
            used, known = [*used, d], both
        else:
            not_used[d.where] = why
    return used, not_used


def _at_one_level(
    cuts: list[Design], frame: pd.DataFrame, unit: str | None, t: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[Design], dict[str, str]]:
    """The cutoffs at which about as many rows count as at the best of them, and why not the
    others. At a cutoff in the size of a school its pupils are one observation; every row is used
    once, so a cutoff in their own scores would be left with one pupil per school."""
    axes = {_key(d): _axis(d).values for d in cuts}
    rows = np.flatnonzero(np.isfinite(t) & np.all([np.isfinite(x) for x in axes.values()], axis=0))
    count = {key: one_row_each(frame.iloc[rows], unit, t[rows], x[rows], rng).size
             for key, x in axes.items()}
    kept, not_used = [], {}
    for d in cuts:
        if (n := count[_key(d)]) >= (1 - MOST_GAPS) * max(count.values()):
            kept.append(d)
        else:
            not_used[d.where] = (f"rows with the same {listed(d.running)} are one observation "
                                 f"there, so only {n:,} of {rows.size:,} would count")
    return kept, not_used


def _level(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The mean of ``t`` among the rows with a similar ``x``, in twenty groups."""
    out = np.empty(t.size)
    for part in np.array_split(np.argsort(x, kind="stable"), 20):
        out[part] = t[part].mean()
    return out


def _second(columns: dict[str, np.ndarray], t: np.ndarray, x: np.ndarray) -> str | None:
    """The column along which the places lie: beyond the position ``x`` across the cutoff, it
    tells most about who is treated, so the plain comparison may go wrong differently there.
    Rows with a gap in it are lost, so a column that nearly every row reports comes first."""
    rest, told = t - _level(t, x), {}
    for name, v in columns.items():
        known = np.isfinite(v)
        if known.mean() >= 0.5 and np.unique(v[known]).size > FEWEST_GROUPS:
            told[name] = known.mean() >= 0.9, float(np.var(_level(rest[known], v[known])))
    return max(told, key=told.get) if told else None


def one_row_each(frame: pd.DataFrame, unit: str | None, t: np.ndarray, x: np.ndarray,
                 rng: np.random.Generator) -> np.ndarray:
    """Five visits of one patient are one patient: keep one row of each, drawn at random.

    Rows belong together when the declared unit says so; when a finely measured position
    repeats to the last digit; when an id column keeps its rows at one position that other ids
    share (a column with fewer values, like an age band, only labels positions); or when
    treatment is given to whole groups of rows. ``frame`` holds no outcome.
    """
    groups = groupings(ColumnTable(len(frame), [], {}, []), frame, t, unit)
    values, spot, count = np.unique(x, return_inverse=True, return_counts=True)
    if unit in frame.columns:
        ids = groups[0][1]
    elif np.median(count) >= 2 and not evenly_spaced(values[count > 1]):
        ids = spot
    else:
        ids = next((g for _, g in groups if steady(x, g) is not None
                    and np.unique(g).size > 1.1 * values.size), None)
        ids = units(groups, t, [x]) if ids is None else ids
    return np.arange(t.size) if ids is None else _draw(ids, rng)


def _draw(ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One row of every unit."""
    order = rng.permutation(np.flatnonzero(ids >= 0))
    return np.sort(order[np.unique(ids[order], return_index=True)[1]])


def one_of_each(kept: int, n: int) -> str:
    return ("Several rows belong together, like those of one person, so one of each was drawn at "
            f"random: {kept:,} of {n:,} rows.")


def one_row_per_unit(dataset: Dataset, rng: np.random.Generator) -> Dataset:
    """:func:`one_row_each` for a scan along several columns, which counts every row on its own
    and lets one half of the rows find the places for the other. Never reads the outcome."""
    blind = dataset.df.drop(columns=[c for c in (dataset.spec.outcome,) if c is not None])
    ids = units(groupings(ColumnTable(dataset.n, [], {}, []), blind, dataset.T), dataset.T,
                list(dataset.Z.T))
    return dataset if ids is None else Dataset(dataset.df.iloc[_draw(ids, rng)], dataset.spec)
