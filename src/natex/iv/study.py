"""Everything a table can say about its declared instruments.

An instrument is something that pushes people into a treatment without
touching the outcome in any other way: a lottery for places in a program. If
the lottery moves enrolment, and winners later earn more, the program is the
only explanation left. :func:`study_instruments` asks four questions about
every treatment and every outcome in the table:

1. Do the instruments move the treatment? (first stage, F of at least 10)
2. Do they move the outcome? (the Anderson-Rubin test of "no effect", which is
   right however weak the first stage is; corrected for all pairs tried)
3. Do they also move something they should not? A lottery that is related to
   household size was not drawn blindly, or reaches the outcome another way.
4. Do several instruments tell the same story, and is the story possible? A
   treatment that explains more than all the variation of its outcome is not.

What no table can say is whether the instrument also acts on the outcome
directly. The result therefore states how large such a direct effect would
have to be to leave nothing of the finding.

Instruments and first stages are chosen without looking at any outcome.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from natex.estimate.iv2sls import (
    _WEAK_F_THRESHOLD,
    IVEstimate,
    _effective_instruments,
    _residualize,
    grouped_fit,
    iv_2sls,
)
from natex.iv.assignment import (
    MANY_VALUES,
    MIN_GROUPS,
    OTHER_ROWS,
    Assignment,
    find_assignment,
)
from natex.iv.pipeline import choose_instruments, split_groups
from natex.sweep.columns import ColumnTable
from natex.sweep.designs import benjamini_hochberg
from natex.validate.placebo import _holm

ALPHA = 0.05
# Of the columns that could be the treatment, at most this many (the most moved) are followed up.
MAX_TREATMENTS = 10
_COPY = 0.999  # correlation from which on two columns are the same thing
_NAN = float("nan")


@dataclass(frozen=True)
class Relation:
    """How strongly the instruments move one column, on a scale from -1 to 1."""

    r: float  # correlation; for several instruments the (unsigned) multiple correlation
    low: float
    high: float
    f: float
    p: float
    n: int


@dataclass
class FirstStage:
    """The instruments that go with one treatment, and how strongly they move it."""

    treatment: str
    names: list[str]
    z: np.ndarray  # one column per name, over the rows used for estimation
    relation: Relation

    @property
    def relevant(self) -> bool:
        # A judge whose other cases were treated more often must treat this one more often too.
        backwards = self.names[0].endswith(OTHER_ROWS) and len(self.names) == 1
        return (self.relation.f >= _WEAK_F_THRESHOLD and self.relation.p <= 0.01
                and not (backwards and self.relation.r < 0))


@dataclass
class Pair:
    """One treatment and one outcome, seen through the instruments."""

    treatment: str
    outcome: str
    t: np.ndarray
    y: np.ndarray
    group: np.ndarray  # the draw every row belongs to
    stage: FirstStage
    estimate: IVEstimate
    relation: Relation  # of the instruments with the outcome
    q: float = _NAN  # Anderson-Rubin p, corrected for all pairs
    treatment_step: float = _NAN  # what one step of the instruments does to the treatment
    outcome_step: float = _NAN  # ... and to the outcome
    explains_away: float = _NAN  # direct effect per step that would leave nothing
    outcome_sd: float = _NAN
    overshoots: bool = False  # even the smallest compatible effect exceeds the outcome's spread
    checked: dict[str, Relation] = field(default_factory=dict)  # every other variable
    related: dict[str, float] = field(default_factory=dict)  # those that move too, corrected p
    checked_columns: list[str] = field(default_factory=list)  # the same two by table column
    related_columns: list[str] = field(default_factory=list)

    @property
    def contradictory(self) -> bool:
        """Do the instruments disagree about the effect?"""
        j = self.estimate.j_p
        return self.estimate.ar_kind == "empty" or (j is not None and j <= ALPHA)


@dataclass
class InstrumentStudy:
    dropped: dict[str, str]  # instrument -> why it could not be used
    level: Assignment | None  # the groups of rows that share one draw; everything counts them
    rows: np.ndarray  # rows used for estimation
    n_discovery: int  # rows used to pick among several instruments
    stages: list[FirstStage]  # strongest first
    pairs: list[Pair]


def relate(v: np.ndarray, z: np.ndarray, codes: np.ndarray) -> Relation:
    """How strongly the columns ``z`` move ``v``, counting the groups in ``codes``."""
    ok = np.isfinite(v) & np.isfinite(z).all(axis=1)
    n, k = int(ok.sum()), z.shape[1]
    nothing = Relation(_NAN, _NAN, _NAN, _NAN, _NAN, n)
    if n < k + 5 or np.ptp(v[ok]) == 0:
        return nothing
    w, v = np.c_[np.ones(n), z[ok]], v[ok]
    fit = grouped_fit(w, v[:, None], np.unique(codes[ok], return_inverse=True)[1], k)
    if fit is None:
        return nothing
    wald = fit.wald(np.array([1.0]))
    f, p = float(fit.f(wald)[0]), float(fit.p(wald)[0])
    if k > 1:
        left = _residualize(v, w)
        return Relation(float(np.sqrt(max(1 - left.var() / v.var(), 0))), _NAN, _NAN, f, p, n)
    scale = float(w[:, 1].std() / v.std())
    r = float(fit.b[0, 0]) * scale
    reach = float(stats.t.ppf(1 - ALPHA / 2, fit.dof) * np.sqrt(fit.cov[0, 0, 0, 0])) * scale
    return Relation(r, r - reach, r + reach, f, p, n)


def _unusable(s: pd.Series, level: Assignment) -> str | None:
    """Why an instrument handed out like this can prove nothing, or None."""
    counts = s.value_counts()
    if counts.size < 2:
        return "has a single value"
    if counts.size > 0.5 * len(s) and not pd.api.types.is_numeric_dtype(s):
        return "has a different text in almost every row"
    if level.n_groups < MIN_GROUPS:
        return f"counts only {level.n_groups} independent draws ({level.how})"
    if counts.size < MANY_VALUES:
        holders = pd.DataFrame({"value": s.to_numpy(), "group": level.codes}).dropna()
        holders = holders.drop_duplicates()["value"].value_counts()
        others = int(holders.sum() - holders.iloc[0])
        if others < 3:
            what = "rows" if level.by_row else f"groups with the same {level.column}"
            return f"differs from {holders.index[0]} in only {others} {what}"
    return None


def is_flag(v: np.ndarray) -> bool:
    """Is this a yes/no column?"""
    return bool(np.isin(v[np.isfinite(v)], (0.0, 1.0)).all())


def _is_copy(a: np.ndarray, b: np.ndarray) -> bool:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return False
    return bool(abs(np.corrcoef(a[ok], b[ok])[0, 1]) > _COPY)


def _pair(stage: FirstStage, outcome: str, t: np.ndarray, y: np.ndarray, group: np.ndarray,
          relation: Relation) -> Pair:
    """The effect of one treatment on one outcome, and what it would take to explain it away."""
    z = stage.z
    pair = Pair(stage.treatment, outcome, t, y, group, stage, iv_2sls(y, t, z, cluster=group),
                relation)
    if not np.isfinite(pair.estimate.tau):
        return pair
    ok = np.isfinite(y) & np.isfinite(t) & np.isfinite(z).all(axis=1)
    y, z = y[ok], z[ok]
    pair.outcome_sd = float(y.std())
    ar = pair.estimate.ar_ci
    if ar is not None and ar[0] * ar[1] > 0:
        pair.overshoots = min(abs(ar[0]), abs(ar[1])) * float(t[ok].std()) > pair.outcome_sd
    index = push(z, t[ok])
    fit = grouped_fit(np.c_[np.ones(y.size), index], y[:, None],
                      np.unique(group[ok], return_inverse=True)[1], 1)
    if fit is not None:
        size = float(np.ptp(index) if z.shape[1] == 1 and is_flag(z) else index.std())
        if z.shape[1] == 1 and np.corrcoef(index, z[:, 0])[0, 1] < 0:
            size = -size
        effect = float(fit.b[0, 0])
        reach = float(stats.t.ppf(1 - ALPHA / 2, fit.dof) * np.sqrt(fit.cov[0, 0, 0, 0]))
        pair.treatment_step, pair.outcome_step = size, effect * size
        pair.explains_away = max(abs(effect) - reach, 0.0) * abs(size)
    return pair


def push(z: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The instruments as one number: the treatment they lead to, in units of ``t``."""
    w = np.c_[np.ones(t.size), z]
    ok = np.isfinite(w).all(axis=1) & np.isfinite(t)
    return w @ np.linalg.lstsq(w[ok], t[ok], rcond=None)[0]


def study_instruments(
    df: pd.DataFrame,
    table: ColumnTable,
    instruments: list[str],
    treatments: list[str],
    outcomes: list[str],
    *,
    rng: np.random.Generator,
    known_outcomes: Collection[str] = (),
    unit: str | None = None,
    times: Collection[str] = (),
) -> InstrumentStudy:
    """Try every treatment and every outcome with the declared ``instruments``.

    ``table`` holds every column of ``df`` in testable form (the sweep's
    reading of it), for question 3. ``known_outcomes`` were measured after the
    treatment, so being moved by the instruments is what is expected of them.
    A column offered both as a treatment and as an outcome takes the likelier
    role: a yes/no column is the treatment of a measured one, and between two
    of a kind the treatment is the one that the instruments move more, since
    they reach the outcome only through it.
    """
    n = len(df)
    dropped: dict[str, str] = {}
    levels: dict[str, Assignment] = {}
    for name in instruments:
        level = find_assignment(df, name, unit=unit, times=times, after=known_outcomes)
        why = _unusable(df[name], level)
        if why:
            dropped[name] = why
        else:
            levels[name] = level
    if not levels:
        return InstrumentStudy(dropped, None, np.arange(n), 0, [], [])
    pool = [*levels]
    level = min(levels.values(), key=lambda a: a.n_groups)
    first = rows = np.arange(n)
    if len(pool) > 1:
        first, rows = split_groups(level, 0.5, rng)
    codes = level.codes[rows]

    values = {name: df[name].to_numpy(dtype=float)[rows] for name in (*treatments, *outcomes)}
    stages = []
    for t in dict.fromkeys(treatments):
        columns = choose_instruments(df, t, pool, level, first, rows)[1]
        if columns:
            z = np.column_stack([*columns.values()])
            stages.append(FirstStage(t, [*columns], z, relate(values[t], z, codes)))
    stages.sort(key=lambda s: (-abs(np.nan_to_num(s.relation.r)), s.treatment))
    pairs = []
    for stage in [s for s in stages if s.relevant][:MAX_TREATMENTS]:
        t = values[stage.treatment]
        for outcome in outcomes:
            y = values[outcome]
            if outcome == stage.treatment or _is_copy(t, y):
                continue
            moved = relate(y, stage.z, codes)
            if (outcome not in treatments or is_flag(t) and not is_flag(y)
                    or not abs(moved.r) >= abs(stage.relation.r)):
                pairs.append(_pair(stage, outcome, t, y, codes, moved))
    for pair, q in zip(pairs, benjamini_hochberg([p.estimate.ar_p for p in pairs]), strict=True):
        pair.q = float(q)
    silent = {*pool, *(c for a in levels.values() for c in (*a.labels, a.column))}
    _check_other_columns(table, pairs, silent, rows, set(known_outcomes))
    return InstrumentStudy(dropped, level, rows, 0 if len(pool) == 1 else first.size, stages, pairs)


def _check_other_columns(
    table: ColumnTable, pairs: list[Pair], silent: set, rows: np.ndarray, known: set[str]
) -> None:
    """Fill in, for every pair, which other columns the instruments move as well.

    Whether a column is reported at all counts as a column of its own, also for
    the outcome at hand: a lottery that decides who answers the survey is not
    harmless.
    """
    moved: dict[tuple, dict[str, Relation]] = {}
    for pair in pairs:
        stage = pair.stage
        own_means = any(name.endswith(OTHER_ROWS) for name in stage.names)
        key = (*stage.names, pair.treatment if own_means else "")
        if key not in moved:
            moved[key] = {
                v.key: relate(v.values[rows], stage.z, pair.group) for v in table.variables
                if v.source not in silent
                and not any(_is_copy(v.values[rows], column) for column in stage.z.T)}
        own = {pair.treatment, pair.outcome}
        pair.checked = {name: relation for name, relation in moved[key].items()
                        if table[name].source not in own | known
                        or table[name].transform == "reported" and table[name].source in own}
        p = _holm({name: relation.p for name, relation in pair.checked.items()})
        pair.related = {name: p[name] for name in sorted(p, key=lambda name: (p[name], name))
                        if p[name] <= ALPHA and not _is_copy(table[name].values[rows], pair.t)
                        and not _is_copy(table[name].values[rows], pair.y)}
        pair.checked_columns = list(dict.fromkeys(
            source for name in pair.checked if (source := table[name].source) not in own))
        pair.related_columns = list(dict.fromkeys(
            f"whether {v.source} is reported" if v.transform == "reported" else v.source
            for v in map(table.__getitem__, pair.related)))


def one_by_one(pair: Pair) -> dict[str, IVEstimate]:
    """What every instrument says on its own."""
    return {name: iv_2sls(pair.y, pair.t, pair.stage.z[:, [j]], cluster=pair.group)
            for j, name in enumerate(pair.stage.names)}


def hold_fixed(pair: Pair, others: pd.DataFrame) -> IVEstimate:
    """The estimate among rows with the same values of the columns in ``others``.

    Categories and whole numbers with few values are compared level by level,
    other quantities enter as straight lines.
    """
    parts = []
    for name in others.columns:
        s = others[name]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > MANY_VALUES:
            parts.append(s.to_numpy(dtype=float, na_value=np.nan)[:, None])
        else:
            levels = s.value_counts().index[:50]
            parts.append(np.column_stack([(s == level).to_numpy(dtype=float) for level in levels]))
    held = np.column_stack(parts)
    ok = np.isfinite(held).all(axis=1)
    rank, axes = _effective_instruments(held[ok], held[ok] - held[ok].mean(axis=0))
    basis = np.full((len(others), rank), np.nan)
    basis[ok] = axes[:, :rank]
    return iv_2sls(pair.y, pair.t, pair.stage.z, controls=basis, cluster=pair.group)


def binned(
    x: np.ndarray, v: np.ndarray, codes: np.ndarray, names: np.ndarray | None = None,
    most: int = 20,
) -> dict[str, np.ndarray]:
    """Means of ``v`` along ``x`` with 95% intervals: one dot per value, per group, or per bin.

    One dot per group (a county, a judge) when the instrument was handed out to
    at most 60 groups; otherwise one per distinct value, or ``most`` equally
    filled bins. Intervals count groups wherever a dot holds several of them.
    ``names`` labels the rows; a dot gets a label when all of its rows share it.
    """
    ok = np.isfinite(x) & np.isfinite(v)
    x, v, group = x[ok], v[ok], np.unique(codes[ok], return_inverse=True)[1]
    if x.size == 0:
        return {name: np.empty(0) for name in ("x", "mean", "low", "high", "n", "label")}
    n_groups = int(group.max()) + 1
    if n_groups <= 60 and n_groups < x.size:
        dot = group
    elif (levels := np.unique(x)).size <= most:
        dot = np.searchsorted(levels, x)
    else:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, most + 1)[1:-1]))
        dot = np.unique(np.searchsorted(edges, x), return_inverse=True)[1]
    n = np.bincount(dot)
    mean, middle = np.bincount(dot, v) / n, np.bincount(dot, x) / n
    left = v - mean[dot]
    cells, cell = np.unique(dot * n_groups + group, return_inverse=True)
    owner = cells // n_groups
    draws = np.bincount(owner, minlength=n.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = np.bincount(owner, np.bincount(cell, left) ** 2, n.size)
        between = np.sqrt(spread * draws / (draws - 1)) / n
        within = np.sqrt(np.bincount(dot, left**2) / (n - 1) / n)
        reach = np.where(draws > 1, between, within) * stats.t.ppf(
            1 - ALPHA / 2, np.where(draws > 1, draws, n) - 1)
    label = np.full(n.size, "", dtype=object)
    if names is not None:
        pairs = pd.DataFrame({"dot": dot, "name": names[ok]}).dropna().drop_duplicates()
        single = pairs[~pairs["dot"].duplicated(keep=False)]
        label[single["dot"].to_numpy()] = single["name"].astype(str).to_numpy()
    order = np.argsort(middle, kind="stable")
    return {"x": middle[order], "mean": mean[order], "low": (mean - reach)[order],
            "high": (mean + reach)[order], "n": n[order], "label": label[order]}
