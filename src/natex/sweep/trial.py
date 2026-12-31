"""Experiments: somebody decided which rows got which setting.

No table shows that. A reader has to say so (``--assigned COLUMN``), and then the plain comparison
is the best evidence there is: apart from the setting the two sides differ by chance only. Who is
compared with whom follows from the design, and that the rows do show:

``block``  a unit seen under both settings (a model run twice, a patient in both arms, a school
           with treated and untreated pupils) is compared with itself
``whole``  where all rows of a village had the same setting, villages are compared, not rows
neither    every row stands for itself

``compare`` makes the comparison for one outcome. Its p-value comes from the lot itself: the
settings change places at random, as they could have been drawn, and the comparison is made
again each time (Fisher 1935). Where fewer than one draw in a hundred gives as clear a
difference, the tail of the draws is extrapolated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import lgamma

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.levels import plain_one
from natex.data.parse import blanks_missing, is_code, name_words
from natex.sweep.breaks import tail_p_value
from natex.sweep.columns import ColumnTable, Variable
from natex.words import format_number

PAIRS = 6  # units seen under both settings: with five the smallest possible p-value is 6%
ARM = 5  # rows that each setting needs
EXACT = 12  # units whose signs are all tried, not drawn
MOST_SETTINGS = 12
MOST_DRAWN = 20_000  # rows; with more the t-test says the same
CHEAP = 8_000  # below this many units there are up to ten times as many draws
MOST = 1400.0  # -2 log p of the smallest number a computer writes
CONSTANT = ("it does not vary", "it does not vary within any unit")  # no effect at all
_LOT = {"treat", "treated", "treatment", "arm", "arms", "assigned", "assignment", "randomized",
        "randomised", "random", "lottery", "placebo", "experimental"}


@dataclass(frozen=True)
class Contrast:
    """One outcome under one setting, against the other."""

    estimate: float
    se: float
    ci: tuple[float, float]
    p_value: float
    means: tuple[float, float]  # under the other setting, under this one
    counts: tuple[int, int]  # rows
    units: int  # how many were compared: units seen under both, villages, or rows
    paired: bool
    values: tuple[np.ndarray, np.ndarray]  # one per unit (or row) and setting
    differences: np.ndarray = field(default_factory=lambda: np.zeros(0))  # paired only
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    placebo: np.ndarray = field(default_factory=lambda: np.zeros(0))  # settings drawn again
    as_clear: int = 0  # how many of these give as clear a difference, for its error
    strata: int = 1  # rows are only compared with others of the same one
    reason: str | None = None


@dataclass(frozen=True)
class Arms:
    """Two settings of a column that somebody assigned, and who is compared with whom."""

    on: Variable  # 1: the setting asked about, 0: the other one, missing: a third one
    column: str
    other: str  # name of the other setting; empty for a yes/no column
    block: str | None = None
    blocks: np.ndarray | None = None  # an id per row, -1 unknown
    whole: str | None = None
    wholes: np.ndarray | None = None


# ---------------------------------------------------------------------------------------
# one outcome
# ---------------------------------------------------------------------------------------


def _nothing(reason: str, counts=(0, 0), paired: bool = False) -> Contrast:
    nan, none = float("nan"), np.zeros(0)
    return Contrast(nan, nan, (nan, nan), nan, (nan, nan), counts, 0, paired, (none, none),
                    reason=reason)


def _surprise(estimate, se, df) -> np.ndarray:
    """-2 log p of a t-test: exponential with mean two if there is no effect."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -2 * np.log(2 * stats.t.sf(np.abs(np.asarray(estimate) / np.asarray(se)), df))
    return np.minimum(np.nan_to_num(out, nan=0.0, posinf=MOST), MOST)


def _ids(values: np.ndarray, ok: np.ndarray) -> np.ndarray:
    return np.unique(values[ok], return_inverse=True)[1]


def _more(draws: int, units: int) -> int:
    return int(draws * np.clip(CHEAP / max(units, 1), 1, 10))


def _themselves(y, on, b, rng, draws: int) -> Contrast | None:
    """Every unit under both settings; None if there are too few of them."""
    k = int(b.max()) + 1
    n = np.stack([np.bincount(b[on == a], minlength=k) for a in (0, 1)]).astype(float)
    total = np.stack([np.bincount(b[on == a], y[on == a], minlength=k) for a in (0, 1)])
    both = n.min(axis=0) > 0
    k = int(both.sum())
    if k < PAIRS:
        return None
    mean = total[:, both] / n[:, both]
    w = n[0, both] * n[1, both] / n[:, both].sum(axis=0)
    w = w / w.sum()
    d = mean[1] - mean[0]

    def fit(d: np.ndarray):
        e = d @ w
        return e, np.sqrt((((d - np.asarray(e)[..., None]) * w) ** 2).sum(axis=-1) * k / (k - 1))

    rows = n[:, both].sum(axis=1).astype(int)
    e, se = (float(v) for v in fit(d))
    if not se > 1e-12 * max(1.0, float(np.abs(mean).max())):
        return _nothing(CONSTANT[1] if e == 0 else
                        "it changes by the same amount in every unit, as if by definition",
                        tuple(rows.tolist()), True)
    p, fake, as_clear = float(2 * stats.t.sf(abs(e / se), k - 1)), np.zeros(0), 0
    if draws and p <= 0.2:
        exact = k <= EXACT
        # all signs but the real ones, which are the first of all
        sign = 1.0 - 2.0 * ((np.arange(1, 2**k)[:, None] >> np.arange(k)) & 1) if exact else (
            rng.choice((-1.0, 1.0), size=(_more(draws, k), k)))
        fake, errors = fit(sign * d)
        seen, real = _surprise(fake, errors, k - 1), float(_surprise(e, se, k - 1))
        as_clear = int((seen >= real - 1e-9).sum())
        p = (1 + as_clear) / 2**k if exact else tail_p_value(seen, real)
    q = float(stats.t.ppf(0.975, k - 1))
    return Contrast(e, se, (e - q * se, e + q * se), p, (float(mean[0] @ w), float(mean[1] @ w)),
                    tuple(rows.tolist()), k, True, (mean[0], mean[1]), d, w, fake, as_clear)


def _arrangements(n: np.ndarray) -> float:
    """In how many ways could the settings have been drawn? (log)"""
    return float(sum(lgamma(a + b + 1) - lgamma(a + 1) - lgamma(b + 1) for a, b in n.T))


def _each_other(y, on, s, rng, draws: int, least: int) -> Contrast:
    """Rows, or villages, with one setting against those with the other, within strata ``s``."""
    order = np.argsort(s, kind="stable")
    y, on, s = y[order], on[order], s[order]
    n = np.stack([np.bincount(s[on == a], minlength=s.max() + 1) for a in (0, 1)])
    use = n.min(axis=0) >= (least if n.shape[1] == 1 else 2)
    counts = tuple(n.sum(axis=1).tolist())
    if not use.any() or n[:, use].sum(axis=1).min() < least:
        return _nothing(f"fewer than {least} rows or units with one of the settings", counts)
    keep = use[s]
    y, on, s, n = y[keep], on[keep], _ids(s, keep), n[:, use].astype(float)
    mid = float(y.mean())
    y = y - mid
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    w = n[0] * n[1] / n.sum(axis=0)
    w = w / w.sum()

    def fit(which: np.ndarray):
        """(estimate, se, df) for one draw per line of ``which``."""
        sums = [np.add.reduceat(which * v, start, axis=-1) for v in (y, y * y)]
        rest = [np.add.reduceat(v, start) - m for v, m in zip((y, y * y), sums)]
        mean = [rest[0] / n[0], sums[0] / n[1]]
        part = [w**2 * np.maximum((sq - k * m * m) / (k - 1), 0) / k
                for sq, m, k in ((rest[1], mean[0], n[0]), (sums[1], mean[1], n[1]))]
        var = (part[0] + part[1]).sum(axis=-1)
        spread = (part[0] ** 2 / (n[0] - 1) + part[1] ** 2 / (n[1] - 1)).sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            df = np.where(spread > 0, var**2 / spread, 1.0)
        return (mean[1] - mean[0]) @ w, np.sqrt(var), df

    e, se, df = (float(v) for v in fit(on))
    if not se > 1e-12 * max(1.0, abs(mid)):
        return _nothing(CONSTANT[0] if e == 0 else
                        "it does not vary within either setting, as if it were another name for it",
                        counts)
    p, fake, as_clear = float(2 * stats.t.sf(abs(e / se), df)), np.zeros(0), 0
    if draws and p <= 0.2 and y.size <= MOST_DRAWN:
        draws, some, seen = _more(draws, y.size), [], []
        for lines in np.array_split(np.arange(draws), int(np.ceil(draws * y.size / 2e6))):
            if lines.size:
                drawn = on[np.argsort(rng.random((lines.size, y.size)) + s, axis=1)]
                est, err, freedom = fit(drawn)
                some.append(est)
                seen.append(_surprise(est, err, freedom))
        fake, null = np.concatenate(some), np.concatenate(seen)
        real = float(_surprise(e, se, df))
        p, as_clear = tail_p_value(null, real), int((null >= real).sum())
        ways = _arrangements(n)
        if ways < np.log(1e6):  # so few that the most extreme ones are not rare
            p = max(p, (2 if np.array_equal(n[0], n[1]) else 1) / np.exp(ways))
    q = float(stats.t.ppf(0.975, df))
    right = float(y[on == 1].mean()) + mid
    return Contrast(e, se, (e - q * se, e + q * se), min(float(p), 1.0), (right - e, right),
                    counts, int(y.size), False, (y[on == 0] + mid, y[on == 1] + mid),
                    placebo=fake, as_clear=as_clear, strata=start.size)


def compare(
    y: np.ndarray, on: np.ndarray, rng: np.random.Generator, *,
    block: np.ndarray | None = None, cluster: np.ndarray | None = None, draws: int = 499,
) -> Contrast:
    """``y`` where ``on`` is 1, against where it is 0.

    ``block`` and ``cluster`` are ids per row (negative: unknown). Units of ``block`` seen under
    both settings are compared with themselves; if they are fewer than six, the rows within
    them change places. ``cluster`` says which rows got their setting together. The settings are
    drawn again at least ``draws`` times, more often where that is cheap, so that a p-value
    near 1% does not depend on the draws; ``draws=0`` is the t-test alone.
    """
    y, on = np.asarray(y, dtype=float), np.asarray(on, dtype=float)
    ok = np.isfinite(y) & np.isfinite(on)
    for ids in (block, cluster):
        ok = ok if ids is None else ok & (ids >= 0)
    if ok.sum() < 2 or np.unique(on[ok]).size < 2:
        return _nothing(f"fewer than {ARM} rows with one of the settings")
    y, on = y[ok], on[ok]
    if block is not None:
        b = _ids(block, ok)
        found = _themselves(y, on, b, rng, draws)
        return _each_other(y, on, b, rng, draws, ARM) if found is None else found
    if cluster is None:
        return _each_other(y, on, np.zeros(y.size, dtype=int), rng, draws, ARM)
    c = _ids(cluster, ok)
    size = np.bincount(c)
    whole = _each_other(np.bincount(c, y) / size, np.round(np.bincount(c, on) / size),
                        np.zeros(size.size, dtype=int), rng, draws, 2)
    return replace(whole, counts=(int((on == 0).sum()), int((on == 1).sum())))


def without_one(c: Contrast) -> float:
    """The smallest share of the effect that is left when any one unit (or row) is left out."""
    if not np.isfinite(c.estimate) or c.estimate == 0 or c.strata > 1:
        return float("nan")
    if c.paired:
        left = (c.estimate - c.weights * c.differences) / (1 - c.weights)
        return float((left / c.estimate).min())
    gap = np.subtract(*(v.mean() for v in c.values[::-1]))
    moved = [sign * (v.mean() - v) / max(v.size - 1, 1)
             for sign, v in zip((-1, 1), c.values)]
    return float(min(((gap + m) / gap).min() for m in moved)) if gap else float("nan")


# ---------------------------------------------------------------------------------------
# reading the design
# ---------------------------------------------------------------------------------------


def _settings(df: pd.DataFrame, table: ColumnTable, name: str) -> list[tuple[Variable, str]]:
    """Every setting as a yes/no variable, with the name of the one it is compared with."""
    if name in table and table[name].kind == "binary" and table[name].source == name:
        return [(table[name], "")]
    s = blanks_missing(df[name])
    values = pd.to_numeric(s, errors="coerce")
    numbers = values.notna().sum() == s.notna().sum()
    if numbers:
        levels = np.unique(values.dropna().to_numpy(dtype=float)).tolist()
        text = values.map(lambda x: None if pd.isna(x) else format_number(float(x)))
        names = list(dict.fromkeys(format_number(float(q)) for q in levels))
    else:
        cat = table.categories.get(name)
        text = s.map(lambda x: None if pd.isna(x) else str(x).strip()) if cat is None else (
            pd.Series(cat))
        names = text.value_counts().index.tolist()
    if len(names) < 2:
        raise ValueError(f"{name!r} has only one value: there is nothing to compare")
    if len(names) > MOST_SETTINGS:
        raise ValueError(f"{name!r} has {len(names)} different values: an assigned column has a "
                         "few settings, so put them into a few groups first")
    plain = names[0] if numbers else plain_one(names) or names[0]
    text = text.to_numpy(dtype=object)
    out = []
    for level in names:
        if level != plain:
            flag = np.where(text == level, 1.0, np.where(text == plain, 0.0, np.nan))
            out.append((Variable(f"{name} = {level}", name, "binary", flag, "level", level=level,
                                 outcome=False), plain))
    return out


def _things(df: pd.DataFrame, table: ColumnTable, skip: set[str]):
    """Columns that name things, with an id per row: models, villages, patients."""
    for col in df.columns:
        s = df[col]
        if str(col) in skip or pd.api.types.is_datetime64_any_dtype(s) or (
                pd.api.types.is_bool_dtype(s) or s.notna().sum() == 0):
            continue
        if pd.api.types.is_numeric_dtype(s):
            unit = table.panel is not None and str(col) == table.panel.unit
            if not unit and not is_code(str(col), s.to_numpy(dtype=float, na_value=np.nan)):
                continue
        yield str(col), np.where(s.notna(), pd.factorize(s)[0], -1)


def _per_id(ids: np.ndarray, on: np.ndarray) -> np.ndarray:
    ok = (ids >= 0) & np.isfinite(on)
    k = int(ids.max()) + 1
    return np.stack([np.bincount(ids[ok & (on == a)], minlength=k) for a in (0, 1)])


def _block(df, table, on, skip) -> tuple[str, np.ndarray] | None:
    """The units that were seen under both settings, each about as often: a design, no accident."""
    best, most = None, PAIRS - 1
    for name, ids in _things(df, table, skip):
        n = _per_id(ids, on)
        both = n.min(axis=0) > 0
        if both.sum() > most and n[:, both].sum() >= 0.5 * np.isfinite(on).sum() and (
                n[0, both] == n[1, both]).mean() >= 0.75:
            best, most = (name, ids), both.sum()
    return best


def _whole(df, table, on, skip) -> tuple[str, np.ndarray] | None:
    """The coarsest groups of rows that got their setting together."""
    best, fewest = None, np.inf
    for name, ids in _things(df, table, skip):
        n = _per_id(ids, on)
        seen = n.sum(axis=0) > 0
        sides = [(n[a] > 0).sum() for a in (0, 1)]
        if n.min(axis=0).any() or min(sides) < 2 or n.sum() < 2 * seen.sum() or (
                n.sum() < 0.9 * np.isfinite(on).sum()):
            continue
        if seen.sum() < fewest:
            best, fewest = (name, ids), seen.sum()
    return best


def assign(df: pd.DataFrame, table: ColumnTable, assigned: Sequence[str]) -> list[str]:
    """Fill ``table.arms`` from what a reader says was assigned; notes for the report.

    Each entry is the name of a column, or ``"column within unit"`` to say who is compared with
    itself. What was assigned is a treatment, so it is no outcome of anything.
    """
    notes: list[str] = []
    columns = {str(c): c for c in df.columns}
    for said in assigned:
        name, inside = said, None
        if said not in columns and " within " in said:
            name, inside = (part.strip() for part in said.rsplit(" within ", 1))
        for part in (name, inside):
            if part is not None and part not in columns:
                raise ValueError(f"no column named {part!r}")
        frame = df.rename(columns=str)
        pairs = _settings(frame, table, name)
        for v in table.variables:
            if v.source == name:
                v.outcome = False
        for on, other in pairs:
            block = whole = None
            if inside is not None:
                s = frame[inside]
                block = inside, np.where(s.notna(), pd.factorize(s)[0], -1)
                if not (_per_id(block[1], on.values).min(axis=0) > 0).any():
                    raise ValueError(f"no value of {inside!r} was seen under both settings "
                                     f"of {name!r}")
            else:
                block = _block(frame, table, on.values, {name})
                whole = None if block else _whole(frame, table, on.values, {name})
            arms = Arms(on, name, other, *(block or (None, None)), *(whole or (None, None)))
            table.arms[on.key] = arms
            if on.key not in table:
                table.combined.append(on)
            if block is not None:
                k = int((_per_id(block[1], on.values).min(axis=0) > 0).sum())
                notes.append(f"{on.key}: each {block[0]} is compared with itself "
                             f"({k} of them were seen under both settings)")
            elif whole is not None:
                k = int((_per_id(whole[1], on.values).sum(axis=0) > 0).sum())
                notes.append(f"{on.key}: all rows of a {whole[0]} had the same setting, so {k} of "
                             "these are compared, not single rows")
    return notes


def perhaps_assigned(table: ColumnTable) -> list[str]:
    """Columns that read as if somebody had assigned them, which only a reader can know."""
    if table.panel is not None:
        return []
    out = []
    for v in table.of_kind("binary"):
        words = name_words(v.source) | (name_words(v.level) if v.level else set())
        if words & _LOT and v.transform in ("flag", "level") and v.source not in out and (
                v.key not in table.products):
            out.append(v.source)
    return out
