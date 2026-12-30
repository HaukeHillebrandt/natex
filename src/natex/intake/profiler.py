"""Deterministic dataset profiler: Stage 0 of the analyst pass, no LLM."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from natex.data.levels import MOST_GROUPS, Category, made_from
from natex.data.parse import code_text, is_calendar_counter, is_code, typed_frame
from natex.data.units import PER_CELL, find_panels


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    n_unique: int
    missing_frac: float
    is_numeric: bool
    is_binary: bool
    is_time_like: bool
    is_code: bool = False  # a name written in digits, such as person 1007
    made_from: str | None = None  # the category behind a yes/no column "tier = gold"
    # Structural-missingness evidence (issue #6): positional row index of the
    # first non-missing cell (None if the column is entirely missing), and the
    # fraction of the column's missing cells that lie in the all-missing row
    # prefix before it (None — never 0.0 — when the column has no missing cell).
    first_valid_index: int | None = None
    prefix_missing_frac: float | None = None
    # Numeric, fully observed, and non-decreasing in row order: such a column
    # can express a row boundary as a declarative ``>=`` filter (issue #6).
    is_monotone: bool = False


@dataclass
class IntakeProfile:
    n_rows: int
    columns: list[ColumnProfile]
    # (unit, time) pairs, the best one first, and those of them with several rows per unit
    # and time: people in states over years are a panel of states once they are averaged.
    panel_candidates: list[tuple[str, str]] = field(default_factory=list)
    cells_to_average: list[tuple[str, str]] = field(default_factory=list)
    # Numbers that a treatment could jump along; columns with two values, which can be
    # treatments and outcomes; and single values of longer categories ("tier = gold").
    forcing_candidates: list[str] = field(default_factory=list)
    treatment_candidates: list[str] = field(default_factory=list)
    level_candidates: list[str] = field(default_factory=list)
    not_scanned: dict[str, str] = field(default_factory=dict)  # column -> why, or in what part
    # For every candidate boundary row b (a column's first_valid_index > 0):
    # each monotone column's value AT row b, so a data-blind backend can turn
    # the positional boundary into a value filter (issue #6). JSON round trips
    # turn the int keys into strings; consumers must accept both.
    boundary_values: dict[int, dict[str, float]] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), default=str, indent=1)

    @classmethod
    def from_dict(cls, d: dict) -> IntakeProfile:
        """The profile in a saved report; JSON knows neither tuples nor whole-number keys."""
        pairs = {k: [tuple(p) for p in d[k]] for k in ("panel_candidates", "cells_to_average")}
        rows = {int(b): dict(v) for b, v in d["boundary_values"].items()}
        columns = [ColumnProfile(**c) for c in d["columns"]]
        return cls(**{**d, **pairs, "columns": columns, "boundary_values": rows})


def mechanical_step_column(
    df: pd.DataFrame, treatment: str, time_columns: list[str] | set[str]
) -> str | None:
    """First time column in which ``treatment`` is a global deterministic
    monotone 0/1 step, or None (issue #52).

    Such a treatment IS the design's own adoption boundary: any scan
    "discovery" of it re-finds the construction, not a natural experiment.
    Staggered (unit-specific) adoption is deliberately NOT flagged — the
    per-time treated share is then strictly between 0 and 1.
    """
    if treatment not in df.columns or not pd.api.types.is_numeric_dtype(df[treatment]):
        return None
    for col in sorted(set(time_columns) - {treatment}):
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        sub = df[[col, treatment]].dropna()
        if len(sub) < 2:
            continue
        share = sub.groupby(col)[treatment].mean().to_numpy(dtype=float)
        if share.size < 2 or not np.isin(share, (0.0, 1.0)).all():
            continue
        if share.min() == share.max():
            continue
        steps = np.diff(share)
        if bool((steps >= 0).all() or (steps <= 0).all()):
            return col
    return None


FEW_VALUES = 6  # different numbers that something to jump along needs


def profile(df: pd.DataFrame) -> IntakeProfile:
    """Describe every column and what it could be used for.

    The frame is read by :func:`natex.data.parse.typed_frame` first; a frame that was
    read before gives the same profile.
    """
    return describe(typed_frame(df)[0])


def describe(df: pd.DataFrame) -> IntakeProfile:
    """:func:`profile` of a frame that ``typed_frame`` has read: adds no columns to it."""
    names = [str(c) for c in df.columns]
    part_of_year = {name.split(" + ")[1] for name in names if " + " in name}
    cols: list[ColumnProfile] = []
    numbers: dict[str, np.ndarray] = {}
    for name in names:
        s = df[name]
        numeric = pd.api.types.is_numeric_dtype(s)
        if numeric:
            numbers[name] = s.to_numpy(dtype=float, na_value=np.nan)
        x = numbers.get(name, np.zeros(0))
        uniq = int(s.nunique(dropna=True))
        notna = s.notna().to_numpy()
        n_missing = int((~notna).sum())
        # Positional first-valid row: every row before it is missing, so the
        # prefix holds exactly ``first_valid`` of the column's missing cells.
        first_valid = int(np.argmax(notna)) if notna.any() else None
        prefix_frac = first_valid / n_missing if first_valid is not None and n_missing else None
        cols.append(
            ColumnProfile(
                name=name,
                dtype=str(s.dtype),
                n_unique=uniq,
                missing_frac=float(s.isna().mean()),
                is_numeric=bool(numeric),
                is_binary=bool(numeric and uniq <= 2 and set(s.dropna().unique()) <= {0, 1}),
                is_time_like=bool(numeric and name not in part_of_year
                                  and is_calendar_counter(name, x)),
                is_code=bool(numeric and is_code(name, x)),
                made_from=made_from(name, names),
                first_valid_index=first_valid,
                prefix_missing_frac=prefix_frac,
                is_monotone=bool(
                    numeric and len(s) and n_missing == 0 and s.is_monotonic_increasing
                ),
            )
        )
    n = len(df)
    by = {c.name: c for c in cols}
    monotone_cols = [c.name for c in cols if c.is_monotone]
    boundary_values: dict[int, dict[str, float]] = {
        b: {m: float(df[m].iloc[b]) for m in monotone_cols}
        for b in sorted({c.first_valid_index for c in cols if c.first_valid_index})
    }
    panels = find_panels(df, {c.name: numbers[c.name] for c in cols if c.is_time_like})
    units = {p.unit for p in panels}
    two = [c for c in cols if c.is_binary and c.n_unique == 2 and not c.is_time_like]
    levels = [c.name for c in two if c.made_from and by[c.made_from].n_unique > 2]
    return IntakeProfile(
        n_rows=n, columns=cols, panel_candidates=[(p.unit, p.time) for p in panels],
        cells_to_average=[(p.unit, p.time) for p in panels if p.per_cell > PER_CELL],
        forcing_candidates=[c.name for c in cols if c.is_numeric and not c.is_code
                            and c.n_unique >= FEW_VALUES],
        treatment_candidates=[c.name for c in two if c.name not in levels],
        level_candidates=[name for name in levels if by[name].made_from not in units],
        not_scanned=_not_scanned(df, cols, units),
        boundary_values=boundary_values,
    )


def _not_scanned(df: pd.DataFrame, cols: list[ColumnProfile], units: set[str]) -> dict[str, str]:
    """Why a column of the table is not used, or only in part."""
    made = Counter(c.made_from for c in cols)
    out: dict[str, str] = {}
    for c in cols:
        if c.name in units or c.is_time_like or c.made_from:
            continue
        if c.n_unique == 0:
            out[c.name] = "empty"
        elif c.n_unique == 1:
            out[c.name] = "the same value in every row"
        elif c.is_numeric and not c.is_code:
            if 2 < c.n_unique < FEW_VALUES:
                out[c.name] = (f"only {c.n_unique} different numbers: nothing to jump along, "
                               "used as an outcome")
        else:
            category = Category(code_text(df[c.name].to_numpy(dtype=float, na_value=np.nan))
                                if c.is_code else df[c.name])
            tried, usable = made[c.name], len(category.usable)
            if tried == 0 and usable == 0:
                kind = "a code that names rows" if c.is_code else "names or free text"
                few = f"no value has {category.support} rows and leaves as many others"
                out[c.name] = few if c.n_unique < 0.5 * len(category.rows) else kind
            elif tried == 0:
                out[c.name] = f"{MOST_GROUPS} groups from categories with fewer values are tried"
            elif not category.two and tried < usable:
                out[c.name] = (
                    f"only its {tried} most frequent values are tried as groups, of {usable}")
    return out
