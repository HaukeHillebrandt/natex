"""Rows that nobody observed: the points of a drawn line, and what is still to come.

Tables behind a chart often hold the chart as well: next to 236 data centres stand 1,200 points of
a fitted line, of its extrapolation and of its interval. They are no observations, and as "all other
rows" they outweigh the real ones. Two things give them away: what the series is called, together
with a smooth course, or values that lie on a straight line to the last digit, where others scatter.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from natex.data.parse import dates_to_decimal_years, parse_dates
from natex.words import all_of

LINES = re.compile(
    r"\b(?:fit|fitted|trend|trendline|intervals?|bounds?|projections?|projected|forecasts?|"
    r"forecasted|extrapolations?|extrapolated)\b", re.IGNORECASE)
TO_COME = re.compile(r"\b(?:planned|projected|forecasts?|forecasted|proposed)\b", re.IGNORECASE)
POINTS = 12  # that a line needs to be seen as one
SMOOTH, EXACT = 0.03, 1e-3  # of its range is what a curve, or a straight line, leaves over
SCATTERS = 0.05  # of its range or more is what a straight line leaves over in what was observed
MOST = 60  # different names that a column of series can have
LABEL = 50  # letters: what is longer is a note and no name
CHART = 4  # numbers per row at most, where a line is known by its course alone


def without_drawn(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The table without the points of drawn lines, and what to tell about it."""
    plain = [c for c in df.columns if isinstance(df[c], pd.Series)]
    numbers = {c: df[c].to_numpy(dtype=float, na_value=np.nan) for c in plain
               if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])}
    dates: dict | None = None
    notes: list[str] = []
    for c in (c for c in plain if c not in numbers and 2 <= df[c].nunique() <= MOST):
        name = df[c].astype("string")
        kinds = [str(k) for k in name.dropna().unique()]
        if max(map(len, kinds)) > LABEL or 2 * len(kinds) > len(df):
            continue  # notes, links and names of single rows
        called = {k: bool(LINES.search(k.replace("_", " "))) for k in kinds}
        if not any(called.values()) and not 1 <= len(numbers) <= CHART:
            continue
        if dates is None:
            dates = {k: when for k in plain if k not in numbers and df[k].nunique() > POINTS
                     and (when := _years(df[k])) is not None}
        if c in dates:
            continue
        rows = {k: (name == k).fillna(False).to_numpy(dtype=bool) for k in kinds}
        left = {k: _left_over({**dates, **numbers}, set(numbers), q, 3 if called[k] else 1)
                for k, q in rows.items()}
        observed = any(SCATTERS < q < np.inf for k, q in left.items() if not called[k])
        lines = [k for k, q in left.items() if q <= (SMOOTH if called[k] else
                                                     EXACT if observed else -1.0)]
        drawn = np.logical_or.reduce([np.zeros(len(df), dtype=bool), *(rows[k] for k in lines)])
        if drawn.any() and not drawn.all():
            rest, more = without_drawn(df[~drawn].reset_index(drop=True))
            return rest, [f"{int(drawn.sum()):,} of {len(df):,} rows are points of drawn lines and "
                          f"no observations. They are left out: {c} = {all_of(lines, 5)}", *more]
        late = [k for k in rows if TO_COME.search(k)]
        if late:
            n = int(sum(rows[k].sum() for k in late))
            notes.append(f"{n:,} {'row is' if n == 1 else 'rows are'} about something that was "
                         f"only planned or expected: {c} = {all_of(late, 5)}")
    return df, notes


def _years(s: pd.Series) -> np.ndarray | None:
    """A column of dates in years, whether its cells are texts or real dates."""
    if not pd.api.types.is_datetime64_any_dtype(s):
        return parse_dates(s)
    return dates_to_decimal_years(s if s.dt.tz is None else s.dt.tz_localize(None))


def _left_over(columns: dict, measured: set, rows: np.ndarray, degree: int) -> float:
    """How far all that is measured in these rows is from one curve over their dates, as a share of
    its range. Infinite where nothing says so: where many points share a date, or some have no
    value."""
    if rows.sum() < POINTS:
        return np.inf
    axis = next((c for c, x in columns.items() if np.isfinite(x[rows]).all()
                 and np.unique(x[rows]).size >= 0.8 * rows.sum()), None)
    worst = -np.inf
    for c in measured - {axis} if axis is not None else ():
        x, y = columns[axis][rows], columns[c][rows]
        if not np.isfinite(y).any() or np.nanmin(y) == np.nanmax(y) or (
                # the same everywhere, or row numbers
                np.unique(y).size == y.size == np.ptp(y) + 1):
            continue
        if not np.isfinite(y).all():
            return np.inf
        worst = max(worst, min(_distance(x, q, degree) for q in (
            [y, np.log(y)] if y.min() > 0 else [y])))
    return worst if np.isfinite(worst) else np.inf


def _distance(x: np.ndarray, y: np.ndarray, degree: int) -> float:
    curve = np.polynomial.Polynomial.fit(x, y, degree)
    return float(np.abs(y - curve(x)).max() / np.ptp(y))


def still_to_come(name: str, when: np.ndarray, whole: bool, now: pd.Timestamp) -> list[str]:
    """What to tell about the rows of a column of dates, or of ``whole`` years, after today."""
    known = when[np.isfinite(when)]
    if known.size == 0 or known.min() < 1000 or known.max() > 2300:  # day 10,775 is no year
        return []
    today = now.year + (0.0 if whole else now.dayofyear / (366 if now.is_leap_year else 365))
    n = int((known > today).sum())
    return [f"{name}: {n:,} {'row has' if n == 1 else 'rows have'} a date after today. Nobody has "
            f"observed {'it' if n == 1 else 'them'} yet"] if n else []
