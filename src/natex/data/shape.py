"""Wide tables: one column per year, or one per state.

Statistical offices publish "Country, 1990, 1991, 1992, ...". Every method here needs
one row per country and year, so such tables are turned around before they are read
(:func:`longer`). "Year, Ohio, Iowa, Utah, ..." is turned by :func:`stacked`, but only when
the user says that the columns are states: they could as well be prices and wages.
"""

from __future__ import annotations

import re

import pandas as pd

from natex.data.parse import blanks_missing, is_calendar_counter, parse_dates, parse_numbers

LEAST = 4  # year columns that make a table wide
_YEAR = re.compile(r"^(?P<before>.*?)(?<!\d)(?P<year>1[6-9]\d\d|20\d\d|21\d\d)(?!\d)(?P<after>.*)$")
_EMPTY = {"", "x", "y", "yr", "year", "fy", "value"}


def _measure(before: str, after: str, year: str) -> str:
    """What the column holds, once the year is taken from its name."""
    after = re.sub(rf"\[?\(?(?:yr|fy)?\s*{year}\)?\]?", "", after, flags=re.IGNORECASE)
    words = [w.strip(" _-.:[]()") for w in (before, after)]
    words = [w for w in words if w.lower() not in _EMPTY]
    return " ".join(words) or "value"


def longer(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """One row per year instead of one column per year, and a note about it.

    The same frame and None when no measure has at least four numeric year columns. All
    columns of a measure are read together, so marks such as ".." are gaps in all of them.
    """
    measures: dict[str, dict[int, object]] = {}
    for c in df.columns:
        m = _YEAR.match(str(c))
        if m is not None and not pd.api.types.is_bool_dtype(df[c]):
            name = _measure(m["before"], m["after"], m["year"])
            measures.setdefault(name, {}).setdefault(int(m["year"]), c)
    wide: dict[str, dict[int, object]] = {}
    numbers: dict[object, pd.Series] = {}
    for name, cols in measures.items():
        if len(cols) < LEAST or max(cols) - min(cols) > 12 * (len(cols) - 1):
            continue
        cells = pd.concat([df[c] for c in cols.values()], ignore_index=True)
        if not pd.api.types.is_numeric_dtype(cells):
            read = parse_numbers(blanks_missing(cells))
            if read is None:
                continue
            cells = pd.Series(read)
        wide[name] = cols
        numbers |= {c: cells.iloc[i * len(df):(i + 1) * len(df)].set_axis(df.index)
                    for i, c in enumerate(cols.values())}
    if not wide:
        return df, None
    used = {c for cols in wide.values() for c in cols.values()}
    rest = df[[c for c in df.columns if c not in used]].copy()
    if not any(rest[c].is_unique and rest[c].notna().all() for c in rest):
        rest["row"] = range(1, len(rest) + 1)
    years = sorted({y for cols in wide.values() for y in cols})
    time = "year" if "year" not in rest else "year of the column"
    parts = []
    for y in years:
        part = rest.copy()
        part[time] = y
        for name, cols in wide.items():
            part[name] = numbers[cols[y]] if y in cols else float("nan")
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    values = list(wide)
    out = out[out[values].notna().any(axis=1)].reset_index(drop=True)
    order = [*(c for c in rest.columns if c != "row"), time, *values,
             *(["row"] if "row" in rest else [])]
    note = (f"the table had one column per year: {len(used)} columns for {years[0]} to "
            f"{years[-1]} were read as {', '.join(values)} by {time}")
    return out[order], note


def _is_time(df: pd.DataFrame, c) -> bool:
    if pd.api.types.is_datetime64_any_dtype(df[c]):
        return True
    if pd.api.types.is_numeric_dtype(df[c]):
        return is_calendar_counter(str(c), df[c].to_numpy(dtype=float, na_value=float("nan")))
    return parse_dates(df[c]) is not None


def stacked(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """One row per ``unit`` and period, from a table with one numeric column per unit."""
    time = [c for c in df.columns if _is_time(df, c)]
    df = df.copy()
    for c in df.columns:
        if c not in time and not pd.api.types.is_numeric_dtype(df[c]):
            read = parse_numbers(blanks_missing(df[c]))
            df[c] = df[c] if read is None else read
    units = [c for c in df.columns if c not in time and pd.api.types.is_numeric_dtype(df[c])]
    if not time:
        raise ValueError(f"no column of dates or years to compare the columns as {unit} along")
    if len(units) < 2:
        raise ValueError(f"fewer than two numeric columns that could each be one {unit}")
    out = df.melt(id_vars=time, value_vars=units, var_name=unit, value_name="value")
    return out.dropna(subset="value").reset_index(drop=True)


__all__ = ["longer", "stacked"]
