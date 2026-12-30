"""Read dates, numbers and yes/no answers out of ordinary table columns.

Every command reads a table through :func:`typed_frame`, so that "2022-11-30",
"$1,200" and "Yes" mean the same thing everywhere. Dates become decimal years
(2020.5 is 2 July 2020): one numeric scale, slopes per year, no special cases.
Reading looks at one column at a time, never at the relation between columns.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

TRUE_WORDS = {"yes", "true", "y", "t"}
FALSE_WORDS = {"no", "false", "n", "f"}

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_TIME_WORDS = {
    "year", "years", "yr", "fy", "date", "month", "quarter", "week", "day", "time", "t",
    "period", "wave", "timestamp", "round",
}
# A duration, rate or duration-like quantity is a measurement, not a calendar.
_NOT_CALENDAR = {
    "hours", "minutes", "seconds", "duration", "training", "lifetime", "per", "count", "value",
    "remaining", "elapsed", "age",
}
ID_WORDS = {"id", "ids", "uuid", "index", "idx", "key", "url", "link", "links", "doi", "unnamed"}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
_DATE_TEXT = re.compile(
    r"^\s*(?:"
    r"\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?(?:[T ]\d{1,2}:\d{2}.*)?"  # 2023-05, 2023-05-04, ...
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}(?:[T ]\d{1,2}:\d{2}.*)?"  # 5/4/2023
    rf"|{_MONTH}\.?,?\s+\d{{4}}"  # May 2023
    rf"|{_MONTH}\.?\s+\d{{1,2}},?\s+\d{{4}}"  # May 4, 2023
    rf"|\d{{1,2}}\.?[-\s]{_MONTH}\.?,?[-\s]\d{{2,4}}"  # 4 May 2023
    r"|\d{4}[-\s]?q[1-4]"  # 2023Q2
    r")\s*$",
    re.IGNORECASE,
)
_QUARTER = re.compile(r"^\s*(\d{4})[-\s]?q([1-4])\s*$", re.IGNORECASE)
_NUMBER_TEXT = re.compile(r"^\s*[-+]?[$€£]?\s*[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*%?\s*$")


def dates_to_decimal_years(d: pd.Series) -> np.ndarray:
    """Datetimes -> decimal years (2020.5 = 2 July 2020); NaT -> NaN."""
    year = d.dt.year.to_numpy(dtype=float)
    day = d.dt.dayofyear.to_numpy(dtype=float) - 1.0
    leap = d.dt.is_leap_year.to_numpy()
    out = year + day / np.where(leap, 366.0, 365.0)
    out[d.isna().to_numpy()] = np.nan
    return out


def decimal_year_to_date(x: float) -> pd.Timestamp:
    year = int(np.floor(x))
    days = 366 if pd.Timestamp(year=year, month=1, day=1).is_leap_year else 365
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=round((x - year) * days))


def name_words(name: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(str(name))}


def parse_dates(s: pd.Series) -> np.ndarray | None:
    text = s.dropna().astype(str)
    if text.empty or text.str.match(_DATE_TEXT).mean() < 0.85:
        return None
    clean = s.astype("string").str.replace(
        _QUARTER, lambda m: f"{m.group(1)}-{3 * int(m.group(2)) - 2:02d}-01", regex=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(clean, errors="coerce", format="mixed", utc=True)
    if parsed.notna().sum() < 0.85 * len(text):
        return None
    return dates_to_decimal_years(parsed.dt.tz_localize(None))


def parse_numbers(s: pd.Series) -> np.ndarray | None:
    text = s.dropna().astype(str)
    if text.empty or text.str.match(_NUMBER_TEXT).mean() < 0.9:
        return None
    clean = s.astype("string").str.replace(r"[$€£,%\s]", "", regex=True)
    return pd.to_numeric(clean, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def is_calendar_counter(name: str, x: np.ndarray) -> bool:
    """Integer-valued column whose NAME says calendar (whole words) — years, weeks, waves."""
    words = name_words(name)
    if not words & _TIME_WORDS or words & _NOT_CALENDAR:
        return False
    v = x[np.isfinite(x)]
    if v.size == 0 or np.any(v != np.round(v)):
        return False
    if words & {"year", "years", "yr", "fy"}:
        return bool(v.min() >= 1000 and v.max() <= 2300) or np.unique(v).size <= 200
    distinct = np.unique(v)
    # a counter is dense: most integers between its ends occur
    return bool(distinct.size >= 0.5 * (distinct[-1] - distinct[0] + 1))


def blanks_missing(s: pd.Series) -> pd.Series:
    """Empty text cells as missing values."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return s
    blank = s.map(lambda c: isinstance(c, str) and not c.strip()).fillna(False).astype(bool)
    return s.where(~blank) if blank.any() else s


def yes_no(s: pd.Series) -> np.ndarray | None:
    """Yes/No, true/false and booleans as 1/0 (missing stays missing); None for anything else."""
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=float, na_value=np.nan)
    present = s.dropna()
    if present.empty or pd.api.types.is_numeric_dtype(s):
        return None
    words = {str(v).strip().lower() for v in present.unique()}
    if not (words <= TRUE_WORDS | FALSE_WORDS and words & TRUE_WORDS and words & FALSE_WORDS):
        return None
    return np.array([np.nan if pd.isna(v) else float(str(v).strip().lower() in TRUE_WORDS)
                     for v in s])


def typed_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """``df`` with dates, numbers and yes/no answers as numbers, and what was read as what.

    The second value maps each converted column to "date" (decimal years),
    "number" or "yes/no" (1/0; also for a column coded 1/2, where 2 becomes 1).
    Names, categories and free text stay as they are. Reading a frame twice
    changes nothing.
    """
    out = df.copy()
    read_as: dict[str, str] = {}
    for name in df.columns:
        s = blanks_missing(df[name])
        if pd.api.types.is_datetime64_any_dtype(s):
            stamp = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            out[name], read_as[str(name)] = dates_to_decimal_years(stamp), "date"
        elif (flag := yes_no(s)) is not None:
            out[name], read_as[str(name)] = flag, "yes/no"
        elif pd.api.types.is_numeric_dtype(s):
            if set(pd.unique(s.dropna()).tolist()) == {1, 2}:
                out[name], read_as[str(name)] = s.to_numpy(dtype=float, na_value=np.nan) - 1, "yes/no"
        elif (when := parse_dates(s)) is not None:
            out[name], read_as[str(name)] = when, "date"
        elif (number := parse_numbers(s)) is not None:
            out[name], read_as[str(name)] = number, "number"
    return out, read_as


def read_value(raw: object) -> float:
    """A number or a date ("2022-11-30", "May 2023", "2023Q2") on the scale of the tables."""
    try:
        return float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        when = parse_dates(pd.Series([str(raw)]))
    if when is None or not np.isfinite(when[0]):
        raise ValueError(f"neither a number nor a date: {raw!r}")
    return float(when[0])
