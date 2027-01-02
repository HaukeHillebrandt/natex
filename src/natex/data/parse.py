"""Read dates, numbers and yes/no answers out of ordinary table columns.

Every command reads a table through :func:`typed_frame`, so that "2022-11-30",
"$1,200" and "Yes" mean the same thing everywhere. Dates become decimal years
(2020.5 is 2 July 2020): one numeric scale, slopes per year, no special cases.
What a column is (a clock, a code, an answer) is read from its own values and from whole
words of its name, never from how it goes together with a possible outcome.
"""

from __future__ import annotations

import datetime
import re
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from numbers import Number

import numpy as np
import pandas as pd

from natex.data.levels import AFTER, BEFORE, FEW, join_follow_up, later, level_flags
from natex.words import any_of

TRUE_WORDS = {"yes", "true", "y", "t"}
FALSE_WORDS = {"no", "false", "n", "f"}

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
# Words for a moment, words that may also mean a stretch of time ("training time", "benefit
# days"), and words that make a stretch count from an event ("days since launch").
_YEAR = {"year", "yr", "fy", "decade", "season"}
_STAMP = {"date", "datetime", "timestamp"}
_MOMENT = _YEAR | _STAMP | {
    "semester", "quarter", "qtr", "month", "week", "day", "wave", "round", "visit"}
_STRETCH = {
    "time", "t", "period", "periods", "years", "yrs", "quarters", "months", "weeks", "days",
    "waves", "rounds",
}
_TIME = _MOMENT | _STRETCH
_NUMBERED_TIME = {"w", "m", "d", "y", "q", "v", "p", "wk", "mo", "yr"}  # W12, M06, V3
# "after school", "post office" and the product "treated x after" are no periods.
_NO_PERIOD = {"school", "hours", "tax", "office", "graduate", "secondary", "natal", "partum",
              "menopausal", "treated", "treat"}
_SINCE = {"since", "after", "before", "until"}
_POLICY = {  # what the time to treatment leads up to, in each state its own year
    "treat", "treatment", "policy", "reform", "law", "adoption", "intervention", "launch"}
# Words that change nothing about a time: event time, elapsed time; time step, time trend.
_COUNTS = {"calendar", "iso", "epi", "mmwr"}  # years, and three ways to count their weeks
_BEFORE_TIME = _COUNTS | {"event", "rel", "relative", "elapsed", "unix", "decimal"}
_AFTER_TIME = {"elapsed", "step", "point", "trend", "decimal", "frac", "fraction"}
_OVER = {  # hours worked last week, grade in the first year
    "last", "past", "previous", "prior", "this", "each", "every", "first", "second", "third",
    "final",
}
_PARTS = {"month": 12, "mon": 12, "mo": 12, "mth": 12, "mnth": 12, "quarter": 4, "qtr": 4,
          "week": 53, "wk": 53}
_CYCLE = _PARTS | {"semester": 2, "week": 52, "day": 31}  # the last one, counted from 1
_UNITS = {"day", "week", "month", "quarter", "of", "year"}  # nothing else: day, week of year
MONTHLY = 0.05  # years: dates that lie further apart are those of months or longer periods
_SHORT = {"hours", "minutes", "seconds", "hrs", "mins", "secs", "ms"}
_PREPOSITIONS = {"of", "to", "in", "per", "for", "by", "from", "on", "at"}
_NUMBERED = {"id", "index", "idx", "no", "nr", "num", "number"}
# Written as one word: yearqtr, monthindex, timetotreat, mdate. All of it has to be such parts
# and one of them a time, so candidate, monthly and update stay the words that they are.
_IN_ONE_WORD = _TIME - {"t"} | _NUMBERED | _POLICY | _BEFORE_TIME | _AFTER_TIME | {
    "mon", "mo", "wk", "count", "to", "of", "since", "until", "start", "end", "first", "last",
    "open", "close", "entry", "exit", "birth", "built", "pub", "release", "report", "filing",
    "trade", "sale", "data", "cal", "fiscal", "school", "tax", "model", "election", "survey"}
_PARTS_OF_IT = "|".join(sorted(_IN_ONE_WORD, key=lambda w: (-len(w), w))) + "|[a-z](?=date$)"
_PIECE = re.compile(rf"({_PARTS_OF_IT})(?=(?:{_PARTS_OF_IT})*$)")
_ONE_WORD = {"weekday", "weekdays", "weekend", "weekends", "daytime", "today", "monday", "birthday"}
_SPELLED = {"mon": "month", "mo": "month", "wk": "week", "count": "number"}  # inside such words
ID_WORDS = {"id", "ids", "uuid", "index", "idx", "key", "url", "link", "links", "doi", "unnamed"}
# Whole numbers under these words tell things apart: person_id, zip code, state.
_ID = {"id", "ids", "uuid", "iso"}  # and iso3n, the number of a country
_CODE = {
    "code", "codes", "url", "link", "links", "doi", "isbn", "fips", "zip", "zipcode", "postcode",
    "msa", "sic", "naics", "permno", "gvkey", "cusip", "puma", "cbsa", "geoid", "cik", "isin",
    "isonum", "gwno", "icpsr", "npi", "upc", "seqn", "psu",
}
_THING = {
    "state", "county", "country", "region", "province", "district", "municipality", "city", "town",
    "village", "zone", "station", "tract", "precinct", "firm", "company", "store", "shop", "plant",
    "school", "hospital", "clinic", "bank", "branch", "site", "household", "person", "individual",
    "patient", "participant", "respondent", "subject", "subj", "student", "pupil", "teacher",
    "judge", "commune", "canton", "prefecture", "parish", "borough", "metarea", "farm", "hotel",
    "restaurant", "airport", "airline", "carrier", "provider", "establishment", "facility",
    "officer", "user", "customer", "client", "worker", "employee", "player", "team", "product",
    "brand", "sku", "unit", "entity",
}
_KIND = {
    "group", "category", "cat", "type", "kind", "race", "ethnicity", "religion", "nationality",
    "occupation", "occ", "industry", "ind", "sector", "department", "dept", "ward", "division",
    "classroom", "neighborhood", "neighbourhood", "cluster", "stratum", "strata", "block",
    "diagnosis",
}
# What is measured stays a number when a thing or a time follows: income household, age month.
_HOW_MANY = {"n", "num", "number", "count"}
_AMOUNT = _HOW_MANY | {
    "age", "income", "wage", "salary", "price", "cost", "value", "revenue", "profit", "spend",
    "spending", "budget", "debt", "gdp", "population", "pop", "size", "distance", "dist", "km",
    "length", "height", "weight", "score", "grade", "gpa", "rank", "rating", "rate", "ratio",
    "share", "pct", "percent", "total", "sum", "mean", "avg", "average", "median", "max", "min",
    "amount", "volume", "density", "temperature", "temp", "rainfall", "enrollment", "experience",
    "tenure",
}
_ROW = ID_WORDS | {"row", "rownames", "no", "nr", "num", "number"}
_RECORD = {"case", "obs", "observation", "record", "seq", "sequence", "serial"}
_BORN = {
    "birth", "born", "birthday", "birthdate", "birthyear", "birthyr", "dob", "yob", "built",
    "yearbuilt", "yrbuilt", "founded", "founding", "established",
}
# Written as one word: studyid, countyfips, bcode. But grid, paid and opioid are no ids.
_JOINED = re.compile(r"(?!.*(?:aid|oid)$)[a-z]+id|[a-z]+(?:fips?|code|nr)")
_NO_ID = {
    "acid", "amid", "arid", "bid", "covid", "did", "fluid", "grid", "humid", "hybrid", "invalid",
    "kid", "lid", "lipid", "liquid", "mid", "morbid", "pyramid", "rapid", "skid", "solid", "valid",
}
# 99, 98 to 96, 88, 77 and 66, the same with more digits, 6 to 9 alone, and 99.9 or 99.99.
_NO_ANSWER = np.array([6, 7, 8, 9, *(10.0**d - k for d in range(2, 11) for k in (1, 2, 3, 4)),
                       *(c * (10**d - 1) // 9 for d in range(2, 11) for c in (6, 7, 8)),
                       *(10.0**d - k for d in (2, 3, 4) for k in (0.1, 0.01)), 99991231]).round(3)
_NO_DATE = (1900.0, 1970.0, 2099 + 364 / 365)  # 1900-01-01, 1970-01-01 and 2099-12-31
_NO_DAY = (0, "0", "0000-00-00", "0000-00-00 00:00:00")
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_NAMED_PERIODS = {
    "baseline": 0, "pre": 0, "pretest": 0, "midline": 1, "post": 1, "posttest": 1, "endline": 2,
    "followup": 2} | {month[:letters]: i for letters in (3, 4, 9) for i, month in enumerate((
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december"), start=1)}  # march, mar and sept
_SEASONS = {"winter": 1, "spring": 2, "summer": 3, "fall": 4, "autumn": 4}  # their quarter
_SEASON = f"(?P<s>{'|'.join(_SEASONS)})"
_CLOCK_TIME = r"(?:[T ]\d{1,2}:\d{2}.*)?"
_DATE_TEXT = re.compile(
    r"^\s*(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?,?\s+)?(?:"
    rf"\d{{4}}(?:[-/]\d{{1,2}}(?:[-/]\d{{1,2}})?|\.\d{{1,2}}\.\d{{1,2}}){_CLOCK_TIME}"  # 2023-05-04
    rf"|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}{_CLOCK_TIME}"  # 5/4/2023
    r"|\d{1,2}[-/]\d{4}"  # 05/2023
    rf"|{_MONTH}\.?,?[-/\s]+\d{{4}}"  # May 2023, May-2023
    rf"|{_MONTH}\.?\s+\d{{1,2}},?\s+\d{{4}}"  # May 4, 2023
    rf"|\d{{1,2}}\.?[-\s]{_MONTH}\.?,?[-\s]\d{{2,4}}"  # 4 May 2023
    r")\s*$",
    re.IGNORECASE,
)
# Spellings that pandas does not know. A period is read as its first day.
_Y = r"(?P<y>\d{4}|\d{2})"
_PERIODS = [re.compile(rf"\s*(?:{p})\s*", re.IGNORECASE) for p in (
    r"(?P<y>\d{4})[-\s/]?"
    r"(?:q(?:uarter\s)?(?P<q>[1-4])|h(?P<h>[12])|m(?P<m>\d{1,2})|w(?P<w>\d{1,2}))",
    rf"(?:q(?:uarter\s)?(?P<q>[1-4])|h(?P<h>[12]))[-/\s',]*{_Y}",  # Q2 2023, H1'23
    rf"w(?:eek\s)?(?P<w>\d{{1,2}})[-/\s',]+{_Y}",  # Week 12, 2023, but week 104 is none of 2004
    rf"(?:(?P<q>[1-4])q|(?P<h>[12])h)[-/\s']*{_Y}",  # 2Q23
    rf"(?P<b>{_MONTH})\.?\s*[-']\s*(?P<y>\d{{2}})",  # May-23
    # MAY2023, 2023 May
    rf"(?P<b>{_MONTH})(?P<y>\d{{4}})", rf"(?P<y>\d{{4}})[-/\s]*(?P<b>{_MONTH})\.?",
    # 04MAY2023:00:00:00
    rf"(?P<d>\d{{1,2}})(?P<b>{_MONTH})(?P<y>\d{{4}}|\d{{2}})(?:[:\s]\d{{2}}:.*)?",
    r"(?P<m>\d{1,2})\.(?P<y>(?:1[89]|2[01])\d{2})",  # 05.2023
    "(?P<y>\\d{4})\u5e74(?P<m>\\d{1,2})\u6708(?:(?P<d>\\d{1,2})\u65e5)?",
    rf"{_SEASON}[-/\s']*{_Y}", rf"(?P<y>\d{{4}})[-/\s]*{_SEASON}",  # Fall 2010
    rf"[afs]y[-\s']*{_Y}(?:[-/]\d{{2,4}})?",  # FY2023
)]
_SPAN = r"^\s*(\d{4})\s*[-/–]\s*(\d{4}|\d{2})\s*$"  # the season 2023/24
_DAY_ONE = ("1960-01-01", "1970-01-01", "1899-12-30")  # of Stata and SAS, of R, of Excel
_TWO_THEN_YEAR = r"^\s*(?:[a-z]+\.?,?\s+)?(\d{1,2})([-/.])(\d{1,2})[-/.]\d{2,4}"
# 1,200.50 and 12,34,567; then, where commas are decimals, 1.200,50 and 12,5
_NUMBER_TEXT = r"[-+]?(?:(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_DECIMAL_COMMA = r"[-+]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?(?:[eE][-+]?\d+)?"
_THOUSANDS = r"[-+]?[1-9]\d{0,2}\.\d{3}"  # or are these decimals?
_MONEY = r"[$€£¥₹]|\b(?:USD|EUR|GBP|CHF)\b"
_LIMIT = r"^[<>≤≥]=?\s*|\+$"  # <5 and 85+
# 12.3[1], 12.3 (e), 2019 (est.) and 5*, but not 5 (km)
_NOTE = r"(?<=[\d)])(?:\s*(?:\[[^\]]*\]|\((?i:[a-z]|est|prov|prelim|rev)\.?\)|[*†‡§#^]))+$"
_HOURS = r"^(?:(\d+) days? )?(\d{1,3}):([0-5]\d)(?::([0-5]\d(?:\.\d+)?))?(?:\s?([ap])\.?m\.?)?$"
# 1 200 and 1'200, but no phone number 030 555 123
_GAPS = r"^(\D*[1-9]\d{0,2}(?:[\s'’]\d{3})+)(?!\d)"
_WITH_UNIT = (r"^([-+]?[\d.,]*\d[.,]?(?:[eE][-+]?\d+)?)\s*"
              r"((?!(?:st|nd|rd|th)$)[^\W\d_]\D*|[%°]\D*)?$")  # 1st and 2nd are no amounts
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_NOTHING = r"[\W_]*|n\.?/?a\.?|missing|no data|not available|#\S+[!?]"  # .. - * n.a. #DIV/0!
_NEVER = r"(?:never|no|none|not|without)(?: .*)?|untreated"  # since when? a word that says so


def plain_columns(df: pd.DataFrame) -> pd.DataFrame:
    """The table with ordinary columns only.

    Names are texts, a second "x" is "x.1". Categories, intervals and lists become what they
    show, periods their first day and durations a number of days. An index with a name or with
    dates comes first: panels are often kept as ``df.set_index(["state", "year"])``.
    """
    index: dict[object, pd.Index] = {}
    for i, name in enumerate(df.index.names):
        level = df.index.get_level_values(i)
        if name is None and isinstance(level, (pd.DatetimeIndex, pd.PeriodIndex)):
            name = "date"
        if name is not None and name not in df.columns:
            index[name] = level
    if index:
        df = pd.concat([pd.DataFrame(index), df.reset_index(drop=True)], axis=1)
    names: dict[str, None] = {}
    for c in df.columns:
        base = " ".join(map(str, c)) if isinstance(c, tuple) else str(c)
        base = name = re.sub(r"\s*[\r\n]+\s*", " ", base)  # a break would tear headlines apart
        again = 0
        while name in names:
            again += 1
            name = f"{base}.{again}"
        names[name] = None
    out = df.set_axis(list(names), axis=1)
    for name in names:
        s = out[name]
        if isinstance(s.dtype, pd.PeriodDtype):
            out[name] = s.dt.to_timestamp().array
        elif pd.api.types.is_timedelta64_dtype(s):
            out[name] = (s / pd.Timedelta(days=1)).array
        elif isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
            cells = pd.Series(np.asarray(s, dtype=object), index=s.index)
            plain = [issubclass(k, (str, Number, datetime.date))
                     for k in cells.dropna().map(type).unique()]
            if not all(plain):
                cells = cells.map(str, na_action="ignore")
            out[name] = cells.infer_objects() if isinstance(s.dtype, pd.CategoricalDtype) else cells
    return out


def with_columns(df: pd.DataFrame, columns: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """A copy with these columns. ``df.assign(**columns)`` cannot name one "self", and it takes
    longer and longer for hundreds of new ones."""
    df = df.copy(deep=False)
    for name in [name for name in columns if name in df]:
        df[name] = columns[name]
    new = {name: values for name, values in columns.items() if name not in df}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1) if new else df


def dates_to_decimal_years(d: pd.Series) -> np.ndarray:
    """Datetimes -> decimal years (2020.5 = 2 July 2020); NaT and dates for "never" -> NaN."""
    year = d.dt.year.to_numpy(dtype=float)
    day = d.dt.dayofyear.to_numpy(dtype=float) - 1.0
    leap = d.dt.is_leap_year.to_numpy()
    out = year + day / np.where(leap, 366.0, 365.0)
    out[d.isna().to_numpy() | (year < 1000) | (year > 2300)] = np.nan  # 9999-12-31 says never
    told = out[np.isfinite(out) & ~np.isin(out, _NO_DATE)]
    for never in _NO_DATE if told.size else ():
        if np.abs(told - never).min() >= np.ptp(told) > 0:
            out[out == never] = np.nan
    return out


def day_numbers(x: np.ndarray) -> np.ndarray:
    """Decimal years -> whole days since 1 January 1970; NaN stays NaN."""
    known = np.isfinite(x)
    year = np.where(known, np.floor(x + 1e-9), 1970.0)
    start, after = ((year - k).astype("datetime64[Y]").astype("datetime64[D]").astype(float)
                    for k in (1970, 1969))
    return np.where(known, start + np.round((x - year) * (after - start)), np.nan)


def decimal_year_to_date(x: float) -> pd.Timestamp:
    """The nearest day. A twelfth of a year that is no whole day is the first of a month:
    series of months are often written 2005.0, 2005.083, 2005.167."""
    year = int(np.floor(x))
    first = pd.Timestamp(year=year, month=1, day=1)
    day, month = (x - year) * (366 if first.is_leap_year else 365), (x - year) * 12
    if abs(day - round(day)) > 1e-6 and abs(month - round(month)) < 0.01:
        return first + pd.DateOffset(months=round(month))
    return first + pd.Timedelta(days=round(day))


def date_in(x: np.ndarray, date: float) -> float:
    """A date that somebody names, as it stands among the dates ``x`` of a table.

    In a table of months or longer periods a month begins with its own reading. July 2012 is
    2012.5 to whoever writes it as a number, but 1 July is 2012.4973: taken literally, the
    reading of July would lie before July. All other dates stay as they are.
    """
    seen = np.unique(x[np.isfinite(x)])
    if seen.size < 2 or np.median(np.diff(seen)) < MONTHLY or not seen[0] < date < seen[-1] + 0.02:
        return date
    day = decimal_year_to_date(date)
    if day.day > 4:
        return date
    first = float(dates_to_decimal_years(pd.Series([day.replace(day=1)]))[0])
    start = min(first, day.year + (day.month - 1) / 12) - 5e-4  # February may be 2005.083
    inside = seen[(seen >= start) & (seen < date)]
    return float(inside[0]) if inside.size else date


def even_dates(x: np.ndarray) -> np.ndarray:
    """Dates without gaps in ``x`` (decimal years) on an even scale, in years as well.

    A fee that rises by 10 every month does not rise evenly along decimal years, because February
    is short and some years have a day more. Months count if no two dates share one, else days.
    """
    seen, at = np.unique(x, return_inverse=True)
    if seen.size <= 12 * (seen[-1] - seen[0]) + 2:
        days = [decimal_year_to_date(date) for date in seen]
        for months in ([12 * day.year + day.month - 1 for day in days],
                       np.round(12 * seen)):  # 2012.08 is 30 January, and means February
            if np.all(np.diff(months) > 0):
                return np.asarray(months)[at] / 12
    year = np.floor(x).astype(int)
    first, after = ((year - start).astype("datetime64[Y]").astype("datetime64[D]").astype(float)
                    for start in (1970, 1969))
    return (first + (x - year) * (after - first)) / 365.2425


def _words(name: str) -> list[str]:
    """The words of a column name in lower case: "timeToTreat" and "timetotreat" are three."""
    words = []
    for w in _WORD.findall(re.sub("2(?=treat)", " to ", str(name), flags=re.IGNORECASE)):
        w = w.lower()
        parts = [] if w in _TIME | _ONE_WORD else _PIECE.findall(w)
        split = "".join(parts) == w and not _TIME.isdisjoint(parts)
        words += [_SPELLED.get(part, part) for part in parts] if split else [w]
    return words


def name_words(name: str) -> set[str]:
    return set(_words(name))


def name_parts(name: str) -> tuple[list[str], list[str]]:
    """The words of a column name up to a preposition, and the words from there on.

    The last word of the first part says what is measured: the number of patients is a
    number, and sales per store are sales.
    """
    words = _words(name)
    cut = next((i for i, w in enumerate(words) if w in _PREPOSITIONS), len(words))
    return words[:cut], words[cut:]


def _amounts(words: Collection[str]) -> bool:
    """Do these words say how much or how many: an age, a price, hours, visits?"""
    return any(w in _AMOUNT | _SHORT or len(w) > 3 and w[-1] == "s" and w[-2] not in "siu"
               for w in words)


def _others(words: Collection[str]) -> set[str]:
    """The words that neither speak of time nor number something."""
    return {w for w in words if not w.isdigit()} - _TIME - _NUMBERED - _BEFORE_TIME - {"n"}


def _day_first(text: pd.Series) -> bool:
    """Whether 04/05/2023 is 4 May. One answer for the whole column.

    A number above 12 settles it; a number that never changes is the day (the first of
    every month); otherwise dots mean day first (04.05.2023) and other signs month first.
    """
    parts = text.str.extract(_TWO_THEN_YEAR, flags=re.IGNORECASE).dropna()
    one, two = parts[0].astype(int), parts[2].astype(int)
    if parts.empty or (one > 12).any() != (two > 12).any():
        return bool((one > 12).any())
    if (one.nunique() == 1) != (two.nunique() == 1):
        return one.nunique() == 1
    return bool((parts[1] == ".").mean() > 0.5)


def _coded_dates(x: np.ndarray, words: set[str] = frozenset()) -> np.ndarray | None:
    """202305 and 20230504 as decimal years, if every number is such a date; else None.

    111597 (15 November 1997) only where the ``words`` of the column name say that it is a
    date: many zip codes in New York look like that too. The same goes for 20234, a year and
    its quarter, and 202352, a year and its week.
    """
    v = x[np.isfinite(x)]
    if v.size == 0 or np.any(v != np.round(v)):
        return None
    for said, base, letter in (({"quarter", "qtr"}, 10, "Q"), ({"week", "wk"}, 100, "W")):
        if words & said and 1800 * base < v.min() and v.max() < 2201 * base:
            text = pd.Series(x).map(
                lambda c: _first_day(f"{c // base:.0f}{letter}{c % base:.0f}"), na_action="ignore")
            when = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
            if when.notna().sum() == v.size:
                return dates_to_decimal_years(when)
    forms = [(180001, 220012, "%Y%m"), (18000101, 22001231, "%Y%m%d")]
    if words & _STAMP:
        forms += [(10100, 123199, "%m%d%y"), (10100, 311299, "%d%m%y")]
    for low, high, form in forms:
        if low <= v.min() and v.max() <= high:
            digits = "{:06.0f}" if form.endswith("%y") else "{:.0f}"
            text = pd.Series(x).map(digits.format, na_action="ignore")
            when = pd.to_datetime(text, format=form, errors="coerce")
            span = when.dt.year.max() - when.dt.year.min()
            if when.notna().sum() == v.size and (span <= 50 or "y" not in form):
                return dates_to_decimal_years(when)  # else 10775, 10776, ... only count days
    return None


def _counted_dates(x: np.ndarray, words: set[str]) -> np.ndarray | None:
    """1997.11 and 11.1997 for November 1997, 1997.4 for its last quarter, and dates counted in
    days or seconds from some day one.

    That a dozen different numbers of days all lead to the first (or the last) day of a
    month is no accident. Seconds need a name that speaks of a date or a time.
    """
    v = np.unique(x[np.isfinite(x)])
    if v.size < 12:
        return None
    month = np.round(100 * v)
    if 1800 < v[0] and v[-1] < 2201 and np.abs(100 * v - month).max() < 0.02 and np.all(
            (month % 100 >= 1) & (month % 100 <= 12)):
        return _coded_dates(np.round(100 * x))
    quarter, year = np.round(10 * v), np.round(1e4 * (v % 1))
    if 1800 < v[0] and v[-1] < 2201 and np.abs(10 * v - quarter).max() < 0.01 and set(
            quarter % 10) == {1, 2, 3, 4}:
        return _coded_dates(np.round(10 * x), {"quarter"})
    if 1 <= v[0] and v[-1] < 13 and np.abs(1e4 * v - np.round(1e4 * v)).max() < 1e-4 and np.all(
            (year >= 1800) & (year < 2201)) and np.any(year % 100):
        return _coded_dates(100 * np.round(1e4 * (x % 1)) + np.floor(x))
    if np.any(v != np.round(v)):
        return None
    nat = np.where(np.isfinite(x), x, 0)
    if words & (_STAMP | {"time", "created", "updated", "utc", "unix"}):
        for unit, per in (("s", 1.0), ("ms", 1e3)):
            if 3e8 * per <= v[0] and v[-1] <= 4e9 * per:  # 1979 to 2096
                when = pd.Series(np.datetime64("1970-01-01") + nat.astype(f"timedelta64[{unit}]"))
                return dates_to_decimal_years(when.where(np.isfinite(x)))
    if 3650 <= v[0] and v[-1] < 80_000:
        for first in _DAY_ONE:
            day = np.datetime64(first) + v.astype("timedelta64[D]")
            if any(np.all((day + k).astype("datetime64[M]").astype("datetime64[D]") == day + k)
                   for k in (np.timedelta64(0, "D"), np.timedelta64(1, "D"))):
                when = pd.Series(np.datetime64(first, "s") + nat.astype("timedelta64[D]"))
                return dates_to_decimal_years(when.where(np.isfinite(x)))
    return None


def _first_day(cell: str) -> str:
    """The first day of "Q2 2023", "1H23", "May-23", "2023-W12", "FY2023" or "Fall 2023", which
    is the last quarter, and the day in "04MAY2023"; else as it was, but "4th May" as "4 May".

    Two digits of a year mean 1969 to 2068, as in spreadsheets.
    """
    cell = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", cell)
    found = next((m for p in _PERIODS if (m := p.fullmatch(cell))), None)
    if found is None:
        return cell
    part = {k: v for k, v in found.groupdict().items() if v}
    year = int(part["y"])
    if len(part["y"]) == 2:
        year += 2000 if year < 69 else 1900
    if "w" in part:
        try:
            return str(pd.Timestamp.fromisocalendar(year, int(part["w"]), 1).date())
        except ValueError:  # there is no week 60
            return cell
    if "s" in part:
        part["q"] = _SEASONS[part["s"].lower()]
    month = 3 * int(part["q"]) - 2 if "q" in part else 6 * int(part["h"]) - 5 if "h" in part \
        else int(part.get("m", 1))
    day = int(part.get("d", 1))
    return f"{part['b'][:3]} {day} {year}" if "b" in part else f"{year}-{month:02d}-{day:02d}"


def _one_way(text: pd.Series) -> pd.Series:
    """Spellings that only the whole column explains, in another one: "2023:2" as "2023Q2", but
    as "2023M2" if there is a 5, too, and "Mar 18" as "Mar-18" if 18 is a year, for it comes with
    many months, and so does 19. Numbers from 1 to 28 or more are the days of the months."""
    if text.str.fullmatch(r"\s*\d{4}:\d{1,2}\s*").mean() > 0.85:
        quarters = text.str.fullmatch(r"\s*\d{4}:[1-4]\s*").all()
        return text.str.replace(":", "Q" if quarters else "M")
    parts = text.str.extract(rf"(?i)^\s*({_MONTH})\.?\s*(\d{{2}})\s*$").dropna()
    months = parts.groupby(parts[1].astype(int))[0].nunique()
    days = months.size > 0 and months.index.min() == 1 and months.index.max() >= 28
    if len(parts) > 0.85 * len(text) and np.ptp(months.index) == months.size - 1 > 0 \
            and months.median() >= 6 and not days:
        return text.str.replace(r"(?<=[^\W\d])\.?\s*(\d\d)\s*$", r"-\1", regex=True)
    return text


def _seasons(text: pd.Series) -> bool:
    """Whether 2010/11, 2010-11 and 2010-2011 are seasons that end in the next year, or
    2001-2003 is a period of up to ten years.

    2010-11 may also be November 2010, but then other months of the same year come up too.
    """
    ends = text.str.extract(_SPAN)
    if ends.isna().any(axis=None):
        return False
    first, digits = ends[0].astype(int), ends[1].str.len()
    years = (ends[1].astype(int) - first) % 10**digits
    return bool(first.nunique() >= 2 and years.between(1, digits.map({2: 1, 4: 10})).all())


def parse_dates(s: pd.Series, day_first: bool | None = None) -> np.ndarray | None:
    """A column of dates, as text or as numbers like 202305, in decimal years; else None.

    Only one number in eight ends in a valid month, so three different ones that all do
    are no accident. ``day_first`` says what 04/05/2023 is, if the column need not tell
    (:func:`_day_first`).
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return None if s.isna().all() else dates_to_decimal_years(s)
    s = s.mask(s.isin(_NO_DAY))
    if s.isna().all():
        return None
    numeric = pd.api.types.is_numeric_dtype(s)
    clean = s if numeric else s.where(s.isna(), s.astype(str))
    if not numeric:
        known = clean.notna().to_numpy()
        clean[known] = _one_way(clean[known]).to_numpy()
        clean = clean.map({c: _first_day(c) for c in clean.dropna().unique()})
        if _seasons(clean.dropna()):
            clean = clean.str.strip().str[:4] + "-01-01"
    text = clean.dropna().astype(str)
    if numeric or text.empty or text.str.match(_DATE_TEXT).mean() < 0.85:
        x = s.to_numpy(dtype=float, na_value=np.nan) if numeric else parse_numbers(s)
        if x is None or np.unique(x[np.isfinite(x)]).size < 3:
            return None
        words = name_words(s.name)
        when = _coded_dates(x, words)
        return _counted_dates(x, words) if when is None else when
    day_first = _day_first(text) if day_first is None else day_first
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(clean, errors="coerce", format="mixed", utc=True,
                                dayfirst=day_first)
        if day_first and (year := clean.str.match(r"\s*\d{4}").fillna(False).astype(bool)).any():
            parsed[year] = pd.to_datetime(clean[year], errors="coerce", format="mixed", utc=True)
    if parsed.notna().sum() < 0.85 * len(text):
        return None
    return dates_to_decimal_years(parsed.dt.tz_localize(None))


def _bare(s: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """The numbers in a column of texts without what stands around them, and their factors.

    A currency goes, and so do notes such as [1], (e) or *. (1,200) is negative, 1 200 and
    1'200 are one number, and "<5" and "85+" count as the limit. A unit goes if all cells have
    the same one ("36 months"), while k, M and million are factors. Other cells become missing.
    """
    text = s.astype("string").reset_index(drop=True).str.replace(_MONEY, "", regex=True).str.strip()
    factor, unit = np.ones(len(text)), text.where(text.isna(), "")
    odd = ~text.str.fullmatch(f"{_NUMBER_TEXT}|{_DECIMAL_COMMA}").fillna(True).to_numpy(dtype=bool)
    if odd.any():
        cells = text[odd].str.replace("[\u2212\u2013](?=[\\d.])", "-", regex=True)
        limit = cells.str.replace(_NOTE, "", regex=True).str.replace(_LIMIT, "", regex=True)
        if limit.nunique() >= 0.8 * cells.nunique():  # but <50 and 50+ are two groups
            cells = limit
        cells = cells.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        cells = cells.str.replace(_GAPS, lambda m: re.sub(r"[\s'’]", "", m[1]), regex=True)
        parts = cells.str.extract(_WITH_UNIT)
        text[odd] = parts[0]
        unit[odd] = parts[1].fillna("").str.lower().str.strip(" .").str.replace(
            r"(?<=\w{3})s$", "", regex=True)
        kinds = unit[text.notna()].value_counts().index
        named = [u for u in kinds if u]
        if (
            set(named) <= set(_SCALE)
            and len(kinds) > 1
            and (len(named) > 1 or named[0] not in "mb")
        ):
            factor = unit.map(_SCALE).fillna(1.0).to_numpy(dtype=float)
        else:
            text = text.where(unit.isin(["", *named[:1]]))
    return text, factor


def _comma(text: pd.Series) -> str | None:
    """What a comma does in a column of numbers: it "groups" thousands, marks "decimals", and
    then a point can group, or "either" (2,000 and 1.231). None when the texts are not numbers."""
    if text.empty:
        return None
    groups, decimals = (text.str.fullmatch(p).fillna(False).to_numpy(dtype=bool)
                        for p in (_NUMBER_TEXT, _DECIMAL_COMMA))
    if min(groups.mean(), decimals.mean()) < 0.9:
        return "groups" if groups.mean() >= 0.9 else "decimals" if decimals.mean() >= 0.9 else None
    point = text.str.contains(".", regex=False).fillna(False).to_numpy(dtype=bool)
    if text.str.match(r"[-+]?0+,\d").any() or (point & decimals & ~groups).any():
        return "decimals"  # 0,072 groups no thousands, and 1.231.000 has no decimals
    if text.str.match(r"[-+]?0+\.\d").any() or (point & groups & ~decimals).any():
        return "groups"  # 0.072 and 12.5
    return "either" if text.str.contains("[.,]").any() else "groups"


def unclear_point(s: pd.Series) -> bool:
    """Whether the column has 1.231 (or 1,231?) and otherwise only whole numbers below 1,000."""
    text = _bare(s.dropna())[0].dropna()
    point = text.str.contains(".", regex=False).astype(bool)
    return bool(point.any() and text[point].str.fullmatch(_THOUSANDS).all()
                and text[~point].str.fullmatch(r"[-+]?\d{1,3}").all())


def comma_says(df: pd.DataFrame) -> set[str | None]:
    """What the columns of a table say about the comma, see :func:`_comma`."""
    said = set()
    for name in df.columns:
        s = df[name]
        if pd.api.types.is_float_dtype(s):
            x = s.to_numpy(dtype=float, na_value=np.nan)
            said |= {"groups"} if np.any(x[np.isfinite(x)] % 1) else set()
        elif pd.api.types.is_string_dtype(s) or s.dtype == object:
            text = s.dropna().astype("string")
            said.add(_comma(_bare(text[text.str.contains(r"\d[.,]\d", regex=True)])[0]))
    return said


def decimal_comma(df: pd.DataFrame) -> bool:
    """Does a comma mark decimals in this table?

    One column can leave it open: 2,000 is two thousand, or two, and 1.231 may be 1,231. A column
    of 0,072 or 12,5 next to it settles it, unless other columns are written with a decimal point.
    """
    return "decimals" in (said := comma_says(df)) and "groups" not in said


def _numbered_periods(s: pd.Series) -> np.ndarray | None:
    """"Wave 2", "Week -4", "3rd round", "T1" or "follow-up 1" as the number, March as 3, and
    "baseline" as 0, also before plain numbers, if the name of the column speaks of time and
    all cells are written alike; else None. Of two periods that are only before and after
    (:func:`natex.data.levels.later`) none has a number.
    """
    if _time_words(s.name) is None:
        return None
    text = s.astype("string").str.strip(" .").str.lower().map(join_follow_up, na_action="ignore")
    if later(text.dropna().unique()) is not None:
        return None
    text = text.str.replace(r"^([-+]?\d+)(?:st|nd|rd|th)?[\s-]*([a-z]+)$", r"\2 \1", regex=True)
    named = text.map(_NAMED_PERIODS).astype(float)
    if named.notna().any():
        text = text.str.replace(r"^[-+]?\d{1,3}$", r"t \g<0>", regex=True)  # baseline, 6, 12
    parts = text[named.isna() & text.notna()].str.extract(
        r"^([a-z]+)([\s_.]*)([-+]?)(\s*)(\d{1,4})$")
    words = set(parts[0].dropna())
    if parts[0].isna().any() or len(words) > 1 or words and named.max() > 0 or (
            not words <= _TIME | _NUMBERED_TIME | {"followup"}):
        return None
    dash = parts[2] == "-"  # wave-2 and wave - 2, but week -4, and T-1 beside T1
    minus = dash & ((parts[1] != "") & (parts[3] == "") | (not dash.all()))
    named[parts.index] = parts[4].astype(float).where(~minus, -parts[4].astype(float))
    return named.to_numpy()


def _hours(s: pd.Series) -> np.ndarray | None:
    """14:35, 2:35 PM, 3:59:58 and "1 days 02:30:00" in hours, if nearly all cells are such
    times; else None.

    Beside 1:02:03, 59:58 is 59 minutes. A game can end 25:23, so without seconds hours after
    23 need minutes after 29.
    """
    parts = s.astype("string").str.strip().str.lower().str.extract(_HOURS)
    days, first, second, third = parts[[0, 1, 2, 3]].astype(float).to_numpy().T
    known, exact = np.isfinite(first), np.isfinite(third)
    if known.sum() < 0.9 * s.notna().sum() or (
            not exact.any() and np.nanmax(first) > 23 and np.nanmax(second) < 30):
        return None
    x = first + second / 60 + np.nan_to_num(third) / 3600
    noon = parts[4].map({"a": 0.0, "p": 12.0}).to_numpy(dtype=float)  # 12:05 a.m. is 0:05
    x = np.where(np.isfinite(noon), x % 12 + noon, np.where(exact.any() & ~exact, x / 60, x))
    return x + 24 * np.nan_to_num(days)


def _with_a_point(text: pd.Series, comma: bool) -> pd.Series:
    """Numbers without what stands between thousands; ``comma`` says that it marks decimals."""
    if comma:
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return text.str.replace(",", "", regex=False)


def parse_numbers(s: pd.Series, comma: bool = False) -> np.ndarray | None:
    """"$1,200", "12%", "12,5", "36 months", "14:35" (in hours) and "wave 2" as numbers, if
    nearly every cell is one; else None.

    ``comma`` says that a comma marks decimals in the whole table (:func:`decimal_comma`);
    without it 2,000 is two thousand. 12.5 is no thousand even where a comma marks decimals.
    """
    if s.isna().all():
        return None
    if (periods := _numbered_periods(s)) is not None:
        return periods
    if s.dropna().astype("string").str.contains(r"\d").mean() < 0.9:
        return None
    if (hours := _hours(s)) is not None:
        return hours
    text, factor = _bare(s)
    read = _comma(text[s.notna().to_numpy()])
    if read is None:
        return None
    comma = read == "decimals" or read == "either" and comma
    usual, rare = (_DECIMAL_COMMA, _NUMBER_TEXT) if comma else (_NUMBER_TEXT, _DECIMAL_COMMA)
    odd = (text.str.fullmatch(rare) & ~text.str.fullmatch(usual)).fillna(False).astype(bool)
    text = _with_a_point(text, comma).mask(odd, _with_a_point(text, not comma))
    x = pd.to_numeric(text, errors="coerce").to_numpy(dtype=float, na_value=np.nan) * factor
    return np.where(_no_answer(s.name, x), np.nan, x)


def _time_words(name: str) -> str | None:
    """How a column name speaks of time, read as whole words; None when it does not.

    "stamp" (start date), "year" (birth year), "count" (week, survey wave, time), "several"
    (weeks, elapsed time), "since" (days since launch), "until" (time to treatment), "part"
    (year built: a year among other words), "place" (birth month) or "amount" (sales month).
    The last word before a preposition says what is measured: a birth month is a month, but
    month sales are sales; and the time to failure, benefit days, years of education, hours
    worked last week or the time since one's own last visit are lengths of time or amounts,
    which are measurements.
    """
    words, rest = name_parts(name)
    said = name_words(name)
    if _SINCE & said and said & (_TIME | _SHORT):
        lead = words[:next(i for i, w in enumerate([*words, *rest]) if w in _SINCE)]
        return None if _others(lead) - _SHORT or said & (_BORN | {"last"}) else "since"
    if len(words) > 1 and words[-1] in _SHORT and words[-2] in {"time", "t"}:
        words.pop()  # time (hours)
    numbered, head = set(words) & _NUMBERED, [w for w in words if w not in _NUMBERED]
    while head and head[-1] in _AFTER_TIME:
        head.pop()
    if head and rest == ["of", "year"] and head[-1] in _CYCLE:  # day of year
        return "count"
    if head and head[-1] in _STRETCH and rest[:1] == ["to"] and _POLICY & set(rest):
        return None if _others(head) else "until"
    rest = set(rest)
    if not head or rest & _TIME or {"visit", "id"} <= said:  # day of week, year to date
        return None
    if head[-1] in _STRETCH:
        if _others(head) or rest or numbered and head[-1].endswith("s"):
            return None
        lasts = head[-1] not in {"time", "t", "period"} or "elapsed" in said
        return "several" if lasts else "count"
    if head[-1] in _MOMENT:
        if head[-1] in _STAMP:
            return "stamp"
        if _amounts(words[:-1]) or len(head) > 2 and head[-2] in _OVER:
            return "amount"
        return "year" if head[-1] in _YEAR else "place" if _others(head) else "count"
    return "part" if set(head) & _YEAR else None


def are_dates(x: np.ndarray) -> bool:
    """Decimal years that all stand for a day of the calendar: dates read earlier."""
    v = x[np.isfinite(x)]
    if v.size == 0 or v.min() < 1500 or v.max() >= 2300:
        return False
    year = np.floor(v)
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    day = (v - year) * np.where(leap, 366.0, 365.0)
    return bool(np.any(v != year) and np.all(np.abs(day - np.round(day)) < 1e-6))


def _counts(v: np.ndarray) -> bool:
    """Even steps (1, 2, 3 or 0.5, 1.0, 1.5), most of which occur."""
    u = np.unique(v)
    if u.size < 2:
        return False
    steps = np.diff(u) / np.diff(u).min()
    return bool(np.all(np.abs(steps - np.round(steps)) < 0.05) and u.size > 0.5 * steps.sum())


def _evenly(v: np.ndarray, than: Callable = np.median) -> bool:
    """No value more than four times as often as the usual one (or, with ``np.min``, than the
    rarest one), as in periods in which the same units are seen."""
    n = np.unique(v, return_counts=True)[1]
    return bool(n.max() <= 4 * than(n))


def _in_order(v: np.ndarray) -> bool:
    """One row after the other: every value later (or every value earlier) than the last."""
    step = np.diff(v)
    return v.size >= 5 and bool(np.all(step > 0) or np.all(step < 0))


def is_calendar_counter(name: str, x: np.ndarray) -> bool:
    """Whether a column of numbers is a clock: dates, years, weeks, waves, days since an event.

    Name and values must agree. The name is read as whole words (:func:`_time_words`), so
    "candidate" and "sentiment" say nothing about time; the values have to count on or
    lie in the calendar, so a score called t_1 or weeks_z stays a score, and a sales month is
    a month only if it runs from 1 to 12. Two kinds of values need no name: decimal years that
    are whole days, and years of the 20th and 21st century that follow each other and repeat.
    """
    v = x[np.isfinite(x)]
    if v.size == 0:
        return False
    if are_dates(v):
        return True
    said, words, u = _time_words(name), name_words(name), np.unique(v)
    whole = bool(np.all(v == np.round(v)))
    if said is None:
        if not whole or u[0] < 1900 or u[-1] > 2035 or _amounts(words) or is_code(name, v):
            return False
        if u.size < 5:  # two waves of a survey, in 1992 and 1993
            return bool(u.size > 1 and v.size >= 10 * u.size and np.diff(u).max() <= 10)
        return _counts(v) and (v.size >= 2 * u.size or _in_order(v))
    if set(u) <= {0.0, 1.0}:  # before and after; "T", "visit", "season", "first year": answers
        return words <= _TIME | _NUMBERED and not (
            words <= {"t", "visit", "season"} or {"year", "round"} <= words)
    cycle = next((_CYCLE[w] for w in reversed(name_parts(name)[0]) if w in _CYCLE), 0)
    if said == "amount":
        return whole and bool(
            u[0] == 1 and cycle <= u[-1] <= 1.02 * cycle and u.size >= 0.9 * cycle if cycle
            else u[0] >= 1800 and u[-1] <= 2100)
    calendar = said in ("year", "stamp", "part") or bool(words & {"years", "yrs"})
    if calendar and u[0] >= 1000 and u[-1] <= 2300:
        return whole or said != "part"
    if said == "year" and whole and u[0] >= 50 and u[-1] <= 99:  # 92, 95 and 99
        return True
    if whole and (said in ("since", "stamp") or words <= _UNITS):
        return True
    around = whole and u[0] < 0 <= u[-1]
    if said == "until":  # how long somebody waited for a treatment is never below 0
        return around
    if around and words & {"event", "rel", "relative"}:  # -1000 in states without the event
        return True
    if said == "several" and not _evenly(v, np.min):  # weeks worked, years in office: lengths
        return False
    if said == "place" and cycle and u[0] > 1 and u[-1] > 1.02 * cycle:  # power (per) day: 20 to 45
        return False
    if (
        said in ("count", "several")
        and whole
        and 5 * u.size <= v.size
        and u.size <= 20
        and _evenly(v)
    ):
        return True  # visits in weeks 0, 4, 24 and 52
    return said != "part" and (_counts(v) or _in_order(v))


def tells_age(name: str) -> bool:
    """Whether a clock under this name is a date of birth, or the year a house was built. It
    says how old a row is and not when it was observed, so a rule can start there."""
    return not _BORN.isdisjoint(name_words(name))


def one_is_later(name: str) -> bool | None:
    """What 1 means in a yes/no column that tells two periods apart: the later one for "post",
    "after 2010", "pre_post" and "wave 2", the earlier one for "pre", "baseline" and "wave 1".
    None for all other columns, such as "part time", "after school" and "treated x after"."""
    said = name_words(join_follow_up(str(name)))
    number = {w for w in said if w.isdigit()}
    words = said - number
    if words & _NO_PERIOD:
        return None
    if words & (AFTER - {"posttest"}):
        return True
    if words & (BEFORE - {"prior", "pretest"}):
        return False if words <= BEFORE | _TIME | {"treatment", "policy", "reform"} else None
    clock = bool(words) and is_calendar_counter(" ".join(words), np.array([0.0, 1.0]))
    return number != {"1"} if clock else None


def is_code(name: str, x: np.ndarray) -> bool:
    """Whether a column of numbers names things: person_id 1007, state 36, numbered rows.

    A code measures nothing, so nothing can jump along it and it is no outcome either.
    The last word of the name decides, so patient_age and class_size are measured, and so is
    age_patient, since an age comes first. An "index" is a code only where it numbers the
    rows; a price index is not. A period is a clock even if it is called time_id, and a column
    of 0 and 1 is an answer.
    """
    v = x[np.isfinite(x)]
    if np.any(v != np.round(v)) or set(np.unique(v)) <= {0.0, 1.0}:
        return False
    if re.fullmatch(r"X?[.\d]*", str(name)):  # R calls the numbers of the rows X, X1 or ...1
        return np.array_equal(v, np.arange(1.0, v.size + 1))
    words, rest = name_parts(name)
    words = [w for w in words if not w.isdigit()]
    if not words or words[0] in _HOW_MANY and len(words) > 1:
        return False
    if _time_words(name) is not None and is_calendar_counter(name, v):
        return False
    if len(words) > 1 and words[-1] in {"no", "nr"} and words[-2] in _THING:  # village_no
        return True
    if _ID & set(words) or words[-1] in _CODE | _KIND:
        return True
    if words[-1] in _THING:
        return not _amounts([w for w in words[:-1] if w != "sales"])  # a sales region is a region
    if _JOINED.fullmatch(words[-1]) and words[-1] not in _NO_ID:
        return v.min() >= 0 and np.unique(v).size > 12  # and not a number of young kids
    if rest or not (_ROW | _RECORD) & set(words):
        return False  # the number of patients is a number
    values, count = np.unique(v, return_counts=True)
    if values.size < v.size:  # row numbers never repeat; person 13 comes up once per year
        return set(words) <= {"no", "nr"} and values.size >= 10 and np.mean(
            count == np.median(count)) >= 0.9
    return set(words) <= _ROW or float(np.ptp(v)) < 1.5 * v.size


def counts_rows(x: np.ndarray) -> bool:
    """Whether a column numbers the rows, or equal blocks of rows, in the order of the table.

    A table sorted by its outcome rises from row to row as well, but not in such even steps.
    """
    if not np.all(np.isfinite(x)) or np.any(x != np.round(x)) or np.any(np.diff(x) < 0):
        return False
    values, count = np.unique(x, return_counts=True)
    return bool(values.size > 1 and np.ptp(values) < 1.5 * values.size
                and np.mean(count == np.median(count)) >= 0.9)


def is_unit_number(name: str, x: np.ndarray) -> bool:
    """Whether the numbers of a panel's unit only tell the units apart.

    City 7 is no more than city 6, so nothing can jump along such numbers. They start at 0
    or 1 or have uneven gaps. Ages or distances, which can also be the units of a panel, are
    named after what they measure or come in even steps from elsewhere.
    """
    words, u = name_words(name), np.unique(x[np.isfinite(x)])
    counted = u[0] in (0, 1) and u.size >= 0.6 * (u[-1] - u[0] + 1)
    return bool(words & ID_WORDS or (counted or not _counts(u)) and not _amounts(words))


def code_text(x: np.ndarray) -> pd.Series:
    """Codes as the names they are: 36.0 -> "36"."""
    return pd.Series(x, dtype=object).map("{:.0f}".format, na_action="ignore")


def _no_answer(name: str, x: np.ndarray) -> np.ndarray:
    """Rows in which a number means "no answer": -999 in a column of wages, 99 beside 0 to 20
    years of school, 7 and 9 beside 1 (yes) and 2 (no).

    Such numbers look like it (:data:`_NO_ANSWER`, or -1 to -9), stand in three rows or more and
    lie far outside all others: by three times their range, or half of it for 9999 and more.
    Where nothing else is below 0 even -99 is far enough, but -1 to -9 may belong to the answers
    (:func:`_below_zero`), and so may 6 to 9 above a scale from 0 or 1 to at most 7
    (:func:`_whole_scale`). One row will do for -999 below 0, or 999 at ten times the range.
    Equal numbers in rows that follow each other count once, for they may come from one home.
    Codes that name things have no such numbers, and weeks or waves none of one digit.
    """
    seen = x[np.isfinite(x)]
    change = np.diff(seen)
    if change.min(initial=0) < 0 < change.max(initial=0):  # else the table is sorted by it
        seen = seen[np.append(True, change != 0)]
    v, count = np.unique(seen, return_counts=True)
    small = (v < 0) & (v > -10) & (v % 1 == 0)
    looks = small | np.isin(np.abs(v).round(3), _NO_ANSWER)
    if looks.all() or not looks.any() or is_code(name, x):
        return np.zeros(x.size, dtype=bool)
    low, high = min(v[~looks][0], v[v > 0].min(initial=np.inf)), v[~looks][-1]
    timed = low < 100 and _time_words(name) is not None  # weeks 0, 1, 2, 9, but no year -9

    def far(u: float) -> bool:
        if 0 < u < 10:
            return not timed and _whole_scale(u, v, count, low, high)
        return max(u - high, low - u) >= (3 if abs(u) < 1000 else 0.5) * (high - low) > 0

    for u in v[v > high]:
        if far(u):
            break
        high = u  # 99 after 98: one more answer
    inside = (v >= low) & (v <= high)
    if (
        low >= 0
        and small.any()
        and (
            timed or not _below_zero(-v[small][::-1], count[small][::-1], v[inside], count[inside])
        )
    ):
        low = v[small][0]
    for u in v[v < low][::-1] if low < 0 else ():
        if far(u):
            break
        low = u
    gap = np.maximum(v - high, low - v)
    sure = (np.abs(v) >= 100) & ((gap >= 10 * (high - low)) | (v < 0) & (low >= 0))
    return np.isin(x, v[(gap > 0) & (sure | (count[gap > 0].sum() >= 3))])


def _whole_scale(u: float, v: np.ndarray, count: np.ndarray, low: float, high: float) -> bool:
    """Do 6 to 9, from ``u`` on, mean "no answer" above the answers ``low`` to ``high``?

    Yes, if these are all numbers from 0 or 1 to at most 7, and if so many rows lie on both sides
    of the gap that it is no accident. If only one number is missing, as 6 between 5 and 7, there
    have to be two such numbers.
    """
    scale, codes = v[(v >= low) & (v <= high)], v > high
    rows = np.sqrt(float(count[v == high].sum() * count[codes].sum()))
    return low in (0, 1) and low < high <= 7 and (u - high - 1) * rows >= 25 and (
        u - high > 2 or codes.sum() > 1) and np.array_equal(scale, np.arange(low, high + 1))


def _below_zero(codes: np.ndarray, often: np.ndarray, v: np.ndarray, count: np.ndarray) -> bool:
    """Do -1 to -9 (here ``codes`` 1 to 9) mean "no answer" beside the answers ``v`` >= 0?

    Yes, if two or more numbers are missing between them, though many rows lie on both sides and
    the answers have no such gap or are much rarer each (-9 beside 0 to 10, or beside wages). Or
    if only one is missing, below a short scale without a gap (-1 beside 1 to 4). Or if they are
    five times as frequent as the usual number from 1 to 9 in a column that goes beyond 10. Or if
    the last of them is far away, some between are missing and it is no rarer than -1 (-1, -2 and
    -4 beside 0 and 1). -2 to 2 are answers, and so is what most rows have.
    """
    if often.sum() < 3 or often.sum() > count.sum() or v.size == 1 or np.array_equal(codes, v):
        return False
    step = np.diff(v).min()
    whole = v.size == round((v[-1] - v[0]) / step) + 1
    gap = v[0] + codes[0] - step
    beside = count[v < v[0] + gap].sum()  # as far above the lowest answer as the gap is wide
    if gap >= 2 * step and often.sum() * beside >= 100 and (
            whole or often.mean() >= 3 * np.median(count)):
        return True
    if gap >= step and whole and v[-1] <= 10 and 3 * often.mean() <= count.mean():
        return True
    if v[-1] > 10:
        near = (v > 0) & (v < 10)
        usual = 0 if step >= 100 else np.median(count[near if near.any() else v > 0])
        return bool(often.mean() >= max(3, 5 * usual))
    return codes[-1] >= 3 * v[-1] and codes.size < codes[-1] and often[-1] >= max(5, often[0])


def _codes_alone(name: str, x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Numbers that could mean "no answer" in this column, and whether others are missing between
    them and the answers: one of -1 to -9 or -99 as the only number below 0, or 97 to 99 (997 ...)
    far above all others. Week -1 and week 99 are weeks."""
    x, none = x[np.isfinite(x)], (np.zeros(0), False)
    under = x[x < 0]
    if under.size and under.min() == (u := under.max()):
        codes = np.array([u]) if u in range(-9, 0) or -u in _NO_ANSWER else none[0]
    elif x.size and not under.size and x.max() > 90:
        codes = np.unique(x[(x > 90) & np.isin(x, _NO_ANSWER)])
    else:
        return none
    v = np.unique(x[~np.isin(x, codes)]) if codes.size else none[0]
    if v.size == 0 or v[0] < 100 and _time_words(name) is not None:
        return none
    if codes[0] > 0:
        return (codes, True) if codes[0] - v[-1] >= 3 * np.ptp(v) else none
    return codes, v.size > 1 and v[0] - codes[0] >= 2 * np.diff(v).min()


def without_codes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The table without the numbers that mean "no answer" in many of its columns, and a note.

    Beside 0 and 1 a rare -1 may be a vote against. One column cannot tell (:func:`_no_answer`),
    but the table can. -1 has to be the only number below 0 in five columns or more, and in a tenth
    of those with numbers. In three quarters of them it has to be rare (a tenth of the rows at
    most), and in a quarter it has to stand beside 1 and 2, without a 0. Then it is no answer
    wherever it is rare, also beside 0 and 1.
    """
    found: dict[float, list[tuple[str, bool, bool]]] = {}
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    for c in numeric:
        x = df[c].to_numpy(dtype=float, na_value=np.nan)
        codes, gap = _codes_alone(c, x)
        for u in codes:
            found.setdefault(float(u), []).append((c, np.mean(x[np.isfinite(x)] == u) <= 0.1, gap))
    notes = []
    for u, where in found.items():
        rare = [c for c, seldom, _ in where if seldom]
        if len(where) < max(5, len(numeric) / 10) or len(rare) < 0.75 * len(where) or (
                sum(gap for *_, gap in where) < max(3, len(where) / 4)):
            continue
        df = with_columns(df, {c: df[c].where(df[c] != u) for c in rare})
        others = "no other number there is below 0" if u < 0 else "all others there are far smaller"
        named = f"{', '.join(rare[:3])} and {len(rare) - 3} more"  # of five, one may be left out
        notes.append(f"read as no answer: {u:g} in {len(rare)} columns ({named}); {others}")
    return df, notes


def no_value(cell: str) -> bool:
    """Whether a cell says that there is no value: an empty one, "..", "-" or "n.a."."""
    return re.fullmatch(_NOTHING, cell.strip(), re.IGNORECASE) is not None


def blanks_missing(s: pd.Series) -> pd.Series:
    """Cells that hold no value as missing: empty ones, "..", "-", "*", "n.a." or "missing".

    Up to five words, such as "unknown" and "refused", are missing beside more than five dates,
    and beside numbers if they stand in at most half of the cells. Signs that are the answers
    stay: + and -, or * and **.
    """
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        x = s.to_numpy(dtype=float, na_value=np.nan)
        none = _no_answer(s.name, x) | np.isinf(x)  # pandas writes inf for growth from zero
        return s.where(~none) if none.any() else s
    text = s.astype("string").str.strip()
    there = text.notna().to_numpy()
    none = text.str.fullmatch(_NOTHING, case=False).fillna(False).to_numpy(dtype=bool)
    if text[there & ~none].nunique() < 2:
        none = (text == "").fillna(False).to_numpy(dtype=bool)
    s = s.where(~none) if none.any() else s
    word = there & ~none & ~text.str.contains(r"\d").fillna(False).to_numpy(dtype=bool)
    told = there & ~none & ~word
    if word.any() and text[word].nunique() <= 5 and text[told].nunique() > 5:
        period = text.str.lower().isin(_NAMED_PERIODS).to_numpy(dtype=bool)
        if _numbered_periods(s.where(~word | period)) is not None:  # baseline, week 1, week 2
            return s.where(~word | period)
        rest = s.where(~word)
        if dates_among_words(s) is not None or (
                word.sum() <= told.sum() and parse_numbers(rest) is not None):
            return rest
    return s


def dates_among_words(s: pd.Series) -> np.ndarray | None:
    """"2005", "2008" and "never" as numbers, dates as decimal years, and words as NaN.

    None if there are more than five words, or numbers that are no years. Several dates without a
    word among them are nothing for this function either: :func:`parse_dates` reads those.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return dates_to_decimal_years(s)
    text = s.astype("string").str.strip()
    told = text.str.contains(r"\d").fillna(False).to_numpy(dtype=bool)
    words = text[~told].nunique()
    if not told.any() or words > 5 or words == 0 and text.nunique() > 1:
        return None
    if text[told].str.fullmatch(r"(?:1[5-9]|2[0-2])\d\d(?:\.0)?").all():
        return text.where(told).to_numpy(dtype=float, na_value=np.nan)
    return parse_dates(s.where(told))


def same_word(text: object) -> str:
    """What stays the same if a word is written in capitals or with other blanks. AA, Aa and aa
    are three genotypes, though."""
    word = " ".join(str(text).split())
    return word if re.fullmatch(r"(?:(\w)\1)+", word, re.IGNORECASE) else word.casefold()


def one_spelling(s: pd.Series) -> tuple[pd.Series, str]:
    """Every word in a column of texts as most rows spell it, and what was changed.

    "OHIO" and "Ohio " are Ohio: "text ('OHIO' is Ohio, 'Ohio ' is Ohio)".
    """
    codes, texts = pd.factorize(s.astype("string"))
    count = np.bincount(codes[codes >= 0], minlength=len(texts))
    rows: Counter[str] = Counter()
    for t, n in zip(texts, count, strict=True):
        rows[" ".join(t.split())] += int(n)
    usual: dict[str, str] = {}
    for word, _ in rows.most_common():
        usual.setdefault(same_word(word), word)
    words = [usual[same_word(t)] for t in texts]
    if words == list(texts):
        return s, ""
    other = sorted((-n, t, w) for t, n, w in zip(texts, count, words, strict=True) if t != w)
    told = [f"{t!r} is {w}" for _, t, w in other[:3]] + ["..."] * (len(other) > 3)
    cells = np.array([*words, None], dtype=object)[codes]  # an empty cell has the code -1
    return pd.Series(cells, index=s.index, name=s.name, dtype=s.dtype), f"text ({', '.join(told)})"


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


def _part_of_year(s: pd.Series) -> np.ndarray:
    """1 to 12 for months and 1 to 4 for quarters, also when written March, Mar or Q2."""
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float, na_value=np.nan)
    text = s.astype(str).str.strip().str.lower()
    number = pd.to_numeric(text.str.lstrip("q"), errors="coerce")
    return text.str[:3].map(_NAMED_PERIODS).fillna(number).to_numpy(dtype=float)


def first_days(year: np.ndarray, part: np.ndarray, per_year: int) -> pd.Series:
    """The first day of a month, a quarter or a week, of which a year has 12, 4 or at most 53.

    Week 1 begins on the Monday nearest to New Year (ISO), on the Sunday nearest to it (health
    offices in America) or on 1 January. Only some years have a week 53 and these are others
    in every count: in a wrong one it would begin on the day of the next week 1. Weeks that are
    counted from 0 begin with the first Monday; what comes before it is week 0.
    """
    if per_year != 53:
        month = (part - 1) * 12 / per_year + 1
        return pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": 1}))
    first = pd.to_datetime(pd.DataFrame({"year": year, "month": 1, "day": 1}))
    weekday, week = first.dt.weekday, pd.to_timedelta(7 * (part - 1), unit="D")
    if part.min() == 0:
        return (first + pd.to_timedelta(-weekday % 7, unit="D") + week).clip(lower=first)
    distinct = np.unique(np.column_stack([year, part]), axis=0).shape[0]
    for shift in ((3 - weekday) % 7 - 3, (2 - weekday) % 7 - 3, 0 * weekday):
        when = first + pd.to_timedelta(shift, unit="D") + week
        if when.nunique() == distinct:
            break
    return when


def full_years(y: np.ndarray) -> np.ndarray:
    """78 is 1978, and where the years go on from 99 to 0, 3 is 2003. Years that only count from
    the first one on stay as they are."""
    some = np.unique(y[np.isfinite(y)])
    if not some.size or some[0] < 0 or some[-1] > 99 or (some != np.round(some)).any() or (
            some[0] < 10 and some[-1] < 50):
        return y
    between = np.diff(some)
    if some[-1] < 50:
        return y + (2000 if some[-1] <= 35 else 1900)
    if between.size and between.max() > some[0] + 100 - some[-1]:
        return y + np.where(y > some[between.argmax()], 1900, 2000)
    return y + 1900


def joined_clocks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """A year column and its month, quarter or week column as one clock, "year + month", or
    "year + month + day" if there is a column for the day of the month.

    They belong together when the rest of their names agrees (sale_year, sale_month). Weeks are
    those of the year only if they go on to the 52nd: a football season has 17.
    Nothing is made when a column of dates, already in decimal years, has the same years.
    """
    words = {c: name_parts(c)[0] for c in df.columns if not pd.api.types.is_bool_dtype(df[c])}
    words = {c: [w for w in some if w not in _COUNTS | {"no", "nr", "num", "number"}]
             for c, some in words.items()}  # epi_year and week_number are a year and a week
    made: dict[str, np.ndarray] = {}
    for year in [c for c, w in words.items() if w and w[-1] in {"year", "yr", "fy"}]:
        y = full_years(
            pd.to_numeric(df[year], errors="coerce").to_numpy(dtype=float, na_value=np.nan))
        for part in [c for c, w in words.items() if w and w[-1] in _PARTS]:
            name, most = f"{year} + {part}", _PARTS[words[part][-1]]
            if words[part][:-1] != words[year][:-1] or name in df.columns:
                continue
            m = _part_of_year(df[part])
            ok = np.isfinite(y) & np.isfinite(m)
            if (
                np.unique(m[ok]).size < 2
                or not (
                    set(m[ok]) <= set(range(most < 53, most + 1))
                    and set(y[ok]) <= set(range(1700, 2201))
                )
                or most == 53
                and m[ok].max() < 52
            ):
                continue
            dates = [x for c in df if pd.api.types.is_numeric_dtype(df[c])
                     and are_dates(x := df[c].to_numpy(dtype=float, na_value=np.nan))]
            if any(np.mean(np.floor(x)[ok] == y[ok]) > 0.95 for x in dates):
                continue
            when = first_days(y[ok], m[ok], most)
            for day in [c for c, w in words.items() if w and w[-1] == "day" and most == 12
                        and w[:-1] == words[year][:-1] and f"{name} + {c}" not in df.columns]:
                d = pd.to_numeric(df[day], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
                exact = pd.to_datetime(pd.DataFrame({"year": y[ok], "month": m[ok], "day": d[ok]}),
                                       errors="coerce")
                if np.unique(d[ok]).size > 7 and exact.notna().all():  # and no day of the week
                    name, when = f"{name} + {day}", exact
                    break
            made[name] = np.full(len(df), np.nan)
            made[name][ok] = dates_to_decimal_years(when)
    return made


def start_dates(df: pd.DataFrame) -> dict[str, str]:
    """Numbers that say when something starts in each unit -> the yes/no column made from
    them, "first.treat = reached" (see :func:`natex.data.units.started`)."""
    return {str(c): made for c in df.columns if (made := f"{c} = reached") in df.columns
            and pd.api.types.is_numeric_dtype(df[c])}


def clock_parts(df: pd.DataFrame) -> set[str]:
    """Columns that only help to tell the time: a year and its month next to "year + month",
    and the date at which something starts. None is a unit, a group or an outcome."""
    joined = [str(c).split(" + ") for c in df.columns if " + " in str(c)]
    return {*start_dates(df), *(part for parts in joined for part in parts)}


def measured(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """The numbers of a table that has been read: no codes and no yes/no columns."""
    numbers = {str(c): df[c].to_numpy(dtype=float, na_value=np.nan)
               for c in df.columns if pd.api.types.is_numeric_dtype(df[c])}
    return {c: x for c, x in numbers.items()
            if not is_code(c, x) and np.unique(x[np.isfinite(x)]).size > 2}


def typed_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """``df`` with dates, numbers and yes/no answers as numbers, and what was read as what.

    The second value maps each converted column to "date" (decimal years), "number", also with
    the words among them ("number (baseline is 0)"), "yes/no" (1/0), or, for a column with two
    other numbers, to what counts as 1 ("5.05 counts as 1, 4.25 as 0"), unless it counts
    periods or names things. It also says which cells stand for no value ("'..' in gdp" is
    "missing"). Names, categories and free text stay as they are, but a word that is spelled
    in several ways gets the usual one ("text ('OHIO' is Ohio)").

    Columns are added at the end: one clock for a year and a month column ("year + month"), a
    yes/no column for the date at which something starts in each unit ("first.treat = reached",
    see :func:`natex.data.units.started`), and yes/no columns for the frequent values of
    categories ("tier = gold", see :mod:`natex.data.levels`). Reading a frame twice changes
    nothing.
    """
    from natex.data.units import started  # that module imports this one

    df = plain_columns(df)
    out = df.copy()
    read_as: dict[str, str] = {}
    categories: dict[str, pd.Series] = {}
    two_numbers: dict[str, np.ndarray] = {}
    dates: dict[str, np.ndarray] = {}  # 2005, 2008 and "never"
    comma, answers = decimal_comma(df), without_codes(df)[0]
    for name in df.columns:
        s = blanks_missing(answers[name])
        if pd.api.types.is_datetime64_any_dtype(s):
            stamp = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
            out[name], read_as[str(name)] = dates_to_decimal_years(stamp), "date"
            continue
        if (flag := yes_no(s)) is not None:
            out[name], read_as[str(name)] = flag, "yes/no"
            continue
        if (when := parse_dates(s)) is not None:
            out[name], read_as[str(name)] = when, "date"
            continue
        if pd.api.types.is_numeric_dtype(s):
            out[name], x = s, s.to_numpy(dtype=float, na_value=np.nan)
        elif (x := parse_numbers(s, comma)) is not None:
            words = {str(c).strip(): v for c, v in zip(s, x, strict=True) if np.isfinite(v)}
            words = [f"{c} is {v:g}" for c, v in sorted(words.items(), key=lambda w: w[1])
                     if not re.search(r"\d", c)]
            words[1:-1] = words[1:-1] if len(words) < 5 else ["..."]  # January to December
            i = int(np.argmax(np.isfinite(x)))
            if ":" in (cell := str(s.iloc[i]).strip()):  # a time of day
                words = [f"{cell} is {x[i]:.4g}"]
            out[name] = x
            read_as[str(name)] = f"number ({', '.join(words)})" if words else "number"
        elif s.notna().any():
            out[name], spelled = one_spelling(s)
            categories[str(name)] = out[name]
            if spelled and out[name].nunique() < s.nunique():
                read_as[str(name)] = spelled
            if (x := dates_among_words(s)) is not None:
                dates[str(name)] = x
            continue
        else:
            continue
        if is_code(name, x):
            categories[str(name)] = code_text(x)
            continue
        values, count = np.unique(x[np.isfinite(x)], return_counts=True)
        if values.size == 2 and count.min() >= FEW and set(values) != {0.0, 1.0} \
                and not is_calendar_counter(name, x):
            out[name] = np.where(np.isfinite(x), (x == values[1]).astype(float), np.nan)
            read_as[str(name)] = f"{values[1]:g} counts as 1, {values[0]:g} as 0"
            two_numbers[str(name)] = x  # 0 and 2004: never, and since 2004
    for name, clock in joined_clocks(out).items():
        out[name], read_as[name] = clock, "date"
    numbers = with_columns(out, two_numbers | dates)
    starts = started(numbers)
    for column, on in starts.items():  # an empty cell beside one that says "never" is unknown
        if (name := column.removesuffix(" = reached")) in answers:
            never = answers[name].astype("string").str.strip().str.fullmatch(_NEVER, case=False)
            blank = blanks_missing(answers[name]).isna() & ~never.fillna(False).astype(bool)
            if (numbers[name].isna() & ~blank).any():
                starts[column] = np.where(blank, np.nan, on)
    for name in start_dates(pd.DataFrame(dates).assign(**starts)):
        plain = pd.to_numeric(categories.pop(name), errors="coerce").max() == np.nanmax(dates[name])
        out[name], read_as[name] = dates[name], "number" if plain else "date"
    out = out.assign(**starts)
    gaps: dict[str, list[str]] = {}
    for name in df.columns:
        lost = (
            pd.isna(categories.get(str(name), out[name])).to_numpy() & df[name].notna().to_numpy()
        )
        cells = df[name][lost]
        if pd.api.types.is_numeric_dtype(cells):  # -999, not -999.0
            cells = cells.map(lambda u: np.format_float_positional(u, trim="-"))
        cells = cells.astype(str).str.strip().value_counts().index if lost.any() else []
        for cell in [c for c in cells if c][:3]:
            gaps.setdefault(cell, []).append(str(name))
    read_as |= {f"{cell!r} in {any_of(where)}": "missing" for cell, where in gaps.items()}
    names = [str(c) for c in out.columns]
    return with_columns(out, level_flags(categories, names, measured(out))), read_as


def spelled_out(raw: object, cells: pd.Series, comma: bool = False) -> object:
    """A value that somebody names for a column, written so that it means the same without it.

    The ``cells``, which are those of the file, say how it is read: 05/10/2016 is 5 October beside
    25/10/2016, 2010/11 is a season among seasons, and "20k" is 20 where all cells end in k.
    ``comma`` is the one of :func:`parse_numbers`. What the cells cannot explain stays as it is.
    """
    word, s = str(raw).strip(), blanks_missing(cells)
    if isinstance(raw, datetime.date) or pd.api.types.is_datetime64_any_dtype(s) or (
            yes_no(s) is not None or s.isna().all()):
        return raw
    more = pd.Series([word], index=[len(s)])
    if pd.api.types.is_numeric_dtype(s):  # 20234 is a quarter, if the column says so
        when = parse_dates(pd.concat([s, pd.to_numeric(more, errors="coerce")]).rename(s.name))
        if when is None or np.isnan(when[-1]) or when[-1] == read_value(raw, date=True):
            return raw
        day, digits = decimal_year_to_date(when[-1]), word.replace(".", "")
        if digits == f"{day:%Y%m}":  # 1997.11, and the month lasts longer than its first day
            return f"{day:%Y-%m}"
        return f"{day.year}Q{day.quarter}" if digits == f"{day.year}{day.quarter}" else when[-1]
    if not isinstance(raw, str):
        return raw
    text = s.dropna().astype(str)
    if parse_dates(s) is None:
        x = parse_numbers(pd.concat([s, more]).rename(s.name), comma)
        return raw if x is None or np.isnan(x[-1]) else float(x[-1])
    if _seasons(text) and (season := re.match(_SPAN, word)):
        return season[1]
    word = _one_way(pd.concat([text, more])).iloc[-1]
    if re.match(_TWO_THEN_YEAR, word, re.IGNORECASE) is None:
        return word
    alike = text[text.str.contains(r"\d\.\d")] if "." in word else text  # 5.10. is no 5/10
    told = alike.str.match(_TWO_THEN_YEAR, flags=re.IGNORECASE).any()
    when = parse_dates(more, _day_first(alike if told else more))
    return raw if when is None else f"{decimal_year_to_date(when[0]):%Y-%m-%d}"


def _times(raw: str) -> float:
    """What the letters behind a named number stand for: 1,000 in "20k", and 1 in "20 km"."""
    unit = re.sub(rf"{_MONEY}|[\W\d]", "", raw)
    if unit in ("m", "b"):
        raise ValueError(f"{raw!r} can be read in several ways: write the number in full, or M for "
                         "a million and bn for a billion")
    return _SCALE.get(re.sub(r"(?<=\w{3})s$", "", unit.lower()), 1.0)


def read_value(raw: object, date: bool = False) -> float:
    """A number or a date ("$1,200", "20k", "2022-11-30", "2023Q2") on the scale of the tables.

    ``date`` says that the column holds dates, so that 202305 is May 2023 there as well. What only
    the column can tell, :func:`spelled_out` has to say before.
    """
    try:
        value = float(raw)  # type: ignore[arg-type]
        when = _coded_dates(np.array([value])) if date else None
    except (TypeError, ValueError):
        cell = pd.Series([str(raw)])
        when, x = parse_dates(cell), parse_numbers(cell)
        value = np.nan if when is not None or x is None else x[0] * _times(str(raw))
    value = float(value if when is None else when[0])
    if not np.isfinite(value):
        raise ValueError(f"neither a number nor a date: {raw!r}")
    return value


def read_like(raw: object, s: pd.Series, how: str = "") -> object:
    """A value that somebody names for the column ``s``, as it stands in the table that was read.

    ``how`` is what :func:`typed_frame` says about the column. "2010-01-01" is 2010.0 in a
    column of dates, "Yes" is 1, where "2 counts as 1, 1 as 0", 2 is 1, and OHIO is Ohio.
    """
    if not pd.api.types.is_numeric_dtype(s):
        return next((v for v in s.dropna().unique() if same_word(v) == same_word(raw)), raw)
    word = str(raw).strip().lower()
    if how == "yes/no" and word in TRUE_WORDS | FALSE_WORDS:
        return float(word in TRUE_WORDS)
    value = read_value(raw, date=how == "date")
    if two := re.fullmatch(r"(\S+) counts as 1, (\S+) as 0", how):
        one, zero = map(float, two.groups())
        value = (value - zero) / (one - zero)
    return value
