"""Wide tables: one column per year, month or day, or one per state.

Statistical offices publish "Country, 1990, 1991, 1992, ...", the same with months, weeks or days
(2012M01, Jan-12, 1/22/20), and "Year, Jan, Feb, ..., Dec". Every method here needs one row per
country and period, so such tables are turned around before they are read
(:func:`longer`). "Year, Ohio, Iowa, Utah, ..." is turned by :func:`stacked`, but only when
the user says that the columns are states: they could as well be prices and wages.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from itertools import combinations

import numpy as np
import pandas as pd

from natex.data.cells import find_cells
from natex.data.parse import (
    _AMOUNT,
    _KIND,
    _MONTH,
    _NAMED_PERIODS,
    _THING,
    blanks_missing,
    decimal_year_to_date,
    first_days,
    is_calendar_counter,
    is_code,
    name_words,
    parse_dates,
    parse_numbers,
    tells_age,
)

LEAST = 4  # columns of years or dates that make a table wide
_YEAR = re.compile(r"^(?P<before>.*?)(?<!\d)(?P<year>1[6-9]\d\d|20\d\d|21\d\d)(?!\d)(?P<after>.*)$")
_EMPTY = {"", "x", "y", "yr", "year", "fy", "value"}
# One part of a date in a name: 2020-01-13 and 1/22/20 have three, 2012M01, Q1 2005 and Jan-12 two
_PART = re.compile(r"(?:(?<![a-z])(?:quarter|qtr|week|month|[qmwhs])[\s_]?(?=\d))?\d+"
                   rf"|(?<![a-z])(?:{_MONTH})(?![a-z])\.?", re.IGNORECASE)
_PER_YEAR = {"month": 12, "quarter": 4, "week": 53}
# What stands beside the months and is computed from them: Annual, Year total, J-D, DJF, HALF1
_SUMMARY = re.compile(r"(?i:(?:(?:annual|ann|total|mean|avg|ave|average|sum|year|ytd)\W*)+"
                      r"|(?:half|h|q|quarter)\W*[1-4])|[JFMASOND]-[JFMASOND]")
# Names of numbers that could be anything, and of columns that say what they are, for sure or
# perhaps
_ANY_NUMBER = {"value", "values", "val", "data", "figure", "amount", "result", "reading",
               "estimate", "measurement"}
_QUANTITY = {"indicator", "indicators", "indic", "measure", "measures", "measurement", "metric",
             "metrics", "statistic", "statistics", "stat", "kpi", "parameter", "quantity"}
_UNIT = {"unit", "units", "uom"}
_PERHAPS = {"series", "variable", "variables", "item", "element", "concept", "characteristic",
            "attribute", "key", "field", "property"}
_ONE_QUANTITY = (_THING | _KIND | _AMOUNT | {"sex", "gender", "class", "geo", "area", "location",
                                             "place", "nation", "territory", "economy"}) - {
    "category", "cat", "type", "kind"} - _UNIT
MOST_QUANTITIES = 60  # columns that one column of numbers is taken apart into


def _measure(before: str, after: str, said: str) -> str:
    """What the column holds, once the year or date that is ``said`` is taken from its name."""
    after = re.sub(rf"\[?\(?(?:yr|fy)?\s*{re.escape(said)}\)?\]?", "", after, flags=re.IGNORECASE)
    words = [w.strip(" _-.:,/[]()") for w in (before, after)]
    words = [w + ")" * (w.count("(") - w.count(")")) for w in words if w.lower() not in _EMPTY]
    return " ".join(words) or "value"


def _dates(names: list[str]) -> np.ndarray | None:
    """Days, weeks, months, quarters and seasons (2010/11) in decimal years; None if these names
    may be something else.

    Questions 1 to 5 of 2005 are no quarters, and the grades 10 to 12 no months: where a name
    tells no day, the periods have to follow each other without gaps. Of names that are mere
    numbers, such as 201201 or 1.22.20, it takes a dozen, and of months more than a year.
    """
    one = names[0]
    numbers, day = re.fullmatch(r"[\d.]+", one), len(_PART.findall(one)) > 2 or len(one) == 8
    if re.fullmatch(r"\d{1,5}|\d{7}|\d{9,}|\d{1,2}_\d{1,2}_\d+", one):  # age 10_14 in 2005
        return None
    text = []
    for name in names:  # as cells are written: 2012_01, Jan.12, Week 3 of 2012 and the half 2012S1
        name = re.sub(r"(?i)(?<![a-z])(?:(w)eek|(q)(?:uarte|t)r)[\s_]?(?=\d)", r"\1\2", name)
        name = name.replace("_", "-")
        if re.search(r"[a-z]|^\d{4}\.", name, re.IGNORECASE):
            name = re.sub(r"\.(?=\w)", "-", name)
        text.append(re.sub(r"(?i)(?<=\d)([\s-]?)s(?=[12]$)", r"\1h", name))
    for said in ("", "week"):  # 201853 is no month
        when = parse_dates(pd.Series(text, name=said))
        if when is not None and np.isfinite(when).all():
            break
    else:
        return None
    seen = np.unique(when)
    if seen.size < (3 * LEAST if numbers else LEAST) or numbers and not day and np.ptp(seen) < 1:
        return None
    step = np.median(np.diff(seen))
    if step > 0.8 and not day:
        return when if re.fullmatch(r"\d{4}\D\d+", text[0]) else None  # 2010/11, but no June 2010
    return when if day or seen.size >= 0.9 * (round(np.ptp(seen) / step) + 1) else None


def _by_date(df: pd.DataFrame) -> dict[str, dict[object, object]]:
    """measure -> date -> column, for names such as 2012-01-31, "rent Jan-12" or X1.22.20."""
    alike: dict[str, list[tuple[object, list[tuple[int, int]]]]] = {}
    for c in df.columns:
        parts = list(_PART.finditer(str(c)))
        if 0 < len(parts) <= 6 and not pd.api.types.is_bool_dtype(df[c]):
            form = _PART.sub(
                lambda m: re.sub(r"\d+", "#", m[0]) if m[0][-1].isdigit() else "@", str(c)
            )
            alike.setdefault(form, []).append((c, [m.span() for m in parts]))
    measures: dict[str, dict[object, object]] = {}
    for columns in sorted((v for v in alike.values() if len(v) >= LEAST), key=len, reverse=True):
        size = len(columns[0][1])
        for i, j in sorted(combinations(range(size + 1), 2), key=lambda s: s[0] - s[1]):
            cut = [(str(c)[:at[i][0]], str(c)[at[i][0]:at[j - 1][1]], str(c)[at[j - 1][1]:])
                   for c, at in columns]  # "CO2 2012-01": the first number is no part of the date
            if re.search(r"(?i)[^\W_]$", cut[0][0]) and cut[0][0] not in "Xx" and not re.match(
                    r"\d{4}", cut[0][1]):
                continue  # vitamin B12 in 2005
            when = _dates([date for _, date, _ in cut])
            if when is None:
                continue
            found: dict[str, dict[object, object]] = {}
            for (c, _), (before, date, after), x in zip(columns, cut, when, strict=True):
                found.setdefault(_measure(before, after, date), {}).setdefault(
                    int(x) if np.all(when % 1 == 0) else decimal_year_to_date(x), c)
            if measures.keys().isdisjoint(found):  # of months and their quarters only the months
                measures |= found
            break
    return measures


def _by_year(df: pd.DataFrame) -> dict[str, dict[object, object]]:
    """measure -> year -> column, for names such as 1990, X1990, "1990 [YR1990]" or gdp_1990."""
    measures: dict[str, dict[object, object]] = {}
    for c in df.columns:
        m = _YEAR.match(str(c))
        if m is not None and not pd.api.types.is_bool_dtype(df[c]):
            name = _measure(m["before"], m["after"], m["year"])
            measures.setdefault(name, {}).setdefault(int(m["year"]), c)
    return {name: cols for name, cols in measures.items()
            if max(cols) - min(cols) <= 12 * (len(cols) - 1)}


def _beside_year(df: pd.DataFrame, named: bool = True
                 ) -> tuple[object, str, dict[str, dict[object, object]]] | None:
    """(year column, "month", measure -> 1 to 12 -> column) for "Year, Jan, Feb, ..., Dec", and the
    same for quarters and weeks.

    Every row has to be one year, or one year of one place. People who gave four answers in some
    year were not asked once per quarter, but Jan to Dec are months also where every place has one
    year. ``named`` = False: these months without a column for the year.
    """
    found: dict[str, dict[str, dict[object, object]]] = {kind: {} for kind in _PER_YEAR}
    for c in df.columns:
        parts = list(_PART.finditer(str(c)))
        if len(parts) != 1 or pd.api.types.is_bool_dtype(df[c]):
            continue
        said, (a, b) = parts[0][0], parts[0].span()
        number = re.search(r"\d+$", said)
        kind = "month" if number is None else {"m": "month", "q": "quarter", "w": "week"}.get(
            said[0].lower(), "month" if str(c).strip().isdigit() else None)  # H1 to H12 are hours
        if kind is not None:
            k = int(number[0]) if number else _NAMED_PERIODS[said[:3].lower()]
            found[kind].setdefault(_measure(str(c)[:a], str(c)[b:], said), {}).setdefault(k, c)
    for kind, measures in found.items():
        whole = set(range(1, min(_PER_YEAR[kind], 52) + 1))
        measures = {name: cols for name, cols in measures.items()
                    if whole <= set(cols) <= {*whole, _PER_YEAR[kind]}}
        rest = [c for c in df.columns if not any(c in cols.values() for cols in measures.values())]
        spelt = kind == "month" and all(re.search(rf"(?i)(?<![a-z])(?:{_MONTH})", str(c))
                                        for cols in measures.values() for c in cols.values())
        if measures and spelt and not named:
            return None, kind, measures
        for year in rest if measures and named else ():
            if not pd.api.types.is_numeric_dtype(df[year]) or tells_age(str(year)):
                continue
            x = df[year].to_numpy(dtype=float, na_value=np.nan)
            if not is_calendar_counter(str(year), x) or not np.all((x >= 1700) & (x < 2200)):
                continue
            who = [df[c] for c in rest if c != year and (
                not pd.api.types.is_numeric_dtype(df[c]) or is_code(
                    str(c), df[c].to_numpy(dtype=float, na_value=np.nan)))]
            years = df[year].groupby(who or np.zeros(len(df)), dropna=False, observed=True)
            if df[year].is_unique or (years.size() == years.nunique()).all() and (
                    spelt or years.size().median() >= 3):
                return year, kind, measures
    return None


def _how_often(dates: list[pd.Timestamp]) -> str:
    """"month" for dates a month apart; "date" where they follow no such rule."""
    gaps = np.diff([d.toordinal() for d in dates])
    usual = np.median(gaps) if np.mean(np.abs(gaps / np.median(gaps) - 1) < 0.5) > 0.6 else np.inf
    return next((name for most, name in ((3, "day"), (8, "week"), (32, "month"), (93, "quarter"),
                                         (185, "half-year")) if usual <= most), "date")


def _listed(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def longer(df: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """One row per year, month, week or day instead of one column for each, and a note about it.

    The same frame and None when no measure has at least four numeric columns of this kind. All
    columns of a measure are read together, so marks such as ".." are gaps in all of them.
    """
    measures, year, part = _by_date(df), None, None
    if not measures and (beside := _beside_year(df)) is not None:
        year, part, measures = beside
    wide: dict[str, dict[object, object]] = {}
    numbers: dict[object, pd.Series] = {}
    texts: list[object] = []
    for name, cols in (measures or _by_year(df)).items():
        if len(cols) < LEAST:
            continue
        cells = pd.concat([df[c] for c in cols.values()], ignore_index=True)
        if not pd.api.types.is_numeric_dtype(cells):
            read = parse_numbers(blanks_missing(cells))
            if read is None:
                texts += cols.values() if measures else []
                continue
            cells = pd.Series(read)
        wide[name] = cols
        numbers |= {c: cells.iloc[i * len(df):(i + 1) * len(df)].set_axis(df.index)
                    for i, c in enumerate(cols.values())}
    if not wide:
        note = None
        if texts:
            note = (f"{len(texts)} columns are named after dates ({texts[0]}, {texts[1]}, ...), "
                    "but there are no numbers in them, so they were read one by one")
        elif (of_a_year := _beside_year(df, named=False)) is not None:
            cols = next(iter(of_a_year[2].values()))
            note = (f"{cols[min(cols)]} to {cols[max(cols)]} are the months of a year that the "
                    "table does not name, so they were read one by one. With a column \"year\" "
                    "they are read as time")
        return df, note
    used = {c for cols in wide.values() for c in cols.values()}
    rest = df[[c for c in df.columns if c not in used]].copy()
    sums = [c for c in rest if year is not None and c != year and (
        _SUMMARY.fullmatch(str(c)) or len(str(c)) == 3 and str(c) in 2 * "JFMAMJJASOND")]
    rest = rest.drop(columns=sums)
    if year is None and not any(rest[c].is_unique and rest[c].notna().all() for c in rest):
        rest["row"] = range(1, len(rest) + 1)
    periods = sorted({y for cols in wide.values() for y in cols})
    time = f"{year} + {part}" if year is not None else \
        "date" if isinstance(periods[0], pd.Timestamp) else "year"
    if time in rest:
        time += " of the column"
    parts = []
    for y in periods:
        now = rest.copy()
        now[time] = y
        for name, cols in wide.items():
            now[name] = numbers[cols[y]] if y in cols else float("nan")
        parts.append(now)
    out = pd.concat(parts, ignore_index=year is None)
    values = list(wide)
    out = out[out[values].notna().any(axis=1)]
    if year is not None:
        out = out.sort_index(kind="stable")
        out[time] = first_days(*(out[c].to_numpy(dtype=float) for c in (year, time)),
                               _PER_YEAR[part]).array
    out = out.reset_index(drop=True)
    order = [*(c for c in rest.columns if c != "row"), time, *values,
             *(["row"] if "row" in rest else [])]
    per, first, last = "year", periods[0], periods[-1]
    if year is not None:
        per, cols = part, next(iter(wide.values()))
        first, last = cols[min(cols)], cols[max(cols)]
    elif isinstance(first, pd.Timestamp):
        per = _how_often(periods)
        first, last = (f"{d:%Y-%m-%d}" if per in ("day", "week", "date") else f"{d:%b %Y}"
                       for d in (first, last))
    note = (f"the table had one column per {per}: {len(used)} columns for {first} to {last} were "
            f"read as {_listed(values)} by {time}")
    if sums:
        note += (f", and {_listed([str(c) for c in sums])} {'was' if len(sums) == 1 else 'were'} "
                 f"left out, being computed from {'it' if len(values) == 1 else 'them'}")
    return out[order], note


def _unlike(x: np.ndarray, kind: np.ndarray) -> bool:
    """Are the numbers of each kind so different that they can hardly be one quantity?

    Sales of cars and of pens differ in size, but both grow with the size of a town. Rich countries
    have fifty times the income of poor ones and not fifty times their life expectancy. So one of
    two kinds has to be three times as large and to spread four times as far, in a third of all
    pairs: among 50 firms some always differ that much.
    """
    size = [np.quantile(np.log(np.abs(y)), (0.05, 0.25, 0.75, 0.95)) for k in range(kind.max() + 1)
            if (y := x[(kind == k) & (np.abs(x) > 0)]).size >= 5]
    if len(size) < 2:
        return False
    low, lower, upper, high = np.array(size).T
    spread = np.log(np.maximum(upper - lower, 0.001))
    i, j = np.triu_indices(low.size, 1)
    far = np.maximum(low[i] - high[j], low[j] - high[i]) >= np.log(3)
    return bool(np.mean(far & (np.abs(spread[i] - spread[j]) >= np.log(4))) >= 1 / 3)


def _told_by(group: np.ndarray, x: np.ndarray) -> bool:
    """Is ``x`` the same in all rows of a group?"""
    first = np.unique(group, return_index=True)[1]
    return np.array_equal(x[first][group], x, equal_nan=True)


def _joint(ids: list[np.ndarray]) -> np.ndarray:
    """One number for every combination that occurs, in the order of the rows."""
    return pd.factorize(pd.MultiIndex.from_arrays(ids))[0]


def by_quantity(
    df: pd.DataFrame, named: Iterable[str] = (), ignore: Collection[str] = ()
) -> tuple[pd.DataFrame, str | None]:
    """One column for each quantity, where one column holds the numbers of all and another one says
    what they are, as in downloads from the World Bank, Eurostat or the WHO; and a note about it.

    One number for every region, product or age is the normal case, and one outcome. Quantities are
    told by the name of their column (indicator, measure), or if that says little by their units or
    by the numbers themselves (:func:`_unlike`). ``named``: what somebody asks about; it stays.
    """
    said = {c: name_words(str(c)) for c in df.columns if c not in ignore}
    plain = [c for c, words in said.items()
             if words & _ANY_NUMBER and words <= _ANY_NUMBER | {"obs", "observation", "numeric"}]
    sure = [c for c, words in said.items() if words & _QUANTITY and not words & _UNIT]
    if len(plain) != 1 and not sure:
        return df, None
    ids, numbers, clocks, size = {}, {}, [], {}
    for c in said:
        ids[c], level = pd.factorize(df[c], use_na_sentinel=False)
        level = blanks_missing(pd.Series(level))  # what is written again and again is read once
        if level.size < 2:
            del ids[c]
            continue
        size[c] = (-level.size, len(str(level[0])))
        dated = pd.api.types.is_datetime64_any_dtype(level) or parse_dates(level) is not None
        x = None if dated else level.to_numpy(dtype=float, na_value=np.nan) \
            if pd.api.types.is_numeric_dtype(level) else parse_numbers(level)
        x = None if x is None else x[ids[c]]
        if dated or x is not None and is_calendar_counter(str(c), x):
            clocks.append(c)
        elif x is not None and not is_code(str(c), x):
            numbers[c] = x
            if c in plain or np.any(x[np.isfinite(x)] % 1):
                del ids[c]  # a length names nothing

    def rank(c: object) -> int:
        """Names of rows that are needed least come first: what may be measured, codes, units."""
        if c in numbers or said[c] & {"code", "codes", "id"}:
            return 0
        if said[c] & _UNIT:
            return 1
        return 3 if c in clocks else 4 if c in sure or said[c] & _PERHAPS else 2

    cells = find_cells({c: ids[c] for c in sorted(ids, key=lambda c: (rank(c), size[c]))})
    who = [c for c in cells if c not in clocks]
    rows = _joint([ids[c] for c in who]) if len(who) < len(cells) else None
    left = [c for c in numbers if c not in cells and (  # a number for each row before is a name
        c in plain or rows is None or not _told_by(rows, numbers[c]))]
    value = plain[0] if len(plain) == 1 else left[0] if len(left) == 1 else None
    if value not in numbers or not cells:
        return df, None

    def a_quantity(c: object) -> bool:
        if c in numbers or c in sure:
            return c in sure and c not in numbers
        if value not in plain or said[c] & _ONE_QUANTITY or len(who) < 2 and not said[c] & _PERHAPS:
            return False
        return _unlike(numbers[value], ids[c]) or any(
            _told_by(ids[c], ids[u]) for u in ids if said[u] & _UNIT and u != c)

    what = [c for c in who if a_quantity(c)]
    what += [c for c in who if what and c not in what and said[c] & _UNIT]
    keys = [c for c in cells if c not in what]
    if not what or not keys:
        return df, None
    kind, row = _joint([ids[c] for c in what]), _joint([ids[c] for c in keys])
    names = [", ".join(str(df[c].iloc[i]).strip() for c in what)
             for i in np.unique(kind, return_index=True)[1]]
    stay = [c for c in said if c != value and c not in what and (
        c in ids and _told_by(row, ids[c]) or c in numbers and _told_by(row, numbers[c]))]
    column = _listed(list(map(str, what)))
    if len(names) > MOST_QUANTITIES or len(set(names)) < len(names) or not {*left} <= {
            value, *stay} or np.unique(row * len(names) + kind).size < len(df) or any(
            str(n).startswith(str(c)) for n in named for c in (value, *what)):
        return df, (f"{value} holds another quantity for each {column}, and what happens to one of "
                    "them is hard to see among the others: a table with one column for each would "
                    "show it")
    cell = np.full((row.max() + 1, len(names)), np.nan)
    cell[row, kind] = numbers[value]
    out = df[stay].iloc[np.unique(row, return_index=True)[1]].reset_index(drop=True)
    note = (f"{value} held another quantity for each {column}, so the table was read with one "
            f"column for each: "
            f"{_listed(names) if len(names) < 7 else ', '.join(names[:5]) + ', ...'}")
    names = [f"{name} ({value})" if name in out else name for name in names]
    return pd.concat([out, pd.DataFrame(cell, columns=names)], axis=1), note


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


__all__ = ["by_quantity", "longer", "stacked"]
