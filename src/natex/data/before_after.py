"""Before and after in two columns: score_2021 and score_2022, weight before and weight after,
bmi_t1 and bmi_t2, pain week 0 and pain week 12.

A table about people who were asked twice often has one row per person and two columns for each
question. Whether one group changed more than the others is then a question about two columns at
once. :func:`before_and_after` gives such a table a second form with two rows for each one. The
first form is kept: a score of the first year can also decide who gets help, and that shows along
the score itself. With four periods or more a table is turned for good (:mod:`natex.data.shape`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from natex.data.parse import blanks_missing, name_words, parse_dates, parse_numbers
from natex.data.shape import _YEAR, _measure, longer

PAIRS = (("before", "after"), ("pre", "post"), ("baseline", "endline"), ("baseline", "followup"),
         ("baseline", "follow up"))
# incomes before and after tax are two numbers of one time
_ONE_TIME = {"tax", "taxes", "taxation", "deduction", "deductions", "discount", "discounts",
             "rebate", "transfer", "transfers", "benefits", "interest", "depreciation", "rent",
             "cost", "costs", "housing", "expenses", "adjustment", "adjustments", "correction",
             "corrections", "rounding", "cleaning", "imputation", "weighting", "fees", "shipping"}
_NOT_A_YEAR = {"p", "pct", "perc", "percentile", "q", "quantile", "top", "age", "item", "question",
               "v", "var", "x", "y", "z", "week", "month", "day", "hour", "grade", "col", "kw"}
# how the first and the second time are numbered, and what that is called
_CLOCKS = {"t": "time", "time": "time", "w": "wave", "wave": "wave", "round": "round",
           "visit": "visit", "period": "period", "phase": "period", "day": "day", "week": "week",
           "wk": "week", "month": "month", "year": "year", "yr": "year"}
_CLOCK = re.compile(r"(?:(?<![A-Za-z0-9])|(?<=[a-z])(?=[A-Z]))(?i:(" + "|".join(_CLOCKS)
                    + r"))[\s_.\-]?(\d{1,3})(?![A-Za-z0-9])")
# visits in the last 2 weeks and in the last 12 months are counted at one time
_WINDOW = {"last", "past", "previous", "prior", "next", "first", "per", "within", "over", "since"}
APART = 12  # years between the two at most
FEW = 10  # different answers in words at most


@dataclass(frozen=True)
class BeforeAfter:
    """A table with one row per row and period, next to the table as it is."""

    rows: pd.DataFrame
    columns: dict[str, tuple[str, str]]  # what is measured -> the column before, the one after
    time: str  # the column that tells the period
    note: str


def _by_year(names: list[str]) -> dict[str, dict[int, str]]:
    """quantity -> year -> column. Years of two digits are believed if two quantities or more have
    the same ones: deaths85, deaths90, speed85 and speed90."""
    out: dict[str, dict[int, str]] = {}
    short: dict[str, dict[int, str]] = {}
    for c in names:
        if (m := _YEAR.match(c)) is not None:
            out.setdefault(_measure(m["before"], m["after"], m["year"]), {})[int(m["year"])] = c
        elif (m := re.fullmatch(r"(.*[A-Za-z\s_.])'?([6-9]\d)", c)) is not None and (
                re.findall(r"[a-z]+", m[1].lower()) or ["q"])[-1] not in _NOT_A_YEAR:
            short.setdefault(m[1].strip(" _."), {})[1900 + int(m[2])] = c
    sets = [tuple(sorted(cols)) for cols in short.values()]
    return out | {k: v for k, v in short.items() if sets.count(tuple(sorted(v))) > 1}


def _plain(name: str) -> str:
    """"PreScore", "pre_score" and "Pre-Score" alike."""
    return " ".join(re.split(r"[\s_.\-()\[\]:,/]+", re.sub(
        r"(?<=[a-z])(?=[A-Z])", " ", name).lower())).strip()


def _what(c: str, first: str) -> tuple[str, str]:
    """What a column holds, from its name without the word for the period. And shorter, in case no
    other column holds that: in "weight before the diet" the diet is what happened."""
    gap, end = r"[\s_.\-:,/(\[]*", r"[\s_.\-:,/)\]]*"
    left = re.sub(rf"(?i){gap}{first}{end}", " ", c, count=1).strip() or "value"
    event = re.fullmatch(rf"(?i)(.*?\w){gap}before[\s_.\-]+\w[^()\[\]]*?(\s*[(\[].*)?", c)
    return left, event[1] + (event[2] or "") if event and first == "before" else left


def _by_words(names: list[str]) -> dict[str, tuple[str, str, str, str]]:
    """quantity -> the column before, the one after, and the words that say so."""
    plain = {_plain(c): c for c in names if not name_words(c) & _ONE_TIME}
    out: dict[str, tuple[str, str, str, str]] = {}
    for first, then in PAIRS:
        for name, c in plain.items():
            for place in (rf"(?<![a-z]){first}(?![a-z])", rf"^{first}", rf"{first}$"):
                other = plain.get(re.sub(place, then, name, count=1))
                if re.search(place, name) is None or other is None or other == c:
                    continue
                said = re.search(then.replace(" ", r"[\s_.\-]?"), other, re.IGNORECASE)
                out.setdefault(_what(c, first)[0], (c, other, first, said[0].lower()))
                break
    short = {left: _what(pair[0], pair[2])[1] for left, pair in out.items()}
    taken = [*short.values(), *names]
    return {short[left] if taken.count(short[left]) == 1 else left: p for left, p in out.items()}


def _by_number(names: list[str]) -> dict[tuple[str, str], dict[int, str]]:
    """(quantity, what is counted) -> number -> column: "bmi_t1" and "bmi_t2", "pain week 0" and
    "pain week 12". T1 and T2 alone may be two treatments."""
    out: dict[tuple[str, str], dict[int, str]] = {}
    for c in names:
        m = _CLOCK.search(c)
        if m is None or _YEAR.match(c) is not None or name_words(c) & _WINDOW:
            continue
        left = re.sub(r"[(\[]\s*[)\]]", " ", f"{c[:m.start()]} {c[m.end():]}").strip(" _.-:,/")
        if re.search("[A-Za-z]", left) is not None:
            left = re.sub(r"[\s_.\-:,/]*\s[\s_.\-:,/]*", " ", left)
            out.setdefault((left, _CLOCKS[m[1].lower()]), {})[int(m[2])] = c
    return out


def _as_one(a: pd.Series, b: pd.Series) -> pd.Series | None:
    """Both columns below each other if they can hold one quantity: numbers, or the same answers."""
    cells = pd.concat([a, b], ignore_index=True)
    if pd.api.types.is_numeric_dtype(cells):
        return cells
    if pd.api.types.is_datetime64_any_dtype(cells) or parse_dates(cells) is not None:
        return None
    read = parse_numbers(blanks_missing(cells))
    if read is not None:
        return pd.Series(read)
    first, then = (set(x.dropna().unique()) for x in (a, b))
    return cells if len(first | then) <= FEW and len(first & then) > 1 else None


def _switched(a: pd.Series, b: pd.Series) -> dict[str, pd.Series]:
    """Of a yes/no column: who got something between the two periods, against those who never had
    it ("new"), and who lost it, against those who kept it ("gone")."""
    yes = {"yes", "true", "1", "1.0", "y", "t"}
    no = {"no", "false", "0", "0.0", "n", "f"}
    x, y = (s.astype(str).str.strip().str.lower().where(s.notna()) for s in (a, b))
    if not {*x.dropna(), *y.dropna()} <= yes | no:
        return {}
    out = {}
    for name, start, end in (("new", no, yes), ("gone", yes, no)):
        moved, stayed = x.isin(start) & y.isin(end), x.isin(start) & y.isin(start)
        if min(moved.sum(), stayed.sum()) >= 3:
            out[name] = pd.Series("yes", index=a.index).where(
                moved, pd.Series("no", index=a.index).where(stayed))
    return out


def before_and_after(df: pd.DataFrame) -> list[BeforeAfter]:
    """The table once more for every two periods that its columns name; nothing if they name none.

    Columns that are not of the two periods belong to the row in both. A yes/no column that is
    switched on or off between the periods also makes groups: "law new in 1990". But what was so in
    one of three years or more ("no work in 1974") is no kind of people, so it is left out.
    """
    if longer(df)[0] is not df:
        return []
    names = [c for c in df.columns if isinstance(c, str)]
    found: dict[tuple, dict[str, tuple[str, str]]] = {}
    times = [(q, "year", cols, APART) for q, cols in _by_year(names).items()]
    times += [(q, clock, cols, float("inf")) for (q, clock), cols in _by_number(names).items()]
    for quantity, clock, cols, most in times:
        first, then = min(cols), max(cols)
        if len(cols) == 2 and then - first <= most:
            found.setdefault((clock, first, then), {})[quantity] = cols[first], cols[then]
    for quantity, (c, other, *said) in _by_words(names).items():
        found.setdefault(("period", *said), {})[quantity] = c, other
    once = {c for _, _, cols, _ in times if len(cols) > 2 for c in cols.values()}
    out = []
    for (time, first, then), pairs in found.items():
        cells = {q: _as_one(df[a], df[b]) for q, (a, b) in pairs.items()}
        pairs = {q: pair for q, pair in pairs.items() if cells[q] is not None}
        if not pairs:
            continue
        used = {c for pair in pairs.values() for c in pair} | once
        since = f"in {then}" if time == "year" and then > 999 else "afterwards"
        rest = df[[c for c in df.columns if c not in used]].copy()
        for q, (a, b) in pairs.items():
            for name, group in _switched(df[a], df[b]).items():
                rest[f"{q} {name} {since}"] = group
        if not any(rest[c].is_unique and rest[c].notna().all() for c in rest
                   if not pd.api.types.is_float_dtype(rest[c])):  # nobody is called 0.931144
            rest["row"] = range(1, len(rest) + 1)
        clock = time if time not in rest and time not in pairs else f"{time} of the column"
        rows = pd.concat([rest.assign(**{clock: p}) for p in (first, then)], ignore_index=True)
        rows = rows.assign(**{q: cells[q].array for q in pairs})
        order = [c for c in rest if c != "row"] + [clock, *pairs] + ["row"] * ("row" in rest)
        listed = "; ".join(f"{a} and {b}" for a, b in list(pairs.values())[:4])
        more = f"; and {len(pairs) - 4} more such pairs" if len(pairs) > 4 else ""
        out.append(BeforeAfter(rows[order], pairs, clock, (
            f"read as one quantity in two periods each: {listed}{more}. Whether one group changed "
            "more than the others was asked as well")))
    return out


__all__ = ["BeforeAfter", "before_and_after"]
