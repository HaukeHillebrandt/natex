"""Categories as yes/no columns: "tier = gold" is 1 for gold and 0 for every other tier.

A treatment is often written in words: group = treated, tier = gold, status = open. Every
method here compares 1 with 0, so the frequent values of a category become columns of
their own, named after the column they come from. A column with two values gives one
such column; a longer category gives its most frequent values, a bounded number.

An age group is no such category: it only spells the age (:func:`cut_from`).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection

import numpy as np
import pandas as pd
from scipy.special import gammaln

SEPARATORS = (";", "|", "\n", ",")
MOST_VALUES = 5  # tried per category with three values or more
MOST_GROUPS = 20  # tried per table, categories with few values first
FEW = 5  # rows that each of two values needs
BEFORE = {"before", "pre", "prior", "baseline", "pretest", "pretreatment"}
AFTER = {"after", "post", "prepost", "later", "followup", "endline", "posttest", "posttreatment"}
# Of two values the one with such a word is the 0: "arm = treated", not "arm = control".
_REST = {
    "no", "not", "non", "without", "never", "none", "control", "controls", "comparison", "placebo",
    "untreated", "other", "refused", "denied", "rejected", "failed", "lost",
}

_RANKS = ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max")


def join_follow_up(text: str) -> str:
    return re.sub(r"follow[\s_-]*up", "followup", text, flags=re.IGNORECASE)


def _words(value: str) -> set[str]:
    return set(re.findall("[a-z]+", join_follow_up(str(value).lower())))


def _says_no(value: str, other: str) -> bool:
    """Is ``value`` the one without: "control", "no aid", or "uninsured" beside "insured"?"""
    return bool(_words(value) & _REST) or re.fullmatch(
        rf"(?:un|in|il|ir|non)[\s-]?{re.escape(other)}", value, re.IGNORECASE) is not None


def plain_one(values: Collection[str]) -> str | None:
    """The setting that others are compared with: "control", "placebo", "no aid", or the lowest
    of low, medium and high. None if the names do not tell."""
    plain = [v for v in values if any(_says_no(v, u) for u in values if u != v)]
    if len(plain) == 1:
        return plain[0]
    ranked = all(v.lower() in _RANKS for v in values)
    return min(values, key=lambda v: _RANKS.index(v.lower())) if ranked and values else None


def later(values: Collection[str]) -> str | None:
    """Of two periods in words ("before 2010" and "after 2010") the second; else None."""
    if len(values) == 2:
        for first, second in (tuple(values), tuple(values)[::-1]):
            if _words(first) & BEFORE and _words(second) & AFTER:
                return second
    return None


def split_cells(text: pd.Series) -> tuple[str, list[list[str]]] | None:
    """Detect list-valued cells ("Google, OpenAI") and return their tokens per row."""
    for sep in SEPARATORS:
        has = text.str.contains(sep, regex=False)
        if has.mean() < 0.03:
            continue
        rows = [[t.strip() for t in cell.split(sep) if t.strip()] for cell in text]
        tokens = Counter(t for row in rows for t in set(row))
        total = sum(tokens.values())
        singles = {cell.strip() for cell in text[~has]}
        reused = sum(1 for t in tokens if t in singles and tokens[t] > 1)
        if len(tokens) < 0.5 * total and reused >= 1 and max(map(len, tokens)) <= 60:
            return sep, rows
    return None


class Category:
    """A column of names: its values, and which of them fill enough rows to compare."""

    def __init__(self, s: pd.Series) -> None:
        self.present = s.notna().to_numpy()
        text = s[self.present].astype(str).str.strip()
        split = split_cells(text)
        self.rows = [[t] for t in text] if split is None else split[1]
        self.count = Counter(t for row in self.rows for t in set(row))
        self.two = split is None and len(self.count) == 2
        n = len(self.rows)
        self.support = FEW if self.two else max(20, int(np.ceil(0.05 * n)))
        order = sorted(self.count, key=lambda t: (-self.count[t], t))
        self.usable = [t for t in order if self.support <= self.count[t] <= n - self.support]

    def tried(self) -> list[str]:
        """Of two values the rarer one, unless it says "control" or "before", and group 2 of 1
        and 2; else the first few."""
        if not self.two:
            return self.usable[:MOST_VALUES]
        return sorted(self.usable, key=lambda t: (
            not any(_says_no(t, u) for u in self.usable), not _words(t) & BEFORE,
            t.isdigit() and int(t)))[-1:]

    def flag(self, value: str) -> np.ndarray:
        out = np.full(self.present.size, np.nan)
        out[self.present] = [float(value in row) for row in self.rows]
        return out


def made_from(name: str, columns: Collection[str]) -> str | None:
    """The column that "tier = gold" or the clock "year + month" was made from, else None."""
    parts = str(name).split(" = ")
    heads = [" = ".join(parts[:i]) for i in range(1, len(parts))]
    year, _, month = str(name).partition(" + ")
    if month and month in columns:
        heads.append(year)
    return next((head for head in heads if head in columns), None)


def in_numbers(name: str, df: pd.DataFrame) -> str:
    """The column to use when somebody names ``name`` in a table that was read: the yes/no
    column of a category with two values ("arm = treated" for arm), else the column itself."""
    if name not in df.columns:
        return name
    n = df[name].nunique()
    if n < 2:
        raise ValueError(f"{name} has {'one' if n else 'no'} value, so there is nothing to compare")
    flags = [
        c for c in df.columns if c.startswith(f"{name} = ") and made_from(c, df.columns) == name
    ]
    if len(flags) > 1:
        raise ValueError(f"{name} has {n} values: name one, for example {flags[0]!r}")
    if not flags and not pd.api.types.is_numeric_dtype(df[name]):
        raise ValueError(f"{name} is text, and none of its values is frequent enough to compare "
                         "the rows with it to the others")
    return flags[0] if flags else name


def same_category(names: Collection[str], columns: Collection[str]) -> set[str]:
    """``names`` and all that spells the same: "tier = gold" brings tier and "tier = tin"."""
    sources = {made_from(c, columns) or c for c in names}
    return {c for c in columns if c in sources or made_from(c, columns) in sources}


def one_of(flags: dict[str, np.ndarray]) -> dict[str, set[str]]:
    """Yes/no columns that are answers to one question, each with the other answers.

    A branch of industry or a region is often spread over such columns. Whoever changes to
    one of them leaves another, so a rise in one is not an effect on the others. Exactly one
    is 1 in every row, or (one category is often left out) no row has two of them, although
    several rows would by chance. A ban and what it ends look like that as well. So either
    the names differ only at the end (arm_b, arm_c), or a third column excludes both. That
    must be no accident: two columns that should meet in m rows never do so with probability
    exp(-m), and m is large enough for 1 table in 20 at most to have such a third column.
    Missing answers do not count, and columns that are mostly empty are not looked at.
    """
    names = [c for c, x in flags.items() if np.isfinite(x).mean() >= 0.5]
    if len(names) < 2:
        return {}
    X = np.column_stack([np.where(np.isfinite(flags[c]), flags[c], 2) for c in names])
    yes, no, out = np.asfortranarray(X == 1), np.asfortranarray(X == 0), {}
    ones, known = yes.astype(np.float32), (X < 2).astype(np.float32)
    ones_if_known = ones.T @ known  # of one column, in the rows where the other is known
    by_chance = ones_if_known * ones_if_known.T / np.maximum(known.T @ known, 1)
    together = ones.T @ ones > 0

    def complete(chosen: list[int], unanswered: np.ndarray, tries: list[int]) -> list[int]:
        """Add columns that never overlap until every row has its answer; [] if none fit."""
        if not unanswered.any():
            return chosen
        for k in np.flatnonzero(yes[np.argmax(unanswered)]):
            tries[0] -= 1
            if tries[0] < 0:
                break
            if not together[k, chosen].any() and (
                    found := complete([*chosen, k], unanswered & no[:, k], tries)):
                return found
        return []

    for j, name in enumerate(names):
        if name in out or np.any(no[:, j] & no[:, ~together[j]].all(axis=1)):
            continue  # some row answers neither with it nor with anything that excludes it
        found = complete([j], no[:, j], [1000])
        for k in found:  # also of a second set, where a category is spelled twice
            out.setdefault(names[k], set()).update(names[i] for i in found if i != k)
    stems = np.unique([_stem(name) or name for name in names], return_inverse=True)[1]
    for m, alike in ((3, stems == stems[:, None]), (np.log(20 * len(names)), None)):
        left = np.array([name not in out for name in names])
        apart = ~together & (by_chance >= m) & left & left[:, None]
        if alike is None:
            alike = apart.astype(np.float32) @ apart > 0  # a third column excludes both
        out |= {names[j]: {names[i] for i in np.flatnonzero(others)}
                for j, others in enumerate(apart & alike) if others.any()}
    return out


def _stem(name: str) -> str:
    """A name without its last word or number: "arm_" for arm_b, "reg" for reg661."""
    return re.sub(r"(?:\d+|[A-Z]?[a-z]+|[A-Z]+)$", "", name)


def other_values(df: pd.DataFrame, name: str) -> dict[str, str]:
    """:func:`one_of` for one column: the other regions, or the other arms of a programme, each
    with the reason why it is neither an effect of ``name`` nor a control."""

    def number(c: str) -> np.ndarray:
        return df[c].to_numpy(dtype=float, na_value=np.nan)

    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if name not in numeric:
        return {}
    some = np.flatnonzero(number(name) == 1)[:200]
    if all(df[c].iloc[some].any() for c in numeric):
        return {}  # nothing excludes it
    flags = {c: x for c in numeric if np.any((x := number(c)) == 0) and np.any(x == 1)
             and np.all((x == 0) | (x == 1) | np.isnan(x))}
    return {c: f"another answer to the same question as {name} (no row has both)"
            for c in one_of(flags).get(name, ())}


def _stretches(category: np.ndarray, x: np.ndarray) -> np.ndarray | None:
    """How many different numbers each value of a category covers, None when two overlap."""
    order = np.lexsort((x, category))
    category, x = category[order], x[order]
    first = np.r_[True, category[1:] != category[:-1]]
    start = np.flatnonzero(first)
    low, high = x[start], x[np.r_[start[1:], x.size] - 1]
    by = np.lexsort((high, low))
    if np.any(high[by][:-1] > low[by][1:]):
        return None
    return np.add.reduceat(first | np.r_[True, x[1:] != x[:-1]], start)


def in_other_words(column: pd.Series, other: pd.Series, name: str) -> str | None:
    """How a column merely repeats ``other``, which is called ``name``, or None.

    It splits the rows into the same groups (another coding, a label) or into parts of them
    (gold, silver and none beside a grant for gold), it keeps them in the same order (another
    unit), or it is the amount of a yes/no treatment: one value in all rows without the
    treatment and never in a row with it.
    """
    known = np.flatnonzero((column.notna() & other.notna()).to_numpy())
    # what holds in all rows holds in some of them, so a thousand settle most cases quickly
    some = [known[:: known.size // 1000]] if known.size > 5000 else []
    for rows in (*some, known):
        words = _repeats(column.iloc[rows], other.iloc[rows], name)
        if words is None:
            break
    return words or None


def _repeats(a: pd.Series, b: pd.Series, name: str) -> str | None:
    """:func:`in_other_words` for rows with both values; "" if one of them never varies."""
    (i, values), (j, levels) = (pd.factorize(v, sort=True) for v in (a, b))
    if min(len(values), len(levels)) < 2:
        return ""
    groups = np.unique(i * len(levels) + j).size
    text = not all(pd.api.types.is_numeric_dtype(v) for v in (a, b))
    if groups == len(values) <= i.size / 2 and (text or len(values) == len(levels)):
        return f"it is {name} in {'other words' if len(values) == len(levels) else 'more detail'}"
    if text:
        return None
    if np.corrcoef(i, j)[0, 1] ** 2 > 0.99999:
        return f"it is {name} in other units"
    for level, words in ((0, "without"), (1, "with")) if set(levels) == {0, 1} else ():
        own = np.unique(i[j == level])
        if own.size == 1 and not np.any(i[j != level] == own[0]):
            return f"it is the amount of {name}: {values[own[0]]:g} in every row {words} it"
    return None


def cut_from(s: pd.Series, numbers: dict[str, np.ndarray]) -> str | None:
    """The number that a category spells in words: an age group is cut from the age.

    Each of its values then covers a stretch of that number of its own, too neatly for
    chance. It changes at 65 by definition, so a change there is no event. Two values are
    left alone, since "65 or older: yes" may be the very rule that gives a pension.
    """
    code = pd.factorize(s)[0]
    for name, x in numbers.items():
        rows = np.flatnonzero((code >= 0) & np.isfinite(x))
        few = rows[:200]  # most pairs of columns are done after a glance
        if few.size == 0 or _stretches(code[few], x[few]) is None:
            continue
        places = _stretches(code[rows], x[rows])
        if places is None or places.size < 3:
            continue
        chance = gammaln(places.size + 1) + gammaln(places + 1).sum() - gammaln(places.sum() + 1)
        if chance < np.log(1e-3):
            return name
    return None


def level_flags(
    categories: dict[str, pd.Series], columns: Collection[str], numbers: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """New yes/no columns for the values of ``categories``, unless ``columns`` has some already.

    Categories cut from one of the ``numbers`` come last when the places are given out.
    """
    known = Counter(made_from(c, columns) for c in columns)
    read = {name: Category(s) for name, s in categories.items() if name not in known}
    long = [c for c in read if not read[c].two and read[c].usable]
    cut = {c for c in long if cut_from(categories[c], numbers)}
    chosen = {name: read[name].tried() for name in read if read[name].two}
    left = MOST_GROUPS - sum(k for c, k in known.items()
                             if c in categories and categories[c].nunique() > 2)
    for name in sorted(long, key=lambda c: (c in cut, len(read[c].usable))):
        chosen[name] = read[name].tried()[:left]
        left -= len(chosen[name])
    return {f"{name} = {value}": read[name].flag(value)
            for name in read for value in chosen.get(name, [])}
