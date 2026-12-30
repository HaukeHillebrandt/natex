"""Categories as yes/no columns: "tier = gold" is 1 for gold and 0 for every other tier.

A treatment is often written in words: group = treated, tier = gold, status = open. Every
method here compares 1 with 0, so the frequent values of a category become columns of
their own, named after the column they come from. A column with two values gives one
such column; a longer category gives its most frequent values, a bounded number.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection

import numpy as np
import pandas as pd

SEPARATORS = (";", "|", "\n", ",")
MOST_VALUES = 5  # tried per category with three values or more
MOST_GROUPS = 20  # tried per table, categories with few values first
FEW = 5  # rows that each of two values needs
_REST = {"control", "controls", "comparison", "placebo", "untreated", "never", "none", "other"}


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
        """Of two values the rarer one, or the one that is not the control; else the first few."""
        if not self.two:
            return self.usable[:MOST_VALUES]
        return sorted(self.usable, key=lambda t: t.lower() not in _REST)[-1:]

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


def level_flags(categories: dict[str, pd.Series], columns: Collection[str]) -> dict[str, np.ndarray]:
    """New yes/no columns for the values of ``categories``, unless ``columns`` has some already."""
    known = Counter(made_from(c, columns) for c in columns)
    read = {name: Category(s) for name, s in categories.items() if name not in known}
    short = sorted((c for c in read if not read[c].two), key=lambda c: len(read[c].usable))
    chosen = {name: read[name].tried() for name in read if read[name].two}
    left = MOST_GROUPS - sum(k for c, k in known.items()
                             if c in categories and categories[c].nunique() > 2)
    for name in short:
        chosen[name] = read[name].tried()[:left]
        left -= len(chosen[name])
    return {f"{name} = {value}": read[name].flag(value) for name in read for value in chosen[name]}
