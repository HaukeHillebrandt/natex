"""Deterministic dataset profiler: Stage 0 of the analyst pass, no LLM."""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Calendar-time columns by name: a date or calendar-unit word anywhere in the
# name ("release_date", "days_since_o1", "quarter_idx"), as a WHOLE word — names
# split at punctuation, spaces and capitals, so "candidate", "sentiment" and
# "monthly_income" never match.
_TIME_WORDS = frozenset(
    "date dates datetime timestamp caldate year years yearmonth month months quarter quarters "
    "day days week weeks period periods wave waves "
    # clocks and week numbers written as one word
    "timeperiod timepoint timeindex timeidx timeid timestep timevar starttime endtime "
    "eventtime reltime elapsedtime timetotreat timetotreatment unixtime epochtime "
    "weeknum weekid weekindex weekidx dayindex dayidx".split()
)
# Any other compound in one word ("yearmon", "datadate", "monthindex", "startyear"): one of
# the four calendar words, and all that is left of the word is on this list too. So
# "candidate", "mandate", "update" and "monthly" stay out: "candi", "man", "up", "ly" are not.
_PARTS = (
    "dates? years? months? quarters? day week mon qtr yr mo m q w of start end begin first last "
    "event birth pub release launch filing report trade sale open close visit data fiscal "
    "calendar school model tax election survey index idx id number num no count frac fraction "
    "decimal dec value val code stamp"
).replace(" ", "|")
_TIME_COMPOUND = re.compile(rf"(?:{_PARTS})*(?:date|year|month|quarter)(?:{_PARTS}|s)*")
# "t" and "time" count only as the full name ("t_stat" is a statistic, "Training
# time (hours)" a duration), or in one of these names of a clock. Whatever this
# misses ("hour", "tick") is declared through ``time_column``.
_TIME_NAMES = frozenset({
    "t", "time", "time index", "time idx", "time id", "time step", "time stamp", "time trend",
    "event time", "relative time", "rel time", "elapsed time", "time elapsed", "calendar time",
})
# Event time ("time_to_treatment", "time_since_launch"): a panel has it beside its
# year, so ``time_column`` is taken. "time_to_work" and "time_to_event" are durations.
_EVENT_TIME = re.compile(
    r"(rel |relative )?time (since|(to|until|from|before|after) "
    r"(treat|policy|adopt|reform|launch|intervention))|time2 treat"
)
_NAME_WORD = re.compile(r"(?:[A-Z]+(?![a-z])|[A-Z]?[a-z]+)[0-9]*|[0-9]+")


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    n_unique: int
    missing_frac: float
    is_numeric: bool
    is_binary: bool
    is_time_like: bool
    # Structural-missingness evidence (issue #6): positional row index of the
    # first non-missing cell (None if the column is entirely missing), and the
    # fraction of the column's missing cells that lie in the all-missing row
    # prefix before it (None — never 0.0 — when the column has no missing cell).
    first_valid_index: int | None = None
    prefix_missing_frac: float | None = None
    # Numeric, fully observed, and non-decreasing in row order: such a column
    # can express a row boundary as a declarative ``>=`` filter (issue #6).
    is_monotone: bool = False
    # Counts the rows of the file (1, 2, 3, ... in file order, never from below 0) and is
    # not time. A file with one row per rank, mark or age has such a column too.
    is_row_number: bool = False


@dataclass
class IntakeProfile:
    n_rows: int
    columns: list[ColumnProfile]
    panel_candidates: list[tuple[str, str]] = field(default_factory=list)
    forcing_candidates: list[str] = field(default_factory=list)
    treatment_candidates: list[str] = field(default_factory=list)
    # For every candidate boundary row b (a column's first_valid_index > 0):
    # each monotone column's value AT row b, so a data-blind backend can turn
    # the positional boundary into a value filter (issue #6). JSON round trips
    # turn the int keys into strings; consumers must accept both.
    boundary_values: dict[int, dict[str, float]] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), default=str, indent=1)


def _is_time_name(name: str) -> bool:
    words = [w.lower() for w in _NAME_WORD.findall(name)]
    spaced = " ".join(words)
    return spaced in _TIME_NAMES or bool(_EVENT_TIME.match(spaced)) or any(
        w in _TIME_WORDS or _TIME_COMPOUND.fullmatch(w) for w in words
    )


def _is_time_like(s: pd.Series, name: str) -> bool:
    if _is_time_name(name):
        return True
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        v = s.dropna()
        if len(v) and np.allclose(v, v.round()) and 1800 <= v.min() and v.max() <= 2100:
            return True
    if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
        try:
            pd.to_datetime(s.dropna().head(20), errors="raise", format="mixed")
            return True
        except (ValueError, TypeError):
            return False
    return False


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


def profile(df: pd.DataFrame, time_column: str | None = None) -> IntakeProfile:
    """Profile every column; ``time_column`` (a user declaration) is time-like
    whatever its name and values say."""
    cols: list[ColumnProfile] = []
    for name in df.columns:
        s = df[name]
        numeric = pd.api.types.is_numeric_dtype(s)
        uniq = int(s.nunique(dropna=True))
        vals = set(pd.unique(s.dropna()).tolist()) if uniq <= 2 else set()
        notna = s.notna().to_numpy()
        n_missing = int((~notna).sum())
        # Positional first-valid row: every row before it is missing, so the
        # prefix holds exactly ``first_valid`` of the column's missing cells.
        first_valid = int(np.argmax(notna)) if notna.any() else None
        prefix_frac = first_valid / n_missing if first_valid is not None and n_missing else None
        time_like = str(name) == time_column or _is_time_like(s, str(name))
        cols.append(
            ColumnProfile(
                name=str(name),
                dtype=str(s.dtype),
                n_unique=uniq,
                missing_frac=float(s.isna().mean()),
                is_numeric=bool(numeric),
                is_binary=bool(numeric and uniq <= 2 and vals <= {0, 1, 0.0, 1.0}),
                is_time_like=time_like,
                first_valid_index=first_valid,
                prefix_missing_frac=prefix_frac,
                is_monotone=bool(
                    numeric and len(s) and n_missing == 0 and s.is_monotonic_increasing
                ),
                is_row_number=bool(
                    numeric and uniq > 2 and n_missing == 0 and not time_like
                    and s.iloc[0] >= 0 and (s.diff().iloc[1:] == 1).all()
                ),
            )
        )
    n = len(df)
    monotone_cols = [c.name for c in cols if c.is_monotone]
    boundary_values: dict[int, dict[str, float]] = {
        b: {m: float(df[m].iloc[b]) for m in monotone_cols}
        for b in sorted({c.first_valid_index for c in cols if c.first_valid_index})
    }
    panel: list[tuple[str, str]] = []
    time_cols = [c.name for c in cols if c.is_time_like]
    id_cols = [c.name for c in cols if not c.is_numeric and 1 < c.n_unique < n]
    for u in id_cols:
        for t in time_cols:
            if u != t and df.groupby([u, t]).ngroups >= 0.95 * n:
                panel.append((u, t))
    forcing = [c.name for c in cols
               if c.is_numeric and not c.is_binary and not c.is_row_number and c.n_unique >= 20]
    treatment = [c.name for c in cols if c.is_binary]
    return IntakeProfile(
        n_rows=n, columns=cols, panel_candidates=panel,
        forcing_candidates=forcing, treatment_candidates=treatment,
        boundary_values=boundary_values,
    )
