"""Dataset abstraction: column-role mapping plus numeric views used by the scan."""

from __future__ import annotations

import copy
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, model_validator

from natex.data.files import read_table
from natex.data.levels import in_numbers, in_other_words, made_from, other_values
from natex.data.parse import (
    code_text,
    counts_rows,
    is_calendar_counter,
    is_code,
    typed_frame,
    with_columns,
)

MOST_VALUES = 10  # of a category among the controls; and at least 20 rows per value
FEWEST_VALUES = 10  # for the paper's scan; with 6 it took 7 of 40 smooth rises for a jump
MOST_NAMES = 0.9  # as many values per row: such a column names the rows, not a group


def group_columns(df: pd.DataFrame, columns: list[str], time: str, unit: str | None) -> list[str]:
    """The columns that can say who was treated: known for every row, telling no time, and no
    name or number of single rows."""
    no_group = {*time.split(" + ")}
    for c in columns:
        number = pd.api.types.is_numeric_dtype(df[c])
        x = df[c].to_numpy(dtype=float, na_value=np.nan) if number else None
        if number and is_calendar_counter(c, x):
            no_group.add(c)
        elif not number or is_code(c, x) or counts_rows(x):
            if df[c].nunique() > MOST_NAMES * len(df):
                no_group.add(c)
    return [c for c in columns if c in (time, unit) or c not in no_group and df[c].notna().all()]


def measurements(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """The columns that measure something: numbers with more than two values, and no ids."""
    return [c for c in columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2
            and not is_code(c, df[c].to_numpy(dtype=float, na_value=np.nan))]


class DatasetSpec(BaseModel):
    """Column-role mapping bound to a :class:`Dataset`.

    Invariant: forcing columns are always covariates (the scan's background
    treatment model must condition on them). Any forcing column missing from
    ``covariates`` is auto-unioned in at construction — order-preserving,
    silent — so direct Python-API construction matches ``Dataset.from_csv``
    semantics instead of raising (issue #39).
    """

    treatment: str
    outcome: str | None = None
    forcing: list[str]  # may be [] (DiD-only datasets have no forcing variable)
    covariates: list[str]  # auto-unioned with forcing, see validator below
    time: str | None = None
    unit: str | None = None  # cross-sectional unit id column (e.g. "state")

    @model_validator(mode="after")
    def _union_forcing_into_covariates(self) -> "DatasetSpec":
        # Issue #39: the mismatched state used to error later, at Dataset()
        # construction only — so silently repairing it here is strictly
        # backward compatible and serves every construction path uniformly
        # (Python API, from_csv, discover rebuilds, survey runner).
        missing = [f for f in self.forcing if f not in self.covariates]
        if missing:
            self.covariates = [*self.covariates, *missing]
        return self


class Dataset:
    spread: tuple[str, ...] = ()  # running variables whose equal values were moved apart
    _recorded: Dataset | None = None

    def __init__(self, df: pd.DataFrame, spec: DatasetSpec):
        # Every declared role is validated eagerly — outcome included (issue
        # #26: a missing outcome column must fail here, not as a raw KeyError
        # from ``ds.y`` after an expensive discovery scan). Only the column's
        # EXISTENCE is checked: NaN outcome values stay tolerated (LSO policy).
        roles = [spec.treatment, *([spec.outcome] if spec.outcome is not None else []),
                 *spec.forcing, *spec.covariates]
        missing = [c for c in roles if c not in df.columns]
        if missing:
            raise ValueError(f"columns not in dataframe: {missing}")
        bad = [c for c in spec.forcing if not pd.api.types.is_numeric_dtype(df[c])]
        if bad:
            raise ValueError(f"forcing columns must be numeric: {bad}")
        # Unreachable through validated construction — DatasetSpec auto-unions
        # forcing into covariates (issue #39). Kept as a loud guard against
        # validator bypasses: ``model_copy(update=...)`` and plain attribute
        # assignment skip pydantic validation.
        if not set(spec.forcing) <= set(spec.covariates):
            raise ValueError("forcing columns must be a subset of covariates")
        if spec.time is not None:
            if spec.time not in df.columns:
                raise ValueError(f"time column not in dataframe: {spec.time}")
            if not pd.api.types.is_numeric_dtype(df[spec.time]):
                raise ValueError(f"time column must be numeric: {spec.time}")
        if spec.unit is not None and spec.unit not in df.columns:
            raise ValueError(f"unit column not in dataframe: {spec.unit}")
        # A yes/no column made from another covariate adds nothing to it. What tells the
        # treatment once more (the category it is a value of, its label, its amount) would
        # explain the treatment completely, and what tells the outcome would let the search
        # read the outcome.
        self._left_out: dict[str, str] = {}
        others = {c: why for name in (spec.outcome, spec.treatment) if name is not None
                  for c, why in other_values(df, name).items()}
        for c in spec.covariates:
            if c in (*spec.forcing, spec.time, spec.unit):
                continue
            parent = made_from(c, df.columns)
            if parent in spec.covariates:
                self._left_out[c] = f"made from {parent}"
            for role, name in (("outcome", spec.outcome), ("treatment", spec.treatment)):
                source = made_from(name, df.columns)
                if source is not None and source in (c, parent):
                    self._left_out[c] = f"the {role} is one of its values"
                elif name is not None and (again := in_other_words(df[c], df[name], name)):
                    self._left_out[c] = again
            if c not in self._left_out and c in others:
                self._left_out[c] = others[c]
        if self._left_out:
            kept = [c for c in spec.covariates if c not in self._left_out]
            spec = spec.model_copy(update={"covariates": kept})
        # Rows are dropped only where a column that defines the design is unknown: the
        # treatment, the running variables, time and unit, and, in a search for a treated
        # group (a time but no running variable), the covariates that define groups. Never
        # for the outcome, which discovery does not read, or a control: X fills its gaps.
        # +/-inf counts as missing too (issue #20): dropna leaves inf through,
        # after which Z_std is all-NaN (mean/std over inf), build_geometry
        # crashes far from the cause, and inf in the treatment silently flips
        # treatment_is_binary. Same silent-drop remedy as the NaN policy.
        extra = [c for c in (spec.time, spec.unit) if c is not None]
        groups = spec.covariates if spec.time is not None and not spec.forcing else []
        scan_cols = list(dict.fromkeys([spec.treatment, *spec.forcing, *groups, *extra]))
        # Row-loss bookkeeping (issue #1): the deletion policy is by design,
        # but it must never be silent. Every row with a missing/non-finite scan
        # value IS dropped, so each column's bad count among the INPUT rows is
        # exactly the loss attributable to it. Lossless columns are absent —
        # ints only, no fabricated zeros (NaN-never-0.0 lineage).
        self.n_rows_input = len(df)
        # The raw pre-deletion frame (issue #30): per-candidate rebuilds in
        # ``natex.discover`` must re-run listwise deletion from the ORIGINAL
        # rows once a foreign outcome leaves the covariates — rebuilding from
        # the already-truncated ``self.df`` makes those rows unrecoverable and
        # silently defeats this very bookkeeping. A reference, not a copy:
        # ``dropna`` below already returns a new frame.
        self.df_input = df
        dropped: dict[str, int] = {}
        for c in scan_cols:
            if pd.api.types.is_numeric_dtype(df[c]):
                bad = ~np.isfinite(df[c].to_numpy(dtype=float, na_value=np.nan))
            else:
                bad = df[c].isna().to_numpy()
            if bad.any():
                dropped[c] = int(bad.sum())
        self.nan_dropped_by_column = dropped
        clean = df.dropna(subset=scan_cols)
        num_cols = [c for c in scan_cols if pd.api.types.is_numeric_dtype(clean[c])]
        if num_cols:
            clean = clean.loc[np.isfinite(clean[num_cols].to_numpy(dtype=float)).all(axis=1)]
        self.df = clean.reset_index(drop=True)
        self.spec = spec
        self.read_as: dict[str, str] = {}  # from a file: how a column became numbers

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        treatment: str,
        outcome: str | None = None,
        forcing: list[str] | None = None,
        covariates: str | list[str] = "auto",
        time: str | None = None,
        unit: str | None = None,
    ) -> "Dataset":
        df, read_as = typed_frame(read_table(path))
        treatment, outcome = (c and in_numbers(c, df) for c in (treatment, outcome))
        if covariates == "auto":
            covariates = [c for c in df.columns if c not in (treatment, outcome)]
            if time is not None and not forcing:
                covariates = group_columns(df, covariates, time, unit)
        if forcing is None:
            forcing = measurements(df, covariates)
        spec = DatasetSpec(
            treatment=treatment,
            outcome=outcome,
            forcing=forcing,
            covariates=list(covariates),
            time=time,
            unit=unit,
        )
        dataset = cls(df, spec)
        dataset.read_as = read_as
        return dataset

    def with_outcome(self, outcome: str) -> "Dataset":
        """Row-aligned copy of this dataset with ``outcome`` as the outcome column.

        Rows, listwise deletion and bookkeeping are shared untouched (the
        outcome never drives deletion), so a discovery's ``members`` index the
        copy exactly as they index ``self`` — this is how one scanned boundary
        is estimated against every candidate outcome without rescanning.
        """
        if outcome not in self.df.columns:
            raise ValueError(f"columns not in dataframe: {[outcome]}")
        other = copy.copy(self)
        other.spec = self.spec.model_copy(update={"outcome": outcome})
        return other

    def with_treatment(self, values: np.ndarray) -> "Dataset":
        """The same rows and the same background with another treatment, such as one that was
        drawn from the background to see what chance alone finds."""
        self.X  # what the background leaves out depends on the treatment: settle it here
        other = copy.copy(self)
        other.df = with_columns(self.df, {self.spec.treatment: values})
        return other

    def spread_ties(self, rng: np.random.Generator) -> Dataset:
        """The same rows with equal values of a running variable moved apart at random.

        The paper's scan cuts between rows. Twenty rows of age 15 leave it nothing to cut, and
        the cutoff stays hidden. Every value that occurs more than once moves by a random
        amount, at most half-way to the next recorded one: 14 stays below 15, and the space
        between them fills up. A column with fewer than ``FEWEST_VALUES`` values stays as it is,
        because a smooth rise in few steps looks like a jump.

        Call it once and give the copy to every step; ``recorded`` leads back to the table.
        Without equal values this is the dataset itself, and no random number is drawn.
        """
        moved = {}
        for c in self.spec.forcing:
            x = self.df[c].to_numpy(dtype=float)
            values, at, count = np.unique(x, return_inverse=True, return_counts=True)
            if values.size < FEWEST_VALUES or count.max() == 1:
                continue
            half = np.diff(values) / 2
            below, above = np.r_[half[0], half][at], np.r_[half, half[-1]][at]
            u = rng.uniform(-0.999, 0.999, x.size)
            moved[c] = np.where(count[at] > 1, x + u * np.where(u < 0, below, above), x)
        if not moved:
            return self
        other = copy.copy(self)
        other.__dict__.pop("X", None)
        other.df = with_columns(self.df, moved)
        other.spread, other._recorded = tuple(moved), self
        return other

    @property
    def recorded(self) -> Dataset:
        """The dataset before :meth:`spread_ties`: the same rows in the same order."""
        return self if self._recorded is None else self._recorded

    @property
    def n(self) -> int:
        return len(self.df)

    @property
    def n_rows_used(self) -> int:
        """Rows the scan actually sees: ``n_rows_input`` minus listwise deletion."""
        return len(self.df)

    def top_row_loss(self, m: int = 3) -> dict[str, int]:
        """The ``m`` largest per-column row losses, descending (ties by name)."""
        items = sorted(self.nan_dropped_by_column.items(), key=lambda kv: (-kv[1], kv[0]))
        return dict(items[:m])

    @property
    def T(self) -> np.ndarray:
        return self.df[self.spec.treatment].to_numpy(dtype=float)

    @property
    def y(self) -> np.ndarray | None:
        if self.spec.outcome is None:
            return None
        return self.df[self.spec.outcome].to_numpy(dtype=float)

    @property
    def Z(self) -> np.ndarray:
        return self.df[self.spec.forcing].to_numpy(dtype=float)

    @property
    def Z_std(self) -> np.ndarray:
        z = self.Z
        sd = z.std(axis=0, ddof=0)
        sd[sd == 0] = 1.0
        return (z - z.mean(axis=0)) / sd

    def standardize(self, z: np.ndarray) -> np.ndarray:
        """Map raw forcing-space points to Z_std coordinates.

        Uses the SAME per-column moments as ``Z_std`` (mean and sd with
        ddof=0, zero-sd columns pass through unscaled), so
        ``standardize(self.Z)`` is bitwise equal to ``self.Z_std``.
        """
        z = np.asarray(z, dtype=float)
        Z = self.Z
        if z.ndim != 2 or z.shape[1] != Z.shape[1]:
            raise ValueError(f"expected shape (m, {Z.shape[1]}) in forcing space, got {z.shape}")
        sd = Z.std(axis=0, ddof=0)
        sd[sd == 0] = 1.0
        return (z - Z.mean(axis=0)) / sd

    def covariate_table(self) -> tuple[pd.DataFrame, dict[str, str]]:
        """The covariates in numbers, and the ones left out with the reason.

        A category becomes one yes/no column per value; missing cells stay missing.
        Left out are names, ids and free text (one column per row would explain any
        treatment), categories with too many values for the number of rows, columns
        made from another covariate, the treatment or the outcome told once more (a label, an
        amount), and columns reported for one treatment group only (the dose of a drug
        follows from taking it).
        """
        excluded = dict(self._left_out)
        T = self.T if self.treatment_is_binary else np.zeros(self.n)
        numbers: dict[str, np.ndarray] = {}
        dummies: list[pd.DataFrame] = []
        for c in self.spec.covariates:
            s = self.df[c]
            x = (s.to_numpy(dtype=float, na_value=np.nan)
                 if pd.api.types.is_numeric_dtype(s) else None)
            reported = np.unique(T[s.notna().to_numpy()])
            if reported.size == 0:
                excluded[c] = "empty"
            elif reported.size < np.unique(T).size:
                excluded[c] = f"reported only where {self.spec.treatment} = {reported[0]:g}"
            elif x is not None and (c in self.spec.forcing or not is_code(c, x)):
                numbers[c] = np.where(np.isfinite(x), x, np.nan)
            else:
                s = s if x is None else code_text(x)
                values, known = s.nunique(), int(s.notna().sum())
                if values > 0.5 * known and values > 2:
                    excluded[c] = "names, ids or free text"
                elif values > max(2, min(MOST_VALUES, self.n // 20)):
                    excluded[c] = f"{values} different values, too many for {self.n} rows"
                else:
                    one = pd.get_dummies(s, prefix=c, dtype=float).reset_index(drop=True)
                    one[s.isna().to_numpy()] = np.nan
                    dummies.append(one)
        return pd.concat([pd.DataFrame(numbers, index=range(self.n)), *dummies], axis=1), excluded

    @property
    def excluded(self) -> dict[str, str]:
        """Covariates that the background model of the treatment does not use, and why."""
        return self.covariate_table()[1]

    @cached_property
    def X(self) -> np.ndarray:
        """Covariates of the background model. A gap is filled with the average of its column,
        which says nothing about the row: a mark for gaps would often tell who was treated."""
        table = self.covariate_table()[0]
        return table.fillna(table.mean()).to_numpy(dtype=float)

    @property
    def treatment_is_binary(self) -> bool:
        vals = np.unique(self.T[~np.isnan(self.T)])
        return vals.size <= 2 and set(vals.tolist()) <= {0.0, 1.0}
