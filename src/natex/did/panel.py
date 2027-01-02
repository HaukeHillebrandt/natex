"""Categorical panel data layer for the DiD (SuDDDS) scan.

Records are coded onto m categorical dimensions (value codes 0..k_j-1 per
dimension j). Subsets are conjunctions over dimensions of unions over values:
``s = {i : code[i, j] in V_j for every dim j}``, represented as per-dimension
boolean masks over value codes; the all-True state is s = D.

The panel carries the outcome ``y`` only as luggage for the estimation stage —
THE SCAN NEVER READS IT.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from natex.data.levels import made_from
from natex.data.spec import Dataset
from natex.words import all_of

FOLLOWED = 0.8  # share of combinations seen in two periods or more: about three rows for each


def quantile_bins(x: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Code a numeric column into ``bins`` quantile bins.

    Returns ``(codes, edges)`` where ``codes`` are int64 in ``0..b-1`` and
    ``edges`` are the (strictly increasing) bin edges after collapsing
    duplicate quantiles — ties can yield fewer effective bins, which is fine.
    Bins are left-closed: code j means ``edges[j] <= x < edges[j+1]`` (the top
    bin is closed on both sides). ``x`` must be finite (Dataset already dropped
    NaN scan rows).
    """
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("quantile_bins requires finite x (drop NaN/inf rows first)")
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}")
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bins + 1)))
    # Interior edges only: min/max never split; empty interior -> single bin 0.
    codes = np.searchsorted(edges[1:-1], x, side="right").astype(np.int64)
    return codes, edges


def _profile_id(codes: np.ndarray) -> np.ndarray:
    """Dense id of each row's combination of codes, in lexicographic order.

    Only combinations that occur are numbered: with the unit as a dimension the
    full grid (units x attribute values) would be far larger than the data.
    """
    if codes.shape[1] == 0:
        return np.zeros(codes.shape[0], dtype=np.int64)
    return np.unique(codes, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


@dataclass
class CategoricalPanel:
    """Coded panel: n records over m categorical dimensions plus (t, theta, y, unit)."""

    codes: np.ndarray  # (n, m) int64 value codes, 0..k_j-1 per dimension
    dim_names: list[str]  # length m
    dim_values: list[np.ndarray]  # per-dim decoded original values (index = code)
    t: np.ndarray  # (n,) float time
    theta: np.ndarray  # (n,) float treatment
    y: np.ndarray | None  # (n,) outcome or None; the SCAN NEVER READS IT
    unit: np.ndarray  # (n,) int64 unit codes, dense 0..n_units-1
    unit_values: np.ndarray  # decoded unit labels (index = code)
    # raw time = t + t_origin (issue #27): nonzero only when an integer time
    # column needed origin normalization to survive float64 conversion; every
    # reported t0/window then lives in the shifted coordinates.
    t_origin: float = 0.0
    unit_name: str | None = None  # the unit column, when the table has one
    left_out: dict[str, str] = field(default_factory=dict)  # covariates that are no dim, and why
    _profile_id: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def n(self) -> int:
        return self.codes.shape[0]

    @property
    def m(self) -> int:
        return self.codes.shape[1]

    @property
    def dim_sizes(self) -> tuple[int, ...]:
        return tuple(len(v) for v in self.dim_values)

    @property
    def profile_id(self) -> np.ndarray:
        """(n,) int64 id of the record's combination of codes, 0..P-1 (cached)."""
        if self._profile_id is None:
            self._profile_id = _profile_id(self.codes)
        return self._profile_id

    @property
    def followed(self) -> float:
        """Share of the combinations of values that were seen in more than one period."""
        seen = np.unique(np.column_stack([self.profile_id, self.t]), axis=0)[:, 0].astype(int)
        return float(np.mean(np.bincount(seen) > 1))

    @property
    def thin(self) -> bool:
        """The rows are people or events without a unit, and most combinations of what describes
        them were seen only once: they cannot be compared with themselves."""
        return self.unit_name is None and self.m > 1 and self.followed < FOLLOWED

    def select(self, dims: list[int]) -> CategoricalPanel:
        """The same records described by some of the dimensions."""
        return replace(self, codes=self.codes[:, dims],
                       dim_names=[self.dim_names[j] for j in dims],
                       dim_values=[self.dim_values[j] for j in dims])

    def subset_mask(self, included: list[np.ndarray]) -> np.ndarray:
        """(n,) bool from per-dim value masks (conjunction of unions).

        ``included[j]`` is a boolean mask of length k_j over dimension j's value
        codes; a record is in the subset iff every dimension's code is included.
        """
        if len(included) != self.m:
            raise ValueError(f"expected {self.m} per-dimension masks, got {len(included)}")
        mask = np.ones(self.n, dtype=bool)
        for j, inc in enumerate(included):
            inc = np.asarray(inc, dtype=bool)
            if inc.shape != (self.dim_sizes[j],):
                raise ValueError(
                    f"mask for dim {j} ({self.dim_names[j]}) has shape {inc.shape}, "
                    f"expected ({self.dim_sizes[j]},)"
                )
            mask &= inc[self.codes[:, j]]
        return mask


def fixed_attributes(df: pd.DataFrame, unit: str, columns: list[str]) -> list[str]:
    """The columns that say something lasting about a unit: complete and never changing.

    Only these may define a treated group. A column that moves over time can carry
    the outcome (sales next to profit) or the period after the policy, and one with
    gaps would silently delete the rows where it is missing.
    """
    if not columns:
        return []
    held = df.groupby(unit, sort=False)[columns].nunique().le(1).all()
    return [c for c in columns if held[c] and df[c].notna().all()]


def only_dates(df: pd.DataFrame, time: str, columns: list[str]) -> list[str]:
    """The columns with one value per date, such as "post" or "era": they name a period, no
    group."""
    if not columns or 2 * df[time].nunique() > len(df):  # hardly a date has two rows to compare
        return []
    one = df.groupby(time, sort=False)[columns].nunique().le(1).all()
    return [c for c in columns if one[c]]


def why_left_out(
    df: pd.DataFrame, columns: list[str], time: str, unit: str | None
) -> dict[str, str]:
    """Why these columns do not describe a treated group: column -> reason.

    Yes/no columns made from another one ("region = north") are not listed beside it.
    """
    columns = [c for c in columns if made_from(c, df.columns) is None]
    if not columns:
        return {}
    if unit is not None:
        moves = df.groupby(unit, sort=False)[columns].nunique().gt(1).any()
        first = {c: "the values change within a unit" for c in columns if moves[c]}
    else:
        first = dict.fromkeys(only_dates(df, time, columns), "the values tell only the period")
    return {c: first.get(c, "some values are missing" if df[c].isna().any() else
                         "the values name single rows or tell the time") for c in columns}


def told_again(dataset: Dataset) -> dict[str, str]:
    """The covariates that only tell the treatment or the outcome once more -> how."""
    return {c: why if why.startswith(("it is", "the ")) else f"it is {why}"
            for c, why in dataset.repeats.items() if made_from(c, dataset.df.columns) is None}


def left_out_notes(left_out: dict[str, str]) -> list[str]:
    """A sentence for every reason of :func:`why_left_out`."""
    return [f"not used to describe the group, because {why}: "
            f"{all_of([c for c, reason in left_out.items() if reason == why])}"
            for why in dict.fromkeys(left_out.values())]


def build_panel(
    dataset: Dataset, dims: list[str] | None = None, bins: int = 4
) -> CategoricalPanel:
    """Code a Dataset (with ``spec.time`` set) into a CategoricalPanel.

    ``dims`` are the columns that may define the treated group. By default these
    are the covariates that never change within a unit, plus the unit itself:
    the group must be known before the policy, so a column that moves over time
    (sales, profit) is not used, and any set of units can be named. Without a
    unit column every covariate is a dimension that differs within a date.
    ``left_out`` holds the others with the reason, for the notes of the search.
    Non-numeric dims and numeric dims with <= ``bins`` distinct values are coded
    by their sorted unique values (so a binary 0/1 column keeps its two values);
    other numeric dims get ``quantile_bins(bins)`` with bin-midpoint decoded
    values. ``unit`` defaults to ``spec.unit``; when absent it falls back to the
    profile id (dependence-preserving nulls then treat each profile as one unit).
    """
    spec = dataset.spec
    if spec.time is None:
        raise ValueError("build_panel requires dataset.spec.time to be set")
    left_out = {}
    if dims is None:
        columns = [c for c in spec.covariates if c not in (spec.time, spec.unit)]
        if spec.unit is not None:
            dims = fixed_attributes(dataset.df, spec.unit, columns)
        else:
            period = only_dates(dataset.df, spec.time, columns)
            dims = [c for c in columns if c not in period]
        left_out = told_again(dataset) | why_left_out(
            dataset.df, [c for c in columns if c not in dims], spec.time, spec.unit)
        dims += [spec.unit] * (spec.unit is not None)
    missing = [c for c in dims if c not in dataset.df.columns]
    if missing:
        raise ValueError(f"panel dims not in dataframe: {missing}")

    codes_cols: list[np.ndarray] = []
    dim_values: list[np.ndarray] = []
    for name in dims:
        col = dataset.df[name]
        if name != spec.unit and pd.api.types.is_numeric_dtype(col) and col.nunique() > bins:
            x = col.to_numpy(dtype=float)
            cj, edges = quantile_bins(x, bins)
            values = edges.copy() if edges.size < 2 else (edges[:-1] + edges[1:]) / 2.0
        else:
            cj, uniques = pd.factorize(col, sort=True)
            cj = cj.astype(np.int64)
            values = np.asarray(uniques)
        codes_cols.append(cj)
        dim_values.append(values)
    n = dataset.n
    codes = (
        np.column_stack(codes_cols).astype(np.int64) if codes_cols else np.zeros((n, 0), np.int64)
    )

    if spec.unit is not None:
        uc, uvals = pd.factorize(dataset.df[spec.unit], sort=True)
        unit = uc.astype(np.int64)
        unit_values = np.asarray(uvals)
    else:
        # No unit column: treat each covariate profile as one unit (documented
        # assumption for the dependence-preserving panel nulls).
        unit = _profile_id(codes)
        unit_values = np.unique(unit)

    # Issue #27: float64 ulp exceeds the time gaps at large integer
    # magnitudes (e.g. ns-since-epoch: ulp at 1e18 is 128), silently merging
    # distinct time points. Integer columns are shifted by their minimum in
    # exact native arithmetic BEFORE conversion (offset kept in t_origin);
    # anything still collapsing fails loudly, never silently.
    t_col = dataset.df[spec.time]
    n_raw_times = int(t_col.nunique())
    t = t_col.to_numpy(dtype=float)
    t_origin = 0.0
    if np.unique(t).size < n_raw_times and pd.api.types.is_integer_dtype(t_col):
        t_raw = t_col.to_numpy()
        origin = t_raw.min()
        t = (t_raw - origin).astype(float)
        t_origin = float(origin)
    if np.unique(t).size < n_raw_times:
        raise ValueError(
            f"time column {spec.time!r} loses distinct values under float64 "
            f"conversion ({n_raw_times} raw vs {np.unique(t).size} converted); "
            "rescale to coarser units (e.g. ns -> s or days)"
        )

    return CategoricalPanel(
        codes=codes,
        dim_names=list(dims),
        dim_values=dim_values,
        t=t,
        theta=dataset.T,
        y=dataset.y,
        unit=unit,
        unit_values=unit_values,
        t_origin=t_origin,
        unit_name=spec.unit,
        left_out=left_out,
    )
