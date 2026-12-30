"""Honest instrument-discovery pipeline (audit item 1 lineage).

``discover_instruments`` splits the rows with ``validate.honest.honest_split``:
``select_instruments`` sees ONLY the discovery half; ``iv_2sls`` (2SLS + Hansen
J + Anderson-Rubin set, on the selected columns) sees ONLY the estimation
half. Because the two halves are disjoint, the selection event is a function
of the discovery half alone and is therefore independent of the estimation
noise — so the J/AR/Wald p-values computed on the estimation half retain
their nominal distributions with NO post-selection correction. This sample
splitting is the pipeline's post-selection guarantee.

A pool of one is not a selection, so there is nothing to protect against: the
single instrument is taken as it is and every row is used for both steps.
Splitting it anyway would make the answer depend on the seed.

Rows that share one draw of an instrument stay together. ``level`` says which
rows those are (default: read off the table by ``iv.assignment``); the split
then deals out whole groups, and selection, first stage, J and Anderson-Rubin
count groups instead of rows.

``honest=False`` selects and estimates on the FULL sample and sets
``extras["caveat"]``: post-selection inference is then NOT corrected — the
same noise that picked the instruments enters the p-values, which are
optimistic to an uncontrolled degree.

Exclusion remains untestable either way (audit item 3 lineage): the
estimation-half Hansen J tests only the overidentifying restrictions given at
least one valid instrument; ``j_p`` is None when just-identified, never a
fabricated value. Audit item 10: first-stage strength is re-checked on the
estimation half by ``iv_2sls`` (HC1 F, ``weak_instrument``) — discovery-half
selection never implies estimation-half relevance.

NaN policy (spec section 5 item 8): an empty selection yields a NaN
``IVEstimate`` with ``extras["reason"] = "empty selection"`` — never 0.0.
Row-level NaN handling is delegated to the components, which drop non-finite
rows and count them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from natex.estimate.iv2sls import IVEstimate, iv_2sls
from natex.iv.assignment import (
    MANY_VALUES,
    Assignment,
    encode,
    find_assignment,
)
from natex.iv.search import InstrumentSearchResult, select_instruments, take_instruments
from natex.validate.honest import honest_split


@dataclass
class InstrumentDiscovery:
    search: InstrumentSearchResult  # fitted on the discovery half (or full sample)
    estimate: IVEstimate | None  # 2SLS + J + AR on the estimation half; None if no outcome
    honest: bool
    n_discovery: int
    n_estimation: int
    extras: dict = field(default_factory=dict)


_DISHONEST_CAVEAT = (
    "post-selection inference not corrected: instruments were selected and "
    "estimated on the same sample, so J/AR/Wald p-values are optimistic"
)


def split_groups(
    level: Assignment, frac: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of a discovery and an estimation part that never share a group."""
    names, group = np.unique(level.codes, return_inverse=True)
    first, _ = honest_split(names.size, frac, rng=rng)
    chosen = np.isin(group, first)
    return np.flatnonzero(chosen), np.flatnonzero(~chosen)


def _names_groups(s: pd.Series, t: np.ndarray, group: np.ndarray | None) -> bool:
    """Is this whole number a name (judge 17) and not a quantity?

    It is when the number itself does not move the treatment ``t`` but the
    groups it stands for do.
    """
    if not pd.api.types.is_numeric_dtype(s):
        return False
    v = s.dropna().to_numpy(dtype=float)
    if np.any(v != np.round(v)) or not MANY_VALUES <= np.unique(v).size < v.size / 5:
        return False
    number, names = (take_instruments(t, np.column_stack([*c.values()]), [*c], cluster=group)
                     for c in (encode(s, t), encode(s, t, as_groups=True)))
    return number.weak and not names.weak and names.pi_post[0] > 0


def choose_instruments(
    df: pd.DataFrame, treatment: str, pool: list[str], level: Assignment,
    first: np.ndarray, rows: np.ndarray, controls: np.ndarray | None = None,
    lam: float | str = "plugin", rng: np.random.Generator | None = None,
) -> tuple[InstrumentSearchResult, dict[str, np.ndarray]]:
    """The instruments that move ``treatment``, judged by the rows ``first``, as columns over ``rows``.

    A single instrument is taken as it is, several go through the Lasso. Each
    set of rows builds its own leave-one-out means, so nothing of the rows used
    for choosing enters the rows used for estimating.
    """
    t = df[treatment].to_numpy(dtype=float)
    group = None if level.by_row else level.codes
    as_groups = {name: _names_groups(df[name].iloc[first], t[first],
                                     None if group is None else group[first]) for name in pool}

    def columns(part: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in pool:
            out.update(encode(df[name].iloc[part], t[part], as_groups[name]))
        return out

    offered = columns(first)
    matrix = np.column_stack([*offered.values()]) if offered else np.empty((first.size, 0))
    part = {"controls": None if controls is None else controls[first],
            "cluster": None if group is None else group[first]}
    if len(pool) > 1:
        search = select_instruments(t[first], matrix, pool_names=[*offered], lam=lam, rng=rng, **part)
    else:
        search = take_instruments(t[first], matrix, [*offered], **part)
    kept = columns(rows)
    return search, {name: kept[name] for name in search.selected if name in kept}


def discover_instruments(
    df: pd.DataFrame,
    treatment: str,
    pool: list[str],
    outcome: str | None = None,
    controls: list[str] | None = None,
    honest: bool = True,
    frac_discovery: float = 0.5,
    lam: float | str = "plugin",
    rng: np.random.Generator | None = None,
    level: Assignment | None = None,
) -> InstrumentDiscovery:
    """Select instruments on a discovery half, estimate + J + AR on the rest.

    ``rng`` is required when several instruments are selected honestly (it
    draws the split) or when ``lam="cv"`` (fold shuffling). Split indices
    (positional row indices into ``df``) are reported in
    ``extras["idx_discovery"]`` / ``extras["idx_estimation"]``, the groups of
    rows that share one draw in ``extras["level"]``. Categorical instruments
    are encoded (:func:`natex.iv.assignment.encode`). ``outcome=None`` runs
    selection only (discovery never reads the outcome) and returns
    ``estimate=None``. See the module docstring for the honesty guarantee and
    its ``honest=False`` caveat.
    """
    missing = [
        col
        for col in [treatment, *pool, *(controls or []), *([outcome] if outcome else [])]
        if col not in df.columns
    ]
    if missing:
        raise ValueError(f"column(s) not in df: {missing}")
    if not 0.0 < frac_discovery < 1.0:
        raise ValueError(f"frac_discovery must be in (0, 1), got {frac_discovery}")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
    select = len(pool) > 1
    if select and honest and rng is None:
        raise ValueError("pass an explicit numpy Generator (honest=True draws the row split)")

    if level is None:
        level = min((find_assignment(df, name) for name in pool), key=lambda a: a.n_groups,
                    default=Assignment(np.arange(len(df)), len(df)))
    c_full = df[list(controls)].to_numpy(dtype=float) if controls else None

    extras: dict = {"level": level}
    idx_d = idx_e = np.arange(len(df))
    if select and honest:
        idx_d, idx_e = split_groups(level, frac_discovery, rng)
    elif select:
        extras["caveat"] = _DISHONEST_CAVEAT
    extras["idx_discovery"] = idx_d
    extras["idx_estimation"] = idx_e

    search, columns = choose_instruments(df, treatment, pool, level, idx_d, idx_e, c_full, lam, rng)
    estimate: IVEstimate | None = None
    if outcome is not None:
        estimate = iv_2sls(
            df[outcome].to_numpy(dtype=float)[idx_e], df[treatment].to_numpy(dtype=float)[idx_e],
            np.column_stack([*columns.values()]) if columns else np.empty((idx_e.size, 0)),
            controls=None if c_full is None else c_full[idx_e],
            cluster=None if level.by_row else level.codes[idx_e],
        )
        if not columns:
            estimate.extras["reason"] = "empty selection"

    return InstrumentDiscovery(
        search=search,
        estimate=estimate,
        honest=honest,
        n_discovery=int(len(idx_d)),
        n_estimation=int(len(idx_e)),
        extras=extras,
    )
