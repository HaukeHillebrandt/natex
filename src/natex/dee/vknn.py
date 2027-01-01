"""DEE step 1: repair overlapping LoRD3 discoveries into disjoint quasi-experiments.

Algorithm 1 of Jakubowski et al. (JMLR 2023) as printed, without the errors of the
released code (docs/math_audit_final.md):

- repo risk 1: every input is explicit (dataset, discoveries, m_prime, k_prime,
  t_side) -- no module-level ``train_data`` or other global state.
- repo risk 2: the FIRST candidate faces the same per-side support threshold as
  every later one (the paper's repo installed it unchecked).
- repo risk 3: ``projected_center`` is the direct orthogonal projection of the
  member centroid onto the discovery's frozen hyperplane,
  ``centroid - ((centroid - Z_std[center]) @ n) * n`` -- deterministic, no
  random Gram-Schmidt basis, no RNG anywhere in this module.
- audit 23 tie convention: signed distance >= 0 => group 1 (same as the scan);
  Voronoi ownership ties go to the earlier-accepted center, deterministically.
- ``experiment_radius`` says how large a place is and nothing else. The radius in
  the paper's Theorem 1 (audit 7) is another one, the buffer around a left-out
  place; what the theorem is good for is said in ``dee/bma.py``.

All geometry lives in Z_std space (the scan's space). Repair never reads y.

:func:`honest_experiments` runs scan and repair so that no row measures a place
it helped to find; the effects of experiments that did find themselves keep a
good part of the confounding they are meant to remove. :func:`places_along` needs
no scan: it divides the rows around a cutoff that is already known. Of several
cutoffs, in one column or in different ones, every row serves the nearest.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from natex.data.spec import Dataset
from natex.estimate.local2sls import EffectEstimate, local_2sls, wald_estimate
from natex.rdd.lord3 import Discovery, LoRD3Result, lord3_scan
from natex.validate.honest import honest_split
from natex.validate.placebo import placebo_tests
from natex.validate.randomization import randomization_test


@dataclass
class QuasiExperiment:
    """Disjoint local experiment; duck-type-compatible with ``rdd.lord3.Discovery``.

    ``center_index, members, group1, normal`` carry the exact names and types
    the downstream stages expect, so ``local_2sls``, ``placebo_tests``,
    ``density_test`` and ``signed_distance`` work on it unchanged.
    """

    center_index: int  # dataset row index of the accepted center
    members: np.ndarray  # int row indices: k'-NN ball ∩ Voronoi cell, of the measuring rows
    group1: np.ndarray  # bool over members; signed distance >= 0 side (audit 23)
    normal: np.ndarray  # unit normal in Z_std space, frozen from the Discovery
    llr: float  # the discovery LLR that ranked this center
    centroid: np.ndarray  # Z_std[members].mean(axis=0)
    projected_center: np.ndarray  # centroid projected onto the frozen hyperplane
    half: int = 0  # which half of the rows found it (``honest_experiments``)
    cutoff: int = 0  # which of several known cutoffs it lies along


@dataclass
class VKNNResult:
    experiments: list[QuasiExperiment]  # in acceptance order (LLR rank order)
    accepted: np.ndarray  # int ranks into the candidate list that were accepted
    rejected: np.ndarray  # int ranks rejected by the support test
    k_prime: int  # effective k' (clamped to n)
    t_side: int

    @property
    def n_places(self) -> int:
        """Distinct places: each half of the rows finds them for the other, mostly the same."""
        return max(sum(e.half == half for e in self.experiments) for half in (0, 1))


def _ordered_candidates(discoveries: Sequence[Discovery], m_prime: int) -> list[Discovery]:
    """Top-m_prime candidates, defensively re-sorted if llr is not non-increasing."""
    cands = list(discoveries)
    llrs = [d.llr for d in cands]
    if any(llrs[i] < llrs[i + 1] for i in range(len(llrs) - 1)):
        cands.sort(key=lambda d: d.llr, reverse=True)  # stable: equal llr keeps input order
    return cands[: max(int(m_prime), 0)]


def _member_sets(
    Z: np.ndarray, rows: np.ndarray, trial: list[Discovery], balls: dict[int, np.ndarray]
) -> list[np.ndarray]:
    """k'-NN ball ∩ Voronoi cell among ``rows``, for every center in acceptance order.

    Squared distances use one formula per center so exact geometric ties are
    bitwise ties; ``np.argmin`` then awards the row to the EARLIER-accepted
    center (deterministic tie-break).
    """
    d2 = np.stack([((Z[rows] - Z[int(d.center_index)]) ** 2).sum(axis=1) for d in trial])
    owner = np.argmin(d2, axis=0)
    out: list[np.ndarray] = []
    for j, d in enumerate(trial):
        ball = balls[int(d.center_index)]
        out.append(rows[np.sort(ball[owner[ball] == j])])
    return out


def _both_sides_supported(
    Z: np.ndarray, d: Discovery, members: np.ndarray, t_side: int
) -> bool:
    s = (Z[members] - Z[int(d.center_index)]) @ np.asarray(d.normal, dtype=float)
    g1 = s >= 0.0
    return int(g1.sum()) >= t_side and int((~g1).sum()) >= t_side


def voronoi_knn_repair(
    dataset: Dataset,
    discoveries: Sequence[Discovery],
    m_prime: int,
    k_prime: int = 200,
    t_side: int = 30,
    rows: np.ndarray | None = None,
) -> VKNNResult:
    """Forward-stepwise repair of the top-m_prime discoveries into disjoint experiments.

    Tentatively add each LLR-ranked candidate, reassign every accepted center's
    index set to its k'-NN ball intersected with its Voronoi cell (over accepted
    centers only, distances in Z_std), and accept iff EVERY accepted center --
    including the new one and including the very first -- retains >= t_side
    members on both sides of its frozen hyperplane; otherwise reject the
    candidate and restore the previous index sets. RNG-free by construction.

    ``rows`` limits the members to these rows (default: all). The centers need
    not be among them.
    """
    Z = dataset.Z_std
    rows = np.arange(Z.shape[0]) if rows is None else np.sort(np.asarray(rows, dtype=int))
    kq = min(int(k_prime), rows.size)
    cands = _ordered_candidates(discoveries, m_prime)

    balls: dict[int, np.ndarray] = {}
    if cands:
        tree = cKDTree(Z[rows])  # built once; queries cached per center, positions in rows
        for d in cands:
            c = int(d.center_index)
            if c not in balls:
                _, idx = tree.query(Z[c], k=kq)
                balls[c] = np.atleast_1d(np.asarray(idx, dtype=int))

    accepted: list[Discovery] = []
    members: list[np.ndarray] = []
    accepted_ranks: list[int] = []
    rejected_ranks: list[int] = []
    for rank, cand in enumerate(cands):
        trial = accepted + [cand]
        trial_members = _member_sets(Z, rows, trial, balls)
        if all(
            _both_sides_supported(Z, d, mem, t_side)
            for d, mem in zip(trial, trial_members, strict=True)
        ):
            accepted, members = trial, trial_members
            accepted_ranks.append(rank)
        else:
            rejected_ranks.append(rank)  # restore: keep the previous accepted sets

    experiments: list[QuasiExperiment] = []
    for d, mem in zip(accepted, members, strict=True):
        c = int(d.center_index)
        nhat = np.asarray(d.normal, dtype=float)
        s = (Z[mem] - Z[c]) @ nhat
        centroid = Z[mem].mean(axis=0)
        projected = centroid - ((centroid - Z[c]) @ nhat) * nhat
        experiments.append(
            QuasiExperiment(
                center_index=c,
                members=mem,
                group1=s >= 0.0,
                normal=nhat,
                llr=float(d.llr),
                centroid=centroid,
                projected_center=projected,
            )
        )
    return VKNNResult(
        experiments=experiments,
        accepted=np.asarray(accepted_ranks, dtype=int),
        rejected=np.asarray(rejected_ranks, dtype=int),
        k_prime=kq,
        t_side=int(t_side),
    )


def select_m_prime(
    scan_result: LoRD3Result, null_max_llrs: np.ndarray, level: float = 0.95
) -> int:
    """The number of candidates: per-center max LLRs STRICTLY above the null-max quantile.

    ``null_max_llrs`` comes from the phase-1 fitted-null Monte Carlo
    (``validate.randomization.RandomizationReport.null_max_llrs``); this is the
    paper's rule for its road data. The paper calls the number M; its M' counts the
    places left after the repair. Zero is a legal answer (empty candidate list).
    """
    llrs = np.asarray([d.llr for d in scan_result.discoveries], dtype=float)
    if llrs.size == 0:
        return 0
    null = np.asarray(null_max_llrs, dtype=float)
    if null.size == 0:
        raise ValueError("null_max_llrs is empty")
    return int(np.sum(llrs > float(np.quantile(null, level))))


def honest_experiments(
    dataset: Dataset,
    *,
    k: int,
    degree: int = 1,
    null_max_llrs: np.ndarray | None = None,
    q_null: int = 0,
    m_prime: int | None = None,
    k_prime: int = 200,
    t_side: int = 30,
    max_centers: int = 1000,
    rng: np.random.Generator,
) -> VKNNResult:
    """Find places where treatment jumps in one half of the rows, measure them in the other.

    The scan keeps, of all splits of all neighborhoods, those where treatment
    happens to differ most. For the rows that made this choice, luck is part of
    the jump; where an unseen trait drives treatment, the same luck is in the
    outcome, and the local effect drifts back to the plain comparison it is
    meant to correct (it kept 25 to 45% of the confounding in simulations).
    Rows that had no part in the choice are free of it. Both halves take both
    parts, so every row still measures once.

    A place counts when its score exceeds the 95% point of ``null_max_llrs``,
    the maxima of scans without any jump (:func:`select_m_prime`); ``q_null`` > 0
    draws that many here, for the very rows and centers that each half scans.
    Without either, the ``m_prime`` best of every half count, and nothing shows
    that a place is more than a steep part of a smooth curve. At most
    ``max_centers`` neighborhoods per half are scanned, drawn at random. Never
    reads y. ``QuasiExperiment.half`` tells which half found an experiment.
    """
    if null_max_llrs is None and m_prime is None and q_null < 1:
        raise ValueError(
            "pass null_max_llrs or q_null, or m_prime for a fixed number of candidates")
    halves = honest_split(dataset.n, rng=rng)
    parts = []
    for half, (find, measure) in enumerate((halves, halves[::-1])):
        part = Dataset(dataset.df.iloc[find], dataset.spec)
        if np.ptp(part.T) == 0:  # one half without any treated row: nothing to find in it
            continue
        centers = None
        if find.size > max_centers:
            centers = np.sort(rng.choice(find.size, max_centers, replace=False))
        scan = lord3_scan(part, k=min(k, find.size), degree=degree, centers=centers)
        null = null_max_llrs
        if null is None and q_null > 0:
            null = randomization_test(part, scan, Q=q_null, rng=rng, centers=centers,
                                      scan_kwargs={"degree": degree}).null_max_llrs
        m = m_prime if null is None else select_m_prime(scan, null)
        # the half has its own means and spreads: restate its planes in those of the table
        stretch = _spread(dataset.Z) / _spread(part.Z)
        moved = [
            replace(d, center_index=int(find[d.center_index]), members=find[d.members],
                    normal=d.normal * stretch / np.linalg.norm(d.normal * stretch))
            for d in scan.discoveries[:m]
        ]
        found = voronoi_knn_repair(dataset, moved, m, k_prime, t_side, rows=measure)
        for e in found.experiments:
            e.half = half
        parts.append(found)
    return VKNNResult(
        experiments=[e for p in parts for e in p.experiments],
        accepted=np.concatenate([p.accepted for p in parts]) if parts else np.empty(0, int),
        rejected=np.concatenate([p.rejected for p in parts]) if parts else np.empty(0, int),
        k_prime=int(k_prime),
        t_side=int(t_side),
    )


def _spread(z: np.ndarray) -> np.ndarray:
    sd = z.std(axis=0)
    return np.where(sd > 0, sd, 1.0)  # as in Dataset.Z_std


@dataclass(frozen=True)
class Cutoff:
    """A cutoff that is already known, in one of the forcing columns."""

    at: float  # rows at or above it are on the upper side
    across: int = 0  # the forcing column that crosses it
    along: int | None = None  # the forcing column whose values tell its places apart


def nearest_cutoff(
    dataset: Dataset, cutoffs: Sequence[Cutoff], Z: np.ndarray | None = None
) -> np.ndarray:
    """The cutoff to which every row (or every row of ``Z``, in raw units) is nearest, in
    standard deviations of the forcing columns. A row near two of them can measure at one only."""
    Z = dataset.Z if Z is None else Z
    sd = dataset.Z.std(axis=0)
    away = [np.abs(Z[:, c.across] - c.at) / (sd[c.across] or 1.0) for c in cutoffs]
    return np.argmin(away, axis=0)


def places_along(
    dataset: Dataset,
    cutoff: float | Cutoff,
    rows: np.ndarray,
    n_places: int = 8,
    k_prime: int = 400,
    t_side: int = 30,
) -> list[QuasiExperiment]:
    """Places side by side along a known cutoff; a number is one of the first forcing column,
    divided by the second.

    The rows nearest to the cutoff, ``k_prime`` per place, are cut into groups by their values
    along it; every group holds rows from just below and just above. There are at most
    ``n_places`` groups, more than three only with half of ``k_prime`` rows each (the errors of
    many small ones look smaller than they are), and never more than the jump of the treatment
    can carry (t^2 of 20 each): in smaller ones it would be seen only where luck makes it
    large, and the same luck is in the outcome. ``rows`` are those that belong to this cutoff.

    The cutoff is a single number that all rows decided together, so unlike the
    neighbourhoods of a scan these places were not picked for a lucky jump. Never reads y.
    """
    if not isinstance(cutoff, Cutoff):
        cutoff = Cutoff(cutoff, along=1 if dataset.Z.shape[1] > 1 else None)
    x = dataset.Z[rows, cutoff.across]
    far = np.abs(x - cutoff.at)
    reach = [np.sort(far)[min(n_places * k_prime, far.size) - 1]] if far.size else [0.0]
    for side in (x < cutoff.at, x >= cutoff.at):  # a slope needs a few different values
        reach += list(np.unique(far[side])[:5][-1:])
    rows = np.sort(rows[far <= max(reach)])
    whole = _place(dataset, rows, cutoff, t_side)
    if whole is None:
        return []
    jump = local_2sls(dataset.with_outcome(dataset.spec.treatment), whole).first_stage_t
    fewest = min(whole.group1.sum(), (~whole.group1).sum())
    m = min(n_places, max(3, 2 * rows.size / k_prime), fewest / (4 / 3 * t_side),
            np.nan_to_num(jump**2, posinf=np.inf) / 20)
    if cutoff.along is None or m < 2:
        return [whole]
    along = dataset.Z[rows, cutoff.along]
    edges = np.unique(np.quantile(along, np.arange(1, int(m)) / int(m)))
    group = np.searchsorted(edges, along, side="right")
    places = [_place(dataset, rows[group == g], cutoff, t_side) for g in range(edges.size + 1)]
    return [p for p in places if p is not None]


def _place(
    dataset: Dataset, rows: np.ndarray, cutoff: Cutoff, t_side: int
) -> QuasiExperiment | None:
    """These rows as one experiment around the cutoff; None with too few rows on a side."""
    x, k = dataset.Z[rows, cutoff.across], cutoff.across
    above = x >= cutoff.at
    if min(above.sum(), (~above).sum()) < t_side:
        return None
    first = int(rows[above][np.argmin(x[above])])
    centroid = dataset.Z_std[rows].mean(axis=0)
    center = centroid.copy()
    center[k] = dataset.Z_std[first, k]
    return QuasiExperiment(
        center_index=first, members=rows, group1=above, normal=np.eye(center.size)[k],
        llr=float("nan"), centroid=centroid, projected_center=center,
    )


_EFFECT_METHODS = {"2sls": local_2sls, "wald": wald_estimate}


def experiment_effects(
    dataset: Dataset, result: VKNNResult, method: str = "2sls"
) -> list[EffectEstimate]:
    """Local effect at every repaired experiment, in acceptance order.

    Pure delegation: ``QuasiExperiment`` satisfies the Discovery duck-typing
    contract (center_index/members/group1/normal), so the phase-1 estimators
    run unchanged -- frozen-side instrument, HC1 errors, always-on first-stage
    diagnostics, NaN (never 0.0) when underdetermined or the outcome is
    missing. Weak-instrument experiments are flagged, not dropped (audit 10):
    their large SE^2 downweights them in the heteroskedastic GP downstream.
    """
    if method not in _EFFECT_METHODS:
        raise ValueError(f"method must be one of {sorted(_EFFECT_METHODS)}, got {method!r}")
    estimator = _EFFECT_METHODS[method]
    return [estimator(dataset, e) for e in result.experiments]


def _keep(result: VKNNResult, keep: list[bool]) -> VKNNResult:
    """The experiments for which ``keep`` holds; ``rejected`` stays the support test's."""
    mask = np.asarray(keep, dtype=bool)
    return replace(
        result,
        experiments=[e for e, ok in zip(result.experiments, mask, strict=True) if ok],
        accepted=result.accepted[mask] if mask.size else result.accepted.copy(),
    )


def balance_filter(dataset: Dataset, result: VKNNResult, alpha: float = 0.05) -> VKNNResult:
    """Keep experiments whose covariates are continuous at the boundary.

    Reuses the phase-1 placebo battery per experiment (intercept-continuity
    with side-specific trends, HC1, Holm WITHIN experiment -- which drops the
    same ones as the paper's Bonferroni, since the smallest p decides). Reads covariates
    only, never ``y``. Returns a NEW VKNNResult -- the input is unmodified;
    surviving experiments keep their aligned ``accepted`` ranks, and
    ``rejected`` still records support-test rejections only.
    """
    # Issue #34: ``passed`` is None for a VACUOUS battery (nothing testable);
    # only an actual False — a covariate that jumps — drops the experiment.
    return _keep(result, [placebo_tests(dataset, e, alpha=alpha).passed is not False
                          for e in result.experiments])


def strong_experiments(dataset: Dataset, result: VKNNResult) -> VKNNResult:
    """Keep experiments with a clear treatment jump (t^2 >= 10) in the rows that measure it.

    Without a jump the ratio of the two jumps, outcome over treatment, is
    noise around the confounded value. Returns a NEW VKNNResult.
    """
    return _keep(result, [not e.weak_instrument for e in experiment_effects(dataset, result)])


def experiment_radius(dataset: Dataset, e: QuasiExperiment) -> float:
    """The largest distance of a member from the projected center, in Z_std.

    It describes the size of the place. No theorem bounds the error of its effect
    by it. NaN (never 0.0) for an empty experiment.
    """
    if e.members.size == 0:
        return float("nan")
    diff = dataset.Z_std[e.members] - e.projected_center
    return float(np.max(np.linalg.norm(diff, axis=1)))
