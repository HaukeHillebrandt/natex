"""DEE family: a debiased effect surface over validated rdd discoveries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from natex.dee.debias import dee_debias
from natex.discover import _effective_budget
from natex.intake.analyst import IntakeReport
from natex.rdd.lord3 import lord3_scan
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import nanmean, FamilyResult
from natex.survey.families.rdd import rdd_dataset
from natex.survey.registry import DeclaredInputs, FAMILIES


# dee query lattice: fewer points per forcing dim than the CLI debias
# default (15) — the survey favors breadth over surface resolution.
_DEE_GRID = 8


def run_dee(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    # The survey() loop already gated on a CREDIBLE rdd family result; this
    # runner rebuilds the same rdd Dataset and debiases over its discoveries.
    ds = rdd_dataset(df, intake)
    eff = _effective_budget(intake.search_plan, budget)
    scan = lord3_scan(ds, k=int(eff["k"]), degree=1, rng=fam_rng)
    # query lattice: _DEE_GRID points per forcing dim over observed ranges
    axes = [
        np.linspace(ds.Z[:, j].min(), ds.Z[:, j].max(), _DEE_GRID)
        for j in range(ds.Z.shape[1])
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    query = np.column_stack([m.ravel() for m in mesh])
    res = dee_debias(
        ds, query, scan, m_prime=min(10, len(scan.discoveries)), rng=fam_rng
    )
    n_experiments = len(res.vknn.experiments)
    n_used = int(np.asarray(res.used, dtype=bool).sum())
    # Figure payload (task 7): forest of per-experiment local-2SLS taus.
    artifacts.update(
        tau=[e.tau for e in res.effects], se=[e.se for e in res.effects]
    )
    key_numbers = {
        "w_debias": res.weights.w_debias,
        "n_experiments": n_experiments,
        "n_experiments_used": n_used,
        "mean_cate_raw": nanmean(res.cate_raw),
        "mean_cate_debiased": nanmean(res.cate_debiased),
        "mean_cate_direct": nanmean(res.cate_direct),
    }
    diagnostics = {
        "caveats": [FAMILIES["dee"].caveat],
        "weights_strategy": res.weights.strategy,
        "scan_k": int(eff["k"]),
        "n_query": int(query.shape[0]),
        "n_experiments_used_bias": res.diagnostics.get("n_experiments_used_bias"),
        "dropped_experiments": res.diagnostics.get("dropped"),
    }
    if "reason" in res.diagnostics:
        # A degenerate experiment ensemble is a surface that could not be fitted.
        status, reason = "inconclusive", str(res.diagnostics["reason"])
    else:
        # Documented status-semantics stretch: dee is a surface fit, not a
        # hypothesis test — "credible" here means the fit completed with a
        # usable experiment ensemble (the method card explains).
        status = "credible"
        reason = f"debiased CATE surface fitted over {n_used} experiments"
    return FamilyResult(
        family="dee", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )
