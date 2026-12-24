"""``natex.discover()``: budget-aware discovery orchestration (spec 6b).

A :class:`~natex.intake.plans.SearchPlan` ORDERS the scan, it never truncates
it: ranked plan candidates run first at full resolution, the exhaustive
remainder (derived from the bound dataset spec) still runs within budget, and
the report ALWAYS records what was and wasn't searched — every enumerated
configuration becomes a :class:`ConfigRecord` with status ``scanned``,
``skipped_budget``, ``failed`` or ``invalid``. Budget cuts and per-config
failures are recorded, never dropped, and never fabricate numbers
(``llr``/``p_value`` stay ``None``; NaN serializes to null, never 0).

Statistics are reused verbatim from the scan/validate/estimate modules —
this module adds NO new inference code (audit 1 lineage) except one
multiplication: the best configuration's p times the number scanned
(:func:`_correct_for_search`). Discovery never
reads the outcome; effects are estimated only when the candidate names one.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.spec import MIN_RUNNING_VALUES, Dataset, DatasetSpec
from natex.did.controls import gess_control
from natex.did.effects import did_effect, tau_randomization_test, treatment_shift
from natex.did.suddds import (
    default_panel,
    nothing_to_compare,
    one_date_switch,
    resolve_default_model,
    suddds_scan,
)
from natex.estimate.local2sls import local_2sls, wald_estimate
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.intake.profiler import IntakeProfile, mechanical_step_column
from natex.jsonutil import jsonable
from natex.llm import GuidanceBackend, GuidanceLog, GuidanceRequest, LoggedBackend
from natex.rdd.lord3 import LoRD3Result, lord3_scan
from natex.scan.coarse import coarse_to_fine_scan, coarse_to_fine_search
from natex.scan.geometry import build_geometry
from natex.validate.density import density_test
from natex.validate.panel import (
    anticipation_test,
    composition_test,
    panel_randomization_test,
)
from natex.validate.placebo import placebo_tests
from natex.validate.randomization import randomization_test

# report_top_m (issue #36): length of the per-discovery localization table in
# every scanned config's summary; the default matches the single-scan CLI's
# res.top(20). Named report_top_m, NOT top_m — the coarse-to-fine stage already
# records an internal top_m in ctf.params/coarse_block.
_BUDGET_DEFAULTS = {"max_configs": None, "k": 50, "q": 99, "degree": 1, "coarse": False,
                    "n_coarse": 2000, "bins": 4, "restarts": 8, "method": "single_delta",
                    "model": "auto", "windows": None, "report_top_m": 20,
                    # did only: None = chosen per treatment (default_panel).
                    "did_degree": None,
                    # issue #55: None (default refusal) | "permutation" — opt-in
                    # effect-leg inference when the placebo pool is unusable.
                    "fallback_inference": None,
                    # Most null replicas for calibrating the best configuration
                    # again (_correct_for_search); enough for 500 configurations.
                    "q_rerun_max": 9999}

_DESIGNS = ("auto", "rdd", "did")

# Tied running values: with a larger share of centers that could not be cut, a
# scan is inconclusive (it can miss a jump, or place it elsewhere).
MAX_UNCUT_SHARE = 0.10

# Rows that share a running value AND their treatment (shared_treatment): above
# this the scan's p, which counts every row on its own, is too small.
MAX_SHARED_TREATMENT = 0.9

# Per-config failures that are isolated (status="failed", sweep continues);
# never a bare except — programming errors still propagate.
_CONFIG_EXCEPTIONS = (ValueError, RuntimeError, np.linalg.LinAlgError)

# Guidance-hook failures that become advisory errors (spec 6c): the config
# stays scanned and its statistics are untouched. Never a bare except.
_HOOK_EXCEPTIONS = (TimeoutError, ValueError, RuntimeError)


class _GuidanceHooks:
    """Advisory in-scan hooks for ONE config (spec 6c), no-ops without a backend.

    Order per scanned config (contract for MockBackend response lists):
    ``interpret_discovery`` -> ``audit_assumptions`` -> (did GESS path only)
    ``review_control_group``. Guidance proposes and vetoes but NEVER gates or
    alters statistics — a veto is only ever a flag in the output. Payloads are
    coerced with :func:`jsonable` and carry only summary statistics already
    destined for the results bundle: no raw data arrays, no outcome values
    (audit "discovery never reads y" lineage). A hook failure in
    ``_HOOK_EXCEPTIONS`` is recorded as ``advisory[<hook>] = {"error": ...}``.
    """

    def __init__(self, guidance: GuidanceBackend | None,
                 candidate: DesignCandidate, advisory: dict):
        self._guidance = guidance
        self._candidate = candidate
        self._advisory = advisory

    def _call(self, task: str, payload: dict, key: str) -> dict | None:
        """Fire one hook; returns its content, or None (no backend / failure)."""
        if self._guidance is None:
            return None
        request = GuidanceRequest(task=task, payload=jsonable(payload))
        try:
            content = self._guidance.complete(request).content
        except _HOOK_EXCEPTIONS as exc:
            self._advisory[key] = {"error": str(exc)}
            return None
        self._advisory[key] = content
        return content

    def interpret(self, summary: dict) -> None:
        """``interpret_discovery`` over the summary WITHOUT the effects key."""
        self._call(
            "interpret_discovery",
            {"candidate": self._candidate.model_dump(), "summary": dict(summary),
             "context": None},
            "interpret_discovery",
        )

    def audit(self, validation: dict, summary: dict) -> None:
        """``audit_assumptions``; a truthy veto sets FLAGS only (never gates)."""
        content = self._call(
            "audit_assumptions",
            {"candidate": self._candidate.model_dump(), "validation": validation},
            "audit_assumptions",
        )
        if content is not None and content.get("veto"):
            self._advisory["vetoed"] = True
            summary["advisory_veto"] = True  # flag only; effects still computed

    def review_control(self, payload: dict) -> dict | None:
        """``review_control_group`` over the GESS extras; returns the content."""
        return self._call("review_control_group", payload, "control_review")


@dataclass
class ConfigRecord:
    """One enumerated design configuration and what happened to it (spec 6b)."""

    candidate: DesignCandidate
    source: str  # "plan" | "exhaustive"
    status: str  # "scanned" | "skipped_budget" | "failed" | "invalid"
    llr: float | None = None  # observed max LLR; None unless scanned — never 0.0
    p_value: float | None = None  # randomization-test p; None unless scanned
    n_discoveries: int = 0
    summary: dict = field(default_factory=dict)  # design-specific block; {} unless scanned
    advisory: dict = field(default_factory=dict)  # guidance hooks (spec 6c); ALWAYS advisory
    error: str | None = None
    # Row bookkeeping (issue #1): what listwise deletion did to THIS config's
    # dataset. None = the dataset was never built (invalid/skipped/rebuild
    # failure); {} row_loss = built with zero loss. Stamped before the runner,
    # so failed configs carry it too.
    n_rows_input: int | None = None
    n_rows_used: int | None = None
    row_loss: dict | None = None  # top per-column attributable losses (<= 3, desc)

    def to_dict(self) -> dict:
        return {
            "candidate": self.candidate.model_dump(),
            "source": self.source,
            "status": self.status,
            "llr": self.llr,
            "p_value": self.p_value,
            "n_discoveries": self.n_discoveries,
            "n_rows_input": self.n_rows_input,
            "n_rows_used": self.n_rows_used,
            "row_loss": self.row_loss,
            "summary": self.summary,
            "advisory": self.advisory,
            "error": self.error,
        }


@dataclass
class DiscoverReport:
    """All configs in execution order (plan-ranked first) + coverage block."""

    configs: list[ConfigRecord]
    searched: dict  # spec 6b coverage: counts, effective budget, candidate split
    best_index: int | None  # see best(); None if none scanned
    guidance_log_path: str | None
    # best()'s p corrected for the number of configurations it was picked
    # from, see _correct_for_search; None if none scanned
    multiplicity: dict | None = None

    def best(self) -> ConfigRecord | None:
        """The scanned config with the smallest fitted-null p, ties broken by
        LLR. Raw LLRs are not comparable across configurations with different
        forcing dimensions (a random decoy in one dimension can out-score a
        real jump in three), so p ranks first.

        Its ``p_value`` is valid for that configuration alone. As the smallest
        of all scanned ones it is NOT calibrated for the search: judge the
        design on ``multiplicity["p_corrected"]``."""
        return None if self.best_index is None else self.configs[self.best_index]

    def to_json(self) -> str:
        payload = {
            "configs": [rec.to_dict() for rec in self.configs],
            "searched": self.searched,
            "best_index": self.best_index,
            "guidance_log_path": self.guidance_log_path,
            "multiplicity": self.multiplicity,
        }
        return json.dumps(jsonable(payload), indent=1)

    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "discover_report.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path


def enumerate_configs(data: Dataset, design: str = "auto") -> list[DesignCandidate]:
    """Exhaustive design configurations derivable from the bound dataset spec.

    One rdd candidate (requires a nonempty forcing list) and one did candidate
    (requires ``spec.time``), filtered by ``design``.
    """
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    spec = data.spec
    out: list[DesignCandidate] = []
    if design in ("auto", "rdd") and spec.forcing:
        out.append(DesignCandidate(
            design="rdd", treatment=spec.treatment, outcome=spec.outcome,
            forcing=list(spec.forcing), rationale="bound dataset spec (exhaustive)",
        ))
    if design in ("auto", "did") and spec.time is not None:
        out.append(DesignCandidate(
            design="did", treatment=spec.treatment, outcome=spec.outcome, forcing=[],
            unit=spec.unit, time=spec.time, rationale="bound dataset spec (exhaustive)",
        ))
    return out


def enumerate_role_configs(
    data: Dataset,
    profile: IntakeProfile,
    design: str = "auto",
    known_outcomes: set[str] | None = None,
) -> tuple[list[DesignCandidate], dict]:
    """Exhaustive role enumeration from the intake profile (spec 6b made literal).

    rdd: every profiled binary treatment candidate (the bound treatment first)
    x every single non-time-like forcing candidate, plus the joint all-forcing
    candidate per treatment when more than one forcing column survives. did:
    every treatment x every profiled ``(unit, time)`` panel candidate. The
    outcome is the bound spec's outcome unless the candidate uses that column
    in another role.

    ``known_outcomes`` (default: the bound spec's outcome) are never recycled
    as forcing columns (issue #7). Pass an empty set when the bound outcome is
    only a heuristic guess — the survey's automatic role assignment — so the
    guess is still scanned as a running variable and estimated as an outcome
    wherever it is not a role (``effects_by_outcome``).

    Also excluded, with the reason recorded in the returned role-space dict:
    time-like forcing columns (calendar time is a before/after contrast, not
    a scannable running variable), columns that count the rows of the file,
    and treatments that are a global
    deterministic step in a time column (:func:`mechanical_step_column`: the
    scan would re-find the design's own adoption boundary, issue #52). The
    bound configuration from :func:`enumerate_configs` is always scanned
    regardless; this function only widens the search beyond it.
    """
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    spec = data.spec
    df = data.df_input
    if known_outcomes is None:
        known_outcomes = {spec.outcome} if spec.outcome is not None else set()
    time_cols = {c.name for c in profile.columns if c.is_time_like}
    excluded: list[dict] = []

    treatments: list[str] = []
    for t in dict.fromkeys([spec.treatment, *profile.treatment_candidates]):
        if t not in df.columns:
            continue
        step_col = mechanical_step_column(df, t, time_cols)
        if step_col is not None:
            excluded.append({
                "column": t, "role": "treatment",
                "reason": (
                    f"global deterministic step in the time column {step_col!r}: the scan "
                    "would re-find the design's own adoption boundary (issue #52)"
                ),
            })
            continue
        treatments.append(t)

    excluded += [{
        "column": c.name, "role": "forcing",
        "reason": (
            "counts the rows of the file: in a file sorted by treatment it switches at one "
            "point, whatever decided the treatment. If it is a real rank, name it as the "
            "running variable (natex discover --forcing)"
        ),
        "row_number": True,
    } for c in profile.columns if c.is_row_number]

    forcing: list[str] = []
    for z in dict.fromkeys(profile.forcing_candidates):
        if z not in df.columns or z in treatments:
            continue
        if z in time_cols:
            excluded.append({
                "column": z, "role": "forcing",
                "reason": (
                    "time-like column: calendar time is a before/after contrast, "
                    "not a scannable running variable. If it is a birth year or a "
                    "duration, name it: natex discover --forcing"
                ),
                "time_like": True,
            })
            continue
        if z in known_outcomes:
            excluded.append({
                "column": z, "role": "forcing",
                "reason": "known outcome column is never a forcing variable (issue #7)",
            })
            continue
        if not pd.api.types.is_numeric_dtype(df[z]):
            continue
        forcing.append(z)

    def outcome_for(roles: set[str]) -> str | None:
        return spec.outcome if spec.outcome not in roles else None

    out: list[DesignCandidate] = []
    if design in ("auto", "rdd"):
        for t in treatments:
            singles = [z for z in forcing if z != t]
            for z in singles:
                out.append(DesignCandidate(
                    design="rdd", treatment=t, outcome=outcome_for({t, z}), forcing=[z],
                    rationale=f"exhaustive role enumeration: treatment {t!r} x forcing {z!r}",
                ))
            if len(singles) > 1:
                out.append(DesignCandidate(
                    design="rdd", treatment=t, outcome=outcome_for({t, *singles}),
                    forcing=list(singles),
                    rationale=(
                        f"exhaustive role enumeration: treatment {t!r} x all "
                        "non-time forcing columns"
                    ),
                ))
    panels = [tuple(p) for p in profile.panel_candidates]
    if design in ("auto", "did"):
        for t in treatments:
            for unit, time in panels:
                if t in (unit, time):
                    continue
                out.append(DesignCandidate(
                    design="did", treatment=t, outcome=outcome_for({t, unit, time}),
                    forcing=[], unit=unit, time=time,
                    rationale=(
                        f"exhaustive role enumeration: treatment {t!r} x panel "
                        f"({unit!r}, {time!r})"
                    ),
                ))
    role_space = {
        "treatments": treatments,
        "forcing": forcing,
        "panels": [list(p) for p in panels],
        "excluded": excluded,
    }
    return out, role_space


def _effective_budget(search_plan: SearchPlan | None, budget: dict | None) -> dict:
    """defaults <- search_plan.budget (hints) <- budget arg (explicit wins).

    ``search_plan.budget`` is agent-provided against a schema_hint declaring
    ``additionalProperties: true`` (Epoch dogfood finding 3): unknown keys
    (e.g. a ``note``) are advertised as acceptable, so they are ignored here
    rather than crashing the plan discover solicited. The explicit ``budget``
    argument is caller-typed and still raises on unknown keys. An explicit
    ``degree`` applies to did as well unless ``did_degree`` is given; a plan's
    hint does not, so did keeps choosing its own.
    """
    eff = dict(_BUDGET_DEFAULTS)
    plan_budget = search_plan.budget if search_plan else {}
    eff.update({k: v for k, v in plan_budget.items() if k in _BUDGET_DEFAULTS})
    src = budget or {}
    unknown = sorted(set(src) - set(_BUDGET_DEFAULTS))
    if unknown:
        raise ValueError(
            f"unknown budget keys: {unknown}; known keys: {sorted(_BUDGET_DEFAULTS)}"
        )
    eff.update(src)
    if "degree" in src and "did_degree" not in src:
        eff["did_degree"] = src["degree"]
    return eff


def _candidate_error(candidate: DesignCandidate, df: pd.DataFrame) -> str | None:
    """Why the candidate cannot be scanned against ``df``, or None if it can."""
    cols = [candidate.treatment, *candidate.forcing]
    cols += [c for c in (candidate.outcome, candidate.unit, candidate.time) if c is not None]
    missing = sorted({c for c in cols if c not in df.columns})
    if missing:
        return f"columns not in dataframe: {missing}"
    bad = [c for c in candidate.forcing if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        return f"forcing columns must be numeric: {bad}"
    if candidate.time is not None and not pd.api.types.is_numeric_dtype(df[candidate.time]):
        return f"time column must be numeric: {candidate.time}"
    if candidate.design == "did" and mechanical_step_column(
        df, candidate.treatment, [candidate.time]
    ):
        return (
            f"treatment {candidate.treatment!r} switches in all rows at one {candidate.time}: "
            "no comparison group"
        )
    return None


def _dataset_for(data: Dataset, c: DesignCandidate, known_outcomes: set[str]) -> Dataset:
    """The bound Dataset when the candidate equals its spec, else a rebuilt one.

    The rebuilt spec mirrors ``Dataset.from_csv`` defaults: covariates = all
    columns minus {treatment, outcome} — and minus every OTHER candidate's
    outcome (issue #7): a foreign outcome in the covariates feeds the
    background treatment model and its NaNs listwise-delete scan rows. A
    column the candidate itself uses as forcing/time/unit keeps that role.
    The bound dataset is repaired the same way when its ``spec.covariates``
    smuggle a foreign outcome in; otherwise it passes through untouched.

    Both rebuilds start from ``data.df_input`` (issue #30): the bound Dataset
    already listwise-deleted on ITS covariates at construction, so rebuilding
    from ``data.df`` would keep rows deleted for a foreign outcome the new
    spec no longer declares — truncating the scan sample and defeating the
    issue-#1 row bookkeeping (``n_rows_input`` counted the truncated frame).
    """
    spec = data.spec
    same_roles = c.treatment == spec.treatment and c.outcome == spec.outcome
    if c.design == "rdd":
        bound = same_roles and sorted(c.forcing) == sorted(spec.forcing)
    else:
        bound = same_roles and c.time == spec.time and c.unit == spec.unit
    own_roles = {col for col in (*c.forcing, c.time, c.unit) if col is not None}
    foreign_outcomes = known_outcomes - own_roles - {c.outcome}
    if bound:
        leaked = foreign_outcomes & set(spec.covariates)
        if not leaked:
            return data
        kept = [col for col in spec.covariates if col not in leaked]
        return Dataset(data.df_input, spec.model_copy(update={"covariates": kept}))
    reserved = {c.treatment} | ({c.outcome} if c.outcome else set()) | foreign_outcomes
    covariates = [col for col in data.df_input.columns if col not in reserved]
    if c.design == "rdd":
        new_spec = DatasetSpec(treatment=c.treatment, outcome=c.outcome,
                               forcing=list(c.forcing), covariates=covariates)
    else:
        new_spec = DatasetSpec(treatment=c.treatment, outcome=c.outcome, forcing=[],
                               covariates=covariates, time=c.time, unit=c.unit)
    return Dataset(data.df_input, new_spec)


def _known_outcomes(data: Dataset, records: list[ConfigRecord]) -> set[str]:
    """Every candidate's outcome plus the bound spec's (issue #7)."""
    known = {r.candidate.outcome for r in records if r.candidate.outcome is not None}
    if data.spec.outcome is not None:
        known.add(data.spec.outcome)
    return known


def best_dataset(data: Dataset, report: DiscoverReport) -> Dataset:
    """The dataset behind ``report.best()``, given the one the run STARTED from.

    The run scans many configurations, so ``data`` usually binds another
    treatment, outcome or forcing than the reported one: figures, papers and
    follow-up estimates of the reported configuration need this dataset. With
    repeated running values it carries the noise of the reported scan
    (``Dataset.break_ties``), so a new scan of it finds the reported jump.
    Returns ``data`` when it won without noise, or when nothing was scanned.
    """
    best = report.best()
    if best is None:
        return data
    ds = _dataset_for(data, best.candidate, _known_outcomes(data, report.configs))
    ties = best.summary.get("ties")
    return ds if ties is None else ds.break_ties(ties["noise_seed"])


def _effects_for(ds: Dataset, top) -> dict:
    """``{method: {tau, se, ci, first_stage_t, weak_instrument}}`` at ``top``."""
    effects: dict = {}
    for est in (local_2sls(ds, top), wald_estimate(ds, top)):
        effects[est.method] = {
            "tau": est.tau, "se": est.se, "ci": list(est.ci),
            "first_stage_t": est.first_stage_t,
            "weak_instrument": est.weak_instrument,
            **({"reason": est.reason} if est.reason else {}),
        }
    return effects


def _effects_by_outcome(ds: Dataset, top, outcome_candidates) -> dict:
    """Effects at ONE discovered boundary for every candidate outcome that is
    not one of the configuration's own roles — the scan is outcome-blind, so
    one boundary can be estimated against every outcome without rescanning.
    A failing outcome records its error; it never aborts the config."""
    roles = {ds.spec.treatment, *ds.spec.forcing}
    by_outcome: dict = {}
    for col in dict.fromkeys(outcome_candidates or ()):
        if col in roles or col not in ds.df.columns:
            continue
        try:
            by_outcome[col] = _effects_for(ds.with_outcome(col), top)
        except _CONFIG_EXCEPTIONS as exc:
            by_outcome[col] = {"error": str(exc)}
    return by_outcome


def shared_treatment(t: np.ndarray, x: np.ndarray, k: int) -> float | None:
    """How far single values of ``x`` stand out in their mean treatment, against
    rows that are treated one by one (about 0.4, or less).

    The null of the scan draws every row on its own. The inhabitants of a
    village, a person measured in five years, the years of a state share the
    running value AND the treatment: a few dozen groups then look like hundreds
    of rows, and a lottery between the groups passes as a cutoff.

    A repeated value stands out when its mean treatment is above, or below,
    those of BOTH values next to it: the smaller of the two squared distances,
    over the variance that exchanging all rows of the three values would give.
    A value counts at most k / 2 rows, one side of a neighborhood. A cutoff
    moves the treatment one way and adds 0, and so does every step of an amount
    in tiers; a single treated village among untreated ones adds a lot. The
    average is over the values near which the treatment varies, and six zeros:
    a few repeated values must not decide by chance. None without any. Reads
    no outcome.
    """
    values, at, n = np.unique(x, return_inverse=True, return_counts=True)
    if values.size < 3:
        return None
    total, squares = np.bincount(at, t), np.bincount(at, t * t)
    mean, scale = total / n, 1.0 / np.minimum(n, k / 2.0)
    rows, total3, squares3 = (v[:-2] + v[1:-1] + v[2:] for v in (n, total, squares))
    var = (squares3 - total3**2 / rows) / np.maximum(rows - 1, 1)
    use = (n[1:-1] > 1) & (var > 1e-12 * np.var(t))
    if not use.any():
        return None
    left, right = mean[1:-1] - mean[:-2], mean[1:-1] - mean[2:]
    out = np.minimum(left**2 / (scale[1:-1] + scale[:-2]), right**2 / (scale[1:-1] + scale[2:]))
    out = np.where(left * right > 0, out, 0.0)[use] / var[use]
    return float(out.sum() / (out.size + 6))


def tie_report(ds: Dataset, res: LoRD3Result) -> dict | None:
    """What tied running values did to a scan of ``ds``; None without ties.

    ``ds`` is the copy from ``Dataset.break_ties``. ``inconclusive`` says in
    words why the scan proves neither a jump nor its absence, or is None: too
    many centers could not be cut, or ties are left because every forcing
    column has too few different values to take noise. ``grouped`` is there only
    when rows with the same value are treated alike (:func:`shared_treatment`)
    in the column along which the best cut runs: it says in words why a small p
    then proves nothing. A cut along another column (age, within villages) does
    not compare the groups.
    """
    if not ds.n_tied:
        return None
    n_centers = ds.n if res.centers is None else len(res.centers)
    why = []
    if res.n_uncut > MAX_UNCUT_SHARE * n_centers:
        why.append(f"{res.n_uncut} of {n_centers} neighborhoods could not be cut (tied values)")
    n_values = {c: ds.df[c].nunique() for c in ds.spec.forcing}
    if max(n_values.values()) < MIN_RUNNING_VALUES:  # no column took noise: the ties are left
        why += [f"{c} has only {m} different value{'s' * (m != 1)}" for c, m in n_values.items()]
        why.append(f"natex needs {MIN_RUNNING_VALUES} to tell a jump from a slope")
    moved = (ds.Z != ds.Z_recorded).any(axis=0)
    groups = None
    if res.discoveries:
        j = int(np.argmax(np.abs(res.discoveries[0].normal)))
        shared = shared_treatment(ds.T, ds.Z_recorded[:, j], res.k)
        if shared is not None and shared > MAX_SHARED_TREATMENT:
            groups = ds.spec.forcing[j]
    return {
        "n_tied_rows": ds.n_tied,
        "noise_in": [c for c, m in zip(ds.spec.forcing, moved, strict=True) if m],
        "noise_seed": ds.noise_seed,
        "n_centers": n_centers, "n_uncut": res.n_uncut,
        "inconclusive": "; ".join(why) or None,
        **({} if groups is None else {"grouped": (
            f"rows with the same {groups} are treated alike, so they are not "
            "separate cases and the scan p is too small; use one row per value and name "
            "the column (natex discover --forcing)"
        )}),
    }


def _rdd_search(ds: Dataset, budget: dict, rng: np.random.Generator) -> tuple:
    """``(scan, coarse_block, calibrate)``: the LoRD3 scan of ``ds`` and
    ``calibrate(q)``, its randomization test with q replicas that are searched
    the way ``ds`` was (coarse-to-fine or in full)."""
    k, degree = int(budget["k"]), int(budget["degree"])
    coarse_block, geometry, search = None, None, None
    if budget["coarse"]:
        # Geometry depends only on Z_std (identical across null replicas):
        # build once, share with both stages and the calibration below.
        geometry = build_geometry(ds.Z_std, k)
        ctf = coarse_to_fine_scan(ds, k=k, n_coarse=int(budget["n_coarse"]),
                                  degree=degree, rng=rng, geometry=geometry)
        res = ctf.result  # fine-stage, full-resolution discoveries
        coarse_block = {"frac_centers_scanned": ctf.frac_centers_scanned, **ctf.params}
        # Issue #21: the observed statistic is a coarse-to-fine max, so each
        # null replica reruns the same coarse-to-fine search on its own T*
        # (frozen treatment-independent coarse subsample, replica's own
        # localization) — a full-scan replica max is stochastically larger
        # and would inflate the p-value.
        search = coarse_to_fine_search(
            ds, ctf.coarse_result.centers, k=k, top_m=int(ctf.params["top_m"]),
            radius_mult=float(ctf.params["radius_mult"]), model=res.model,
            degree=degree, geometry=geometry,
        )
    else:
        res = lord3_scan(ds, k=k, degree=degree, rng=rng)

    def calibrate(n_replicas: int):
        return randomization_test(ds, res, Q=n_replicas, rng=rng,
                                  scan_kwargs={"k": k, "degree": degree},
                                  geometry=geometry, search=search)

    return res, coarse_block, calibrate


def _run_rdd(ds: Dataset, budget: dict, rng: np.random.Generator,
             hooks: _GuidanceHooks, outcome_candidates=()) -> tuple:
    """LoRD3 scan + randomization/placebo/density + local 2SLS effects."""
    ds = ds.break_ties(rng)  # once: every step below reads the same values
    res, coarse_block, calibrate = _rdd_search(ds, budget, rng)
    ties = tie_report(ds, res)
    if not res.discoveries:
        cause = f": {ties['inconclusive']}" if ties and ties["inconclusive"] else ""
        raise ValueError(f"no scoreable neighborhood{cause}")

    rand = calibrate(int(budget["q"]))
    top = res.discoveries[0]
    placebo = placebo_tests(ds, top)
    dens = density_test(ds, top)
    summary = {
        "design": "rdd",
        "center_z": ds.Z_recorded[top.center_index].tolist(),
        "normal": top.normal.tolist(),
        "forcing_influence": dict(
            zip(ds.spec.forcing, np.abs(top.normal).tolist(), strict=True)
        ),
        "llr": top.llr,
        "p_value": rand.p_value,
        # Issue #34: passed is None (JSON null) for a vacuous battery, with
        # the note saying why — never a bare True a consumer could read as a
        # real pass.
        "placebo_passed": placebo.passed,
        "placebo_note": placebo.note,
        "placebo_holm": placebo.p_holm,
        "density_p": dens.p_value,
        "density_se": dens.se,
        "coarse": coarse_block,
    }
    if ties is not None:
        summary["ties"] = ties
    # Advisory hooks after validation, before effects (spec 6c); the audit
    # fires even when outcome is None — it is about the design, and a veto is
    # a flag only: effects below are computed regardless.
    hooks.interpret(summary)
    hooks.audit({"p_value": rand.p_value, "placebo_passed": placebo.passed,
                 "placebo_note": placebo.note, "placebo_holm": placebo.p_holm,
                 "density_p": dens.p_value, "density_se": dens.se}, summary)
    # Issue #36: per-discovery localization table (top report_top_m, LLR-
    # ranked), mirroring the single-scan CLI's `discoveries` block — appended
    # AFTER the hooks so their payloads stay byte-stable across the feature.
    summary["top_discoveries"] = [
        {
            "center_z": ds.Z_recorded[d.center_index].tolist(),
            "llr": d.llr,
            "normal": d.normal.tolist(),
            "forcing_influence": dict(
                zip(ds.spec.forcing, np.abs(d.normal).tolist(), strict=True)
            ),
        }
        for d in res.top(int(budget["report_top_m"]))
    ]
    summary["effects"] = {}
    if ds.y is not None:
        try:
            summary["effects"] = _effects_for(ds, top)
        except _CONFIG_EXCEPTIONS as exc:
            # Never lose a finished scan to its effect step.
            summary["effects"] = {"error": str(exc)}
    summary["effects_by_outcome"] = _effects_by_outcome(ds, top, outcome_candidates)
    return (float(rand.observed_max_llr), float(rand.p_value), len(res.discoveries), summary,
            calibrate)


def _run_did(ds: Dataset, budget: dict, rng: np.random.Generator,
             hooks: _GuidanceHooks, outcome_candidates=()) -> tuple:
    """SuDDDS scan + panel randomization/composition/anticipation + effects."""
    q, bins = int(budget["q"]), int(budget["bins"])
    windows = budget["windows"]
    if windows is not None:
        windows = tuple(float(w) for w in windows)
    # audit 19's Bernoulli auto-matching conflicts with single_delta's
    # Gaussian profile GLR on binary treatments: resolve the DEFAULT
    # combination to the thesis-parity normal model instead of failing
    # every binary-treatment did config (dogfood finding). An explicit
    # model='bernoulli' still raises inside suddds_scan.
    method = budget["method"]
    model = resolve_default_model(budget["model"], method)
    panel, degree, left_out = default_panel(ds, bins=bins, degree=budget["did_degree"],
                                            model=model)
    res = suddds_scan(ds, windows=windows, restarts=int(budget["restarts"]),
                      model=model, method=method, dims=panel.dim_names,
                      bins=bins, degree=degree, rng=rng, panel=panel)
    if not res.discoveries:
        raise ValueError("no qualifying discovery")

    def calibrate(n_replicas: int):
        return panel_randomization_test(ds, res, Q=n_replicas, rng=rng,
                                        scan_kwargs={"bins": bins, "degree": degree})

    rand = calibrate(q)
    top = res.discoveries[0]
    comp = composition_test(panel, top)
    # anticipation_test refits its own nuisance on the pre-period sub-panel
    # (issue #12): a full-panel background would leak the real jump into the
    # trend coefficients and fail clean discoveries.
    antic = anticipation_test(panel, top, model=res.model, degree=degree)
    change, role = treatment_shift(panel, top)
    summary = {
        "design": "did",
        "subset_values": top.subset_values,
        "t0": top.t0,
        "window": top.window,
        "llr": top.llr,
        "p_value": rand.p_value,
        "null_kind": rand.null_kind,
        # The scan cannot see which side moved: say how the treatment changed here.
        "treatment_change": change,
        "subset_role": role,
        "scan_note": nothing_to_compare(panel, top),
        "composition_passed": comp.passed,
        "composition_note": comp.note,  # why a check could not be computed
        "anticipation_passed": antic.passed,
        "anticipation_note": antic.note,
        "searched_windows": list(res.windows),
        "restarts": res.restarts,
        "degree": degree,
        "searched_dims": list(panel.dim_names),  # the columns that groups were formed from
        "one_date_switch": one_date_switch(panel),  # (units that switch, all units) or None
        "left_out_dims": left_out,
    }
    # Advisory hooks after validation, before effects (spec 6c) — see _run_rdd.
    hooks.interpret(summary)
    hooks.audit({"p_value": rand.p_value, "null_kind": rand.null_kind,
                 "composition_passed": comp.passed, "composition_note": comp.note,
                 "anticipation_passed": antic.passed, "anticipation_note": antic.note}, summary)
    # Issue #36: per-discovery localization table — see _run_rdd (appended
    # after the hooks so their payloads stay byte-stable).
    summary["top_discoveries"] = [
        {"subset_values": d.subset_values, "t0": d.t0, "window": d.window, "llr": d.llr}
        for d in res.top(int(budget["report_top_m"]))
    ]
    effects: dict = {}
    if ds.y is not None:
        # gess control precomputed ONCE: review_control_group slots between
        # the fit and the reporting without a refit; τ̂/se/p are computed and
        # reported REGARDLESS of the review — a veto is only ever a flag.
        gess = gess_control(panel, top)
        review = hooks.review_control({
            "profile": gess.extras["profile"],
            "expansions": gess.extras["expansions"],
            "mse_trace": gess.extras["mse_trace"],
            "subset_values": top.subset_values,
            "n_control": gess.extras["n_control"],
            "n_tau": gess.extras["n_tau"],
        })
        controls: dict[str, object] = {"dd": "dd", "synthetic": "synthetic", "gess": gess}
        for name, control in controls.items():
            eff = did_effect(panel, top, control=control)
            tau_rand = tau_randomization_test(
                panel, top, control=name, rng=rng,
                fallback=budget["fallback_inference"],
            )
            effects[name] = {"tau": eff.tau, "se": eff.se, "p": tau_rand.p_value,
                             "pre_mse": eff.pre_mse, "dose": eff.dose}
            # Issue #37/#55: surface WHY p is NaN and which fallback (if any)
            # ran, beside the effect numbers, in results.json.
            if "refusal" in tau_rand.extras:
                effects[name]["p_refusal"] = tau_rand.extras["refusal"]
            if "fallback_inference" in tau_rand.extras:
                effects[name]["fallback_inference"] = tau_rand.extras["fallback_inference"]
        if review is not None:
            effects["gess"]["vetoed_by_guidance"] = bool(review.get("veto", False))
    summary["effects"] = effects
    return (float(rand.observed_max_llr), float(rand.p_value), len(res.discoveries), summary,
            calibrate)


def _rank_key(rec: ConfigRecord) -> tuple[float, float]:
    """Smallest p first, ties by the larger LLR; missing values last."""
    p, v = rec.p_value, rec.llr
    p = p if p is not None and np.isfinite(p) else float("inf")
    v = v if v is not None and np.isfinite(v) else float("-inf")
    return (p, -v)


_LEVEL = 0.05  # what the corrected p is compared with; a test ties it to the survey's ALPHA


def _times(p: float, m: int) -> float:
    """Bonferroni. Rounded, so that 12 * (1/240) is 0.05 and not a hair above.
    The order inside min keeps a missing p missing (NaN)."""
    return min(round(m * p, 12), 1.0)


def _correct_for_search(records: list[ConfigRecord], best_index: int | None,
                        calibrate: Callable | None, budget: dict) -> dict | None:
    """The best configuration's p, corrected for being the best of m.

    Every scanned p is valid for its own configuration. The smallest of m of
    them is below 0.05 far more often than 5% of the time when there is
    nothing to find, so it is multiplied by m. With q replicas the product
    cannot go below m / (q + 1), which is too coarse or even above 0.05. So
    the best configuration ALONE is calibrated again with m (q + 1) - 1 fresh
    replicas, about as many as the whole scan used, unless its p is above 0.05
    anyway. The product then moves in steps of 1 / (q + 1), like the p of a
    single configuration. Over pure noise it ends at or below 0.05 in at most
    m * (0.05 / m) = 5% of the searches, however the best one was picked.

    ``q_rerun_max`` caps the rerun. ``p_corrected`` stays None, with the
    reason in ``unresolved``, when the cap is below the 20 m - 1 replicas that
    can reach 0.05 at all, or when the rerun fails: that is no evidence for or
    against the design.
    """
    if best_index is None:
        return None
    m = sum(r.status == "scanned" for r in records)
    p, q = records[best_index].p_value, int(budget["q"])
    needed, limit = round(m / _LEVEL) - 1, int(budget["q_rerun_max"])
    n_replicas = min(m * (q + 1) - 1, limit)
    block = {"n_configs": m, "p_value": p, "q": q, "p_rerun": None, "q_rerun": None,
             "p_corrected": None, "unresolved": None}
    if p > _LEVEL or q >= max(needed, n_replicas):  # settled by the first pass
        block["p_corrected"] = _times(p, m)
    elif n_replicas < needed:
        block["unresolved"] = (
            f"{m} configurations need {needed} null replicas, the limit is {limit} "
            "(budget key q_rerun_max)"
        )
    else:
        try:
            p = float(calibrate(n_replicas).p_value)
        except _CONFIG_EXCEPTIONS as exc:
            block["unresolved"] = f"the rerun of the best of {m} configurations failed: {exc}"
        else:
            block.update(p_rerun=p, q_rerun=n_replicas, p_corrected=_times(p, m))
    return block


def discover(
    data: Dataset,
    design: str = "auto",
    guidance: GuidanceBackend | None = None,
    search_plan: SearchPlan | None = None,
    rng: np.random.Generator | None = None,
    budget: dict | None = None,
    out: str | Path | None = None,
    *,
    profile: IntakeProfile | None = None,
    outcome_candidates: list[str] | None = None,
    known_outcomes: set[str] | None = None,
) -> DiscoverReport:
    """Scan every enumerated configuration: plan-ranked first, exhaustive still.

    With ``profile`` (the intake profile of the same frame) the exhaustive
    remainder is the full role space of :func:`enumerate_role_configs` —
    every binary treatment x every single non-time forcing column (and the
    joint), every treatment x panel for did — not just the one configuration
    the bound spec names; excluded columns are listed with reasons in
    ``searched["excluded"]`` and the enumerated roles in
    ``searched["role_space"]``. With ``outcome_candidates`` every scanned rdd
    boundary is additionally estimated against each candidate outcome that
    is not one of the configuration's roles (``summary["effects_by_outcome"]``);
    the scan itself never reads any of them.

    Effective budget = ``_BUDGET_DEFAULTS`` <- ``search_plan.budget`` (hints;
    unknown keys ignored per the open schema_hint) <- ``budget`` arg (explicit
    wins; unknown keys raise ValueError naming them). Plan candidates run in
    ranked order (invalid ones are recorded as
    ``status="invalid"``, not dropped), then the exhaustive remainder from
    :func:`enumerate_configs`, deduped on ``DesignCandidate.key()``. Once
    ``max_configs`` scan attempts have happened, the rest are listed with
    ``status="skipped_budget"`` — the report always states full coverage
    (spec 6b). A failing config is isolated (``status="failed"``, llr/p stay
    None) and never kills the sweep. Every scanned config's summary carries a
    ``top_discoveries`` table — the ``budget["report_top_m"]`` (default 20)
    LLR-ranked discoveries with their locations (issue #36: localization work
    needs more than the single best ``center_z``).

    Each configuration's p is valid for that configuration alone. The best
    one's, corrected for the number scanned, is in ``report.multiplicity``
    (:func:`_correct_for_search`): it may take a rerun of that one
    configuration with more replicas, after all scans and from the same
    ``rng``, so no other number changes.

    With ``guidance``, three ADVISORY hooks fire per scanned config, in this
    order (the contract MockBackend response lists rely on):
    ``interpret_discovery`` (candidate + summary WITHOUT effects) ->
    ``audit_assumptions`` (candidate + validation block; a truthy ``veto``
    sets ``advisory["vetoed"]`` and ``summary["advisory_veto"]`` — flags
    only) -> on the did GESS path ``review_control_group`` (over the
    ``gess_control`` extras; a veto sets
    ``effects["gess"]["vetoed_by_guidance"]``). Statistics are NEVER gated or
    altered and hooks consume no rng: stripping the advisory keys from the
    report JSON yields output identical to a ``guidance=None`` run. A hook
    failure (``TimeoutError``/``ValueError``/``RuntimeError``) is recorded as
    ``advisory[<hook>] = {"error": ...}`` and the config stays ``scanned``.
    Payloads carry only summary statistics — never raw outcome values. When
    ``out`` is given the backend is wrapped in :class:`LoggedBackend`
    (exactly as ``study()`` does): one ``guidance_log.jsonl`` line per hook
    call.
    """
    if rng is None:
        raise ValueError("pass an explicit numpy Generator (reproducibility contract)")
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS}, got {design!r}")
    eff_budget = _effective_budget(search_plan, budget)

    guidance_log_path: str | None = None
    if out is not None and guidance is not None:
        # No backend => no hook will ever log: recording a path to a file that
        # is never created misleads downstream readers (dogfood finding).
        log = GuidanceLog(Path(out) / "guidance_log.jsonl")
        guidance_log_path = str(log.path)
        guidance = LoggedBackend(guidance, log)  # one JSONL line per hook call

    # -- config list (spec 6b: plan orders, never truncates) ------------------
    # Dedup identity is (scan key, outcome) — issue #31: DesignCandidate.key()
    # stays outcome-blind because the SCAN never reads the outcome, but an
    # execution record is outcome-specific (effects are estimated against
    # ``c.outcome``). Keying on the blind key alone let a plan candidate for
    # y2 (or with no outcome at all) absorb the bound dataset's y record, so
    # y was never estimated — a plan must order the search, never truncate it.
    records: list[ConfigRecord] = []
    seen: set[tuple] = set()
    n_plan = 0
    if search_plan is not None:
        for c in search_plan.ranked():
            if design != "auto" and c.design != design:
                continue
            n_plan += 1
            seen.add((c.key(), c.outcome))
            err = _candidate_error(c, data.df)
            records.append(ConfigRecord(
                candidate=c, source="plan",
                status="invalid" if err else "pending", error=err,
            ))
    n_exhaustive = 0
    role_space: dict | None = None
    exhaustive: list[DesignCandidate] = enumerate_configs(data, design)
    if profile is not None:
        role_configs, role_space = enumerate_role_configs(
            data, profile, design, known_outcomes=known_outcomes
        )
        exhaustive = [*exhaustive, *role_configs]
    for c in exhaustive:
        if (c.key(), c.outcome) in seen:
            continue  # absorbed by an identical plan candidate (same outcome)
        n_exhaustive += 1
        seen.add((c.key(), c.outcome))
        err = _candidate_error(c, data.df)
        records.append(ConfigRecord(
            candidate=c, source="exhaustive",
            status="invalid" if err else "pending", error=err,
        ))

    # Issue #7: every candidate's outcome (plus the bound spec's) is reserved
    # from every scan's covariates — an outcome named by ONE candidate must
    # never feed another candidate's background model or listwise deletion.
    known_outcomes = _known_outcomes(data, records)

    # -- sequential execution within budget ------------------------------------
    max_configs = eff_budget["max_configs"]
    n_attempted = 0
    best_index = best_calibrate = None
    for i, rec in enumerate(records):
        if rec.status == "invalid":
            continue
        if max_configs is not None and n_attempted >= int(max_configs):
            rec.status = "skipped_budget"  # still listed, spec 6b
            continue
        n_attempted += 1
        hooks = _GuidanceHooks(guidance, rec.candidate, rec.advisory)
        try:
            ds = _dataset_for(data, rec.candidate, known_outcomes)
            # Stamped BEFORE the runner (issue #1): a config that fails
            # downstream still records what listwise deletion did to its rows
            # — failed designs need the bookkeeping most.
            rec.n_rows_input = ds.n_rows_input
            rec.n_rows_used = ds.n_rows_used
            rec.row_loss = ds.top_row_loss()
            runner = _run_rdd if rec.candidate.design == "rdd" else _run_did
            llr, p_value, n_disc, summary, calibrate = runner(
                ds, eff_budget, rng, hooks, outcome_candidates or ()
            )
        except _CONFIG_EXCEPTIONS as exc:
            rec.status = "failed"
            rec.error = str(exc)  # llr/p stay None — never fabricated
            continue
        rec.status = "scanned"
        rec.llr = llr
        rec.p_value = p_value
        rec.n_discoveries = n_disc
        rec.summary = summary
        if best_index is None or _rank_key(rec) < _rank_key(records[best_index]):
            best_index, best_calibrate = i, calibrate
        del calibrate  # holds a whole scan: only the best one's stays in memory
    multiplicity = _correct_for_search(records, best_index, best_calibrate, eff_budget)

    searched = {
        "n_total": len(records),
        "n_scanned": sum(r.status == "scanned" for r in records),
        "n_skipped_budget": sum(r.status == "skipped_budget" for r in records),
        "n_failed": sum(r.status == "failed" for r in records),
        "n_invalid": sum(r.status == "invalid" for r in records),
        "budget": eff_budget,
        "plan_candidates": n_plan,
        "exhaustive_candidates": n_exhaustive,
        # Role-space coverage (always present): what was enumerated beyond the
        # bound spec and what was excluded, with reasons — never silent.
        "role_space": (
            {k: v for k, v in role_space.items() if k != "excluded"}
            if role_space is not None else None
        ),
        "excluded": list(role_space["excluded"]) if role_space is not None else [],
    }

    report = DiscoverReport(
        configs=records,
        searched=searched,
        best_index=best_index,
        guidance_log_path=guidance_log_path,
        multiplicity=multiplicity,
    )
    if out is not None:
        report.save(out)
    return report
