"""One-command survey runner: every method family against one dataset.

Flow (plan task 5):

1. Load df (csv path or DataFrame), ``declared = DeclaredInputs(...)`` from the
   kwargs.
2. ``fam_rngs = dict(zip(FAMILY_ORDER, rng.spawn(7)))`` FIRST (stream
   stability), then ``intake = study(csv_or_df, context=context,
   guidance=guidance, rng=rng, out=out_dir/"intake")`` (study-style
   understanding; NullBackend heuristics when guidance=None; its
   guidance_log.jsonl is the survey's log).
3. ``plans, declared = resolve_applicability(intake.profile, None, declared,
   wrapped_guidance, context=context)`` where wrapped_guidance appends to the
   SAME ``out_dir/"intake"/guidance_log.jsonl`` via ``LoggedBackend``
   (GuidanceLog appends); ``guidance_log_path`` = that file when guidance is
   not None else None.
4. For each family in FAMILY_ORDER: not run => FamilyResult(status = "skipped"
   if analyst said no or heuristic inapplicable, "needs_input" if heuristic
   needs_input and no override, reason from the plan). Run => call
   ``_run_<family>(...)`` inside the documented isolation boundary
   (``except Exception``; BaseException still propagates).
5. Write per-family ``out_dir/families/<name>.json`` (jsonable full detail),
   figures under ``out_dir/figures/`` (task 7), ``survey.json``, then reports
   (task 8).

The survey layer adds NO new inference code: rdd and did REUSE
``natex.discover`` end to end; kink, iv, sc, bunching and dee REUSE
``regression_kink``/``sensitivity_grid``, ``discover_instruments``,
``unit_time_matrix``/``select_donors``/``sc_placebo_test``,
``binned_poisson_jump`` and ``lord3_scan``/``dee_debias`` respectively.
dee carries one runtime gate ON TOP of applicability: it only runs after a
CREDIBLE rdd family result (there must be a validated discovery to debias).
Its runner also skips itself when the joint query grid would be too large.
"""

from __future__ import annotations

import dataclasses
import json
import shlex
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.spec import Dataset, DatasetSpec
from natex.dee.debias import QueryLatticeTooLarge, dee_debias, query_lattice

# _effective_budget is discover's own budget resolution (defaults <- plan
# hints <- explicit dict); dee reuses it so its scan k matches the rdd
# family's effective budget exactly.
from natex.discover import (
    DiscoverReport,
    _correct_for_search,
    _effective_budget,
    _rdd_search,
    best_dataset,
    discover,
)
from natex.intake.analyst import (
    IntakeReport,
    outcome_candidates,
    study,
    without_row_numbers,
)
from natex.intake.profiler import mechanical_step_column
from natex.iv.donors import (
    sc_placebo_test,
    sc_rank_sum_p,
    select_donors,
    unit_time_matrix,
)
from natex.iv.pipeline import discover_instruments
from natex.jsonutil import jsonable
from natex.kink import placebo_calibrated_p, placebo_kinks, regression_kink, sensitivity_grid
from natex.llm import GuidanceBackend, GuidanceLog, LoggedBackend
from natex.rdd.lord3 import lord3_scan
from natex.report.survey_html import render_survey_html, render_survey_md
from natex.survey.applicability import FamilyPlan, resolve_applicability
from natex.survey.figures import missing_matplotlib_reason, render_family_figures
from natex.survey.registry import FAMILIES, FAMILY_ORDER, DeclaredInputs
from natex.validate.density import DensityReport, binned_poisson_jump

# Holm step-down with NaN entries excluded and preserved — the SAME
# convention as placebo_tests/did.effects/validate.panel (plan task 6: no
# new math, plain step-down on the vector of per-cutoff/threshold p-values).
from natex.validate.placebo import _holm

ALPHA = 0.05  # verdict gate for scan/kink/bunching p-values
# sc placebo gate: the in-space +1-rank test has granularity 1/(n_used+1), so
# 0.05 is often unattainable with few donors — documented coarser gate.
SC_ALPHA = 0.10
# Calendar-time kinks are gated on the placebo-calibrated p (kink method
# card, "Time as the running variable"): with N shifted cutoffs the smallest
# attainable p is 1/(N+1), so fewer than 19 positions cannot clear ALPHA.
MIN_PLACEBO_CUTOFFS = 19
# iv: rows that share the value of an instrument (the years of a state, the people of a
# household) are not separate cases. If they were copies of each other, the variances would be
# sum(n^2) / sum(n) times larger, n = rows per state. Up to this factor the verdict stands: a
# person entered twice changes nothing, and with a third of the units in two identical rows
# the 95% interval still held the truth in 92% of simulated files.
MAX_ROWS_PER_CASE = 1.5
# At most this many shifted cutoffs per declared cutoff. Deliberately not raised with
# the number of declared dates: placebo windows overlap, so a finer grid adds little
# information (3 dates on 59 positions: noise is called credible in 12-14% of series).
_PLACEBO_GRID_TARGET = 49


@dataclass
class FamilyResult:
    family: str
    # credible: ran and cleared the family's gate.
    # null: ran, was testable, and no credible design surfaced.
    # inconclusive: ran but could not be validly tested — refused inference
    #   (too few placebos), a degenerate or vacuous configuration (mechanical
    #   rediscovery of a constructed step, no scannable config, a placebo
    #   floor above alpha), or placebo rankings that contradict each other
    #   (kink at the edge of the data). Never a negative finding.
    # skipped | needs_input: did not run.  failed: raised.
    status: str  # credible|null|inconclusive|skipped|needs_input|failed
    reason: str  # one sentence, always set
    applicability: dict = field(default_factory=dict)  # FamilyPlan serialized
    key_numbers: dict = field(default_factory=dict)  # flat name->number (NaN -> null)
    diagnostics: dict = field(default_factory=dict)  # extras incl. attached caveats
    figures: dict[str, str] = field(default_factory=dict)  # name -> out_dir-relative posix path
    no_figure_reason: str | None = None  # set whenever figures are absent or incomplete
    details_path: str | None = None  # families/<name>.json relative to out_dir
    error: str | None = None  # verbatim str(exc) when status == "failed"


@dataclass
class SurveyResult:
    out_dir: Path
    families: dict[str, FamilyResult]  # ALWAYS all seven, FAMILY_ORDER order
    coverage: dict  # {"ran", "not_run", "rdd": <discover.searched or None>, "did": <...>}
    dataset: dict  # source/n_rows/n_cols/columns_truncated/time_column/time_range
    natex_version: str
    seed: int | None
    created: str  # UTC isoformat — the ONLY nondeterministic survey.json field
    context: str | None
    guidance_log_path: str | None
    report_html: str | None = None  # set by task 8
    report_md: str | None = None

    def to_json(self) -> str:
        # out_dir is deliberately NOT serialized: every recorded path is
        # out_dir-relative, and ``load`` restores out_dir from the file's own
        # location — keeping ``created`` the only nondeterministic field.
        payload = {
            "families": {n: dataclasses.asdict(f) for n, f in self.families.items()},
            "coverage": self.coverage,
            "dataset": self.dataset,
            "natex_version": self.natex_version,
            "seed": self.seed,
            "created": self.created,
            "context": self.context,
            "guidance_log_path": self.guidance_log_path,
            "report_html": self.report_html,
            "report_md": self.report_md,
        }
        return json.dumps(jsonable(payload), indent=1)

    def save(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / "survey.json"
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> SurveyResult:
        path = Path(path)
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            out_dir=path.parent,
            families={n: FamilyResult(**f) for n, f in d["families"].items()},
            coverage=d["coverage"],
            dataset=d["dataset"],
            natex_version=d["natex_version"],
            seed=d.get("seed"),
            created=d["created"],
            context=d.get("context"),
            guidance_log_path=d.get("guidance_log_path"),
            report_html=d.get("report_html"),
            report_md=d.get("report_md"),
        )


def _plan_dict(plan: FamilyPlan) -> dict:
    """FamilyPlan serialized: heuristic + analyst decision + recorded override."""
    return {
        "run": plan.run,
        "reason": plan.reason,
        "heuristic": {
            "status": plan.heuristic.status,
            "reason": plan.heuristic.reason,
            "unmet": list(plan.heuristic.unmet),
        },
        "config_hints": plan.config_hints.model_dump(),
        "override": plan.override,
        "guidance_error": plan.guidance_error,
    }


def _finite(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def _natex_version() -> str:
    import natex  # lazy: natex/__init__ imports this module

    return natex.__version__


# ---------------------------------------------------------------------------
# Dataset construction for the rdd/did families (REUSING the intake report).
# ---------------------------------------------------------------------------


def _first_candidate_index(intake: IntakeReport, design: str) -> int | None:
    ranked = intake.search_plan.ranked()
    return next((i for i, c in enumerate(ranked) if c.design == design), None)


def _outcome_role_columns(intake: IntakeReport) -> set[str]:
    """Every known outcome-roled column (understanding guesses + prep roles)."""
    roles = {col for col, role in intake.prep_plan.column_roles.items() if role == "outcome"}
    return roles | {g.column for g in intake.understanding.outcomes}


def _rdd_dataset(df: pd.DataFrame, intake: IntakeReport) -> Dataset:
    """First ranked rdd candidate via ``intake.prepare``; else a constructed spec
    mirroring ``Dataset.from_csv`` defaults (covariates = all minus outcome-role
    columns; forcing = profiled forcing candidates minus {treatment, outcome} and
    minus time-like columns)."""
    idx = _first_candidate_index(intake, "rdd")
    if idx is not None:
        return intake.prepare(df, candidate=idx)
    df2, _ = intake.prep_plan.apply(df)
    profile = intake.profile
    df2 = without_row_numbers(df2, profile, intake.search_plan)
    if not profile.treatment_candidates:
        raise ValueError("no treatment candidate available for a constructed rdd spec")
    treatment = profile.treatment_candidates[0]
    outcome = next(
        (g.column for g in intake.understanding.outcomes
         if g.column != treatment and g.column in df2.columns),
        None,
    )
    reserved = {treatment, outcome} | _outcome_role_columns(intake)
    covariates = [c for c in df2.columns if c not in reserved]
    # discover() scans the bound forcing whatever it is, so the rule of
    # enumerate_role_configs has to hold here too: never calendar time.
    forcing = [c for c in profile.forcing_candidates
               if c in covariates and c not in _time_like_columns(intake)]
    spec = DatasetSpec(
        treatment=treatment, outcome=outcome, forcing=forcing, covariates=covariates
    )
    return Dataset(df2, spec)


def _did_dataset(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> Dataset:
    """First ranked did candidate CONSISTENT with the declared inputs via
    ``intake.prepare``; else a constructed spec with unit/time from the
    declared inputs or the first profiled panel candidate (the unit column may
    be non-numeric: it stays out of forcing).

    Issue #49: declared inputs bind every family runner — a ranked did
    candidate whose time (or unit) contradicts an explicit ``--time``/
    ``--unit`` declaration must not shadow it (the null backend's own
    candidate can pick a string date column and crash the family with
    'time column must be numeric' despite a declared numeric time).
    """
    idx = next(
        (
            i
            for i, c in enumerate(intake.search_plan.ranked())
            if c.design == "did"
            and (declared.time is None or c.time == declared.time)
            and (declared.unit is None or c.unit == declared.unit)
        ),
        None,
    )
    if idx is not None:
        return intake.prepare(df, candidate=idx)
    df2, _ = intake.prep_plan.apply(df)
    profile = intake.profile
    panel = profile.panel_candidates[0] if profile.panel_candidates else (None, None)
    unit = declared.unit or panel[0]
    time = declared.time or panel[1]
    if unit is None or time is None:
        raise ValueError("no panel structure (unit, time) declared or profiled for did")
    if not profile.treatment_candidates:
        raise ValueError("no treatment candidate available for a constructed did spec")
    treatment = profile.treatment_candidates[0]
    outcome = next(
        (g.column for g in intake.understanding.outcomes
         if g.column not in (treatment, unit, time) and g.column in df2.columns),
        None,
    )
    reserved = {treatment, outcome, unit, time} | _outcome_role_columns(intake)
    covariates = [c for c in df2.columns if c not in reserved]
    spec = DatasetSpec(
        treatment=treatment, outcome=outcome, forcing=[], covariates=covariates,
        time=time, unit=unit,
    )
    return Dataset(df2, spec)


# ---------------------------------------------------------------------------
# Per-family runners. Each returns a FamilyResult; exceptions are handled by
# the survey()'s documented isolation boundary. ``artifacts`` is the family's
# live-object figure payload (plan task 7): the runner stashes the arrays and
# objects it already has in hand so the figure glue never re-reads the CSV.
# ---------------------------------------------------------------------------


def _scanless_result(family: str, rep: DiscoverReport, diagnostics: dict) -> FamilyResult:
    """No scanned config: failed with the first config error verbatim, unless
    every enumerated config was invalid — then inconclusive (nothing was
    tested, so there is no null result to report) with a coverage reason."""
    searched = rep.searched
    first_error = next(
        (r.error for r in rep.configs if r.status == "failed" and r.error), None
    )
    if first_error is not None:
        return FamilyResult(
            family=family, status="failed",
            reason=f"no {family} configuration scanned — first config error recorded",
            diagnostics=diagnostics, error=first_error,
        )
    reason = (
        f"no {family} configuration could be scanned "
        f"({searched['n_invalid']} invalid of {searched['n_total']} enumerated)"
        + "".join(f"; {e['column']}: {e['reason']}" for e in searched.get("excluded", ()))
    )
    return FamilyResult(
        family=family, status="inconclusive", reason=reason, diagnostics=diagnostics,
        no_figure_reason=f"no figure: no {family} configuration scanned",
    )


def _outcome_candidates(
    intake: IntakeReport, df: pd.DataFrame, declared: DeclaredInputs | None = None
) -> list[str]:
    """Every numeric outcome guess that survives the issue-#52 role bans (plus
    the declared time/unit), in guess order — the outcomes each discovered rdd
    boundary is estimated against (the scan never reads any of them)."""
    extra = () if declared is None else (declared.time, declared.unit)
    return outcome_candidates(intake.profile, intake.understanding, df, extra_banned=extra)


def _declared_outcomes(intake: IntakeReport) -> set[str]:
    """Prep-plan-declared outcome columns: the only outcomes reserved from
    the forcing space (a search-plan candidate's outcome is a guess)."""
    return {col for col, role in intake.prep_plan.column_roles.items() if role == "outcome"}


def _best_effects_by_outcome(rep: DiscoverReport) -> dict:
    """Per candidate outcome, the effects at the highest-LLR scanned boundary
    that could estimate it (an outcome used as a forcing column in one
    configuration is estimable in another) — the "which outcome jumps where"
    table an exhaustive scan exists to answer."""
    table: dict = {}
    for rec in rep.configs:
        if rec.status != "scanned" or rec.llr is None or not np.isfinite(rec.llr):
            continue
        for col, block in (rec.summary.get("effects_by_outcome") or {}).items():
            if "error" in block:
                continue
            current = table.get(col)
            if current is not None and current["llr"] >= rec.llr:
                continue
            table[col] = {
                "treatment": rec.candidate.treatment,
                "forcing": list(rec.candidate.forcing),
                "llr": rec.llr,
                "p_value": rec.p_value,
                **block,
            }
    return table


def _scan_gate(rep: DiscoverReport) -> tuple[str, str, dict, list[str]]:
    """The scan part of the rdd and did verdicts: the p of the best of m
    scanned configurations, times m, against ALPHA.

    Returns (status, reason, key numbers, caveats). "credible" means only that
    this part is passed. A report without the correction block (an older or
    hand-built one) is multiplied here, without a rerun.
    """
    p, m = rep.best().p_value, rep.searched["n_scanned"]
    if not _finite(p):
        return "inconclusive", "", {"p_corrected": None}, []  # the callers name the reason
    block = getattr(rep, "multiplicity", None) or {"p_corrected": min(m * p, 1.0)}
    corrected, rerun = block["p_corrected"], block.get("p_rerun")
    numbers = {"p_corrected": corrected}
    if rerun is not None:
        numbers.update(p_rerun=rerun, q_rerun=block["q_rerun"])
    caveats = [] if m == 1 else [
        f"this is the best of {m} scanned configurations, and the smallest of {m} p-values is "
        f"often below {ALPHA} in pure noise: the verdict compares {m} times its p-value "
        f"with {ALPHA}"
    ]
    if block.get("unresolved"):
        status, reason = "inconclusive", f"corrected scan p not resolved: {block['unresolved']}"
    elif p > ALPHA and 1.0 / (block.get("q", 99) + 1) > ALPHA:
        # Even the smallest possible p is above ALPHA: nothing could have passed.
        status, reason = "inconclusive", (
            f"with {block['q']} null replicas the p-value cannot go below "
            f"{1.0 / (block['q'] + 1):.2g}; use --q 19 or more"
        )
    elif p > ALPHA:
        status, reason = "null", f"scan p={p:.2f} above {ALPHA}"
    elif m == 1:
        status, reason = "credible", f"scan p={p:.3f} at or below {ALPHA}"
    else:
        status = "credible" if corrected <= ALPHA else "null"
        side = "at or below" if corrected <= ALPHA else "above"
        source = "" if rerun is None else f", {block['q_rerun']} fresh replicas"
        reason = (
            f"corrected scan p={corrected:.3g} {side} {ALPHA} (best of {m} configurations: "
            f"{m} × {p if rerun is None else rerun:.2g}{source})"
        )
    return status, reason, numbers, caveats


def _only_jointly_significant(rep: DiscoverReport) -> list[str]:
    """The running variables of the best rdd configuration if it uses several of
    them and no scan over a single one is significant, else an empty list.

    The background model has no curves, and the k rows nearest in several columns
    span a wide range of each: a smooth hump in one column then looks like a step.
    """
    best = rep.best().candidate.model_dump()
    forcing = best.get("forcing") or []
    if len(forcing) < 2 or any(
        r.status == "scanned" and r.candidate.treatment == best["treatment"]
        and len(r.candidate.forcing) == 1 and r.candidate.forcing[0] in forcing
        and _finite(r.p_value) and r.p_value <= ALPHA
        for r in rep.configs
    ):
        return []
    return forcing


def _follows_row_order(t: np.ndarray) -> bool:
    """Whether a treatment depends on the place of its row in the file, as in a file sorted
    by it, or by a rank that decides it.

    One of two signs is enough. A yes/no treatment switches once, with at most a fifth of
    the rarer value on the wrong side: this catches a rule for the best 5%. Or its
    correlation with the place in the file is above 0.5: this catches a rule with exceptions
    (85% against 8%). Where whole states or firms are treated, a file sorted by them often
    reaches 0.2 by chance.
    """
    place = np.flatnonzero(np.isfinite(t))
    t = t[place]
    if np.unique(t).size < 2:
        return False
    if abs(np.corrcoef(place, t)[0, 1]) > 0.5:
        return True
    if not np.isin(t, (0.0, 1.0)).all():
        return False
    ones = np.r_[0.0, np.cumsum(t)]  # before each possible split
    zeros_after = (t.size - ones[-1]) - (np.arange(t.size + 1) - ones)
    wrong = min((ones + zeros_after).min(), (t.size - ones - zeros_after).min())
    return bool(wrong <= 0.2 * min(ones[-1], t.size - ones[-1]))


def _row_number_doubt(ds: Dataset, rep: DiscoverReport) -> tuple[bool, str]:
    """``(doubt, sentence)`` about the columns that count the rows and were not scanned;
    ``(False, "")`` without any.

    A file sorted by treatment and then numbered looks the same as a cutoff in a file with
    one row per rank, mark or age: the treatment follows the number. The data cannot tell
    which of the two it is, so that is no negative result. A column without a name is the
    index that pandas saved, not a rank.
    """
    scanned = {z for r in rep.configs for z in r.candidate.forcing or ()}
    left_out = [e["column"] for e in rep.searched.get("excluded", ())
                if e.get("row_number") and e["column"] not in scanned
                and not e["column"].startswith("Unnamed: ")]
    if not left_out:
        return False, ""
    rows = ds.df_input  # prepared: yes/no in words can be 1/0 here; in the order of the file
    for t in rows.columns.intersection(rep.searched.get("role_space", {}).get("treatments", ())):
        # (a plan can name a column of words: it was never scanned)
        if pd.api.types.is_numeric_dtype(rows[t]) and _follows_row_order(
            rows[t].to_numpy(dtype=float, na_value=np.nan)
        ):
            return True, (
                f"{left_out[0]} was left out because it counts the rows of the file, but {t} "
                f"depends on the order of the rows: if {left_out[0]} is a real rank, mark or "
                f"age, test it with natex discover --treatment {shlex.quote(t)} "
                f"--forcing {shlex.quote(left_out[0])}"
            )
    names, one = " and ".join(left_out), len(left_out) == 1
    return False, (
        f"{names} {'was' if one else 'were'} not tested because {'it goes' if one else 'they go'} "
        "up by 1 per row (a real running variable: name it with natex discover --forcing)"
    )


def _run_rdd(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    ds = _rdd_dataset(df, intake)
    # The bound outcome is a search-plan GUESS, not a declared fact, so it
    # stays in the forcing space and is estimated as an outcome wherever it
    # is not a role; only prep-plan-declared outcomes are reserved.
    rep = discover(
        ds, design="rdd", search_plan=intake.search_plan, rng=fam_rng,
        budget=budget, out=fam_dir, profile=intake.profile,
        outcome_candidates=_outcome_candidates(intake, df, declared),
        known_outcomes=_declared_outcomes(intake),
    )
    diagnostics = {"caveats": [FAMILIES["rdd"].caveat], "searched": rep.searched}
    best = rep.best()
    if best is None:
        return _scanless_result("rdd", rep, diagnostics)
    scan_status, scan_reason, scan_numbers, scan_caveats = _scan_gate(rep)
    diagnostics["caveats"] += scan_caveats
    s = best.summary
    diagnostics["effects_by_outcome"] = _best_effects_by_outcome(rep)
    mechanical = _mechanical_step_column(df, best.candidate.treatment, declared, intake)
    if mechanical is not None:
        diagnostics["mechanical_step"] = {
            "treatment": best.candidate.treatment, "column": mechanical,
        }
        diagnostics["caveats"].append(
            f"treatment {best.candidate.treatment!r} is a global deterministic step in the "
            f"time column {mechanical!r}: the scan re-finds the design's own adoption "
            "boundary (issue #52) — a deterministic step in time is not scan evidence of "
            "a natural experiment"
        )
    # Figure payload (task 7): the glue re-scans the BEST config's dataset
    # (best_dataset(ds, report)) at the same effective k/degree —
    # presentational only, the randomization test is NOT re-run.
    eff_budget = _effective_budget(intake.search_plan, budget)
    artifacts.update(
        ds=ds, report=rep, k=int(eff_budget["k"]), degree=int(eff_budget["degree"]),
        rng=fam_rng, summary=s,
    )
    p, density_p = best.p_value, s.get("density_p")
    if mechanical is not None:
        # The configuration is vacuous, whatever its p: nothing was tested.
        status, reason = "inconclusive", (
            f"mechanical rediscovery — treatment {best.candidate.treatment!r} is a "
            f"deterministic step in the time column {mechanical!r}, not a natural experiment"
        )
    elif (s.get("ties") or {}).get("inconclusive"):
        # Tied running values hid cuts from the scan: it proves neither a jump
        # nor its absence, whatever its p.
        status, reason = "inconclusive", s["ties"]["inconclusive"]
    elif not _finite(p):
        status, reason = "inconclusive", "scan p-value unavailable — the design was not tested"
    elif scan_status != "credible":
        status, reason = scan_status, scan_reason
    elif (s.get("ties") or {}).get("grouped"):
        # The p counts every row on its own, and these rows come in groups.
        status, reason = "inconclusive", s["ties"]["grouped"]
    elif s.get("placebo_passed") is False:
        # audit 3 phrasing: a failed placebo battery demotes the discovery.
        # Issue #34: None means the battery was VACUOUS (nothing testable) —
        # only an actual False is a failure.
        status, reason = "null", "descriptive only — placebo battery failed"
    elif not _finite(density_p):
        status, reason = (
            "inconclusive", "density diagnostic unavailable — manipulation check not run"
        )
    elif density_p <= ALPHA:
        status, reason = "null", f"density test rejects (p={density_p:.3f}) — manipulation risk"
    else:
        status = "credible"
        placebo_txt = (
            "placebo battery vacuous (no covariate was testable)"
            if s.get("placebo_passed") is None
            else "placebo battery passed"
        )
        reason = f"{scan_reason}, {placebo_txt}, density p={density_p:.2f}"
        if joint := _only_jointly_significant(rep):
            alone = any(  # false when --max-configs skipped them
                r.status == "scanned" and r.candidate.treatment == best.candidate.treatment
                and len(r.candidate.forcing) == 1 and r.candidate.forcing[0] in joint
                for r in rep.configs
            )
            reason += (
                f"; but only the joint scan over {', '.join(joint)} "
                f"{'is significant, no' if alone else 'was run, not a'} scan over "
                "one of them alone: a smooth hump in the treatment rate looks the same, so plot "
                "the treatment against each of them"
            )
    not_scanned = [e["column"] for e in rep.searched.get("excluded", ())
                   if e.get("time_like") and e["column"] != declared.time]
    if status == "null" and not_scanned:
        # A "null" must not read as a verdict on a reform by birth year.
        reason += (
            f"; not scanned, as calendar time: {', '.join(not_scanned)} (if one is a birth year "
            "or a duration, name it: natex discover --forcing)"
        )
    doubt, sentence = _row_number_doubt(ds, rep)
    if doubt and status == "null":  # the likeliest running variable was not tested
        status, reason = "inconclusive", f"{sentence}; the other columns: {reason}"
    elif doubt or (sentence and status == "null"):
        reason += f"; {sentence}"
    # placebo_holm in the scan summary is a per-covariate dict; key_numbers is
    # FLAT, so report the battery's decisive number — the min Holm-adjusted p
    # over usable entries (plain min over the reported vector, no new math) —
    # and keep the full dict in diagnostics. None when nothing is usable.
    holm = s.get("placebo_holm") or {}
    usable = [v for v in holm.values() if _finite(v)]
    key_numbers = {
        "llr": best.llr,
        "p_value": p,
        **scan_numbers,
        "density_p": density_p,
        "placebo_holm": min(usable) if usable else None,
        "n_configs_scanned": rep.searched["n_scanned"],
    }
    diagnostics["placebo_holm_by_covariate"] = holm
    if s.get("ties"):
        diagnostics["ties"] = s["ties"]
    effects = s.get("effects") or {}
    eff = effects.get("2sls")
    if eff:
        key_numbers.update(
            tau_2sls=eff["tau"], se_2sls=eff["se"],
            ci_low_2sls=eff["ci"][0], ci_high_2sls=eff["ci"][1],
        )
    why_no_effect = effects.get("error") or (eff or {}).get("reason")
    if why_no_effect:
        diagnostics["effect_2sls"] = why_no_effect
    diagnostics["best_candidate"] = best.candidate.model_dump()
    return FamilyResult(
        family="rdd", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )


def _did_checks(s: dict) -> tuple[str, str]:
    """(status, reason) of a did discovery whose scan p is small enough.

    "null" needs a check that was computed and failed. A check that could not
    be computed, or checks on a subset that is not the side whose treatment
    moved, leave the design untested: "inconclusive".
    """
    untested = {
        "did not adopt": "the search returned the side that did not adopt: its checks say "
                         "nothing about the side that did",
        "treatment kept": "the search returned the side that kept the treatment: its checks say "
                          "nothing about the side that lost it",
        "no contrast": "no other units whose treatment moved differently: nothing to compare",
    }.get(s.get("subset_role"))
    if untested is not None:
        return "inconclusive", untested
    notes = {check: s.get(f"{check}_note") for check in ("composition", "anticipation")}
    if not notes["composition"] and not s.get("composition_passed"):
        return "null", "composition check failed — the subset's makeup shifts at T0"
    if not notes["anticipation"] and not s.get("anticipation_passed"):
        return "null", "anticipation check failed — the subset's treatment shifts before T0"
    if any(notes.values()):
        return "inconclusive", "; ".join(
            f"{check} check not possible — {note}" for check, note in notes.items() if note
        )
    return "credible", "composition and anticipation checks passed"


def _run_did(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    ds = _did_dataset(df, intake, declared)
    rep = discover(
        ds, design="did", search_plan=intake.search_plan, rng=fam_rng,
        budget=budget, out=fam_dir, profile=intake.profile,
        known_outcomes=_declared_outcomes(intake),
    )
    diagnostics = {"caveats": [FAMILIES["did"].caveat], "searched": rep.searched}
    best = rep.best()
    if best is None:
        return _scanless_result("did", rep, diagnostics)
    scan_status, scan_reason, scan_numbers, scan_caveats = _scan_gate(rep)
    diagnostics["caveats"] += scan_caveats
    s = best.summary
    # Figure payload (task 7): the glue rebuilds the BEST config's panel and
    # draws the reported subset and T0 on it.
    artifacts.update(
        ds=ds, report=rep, budget=_effective_budget(intake.search_plan, budget), summary=s,
    )
    p = best.p_value
    if s.get("scan_note"):
        status, reason = "inconclusive", s["scan_note"]
    elif s.get("searched_dims") == []:
        # No column to form groups from: whatever its p, the search compared all
        # units before with all units after.
        status, reason = "inconclusive", (
            "no column describes groups of units, so the search only compared all units before "
            "with all units after: add one (a region, or a copy of the unit column under "
            "another name) if more than a few units adopt; for a few, see synthetic control (sc)"
        )
    elif scan_status == "null" and (missed := next(
        (r for r in rep.configs if r.summary.get("one_date_switch")), None
    )):
        # The policy is in the data, so "null" would be wrong: the search cannot form a
        # group that holds enough of the units that switch.
        (k, n), t = missed.summary["one_date_switch"], missed.candidate.treatment
        status, reason = "inconclusive", (
            f"{k} of {n} units switch {t} on one date, but no group formed from "
            f"{', '.join(missed.summary['searched_dims'])} stands out ({scan_reason}): this "
            "search did not test that policy; synthetic control (sc) can test single units"
        )
    elif not _finite(p):
        status, reason = "inconclusive", "scan p-value unavailable — the design was not tested"
    elif scan_status != "credible":
        status, reason = scan_status, scan_reason
    else:
        status, reason = _did_checks(s)
        if status == "credible":
            reason = f"{scan_reason}, {reason}"
    key_numbers = {
        "llr": best.llr,
        "p_value": p,
        **scan_numbers,
        "t0": s.get("t0"),
        "window": s.get("window"),
        "n_configs_scanned": rep.searched["n_scanned"],
        "treatment_change": s.get("treatment_change"),  # in the subset, against the others
    }
    for name in ("dd", "synthetic", "gess"):
        eff = (s.get("effects") or {}).get(name)
        if eff:
            key_numbers[f"tau_{name}"] = eff.get("tau")
            key_numbers[f"se_{name}"] = eff.get("se")
            key_numbers[f"p_{name}"] = eff.get("p")
            key_numbers[f"dose_{name}"] = eff.get("dose")  # audit 19: dose shown
    diagnostics["best_candidate"] = best.candidate.model_dump()
    diagnostics["subset_values"] = s.get("subset_values")
    diagnostics["subset_role"] = s.get("subset_role")
    diagnostics["background_degree"] = s.get("degree")
    if s.get("left_out_dims"):
        diagnostics["left_out_columns"] = s["left_out_dims"]
    return FamilyResult(
        family="did", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# kink / iv / sc / bunching / dee runners (plan task 6). Shared helpers first.
# ---------------------------------------------------------------------------

_NO_OUTCOME_REASON = "no numeric outcome column identified"

# audit 18: McCrary/density on calendar time is information-free when record
# times are design-determined; composition/anticipation carry the burden.
_AUDIT18_CAVEAT = (
    "a density test on the calendar-time column {col!r} is information-free when "
    "record times are design-determined (audit 18); composition and anticipation "
    "checks are the informative diagnostics"
)

_CALENDAR_KINK_CAVEAT = (
    "the running variable {col!r} is calendar time: this kink is a before/after "
    "slope contrast gated on the placebo-calibrated p over shifted cutoffs — the "
    "nominal HC1 p is oversized on serially correlated series (issue #51) and is "
    "reported for reference only; composition and anticipation caveats apply, "
    "not a density test (audit 18)"
)

_UNDECLARED_TIME_CAVEAT = (
    "the kink p at {col!r} is the ordinary HC1 p, which is oversized on calendar time "
    "(issue #51): if {col!r} is a date or a time counter, re-run with --time {arg}"
)


def _placebo_cutoff_grid(
    r: np.ndarray, cutoff: float, bandwidth: float,
    n_target: int = _PLACEBO_GRID_TARGET, exclusion_frac: float = 0.25,
) -> list[float]:
    """Shifted placebo cutoffs for one declared cutoff: distinct running values
    inside the central 10–90% of the support, excluding a quarter-bandwidth
    around the true cutoff (placebos must sit away from the hypothesized
    kink), thinned evenly to at most ``n_target``. Distinct values only —
    two cutoffs between the same observations would be one placebo twice."""
    finite = r[np.isfinite(r)]
    if finite.size == 0:
        return []
    lo, hi = np.quantile(finite, (0.1, 0.9))
    values = np.unique(finite)
    keep = (values >= lo) & (values <= hi) & (np.abs(values - cutoff) > exclusion_frac * bandwidth)
    inside = values[keep]
    if inside.size > n_target:
        idx = np.unique(np.linspace(0, inside.size - 1, n_target).round().astype(int))
        inside = inside[idx]
    return [float(v) for v in inside]


def _matched_placebo_windows(
    r: np.ndarray, cutoff: float, bandwidth: float,
    n_target: int = _PLACEBO_GRID_TARGET, exclusion_frac: float = 0.25,
) -> list[tuple[float, float, float]] | None:
    """Placebo ``(cutoff, low, high)`` for a declared cutoff with the start or end of the
    data inside its bandwidth, or None when the data reach further on both sides.

    With a few dates on one side the headline z is far noisier than at placebo dates
    with a full window, and a rank among those calls noise a kink 3-6 times too often.
    Every placebo window is therefore cut to the declared cutoff's own number of
    distinct running values before and after it; only positions that can host such a
    window are used, a quarter-bandwidth away and thinned as in the plain grid."""
    values = np.unique(r[np.isfinite(r)])
    if values.size == 0:
        return None
    if min(cutoff - values[0], values[-1] - cutoff) >= bandwidth:
        return None
    distance = values - cutoff
    before = int(np.sum((distance < 0.0) & (distance > -bandwidth)))
    after = int(np.sum((distance >= 0.0) & (distance < bandwidth)))
    if before == 0 or after == 0:
        return []
    hosts = np.arange(before, values.size - after + 1)
    hosts = hosts[np.abs(distance[hosts]) > exclusion_frac * bandwidth]
    if hosts.size > n_target:
        hosts = hosts[np.unique(np.linspace(0, hosts.size - 1, n_target).round().astype(int))]
    return [
        (float(values[i]), float(values[i - before]), float(values[i + after - 1]))
        for i in hosts
    ]


def _numeric_columns(intake: IntakeReport) -> set[str]:
    return {c.name for c in intake.profile.columns if c.is_numeric}


def _time_like_columns(intake: IntakeReport) -> set[str]:
    return {c.name for c in intake.profile.columns if c.is_time_like}


def _first_outcome_guess(
    intake: IntakeReport,
    df: pd.DataFrame,
    exclude: set[str],
    declared: DeclaredInputs | None = None,
) -> str | None:
    """First Understanding outcome guess that exists, is numeric, and is not excluded.

    Issue #52 hygiene: design and bookkeeping columns are never auto-assigned
    as outcomes — the declared time and unit, profiled panel unit/time
    columns, proposed did-structure unit/time columns, time-like columns, and
    monotone integer counters are all banned. An analyst can still study such
    a column deliberately through the dedicated CLIs; the survey's automatic
    role assignment must not.
    """
    numeric = _numeric_columns(intake)
    banned = set(exclude) | _time_like_columns(intake)
    if declared is not None:
        banned |= {c for c in (declared.time, declared.unit) if c is not None}
    for unit_col, time_col in intake.profile.panel_candidates:
        banned |= {unit_col, time_col}
    for structure in intake.understanding.did_structures:
        banned |= {structure.unit, structure.time}
    banned |= {
        c.name
        for c in intake.profile.columns
        if c.is_monotone and str(c.dtype).lower().startswith(("int", "uint"))
    }
    return next(
        (g.column for g in intake.understanding.outcomes
         if g.column not in banned and g.column in df.columns and g.column in numeric),
        None,
    )


def _mechanical_step_column(
    df: pd.DataFrame,
    treatment: str,
    declared: DeclaredInputs | None,
    intake: IntakeReport,
) -> str | None:
    """First time column in which ``treatment`` is a global deterministic
    monotone 0/1 step, or None (issue #52).

    Such a treatment IS the design's own adoption boundary: any scan
    "discovery" of it re-finds the construction, not a natural experiment.
    Staggered (unit-specific) adoption is deliberately NOT flagged — the
    per-time treated share is then strictly between 0 and 1.
    """
    candidates = _time_like_columns(intake)
    if declared is not None and declared.time is not None:
        candidates = candidates | {declared.time}
    return mechanical_step_column(df, treatment, candidates)


def _two_sided_p(tau: float, se: float) -> float:
    """Normal two-sided p for tau/se; NaN — never 0.0 — when undefined."""
    if not (np.isfinite(tau) and np.isfinite(se)) or se <= 0.0:
        return float("nan")
    return float(2.0 * stats.norm.sf(abs(tau / se)))


def _nanmean(a) -> float:
    """Mean over finite entries; NaN (never 0.0, never a warning) when none."""
    arr = np.asarray(a, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _min_holm(p_values: dict[str, float]) -> tuple[dict[str, float], float]:
    """Holm-adjust the vector; return (adjusted dict, min finite adjusted p or NaN)."""
    p_holm = _holm(p_values)
    usable = [v for v in p_holm.values() if np.isfinite(v)]
    return p_holm, (min(usable) if usable else float("nan"))


def _run_kink(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    numeric = _numeric_columns(intake)
    time_like = _time_like_columns(intake)
    caveats = [FAMILIES["kink"].caveat]
    skipped: dict[str, str] = {}  # per-cutoff recorded reasons (plan task 6)
    used_cutoffs: dict[str, float] = {}
    per_cutoff: dict[str, dict] = {}
    sensitivity: dict[str, list[dict]] = {}
    sensitivity_errors: dict[str, str] = {}
    p_values: dict[str, float] = {}
    saw_no_outcome = False

    for col, cuts in declared.cutoffs.items():
        if col not in df.columns:
            skipped[col] = f"cutoff column {col!r} not in the dataset"
            continue
        if col not in numeric:
            skipped[col] = f"cutoff column {col!r} is not numeric"
            continue
        outcome = _first_outcome_guess(intake, df, exclude={col}, declared=declared)
        if outcome is None:
            saw_no_outcome = True
            skipped[col] = _NO_OUTCOME_REASON
            continue
        r = df[col].to_numpy(dtype=float)
        y = df[outcome].to_numpy(dtype=float)
        for cut in cuts:
            c = float(cut)
            # Issue #48: several cutoffs may share one column; results keep
            # the bare column key for the single-declaration case and
            # qualify as ``col=value`` only under multiplicity.
            key = col if len(cuts) == 1 else f"{col}={c:g}"
            # Documented default with NO optimality claim: the median absolute
            # distance to the cutoff puts about half the sample in-window.
            bw = float(np.nanquantile(np.abs(r - c), 0.5))
            if not (np.isfinite(bw) and bw > 0.0):
                skipped[key] = (
                    "default bandwidth (median |running - cutoff|) is not finite and positive"
                )
                continue
            try:
                est = regression_kink(y, r, policy_kink=1.0, cutoff=c, bandwidth=bw)
            except (ValueError, np.linalg.LinAlgError) as exc:
                skipped[key] = f"kink fit failed: {exc}"
                continue
            used_cutoffs[key] = c
            # With policy_kink=1, tau IS the reduced-form outcome slope kink
            # (right-minus-left, kink-card convention).
            nominal_p = _two_sided_p(est.tau, est.se)
            per_cutoff[key] = {
                "cutoff": c, "outcome": outcome, "tau": est.tau, "se": est.se,
                "ci": list(est.ci), "bandwidth": bw, "n_used": est.n_used,
                "p_value": nominal_p, "nominal_p": nominal_p, "inference": "nominal_hc1",
            }
            if est.extras.get("reason"):
                per_cutoff[key]["fit_reason"] = est.extras["reason"]
            if col in time_like:
                # Calendar time: the gate is the placebo-calibrated p over
                # shifted cutoffs (kink method card); HC1 is nominal only.
                grid_cutoffs = _placebo_cutoff_grid(r, c, bw)
                dates = np.unique(r[np.isfinite(r) & np.isfinite(y)])
                matched = _matched_placebo_windows(dates, c, bw)
                calibrated = by_z = by_size = float("nan")
                n_placebos, floor, size = 0, float("nan"), float("nan")
                if grid_cutoffs:
                    try:
                        grid = placebo_kinks(y, r, grid_cutoffs, bandwidth=bw)
                        short = placebo_kinks(
                            y, r, [w[0] for w in matched], bandwidth=bw,
                            windows=[w[1:] for w in matched],
                        ) if matched else None
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        per_cutoff[key]["placebo_error"] = str(exc)
                    else:
                        n_placebos = grid.n_evaluated
                        floor, size = grid.min_attainable_p, grid.empirical_size
                        if matched is not None:
                            n_placebos = min(n_placebos, short.n_evaluated if matched else 0)
                            floor = 1.0 / (n_placebos + 1) if n_placebos else float("nan")
                        if n_placebos >= MIN_PLACEBO_CUTOFFS:
                            calibrated = placebo_calibrated_p(est, grid)
                            if matched is not None:
                                by_z = placebo_calibrated_p(est, short)
                                by_size = placebo_calibrated_p(est, short, statistic="estimate")
                full_p = calibrated
                if matched is not None:
                    # Each hurdle stops a different false alarm: z from a few dates can be
                    # large by a lucky standard error, a slope change can be large because
                    # the noise grew, and on a smooth curve the last dates always win among
                    # short windows. The largest p counts.
                    calibrated = float(np.max([full_p, by_z, by_size]))
                per_cutoff[key].update({
                    "inference": "placebo_calibrated",
                    "p_value": calibrated,
                    "placebo_calibrated_p": calibrated,
                    "placebo_windows": "full" if matched is None else "matched",
                    "n_placebos": n_placebos,
                    "min_attainable_p": floor,
                    "placebo_rejection_rate": size,  # empirical size at nominal ALPHA
                })
                if matched is not None:
                    per_cutoff[key].update(
                        placebo_p_full_windows=full_p, placebo_p_by_z=by_z,
                        placebo_p_by_size=by_size,
                    )
                notes = []
                if matched is not None and "fit_reason" not in per_cutoff[key]:
                    notes.append(
                        f"the data start or end inside the bandwidth of {col}={c:g} "
                        f"({np.sum(dates < c)} dates before it, {np.sum(dates >= c)} from it on): "
                        "besides the usual ranking by z it is ranked by z and by the size of the "
                        "slope change among placebo dates with equally short windows, and the "
                        "largest p counts"
                    )
                    caveats.append(notes[0])
                if n_placebos < MIN_PLACEBO_CUTOFFS:
                    notes.append(
                        f"only {n_placebos} usable placebo cutoff positions: the calibrated "
                        f"floor 1/(n+1) sits above {ALPHA}, so this cutoff is not gateable"
                    )
                if notes:
                    per_cutoff[key]["inference_note"] = "; ".join(notes)
                p_values[key] = calibrated
            else:
                p_values[key] = nominal_p
            # Figure payload (task 7): kink_fit_plot per usable cutoff.
            artifacts.setdefault("cutoffs", []).append({
                "key": key, "column": col, "running": r, "outcome_values": y, "cutoff": c,
                "bandwidth": bw, "estimate": est,
            })
            bws = [0.5 * bw, bw, 2.0 * bw]
            try:
                grid = sensitivity_grid(y, r, bandwidths=bws, policy_kink=1.0, cutoff=c)
                sensitivity[key] = [
                    {"bandwidth": h, "tau": g.tau, "se": g.se}
                    for h, g in zip(bws, grid, strict=True)
                ]
            except (ValueError, np.linalg.LinAlgError) as exc:
                sensitivity_errors[key] = str(exc)
        if col in time_like:
            caveats.append(_CALENDAR_KINK_CAVEAT.format(col=col))
        else:
            caveats.append(_UNDECLARED_TIME_CAVEAT.format(col=col, arg=shlex.quote(col)))

    # Issue #52: the survey kink pools ALL rows — with a binary group column
    # in the data, a treated-vs-control (group DiK) contrast is out of its
    # vocabulary, and a pooled null must say so instead of implying it.
    group_columns = [
        c for c in intake.profile.treatment_candidates if c in df.columns
    ]
    if group_columns and per_cutoff:
        caveats.append(
            f"binary group column(s) {group_columns} present: the pooled survey kink "
            "cannot express a group (difference-in-kinks) contrast, so a pooled null "
            "does not rule out a group-specific kink — run "
            "natex kink --design dik --group <col> for that contrast"
        )

    diagnostics = {
        "caveats": caveats, "cutoffs": used_cutoffs, "per_cutoff": per_cutoff,
        "sensitivity": sensitivity,
    }
    if skipped:
        diagnostics["skipped_cutoffs"] = skipped
    if sensitivity_errors:
        diagnostics["sensitivity_errors"] = sensitivity_errors

    if not per_cutoff:
        reason = _NO_OUTCOME_REASON if saw_no_outcome else (
            "no usable declared cutoff ("
            + "; ".join(f"{c}: {r}" for c, r in skipped.items()) + ")"
        )
        return FamilyResult(
            family="kink", status="needs_input", reason=reason,
            diagnostics=diagnostics,
        )

    p_holm, min_holm = _min_holm(p_values)
    diagnostics["p_holm"] = p_holm
    tested = [k for k, p in p_values.items() if np.isfinite(p)]
    m = len(tested)  # Holm's multiplier: a cutoff without a p-value was not tested
    calibrated_keys = [k for k, d in per_cutoff.items() if d["inference"] == "placebo_calibrated"]
    label = "placebo-calibrated kink p" if calibrated_keys else "kink p"
    # Holm multiplies the smallest p by m, so a floor of 1/(N+1) clears ALPHA only from
    # 19, 39, 59, ... placebo dates on for 1, 2, 3, ... tested cutoffs.
    needed = max(m, 1) * (MIN_PLACEBO_CUTOFFS + 1) - 1
    floored = {
        k: per_cutoff[k]["n_placebos"]
        for k in calibrated_keys
        if per_cutoff[k]["n_placebos"] < needed and "fit_reason" not in per_cutoff[k]
    }
    matched_keys = [k for k in calibrated_keys if per_cutoff[k]["placebo_windows"] == "matched"]
    detail = ", ".join(
        f"{k}: {n} with equally short windows" if k in matched_keys else f"{k}: {n}"
        for k, n in floored.items()
    )
    could_pass = [k for k in tested if k not in floored]
    no_verdict = dict(skipped)  # declared cutoffs that must not read as a tested null
    for k, d in per_cutoff.items():
        if k in floored:
            need = f"{needed} needed with {m} dates" if k in tested else (
                f"{MIN_PLACEBO_CUTOFFS} needed"
            )
            no_verdict[k] = f"{floored[k]} placebo dates, {need}"
        elif k not in tested:
            no_verdict[k] = d.get("fit_reason", "no finite p-value")

    def not_testable(leave_out=()) -> str:
        names = [f"{k} ({why})" for k, why in no_verdict.items() if k not in leave_out]
        return "; not testable: " + ", ".join(names) if names else ""

    # Dates that stand out but cannot be called: only on their own, because Holm lifts the
    # floor of their p above ALPHA, or among equally short windows by one ranking or both
    # without passing all three. (Full windows alone prove nothing near the edge.)
    short_p = {
        k: min(per_cutoff[k]["placebo_p_by_z"], per_cutoff[k]["placebo_p_by_size"])
        for k in matched_keys if k in could_pass
    }
    short_holm, _ = _min_holm({**p_values, **short_p})
    unsettled = {}
    for k in tested:
        if k in floored and p_values[k] <= ALPHA:
            unsettled[k] = f"only on its own (p={p_values[k]:.2g}; {no_verdict[k]})"
        elif k in short_p and short_p[k] < p_values[k] and short_holm[k] <= ALPHA:
            d = per_cutoff[k]
            unsettled[k] = (
                "in some of three rankings only (among equally short windows "
                f"p={d['placebo_p_by_z']:.2g} by z and {d['placebo_p_by_size']:.2g} by the size "
                f"of the slope change, among full windows {d['placebo_p_full_windows']:.2g} by z"
                + (f"; times {m} for {m} dates)" if m > 1 else ")")
            )

    if not np.isfinite(min_holm):
        status = "inconclusive"
        if floored:
            reason = (
                "calendar-time kink not gateable: too few placebo cutoff positions for a "
                f"placebo-calibrated p at or below {ALPHA} ({detail}; {MIN_PLACEBO_CUTOFFS} "
                "needed)"
            )
        else:
            reason = "kink fits degenerate — no finite kink p-value at any declared cutoff"
        reason += not_testable(leave_out=floored)
    elif min_holm <= ALPHA:
        status = "credible"
        reason = (
            f"min Holm-adjusted {label}={min_holm:.3g} at or below {ALPHA} "
            f"across {m} tested cutoff(s)"
        ) + not_testable(leave_out=tested)
    elif not could_pass:
        status = "inconclusive"
        enough_for = (max(floored.values()) + 1) // (MIN_PLACEBO_CUTOFFS + 1)
        reason = (
            f"no bend could pass with {m} tested dates: Holm multiplies the smallest p by {m}, "
            f"so a date needs at least {needed} placebo dates ({detail}) — declare at most "
            f"{enough_for} date(s)"
        ) + (
            ", or use a longer or finer series" if needed <= _PLACEBO_GRID_TARGET
            else f" (the survey uses at most {_PLACEBO_GRID_TARGET} placebo dates)"
        ) + not_testable(leave_out=tested)
    elif unsettled:
        status = "inconclusive"
        reason = "a declared date stands out but cannot be called: " + "; ".join(
            f"{k} {why}" for k, why in unsettled.items()
        ) + not_testable(leave_out=unsettled)
    else:
        status = "null"
        reason = (
            f"min Holm-adjusted {label}={min_holm:.3g} above {ALPHA} "
            f"across {len(could_pass)} tested cutoff(s)"
        ) + not_testable()
        if group_columns:
            reason += " (pooled across groups; a group-DiK contrast is not expressible here)"
    first = per_cutoff[next(iter(per_cutoff))]
    key_numbers = {
        "tau": first["tau"], "se": first["se"],
        "ci_low": first["ci"][0], "ci_high": first["ci"][1],
        "bandwidth": first["bandwidth"], "n_used": first["n_used"],
        "p_value": first["p_value"], "min_holm_p": min_holm,
    }
    if first["inference"] == "placebo_calibrated":
        key_numbers.update(
            nominal_p=first["nominal_p"],
            placebo_calibrated_p=first["placebo_calibrated_p"],
            n_placebos=first["n_placebos"],
        )
        if first["placebo_windows"] == "matched":
            key_numbers.update({
                name: first[name]
                for name in ("placebo_p_full_windows", "placebo_p_by_z", "placebo_p_by_size")
            })
    return FamilyResult(
        family="kink", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )


def _run_iv(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    numeric = _numeric_columns(intake)
    named = [g.column for g in intake.understanding.treatments if g.column in df.columns]
    yes_no = intake.profile.treatment_candidates
    guesses = [*named, *yes_no]
    if not guesses:
        raise ValueError("no treatment candidate available for the iv family")
    # The first guess is often the first yes/no column, and that can be a declared
    # instrument (a lottery): it is never the treatment. Nor is a column with one value.
    left = list(dict.fromkeys(
        c for c in guesses if c not in declared.instruments and df[c].nunique() > 1
    ))
    unclear = None
    if not left:
        unclear = (
            "every possible treatment column is a declared instrument "
            f"({', '.join(declared.instruments)})"
        )
    elif guesses[0] in declared.instruments and named in ([], yes_no):
        # Without an analyst the guesses are the yes/no columns in file order. Behind an
        # instrument, the next one can just as well be a covariate (female) or a RESULT of the
        # treatment (passed the exam), above all if the treatment is a number (hours).
        numbers = outcome_candidates(
            intake.profile, intake.understanding, df,
            (declared.unit, declared.time, *declared.instruments),
        )
        if len(left) > 1 or len(numbers) > 1:
            unclear = (
                f"the first yes/no column ({guesses[0]}) is a declared instrument, and more than "
                "one other column can be the treatment"
            )
    if unclear:
        return FamilyResult(
            family="iv", status="needs_input",
            reason=f"{unclear}; name the treatment with `natex instruments --treatment`",
            diagnostics={"caveats": [FAMILIES["iv"].caveat]},
        )
    treatment = left[0]

    dropped: dict[str, str] = {}
    pool: list[str] = []
    for col in declared.instruments:
        if col not in df.columns:
            dropped[col] = "not in the dataset"
        elif col not in numeric:
            dropped[col] = "not numeric"
        else:
            pool.append(col)
    if not pool:
        reason = (
            "no usable declared instrument column ("
            + "; ".join(f"{c}: {r}" for c, r in dropped.items()) + ")"
        )
        return FamilyResult(
            family="iv", status="needs_input", reason=reason,
            diagnostics={"caveats": [FAMILIES["iv"].caveat],
                         "dropped_instruments": dropped},
        )
    outcome = _first_outcome_guess(intake, df, exclude={treatment, *pool}, declared=declared)

    res = discover_instruments(
        df, treatment, pool, outcome=outcome, honest=True, rng=fam_rng
    )
    search, est = res.search, res.estimate
    diagnostics = {
        "caveats": [FAMILIES["iv"].caveat],
        "honest_split": (
            f"instruments selected on a {res.n_discovery}-row discovery half and "
            f"estimated on a held-out {res.n_estimation}-row half"
        ),
        "treatment": treatment, "outcome": outcome, "pool": pool,
        "selected": list(search.selected),
        "first_stage_F_discovery": search.first_stage_F,
        "partial_r2_discovery": search.partial_r2,
    }
    if dropped:
        diagnostics["dropped_instruments"] = dropped
    key_numbers: dict = {
        "n_selected": len(search.selected),
        "first_stage_F": est.first_stage_F if est is not None else search.first_stage_F,
        "partial_r2": est.partial_r2 if est is not None else search.partial_r2,
        "n_discovery": res.n_discovery, "n_estimation": res.n_estimation,
    }
    if est is not None:
        key_numbers.update(
            tau=est.tau, se=est.se, ci_low=est.ci[0], ci_high=est.ci[1],
            j_p=est.j_p, ar_kind=est.ar_kind,
        )
        if est.ar_ci is not None:
            key_numbers.update(ar_ci_low=est.ar_ci[0], ar_ci_high=est.ar_ci[1])
        # Figure payload (task 7): forest of the 2SLS row (+ finite AR interval).
        artifacts["estimate"] = est

    # Selected instruments with one value per state, or one per year: far fewer cases than rows.
    panel = next(iter(intake.profile.panel_candidates), (None, None))
    shared: list[tuple[str, list[str]]] = []
    for by in (declared.unit or panel[0], declared.time or panel[1]):
        if by not in df.columns:
            continue
        rows = df[by].value_counts()
        if float((rows**2).sum() / rows.sum()) > MAX_ROWS_PER_CASE:
            same = [c for c in search.selected if (df.groupby(by)[c].nunique() <= 1).all()]
            shared += [(by, same)] if same else []
    diagnostics["one_value_per"] = dict(shared)

    if not search.selected:
        status, reason = "null", "no instrument selected from the declared pool"
    elif search.weak or (est is not None and est.weak_instrument):
        # audit 10: first-stage relevance is measured, never assumed — a weak
        # first stage on EITHER half demotes the family.
        weak_f = search.first_stage_F if search.weak else est.first_stage_F
        half = "discovery" if search.weak else "estimation"
        status = "null"
        if _finite(weak_f):
            reason = (
                f"weak first stage (F={weak_f:.1f} on the {half} half) — "
                "instrument relevance not established (audit 10)"
            )
        else:
            reason = (
                f"first-stage F unavailable on the {half} half — "
                "instrument relevance not established (audit 10)"
            )
    elif est is not None and est.j_p is not None and not est.j_p > ALPHA:
        # A strong first stage does not make the instruments agree. J <= ALPHA
        # points to an invalid instrument, not to which one.
        status = "inconclusive"
        reason = (
            "the instruments contradict each other (over-identification test "
            f"p={est.j_p:.2g}): at least one looks invalid and the data cannot say which"
            if _finite(est.j_p) else
            "the over-identification test could not be computed — agreement of the "
            "instruments not established"
        )
    elif est is not None and est.ar_kind != "interval":
        status = "inconclusive"
        reason = (
            f"the Anderson-Rubin set is {est.ar_kind or 'unavailable'} — "
            "no finite range of effects fits the instruments (the set assumes "
            "equal noise in all rows)"
        )
    elif shared:
        # F and the intervals count every row; no clustered version exists yet.
        by, same = min(shared, key=lambda item: df[item[0]].nunique())
        status = "inconclusive"
        reason = (
            f"{', '.join(same)} has one value per {by}, so {len(df)} rows are only "
            f"{df[by].nunique()} separate cases and the first-stage F and the interval "
            f"look too good; use one row per {by} (below 80 rows with `natex instruments`)"
        )
    else:
        f_used = key_numbers["first_stage_F"]
        tail = (
            " (selection only — no outcome column identified)"
            if est is None else " on the held-out estimation half"
        )
        status = "credible"
        reason = (
            f"{len(search.selected)} instrument(s) selected with "
            f"first-stage F={f_used:.1f}{tail}"
        )
    # Both columns are guesses: the verdict has to say what it is about.
    about = f"effect of {treatment} on {outcome}" if outcome else f"treatment {treatment}"
    return FamilyResult(
        family="iv", status=status, reason=f"{about}: {reason}",
        key_numbers=key_numbers, diagnostics=diagnostics,
        no_figure_reason=(
            "no figure: selection-only run (no outcome column)"
            if outcome is None else None
        ),
    )


def _run_sc(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    profile = intake.profile
    panel = profile.panel_candidates[0] if profile.panel_candidates else (None, None)
    unit = declared.unit or panel[0]
    time = declared.time or panel[1]
    if unit is None or time is None:
        raise ValueError("no panel structure (unit, time) declared or profiled for sc")
    outcome = _first_outcome_guess(
        intake, df, exclude={unit, time, *profile.treatment_candidates}, declared=declared
    )
    diagnostics: dict = {
        "caveats": [FAMILIES["sc"].caveat], "unit": unit, "time": time,
        "outcome": outcome,
    }
    if outcome is None:
        return FamilyResult(
            family="sc", status="needs_input", reason=_NO_OUTCOME_REASON,
            diagnostics=diagnostics,
        )
    Y, units, times = unit_time_matrix(df, unit, time, outcome)

    treated_rows = None  # one row per unit when several treated units are pooled
    left_out = ""  # says how many treated units had outcomes on both sides of the start
    treated = declared.treated_unit
    t0 = declared.t0
    tcol = None
    if treated is None or t0 is None:
        def starts_in_some_units(col: str) -> bool:
            start = df[df[col] == 1].groupby(unit)[time].min()
            return (
                0 < len(start) < df[unit].nunique() and start.min() > df[time].min()
                # and it fits the half that an analyst gave
                and (treated is None or str(treated) in {str(u) for u in start.index})
                and (t0 is None or start.min() == float(t0))
            )

        # Not simply the first yes/no column: one that every unit has, or some unit
        # from the first date on, leaves no donors or no time before the start. (With a
        # unit or a date from an analyst, such a column can still give the other half.)
        yes_no = [c for c in profile.treatment_candidates if c in df.columns]
        tcol = next(filter(starts_in_some_units, yes_no), yes_no[0] if yes_no else None)
        diagnostics["treatment"] = tcol
        if tcol is None:
            return FamilyResult(
                family="sc", status="needs_input",
                reason=(
                    "could not identify a treated unit (no binary treatment column "
                    "profiled); provide treated_unit/t0 via guidance"
                ),
                diagnostics=diagnostics,
            )
        t_on = df[tcol].to_numpy(dtype=float) == 1.0
        if treated is None:
            ever = pd.unique(df.loc[t_on, unit])  # per-unit ever-treated set
            if len(ever) == 0:
                return FamilyResult(
                    family="sc", status="needs_input",
                    reason=(
                        f"could not identify a treated unit from {tcol!r} "
                        "(no row has value 1); provide treated_unit/t0 via guidance"
                    ),
                    diagnostics=diagnostics,
                )
            if len(ever) > 1:
                # A unit without an outcome before or after the start has no rank, and in
                # the average its own level would look like an effect.
                start = float(df.loc[t_on, time].min() if t0 is None else t0)
                seen = np.isfinite(Y)
                both = seen[:, times < start].any(axis=1) & seen[:, times >= start].any(axis=1)
                n_ever, drop = len(ever), np.isin(units, ever) & ~both
                if 0 < drop.sum() < n_ever:
                    left_out = f"{n_ever - drop.sum()} of {n_ever} treated units could be compared: "
                    diagnostics["treated_units_left_out"] = [str(u) for u in units[drop]]
                    ever = ever[~np.isin(ever, units[drop])]
                    t_on &= df[unit].isin(ever).to_numpy()
                    Y, units = Y[~drop], units[~drop]
            if len(ever) > 1:
                # Issue #50: a treated indicator marking several units is a
                # legitimate design — aggregate the ever-treated units into
                # one treated series (mean by time) instead of refusing.
                treated_units = [str(u) for u in ever]
                mask = np.isin(units, ever)
                block = treated_rows = Y[mask]
                finite = np.isfinite(block)
                counts = finite.sum(axis=0)
                sums = np.where(finite, block, 0.0).sum(axis=0)
                aggregate_row = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
                treated = f"aggregate({len(treated_units)} treated units)"
                Y = np.vstack([Y[~mask], aggregate_row])
                units = np.append(units[~mask], treated)
                adoption = sorted(
                    float(df.loc[t_on & (df[unit] == u), time].min()) for u in ever
                )
                diagnostics["treated_units_aggregated"] = treated_units
                diagnostics["treated_adoption_times"] = adoption
                caveat = (
                    f"multi-treated aggregate: {treated_units} pooled as the per-time "
                    "mean outcome; unit-level effect heterogeneity is not identified; the "
                    "p-value ranks each treated unit on its own among the donors, because an "
                    "average is quieter than a single unit"
                )
                if len(set(adoption)) > 1:
                    caveat += (
                        f"; adoption is staggered ({adoption}) and t0 uses the "
                        "earliest adoption"
                    )
                diagnostics["caveats"].append(caveat)
            else:
                treated = ever[0]
        if t0 is None:
            t0 = float(df.loc[t_on, time].min())  # min(time where T == 1)
    t0 = float(t0)
    diagnostics["treated_unit"] = treated
    diagnostics["t0"] = t0

    sel = select_donors(Y, units, times, treated, t0)
    if "failure" in sel.extras:
        failure = str(sel.extras["failure"])
        return FamilyResult(
            family="sc", status="failed", reason=failure, error=failure,
            diagnostics=diagnostics,
        )
    treated = sel.treated_unit
    diagnostics["treated_unit"] = treated
    # Figure payload (task 7): per-period treated-minus-synthetic gap.
    artifacts.update(times=sel.times, gaps=sel.effect_by_time, t0=t0)
    rep = sc_placebo_test(Y, units, times, treated, t0)
    diagnostics["n_skipped_placebos"] = rep.n_skipped
    key_numbers = {
        "att_post": sel.att_post, "pre_rmspe": sel.pre_rmspe,
        "post_rmspe": sel.post_rmspe, "ratio_treated": rep.ratio_treated,
        "p_value": rep.p_value, "n_donors": len(sel.donors),
        "n_placebos": len(rep.ratios),
    }
    p = rep.p_value  # audit 5: the +1-rank RMSPE-ratio p, verbatim
    test, gate = f"{left_out}in-space placebo RMSPE-ratio", SC_ALPHA
    if treated_rows is not None:
        p, own = sc_rank_sum_p(treated_rows, Y[:-1], units[:-1], times, t0, rep.ratios)
        key_numbers["p_value"] = p
        diagnostics["treated_unit_ratios"] = own.tolist()
        diagnostics["p_value_of_the_average"] = rep.p_value
        # This p is not coarse, so the usual gate applies.
        test, gate = f"{test} rank-sum test of {len(own)} treated units", ALPHA
    if np.isnan(rep.ratio_treated):
        status, reason = "inconclusive", (
            "the treated unit cannot be compared with its donors both before and after the "
            "start (missing outcomes) — not tested"
        )
    elif not _finite(p):
        status, reason = (
            "inconclusive",
            "too few usable placebos (<5) for the RMSPE-ratio placebo test — not tested",
        )
    elif p <= gate:
        status = "credible"
        shown = f"{p:.3f}" if p >= 0.001 else f"{p:.1g}"
        reason = f"{test} p={shown} at or below {gate}"
    else:
        status = "null"
        reason = f"{test} p={p:.2f} above {gate}"
    if tcol is not None:  # a guess: the verdict has to say what it is about
        reason = f"effect of {tcol} on {outcome}: {reason}"
    return FamilyResult(
        family="sc", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )


def _jump_direction(theta: float) -> str:
    """theta = log(density just above / just below); a jump alone cannot say
    which side carries the abnormal mass, so both readings are named."""
    if theta > 0:
        return "excess mass just above (or missing mass just below)"
    return "missing mass just above (or excess mass just below)"


def _run_bunching(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    numeric = _numeric_columns(intake)
    time_like = _time_like_columns(intake)
    caveats = [FAMILIES["bunching"].caveat]
    skipped: dict[str, str] = {}
    per_threshold: dict[str, dict] = {}
    p_values: dict[str, float] = {}
    labels: dict[str, str] = {}  # key -> "col=value", for the reason
    no_window: list[str] = []  # threshold columns without a declared window
    coarse: list[str] = []  # thresholds whose values are too coarse for the bins
    refused: set[str] = set()  # keys of both
    windows = declared.bunching_window

    for col, thrs in declared.thresholds.items():
        if col not in df.columns:
            skipped[col] = f"threshold column {col!r} not in the dataset"
            continue
        if col not in numeric:
            skipped[col] = f"threshold column {col!r} is not numeric"
            continue
        window = windows.get(col) if isinstance(windows, dict) else windows
        if window is None:
            no_window.append(col)
        for thr in thrs:
            t = float(thr)
            # Issue #48 key convention: bare column when one declared value,
            # ``col=value`` under multiplicity.
            key = col if len(thrs) == 1 else f"{col}={t:g}"
            s = df[col].to_numpy(dtype=float) - t
            labels[key] = f"{col}={t:g}"
            if window is None:
                # The density model is log-linear on each side: over the full
                # range the curvature of any smooth density reads as a jump.
                nan = float("nan")
                rep = DensityReport(nan, nan, nan, note="not tested: no local window declared")
                refused.add(key)
            else:
                # drops non-finite s itself; issue #42: the declared window
                # restricts the fit to |s| <= window (local jump, not full support)
                rep = binned_poisson_jump(s, window=window)
                # Whole numbers (employees, ages, marks) cannot fill the 20 equal bins
                # evenly: one bin holds a value more than the next, and the fit reads that
                # as a jump. Harmless while the rows behind one value stay below half the
                # standard error of a bin's count.
                inside = s[np.abs(s) <= window]
                n_values = np.unique(inside).size
                if inside.size > n_values * max(2.0, 0.5 * np.sqrt(inside.size / 20)):
                    found = f"{n_values} different values in {inside.size} rows"
                    rep = dataclasses.replace(
                        rep, p_value=float("nan"), theta=float("nan"), se=float("nan"),
                        note=f"not tested: only {found} inside the window",
                    )
                    coarse.append(f"{labels[key]} has {found}")
                    refused.add(key)
            p_values[key] = rep.p_value
            per_threshold[key] = {
                "threshold": t, "p_value": rep.p_value, "theta": rep.theta,
                "se": rep.se, "window": window,
                "n_finite": int(np.isfinite(s).sum()),
                # issue #44 audit trail: side counts and the refusal reason
                "n_left": rep.n_left, "n_right": rep.n_right, "note": rep.note,
            }
            # Figure payload (task 7): bunching_hist per usable threshold.
            artifacts.setdefault("thresholds", []).append({
                "key": key, "column": col, "values": df[col].to_numpy(dtype=float),
                "threshold": t, "p_value": rep.p_value,
            })
        if col in time_like:
            caveats.append(_AUDIT18_CAVEAT.format(col=col))

    diagnostics: dict = {"caveats": caveats, "per_threshold": per_threshold}
    if skipped:
        diagnostics["skipped_thresholds"] = skipped
    if not per_threshold:
        reason = (
            "no usable declared threshold ("
            + "; ".join(f"{c}: {r}" for c, r in skipped.items()) + ")"
        )
        return FamilyResult(
            family="bunching", status="needs_input", reason=reason,
            diagnostics=diagnostics,
        )

    p_holm, min_holm = _min_holm(p_values)
    diagnostics["p_holm"] = p_holm
    why = []
    if no_window:
        why.append(
            "no local window: add "
            + " ".join(f"--bunching-window {shlex.quote(f'{c}=WIDTH')}" for c in no_window)
            + " (over the full range the curvature of a smooth density looks like a jump)"
        )
    if coarse:
        why.append(
            "too few different values inside the window, which looks like a jump: "
            + ", ".join(coarse)
        )
    untested = "; ".join(why)
    if not np.isfinite(min_holm):
        status = "inconclusive"
        reason = untested or "density fits degenerate at every declared threshold"
        if untested and any(k not in refused for k in per_threshold):
            reason += "; density fits degenerate at the other declared threshold(s)"
    elif min_holm <= ALPHA:
        status = "credible"
        jumps = "; ".join(
            f"at {labels[k]}: {_jump_direction(per_threshold[k]['theta'])}"
            for k, p in p_holm.items() if p <= ALPHA
        )
        reason = (
            f"density jump {jumps} — bunching/manipulation signal "
            f"(min Holm-adjusted p={min_holm:.3g})"
        )
    else:
        status = "null"
        reason = (
            "no density discontinuity at the declared threshold(s) "
            f"(min Holm-adjusted p={min_holm:.2f})"
        )
    if untested and np.isfinite(min_holm):
        reason += f"; not every threshold was tested — {untested}"
    first = per_threshold[next(iter(per_threshold))]
    key_numbers = {
        "p_value": first["p_value"], "theta": first["theta"],
        "n_finite": first["n_finite"], "min_holm_p": min_holm,
    }
    return FamilyResult(
        family="bunching", status=status, reason=reason,
        key_numbers=key_numbers, diagnostics=diagnostics,
    )


# dee query lattice: fewer points per forcing dim than the CLI debias
# default (15) — the survey favors breadth over surface resolution.
_DEE_GRID = 8


def _validated_design(rep: DiscoverReport) -> tuple[DiscoverReport, str | None]:
    """The report headed by the configuration dee debiases, plus a caveat when
    that is not the winner.

    It is the reported rdd configuration. When the guessed outcome is one of
    its running variables it has no outcome left to debias; then the
    configuration of the SAME treatment that names an outcome and cleared the
    same checks (scan p no larger than the winner's, no cuts hidden by tied
    values, no rows that come in groups, placebo battery not failed, density
    test not rejecting) stands in,
    highest LLR first. Its corrected p is the caller's to compute. With no such
    configuration the reported one stays, outcome and all missing.
    """
    best = rep.best()
    if best.candidate.outcome is None:
        passed = [
            i for i, r in enumerate(rep.configs)
            if r.status == "scanned"
            and r.candidate.treatment == best.candidate.treatment
            and r.candidate.outcome is not None
            and r.p_value <= best.p_value
            and not (r.summary.get("ties") or {}).get("inconclusive")
            and not (r.summary.get("ties") or {}).get("grouped")
            and r.summary.get("placebo_passed") is not False
            and _finite(r.summary.get("density_p")) and r.summary["density_p"] > ALPHA
        ]
        if passed:
            i = max(passed, key=lambda j: rep.configs[j].llr)
            c = rep.configs[i].candidate
            return dataclasses.replace(rep, best_index=i), (
                f"the reported rdd configuration ({best.candidate.treatment} on "
                f"{', '.join(best.candidate.forcing)}) leaves no outcome to debias; this family "
                f"uses {c.treatment} on {', '.join(c.forcing)} with outcome {c.outcome}, which "
                "passed the same checks"
            )
    return rep, None


def _run_dee(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
    rdd: dict,
) -> FamilyResult:
    # The survey() loop already gated on a CREDIBLE rdd family result; ``rdd``
    # is that family's figure payload (starting dataset + discover report), and
    # dee debiases the VALIDATED treatment, not the first planned one.
    rep, stand_in = _validated_design(rdd["report"])
    ds = best_dataset(rdd["ds"], rep)
    caveats = [FAMILIES["dee"].caveat, *([stand_in] if stand_in else [])]
    design = {
        "treatment": ds.spec.treatment, "outcome": ds.spec.outcome,
        "forcing": list(ds.spec.forcing),
    }
    if ds.y is None:
        return FamilyResult(
            family="dee", status="inconclusive",
            reason=(
                f"the validated discovery ({design['treatment']} on "
                f"{', '.join(design['forcing'])}) has no outcome column and no other "
                "configuration of that treatment with an outcome passed the same checks — "
                "nothing to debias"
            ),
            diagnostics={"caveats": caveats, **design},
        )
    # query lattice: _DEE_GRID points per forcing dim over observed ranges
    try:
        query = query_lattice(ds.Z_recorded, _DEE_GRID)
    except QueryLatticeTooLarge as exc:
        # Too many running variables for a joint grid: nothing was estimated.
        reason = f"{exc}; run `natex debias` with fewer --forcing columns or a lower --grid"
        return FamilyResult(
            family="dee", status="skipped", reason=reason,
            no_figure_reason=f"no figure: family did not run ({reason})",
        )
    eff = _effective_budget(intake.search_plan, budget)
    scan = lord3_scan(ds, k=int(eff["k"]), degree=1, rng=fam_rng)
    if stand_in:
        # The rdd verdict corrected the winner's p for the number of scanned
        # configurations, with fresh replicas. The stand-in is another one of
        # them, so it has to pass the same test, with the same kind of search.
        calibrate = _rdd_search(ds, eff, fam_rng)[-1]
        block = _correct_for_search(rep.configs, rep.best_index, calibrate, eff)
        scan_status, scan_reason, scan_numbers, _ = _scan_gate(
            dataclasses.replace(rep, multiplicity=block)
        )
        design.update(scan_numbers)
        if scan_status != "credible":
            return FamilyResult(
                family="dee", status="inconclusive",
                reason=(
                    "the validated discovery has no outcome column, and "
                    f"{design['treatment']} on {', '.join(design['forcing'])} cannot stand in "
                    f"for it — {scan_reason}"
                ),
                diagnostics={"caveats": caveats, **design},
            )
    res = dee_debias(
        ds, query, scan, m_prime=min(10, len(scan.discoveries)), rng=fam_rng,
        full_cov=False,  # only means and weights are reported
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
        "mean_cate_raw": _nanmean(res.cate_raw),
        "mean_cate_debiased": _nanmean(res.cate_debiased),
        "mean_cate_direct": _nanmean(res.cate_direct),
    }
    diagnostics = {
        "caveats": caveats,
        **design,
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


# ---------------------------------------------------------------------------
# survey()
# ---------------------------------------------------------------------------


def _dataset_meta(df: pd.DataFrame, source: str, declared: DeclaredInputs, intake) -> dict:
    time_col = declared.time or next(
        (c.name for c in intake.profile.columns if c.is_time_like), None
    )
    time_range = None
    if time_col is not None and time_col in df.columns:
        col = df[time_col].dropna()
        if len(col):
            time_range = [col.min(), col.max()]
    return {
        "source": source,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns_truncated": [str(c) for c in df.columns[:20]],
        "time_column": time_col,
        "time_range": time_range,
    }


def survey(
    csv_or_df: str | Path | pd.DataFrame,
    *,
    context: str | None = None,
    guidance: GuidanceBackend | None = None,
    rng: np.random.Generator | None = None,
    out_dir: str | Path,
    budget: dict | None = None,  # passed through discover() — its keys, its validation
    time: str | None = None,
    unit: str | None = None,
    cutoffs: dict[str, float | Sequence[float]] | None = None,
    instruments: list[str] | None = None,
    thresholds: dict[str, float | Sequence[float]] | None = None,
    # issue #42: |x - threshold| <= window; one number, or threshold column -> number
    bunching_window: float | dict[str, float] | None = None,
    seed: int | None = None,  # metadata only; rng governs randomness
) -> SurveyResult:
    """Run every applicable method family against one dataset; see module docstring."""
    if rng is None:
        raise ValueError("pass an explicit numpy Generator (reproducibility contract)")
    out_dir = Path(out_dir)
    if isinstance(csv_or_df, (str, Path)):
        source = str(csv_or_df)
        df = pd.read_csv(csv_or_df)
    else:
        source = "<dataframe>"
        df = csv_or_df
    declared = DeclaredInputs(
        time=time, unit=unit,
        cutoffs=dict(cutoffs or {}), instruments=list(instruments or []),
        thresholds=dict(thresholds or {}), bunching_window=bunching_window,
    )

    # ONE upfront spawn in registry order, BEFORE any other rng use: a skipped
    # family never shifts another family's stream.
    fam_rngs = dict(zip(FAMILY_ORDER, rng.spawn(7), strict=True))

    intake = study(csv_or_df, context=context, guidance=guidance, rng=rng,
                   out=out_dir / "intake", time=time)

    wrapped: GuidanceBackend | None = None
    guidance_log_path: str | None = None
    if guidance is not None:
        # Appends to the SAME jsonl study() just wrote (GuidanceLog appends).
        log = GuidanceLog(out_dir / "intake" / "guidance_log.jsonl")
        wrapped = LoggedBackend(guidance, log)
        guidance_log_path = "intake/guidance_log.jsonl"  # out_dir-relative
    plans, declared = resolve_applicability(
        intake.profile, None, declared, wrapped, context=context
    )

    families: dict[str, FamilyResult] = {}
    ran: list[str] = []
    not_run: dict[str, str] = {}
    family_artifacts: dict[str, dict] = {}  # live-object figure payloads (task 7)
    for name in FAMILY_ORDER:
        plan = plans[name]
        if not plan.run:
            status = (
                "needs_input"
                if plan.heuristic.status == "needs_input" and plan.override is None
                else "skipped"
            )
            families[name] = FamilyResult(
                family=name, status=status, reason=plan.reason,
                applicability=_plan_dict(plan),
                no_figure_reason=f"no figure: family did not run ({plan.reason})",
            )
            not_run[name] = plan.reason
            continue
        if name == "dee" and families["rdd"].status != "credible":
            # Runtime gate ON TOP of applicability (plan task 6): dee debiases
            # a VALIDATED rdd discovery; without one there is nothing to debias.
            reason = "no validated rdd discovery to debias"
            families[name] = FamilyResult(
                family=name, status="skipped", reason=reason,
                applicability=_plan_dict(plan),
                no_figure_reason=f"no figure: family did not run ({reason})",
            )
            not_run[name] = reason
            continue
        fam_dir = out_dir / "families" / name
        runner_fn = globals()[f"_run_{name}"]  # module attribute: monkeypatchable
        try:
            extra = {"rdd": family_artifacts["rdd"]} if name == "dee" else {}
            result = runner_fn(df, intake, declared, plan, budget, fam_rngs[name],
                               fam_dir, family_artifacts.setdefault(name, {}), **extra)
        except Exception as exc:  # noqa: BLE001 — DOCUMENTED isolation boundary (plan task 5):
            # a family failure must never abort the survey; BaseException
            # (KeyboardInterrupt/SystemExit) still propagates.
            result = FamilyResult(
                family=name, status="failed", reason="family raised",
                error=str(exc),
                diagnostics={"traceback": traceback.format_exc()},
            )
        result.applicability = _plan_dict(plan)
        # NaN -> None NOW (not just at save): FamilyResult equality across a
        # save/load round trip must hold, and NaN != NaN would break it.
        result.key_numbers = jsonable(result.key_numbers)
        result.diagnostics = jsonable(result.diagnostics)
        families[name] = result
        if result.status == "skipped":
            # a runner's own size gate (dee's query grid): nothing was estimated
            not_run[name] = result.reason
            continue
        ran.append(name)

    # ------------------------------------------------------------------
    # Figures (plan task 7) — presentation only, never a verdict change.
    # matplotlib importability is probed ONCE per survey.
    mpl_reason = missing_matplotlib_reason()
    for name in ran:
        fam = families[name]
        if fam.status in ("failed", "needs_input"):
            fam.figures = {}
            fam.no_figure_reason = f"no figure: family did not run ({fam.reason})"
            continue
        if mpl_reason is not None:
            fam.figures = {}
            fam.no_figure_reason = mpl_reason
            continue
        artifacts = family_artifacts.get(name)
        if not artifacts:
            # keep a runner-recorded reason (scanless rdd/did, selection-only iv)
            if fam.no_figure_reason is None:
                fam.no_figure_reason = f"no figure: nothing to draw for the {name} family"
            continue
        fam.figures, fam.no_figure_reason = render_family_figures(name, artifacts, out_dir)

    fam_root = out_dir / "families"
    for name in ran:
        fam_root.mkdir(parents=True, exist_ok=True)
        families[name].details_path = f"families/{name}.json"
        detail = jsonable(dataclasses.asdict(families[name]))
        (fam_root / f"{name}.json").write_text(json.dumps(detail, indent=1), encoding="utf-8")

    coverage = {
        "ran": ran,
        "not_run": not_run,
        "rdd": families["rdd"].diagnostics.get("searched"),
        "did": families["did"].diagnostics.get("searched"),
    }
    result = SurveyResult(
        out_dir=out_dir,
        families=families,
        coverage=coverage,
        dataset=jsonable(_dataset_meta(df, source, declared, intake)),
        natex_version=_natex_version(),
        seed=seed,
        created=datetime.now(UTC).isoformat(),
        context=context,
        guidance_log_path=guidance_log_path,
    )
    result.save()

    # Reports (plan task 8): report.md ALWAYS (pure Python); report.html only
    # with the report extra — a missing jinja2 degrades to the md report plus
    # a recorded install message, never an exception. Both renderers consume
    # the JSON-NATIVE dict, the same path a re-render from survey.json takes.
    payload = json.loads(result.to_json())
    result.report_md = render_survey_md(payload, out_dir).name  # out_dir-relative
    try:
        result.report_html = render_survey_html(payload, out_dir).name
    except ImportError as exc:  # message names natex-discovery[report]
        result.report_html = None
        coverage.setdefault("notes", []).append(str(exc))
    result.save()  # re-save with the report paths recorded
    return result
