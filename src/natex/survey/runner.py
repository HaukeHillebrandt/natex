"""One command for a table: search everything in it, then ask each of seven methods.

1. The table is read once (:func:`natex.intake.study`): what every column is, which could be
   treatments, outcomes and running variables, what was not used and why.
2. The search (:func:`natex.sweep.sweep`) tests every column along every other one. Its
   findings come first on the page, each with its figure.
3. Every method family (:mod:`natex.survey.families`) whose requirements the table meets gives
   its own verdict. A rule decides that, and an analyst with a stated reason may overrule it.
   The cutoffs, thresholds and instruments that somebody named go to the methods, and the
   cutoffs also to the search. DEE runs last: it checks the discontinuity result.
4. Figures, ``survey.json``, one file per family with every number, and the page.

One generator is split before anything runs, one stream per family and one for the search,
so that a family that does not run changes nothing for the others. A family that fails is
reported as failed and never ends the run. :mod:`natex.survey` itself computes no statistic.
"""

from __future__ import annotations

import dataclasses
import json
import traceback
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.files import read_table
from natex.data.parse import (
    decimal_comma,
    decimal_year_to_date,
    plain_columns,
    spelled_out,
    typed_frame,
)
from natex.intake.analyst import study
from natex.jsonutil import jsonable
from natex.llm import GuidanceBackend, GuidanceLog, LoggedBackend
from natex.survey.applicability import FamilyPlan, resolve_applicability
from natex.survey.families import RUNNERS
from natex.survey.families.common import FamilyResult
from natex.survey.figures import missing_matplotlib_reason, render_family_figures
from natex.survey.registry import FAMILY_ORDER, DeclaredInputs
from natex.survey.report import write_survey_report
from natex.sweep.report import sweep_page
from natex.sweep.runner import sweep

USABLE = ("credible", "design")  # verdicts of a discontinuity at which treatment does jump


@dataclass
class SurveyResult:
    out_dir: Path
    families: dict[str, FamilyResult]  # ALWAYS all seven, FAMILY_ORDER order
    coverage: dict  # {"ran", "not_run", "rdd": <discover.searched or None>, "did": <...>}
    dataset: dict  # source, size, first columns, time column, how columns were read, not used
    natex_version: str
    seed: int | None
    created: str  # UTC isoformat — the ONLY nondeterministic survey.json field
    context: str | None
    guidance_log_path: str | None
    search: dict | None = None  # findings of the sweep, as a page (natex.report.page)
    report_html: str | None = None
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
            "search": self.search,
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
            search=d.get("search"),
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


def _natex_version() -> str:
    import natex  # lazy: natex/__init__ imports this module

    return natex.__version__


def _spelled_out(df: pd.DataFrame, declared: dict | None) -> dict:
    """Declared values as the cells of their columns say: see :func:`spelled_out`."""
    df, out = plain_columns(df), dict(declared or {})
    comma = bool(out) and decimal_comma(df)
    for c in [c for c in out if c in df]:
        several = isinstance(out[c], Iterable) and not isinstance(out[c], str)
        out[c] = [spelled_out(v, df[c], comma) for v in (out[c] if several else [out[c]])]
    return out


def _dataset_meta(raw: pd.DataFrame, df: pd.DataFrame, source: str, declared: DeclaredInputs,
                  intake) -> dict:
    """What there was to work with. ``df`` is the typed ``raw``, with a column per category."""
    time_col = declared.time or next(
        (c.name for c in intake.profile.columns if c.is_time_like), None
    )
    time_range = None
    if time_col is not None and time_col in df.columns:
        col = df[time_col].dropna()
        if len(col):
            time_range = [col.min(), col.max()]
            if intake.read_as.get(time_col) == "date":
                time_range = [decimal_year_to_date(x).date().isoformat() for x in time_range]
    return {
        "source": source,
        "n_rows": int(len(raw)),
        "n_cols": int(raw.shape[1]),
        "columns_truncated": [str(c) for c in raw.columns[:20]],
        "time_column": time_col,
        "time_range": time_range,
        "read_as": dict(intake.read_as),
        "not_searched_along": dict(intake.profile.not_scanned),
        "preparation": [*raw.attrs.get("notes", []), *intake.prep_log],
        "advice_not_used": list(intake.guidance_errors),
    }


def _search(df: pd.DataFrame, declared: DeclaredInputs, out_dir: Path, notes: list[str],
            **options) -> dict | None:
    """The exhaustive search; the cutoffs and thresholds somebody named are tested as such."""
    named = [(column, value, None) for where in (declared.cutoffs, declared.thresholds)
             for column, values in where.items() for value in values]
    for at in (named, []) if named else ([],):
        try:
            found = sweep(df, at=list(dict.fromkeys(at)), targets=declared.outcomes or None,
                          **options)
        except ValueError as exc:  # e.g. a cutoff outside the data: the methods say so too
            notes.append(f"the search ignored what was named in advance: {exc}")
            continue
        return sweep_page([found], out_dir, workers=options["workers"])
    return None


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
    bunching_window: float | None = None,  # issue #42: |x - threshold| <= window
    treatment: str | None = None,  # default: every 0/1 column in turn
    outcomes: Sequence[str] | None = None,  # default: every candidate outcome
    search: bool = True,  # False runs only the seven methods
    replicas: int = 499,  # of the search, see natex.sweep
    workers: int = 1,  # processes of the search; the result does not depend on it
    seed: int | None = None,  # metadata only; rng governs randomness
) -> SurveyResult:
    """Run every applicable method family against one dataset; see module docstring."""
    if rng is None:
        raise ValueError("pass an explicit numpy Generator (reproducibility contract)")
    out_dir = Path(out_dir)
    if isinstance(csv_or_df, (str, Path)):
        source = str(csv_or_df)
        df = read_table(csv_or_df)
    else:
        source = "<dataframe>"
        df = csv_or_df
    raw, (df, _) = df, typed_frame(df)
    unknown = [c for c in (time, unit, treatment, *(outcomes or ())) if c and c not in df.columns]
    if unknown:
        raise ValueError(f"declared columns not in the table: {unknown}")
    declared = DeclaredInputs(
        time=time, unit=unit, treatment=treatment, outcomes=tuple(outcomes or ()),
        cutoffs=_spelled_out(raw, cutoffs), instruments=list(instruments or []),
        thresholds=_spelled_out(raw, thresholds), bunching_window=bunching_window,
    )

    # ONE upfront spawn in registry order, BEFORE any other rng use: a skipped
    # family never shifts another family's stream. The last stream is the search's.
    *streams, search_rng = rng.spawn(len(FAMILY_ORDER) + 1)
    fam_rngs = dict(zip(FAMILY_ORDER, streams, strict=True))

    intake = study(csv_or_df, context=context, guidance=guidance, rng=rng,
                   out=out_dir / "intake")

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

    notes: list[str] = []
    ignored = [c for c, role in intake.prep_plan.column_roles.items() if role == "ignore"]
    page = _search(
        raw, declared, out_dir, notes, rng=search_rng, ignore=ignored, replicas=replicas,
        workers=workers, name=Path(source).name if source != "<dataframe>" else "table",
        about=(context or "").strip(),
    ) if search else None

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
        if name == "dee" and families["rdd"].status not in USABLE:
            reason = "no usable discontinuity with which the plain comparison could be checked"
            families[name] = FamilyResult(
                family=name, status="skipped", reason=reason,
                applicability=_plan_dict(plan),
                no_figure_reason=f"no figure: family did not run ({reason})",
            )
            not_run[name] = reason
            continue
        if name == "dee":  # it checks what was found, not a configuration of its own
            family_artifacts["dee"] = {"rdd": family_artifacts["rdd"].pop("dee", {})}
        fam_dir = out_dir / "families" / name
        try:
            result = RUNNERS[name](df, intake, declared, plan, budget, fam_rngs[name],
                               fam_dir, family_artifacts.setdefault(name, {}))
        except Exception as exc:  # noqa: BLE001 — DOCUMENTED isolation boundary (plan task 5):
            # a family failure must never abort the survey; BaseException
            # (KeyboardInterrupt/SystemExit) still propagates.
            result = FamilyResult(
                family=name, status="failed",
                reason=f"stopped with an error: {str(exc) or type(exc).__name__}",
                error=str(exc) or type(exc).__name__,
                diagnostics={"traceback": traceback.format_exc()},
            )
        result.applicability = _plan_dict(plan)
        # NaN -> None NOW (not just at save): FamilyResult equality across a
        # save/load round trip must hold, and NaN != NaN would break it.
        result.key_numbers = jsonable(result.key_numbers)
        result.diagnostics = jsonable(result.diagnostics)
        families[name] = result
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
        "notes": notes,
    }
    result = SurveyResult(
        out_dir=out_dir,
        families=families,
        coverage=coverage,
        dataset=jsonable(_dataset_meta(raw, df, source, declared, intake)),
        natex_version=_natex_version(),
        seed=seed,
        created=datetime.now(UTC).isoformat(),
        context=context,
        guidance_log_path=guidance_log_path,
        search=page,
        report_html="report.html",
        report_md="report.md",
    )
    result.save()
    # written from the saved form, so that the page can be made again from survey.json
    write_survey_report(json.loads(result.to_json()), out_dir)
    return result
