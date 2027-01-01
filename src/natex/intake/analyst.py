"""Stage-0 analyst pipeline: ``natex.study()`` + ``IntakeReport`` (spec 6a).

``study()`` profiles the raw data, asks a guidance backend to understand it,
propose a declarative :class:`~natex.intake.prep.PrepPlan` (validated against
the REAL dataframe and executed ONLY by natex code — the LLM never emits
code), and rank design candidates into a
:class:`~natex.intake.plans.SearchPlan`. Everything degrades gracefully: any
backend/parse failure falls back to :class:`~natex.llm.NullBackend`
heuristics, recorded by name in ``guidance_errors`` (or re-raised under
``strict=True``). Guidance is advisory only — it orders the search, it never
touches a statistic.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from natex.data.files import read_table
from natex.data.levels import same_category
from natex.data.parse import typed_frame
from natex.data.spec import Dataset, DatasetSpec, group_columns
from natex.intake.plans import DesignCandidate, SearchPlan, Understanding, own_settings
from natex.intake.prep import PrepPlan
from natex.intake.profiler import (
    IntakeProfile,
    describe,
    nothing_to_search,
    running_variables,
)
from natex.jsonutil import jsonable
from natex.llm import (
    GuidanceBackend,
    GuidanceLog,
    GuidanceRequest,
    LoggedBackend,
    NullBackend,
)

# Exceptions that trigger the uniform fallback-to-NullBackend policy (never a
# bare except): backend transport/timeout failures, JSON/schema violations,
# and PrepPlan rejections against the real dataframe.
_FALLBACK_EXCEPTIONS = (ValidationError, ValueError, TimeoutError, RuntimeError)


@dataclass
class IntakeReport:
    """Serializable record of one ``study()`` run (RAW profile, pre-prep)."""

    profile: IntakeProfile
    understanding: Understanding
    prep_plan: PrepPlan
    search_plan: SearchPlan
    guidance_log_path: str | None
    context: str | None
    source: str  # csv path AS INVOKED (display), or "<dataframe>"
    guidance_errors: list[str]  # fallbacks, dropped candidates, snooping warnings
    prep_log: list[str]  # PrepPlan.apply log of the study() run
    # Resolved absolute csv path recorded at study() time (issue #33): a saved
    # report must replay from its recorded source regardless of the process's
    # LATER working directory, so ``prepare()`` prefers this over ``source``.
    # None for dataframe input and for reports saved by older natex versions.
    source_resolved: str | None = None
    # What was not a plain number in the file: column -> "date" (now decimal years),
    # "number" ("$1,200") or "yes/no" (now 1/0). See ``natex.data.parse``.
    read_as: dict[str, str] = field(default_factory=dict)
    _df: pd.DataFrame | None = field(default=None, repr=False, compare=False)  # not serialized

    def to_json(self) -> str:
        payload = {
            "profile": dataclasses.asdict(self.profile),
            "understanding": self.understanding.model_dump(),
            "prep_plan": self.prep_plan.model_dump(),
            "search_plan": self.search_plan.model_dump(),
            "guidance_log_path": self.guidance_log_path,
            "context": self.context,
            "source": self.source,
            "source_resolved": self.source_resolved,
            "guidance_errors": list(self.guidance_errors),
            "prep_log": list(self.prep_log),
            "read_as": dict(self.read_as),
        }
        return json.dumps(jsonable(payload), indent=1)

    def save(self, out: str | Path) -> Path:
        """Write ``out/intake_report.json`` (full report) and ``out/prep_plan.json``
        (the plan alone, editable by the user — an edited copy feeds back via
        ``natex discover --plan ... --prep-plan``); return the report path."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        report_path = out / "intake_report.json"
        report_path.write_text(self.to_json(), encoding="utf-8")
        plan_json = json.dumps(jsonable(self.prep_plan.model_dump()), indent=1)
        (out / "prep_plan.json").write_text(plan_json, encoding="utf-8")
        return report_path

    @classmethod
    def load(cls, path: str | Path) -> IntakeReport:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            profile = IntakeProfile.from_dict(d["profile"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"{path} was written by another version of natex ({exc}): run natex study again"
            ) from exc
        return cls(
            profile=profile,
            understanding=Understanding.model_validate(d["understanding"]),
            prep_plan=PrepPlan.model_validate(d["prep_plan"]),
            search_plan=SearchPlan.model_validate(d["search_plan"]),
            guidance_log_path=d.get("guidance_log_path"),
            context=d.get("context"),
            source=d["source"],
            source_resolved=d.get("source_resolved"),
            guidance_errors=list(d.get("guidance_errors", [])),
            prep_log=list(d.get("prep_log", [])),
            read_as=dict(d.get("read_as", {})),
        )

    def role(self, column: str) -> str | None:
        """The role that the preparation plan gives a column. A column made from a
        category ("country = fr") shares the role of the category."""
        roles = self.prep_plan.column_roles
        source = next((c.made_from for c in self.profile.columns if c.name == column), None)
        return roles.get(column, roles.get(source))

    def known_outcomes(self) -> set[str]:
        """Columns an analyst DECLARED as outcomes (prep-plan roles). Only these
        are reserved from the scan's forcing space; a search-plan candidate's
        outcome is a guess and stays scannable (``discover(known_outcomes=)``).
        One value of a category brings the whole category."""
        columns = {*self.prep_plan.column_roles, *(c.name for c in self.profile.columns)}
        return same_category({c for c in columns if self.role(c) == "outcome"}, columns)

    def outcome_candidates(self, df: pd.DataFrame) -> list[str]:
        """See :func:`outcome_candidates`; the frame is the prepared one."""
        return outcome_candidates(
            self.profile, self.understanding, df, roles=self.prep_plan.column_roles)

    def prepare(self, df: pd.DataFrame | None = None, candidate: int = 0) -> Dataset:
        """Re-apply the prep plan and build a :class:`Dataset` for one candidate.

        Frame resolution: ``df`` arg, else the study() frame, else re-read
        ``source_resolved`` (the absolute path recorded at study() time —
        issue #33: a relative ``source`` resolved against a LATER cwd made
        saved reports location-dependent), else ``source`` if it is an
        existing csv path (reports saved by older natex versions). Spec
        mirrors
        ``Dataset.from_csv`` defaults: covariates = all prepared columns minus
        {treatment, outcome}, minus EVERY known outcome — each ranked
        candidate's and each prep-plan ``outcome``-roled column (issue #7: a
        foreign outcome in the covariates feeds the treatment background model
        and its NaNs listwise-delete scan rows) — and minus columns the prep
        plan roles as ``ignore``/``time``/``unit`` (unless the candidate
        itself uses them) — role-ignored columns must not leak into the scan's
        covariate set, the placebo battery, or listwise deletion (dogfood
        finding). A column the candidate itself uses as
        treatment/forcing/time/unit keeps that role even when it is an outcome
        elsewhere; the collision is recorded in ``guidance_errors`` (advisory
        only). The candidate's own outcome stays in the frame for estimation.
        """
        frame = df if df is not None else self._df
        if frame is None:
            for recorded in (self.source_resolved, self.source):
                if recorded and recorded != "<dataframe>" and Path(recorded).exists():
                    frame = read_table(recorded)
                    break
        if frame is None:
            raise ValueError("no dataframe available; pass df=")
        df2, _ = self.prep_plan.apply(typed_frame(frame)[0])
        ranked = self.search_plan.ranked()
        if not ranked:
            raise ValueError(nothing_to_search(self.profile) or "the search plan is empty")
        if not 0 <= candidate < len(ranked):
            raise ValueError(
                f"candidate index {candidate} out of range for {len(ranked)} ranked candidates"
            )
        c = ranked[candidate]
        used = {c.treatment, c.outcome, c.unit, c.time, *c.forcing}
        # Issue #7: reserve EVERY known outcome, not just this candidate's —
        # unless the candidate itself uses the column in a non-outcome role
        # (its own role wins; the collision is recorded, advisory only).
        own_roles = {col for col in (c.treatment, c.unit, c.time, *c.forcing) if col is not None}
        known_outcomes = {cand.outcome for cand in ranked if cand.outcome is not None}
        known_outcomes |= self.known_outcomes()
        for col in sorted(known_outcomes & own_roles):
            msg = (
                f"prepare: candidate {candidate} uses column '{col}' as "
                "treatment/forcing/time/unit although it is an outcome elsewhere "
                "-- kept in the candidate's role (role collision)"
            )
            if msg not in self.guidance_errors:
                self.guidance_errors.append(msg)
        reserved = {c.treatment, c.outcome} | (
            same_category(known_outcomes, set(df2.columns)) - own_roles)
        covariates = [
            col for col in df2.columns
            if col not in reserved
            and not (self.role(col) in ("ignore", "time", "unit") and col not in used)
        ]
        if c.design == "rdd":
            spec = DatasetSpec(
                treatment=c.treatment, outcome=c.outcome,
                forcing=list(c.forcing), covariates=covariates,
            )
        else:  # did
            covariates = group_columns(df2, covariates, c.time, c.unit)
            spec = DatasetSpec(
                treatment=c.treatment, outcome=c.outcome, forcing=[],
                covariates=covariates, time=c.time, unit=c.unit,
            )
        # Dataset's constructor enforces numeric forcing/time etc. — errors
        # propagate: they are real spec bugs, never silently absorbed.
        return Dataset(df2, spec)


def outcome_candidates(
    profile: IntakeProfile,
    understanding: Understanding,
    df: pd.DataFrame,
    extra_banned: Iterable[str | None] = (),
    roles: Mapping[str, str] | None = None,
) -> list[str]:
    """Every outcome to test in a prepared frame.

    The columns that the preparation plan (``roles``) declares as outcomes come first and
    are never doubted. Then the numeric guesses that survive the issue-#52 role bans, in
    guess order: never a time-like column, a profiled or proposed panel unit/time column,
    a column that numbers the rows, or anything in ``extra_banned``. These are the outcomes a
    discovered boundary is estimated against; the scan itself never reads the declared ones.
    """
    declared = [c for col, role in (roles or {}).items() if role == "outcome"
                for c in profile.stands_for(col)]
    numeric = {c.name for c in profile.columns if c.is_numeric}
    banned = {c.name for c in profile.columns if c.is_time_like}
    banned |= {c for c in extra_banned if c is not None}
    for unit_col, time_col in profile.panel_candidates:
        banned |= {unit_col, time_col}
    for structure in understanding.did_structures:
        banned |= {structure.unit, structure.time}
    banned |= {c.name for c in profile.columns if c.counts_rows}
    guessed = [c for g in understanding.outcomes for c in profile.stands_for(g.column)
               if c not in banned and c in numeric]
    return [c for c in dict.fromkeys([*declared, *guessed]) if c in df.columns]


def _candidate_columns(c: DesignCandidate) -> list[str]:
    cols = [c.treatment, *c.forcing]
    cols += [x for x in (c.outcome, c.unit, c.time) if x is not None]
    return cols


def study(
    csv_or_df: str | Path | pd.DataFrame,
    context: str | None = None,
    guidance: GuidanceBackend | None = None,
    rng: np.random.Generator | None = None,
    out: str | Path | None = None,
    strict: bool = False,
) -> IntakeReport:
    """Stage-0 analyst pass: profile -> understand -> prepare -> search_plan.

    The task order is FIXED — ``understand``, ``prepare``, ``search_plan`` —
    which is the MockBackend contract (canned responses are consumed in that
    order). Backend/parse failures fall back to NullBackend heuristics and are
    recorded in ``guidance_errors`` (``strict=True`` re-raises as ValueError
    naming the step). When ``out`` is given, every request+response (including
    fallbacks) is appended to ``out/guidance_log.jsonl`` and the report is
    saved to ``out``. The PrepPlan subsample seed is drawn from ``rng`` and
    stored IN the plan, so the serialized plan replays bitwise.
    """
    if rng is None:
        raise ValueError("pass an explicit numpy Generator (reproducibility contract)")
    if isinstance(csv_or_df, (str, Path)):
        source = str(csv_or_df)  # original spelling, for display
        # Absolute replay path (issue #33): resolved NOW, against the study()
        # invocation's cwd, so a saved report replays after any later chdir.
        source_resolved = str(Path(csv_or_df).resolve())
        df = read_table(csv_or_df)
    else:
        source = "<dataframe>"
        source_resolved = None
        df = csv_or_df
    df, read_as = typed_frame(df)

    backend: GuidanceBackend = guidance if guidance is not None else NullBackend()
    fallback: GuidanceBackend = NullBackend()
    alone = backend.name == fallback.name  # nobody to ask: the rules below decide
    guidance_log_path: str | None = None
    if out is not None:
        log = GuidanceLog(Path(out) / "guidance_log.jsonl")
        backend = LoggedBackend(backend, log)
        fallback = LoggedBackend(fallback, log)
        guidance_log_path = str(log.path)

    errors: list[str] = []
    if alone and (context or "").strip():
        errors.append(
            "the context was not used: only a language model can read it (--backend). Without one, "
            "tell natex survey what you know with --treatment, --outcome, --time, --unit, "
            "--cutoff COL=VALUE, --threshold COL=VALUE and --instrument"
        )

    def ask(request: GuidanceRequest, validate: Callable):
        """Uniform fallback policy: the failed attempt stays in the log (it was
        appended when the backend answered); the Null fallback is logged too."""
        try:
            return validate(backend.complete(request).content)
        except _FALLBACK_EXCEPTIONS as exc:
            if strict:
                raise ValueError(f"{request.task}: {exc}") from exc
            errors.append(f"{request.task}: {exc} -- fell back to NullBackend heuristics")
            return validate(fallback.complete(request).content)

    prof = describe(df)
    prof_dict = json.loads(prof.to_json())

    understanding: Understanding = ask(
        GuidanceRequest(
            task="understand",
            payload={"profile": prof_dict, "context": context},
            schema_hint=Understanding.model_json_schema(),
        ),
        Understanding.model_validate,
    )

    # One draw per run, whether or not the plan subsamples: rng usage is
    # identical on every path, so identical seed => identical report.
    subsample_seed = int(rng.integers(2**31 - 1))

    def validate_prep(content: dict) -> tuple[PrepPlan, pd.DataFrame, list[str]]:
        plan = PrepPlan.model_validate(content)
        plan.read_values(df, read_as)
        if plan.subsample is not None:
            plan.subsample.seed = subsample_seed  # plan-carried seed: bitwise replay
        prepared, log = plan.apply(df)  # spec 6a: validated against the ACTUAL dataframe
        if len(df) and not len(prepared):
            raise ValueError("no row passes the filters")
        return plan, prepared, log

    prep_plan, df2, prep_log = ask(
        GuidanceRequest(
            task="prepare",
            payload={
                "profile": prof_dict,
                "understanding": understanding.model_dump(),
                "seed": subsample_seed,
                "context": context,
            },
            schema_hint=PrepPlan.model_json_schema(),
        ),
        validate_prep,
    )
    for col in prep_plan.drop_cols:
        prof.not_scanned.setdefault(col, "dropped by the preparation plan")
    prof2 = describe(df2)

    search_request = GuidanceRequest(
        task="search_plan",
        payload={
            "profile": json.loads(prof2.to_json()),
            "understanding": understanding.model_dump(),
            "context": context,
        },
        schema_hint=SearchPlan.model_json_schema(),
    )
    search_plan: SearchPlan = ask(search_request, SearchPlan.model_validate)

    known = set(df2.columns)
    numbers = {c.name for c in prof2.columns if c.is_numeric}

    def keep_known(plan: SearchPlan, origin: str = "") -> SearchPlan:
        """Drop candidates that the PREPARED frame cannot serve. A category named as treatment
        or outcome stands for the yes/no columns made from it, one candidate each, and a
        period in words for the column that tells before from after."""
        surviving: list[DesignCandidate] = []
        for i, c in enumerate(plan.candidates):
            treatments = prof2.stands_for(c.treatment)
            outcomes = [None] if c.outcome is None else prof2.stands_for(c.outcome)
            time = None if c.time is None else prof2.clock(c.time)
            unknown = sorted({col for col in _candidate_columns(c) if col not in known})
            text = sorted({*treatments, *outcomes, *c.forcing} - {None} - numbers)
            fault = (
                f"unknown columns {unknown}" if unknown
                else f"{', '.join(text)}: text without values to compare" if text
                else f"it is not clear which value of {c.time} comes first"
                if time is None and c.time is not None else "")
            if fault:
                errors.append(f"search_plan{origin}: dropped candidate {i} ({c.design}, "
                              f"treatment='{c.treatment}'): {fault}")
                continue
            surviving += [c.model_copy(update={"treatment": t, "outcome": y, "time": time})
                          for t in treatments for y in outcomes]
        return SearchPlan(candidates=surviving, budget=plan.budget)

    search_plan = keep_known(search_plan)
    if not search_plan.candidates and not alone:
        errors.append(
            "search_plan: no candidates survived column validation "
            "-- fell back to NullBackend heuristics"
        )
        # The fallback plan is column-validated too, so that no unknown column
        # gets back into the final plan.
        search_plan = keep_known(
            SearchPlan.model_validate(fallback.complete(search_request).content),
            " (fallback)",
        )
    # No column of the table is called "tier = gold", so an analyst may not think of it, and
    # natex.discover searches columns only. What nobody named comes last.
    roles = {c.name: prep_plan.column_roles.get(c.name, prep_plan.column_roles.get(c.made_from))
             for c in prof2.columns}
    along = [c for c in running_variables(prof2) if roles[c] in (None, "forcing", "covariate")]
    wanted = "treatment" if "treatment" in roles.values() else None
    last = max((c.priority for c in search_plan.candidates), default=-1)
    search_plan.candidates += [
        DesignCandidate(design="rdd", treatment=level, forcing=along, priority=last + i,
                        rationale=f"does '{level}' jump along {' or '.join(along)}?")
        for i, level in enumerate(prof2.level_candidates, start=1)
        if along and roles[level] == wanted]
    if not search_plan.candidates and (nothing := nothing_to_search(prof2)):
        errors.append(nothing)

    settings = own_settings(len(df2))
    wanted = sorted(k for k, v in search_plan.budget.items() if settings.get(k) != v)
    if wanted:
        errors.append(
            f"search_plan: the suggested settings ({', '.join(wanted)}) were not used: guidance "
            "decides what is looked at first, never how it is tested"
        )
    search_plan.budget = settings

    # Snooping guard (audit 1 lineage): prep steps that touch a surviving
    # candidate's outcome column are flagged — warning only, never a failure.
    outcome_cols = {c.outcome for c in search_plan.candidates if c.outcome is not None}
    for f in prep_plan.filters:
        if f.col in outcome_cols:
            errors.append(
                f"prep filter touches candidate outcome '{f.col}' -- possible outcome snooping"
            )
    for col in prep_plan.drop_cols:
        if col in outcome_cols:
            errors.append(
                f"prep drop touches candidate outcome '{col}' -- possible outcome snooping"
            )

    report = IntakeReport(
        profile=prof,
        understanding=understanding,
        prep_plan=prep_plan,
        search_plan=search_plan,
        guidance_log_path=guidance_log_path,
        context=context,
        source=source,
        source_resolved=source_resolved,
        guidance_errors=errors,
        prep_log=prep_log,
        read_as=read_as,
        _df=df,
    )
    if out is not None:
        report.save(out)
    return report
