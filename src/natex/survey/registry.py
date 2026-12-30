"""Method-family registry for the one-command survey.

Seven families in a FIXED order everywhere: rdd, did, kink, iv, sc, bunching, dee.
Each family carries a plain-language description (reused verbatim in the report), an
honest-inference caveat line, and REQUIREMENTS expressed as declarative predicates over
the intake profile / :class:`~natex.data.spec.DatasetSpec` / declared inputs ONLY —
never over dataset content. No predicate in this module accepts a DataFrame.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Callable

from natex.data.parse import name_words, read_value
from natex.data.spec import DatasetSpec
from natex.intake.profiler import ColumnProfile, IntakeProfile


def _declared_value_tuples(
    mapping: dict[str, object], name: str
) -> dict[str, tuple[float, ...]]:
    """Normalize ``col -> value | values`` into ``col -> (float, ...)``.

    A value is a number or a date (``"2022-11-30"``, on the decimal-year scale
    of the tables). Scalars become a one-tuple (the pre-#48 shape stays
    constructible); sequences keep declaration order with exact duplicates
    removed. An empty value sequence is rejected rather than silently
    declaring nothing.
    """
    out: dict[str, tuple[float, ...]] = {}
    for col, raw in (mapping or {}).items():
        several = isinstance(raw, Iterable) and not isinstance(raw, str)
        values = [read_value(v) for v in (raw if several else [raw])]
        if not values:
            raise ValueError(f"{name}[{col!r}] declares no values")
        out[col] = tuple(dict.fromkeys(values))
    return out


@dataclass(frozen=True)
class DeclaredInputs:
    """User/analyst-declared survey inputs; the ONLY non-profile evidence predicates may read."""

    time: str | None = None
    unit: str | None = None
    cutoffs: dict[str, tuple[float, ...]] = field(
        default_factory=dict
    )  # col -> declared cutoff values (usually one; issue #48 allows several)
    instruments: list[str] = field(default_factory=list)
    thresholds: dict[str, tuple[float, ...]] = field(
        default_factory=dict
    )  # col -> declared threshold values
    treated_unit: str | None = None  # sc hint (guidance/config only)
    t0: float | None = None  # sc hint
    bunching_window: float | None = None  # bunching: restrict fits to |x - threshold| <= window
    treatment: str | None = None  # the policy or treatment column, instead of a guess
    outcomes: tuple[str, ...] = ()  # the outcomes to test, instead of every candidate

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "cutoffs", _declared_value_tuples(self.cutoffs, "cutoffs")
        )
        object.__setattr__(
            self, "thresholds", _declared_value_tuples(self.thresholds, "thresholds")
        )
        object.__setattr__(self, "outcomes", tuple(self.outcomes))
        if self.t0 is not None:
            object.__setattr__(self, "t0", read_value(self.t0))


@dataclass(frozen=True)
class Requirement:
    key: str  # e.g. "needs_numeric_forcing"
    description: str  # human sentence, used verbatim in reasons
    user_suppliable: bool  # unmet+True -> needs_input; unmet+False -> inapplicable
    check: Callable[[IntakeProfile, DatasetSpec | None, DeclaredInputs], bool]


@dataclass(frozen=True)
class MethodFamily:
    name: str  # "rdd"|"did"|"kink"|"iv"|"sc"|"bunching"|"dee"
    title: str  # e.g. "Regression discontinuity (LoRD3 scan)"
    description: str  # ONE plain-language paragraph, reused verbatim in the report
    caveat: str  # honest-inference caveat line (phrasing pulled from the method cards)
    requirements: tuple[Requirement, ...]


# ---------------------------------------------------------------------------
# Named predicates. Every predicate reads ONLY IntakeProfile / DatasetSpec /
# DeclaredInputs attributes; the recording-stub test pins the exact profile
# attribute set they may touch.
# ---------------------------------------------------------------------------


def _has_treatment(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(p.treatment_candidates) or s is not None


def _has_numeric_forcing(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(p.forcing_candidates) or bool(s is not None and s.forcing)


_TWO_PERIODS = {"post", "after", "later", "followup", "endline", "wave", "period", "round"}


def tells_time(c: ColumnProfile) -> bool:
    """Dates and calendar counters, and yes/no columns such as "post" (but not "T")."""
    if c.is_binary:
        return bool(name_words(c.name) & _TWO_PERIODS)
    return c.is_time_like


def _has_time(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return d.time is not None or bool(s is not None and s.time) or any(map(tells_time, p.columns))


def _has_outcome(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    if any(c.is_numeric and not c.is_binary and not c.is_time_like for c in p.columns):
        return True
    return bool(s is not None and s.outcome is not None)


def _has_declared_cutoff(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(d.cutoffs)


def _has_declared_instruments(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(d.instruments)


def _has_declared_threshold(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(d.thresholds)


def _min_rows(n: int) -> Callable[[IntakeProfile, DatasetSpec | None, DeclaredInputs], bool]:
    def check(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
        return bool(p.n_rows >= n)

    return check


def _gp_extra_installed(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    # Environment predicate, still content-blind: checks installed packages only.
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("gpytorch") is not None
    )


# ---------------------------------------------------------------------------
# Requirement builders.
# ---------------------------------------------------------------------------


def _req_min_rows(n: int) -> Requirement:
    return Requirement(
        key="min_rows",
        description=f"at least {n} rows (conservative floor for this family)",
        user_suppliable=False,
        check=_min_rows(n),
    )


_REQ_BINARY_TREATMENT = Requirement(
    key="needs_binary_treatment",
    description="a binary treatment column (profiled treatment candidate or declared spec)",
    user_suppliable=False,
    check=_has_treatment,
)

_REQ_ANY_TREATMENT = Requirement(
    key="needs_binary_or_continuous_treatment",
    description="a treatment column (profiled treatment candidate or declared spec)",
    user_suppliable=False,
    check=_has_treatment,
)

_REQ_NUMERIC_FORCING = Requirement(
    key="needs_numeric_forcing",
    description="a numeric forcing (running) variable",
    user_suppliable=False,
    check=_has_numeric_forcing,
)

# Not user_suppliable: --time names a column that exists (and then the requirement is
# met); a table without any cannot be fixed by declaring one. Who is followed over time
# is no requirement: people interviewed once still belong to states followed for years.
_REQ_TIME = Requirement(
    key="needs_time",
    description="a time column (dates, years, waves, or before/after)",
    user_suppliable=False,
    check=_has_time,
)

_REQ_OUTCOME = Requirement(
    key="needs_outcome",
    description="a continuous numeric outcome column",
    user_suppliable=False,
    check=_has_outcome,
)

_REQ_DECLARED_CUTOFF = Requirement(
    key="needs_declared_cutoff",
    description="no pre-declared cutoff (kink is candidate evaluation, not discovery)",
    user_suppliable=True,
    check=_has_declared_cutoff,
)

_REQ_DECLARED_INSTRUMENTS = Requirement(
    key="needs_candidate_instruments",
    description="declared candidate instrument columns (--instrument COL, repeatable)",
    user_suppliable=True,
    check=_has_declared_instruments,
)

_REQ_DECLARED_THRESHOLD = Requirement(
    key="needs_declared_threshold",
    description="a declared bunching threshold (--threshold COL=VALUE)",
    user_suppliable=True,
    check=_has_declared_threshold,
)

_REQ_GP_EXTRA = Requirement(
    key="needs_gp_extra",
    description='the gp extra is not installed (pip install "natex-discovery[gp]")',
    user_suppliable=False,
    check=_gp_extra_installed,
)


FAMILY_ORDER: tuple[str, ...] = ("rdd", "did", "kink", "iv", "sc", "bunching", "dee")

_FAMILY_LIST: tuple[MethodFamily, ...] = (
    MethodFamily(
        name="rdd",
        title="Regression discontinuity (LoRD3 scan)",
        description=(
            "Regression discontinuity designs arise when a rule assigns treatment to units on "
            "one side of a cutoff in a numeric running variable, so units just above and just "
            "below the cutoff are comparable except for treatment. In a survey run natex applies "
            "the LoRD3 scan to search local neighborhoods for discontinuity structure, validates "
            "the strongest candidates with placebo and density checks, and estimates the local "
            "treatment effect at the boundary. A credible verdict means the scan found a "
            "discontinuity that survives the validation battery, supporting a local causal "
            "comparison at the cutoff."
        ),
        caveat=(
            "Scan p-values are fitted-null Monte Carlo p-values, not exact; the density "
            "diagnostic is valid only on the frozen scan geometry, so oblique projections can "
            "still hide manipulation."
        ),
        requirements=(_req_min_rows(100), _REQ_BINARY_TREATMENT, _REQ_NUMERIC_FORCING),
    ),
    MethodFamily(
        name="did",
        title="Difference-in-differences",
        description=(
            "Difference-in-differences compares how an outcome changes over time in units that "
            "take up a policy with how it changes in units that do not, so stable differences "
            "between units and shocks common to all cancel. In a survey run natex reads every "
            "policy recorded in the table (who took it up, and when), finds groups whose take-up "
            "changed with the SuDDDS scan, and tests each of them against every outcome; the "
            "p-value re-assigns the policy among the units and is corrected for all pairs tried. "
            "Without any policy column it searches for a group whose outcome left the path of the "
            "others. A credible verdict means some units changed, others are there to compare "
            "with, an outcome clearly moved, and the two were not already drifting apart before."
        ),
        caveat=(
            "The comparison is causal only if the units with the policy would otherwise have moved "
            "in parallel with the others. Similar paths before make that plausible, but nothing "
            "in the data can prove it, and other changes in the same units at the same time would "
            "look the same."
        ),
        requirements=(_req_min_rows(20), _REQ_TIME),
    ),
    MethodFamily(
        name="kink",
        title="Regression kink (declared cutoffs)",
        description=(
            "A regression kink design uses a policy rule whose slope, not its level, changes at "
            "a known threshold of a running variable, so the outcome should change slope at the "
            "same point if the policy matters. In a survey run natex fits local polynomials on "
            "each side of every user-declared cutoff and reports the slope change "
            "(right-minus-left), scaled by the policy kink when one is given. A credible verdict "
            "means a clear, robust slope change at a pre-declared cutoff."
        ),
        caveat=(
            "Conventional local-polynomial Wald inference may retain smoothing bias; a kink in a "
            "calendar-time running variable is a before/after slope contrast and needs the "
            "calendar-time caveats, not a density test."
        ),
        requirements=(_req_min_rows(60), _REQ_NUMERIC_FORCING, _REQ_DECLARED_CUTOFF),
    ),
    MethodFamily(
        name="iv",
        title="Instrumental variables (honest Lasso selection)",
        description=(
            "Instrumental variables recover a causal effect when treatment is confounded, by "
            "using variables that move the treatment but affect the outcome only through it. In "
            "a survey run natex screens the declared candidate instruments with a Lasso-based "
            "first-stage search on a discovery half of the rows and estimates two-stage least "
            "squares on the held-out estimation half. A credible verdict means instruments were "
            "selected, the first stage stays strong on the estimation half, and the resulting "
            "estimate is stable."
        ),
        caveat=(
            "Instrument exclusion is untestable from data — the honest discovery/estimation "
            "split is the guarantee; a weak first stage on either half invalidates the Wald "
            "interval."
        ),
        requirements=(_req_min_rows(80), _REQ_ANY_TREATMENT, _REQ_DECLARED_INSTRUMENTS),
    ),
    MethodFamily(
        name="sc",
        title="Synthetic control",
        description=(
            "Synthetic control rebuilds each treated unit as a weighted mix of untreated units "
            "whose outcome moved like its own before the policy, then reads the effect as the gap "
            "that opens afterwards. In a survey run natex does this for every unit that takes up a "
            "policy recorded in the table, averages the gaps by time since the policy started, and "
            "repeats the whole exercise pretending that other units had been treated. A credible "
            "verdict means the mix followed the treated units well before, and the gap afterwards "
            "is larger than almost all gaps of the pretended treatments."
        ),
        caveat=(
            "The smallest p-value is one over the number of possible assignments: with a single "
            "treated unit it is one over the number of units, so fewer than ten units can never "
            "be convincing. A mix that fits before need not fit afterwards."
        ),
        requirements=(_req_min_rows(40), _REQ_TIME, _REQ_OUTCOME),
    ),
    MethodFamily(
        name="bunching",
        title="Bunching at declared thresholds",
        description=(
            "Bunching designs look for excess mass in the distribution of a variable at a "
            "declared policy threshold — people or firms piling up just at a notch or kink in "
            "their incentives. In a survey run natex tests for a density break at each "
            "user-declared threshold with a binned Poisson model of counts near the threshold; "
            "it never searches for thresholds on its own. A credible verdict means the observed "
            "pile-up at a declared threshold is unlikely under a smooth density."
        ),
        caveat=(
            "Tests run at declared thresholds only — not searched, so no selection correction "
            "is needed; the density model is a binned-Poisson approximation."
        ),
        requirements=(_req_min_rows(60), _REQ_DECLARED_THRESHOLD),
    ),
    MethodFamily(
        name="dee",
        title="Discovered-experiment ensemble debiasing (DEE)",
        description=(
            "Discovered-experiment ensembles debias observational effect estimates by finding "
            "many small pockets of the data where treatment is as-good-as-random, estimating the "
            "bias of an observational learner inside those pockets, and subtracting a smoothed "
            "version of that bias elsewhere. In a survey run natex fits the ensemble on the "
            "declared treatment, forcing, and outcome columns and reports raw versus debiased "
            "effect estimates. A credible verdict means the discovered experiments cover the "
            "covariate space well enough for the debiasing to be trustworthy."
        ),
        caveat=(
            "Debiasing quality depends on how well the discovered experiments cover the "
            "covariate space; the output is a corrected estimate, not a hypothesis test."
        ),
        requirements=(
            _req_min_rows(200),
            _REQ_BINARY_TREATMENT,
            _REQ_NUMERIC_FORCING,
            _REQ_OUTCOME,
            _REQ_GP_EXTRA,
        ),
    ),
)

FAMILIES: dict[str, MethodFamily] = {f.name: f for f in _FAMILY_LIST}

assert tuple(FAMILIES) == FAMILY_ORDER  # insertion order == FAMILY_ORDER, by construction
