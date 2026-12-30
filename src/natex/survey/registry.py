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

from natex.data.parse import read_value
from natex.data.spec import DatasetSpec
from natex.intake.profiler import IntakeProfile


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
            object.__setattr__(self, "t0", read_value(self.t0, date=True))


@dataclass(frozen=True)
class Requirement:
    key: str  # e.g. "needs_numeric_forcing"
    description: str  # what is needed, as in "needs at least 60 rows"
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
    return bool(p.treatment_candidates or p.level_candidates or d.treatment) or s is not None


def _measured(p: IntakeProfile, d: DeclaredInputs) -> list[str]:
    """The numbers that measure something: no yes/no columns, clocks or ids."""
    return [c.name for c in p.columns
            if c.is_numeric and not (c.is_binary or c.is_time_like or c.is_code)
            and c.n_unique > 1 and c.name not in (d.treatment, d.time, d.unit)]


def _has_treatment_besides_instruments(
    p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs
) -> bool:
    """An instrument can move a number (years of schooling) as well as a yes/no treatment."""
    columns = {*p.treatment_candidates, *p.level_candidates, *_measured(p, d)}
    return _has_treatment(p, s, d) if d.treatment else bool(columns - set(d.instruments))


def _has_numeric_forcing(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return bool(p.forcing_candidates or d.cutoffs) or bool(s is not None and s.forcing)


def _has_panel(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    if p.panel_candidates:
        return True
    if d.unit and d.time:
        return True
    return bool(s is not None and s.time and s.unit)


def _has_time(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    return any(c.is_time_like for c in p.columns) or d.time is not None


def _has_outcome(p: IntakeProfile, s: DatasetSpec | None, d: DeclaredInputs) -> bool:
    """A number, or a yes/no answer when another column can be the treatment."""
    if d.outcomes or (s is not None and s.outcome is not None) or _measured(p, d):
        return True
    answers = [c for c in p.treatment_candidates if c != d.treatment]
    return len(answers) > (0 if d.treatment or p.level_candidates else 1)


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
        description=f"at least {n} rows",
        user_suppliable=False,
        check=_min_rows(n),
    )


_REQ_BINARY_TREATMENT = Requirement(
    key="needs_binary_treatment",
    description="a yes/no treatment",
    user_suppliable=False,
    check=_has_treatment,
)

_REQ_ANY_TREATMENT = Requirement(
    key="needs_binary_or_continuous_treatment",
    description="a treatment: a number or a yes/no column that is not an instrument",
    user_suppliable=False,
    check=_has_treatment_besides_instruments,
)

_REQ_NUMERIC_FORCING = Requirement(
    key="needs_numeric_forcing",
    description="a running variable (a number that a rule could cut)",
    user_suppliable=False,
    check=_has_numeric_forcing,
)

# Not user_suppliable: declaring --unit/--time names an existing panel structure
# (and then _has_panel is met), but a dataset with no panel structure at all
# cannot be fixed by declaration -> "inapplicable", never "needs_input".
_REQ_PANEL = Requirement(
    key="needs_panel",
    description="a panel structure: unit and time columns",
    user_suppliable=False,
    check=_has_panel,
)

_REQ_OUTCOME = Requirement(
    key="needs_outcome",
    description="an outcome: a number or a yes/no column besides treatment, time and ids",
    user_suppliable=False,
    check=_has_outcome,
)

_REQ_DECLARED_CUTOFF = Requirement(
    key="needs_declared_cutoff",
    description="a cutoff you know (--cutoff COL=VALUE)",
    user_suppliable=True,
    check=_has_declared_cutoff,
)

_REQ_DECLARED_INSTRUMENTS = Requirement(
    key="needs_candidate_instruments",
    description="an instrument you name (--instrument COL)",
    user_suppliable=True,
    check=_has_declared_instruments,
)

_REQ_DECLARED_THRESHOLD = Requirement(
    key="needs_declared_threshold",
    description="a threshold you know (--threshold COL=VALUE)",
    user_suppliable=True,
    check=_has_declared_threshold,
)

_REQ_GP_EXTRA = Requirement(
    key="needs_gp_extra",
    description='the gp extra: pip install "natex-discovery[gp]"',
    user_suppliable=False,
    check=_gp_extra_installed,
)


FAMILY_ORDER: tuple[str, ...] = ("rdd", "did", "kink", "iv", "sc", "bunching", "dee")

_FAMILY_LIST: tuple[MethodFamily, ...] = (
    MethodFamily(
        name="rdd",
        title="Regression discontinuity",
        description=(
            "Some treatments depend on a cutoff in a score, an age or an income. People just "
            "above and just below it are alike except for the treatment, so a jump in an outcome "
            "at that point is the effect of the treatment. natex looks along every number that "
            "measures something, alone and in combination, for places where the share of treated "
            "rows jumps. This search never reads an outcome, and its p-values are corrected for "
            "all places tried. Of every place it then asks whether rows could have chosen their "
            "side and whether columns that were fixed before the treatment jump there too, and it "
            "measures how far every outcome jumps. A credible verdict means that the treatment "
            "jumps, that no check speaks against the place, and that an outcome clearly moved."
        ),
        caveat=(
            "The comparison holds only close to the cutoff. Something else may change at the same "
            "place, and no table can rule that out. Checks that could not be made are listed with "
            "the result."
        ),
        requirements=(_req_min_rows(100), _REQ_BINARY_TREATMENT, _REQ_NUMERIC_FORCING),
    ),
    MethodFamily(
        name="did",
        title="Difference-in-differences (SuDDDS scan)",
        description=(
            "Difference-in-differences compares how outcomes change over time between units that "
            "adopt a policy and units that do not, removing stable unit differences and shared "
            "time shocks. In a survey run natex applies the SuDDDS scan over subsets and adoption "
            "windows of the panel, checks composition and anticipation, and reports "
            "difference-in-differences, synthetic-control-style, and GESS effect estimates for "
            "the strongest discovery. A credible verdict means a treated subset shows a "
            "post-adoption break that passes those checks."
        ),
        caveat=(
            "Scan p-values are fitted-null Monte Carlo p-values, not exact; validity rests on "
            "the composition and anticipation checks, and when the placebo battery fails the "
            "estimate is descriptive only."
        ),
        requirements=(_req_min_rows(60), _REQ_BINARY_TREATMENT, _REQ_PANEL),
    ),
    MethodFamily(
        name="kink",
        title="Regression kink",
        description=(
            "A kink design uses a rule whose slope changes at a known point, such as a benefit "
            "that stops growing above some income. If the benefit matters, the trend of an "
            "outcome bends at the same point. natex tests every outcome at every cutoff or date "
            "you name for a jump in its level and for a bend in its trend, allows for a curved "
            "background, and corrects for all these tests. A change is credible only if it sits "
            "at the named point and not at a clearer break elsewhere, if rows do not pile up on "
            "one side, if no column that is not an outcome changes there too, and if a bend along "
            "time is abrupt and not part of a smooth curve. It tests points you know; natex sweep "
            "searches for unknown ones."
        ),
        caveat=(
            "Anything else that changes at the same point looks the same. Along time this is a "
            "comparison of before and after: other events at that date cannot be told apart from "
            "the policy."
        ),
        requirements=(_req_min_rows(60), _REQ_NUMERIC_FORCING, _REQ_DECLARED_CUTOFF),
    ),
    MethodFamily(
        name="iv",
        title="Instrumental variables",
        description=(
            "An instrument changes who gets a treatment and has no other way to the outcome, such "
            "as a lottery or a distance. Comparing outcomes along the instrument then shows the "
            "effect of the treatment even where people chose it themselves. natex takes the "
            "instruments you name and tries them with every treatment and every outcome in the "
            "table. It checks that they clearly move the treatment, that they move no other "
            "column, and that several of them agree. A credible verdict means that these checks "
            "passed and that an outcome moved after a correction for all pairs tried; the "
            "interval stays valid when the instrument is weak."
        ),
        caveat=(
            "That an instrument has no other way to the outcome can be refuted but never shown. "
            "The result therefore says how large a second way would have to be to explain it "
            "away."
        ),
        requirements=(_req_min_rows(80), _REQ_ANY_TREATMENT, _REQ_DECLARED_INSTRUMENTS),
    ),
    MethodFamily(
        name="sc",
        title="Synthetic control (donor selection + in-space placebos)",
        description=(
            "Synthetic control builds a weighted combination of untreated units that tracks a "
            "treated unit's outcome before an intervention, then reads the effect as the "
            "post-intervention gap between the unit and its synthetic counterpart. In a survey "
            "run natex selects donor units from the panel, fits simplex weights on pre-period "
            "fit only, and runs in-space placebo tests over the donor pool. A credible verdict "
            "means good pre-period fit and a post-period gap that is extreme relative to the "
            "placebo distribution."
        ),
        caveat=(
            "Placebo inference is an in-space +1-rank RMSPE-ratio test with granularity "
            "1/(n_used+1); with few usable donors the smallest attainable p-value is large."
        ),
        requirements=(_req_min_rows(40), _REQ_PANEL, _REQ_OUTCOME),
    ),
    MethodFamily(
        name="bunching",
        title="Bunching",
        description=(
            "When a rule makes it costly to cross a threshold, people stop just before it and pile "
            "up there. natex counts the rows at every threshold you name and compares them with a "
            "smooth curve through the rest of the distribution and with other values that are as "
            "round. It also tests whether the number of rows jumps there, higher all along on one "
            "side than on the other. A credible verdict means that more rows sit at the threshold "
            "than these comparisons explain, after a correction for all thresholds. It tests "
            "thresholds you know; natex sweep searches all positions for jumps in the number of "
            "rows."
        ),
        caveat=(
            "Bunching shows that people respond to the threshold. It measures no effect on "
            "another outcome, and it warns against comparing the rows on the two sides, because "
            "they chose their side."
        ),
        requirements=(_req_min_rows(60), _REQ_DECLARED_THRESHOLD),
    ),
    MethodFamily(
        name="dee",
        title="Discovered-experiment ensemble debiasing (DEE)",
        description=(
            "Rows with and without a treatment that look alike can still differ in something that "
            "nobody recorded. At the places where a treatment jumps, the jump in the outcome shows "
            "the effect without that problem. DEE measures at many such places how far the plain "
            "comparison of treated and untreated rows is off, and carries a smooth version of "
            "that error over to all other rows. natex runs it only after a credible "
            "discontinuity, as a check of that result and never as a finding of its own: it says "
            "whether the plain comparison holds up."
        ),
        caveat=(
            "That the correction also holds for rows far from these places is an assumption. The "
            "result is a corrected estimate, not a test."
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
