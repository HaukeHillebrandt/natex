"""Difference-in-differences family: every policy in the table against every outcome.

1. Who took up what, and when? :mod:`natex.did.adoption` reads it from the columns,
   without looking at an outcome. A policy written in a column needs no search.
2. For columns that only show take-up (some rows more, some less), the SuDDDS scan
   looks for the group and the date at which it changed, and tests that find.
3. Every policy meets every outcome: what would the treated units have done without
   it, judging by the others? The p-value re-assigns the policy among the units.
   With too few units for that, the gap between the two groups has to jump by more
   than it usually moves from one period to the next.
4. Only when no column records a policy: did the outcome of one group leave the
   path of all others at some date? Long tables get the sweep's search; in short
   ones (under ten periods) every group is tried from every date on.

All p-values are corrected for the number of pairs tried. The verdict needs both a
design (a change in some units, others to compare with, no drift before) and an
outcome that moved.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from natex.data.parse import clock_parts, date_in, decimal_year_to_date, same_word
from natex.data.spec import Dataset, DatasetSpec
from natex.did.adoption import (
    Policy,
    Reading,
    followed,
    group_name,
    is_cut,
    is_date,
    late_entrants,
    made_for_regressions,
    names_arms,
    periods_of,
    plain,
    read_policies,
    show_time,
    smallest_p,
    switched_off_copies,
    terms_of_one_period,
    unit_changes,
    unit_columns,
)
from natex.did.panel import fixed_attributes, left_out_notes, why_left_out
from natex.discover import discover
from natex.intake.analyst import IntakeReport
from natex.survey.applicability import FamilyPlan
from natex.survey.families.common import (
    ALPHA,
    NO_OUTCOME_REASON,
    FamilyResult,
    holm,
    numeric_columns,
    outcome_columns,
    treatment_columns,
)
from natex.survey.registry import FAMILIES, DeclaredInputs, tells_time
from natex.sweep import findings
from natex.sweep.columns import ColumnTable, Variable, any_of, build_table
from natex.sweep.designs import COLUMNS, Job, Test, benjamini_hochberg, run_job
from natex.sweep.did import AdoptionEffect, _gaps, adoption_effect, whole_gaps
from natex.sweep.findings import (
    CALM,
    Check,
    Effect,
    Finding,
    _average,
    _change,
    _the,
    capitalized,
    examine,
    log_note,
    policy_words,
    same_place,
    than,
)
from natex.sweep.nearest import steps_of
from natex.sweep.runner import SweepResult, sweep
from natex.sweep.spells import SPELL
from natex.sweep.story import mirrored
from natex.words import all_of

UNRECORDED = "(none recorded)"
LONG = 10  # periods the sweep needs to tell a break from ordinary movement
MAX_GROUPS = 25  # values of a column that are tried as groups from every date on
MAX_STATES = 60  # the same where the sweep looks for one break per group
MAX_UNITS = 200  # single units that can be groups of their own, all or none
MAX_SCANS = 20  # take-up columns searched for a group and a date
MAX_LISTED = 60  # units with one row per period that a treated group may be made of by name
EXAMINED = 12  # pairs that get the full set of checks
CLEAR = 10.0  # standard errors: a gap between two groups cannot jump more clearly than that
CLOSEST = 4  # pairs that are looked at for a usable comparison when nothing moved
SHOWN = 200  # pairs listed in the diagnostics
CELLS = 1e7  # units x periods x re-assignments per estimate


# ---------------------------------------------------------------------------------------
# reading the table (shared with the synthetic-control family)
# ---------------------------------------------------------------------------------------


@dataclass
class Setting:
    """The parts of a difference-in-differences found in a table."""

    time: str
    t: np.ndarray  # period of every row
    units: list[str]  # columns that can take a policy up, coarsest first
    places: list[str]  # those the table names: states and firms, not an age that decides a trait
    reading: Reading
    outcomes: list[str]

    @property
    def dated(self) -> bool:
        """Periods are dates (as decimal years), not whole years or a counter."""
        return is_date(self.t)

    @property
    def step(self) -> str:
        """The unit of time in which a change of slope is told."""
        return "year" if self.dated or "year" in self.time.lower() else self.time

    def when(self, x: float) -> str:
        """A date in words. Of a counter or a column for before and after it tells the name."""
        if set(np.unique(self.t[np.isfinite(self.t)])) == {0.0, 1.0}:
            return self.time if " = " in self.time and x == 1 else f"{self.time} = {x:.0f}"
        return show_time(x, self.dated) if x >= 1000 else f"{self.time} {show_time(x)}"


def _clocks(df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs) -> list[str]:
    if declared.time is not None:
        return [declared.time]
    known = [t for _, t in intake.profile.panel_candidates]
    known += [s.time for s in intake.understanding.did_structures]
    known += [c.name for c in sorted(intake.profile.columns, key=lambda c: c.is_binary)
              if tells_time(c)]
    known = [c for c in dict.fromkeys(known)
             if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    return sorted(known, key=lambda c: df[c].duplicated().any())  # one row per month: months


def _names(
    df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs, time: str
) -> list[str]:
    """Columns that name units: the declared one, else ids, names and categories, in words or
    in numbers that measure nothing (the code of a state)."""
    if declared.unit is not None:
        return [declared.unit]
    panels = [*intake.profile.panel_candidates,
              *((s.unit, s.time) for s in intake.understanding.did_structures)]
    known = [u for u, clock in panels if clock == time] or [u for u, _ in panels]
    codes = {c.name for c in intake.profile.columns if c.is_code}

    def is_id(c: str) -> bool:
        """Whole numbers that occur once in every period: shop 17 in both waves."""
        x = df[c].dropna()
        if len(x) < 10 or not np.all(x == np.round(x)):
            return False
        pairs = df[[c, time]].dropna()
        seen = pairs.groupby(c).size()
        return not pairs.duplicated().any() and seen.size >= 5 and bool(
            (seen >= 0.8 * pairs[time].nunique()).mean() >= 0.8)

    for c in df.columns:
        if c != time and (not pd.api.types.is_numeric_dtype(df[c]) or c in codes or is_id(c)):
            known.append(c)
    months = clock_parts(df)  # and quarters: parts of the date, not places
    return [c for c in dict.fromkeys(known) if c in df.columns and c not in {time, *months}]


def _levels(
    df: pd.DataFrame, t: np.ndarray, units: list[str], keep: bool, taken: set[str]
) -> list[str]:
    """Columns whose values may have decided about a policy, although they are not followed as
    units: the number of a state or a village. With a declared unit, names count as well.

    They must not change within the units, so that no outcome can be among them. Without
    units that are followed over time, every whole number with several rows per value and
    period qualifies.
    """
    found = []
    for c in df.columns:
        if c in taken or c in units:
            continue
        x = df[c].dropna()
        if pd.api.types.is_bool_dtype(x) or not pd.api.types.is_numeric_dtype(x):
            whole = keep and not pd.api.types.is_bool_dtype(x)
        else:
            whole = bool(np.all(x == np.round(x)))
        if whole and x.nunique() >= 3:
            found.append(c)
    found = unit_columns(df, t, found)
    finest = max(units, key=lambda u: df[u].nunique(), default=None)
    if (finest is None or df[finest].nunique() == 2 or not found
            or not followed(pd.factorize(df[finest])[0], t)):
        return found
    steady = df.groupby(finest)[found].nunique().le(1).mean() >= 0.95
    return [c for c in found if steady[c]]


def _rows_of_unit(df: pd.DataFrame, units: list[str], name: str) -> dict[str, np.ndarray]:
    """The rows of the unit with this name in every column that knows it; 36 is also 36.0."""
    found = {}
    for u in units:
        same = df[u].map(same_word) == same_word(name)
        if not same.any() and pd.api.types.is_numeric_dtype(df[u]):
            same = df[u] == pd.to_numeric(name, errors="coerce")
        if same.any():
            found[u] = same.to_numpy()
    return found


def _named_by_user(r: Reading, df: pd.DataFrame, s: Setting, d: DeclaredInputs) -> list[Policy]:
    """The policies of the table, narrowed to a treated unit or a date the user declared.

    Together they are a treatment of their own. One alone chooses among the policies: those
    this unit takes up, or those that start then. For a unit without one, a column that
    changes for everybody gives the date. What does not fit the table is noted and left aside.
    """
    mine, t0 = {}, d.t0
    if d.treated_unit is not None and not (mine := _rows_of_unit(df, s.units, d.treated_unit)):
        r.notes.append(f"no unit is called {d.treated_unit}")
    if t0 is not None and not np.nanmin(s.t) < t0 <= np.nanmax(s.t):
        r.notes.append(f"{s.when(t0)} is outside the time of the table")
        t0 = None

    chosen, others = [], r.policies
    if mine and t0 is None:
        for p in (p for p in r.policies if p.unit in mine):
            treated, same = _treated_rows(p, df), mine[p.unit]
            if np.any(treated & same):
                chosen.append(replace(p, within=None, on=np.where(treated & ~same, np.nan, p.on)))
    elif t0 is not None and not mine:
        chosen = [p for p in r.policies if p.starts_in(t0, pd.factorize(df[p.unit])[0], s.t)]
        if r.policies and not chosen:
            r.notes.append(f"nothing starts in {s.when(t0)}")
    chosen = [p for p in chosen if not p.trait]
    if mine and not chosen:
        u, same = next(iter(mine.items()))
        on = r.common if t0 is None else {"declared treatment": (s.t >= t0).astype(float)}
        chosen = [Policy(c, c, u, np.where(df[u].notna(), same * x, np.nan))
                  for c, x in on.items() if np.any(same & (x == 1))]
        others = [replace(p, on=np.where(same, 0.0, p.on)) for p in r.policies]
        if t0 is None:
            r.roles |= {c: f"gives the date for {group_name(u, [d.treated_unit])}" for c in on}
    if not chosen:
        return [] if mine else r.policies
    return [without_other_policies(p, others, df, s.t)[0] for p in chosen]


def _treated_rows(p: Policy, df: pd.DataFrame) -> np.ndarray:
    """Rows, at any time, of the units that take the policy up."""
    return df[p.unit].isin(df[p.unit][p.on == 1]).to_numpy()


def read_setting(
    df: pd.DataFrame, intake: IntakeReport, declared: DeclaredInputs
) -> Setting | None:
    """Time, units, policies and outcomes; None when no column tells the time."""
    best = None
    flags = [c for c in intake.profile.treatment_candidates
             if c in df.columns and c not in declared.outcomes]
    for time in _clocks(df, intake, declared):
        t = periods_of(df[time].to_numpy(dtype=float))
        units = unit_columns(df, t, _names(df, intake, declared, time))
        places = list(units)
        if not any(df[u].nunique() > 2 and followed(pd.factorize(df[u])[0], t) for u in units):
            # nobody is followed: people are also told apart by what they answer
            units += [c for c in unit_columns(df, t, [c for c in flags if c != time])
                      if c not in units]
        if best is None or (units and not best.units):
            best = Setting(time, t, units, places, Reading(), [])
    if best is None:
        return None
    if best.dated and declared.t0 is not None:  # July 2012 may be written as 2012.5
        declared = replace(declared, t0=date_in(best.t, declared.t0))
    taken = {best.time, *best.units} - set(flags) | set(declared.outcomes) | {best.time}
    levels = {c.name: c.made_from for c in intake.profile.columns if c.made_from}
    taken |= {c for c, source in levels.items() if source in taken}  # "village = v07": a unit
    measured = [c for c in df.columns if c in numeric_columns(intake) and c not in {*taken, *flags}]
    terms = terms_of_one_period(df, best.t, measured)
    terms.pop(declared.treatment, None)
    terms |= {c: terms[source] for c, source in levels.items() if source in terms}
    taken |= {*terms}
    wanted = [c for c in treatment_columns(intake, df, declared) if c not in taken]
    numbers = [] if declared.treatment is not None else [c for c in measured if c not in terms]
    r = read_policies(
        df, best.t, best.units, wanted, flags=[c for c in flags if c not in taken],
        numbers=numbers, named=(declared.treatment,), keep_units=declared.unit is not None,
        levels=_levels(df, best.t, best.units, declared.unit is not None,
                       {best.time, *flags, *declared.outcomes, *terms}),
        date=declared.t0 if declared.treated_unit is None else None, show=best.when)
    r.roles |= terms
    df = df.assign(**r.combined)
    best.units += [u for u in dict.fromkeys(p.unit for p in r.policies) if u not in best.units]
    best.units.sort(key=lambda u: (df[u].nunique() == 2, df[u].nunique()))
    r.policies = _named_by_user(r, df, best, declared)
    best.reading = r
    compared = {*best.units, *(p.column for p in r.policies)}
    fixed = {*(c for c in r.roles if c not in r.take_up), *compared} - {
        c for c in r.answers if compared - {c}}
    fixed |= {best.time, *clock_parts(df)}
    best.outcomes = [c for c in outcome_columns(intake, df, declared, exclude=fixed)
                     if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 1]
    if not declared.outcomes:
        made = switched_off_copies(df, best.t, best.outcomes)
        if best.units:
            finest = max(best.units, key=lambda u: df[u].nunique())
            made |= made_for_regressions(df, best.t, finest, best.outcomes)
        best.outcomes = [c for c in best.outcomes if c not in made]
        r.roles |= made
    for c in (*r.answers, *r.groups):
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        r.cut_from[c] = {y for y in best.outcomes if y != c and is_cut(df[y], x)}
    return best


def _reached_all_alike(
    q: Policy, p: Policy, unit: np.ndarray, begin: pd.Series, usual: float, t: np.ndarray
) -> bool:
    """Is another policy as common where p applies as elsewhere, so that it cannot explain p?

    "Women since 1994" are half of the people in every state, with or without a law of its own.
    True if q differs within units and periods, and its share among the rows of the treated
    units rose by the same as among the others, to a tenth of all rows.
    """
    ok = np.isfinite(p.on) & np.isfinite(q.on)
    d = pd.DataFrame({"u": unit, "t": t, "q": q.on == 1})[ok]
    of_one_kind = d.groupby(["u", "t"])["q"].agg(["min", "max"])
    if np.mean(of_one_kind["min"] != of_one_kind["max"]) < 0.02:
        return False
    start = d["u"].map(begin)
    treated = np.isfinite(start)
    share = d["q"].groupby([treated, d["t"] >= start.where(treated, usual)]).mean()
    return (
        share.size == 4 and abs(share.iloc[3] - share.iloc[2] - share.iloc[1] + share.iloc[0]) < 0.1
    )


def without_other_policies(
    p: Policy, policies: list[Policy], df: pd.DataFrame, t: np.ndarray
) -> tuple[Policy, list[str]]:
    """Leave out what another policy may have moved, as long as the comparison survives.

    It survives while at least half of the treated units keep their date and a period
    before it, and at least half of the others are seen before and after the usual date.
    What reached the treated units and the others alike moved both, and stays.
    Returns the policy and the names of others that could not be separated from it.
    """
    unit = pd.factorize(df[p.unit])[0]
    begin = p.dates(unit, t)
    usual = float(begin[np.isfinite(begin)].median())

    def intact(on: np.ndarray) -> np.ndarray:
        """Number of treated and of other units that still tell their part of the story."""
        ok = np.isfinite(on)
        seen = pd.Series(t[ok]).groupby(unit[ok]).agg(["min", "max"]).reindex(begin.index)
        start = replace(p, on=on).dates(unit, t).reindex(begin.index)
        treated = np.isfinite(begin) & (start == begin) & (seen["min"] < begin)
        other = np.isinf(begin) & (seen["min"] < usual) & (seen["max"] >= usual)
        return np.array([treated.sum(), other.sum()])

    on, mixed = p.on, []
    enough = np.ceil(intact(on) / 2)
    for q in policies:
        if q is p or q.column == p.column or _reached_all_alike(q, p, unit, begin, usual, t):
            continue
        trial = np.where(q.on == 1, np.nan, on)
        if np.all(intact(trial) >= enough):
            on = trial
        else:
            mixed.append(q.name)
    return replace(p, on=on), mixed


def separated(
    policies: list[Policy], df: pd.DataFrame, s: Setting
) -> tuple[list[Policy], list[str]]:
    """Every policy without the rows that another one may have moved, and what to beware of."""
    t, out, caveats = s.t, [], []
    for p in policies:
        clean, mixed = without_other_policies(p, policies, df, t)
        out.append(clean)
        if p.together:
            caveats.append(f"{p.name}: {any_of(p.together)} starts in the same units at the same "
                           "time, so what follows may be the work of either")
        if mixed:
            caveats.append(f"{p.name}: overlaps with {any_of(mixed)}, whose effect may be part "
                           "of it")
        if p.follows is not None:
            caveats.append(f"{p.name}: {p.follows} has only two values, and anything else that "
                           "changed in one of them at the same time would look the same")
        if p.until is not None:
            other = [v for v in df[p.follows].dropna().unique() if v != _who_got_it(df, p)]
            caveats.append(f"{p.name}: from {s.when(p.until)} on {group_name(p.follows, other)} "
                           "has it as well, and that time is left out")
        if p.within is not None:
            caveats.append(
                f"{p.name}: more common in some values of {p.within} than in others, so every "
                f"{p.unit} is only compared with others "
                f"{same_place(p.within, df[p.within].nunique())}. "
                "Whatever else happened there moved both sides")
        if p.shared is not None:
            column, n = p.shared
            own = int(np.isfinite(p.dates(pd.factorize(df[p.unit])[0], t)).sum())
            caveats.append(
                f"{p.name}: the {own} treated {p.unit} values share {n} value{'s' * (n > 1)} of "
                f"{column}. Whatever else happened there would look the same, and p-values that "
                f"count every {p.unit} by itself may be too small")
        if p.left_out:
            caveats.append(f"{p.name}: {p.left_out} of the {p.unit} values left out (in force "
                           "from the start, or on and off)")
        if p.ended:
            caveats.append(f"{p.name}: lasted only for a while in {p.ended} of the {p.unit} "
                           "values, and the time after that is left out")
        if p.slips:
            cells = "1 cell" if p.slips == 1 else f"{p.slips} cells"
            caveats.append(f"{p.name}: left out {cells} ({p.unit} and period) at odds with the "
                           "periods just before and after")
    return out, caveats


def unit_names(df: pd.DataFrame, unit: str) -> np.ndarray:
    """The name behind every number that ``pd.factorize`` gives to a unit."""
    return np.array([plain(v) for v in pd.factorize(df[unit])[1]], dtype=object)


def _who_got_it(df: pd.DataFrame, p: Policy) -> object:
    """Which of the two groups that a policy follows got it, apart from a few odd units."""
    return df[p.follows][p.on == 1].mode()[0]


def who_and_when(df: pd.DataFrame, s: Setting, p: Policy, dates: pd.Series) -> dict:
    """The treated group and its dates in words, and the number of units on each side."""
    ids, names = pd.factorize(df[p.unit])
    treated = dates.index[np.isfinite(dates)]
    group = group_name(p.unit, sorted(names[treated], key=lambda v: (isinstance(v, str), v)))
    own = np.isin(ids, treated)
    if p.follows is not None:  # shorter, and the reason to be careful
        group = group_name(p.follows, [_who_got_it(df, p)])
        own &= (df[p.follows] == _who_got_it(df, p)).to_numpy()
    when = np.unique(dates[np.unique(ids[own])])
    known = next((q.on for q in s.reading.policies if q.name == p.name), p.on)
    if not (own & (known == 0) & (s.t >= when[0])).any():  # some were not seen in that period
        when = when[:1]
    return dict(policy=p.name, group=group, unit=p.unit,
                date=" to ".join(s.when(x) for x in dict.fromkeys((when[0], when[-1]))),
                n_treated=treated.size, n_control=dates.size - treated.size)


# ---------------------------------------------------------------------------------------
# take-up: SuDDDS names the group and the date
# ---------------------------------------------------------------------------------------


def _unit_to_search(df: pd.DataFrame, s: Setting) -> str | None:
    """The finest unit that somebody else can have treated, for a column that goes on and off.

    A list of the people who changed their job is no group: they chose it themselves. A unit
    qualifies when it holds several rows per period (a state and its people) or when there
    are few enough of it to be listed by name.
    """
    for u in sorted(s.places or s.units, key=lambda u: -df[u].nunique()):
        if (df[u].nunique() <= MAX_LISTED
                or (df.groupby([df[u], s.t]).size() > 1).mean() > 0.5):
            return u
    return None


def _searched_policies(
    df: pd.DataFrame, s: Setting, declared: DeclaredInputs, budget: dict | None,
    rng: np.random.Generator, out: Path,
) -> tuple[list[Policy], list[dict], list[str]]:
    """Groups whose take-up of some column changed at some date, unlike everybody else's.

    Returns (policies found, one row per column, caveats). The scan never sees an
    outcome. Its p-value counts all groups, dates and columns searched, and a find is
    used only if it holds and its checks do not fail. The more columns, the smaller the
    p-value has to be, so the more repetitions a scan gets unless the user fixed them.
    """
    columns, caveats = s.reading.take_up if s.units else [], []
    unit = _unit_to_search(df, s) if columns else None
    if columns and unit is None:
        unit = max(s.places or s.units, key=lambda u: df[u].nunique())
        if declared.treatment not in columns:
            caveats.append(f"{any_of(columns)} goes on and off in single values of {unit}: their "
                           "own decision, so no treated group was searched for")
            columns = []
    describing = [c for c in s.units if c != unit] if columns else []
    attributes = fixed_attributes(df, unit, describing)
    columns = [c for c in columns if c not in attributes]  # nobody ever changes there
    not_scanned, columns = columns[MAX_SCANS:], columns[:MAX_SCANS]
    if not columns:
        return [], [], caveats
    enough = int(np.ceil(len(columns) / ALPHA))
    budget = {"q": max(99, enough)} | (budget or {})
    if budget["q"] < enough - 1:
        caveats.append(f"{len(columns)} columns were searched for a change of take-up with only "
                       f"{budget['q']} repetitions each, so no change could be significant; it "
                       f"takes at least {enough} repetitions")
    if not_scanned:
        caveats.append(f"take-up was searched in the first {MAX_SCANS} columns only, not in "
                       f"{', '.join(not_scanned)}")
    notes = dict.fromkeys(left_out_notes(why_left_out(
        df, [c for c in describing if c not in attributes], s.time, unit)), columns)
    scans, found, not_sure = [], {}, {}
    for column in columns:
        frame = df[[*attributes, unit, column]].assign(**{s.time: s.t})
        spec = DatasetSpec(treatment=column, outcome=None, forcing=[], covariates=attributes,
                           time=s.time, unit=unit)
        rep = discover(Dataset(frame, spec), design="did", rng=rng, budget=budget,
                       out=out / f"take_up_{column}")
        best = rep.best()
        if best is None:
            scans.append({"column": column, "found": None, "reason": rep.configs[0].error})
            continue
        b = best.summary
        where = " and ".join(group_name(k, vs) for k, vs in b["subset_values"].items())
        scans.append({"column": column, "group": where, "date": b["t0"],
                      "p_value": best.p_value, "composition": b["composition_passed"],
                      "quiet_before": b["anticipation_passed"]})
        if "not_tested" in b:
            scans[-1]["not_tested"] = b["not_tested"]
            caveats.append(f"{column}: changed in {where} in {s.when(b['t0'])}. This is named, "
                           f"not tested: {b['not_tested']}")
        if b["side_passed"] is False:
            caveats.append(f"{column} in {where}: {b['check_notes']['side']}")
        early = b["check_notes"].get("anticipation")
        if early and b["early_move"]["possible"] > 0.5 * abs(b["early_move"]["change"]):
            not_sure[column] = (f"{column} in {where} was quiet before {s.when(b['t0'])}, "
                                f"but {early}")
        for note in b["search_notes"]:
            notes[note] = [*notes.get(note, []), column]
        inside = np.ones(len(df), dtype=bool)
        for k, vs in b["subset_values"].items():
            inside &= df[k].isin(vs).to_numpy()
        on = np.where(df[unit].notna(), (inside & (s.t >= b["t0"])).astype(float), np.nan)
        found[column] = Policy(f"change in {column}", column, unit, on)
    caveats += [f"{all_of(searched, 4)}: {note}" for note, searched in notes.items()]
    # a column that was searched counts, even where nothing can be said about its group
    corrected, _ = holm({r["column"]: 1.0 if "not_tested" in r else r["p_value"]
                         for r in scans if "p_value" in r})
    for r in scans:
        r["corrected_p"] = None if "not_tested" in r else corrected.get(r["column"])
    keep = [r["column"] for r in scans if r.get("corrected_p") is not None
            and r["corrected_p"] <= ALPHA and r["composition"] is not False
            and r["quiet_before"] is not False]
    caveats += [not_sure[c] for c in keep if c in not_sure]
    return [found[c] for c in keep], scans, caveats


# ---------------------------------------------------------------------------------------
# policies x outcomes
# ---------------------------------------------------------------------------------------


@dataclass
class Pair:
    """One policy (or one group) and one outcome."""

    policy: str
    group: str
    unit: str
    date: str
    outcome: str
    kind: str  # "level", "trend", or "spell" for a level that returned
    judged_by: str  # what the p-value compares with
    effect: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    effect_in: str = ""  # percent for outcomes on a ratio scale
    dose: float = float("nan")  # how far the policy moved its own column
    p_value: float = float("nan")
    corrected_p: float = float("nan")
    n_treated: int = 0
    n_control: int = 0
    reachable_p: float = 0.0  # no evidence can push the (corrected) p-value below this
    fit: float = float("nan")  # how much of the gap a step at this date explains
    checks: str = ""
    reason: str | None = None
    asked: bool = True  # False for a second answer to one question
    mirrored: bool = False  # mothers among those who work, where work among mothers is the answer
    test: Test | None = None
    table: ColumnTable | None = None  # the rows it was estimated from, if not all
    rng: np.random.Generator | None = None
    finding: Finding | None = None
    source: Policy | None = None

    @property
    def failed(self) -> list[Check]:
        """Checks that speak against a causal reading by themselves."""
        if self.finding is None:
            return []
        bad = [c for c in self.finding.checks if c.passed is False]
        if not self.moved:  # nothing to explain away: only the comparison itself matters
            return [c for c in bad if c.name == "parallel before"]
        names = ("parallel before", "drift continued", "placebo groups")
        if self.policy == UNRECORDED:  # it may just feel more, or less, of what hit everybody
            names += (CALM,)
        serious = [c for c in bad if c.name in names]
        return serious or (bad if self.finding.grade == "weak" else [])

    @property
    def moved(self) -> bool:
        return bool(self.corrected_p <= ALPHA)

    @property
    def rank(self) -> tuple[bool, bool, bool, float]:
        """Which pair to show first: one that moved, against which nothing speaks, and whose
        years before could be checked at all; then the smallest p-value."""
        unknown = self.moved and self.finding is not None and (self.alone or any(
            c.name == "parallel before" and c.passed is None for c in self.finding.checks))
        return (not self.moved, bool(self.failed), unknown or self.mirrored,
                float(np.nan_to_num(self.p_value, nan=1.0)))

    @property
    def alone(self) -> bool:
        """Is there nobody to compare the group with, so that only its own past can tell?"""
        return self.finding is not None and bool(self.finding.evidence.get("alone"))

    def row(self) -> dict:
        hidden = ("test", "table", "rng", "finding", "source", "reachable_p", "fit", "asked",
                  "mirrored")
        return {k: v for k, v in vars(self).items() if k not in hidden}


def setting_table(df: pd.DataFrame, s: Setting, policies: list[Policy]) -> ColumnTable:
    """The sweep's view of this setting: outcomes as it scales them, policies as read here."""
    table = build_table(df[s.outcomes])
    table.variables = [v for v in table.variables
                       if v.kind != "time" and v.transform != "reported"]
    table.variables.append(
        Variable(s.time, s.time, "time", s.t, "date" if s.dated else "identity"))
    for p in policies:
        ends = p.name == f"end of {p.column}"
        table.variables.append(Variable(p.name, p.column, "binary", p.on,
                                        "ended" if ends else "flag", level=p.column))
        table.units |= {c: pd.factorize(df[c])[0] for c in (p.unit, p.within) if c is not None}
        table.categories[p.unit] = np.array(
            [None if pd.isna(v) else plain(v) for v in df[p.unit]], dtype=object)
    return table


def place_of_units(table: ColumnTable, p: Policy, dates: pd.Series) -> np.ndarray | None:
    """The group inside which every unit of ``dates`` has to be compared, if there is one."""
    if p.within is None:
        return None
    ids, place = (table.units[c][np.isfinite(p.on)] for c in (p.unit, p.within))
    return pd.Series(place).groupby(ids).first()[dates.index].to_numpy()


def _compared(first: np.ndarray, place: np.ndarray | None) -> np.ndarray:
    """Which units have others to be compared with, by the date of each unit's start: not those
    in a place where all of them have the policy from the same date on, or none does."""
    if place is None:
        return np.ones(len(first), dtype=bool)
    return pd.Series(np.asarray(first)).groupby(place).transform("nunique").to_numpy() > 1


def _shown(v: Variable, x: float) -> float:
    return 100.0 * (10.0**x - 1.0) if v.transform == "log10" else float(x)


def show_change(v: Variable, estimate: float, ci: tuple[float, float]) -> dict:
    return {"effect": _shown(v, estimate), "ci_low": _shown(v, ci[0]),
            "ci_high": _shown(v, ci[1]),
            "effect_in": f"percent of {v.source}" if v.transform == "log10" else (
                f"share with {v.source}" if v.kind == "binary" else v.source)}


def _pairs(
    table: ColumnTable, df: pd.DataFrame, s: Setting, p: Policy, rng: np.random.Generator
) -> list[Pair]:
    """One policy against every outcome."""
    ids, own = table.units[p.unit], table[p.name]
    dates = p.dates(ids, s.t)
    first = dates.to_numpy(dtype=float)
    when = np.unique(first[np.isfinite(first)])
    base = who_and_when(df, s, p, dates) | dict(dose=_dose(df, s, p, ids), source=p)
    outcomes = outcomes_for(table, s, p)
    place = None if p.within is None else table.units[p.within]
    own_place = place_of_units(table, p, dates)
    floor = smallest_p(dates, own_place)
    few = floor * len(outcomes) > ALPHA or p.follows is not None  # in truth maybe two units
    periods = np.unique(s.t[np.isfinite(p.on) & np.isin(ids, dates.index[np.isfinite(first)])])
    if (few and when.size == 1 and base["n_control"] and periods.size >= LONG
            and min((periods < when[0]).sum(), (periods >= when[0]).sum()) >= 3):
        names, some = unit_names(df, p.unit)[dates.index], _compared(first, own_place)
        sides = [list(names[side & some]) for side in (np.isfinite(first), np.isinf(first))]
        base |= dict(zip(("n_treated", "n_control"), map(len, sides), strict=True))
        group = table.group(p.unit, *sides)
        job = Job("did", s.time, tuple(v.key for v in outcomes), group.key, at=float(when[0]),
                  label=p.name)
        tests = run_job(table, job, rng)
        if any(np.isfinite(t.p_value) for t in tests):  # one row per year is mostly too little
            return [Pair(**base, outcome=table[t.target].source, test=t, rng=rng.spawn(1)[0],
                         kind="level" if t.kind == "jump" else "trend", p_value=t.p_value,
                         reason=t.reason, judged_by="how much the gap moves in other periods")
                    for t in tests]
    out = []
    draws, known = int(np.clip(CELLS / max(first.size * periods.size, 1), 99, 299)), ids >= 0
    for v in outcomes:
        child = rng.spawn(1)[0]
        view = table.blank(p.name, late_entrants(ids, s.t, p.on, v.values))
        e = shuffled = adoption_effect(
            ids[known], s.t[known], view[p.name].values[known], v.values[known], child,
            permutations=draws, place=None if place is None else place[known])
        nan = fit = float("nan")
        estimate, ci, reach = e.estimate, e.ci, floor
        if e.reason is not None:  # no p-value, but the size of the change can still be told
            changes, own_change, _ = _changes(ids, s.t, p.on, v.values, place)
            estimate, ci = _mean(changes[own_change]), (nan, nan)
            if place is not None:
                e = replace(e, reason=f"{e.reason} {same_place(p.within, df[p.within].nunique())}")
        elif p.follows is not None:  # it counts shops, and only two states decided
            e = _between_two_groups(e)
            ci, df_gap = e.ci, e.path["event_time"].size - 2
            reach = max(floor, float(2 * stats.t.sf(CLEAR, max(df_gap, 1))))
        if e.reason is None:
            before = e.path["event_time"] < 0
            fit = abs(e.estimate) * float(np.sqrt(before.mean() * (~before).sum()))
        span_t = (float(when[0]), float(when[-1]))
        test = Test("policy", s.time, v.key, "jump", own.key, p.unit, float(np.median(when)),
                    span_t, span_t, nan, e.p_value, e.p_value, nan, 0, int(np.isfinite(p.on).sum()),
                    e.n_control, e.n_treated, None, e.reason, within=p.within,
                    adoption=shuffled)
        told = None
        if e.reason is not None and (np.isfinite(e.estimate) or first.size < 5):
            told = _at_face_value(table, s, p, test, base, e)
            estimate, ci = (
                (estimate, ci) if told is None else (told.effect.estimate, told.effect.ci)
            )
        out.append(Pair(**base | (dict(n_treated=e.n_treated, n_control=e.n_control)
                                  if e.reason is None else {}),
                        outcome=v.source, kind="level", judged_by=f"other {p.unit} units"
                        if p.follows is None else "how much the gap moves in other periods",
                        **show_change(v, estimate, ci), p_value=e.p_value, reason=e.reason,
                        reachable_p=reach, fit=fit, test=test, rng=child, table=view,
                        finding=told))
    return out


def _between_two_groups(e: AdoptionEffect) -> AdoptionEffect:
    """The same effect, but judged by how much the gap between the two groups moves from period
    to period, before and after (a t-test, Donald and Lang 2007).

    Whatever else happens to one of two states moves all of its shops, so the number of shops says
    little. It takes four periods, and a group that never gets the policy; else there is no p-value.
    The change must pass both yardsticks, this one and the exchange of single shops. ``placebo``
    then holds how far the gap of each period is from the average of its side.
    """
    k, nan = e.path["event_time"], float("nan")
    df, before = k.size - 2, k < 0
    if df < 2 or not e.n_control:
        return replace(e, p_value=nan, placebo=np.zeros(0), reason="only two groups are compared")
    gap = e.path["gap"]
    sides = gap[before], gap[~before]
    spread = sum(((x - x.mean()) ** 2).sum() for x in sides) / df
    se = float(np.sqrt(spread * sum(1 / x.size for x in sides)))
    half = max((e.ci[1] - e.ci[0]) / 2, float(stats.t.ppf(0.975, df)) * se)
    p = 2 * stats.t.sf(abs(e.estimate) / se, df) if se > 0 else 0.0
    drift = stats.linregress(k[before], sides[0]).pvalue if before.sum() > 2 else nan
    return replace(e, se=max(e.se, se), ci=(e.estimate - half, e.estimate + half),
                   placebo=np.concatenate([x - x.mean() for x in sides]),
                   p_value=max(e.p_value, float(p)),
                   pretrend_p=float(np.maximum(e.pretrend_p, drift)))


def _retell(table: ColumnTable, p: Pair) -> None:
    """A finding of the sweep in the words of the policy, and in numbers of its two groups."""
    f, v, two = p.finding, table[p.test.target], p.source.follows is not None
    if p.test.design == "policy" and two:
        e = _between_two_groups(f.evidence["adoption"])
        f.evidence |= {"adoption": e, "placebo": e.placebo,
                       "beside": ("single periods", "How much the gap moves anyway")}
        f.effect = replace(f.effect, se=e.se, ci=e.ci)
        judged = f"(p = {e.pretrend_p:.2g})"
        again = {c.name: c for c in (findings._size(e.ci), findings._verdict(
            "parallel before", e.pretrend_p, e.pretrend_p > ALPHA,
            f"the gap between the two groups was not already drifting before {judged}",
            f"the gap between the two groups was already drifting before {judged}",
            "too few earlier periods to check the trend"))}
        f.checks = [again.get(c.name, c) for c in f.checks if c.name != "placebo assignments"]
    if p.test.design == "policy" and (two or p.policy == UNRECORDED):
        f.headline, f.sentence = _told_by_date(table, v, f.effect, p.source, vars(p))
        f.evidence["about"] = p.group, _event(table, p.source, p.policy)
        named = f"units with {p.group}"
        f.checks = [replace(c, detail=c.detail.replace("adopting units", named)) for c in f.checks]
        f.assumption = f.assumption.replace("the adopting units", named)
    elif p.test.design == "did":
        f.headline = f.headline.replace(p.test.group, p.group)
        f.sentence = _starts(table, p.source, vars(p)) + f.sentence.replace(p.test.group, p.group)


def _event(table: ColumnTable, p: Policy, called: str) -> str:
    """"law switches on", if a column says so."""
    known = not (p.trait or p.guessed or called == UNRECORDED)
    return " ".join(policy_words(table[p.name])) if known else ""


def _starts(table: ColumnTable, p: Policy, who: dict) -> str:
    """"Law switches on in state = NJ (1993). ", if a column says so."""
    event = _event(table, p, who["policy"])
    return f"{capitalized(event)} in {who['group']} ({who['date']}). " if event else ""


def _told_by_date(
    table: ColumnTable, v: Variable, e: Effect, p: Policy, who: dict, how: str = ""
) -> tuple[str, str]:
    """Headline and sentence for a group and a date, with or without a policy. ``how`` the
    interval was made is said beside it."""
    (size, interval), group, date = _change(v, e), who["group"], who["date"]
    return (f"A {'rise' if e.estimate > 0 else 'fall'} in {_the(v, table.rows_are)} in {group} "
            f"from {date} on",
            f"{_starts(table, p, who)}From {date} on, {_average(v, table.rows_are)} is {size} in "
            f"{group} {than(size)} the change elsewhere implies (95% interval {interval}{how})."
            f"{log_note(v)}")


def _at_face_value(
    table: ColumnTable, s: Setting, p: Policy, test: Test, who: dict, e: AdoptionEffect
) -> Finding | None:
    """The textbook number for two to four groups, with the interval that single rows give, or
    single shops if ``e`` was estimated from many shops in two states.

    So few groups cannot show how much a group moves without any policy, so there is no
    p-value. The interval is right only if nothing else happened to any of the groups.
    """
    v, counted, few = table[test.target], p.unit, "two"
    if not np.isfinite(e.estimate):
        e, counted = _from_rows(v, s, p, table.units[p.unit]), "row"
        if e is None:
            return None
        few = ("two", "three", "four")[e.n_treated + e.n_control - 2]
    effect = Effect(e.estimate, e.se, e.ci, float("nan"), float("nan"))
    headline, sentence = _told_by_date(table, v, effect, p, who,
                                       f", counting every {counted} as independent")
    return Finding(
        test, effect,
        [Check("other groups", None, f"only {few} groups are compared: whatever else changed in "
                                     "one of them at the same time would look the same")],
        "weak", headline, sentence,
        "This is causal only if nothing else changed in one of the groups.",
        evidence={"placebo": e.placebo, "adoption": e,
                  "about": (who["group"], _event(table, p, who["policy"]))})


def _from_rows(v: Variable, s: Setting, p: Policy, ids: np.ndarray) -> AdoptionEffect | None:
    """The effect of a policy among very few groups, as uncertain as their rows make it."""
    ok = (ids >= 0) & np.isfinite(s.t) & np.isfinite(p.on) & np.isfinite(v.values)
    cells = pd.DataFrame({"u": ids[ok], "t": s.t[ok], "y": v.values[ok]}).groupby(
        ["u", "t"])["y"].agg(["mean", "var", "size"])
    mean, var, n = (cells[k].unstack() for k in ("mean", "var", "size"))
    periods, Y, seen = mean.columns.to_numpy(dtype=float), mean.to_numpy(), mean.notna().to_numpy()
    first = p.dates(ids, s.t).reindex(mean.index).to_numpy(dtype=float)
    treated = np.isfinite(first)

    def change(Y: np.ndarray) -> float:
        return _mean(unit_changes(Y, first, periods)[treated])

    estimate, several = change(Y), n.to_numpy() > 1
    if not np.isfinite(estimate) or not several.any():
        return None  # one row per group and period cannot tell how uncertain it is
    weight = np.zeros(Y.shape)  # how much each group and period counts in the estimate
    for cell in zip(*np.nonzero(seen), strict=True):
        moved = Y.copy()
        moved[cell] += 1.0
        weight[cell] = change(moved) - estimate
    usual = np.average(var.to_numpy()[several], weights=n.to_numpy()[several] - 1)
    noise = np.where(several, var, usual)[seen] / n.to_numpy()[seen]
    se = float(np.sqrt((weight[seen] ** 2 * noise).sum()))
    ci = (estimate - 1.96 * se, estimate + 1.96 * se)

    gap = whole_gaps(np.where(seen, Y, 0.0), seen, first, periods)
    since = np.arange(periods.size) - np.searchsorted(periods, first[treated])[:, None]
    path = (
        pd.DataFrame({"k": since.ravel(), "gap": gap[treated].ravel()}).dropna().groupby("k")["gap"]
    )
    own, other = (mean[side].mean().to_numpy() for side in (treated, ~treated))
    return AdoptionEffect(
        estimate, se, ci, float("nan"), float("nan"), float("nan"), int(treated.sum()),
        int((~treated).sum()), periods.size,
        path={"event_time": path.mean().index.to_numpy(), "gap": path.mean().to_numpy(),
              "n": path.size().to_numpy()},
        trajectories={"time": periods, "treated": own, "control": other,
                      "counterfactual": own - pd.DataFrame(gap[treated]).mean().to_numpy(),
                      "adoption": np.sort(first[treated]), "treated_units": mean.index[treated]})


def outcomes_for(table: ColumnTable, s: Setting, p: Policy) -> list[Variable]:
    """Every outcome this policy could have moved: neither its own column, nor another answer
    to the same question (leaving a farm job and taking one in trade), nor the number that
    defines the group (the age of the young), and not constant."""
    ids, r = table.units[p.unit], s.reading
    same = {p.column, *r.one_of.get(p.column, ()), *r.cut_from.get(p.column, ())}
    return [v for v in table.variables if v.source in s.outcomes and v.source not in same
            and moves_by_itself(ids, s, v.values, p)]


def left_out(table: ColumnTable, s: Setting, p: Policy, pairs: list[Pair]) -> list[str]:
    """What to say about units that no outcome could be judged with."""
    dates, parts, late = p.dates(table.units[p.unit], s.t), [], False
    mixed = _compared(dates, place_of_units(table, p, dates))
    for key, side, who in (("n_treated", np.isfinite(dates), "of its {} treated {} values"),
                           ("n_control", np.isinf(dates), "of the {} others")):
        n = int(side.sum())
        used = max((getattr(q, key) for q in pairs if np.isfinite(q.p_value)), default=n)
        late |= used < min(n, (side & mixed).sum())
        if used < n:
            parts.append(f"{n - used} {who.format(n, p.unit)}")
    why = [f"in values of {p.within} where all or none have it"] * (not mixed.all()) + [
        "with no outcome before or none after it had started somewhere"] * bool(late)
    return [f"{p.name}: left out {' and '.join(parts)}, {' or '.join(why)}"] if parts else []


def not_compared(
    s: Setting, policies: list[Policy], tried: Collection[tuple[str, str]]
) -> dict[str, dict[str, str]]:
    """Per policy the outcomes that :func:`outcomes_for` left out, and why."""
    out = {}
    for p in policies:
        same, who = (d.get(p.column, ()) for d in (s.reading.one_of, s.reading.cut_from))
        left = {y: "is another answer to the same question" if y in same else
                "says who belongs to the group" if y in who else
                "changes nowhere by itself, so there is nothing to compare with"
                for y in s.outcomes if y != p.column and (p.name, y) not in tried}
        if left:
            out[p.name] = left
    return out


def no_outcome_left(searched: dict) -> str:
    """The reason when no outcome can be compared at all, by the example of the first policy."""
    policy, outcomes = next(iter(searched["not_compared"].items()))
    return f"{policy} was taken up, but no outcome can show what it did: " + " ".join(
        next(iter(outcomes.items())))


def moves_by_itself(ids: np.ndarray, s: Setting, y: np.ndarray, p: Policy) -> bool:
    """Does the outcome change where no policy starts, and not by the same amount in all?

    If not, there is nothing to compare with. The area of a state never changes, age grows
    by one everywhere, and the years since the law are the law itself in other words.
    """
    free = np.all([q.on != 1 for q in s.reading.policies], axis=0) & (p.on == 0)
    for rows in (free, p.on == 0):
        ok = rows & (ids >= 0) & np.isfinite(y) & np.isfinite(s.t)
        Y = pd.DataFrame({"u": ids[ok], "t": s.t[ok], "y": y[ok]}).pivot_table(
            index="u", columns="t", values="y")
        seen = np.isfinite(Y.to_numpy())
        if (seen.sum(axis=1) >= 2).sum() >= 2 and seen.sum() >= sum(seen.shape):
            break  # with fewer values, a level per unit and per period fits all of them
    else:  # too little is left to tell, but it has to change somewhere
        return bool(pd.Series(y).groupby(np.where(ids >= 0, ids, np.nan)).nunique().max() > 1)
    rest, _ = _gaps(np.where(seen, Y, 0.0), seen, np.full(len(Y), np.inf), Y.columns.to_numpy())
    return bool(np.nanmax(np.abs(rest)) > 1e-8 * float(np.nanmax(np.abs(Y.to_numpy()))))


def _dose(df: pd.DataFrame, s: Setting, p: Policy, ids: np.ndarray) -> float:
    """How far the policy moved its own column: 1 for a law, less for partial take-up."""
    if p.trait or p.column == p.unit or p.column not in df:
        return 1.0  # a group that was tried, not a policy
    x = pd.to_numeric(df[p.column], errors="coerce").to_numpy(dtype=float)
    if p.column not in s.reading.take_up and set(np.unique(x[np.isfinite(x)])) <= {0.0, 1.0}:
        return 1.0
    changes, treated, _ = _changes(ids, s.t, p.on, x)
    return _mean(changes[treated])


def _mean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _changes(ids: np.ndarray, t: np.ndarray, on: np.ndarray, y: np.ndarray, place=None):
    """(change per unit, treated?, unit ids) for one outcome, net of the units without the policy
    (in the same ``place``)."""
    ok = (ids >= 0) & np.isfinite(t) & np.isfinite(on) & np.isfinite(y)
    d = pd.DataFrame({"u": ids[ok], "t": t[ok], "on": on[ok], "y": y[ok]})
    Y = d.pivot_table(index="u", columns="t", values="y", aggfunc="mean")
    first = d["t"].where(d["on"] == 1, np.inf).groupby(d["u"]).min().reindex(Y.index)
    first = first.to_numpy(dtype=float)
    has_before = (Y.notna().to_numpy() & (Y.columns.to_numpy() < first[:, None])).any(axis=1)
    keep = has_before | ~np.isfinite(first)
    if place is not None:  # where all or none have the policy nothing is compared
        place = pd.Series(place[ok]).groupby(d["u"]).first()[Y.index].to_numpy()
        keep &= _compared(first, place)
        place = place[keep]
    changes = unit_changes(Y.to_numpy()[keep], first[keep], Y.columns.to_numpy(dtype=float), place)
    return changes, np.isfinite(first[keep]), Y.index.to_numpy()[keep]


def _drift(f: Finding) -> Check:
    """Would the drift before the policy, had it gone on, explain the effect?"""
    e = f.evidence["adoption"]
    if not np.isfinite(e.drift):
        return Check("drift continued", None, "too few earlier periods to extend their trend")
    share = e.drift / e.estimate
    if share < 0.5:
        return Check("drift continued", True, "the trend before, continued, does not explain it")
    return Check("drift continued", False, f"the trend before, continued, would explain "
                 f"{min(share, 9.99):.0%} of it")


def _break_or_drift(f: Finding, date: str) -> Check:
    """Does a step at this date describe the gap better than a straight line does? Nobody recorded
    that anything happened, so there has to be a break: something that grows from the first period
    to the last has a date that looks most like one as well. The step has to be better by the
    factor that BIC asks for one more number, as its date was looked for."""
    e = f.evidence["adoption"]
    k, n, gap = e.path["event_time"], e.path["n"].astype(float), e.path["gap"]
    if (k < 0).sum() < 2:
        return Check("drift continued", None, "too few earlier periods to extend their trend")
    line = np.polyval(np.polyfit(k, gap, 1, w=np.sqrt(n)), k)
    step = np.where(k < 0, *(np.average(gap[m], weights=n[m]) for m in (k < 0, k >= 0)))
    left = [float((n * (gap - x) ** 2).sum()) for x in (step, line)]
    return findings._verdict(
        "drift continued", left[0], left[0] * k.size ** (1 / k.size) <= left[1],
        f"a break in {date} describes the gap better than a steady drift since the first period",
        "a steady drift since the first period describes the gap about as well as a break in "
        f"{date}", "too few earlier periods to extend their trend")


def _dates(s: Setting, t: Test) -> str:
    """When a group broke away, and until when if it came back."""
    if not np.isfinite(t.cutoff):
        return ""
    known = s.t[np.isfinite(s.t) & (s.t < t.end - 1e-9)] if t.kind == SPELL else np.zeros(0)
    ends = [s.when(t.cutoff), *([s.when(float(known.max()))] if known.size else [])]
    return " to ".join(dict.fromkeys(ends))


def _size(s: Setting, v: Variable, t: Test, e: Effect) -> dict:
    """The change in the words of its outcome; a change of slope counts per unit of time."""
    size = show_change(v, e.estimate, e.ci)
    if t.kind == "kink":
        size["effect_in"] += f" per {s.step}"
    return size


def _look_closely(table: ColumnTable, s: Setting, pairs: list[Pair]) -> None:
    """All checks for the pairs that moved; if none did, for the closest with a usable
    comparison."""
    tested = sorted((p for p in pairs if np.isfinite(p.p_value) and p.reason is None),
                    key=lambda p: p.p_value)
    moved = [p for p in tested if p.moved][:EXAMINED]
    for p in moved or tested[:CLOSEST]:
        if p.finding is None:
            p.finding = examine(p.table or table, p.test, p.rng)
            if p.source is not None:
                _retell(table, p)
            if p.test.design == "policy":
                p.finding.checks.append(_break_or_drift(p.finding, p.date) if p.policy == UNRECORDED
                                        else _drift(p.finding))
        if not np.isfinite(p.effect):
            for k, v in _size(s, table[p.test.target], p.test, p.finding.effect).items():
                setattr(p, k, v)
        words = {True: "passed", False: "FAILED", None: "not computable"}
        p.checks = "; ".join(f"{c.name}: {words[c.passed]}" for c in p.finding.checks)
        if not (moved or p.failed):
            break


# ---------------------------------------------------------------------------------------
# no policy column: which group left the common path?
# ---------------------------------------------------------------------------------------


def _guesses(df: pd.DataFrame, s: Setting, treatment: str | None) -> list[Policy]:
    """Every group from every date on: the search for tables with few periods.

    A region has good and bad years that all of its states share, so the gap between it and the
    others has to tell (``follows``), unless the column says who was treated.
    """
    periods = np.unique(s.t[np.isfinite(s.t)])
    unit = max(s.units, key=lambda u: df[u].nunique(), default=None)
    if unit is None or df[unit].nunique() < 6 or periods.size >= LONG:
        return []  # one of five units: chance alone reaches p = 0.1
    groups, known = [(c, 1) for c in s.reading.groups], df[unit].notna()
    for c in fixed_attributes(df, unit, [c for c in s.units if c != unit]) if not groups else []:
        sizes = df.groupby(c)[unit].nunique().sort_values(kind="stable")
        if sizes.size <= MAX_GROUPS:  # with two groups, either one shows the same gap
            groups += [(c, v) for v in sizes.index[: 1 if sizes.size == 2 else None]]
    return [Policy(f"{group_name(c, [v])} ({show_time(d)})", group_name(c, [v]), unit,
                   np.where(known, ((df[c] == v) & (s.t >= d)).astype(float), np.nan),
                   follows=None if c == treatment or names_arms(df[c]) else c, guessed=True)
            for c, v in groups for d in np.intersect1d(periods, s.t[known & (df[c] == v)])[1:]]


def _told_as(found: SweepResult, s: Setting, t) -> str | None:
    """Why a break is no answer of its own: the search tells it as a part of another change. A rise
    that ended again has two breaks, and a county shows what happened to its whole state."""
    if not t.q_value <= ALPHA or any(
            (m.group, m.target, m.kind) == (t.group, t.target, t.kind)
            for e in found.events for m in e.members):
        return None
    told = next((m for e in found.events for m in e.members if m.target == t.target), None)
    return None if told is None else f"a part of the change of {told.group} in {_dates(s, told)}"


def _breaks(df: pd.DataFrame, s: Setting, rng: np.random.Generator) -> tuple[ColumnTable, list]:
    """The sweep's search over all groups and dates, for the outcomes of this setting."""
    time = pd.Series(s.t) if not s.dated else pd.Series(
        [decimal_year_to_date(x) if np.isfinite(x) else pd.NaT for x in s.t])
    df = df.reset_index(drop=True)
    flags = [*s.reading.groups, *s.reading.answers]
    names = [c for c in s.units if c not in {*flags, "year"}]
    frame = pd.concat([time.rename("year"), df[names].astype(str).where(df[names].notna()),
                       df[flags].apply(pd.to_numeric, errors="coerce"),
                       df[[c for c in s.outcomes if c not in flags]]], axis=1)
    seen = build_table(frame, max_levels=MAX_STATES, min_level_rows=16)
    sides = {v.key: v.source for v in (*seen.of_kind("binary"), *seen.unit_flags)
             if v.source in {*names, *flags} and v.transform in ("level", "flag")}
    states = [g for g, source in sides.items() if df[source].nunique() <= MAX_UNITS]
    traits = [c for c in s.reading.groups if c in sides]  # a rare one was not kept
    sides = traits or states or list(sides)  # not 200 of 3,000 counties
    if not sides:
        return seen, []
    targets = [v.key for v in seen.variables if v.source in s.outcomes
               and v.kind != "time" and v.transform != "reported"]
    found = sweep(seen, rng=rng, designs=("did",), running=["year"], targets=targets,
                  groups=sides, fdr=ALPHA, max_findings=EXAMINED)
    who = pd.Series(np.arange(len(df))) if not s.units else df[
        max(s.units, key=lambda u: df[u].nunique())]
    pairs = []

    def add(t: Test, f: Finding | None, asked: bool, other: str | None = None) -> None:
        v, g = found.table[t.target], found.table[t.group]
        if v.source in s.reading.cut_from.get(g.source, ()):
            return
        n1, n0 = (who[g.values == side].nunique() for side in (1, 0))
        pairs.append(Pair(
            policy=UNRECORDED, group=t.group, unit=g.source, outcome=v.source,
            date=_dates(s, t), kind={"jump": "level", SPELL: "spell"}.get(t.kind, "trend"),
            judged_by="how much the gap moves at other dates",
            **({} if f is None else _size(s, v, t, f.effect)),
            p_value=t.p_value, corrected_p=t.q_value,
            reason=t.reason if isinstance(t.reason, str) else other, asked=asked,
            n_treated=n1, n_control=n0, finding=f, test=t, rng=rng.spawn(1)[0]))

    told: dict[tuple, list[Finding]] = {}  # a group may break twice, or together with others
    for f in found.findings:
        told.setdefault((f.test.group, f.test.target, f.test.kind), []).append(f)
    for t in found.tests.itertuples():
        if isinstance(t.group, str) and t.stage == "search" and not isinstance(t.between, tuple):
            first, *more = told.pop((t.group, t.target, t.kind), [None])
            add(Test(**{k: getattr(t, k) for k in COLUMNS}) if first is None else first.test,
                first, True, None if first is not None else _told_as(found, s, t))
            for f in more:
                add(f.test, f, False)
    for f in (f for more in told.values() for f in more):
        add(f.test, f, False)
    return found.table, pairs


# ---------------------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------------------


def _figure_data(table: ColumnTable, df: pd.DataFrame, s: Setting, p: Pair) -> dict:
    """Everything a figure of one pair needs, as plain arrays."""
    f, v = p.finding, table[p.test.target]
    out = {"table": table, "finding": f, "row": p.row(),
           "headline": f.headline, "sentence": f.sentence,
           "outcome": v.source, "outcome_scale": v.transform, "time": s.time, "unit": p.unit,
           "effect": f.effect.estimate, "ci": f.effect.ci,
           "checks": [(c.name, c.passed, c.detail) for c in f.checks]}
    e = f.evidence.get("adoption")
    if e is not None:
        tr = e.trajectories
        out |= {"times": tr["time"], "treated": tr["treated"], "expected": tr["counterfactual"],
                "comparison": tr["control"], "dates": tr["adoption"],
                "event_time": e.path["event_time"], "gap": e.path["gap"], "gap_n": e.path["n"],
                "reassigned_effects": e.placebo}
    elif f.evidence.get("alone"):  # nobody to compare with: what it did itself before
        own, c = steps_of(table, f, f.test), p.test.cutoff
        level, slope = f.evidence["lines"]["left"]
        expected = level + slope * (own.center - c)
        out |= {"times": own.center, "treated": own.y, "expected": expected,
                "comparison": np.full(own.y.size, np.nan), "dates": np.array([c]),
                "event_time": own.center - c, "gap": own.y - expected, "gap_n": own.weight,
                "reassigned_effects": f.evidence["placebo"]}
    else:
        g = f.evidence["series"]
        level = f.evidence["gap_line"][0]
        out |= {"times": g.center, "treated": g.treated, "expected": g.control + level,
                "comparison": g.control, "dates": np.array([p.test.cutoff]),
                "event_time": g.center - p.test.cutoff, "gap": g.difference - level,
                "gap_n": g.n_treated, "reassigned_effects": f.evidence["placebo"]}
    if p.source is not None:
        ids, within = pd.factorize(df[p.source.unit]), p.source.within
        changes, treated, who = _changes(ids[0], s.t, p.source.on, v.values,
                                         None if within is None else table.units[within])
        out["unit_effects"] = {"unit": [str(ids[1][i]) for i in who], "treated": treated,
                               "effect": changes}
    return out


def _asked(pairs: list[Pair]) -> int:
    return sum(p.asked for p in pairs)


def _key_numbers(p: Pair, n_pairs: int) -> dict:
    keys = ("policy", "group", "date", "outcome", "effect", "ci_low", "ci_high", "effect_in",
            "n_treated", "n_control")
    out = {k: getattr(p, k) for k in keys}
    if np.isfinite(p.dose) and p.dose != 1.0:
        out |= {"dose": p.dose, "effect_per_dose": p.effect / p.dose}
    return out | {"p_value": p.corrected_p, "n_pairs": n_pairs}


def _best(pairs: list[Pair]) -> Pair | None:
    """The pair to show: one that moved and stands, then one that moved, then the closest with
    a usable comparison."""
    shown = [p for p in pairs if p.finding is not None]
    tested = [p for p in shown if np.isfinite(p.p_value)]
    if tested or not shown:
        return min(tested, key=lambda p: p.rank, default=None)

    def clarity(p: Pair) -> float:
        e = p.finding.effect
        return abs(e.estimate) / e.se if e.se > 0 else np.inf

    return max(shown, key=clarity)


def _correct(pairs: list[Pair]) -> None:
    """Corrected p-values: Benjamini-Hochberg over all pairs of policy and outcome.

    Traits that share a date with a change for everybody ("women since the tax reform") make many
    candidates and are seldom the answer. They are corrected on their own, or a policy that the
    table records would be lost among them. Each of the two sides then gets half of the 5%.
    """
    sides = [[p for p in pairs if p.source.trait == trait] for trait in (False, True)]
    sides = [side for side in sides if any(np.isfinite(p.p_value) for p in side)]
    for side in sides:
        for p, q in zip(side, benjamini_hochberg(np.array([p.p_value for p in side])),
                        strict=True):
            p.corrected_p = float(np.minimum(1.0, q * len(sides)))
            p.reachable_p = min(1.0, p.reachable_p * len(side) * len(sides))


def _one_date_each(pairs: list[Pair]) -> None:
    """A group that broke away in one year looks different from the years around it on, too. Of
    the dates tried for a group, the one at which a step explains most of its gap counts; the
    others get a ``reason`` and are not looked at any more."""
    tried: dict[tuple, list[Pair]] = {}
    for p in pairs:
        if (p.policy == UNRECORDED or p.source.trait) and np.isfinite(p.fit):
            tried.setdefault((p.group, p.outcome), []).append(p)
    for same in tried.values():
        best = max(same, key=lambda p: p.fit)
        for p in same:
            if p is not best:
                p.reason = f"{p.group} broke away more clearly in {best.date}"


def _about_take_up(s: Setting, scans: list[dict]) -> str:
    """What became of the search for a change of take-up when it led to no policy."""
    tested = [r for r in scans if r.get("corrected_p") is not None]
    named = next((r for r in scans if "not_tested" in r), None)
    if not tested or named and min(r["corrected_p"] for r in tested) > ALPHA:
        return "" if named is None else (
            f"take-up of {named['column']} changed in {named['group']} in "
            f"{s.when(named['date'])}, but this is named, not tested ({named['not_tested']}), and ")
    r = min(tested, key=lambda r: r["corrected_p"])
    p = f"corrected p = {r['corrected_p']:.2g}"
    if r["corrected_p"] > ALPHA:
        return (f"no group's take-up of {any_of([r['column'] for r in tested])} changed unlike "
                f"that of the others ({p} at best), and ")
    return (f"take-up of {r['column']} changed in {r['group']} in {s.when(r['date'])} ({p}), but "
            + ("it had moved there before" if r["quiet_before"] is False else
               "the make-up of that group changed as well") + ", and ")


def _verdict(
    s: Setting, pairs: list[Pair], best: Pair | None, searched: dict
) -> tuple[str, str]:
    r, scans = s.reading, searched["take_up_scans"]
    policies = [p for p in pairs if p.policy != UNRECORDED]
    about = _about_take_up(s, scans)
    if r.everyone:
        c, d = next(iter(r.everyone.items()))
        about += (f"{c} changes for everybody at once in {s.when(d)}, so there is no comparison "
                  "group, and ")
    nobody = about or "no column records a policy that some units took up, and "
    if best is None:
        if not pairs and searched.get("not_compared"):
            return "inconclusive", no_outcome_left(searched)
        why = next((p.reason for p in pairs if p.reason), None)
        if policies and why is not None:
            return "inconclusive", f"no pair of policy and outcome could be tested: {why}"
        return "inconclusive", nobody + (
            "the table is too short or too small to search for a group that broke away"
            if s.units or r.groups else "no column names groups that could be compared")
    n = _asked(pairs)
    tried = "1 pair tried" if n == 1 else f"{n} pairs tried"
    if not np.isfinite(best.p_value):
        several = f" This is the clearest of {tried}." if n > 1 else ""
        unknown = "" if policies else (
            f" Nothing in the table says that anything happened to {best.group} then. If it is the "
            "treated group, declare it as the treatment.")
        return "inconclusive", (
            f"{best.finding.sentence} But {best.finding.checks[0].detail}.{unknown}{several}")
    p = f"corrected p = {best.corrected_p:.2g}, {tried}"
    p_at_best = f"corrected p = {best.corrected_p:.2g} at best, {tried}"
    hopeless = all(q.reachable_p > ALPHA for q in policies or pairs if np.isfinite(q.p_value))
    too_few = (f"with so few units and {tried}, chance alone reaches p = {best.reachable_p:.2g}, "
               "whatever the policy did")
    if best.source is not None and best.source.follows is not None:
        too_few = (f"with so few periods and {tried}, even a very clear change would leave "
                   f"p = {best.reachable_p:.2g}")
    if best.moved and not best.failed:
        found = f"{best.finding.sentence} ({p})"
        if best.alone:
            return "inconclusive", found
        alike = next((c for c in best.finding.checks if c.name == "parallel before"), None)
        if alike is None or alike.passed is not None:
            return "credible", found if policies else (
                f"{found}. The table does not say what happened there at that time.")
        if policies:
            return "credible", f"{found}, but {alike.detail}"
        return "inconclusive", (
            f"{found}. But nothing in the table says that anything happened to {best.group} then, "
            f"and there are {alike.detail}. If it is the treated group, declare it as the "
            "treatment.")
    if best.moved:
        what = f"{best.outcome} moved with {best.policy} in {best.group}" if policies else (
            f"{best.outcome} of {best.group} left the path of the others in {best.date}")
        return "null", f"{what} ({p}), but {best.failed[0].detail}"
    if not policies:
        if hopeless:
            return "inconclusive", nobody + too_few
        return "inconclusive" if r.everyone else "null", (
            f"{about}no group's outcome left the path of the others ({p_at_best})")
    lead = f"{best.policy} starts in {best.n_treated} of {best.n_treated + best.n_control} units"
    lead += f" ({best.unit}, {best.date})"
    if best.source.follows is not None:
        lead = f"{best.policy} starts in {best.group} ({best.date})"
    if hopeless:
        return "inconclusive", f"{lead}: {too_few}"
    if best.failed:
        return "null", f"{lead}, but {best.failed[0].detail} ({p_at_best})"
    return "design", f"{lead}, but no outcome clearly moved ({p_at_best})"


def run_did(
    df: pd.DataFrame,
    intake: IntakeReport,
    declared: DeclaredInputs,
    plan: FamilyPlan,
    budget: dict | None,
    fam_rng: np.random.Generator,
    fam_dir: Path,
    artifacts: dict,
) -> FamilyResult:
    s = read_setting(df, intake, declared)
    diagnostics: dict = {"caveats": [FAMILIES["did"].caveat]}
    if s is None:
        return FamilyResult("did", "inconclusive", "no column tells the time",
                            diagnostics=diagnostics)
    df = df.assign(**s.reading.combined)
    diagnostics["caveats"] += s.reading.notes
    found, scans, notes = _searched_policies(df, s, declared, budget, fam_rng, fam_dir)
    diagnostics["caveats"] += notes
    r, policies = s.reading, [*s.reading.policies, *found]
    diagnostics |= {
        "time": s.time, "units": s.units, "columns": r.roles,
        "searched": {"policies": [p.name for p in policies], "outcomes": s.outcomes,
                     "changed_for_everybody": list(r.everyone), "take_up_scans": scans,
                     "not_scanned": [c for c in r.take_up
                                     if c not in {x["column"] for x in scans}]},
    }
    if not s.outcomes:
        return FamilyResult("did", "needs_input", NO_OUTCOME_REASON, diagnostics=diagnostics)
    pairs: list[Pair] = []
    guesses = [p for p in policies if p.guessed]
    if guesses:
        policies = []
    elif not policies:
        guesses = _guesses(df, s, declared.treatment)
    if policies or guesses:
        clean, caveats = separated(policies, df, s) if policies else (guesses, [])
        diagnostics["caveats"] += caveats
        table = setting_table(df, s, clean)
        for p in clean:
            mine = _pairs(table, df, s, p, fam_rng)
            pairs += mine
            diagnostics["caveats"] += left_out(table, s, p, mine) if policies else []
        diagnostics["searched"]["not_compared"] = not_compared(
            s, policies, {(p.policy, p.outcome) for p in pairs})
        if guesses:
            tried = {p.name: group_name(p.column, [1]) if p.column in df else p.column
                     for p in guesses}
            for p in pairs:
                p.group, p.policy = tried[p.policy], UNRECORDED
        _correct(pairs)
        _one_date_each(pairs)
    else:
        table, pairs = _breaks(df, s, fam_rng)
    if pairs:
        _look_closely(table, s, pairs)
        other_way = mirrored(table, [p for p in pairs if p.moved and p.source is not None],
                             lambda p: replace(p.test, group=p.source.column))
        for p in pairs:
            p.mirrored = id(p) in other_way
    best = _best(pairs)
    status, reason = _verdict(s, pairs, best, diagnostics["searched"])
    pairs.sort(key=lambda p: (not np.isfinite(p.p_value), p.p_value))
    diagnostics["searched"]["n_pairs"] = n_pairs = _asked(pairs)
    diagnostics["pairs"] = [p.row() for p in pairs[:SHOWN]]
    if best is None:
        told = next((p for p in pairs if np.isfinite(p.effect)), None)
        return FamilyResult("did", status, reason, diagnostics=diagnostics,
                            key_numbers={} if told is None else _key_numbers(told, n_pairs))
    diagnostics["checks"] = {c.name: {"passed": c.passed, "detail": c.detail}
                             for c in best.finding.checks}
    shown = sorted((p for p in pairs if p.finding is not None),
                   key=lambda p: (p is not best, *p.rank))[:EXAMINED]
    artifacts.update(leads=[_figure_data(table, df, s, p) for p in shown],
                     pairs=diagnostics["pairs"])
    return FamilyResult("did", status, reason, key_numbers=_key_numbers(best, n_pairs),
                        diagnostics=diagnostics)
