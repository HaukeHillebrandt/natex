"""The report of a sweep: every finding opens with its figure, then one short paragraph.

``sweep_page`` draws the figures and describes the results as the plain dictionary
that :mod:`natex.report.page` turns into ``report.html`` and ``report.md``. The
checks behind each finding, and an account of everything that was asked, are one
click away. Each table also gets a folder with ``findings.json`` and ``tests.csv``.

Only numbers the sweep has already computed are written; nothing is refitted.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from natex.data.parse import decimal_year_to_date
from natex.report.page import write_page
from natex.sweep.corners import Made
from natex.sweep.figures import lead_figure, support_figure
from natex.sweep.findings import (
    FILLED,
    GRADES,
    NEAREST,
    NONE,
    RULE,
    SEARCHED,
    Finding,
    refuted,
)
from natex.sweep.per_unit import turning
from natex.sweep.refusals import NOTHING
from natex.sweep.runner import SweepResult
from natex.words import all_of, any_of, capitalized

GRADE_WORDS = {"strong": "Strong evidence", "moderate": "Moderate evidence",
               "weak": "Weak evidence"}
MISSING = {  # what a strong finding needs, when it is not there
    FILLED: "the table may have been filled in differently from then on",
    RULE: "nothing says why it should happen there",
    SEARCHED: "it may be luck among so many questions"}
OPEN = {  # the same, where an answer is only missing and not no
    "placebo groups": "there are too few other groups to rule out luck",
    NEAREST[0]: "it takes several steps, so no single date points to one cause",
    "sharp": "a gradual change would look much the same"}
NO_COMPARISON = {  # why the others do not show what would have happened, where there are others
    "did": "the gap was already drifting before", "exposure": "the gap was already drifting before",
    "waves": "nobody can see whether the groups moved alike before"}
CAUSAL_NOTE = ("“Strong” means that the break is real, abrupt and not explained by the usual "
               "artefacts. Whether it is causal rests on the assumption at the end of each "
               "paragraph, which no test can prove.")
EVERYTHING = (
    "Every column was tested against every date and every measured variable: does it jump or bend "
    "at any point, in all rows, inside one group, among the rows below or above some value of "
    "another column, or in one group compared with the others? Along time it may also be different "
    "for a while and then as before.")
ALSO = (  # what some tables have no questions about
    ("policies that switch on or off for some units", {"policy"}),
    ("dates from which an amount matters more or less", {"exposure"}),
    ("jumps in the number of rows", {"density", "arrivals"}))
KINDS = {  # what each design looks for
    "rd": "jumps and bends along a measured variable", "its": "jumps and bends along time",
    "within": "jumps and bends inside one group", "did": "groups that leave the others at a date",
    "corner": "jumps and bends among the rows below or above some value of another column",
    "subset": "units that change together", "policy": "policies that switch on for some units",
    "dose": "amounts that units change in "
            "steps", "density": "piles and jumps in the number of rows",
    "exposure": "dates from which an amount matters more or less",
    "arrivals": "changes in the number of new rows", "trial": "effects of what was assigned",
    "waves": "groups that change more than the others between two periods",
    "feast": "changes at feasts whose date moves"}


@dataclass
class _Entry:
    """One finding with everything the page needs."""

    result: SweepResult
    finding: Finding
    folder: str
    stem: str
    about: str  # empty when the paragraph before has already described the table
    lead: Path | None = None
    support: Path | None = None

    def describe(self, out: Path) -> dict:
        f = self.finding
        ran = [c for c in f.checks if c.passed is not None]
        ok = sum(bool(c.passed) for c in ran)
        return {
            "headline": f.headline,
            "paragraph": " ".join(s for s in (
                self.about, f.sentence, _how_exact(self.result, f), f.assumption) if s),
            "alt": f"{f.headline}. {f.sentence}",
            "grade": f.grade if f.test.clear else NONE,
            "table": self.result.name,
            "verdict": f"No clear change (p = {f.test.p_value:.2g})" if not f.test.clear else
            f"{'About the table' if f.news else GRADE_WORDS[f.grade]}: " + (
                f"{why} ({ok} of {len(ran)} checks passed)" if (why := _why_not_strong(f)) else
                f"{ok} of {len(ran)} checks passed"),
            "members": _members(f),
            "also": list(f.also),
            "checks": [[None if c.passed is None else bool(c.passed), c.name, c.detail]
                       for c in f.checks],
            "p": (f"p = {f.test.p_value:.2g} after accounting for every position tried; "
                  f"q = {f.test.q_value:.2g} after accounting for every question asked."),
            "figure": None if self.lead is None else self.lead.relative_to(out).as_posix(),
            "more": None if self.support is None else self.support.relative_to(out).as_posix(),
        }


def _why_not_strong(f: Finding) -> str:
    """What speaks against a finding, or is missing, in a few words; empty if it is strong."""
    if f.grade == "strong":
        return ""
    failed = [f"“{c.name}”" for c in f.checks if c.passed is False]
    missing = {c.name for c in f.checks if c.needed and not c.passed}
    why = [f"the check{'s' if len(failed) > 1 else ''} {all_of(failed)} failed"] if failed else []
    why += [words for name, words in MISSING.items() if name in missing]
    why += [OPEN.get(c.name, c.detail) for c in f.checks if c.needed and c.passed is None and
            c.name not in MISSING]
    if not f.comparison:
        why.append(NO_COMPARISON.get(f.test.design, "there is no comparison group"))
    if not any(c.passed for c in f.checks if c.name.startswith(("placebo", "held-out"))):
        why.append("nothing repeated the result")
    return "; ".join(why)


def _how_exact(r: SweepResult, f: Finding) -> str:
    """Where a break may lie that nobody named: "in 1941" can mean 1940 to 1947."""
    t = f.test
    if t.label is not None or np.isfinite(t.named) or t.running not in r.table or not (
            t.clear and t.design in ("rd", "within", "its", "did", "arrivals", "density")
            and t.kind in ("jump", "kink") and np.isfinite(t.cutoff_ci).all()):
        return ""
    if t.gap[0] <= t.cutoff_ci[0] and t.cutoff_ci[1] <= t.gap[1]:
        return ""  # between two neighbouring values: no table can be more exact
    v = r.table[t.running]
    days = v.transform == "date" and np.ptp(t.cutoff_ci) <= 2 / 12 and any(
        decimal_year_to_date(c).day != 1 for c in t.cutoff_ci)
    first, last = (v.place(c) if days else v.show(c) for c in t.cutoff_ci)
    what = "date" if v.kind == "time" else "point"
    return "" if first == last else \
        f"The {what} is not exact: it lies between {first} and {last} (95% interval)."


def _members(f: Finding) -> str | None:
    """Everybody in a group that the text calls by a few of its members, or by what they share."""
    names = f.test.moved if f.test.design != "corner" else ()
    if not names or len(names) == 1 or any_of(names, len(names)) in f.headline:
        return None
    return f"All {len(names)} members of this group: {', '.join(names[:-1])} and {names[-1]}."


def describe_table(r: SweepResult) -> str:
    """One sentence on the data: the description given, or one read off the columns."""
    if r.about:
        return r.about.strip()
    times = r.table.of_kind("time")
    span = ""
    if times:
        t = max(times, key=lambda v: v.n)
        first, last = (t.show(float(q)) for q in (np.nanmin(t.values), np.nanmax(t.values)))
        if first != last:
            span = f", from {first} to {last}"
    columns = {v.source for v in r.table.variables} | set(r.table.skipped)
    return (
        f"The table {r.name} has {r.table.n:,} {r.table.rows_are} and {len(columns)} columns{span}."
    )


def _slug(name: str) -> str:
    stem = re.sub(r"\.(csv|tsv|txt|tab|dat|parquet|xlsx|dta)(\.gz|\.zip)?$", "", name,
                  flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9_-]+", "-", stem).strip("-").lower()[:60] or "table"


def _folders(results: Sequence[SweepResult]) -> list[str]:
    out: list[str] = []
    for r in results:
        name, k = _slug(r.name), 2
        while name in out:
            name, k = f"{_slug(r.name)}-{k}", k + 1
        out.append(name)
    return out


def _rank(f: Finding) -> tuple[bool, int, float]:
    return not f.test.clear, GRADES.index(f.grade), f.test.p_value


def _doubted(f: Finding) -> bool:
    """A break that fails its checks. An answer of no has none that could fail, and news about the
    table is no break of the world that could hold up or not."""
    return f.grade == "weak" and f.test.clear and not _news(f)


def _news(f: Finding) -> bool:
    return f.news and not refuted(f)


def _entries(results: Sequence[SweepResult], folders: Sequence[str]) -> list[_Entry]:
    """Best table first, best finding first, and news about the tables after all others; the data
    are described once per table."""
    out: list[_Entry] = []
    held = [([f for f in r.findings if not _doubted(f)], r, d) for r, d in zip(results, folders)]
    held = [h for h in held if h[0]]
    for good, r, folder in sorted(held, key=lambda h: min((_news(f), *_rank(f)) for f in h[0])):
        for i, f in enumerate(sorted(good, key=lambda f: (_news(f), *_rank(f)))):
            out.append(_Entry(r, f, folder, f"{i + 1:02d}", "" if i else describe_table(r)))
    return sorted(out, key=lambda e: _news(e.finding))


def _doubtful(results: Sequence[SweepResult]) -> list[list[str]]:
    """[headline, what speaks against it] of the breaks that remain in doubt. Those that a check
    has settled are only counted: a smooth curve is no news. Where no check failed, the reason is
    that some could not be made."""
    several = len(results) > 1
    return [[f.headline + (f" ({r.name})" if several else ""),
             capitalized("; ".join([c.detail for c in f.checks if c.passed is False] or [
                 c.detail for c in f.checks if c.passed is None][:2]))]
            for r in results for f in sorted(r.findings, key=_rank)
            if _doubted(f) and not refuted(f)]


def _draw(args) -> tuple[Path | None, Path | None]:
    table, finding, folder, stem = args
    lead = lead_figure(table, finding, folder, f"{stem}_lead")
    support = support_figure(table, finding, folder, f"{stem}_support")
    return lead.png, None if support is None else support.png


def _draw_all(entries: list[_Entry], out: Path, workers: int) -> str | None:
    """Draw the figures; returns the reason when they cannot be drawn."""
    tasks = [(e.finding.table or e.result.table, e.finding, out / e.folder / "figures", e.stem)
             for e in entries]
    try:
        if workers <= 1 or len(tasks) < 3:
            drawn = [_draw(t) for t in tasks]
        else:
            with ProcessPoolExecutor(min(workers, len(tasks))) as pool:
                drawn = list(pool.map(_draw, tasks))
    except ImportError:
        return 'Figures need matplotlib: pip install "natex-discovery[plot]"'
    for e, (lead, support) in zip(entries, drawn):
        e.lead, e.support = lead, support
    return None


def _asked(r: SweepResult, everything: str) -> str:
    """What was looked for in a table: everything, unless the caller restricted the search."""
    if not r.only:
        return everything
    if "search" in r.only:
        return "Only the cutoffs and dates that were named in advance were tested."
    what = " and ".join(f"{KINDS.get(d, d)} ({d})" for d in r.only.get("designs", ())) or "breaks"
    what += "".join(f" {word} {any_of(r.only[k], 12)}" for k, word in (
        ("targets", "in"), ("running", "along"), ("groups", "that concern")) if k in r.only)
    return (f"Only {what} were looked for, because the search was restricted to this. What else "
            "changes at the same place was then looked up. A break elsewhere is not listed.")


def _untested(r: SweepResult, where: str = "") -> str:
    """Why a table gave no answer at all."""
    why = next((n.removeprefix(NOTHING) for n in r.notes if n.startswith(NOTHING)), None)
    return f"Nothing could be tested{where}{why or ': ' + '; '.join(r.remarks)}."


def _nothing(results: Sequence[SweepResult], weak: int, news: int) -> str:
    """What the page says without a finding. Only what was asked can stand out from chance or
    not."""
    mute = [r for r in results if not r.asked]
    if len(mute) == len(results):
        return _untested(*results) if len(results) == 1 else (
            "Nothing could be tested in any of these tables.")
    no = ("No break held up under the checks." if weak else
          "All that changes in these data is how the table was filled in." if news else
          "No break in these data stands out from chance.")
    return no + (f" Nothing could be tested in "
                 f"{any_of([r.name for r in mute], 12)}." if mute else "")


def _summary(results: Sequence[SweepResult], found: int, weak: int, news: int) -> str:
    if not any(r.asked for r in results):
        return "Nothing could be tested"
    tables = f" in {len(results)} tables" if len(results) > 1 else ""
    more = (f" · {news} about the table itself" if news else "") + (
        f" · {weak} more did not hold up" if weak else "")
    k = sum(len(r.findings) - len(r.found) for r in results)
    no = f" · {k} answer{' that says' if k == 1 else 's that say'} no" if k else ""
    return (f"{found} finding{'s' if found != 1 else ''}{tables}{more}{no} · "
            f"{sum(r.asked for r in results):,} questions asked")


def _how(results: Sequence[SweepResult], failed: dict[str, str]) -> list[str]:
    """Plain statements about what was asked and what was left out."""
    searched = {d for r in results if not r.only for d in r.tests.get("design", ())}
    also = [words for words, designs in ALSO if searched & designs]
    also = " and ".join([", ".join(also[:-1]), also[-1]] if also[1:] else also)
    everything = EVERYTHING + (f" {capitalized(also)} were searched too." if also else "")
    asked: dict[str, list[str]] = {}
    for r in results:
        if r.asked:
            asked.setdefault(_asked(r, everything), []).append(r.name)
    out = [what if len(asked) == 1 else f"{', '.join(names)}: {what}"
           for what, names in asked.items()]
    if asked:
        out += ["Each p-value accounts for having tried every position. Within each table the "
                "share of false alarms among the reported breaks is held at the chosen rate (5% by "
                "default).", CAUSAL_NOTE]
    gone = sum(refuted(f) for r in results for f in r.findings if _doubted(f))
    if gone:
        out.append(f"{gone} break{'s were' if gone > 1 else ' was'} refuted by a check that "
                   "settles it alone: a smooth curve fits as well, or the same happens where "
                   "nothing did, or the notes about the rows change there too. "
                   f"{'They are' if gone > 1 else 'It is'} only listed in findings.json.")
    quiet = [f"{r.name} ({r.asked:,} questions)" for r in results if r.asked and not r.found]
    if quiet:
        out.append(f"No break stood out from chance in {', '.join(quiet)}.")
    out += [_untested(r, f" in {r.name}") for r in results if not r.asked and len(results) > 1]
    return out + [f"{name} could not be used: {why}." for name, why in failed.items()]


def _account(r: SweepResult) -> list[str]:
    """What happened with one table: rules, notes (those of two columns are among them), unused
    columns."""
    out = [f"{c} follows a rule: it {turning(r.table, run, c, cuts)} at {run} = "
           f"{', '.join(r.table[run].show(x) for x in cuts)}"
           for (run, c), cuts in r.rules.items() if not isinstance(r.table[run], Made)]
    return out + r.notes + [f"{c}: not used, {why}" for c, why in r.table.skipped.items()]


def sweep_page(
    results: Sequence[SweepResult],
    out: str | Path,
    *,
    title: str | None = None,
    failed: dict[str, str] | None = None,
    figures: bool = True,
    workers: int = 1,
) -> dict:
    """Save the data, draw the figures below ``out`` and describe the page."""
    out = Path(out)
    folders = _folders(results)
    for r, folder in zip(results, folders):
        r.save(out / folder)
    entries, doubtful = _entries(results, folders), _doubtful(results)
    weak, news = (sum(how(f) for r in results for f in r.findings) for how in (_doubted, _news))
    missing = _draw_all(entries, out, workers) if figures else None
    if title is None:
        title = results[0].name if len(results) == 1 else "Breaks that look causal"
    return {
        "title": title,
        "summary": _summary(results, sum(e.finding.test.clear for e in entries) - news, weak, news),
        "note": missing,
        "findings": [e.describe(out) for e in entries if not _news(e.finding)],
        "news": [e.describe(out) for e in entries if _news(e.finding)],
        "nothing": _nothing(results, weak, news),
        "doubtful": doubtful,
        "how": _how(results, failed or {}),
        "accounts": [{"table": r.name, "lines": _account(r),
                      "text": f"{r.asked:,} questions, {r.count}" if r.asked else
                      "nothing could be tested"}
                     for r in results],
    }


def write_report(
    results: SweepResult | Sequence[SweepResult],
    out: str | Path,
    *,
    title: str | None = None,
    failed: dict[str, str] | None = None,
    figures: bool = True,
    workers: int = 1,
) -> Path:
    """Write ``report.html``, ``report.md``, the figures and the data; returns the page.

    ``failed`` names tables that could not be used, with the reason, so that the
    page says so. ``figures=False`` writes the words only.
    """
    results = [results] if isinstance(results, SweepResult) else list(results)
    return write_page(sweep_page(results, out, title=title, failed=failed, figures=figures,
                                 workers=workers), out)
