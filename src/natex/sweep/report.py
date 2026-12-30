"""The report: every finding opens with its figure, then one short paragraph.

``report.html`` is one self-contained page (figures embedded, nothing loaded from
elsewhere); ``report.md`` is the same text with linked images. The checks behind
each finding, and an account of everything that was asked, are one click away.
Each table also gets a folder with ``findings.json`` and ``tests.csv``.

Only numbers the sweep has already computed are written; nothing is refitted.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

from natex.sweep.figures import lead_figure, support_figure
from natex.sweep.findings import GRADES, Finding, capitalized
from natex.sweep.runner import SweepResult

MARKS = {True: "✓", False: "✗", None: "–"}
GRADE_WORDS = {"strong": "Strong evidence", "moderate": "Moderate evidence",
               "weak": "Weak evidence"}
CAUSAL_NOTE = ("“Strong” means that the break is real, abrupt and not explained by the usual "
               "artefacts. Whether it is causal rests on the assumption at the end of each "
               "paragraph, which no test can prove.")

NOT_HELD = "Did not hold up"
NOT_HELD_NOTE = ("These breaks are too large to be chance, but they fail more than one of the checks "
                 "that tell an effect from an artefact.")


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

    @property
    def paragraph(self) -> str:
        return " ".join(s for s in (self.about, self.finding.paragraph) if s)

    @property
    def verdict(self) -> str:
        ran = [c for c in self.finding.checks if c.passed is not None]
        ok = sum(bool(c.passed) for c in ran)
        return f"{GRADE_WORDS[self.finding.grade]}: {ok} of {len(ran)} checks passed"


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
    return f"The table {r.name} has {r.table.n:,} {r.table.rows_are} and {len(columns)} columns{span}."


def _slug(name: str) -> str:
    stem = re.sub(r"\.(csv|tsv|parquet|xlsx)(\.gz|\.zip)?$", "", name, flags=re.IGNORECASE)
    return re.sub(r"[^A-Za-z0-9_-]+", "-", stem).strip("-").lower()[:60] or "table"


def _folders(results: Sequence[SweepResult]) -> list[str]:
    out: list[str] = []
    for r in results:
        name, k = _slug(r.name), 2
        while name in out:
            name, k = f"{_slug(r.name)}-{k}", k + 1
        out.append(name)
    return out


def _rank(f: Finding) -> tuple[int, float]:
    return GRADES.index(f.grade), f.test.p_value


def _entries(results: Sequence[SweepResult], folders: Sequence[str]) -> list[_Entry]:
    """Best table first, best finding first; the data are described once per table."""
    out: list[_Entry] = []
    held = [([f for f in r.findings if f.grade != "weak"], r, d) for r, d in zip(results, folders)]
    held = [h for h in held if h[0]]
    for good, r, folder in sorted(held, key=lambda h: min(map(_rank, h[0]))):
        for i, f in enumerate(sorted(good, key=_rank)):
            out.append(_Entry(r, f, folder, f"{i + 1:02d}", "" if i else describe_table(r)))
    return out


def _doubtful(results: Sequence[SweepResult]) -> list[tuple[str, str]]:
    """(headline, what speaks against it) of the breaks that fail the checks."""
    several = len(results) > 1
    return [(f.headline + (f" ({r.name})" if several else ""),
             "; ".join(c.detail for c in f.checks if c.passed is False))
            for r in results for f in sorted(r.findings, key=_rank) if f.grade == "weak"]


def _draw(args) -> tuple[Path | None, Path | None]:
    table, finding, folder, stem = args
    lead = lead_figure(table, finding, folder, f"{stem}_lead")
    support = support_figure(table, finding, folder, f"{stem}_support")
    return lead.png, None if support is None else support.png


def _draw_all(entries: list[_Entry], out: Path, workers: int) -> str | None:
    """Draw the figures; returns the reason when they cannot be drawn."""
    tasks = [(e.result.table, e.finding, out / e.folder / "figures", e.stem) for e in entries]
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


# ---------------------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------------------

_CSS = """
:root { --ink: #1b1b1b; --soft: #5c5f62; --line: #dedede; }
* { box-sizing: border-box; }
body { margin: 0; background: #fff; color: var(--ink);
       font: 1.0625rem/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 62rem; margin: 0 auto; padding: 1.25rem 1.25rem 4rem; }
header { display: flex; flex-wrap: wrap; gap: 0 1rem; align-items: baseline;
         margin-bottom: 1rem; }
h1 { font-size: 1.15rem; margin: 0; }
h2 { font-size: 1.15rem; margin: 3rem 0 .5rem; }
header p, .soft { color: var(--soft); margin: 0; font-size: .95rem; }
article { margin: 0 0 3.5rem; }
article + article { border-top: 1px solid var(--line); padding-top: 2rem; }
figure { margin: 0 0 .5rem; }
img { display: block; width: 100%; height: auto; }
article > p, section > p, section li { max-width: 44rem; }
article > p { margin: .5rem 0; }
details { margin: .5rem 0; font-size: .95rem; }
summary { cursor: pointer; color: var(--soft); }
summary:focus-visible, a:focus-visible { outline: 2px solid #0072B2; outline-offset: 2px; }
details > div { padding: .5rem 0 0 1rem; overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
td { padding: .2rem .9rem .2rem 0; vertical-align: top; }
td:first-child { width: 1.4rem; }
a { color: #005a8c; }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden;
                   clip-path: inset(50%); white-space: nowrap; }
@media print { details > div { display: block; } }
"""


def _image(path: Path, alt: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{escape(alt, quote=True)}">'


def _checks_html(e: _Entry) -> str:
    rows = "".join(
        f"<tr><td>{MARKS[c.passed]}</td><td>{escape(c.name)}</td><td>{escape(c.detail)}</td></tr>"
        for c in e.finding.checks)
    support = "" if e.support is None else (
        f"<figure>{_image(e.support, 'The same estimate elsewhere and with other windows')}"
        "</figure>")
    t = e.finding.test
    p = (f"p = {t.p_value:.2g} after accounting for every position tried; "
         f"q = {t.q_value:.2g} after accounting for every question asked.")
    return (f"<details><summary>{escape(e.verdict)}</summary><div>{support}"
            f"<table>{rows}</table><p class=\"soft\">{p}</p></div></details>")


def _article(e: _Entry, i: int) -> str:
    f = e.finding
    figure = "" if e.lead is None else f"<figure>{_image(e.lead, f'{f.headline}. {f.sentence}')}</figure>"
    shown = "" if e.lead is not None else " class=\"plain\""
    head = f'<h2{shown or " class=visually-hidden"} id="f{i}">{escape(f.headline)}</h2>'
    also = "".join(f"<li>{escape(a)}</li>" for a in f.also)
    also = f'<p class="soft">At the same point:</p><ul class="soft">{also}</ul>' if also else ""
    return (f"<article>{head}{figure}\n<p>{escape(e.paragraph)}</p>{also}{_checks_html(e)}"
            "</article>")


def _summary(results: Sequence[SweepResult], entries: list[_Entry]) -> str:
    n, k, doubtful = len(entries), len(results), len(_doubtful(results))
    hits = f"{n} finding{'s' if n != 1 else ''}" + (f" in {k} tables" if k > 1 else "")
    weak = f" · {doubtful} more did not hold up" if doubtful else ""
    return f"{hits}{weak} · {sum(r.asked for r in results):,} questions asked"


def _nothing(doubtful: list) -> str:
    return ("No break held up under the checks." if doubtful
            else "No break in these data stands out from chance.")


def _method(results: Sequence[SweepResult], failed: dict[str, str]) -> list[str]:
    """Plain statements about what was asked and what was left out."""
    out = [
        "Every column was tested against every date and every measured variable: does it jump or "
        "bend at any point, in all rows and in each group compared with the others? Policies "
        "that switch on for some units, and jumps in the number of rows, were searched too.",
        "Each p-value accounts for having tried every position. Within each table the share of "
        "false alarms among the reported breaks is held at the chosen rate (5% by default).",
        CAUSAL_NOTE,
    ]
    quiet = [f"{r.name} ({r.asked:,} questions)" for r in results if not r.findings]
    if quiet:
        out.append(f"No break stood out from chance in {', '.join(quiet)}.")
    out += [f"{name} could not be used: {why}." for name, why in failed.items()]
    return out


def _account(r: SweepResult) -> list[str]:
    """What happened with one table: rules, notes, unused columns."""
    out = [f"{c} follows a rule: it switches at {run} = "
           f"{', '.join(r.table[run].show(x) for x in cuts)}"
           for (run, c), cuts in r.rules.items()]
    out += r.notes
    out += [f"{c}: not used, {why}" for c, why in r.table.skipped.items()]
    return out


def _html(title: str, results, entries: list[_Entry], failed, missing: str | None) -> str:
    links = "".join(f'<li><a href="#f{i}">{escape(e.finding.headline)}</a> '
                    f'<span class="soft">{escape(e.result.name)}, {e.finding.grade}</span></li>'
                    for i, e in enumerate(entries))
    index = (f"<details><summary>All {len(entries)} findings at a glance</summary>"
             f"<div><ol>{links}</ol></div></details>") if len(entries) > 3 else ""
    body = "\n".join(_article(e, i) for i, e in enumerate(entries))
    doubtful = _doubtful(results)
    if not entries:
        body = f"<p>{_nothing(doubtful)}</p>"
    if doubtful:
        items = "".join(f"<li>{escape(h)}. <span class=\"soft\">{escape(capitalized(why))}.</span></li>"
                        for h, why in doubtful)
        body += (f"<section><h2>{NOT_HELD}</h2><p>{NOT_HELD_NOTE}</p><ul>{items}</ul></section>")
    method = "".join(f"<p>{escape(s)}</p>" for s in _method(results, failed))
    accounts = "".join(
        f"<details><summary>{escape(r.name)}: {r.asked:,} questions, {len(r.findings)} "
        f"findings</summary><div><ul>{''.join(f'<li>{escape(s)}</li>' for s in _account(r))}"
        "</ul></div></details>" for r in results)
    note = f'<p class="soft">{escape(missing)}</p>' if missing else ""
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_CSS}</style></head><body><main>"
        f"<header><h1>{escape(title)}</h1><p>{_summary(results, entries)}</p></header>{note}"
        f"{index}{body}<section><h2>How this was searched</h2>{method}{accounts}</section>"
        "</main></body></html>\n"
    )


def _markdown(title: str, results, entries: list[_Entry], failed, missing, out: Path) -> str:
    parts = [f"# {title}", _summary(results, entries).replace("·", "—")]
    if missing:
        parts.append(missing)
    for e in entries:
        f = e.finding
        if e.lead is None:
            parts.append(f"## {f.headline}")
        else:
            alt = f.headline.replace("[", "(").replace("]", ")")
            parts.append(f"![{alt}]({e.lead.relative_to(out).as_posix()})")
        parts.append(e.paragraph)
        if f.also:
            parts.append("At the same point: " + "; ".join(f.also) + ".")
        parts.append(f"{e.verdict}.\n\n" + "\n".join(
            f"- {MARKS[c.passed]} {c.name}: {c.detail}" for c in f.checks))
    doubtful = _doubtful(results)
    if not entries:
        parts.append(_nothing(doubtful))
    if doubtful:
        parts += [f"## {NOT_HELD}", NOT_HELD_NOTE,
                  "\n".join(f"- {h}. {capitalized(why)}." for h, why in doubtful)]
    parts.append("## How this was searched")
    parts += _method(results, failed)
    for r in results:
        lines = _account(r)
        if lines:
            parts.append(f"{r.name}:\n\n" + "\n".join(f"- {s}" for s in lines))
    return "\n\n".join(parts) + "\n"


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
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    folders = _folders(results)
    for r, folder in zip(results, folders):
        r.save(out / folder)
    entries = _entries(results, folders)
    missing = _draw_all(entries, out, workers) if figures else None
    if title is None:
        title = results[0].name if len(results) == 1 else "Breaks that look causal"
    page = out / "report.html"
    page.write_text(_html(title, results, entries, failed or {}, missing), encoding="utf-8")
    (out / "report.md").write_text(
        _markdown(title, results, entries, failed or {}, missing, out), encoding="utf-8")
    return page
