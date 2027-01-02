"""The page every report shares: a finding opens with its figure, one short paragraph follows.

A page is a plain dictionary, so a saved result can be written again without the
data. :func:`write_page` makes ``report.html`` (one self-contained file, figures
embedded, nothing loaded from elsewhere) and ``report.md`` (the same text, figures
linked). Nothing is computed here.

``title``, ``summary``, ``note``    the head of the page
``findings``   dicts with ``headline``, ``paragraph``, ``alt``, ``grade``, ``table``,
               ``verdict``, ``members`` (everybody in a group whose name is shortened),
               ``also``, ``checks`` ([passed or None, name, detail]), ``p``,
               and the files ``figure`` and ``more`` (relative to the page, or None)
``nothing``    what to say when there are no findings
``news``       dicts like those of ``findings``, about the table and not about the world
``doubtful``   [headline, what speaks against it] of breaks that failed the checks
``methods``    one dict per method family: ``name``, ``title``, ``about``, ``status``,
               ``label``, ``reason``, ``figures`` ({path, caption}), ``numbers`` ([name,
               value]), ``tables`` ({title, columns, rows}), ``notes``, ``error``,
               and ``on_top`` when one of the findings above is its own
``how``        paragraphs on what was searched; ``accounts`` the details per table
``run``        version, seed and date
"""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

PASSED = {True: "✓", False: "✗", None: "–"}
# colour and sign of a verdict; the words beside them carry the meaning
VERDICTS = {
    "credible": ("#009E73", "✓"), "design": ("#0072B2", "◐"), "null": ("#8a8d91", "○"),
    "inconclusive": ("#8a8d91", "?"), "needs_input": ("#D55E00", "→"),
    "skipped": ("#8a8d91", "–"), "failed": ("#D55E00", "✗"),
}
NOT_HELD = "Did not hold up"
NOT_HELD_NOTE = ("Each of these breaks failed a check, or too few checks could confirm it. The "
                 "reason stands behind its headline.")
NEWS = "What the table itself does from some date on"
NEWS_NOTE = ("Here cells are filled in, or somebody knows what nobody knew before. First of all "
             "that says how the table was made: whoever keeps it may have begun to look something "
             "up, or the first thing came out that has an entry there. People may also have "
             "stopped to tell something, which is news. It is no evidence about the world by "
             "itself.")
METHODS = "What each method says"
HOW = "How this was searched"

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
h3 { font-size: 1rem; margin: 1.25rem 0 .25rem; }
header p, .soft { color: var(--soft); margin: 0; font-size: .95rem; }
article { margin: 0 0 3.5rem; }
article + article { border-top: 1px solid var(--line); padding-top: 2rem; }
figure { margin: 0 0 .5rem; }
figcaption { color: var(--soft); font-size: .95rem; }
img { display: block; width: 100%; height: auto; }
article > p, section > p, section li, details p { max-width: 44rem; }
article > p { margin: .5rem 0; }
details { margin: .5rem 0; font-size: .95rem; }
summary { cursor: pointer; color: var(--soft); }
summary:focus-visible, a:focus-visible { outline: 2px solid #0072B2; outline-offset: 2px; }
details > div { padding: .5rem 0 0 1rem; overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .2rem .9rem .2rem 0; vertical-align: top; text-align: left; }
th { color: var(--soft); font-weight: 600; }
.checks td:first-child { width: 1.4rem; }
.verdicts td { border-top: 1px solid var(--line); padding: .45rem .9rem .45rem 0; }
.verdicts td:nth-child(2) { white-space: nowrap; }
.scroll { overflow-x: auto; }
a { color: #005a8c; }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden;
                   clip-path: inset(50%); white-space: nowrap; }
@media print { details > div { display: block; } }
"""


def write_page(page: dict, folder: str | Path) -> Path:
    """Write ``report.html`` and ``report.md`` into ``folder``; returns the HTML file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(_markdown(page), encoding="utf-8")
    path = folder / "report.html"
    path.write_text(_html(page, folder), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------


def _figure(folder: Path, name: str | None, alt: str, caption: str = "") -> str:
    if name is None:
        return ""
    path = folder / name
    if not path.is_file():
        return f'<p class="soft">The figure {escape(name)} is missing.</p>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    below = f"<figcaption>{escape(caption)}</figcaption>" if caption else ""
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{escape(alt, quote=True)}">'
            f"{below}</figure>")


def _rows(rows: list, cell: str = "td") -> str:
    return "".join("<tr>" + "".join(f"<{cell}>{escape(str(c))}</{cell}>" for c in row) + "</tr>"
                   for row in rows)


def _article(f: dict, i: int, folder: Path) -> str:
    picture = _figure(folder, f["figure"], f["alt"])
    hidden = " class=visually-hidden" if f["figure"] else ""  # the figure carries the headline
    members = f'<p class="soft">{escape(f["members"])}</p>' if f.get("members") else ""
    also = "".join(f"<li>{escape(a)}</li>" for a in f["also"])
    also = f'<p class="soft">At the same point:</p><ul class="soft">{also}</ul>' if also else ""
    checks = _rows([[PASSED[ok], name, detail] for ok, name, detail in f["checks"]])
    more = _figure(folder, f["more"], "The same estimate elsewhere and with other windows")
    return (f'<article><h2{hidden} id="f{i}">{escape(f["headline"])}</h2>{picture}\n'
            f"<p>{escape(f['paragraph'])}</p>{members}{also}"
            f"<details><summary>{escape(f['verdict'])}</summary><div>{more}"
            f'<table class="checks">{checks}</table><p class="soft">{escape(f["p"])}</p></div>'
            "</details></article>")


def _method(m: dict, folder: Path) -> str:
    """The details of one method, open when it has something to show."""
    figures = "".join(_figure(folder, g["path"], g["caption"], g["caption"]) for g in m["figures"])
    tables = "".join(
        f'<h3>{escape(t["title"])}</h3><div class="scroll"><table>{_rows([t["columns"]], "th")}'
        f"{_rows(t['rows'])}</table></div>"
        for t in ([{"title": "Numbers", "columns": [], "rows": m["numbers"]}] if m["numbers"]
                  else []) + m["tables"])
    notes = "".join(f'<p class="soft">{escape(n)}</p>' for n in m["notes"])
    error = f"<p>Stopped with: {escape(m['error'])}</p>" if m["error"] else ""
    about = f"<p>{escape(m['about'])}</p>" if m["about"] else ""
    shown = " open" if m["status"] == "credible" and m["figures"] and not m.get("on_top") else ""
    return (f'<details id="{escape(m["name"], quote=True)}"{shown}><summary>{escape(m["title"])}'
            f"</summary><div>{figures}{about}{error}{tables}{notes}</div></details>")


def _methods(methods: list[dict], folder: Path) -> str:
    if not methods:
        return ""
    rows = ""
    for m in methods:
        colour, sign = VERDICTS.get(m["status"], ("#8a8d91", "?"))
        rows += (f'<tr><td><a href="#{escape(m["name"], quote=True)}">{escape(m["title"])}</a></td>'
                 f'<td><span aria-hidden="true" style="color:{colour}">{sign}</span> '
                 f"{escape(m['label'])}</td><td>{escape(m['reason'])}</td></tr>")
    return (f'<section><h2>{METHODS}</h2><div class="scroll"><table class="verdicts">'
            f"{_rows([['Method', 'Verdict', 'Why']], 'th')}{rows}</table></div>"
            f"{''.join(_method(m, folder) for m in methods)}</section>")


def _html(page: dict, folder: Path) -> str:
    findings, title = page["findings"], escape(page["title"])
    links = "".join(f'<li><a href="#f{i}">{escape(f["headline"])}</a> '
                    f'<span class="soft">{escape(f["table"])}, {escape(f["grade"])}</span></li>'
                    for i, f in enumerate(findings))
    index = (f"<details><summary>All {len(findings)} findings at a glance</summary>"
             f"<div><ol>{links}</ol></div></details>") if len(findings) > 3 else ""
    body = "\n".join(_article(f, i, folder) for i, f in enumerate(findings))
    if not findings:
        body = f"<p>{escape(page.get('nothing', ''))}</p>"
    if page.get("news"):
        body += f"<section><h2>{NEWS}</h2><p>{NEWS_NOTE}</p></section>" + "\n".join(
            _article(f, i, folder) for i, f in enumerate(page["news"], len(findings)))
    if page.get("doubtful"):
        items = "".join(f'<li>{escape(what)}. <span class="soft">{escape(why)}.</span></li>'
                        for what, why in page["doubtful"])
        body += f"<section><h2>{NOT_HELD}</h2><p>{NOT_HELD_NOTE}</p><ul>{items}</ul></section>"
    how = "".join(f"<p>{escape(s)}</p>" for s in page.get("how", []))
    how += "".join(
        f"<details><summary>{escape(a['table'])}: {escape(a['text'])}</summary><div><ul>"
        f"{''.join(f'<li>{escape(s)}</li>' for s in a['lines'])}</ul></div></details>"
        for a in page.get("accounts", []))
    if page.get("run"):
        how += f'<p class="soft">{escape(page["run"])}</p>'
    note = f'<p class="soft">{escape(page["note"])}</p>' if page.get("note") else ""
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{title}</title><style>{_CSS}</style></head><body><main>"
        f"<header><h1>{title}</h1><p>{escape(page['summary'])}</p></header>{note}"
        f"{index}{body}{_methods(page.get('methods', []), folder)}"
        f"<section><h2>{HOW}</h2>{how}</section></main></body></html>\n"
    )


# ---------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------


def _line(row: list) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |"


def _table(columns: list, rows: list) -> str:
    return "\n".join([_line(columns), "|" + "---|" * len(columns), *map(_line, rows)])


def _link(alt: str, path: str) -> str:
    return f"![{alt.replace('[', '(').replace(']', ')')}]({path})"


def _blocks(f: dict, level: str) -> list[str]:
    """One finding: its figure, the paragraph, what else happens there, and the checks."""
    out = [_link(f["headline"], f["figure"]) if f["figure"] else f"{level} {f['headline']}",
           f["paragraph"]]
    if f.get("members"):
        out.append(f["members"])
    if f["also"]:
        out.append("At the same point: " + "; ".join(f["also"]) + ".")
    return [*out, f"{f['verdict']}.\n\n" + "\n".join(
        f"- {PASSED[ok]} {name}: {detail}" for ok, name, detail in f["checks"])]


def _markdown(page: dict) -> str:
    parts = [f"# {page['title']}", page["summary"]]
    if page.get("note"):
        parts.append(page["note"])
    parts += [p for f in page["findings"] for p in _blocks(f, "##")]
    if not page["findings"]:
        parts.append(page.get("nothing", ""))
    if page.get("news"):
        parts += [f"## {NEWS}", NEWS_NOTE, *(p for f in page["news"] for p in _blocks(f, "###"))]
    if page.get("doubtful"):
        parts += [f"## {NOT_HELD}", NOT_HELD_NOTE,
                  "\n".join(f"- {what}. {why}." for what, why in page["doubtful"])]
    methods = page.get("methods", [])
    if methods:
        verdicts = [[m["title"], f"{VERDICTS.get(m['status'], ('', '?'))[1]} {m['label']}",
                     m["reason"]] for m in methods]
        parts += [f"## {METHODS}", _table(["Method", "Verdict", "Why"], verdicts)]
    for m in methods:
        details = [_link(g["caption"], g["path"]) for g in m["figures"]]
        details += [m["about"]] if m["about"] else []
        details += [f"Stopped with: {m['error']}"] if m["error"] else []
        details += [_table(["Number", "Value"], m["numbers"])] if m["numbers"] else []
        details += [f"{t['title']}:\n\n{_table(t['columns'], t['rows'])}" for t in m["tables"]]
        details += m["notes"]
        if details:
            parts += [f"### {m['title']}", *details]
    parts += [f"## {HOW}", *page.get("how", [])]
    parts += [f"{a['table']}: {a['text']}\n\n" + "\n".join(f"- {s}" for s in a["lines"])
              for a in page.get("accounts", []) if a["lines"]]
    if page.get("run"):
        parts.append(page["run"])
    return "\n\n".join(p for p in parts if p) + "\n"
