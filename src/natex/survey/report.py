"""The survey's page: the findings of the search on top, then the verdict of every method.

``write_survey_report`` works from the plain dictionary that ``survey.json`` holds,
so a saved survey can be written again without the data. The page itself is made by
:mod:`natex.report.page`, the same for ``natex sweep`` and ``natex survey``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

from natex.report.page import write_page
from natex.survey.registry import FAMILIES, FAMILY_ORDER
from natex.words import capitalized, format_number

SURVEY_BANNER = "Automated search — verify before citing"
CHECKED = "check done"  # DEE has no design of its own
ONLY_METHODS = "only the individual methods were run"
MISSING = "—"
MAX_ROWS = 30  # per table on the page; the file of the family has them all

LABELS = {
    "credible": "credible",
    "design": "usable design, no clear effect",
    "null": "nothing found",
    "inconclusive": "could not tell",
    "needs_input": "needs your input",
    "skipped": "does not fit",
    "failed": "stopped with an error",
}
_NOT_SHOWN = ("caveats", "traceback", "effects_by_outcome")  # told elsewhere


def _text(v) -> str:
    """A value in words: 2012, 12,345, yes, 0.2 to 0.61, or a dash when there is none."""
    if v is None or v == "" or v == [] or v == {}:
        return MISSING
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return format_number(v) if math.isfinite(v) else MISSING
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return f"{_text(v[0])} to {_text(v[1])}"
        return ", ".join(map(_text, v))
    if isinstance(v, dict):
        return ", ".join(f"{_name(k)}: {_text(x)}" for k, x in v.items())
    return str(v)


def _name(key: object) -> str:
    return str(key).replace("_", " ")


def _nested(v) -> bool:
    return isinstance(v, dict) or isinstance(v, list) and any(isinstance(x, dict) for x in v)


def _table(title: str, rows: list[dict]) -> dict:
    """Records as a table; what a record itself lists is in the file of the family."""
    columns = [k for k in dict.fromkeys(k for r in rows for k in r)
               if not any(_nested(r.get(k)) for r in rows)]
    shown = [[_text(r.get(c)) for c in columns] for r in rows[:MAX_ROWS]]
    if len(rows) > MAX_ROWS:
        title = f"{title} (first {MAX_ROWS} of {len(rows)})"
    return {"title": capitalized(title), "columns": [_name(c) for c in columns], "rows": shown}


def _tables(diagnostics: dict) -> list[dict]:
    """Details that come as one record per design, outcome or cutoff."""
    out = []
    for key, v in diagnostics.items():
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            v = [{"": k, **x} for k, x in v.items()]
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            out.append(_table(_name(key), v))
    return out


def _decision(applicability: dict) -> Iterable[str]:
    """Why the method ran or not, when an analyst or its guidance had a say in it."""
    override = applicability.get("override")
    if isinstance(override, dict):
        did = "run it" if override.get("analyst_said") else "leave it out"
        rules = "yes" if override.get("heuristic_said") else "no"
        yield (f"The analyst decided to {did} although the rules said {rules}: "
               f"{override.get('reason') or 'no reason given'}.")
    if applicability.get("guidance_error"):
        yield f"The advice for this method could not be used: {applicability['guidance_error']}"


def _caveats(name: str, fam: dict) -> list[str]:
    """What a method cannot rule out; the first one holds for every result of it."""
    told = (fam.get("diagnostics") or {}).get("caveats")
    return [str(c) for c in told or ([FAMILIES[name].caveat] if name in FAMILIES else [])]


def _method(name: str, fam: dict) -> dict:
    known = FAMILIES.get(name)
    status = str(fam.get("status") or "failed")
    diagnostics = {k: v for k, v in (fam.get("diagnostics") or {}).items() if k not in _NOT_SHOWN}
    figures = [{"path": path, "caption": caption}
               for caption, path in (fam.get("figures") or {}).items()]
    ran = status not in ("skipped", "needs_input")
    notes = [*_decision(fam.get("applicability") or {}),
             *([fam["no_figure_reason"]] if ran and fam.get("no_figure_reason") else []),
             *_caveats(name, fam),
             *([f"All numbers: {fam['details_path']}"] if fam.get("details_path") else [])]
    return {
        "name": name,
        "title": known.title if known else name,
        "about": known.description if known else "",
        "status": status,
        "label": CHECKED if (name, status) == ("dee", "design") else LABELS.get(status, status),
        "reason": capitalized(str(fam.get("reason") or MISSING)),
        "figures": figures,
        "numbers": [[_name(k), _text(v)] for k, v in (fam.get("key_numbers") or {}).items()],
        "tables": _tables(diagnostics),
        "notes": notes,
        "error": str(fam.get("error") or ""),
    }


def _dataset_lines(result: dict) -> list[str]:
    data = result.get("dataset") or {}
    line = (f"{data.get('source') or 'The table'}: {_text(data.get('n_rows'))} rows, "
            f"{_text(data.get('n_cols'))} columns")
    if data.get("time_column"):
        line += f"; the time column is {data['time_column']}"
        if data.get("time_range"):
            line += f" ({' to '.join(map(str, data['time_range']))})"
    out = [line + "."]
    for title, pairs in (("Read as", data.get("read_as")),
                         ("The methods did not look along", data.get("not_searched_along"))):
        if pairs:
            out.append(f"{title}: " + "; ".join(f"{c}: {why}" for c, why in pairs.items()) + ".")
    out += [f"Prepared for the methods: {step}" for step in data.get("preparation") or []]
    out += [f"Advice that was not used: {why}" for why in data.get("advice_not_used") or []]
    return out + [str(n) for n in (result.get("coverage") or {}).get("notes") or []]


def _plain(m: dict) -> str:
    """The name of a method inside a sentence."""
    return m["title"][0].lower() + m["title"][1:]


def _found_by(m: dict, caveats: list[str], about: str | None, table: str) -> dict:
    """What a method found, told like a finding of the search: its figure, then one paragraph."""
    lead = m["figures"][0] if m["figures"] else {"caption": m["title"], "path": None}
    found = m["reason"].rstrip(".") + "."
    return {
        "headline": lead["caption"], "figure": lead["path"], "more": None,
        "alt": f"{lead['caption']}. {found}",
        "paragraph": " ".join(s for s in (about, found, *caveats[:1]) if s),
        "grade": m["label"], "table": table, "members": None, "also": [], "p": "",
        "checks": [[None, "not settled", c] for c in caveats[1:]],
        "verdict": f"Found by {_plain(m)}"}


def _put_methods_first(page: dict, result: dict) -> None:
    """Open the page with what the methods found when the search found nothing. It used to say
    that nothing stands out from chance, right above a method with a clear result."""
    able = [m for m in page["methods"] if m["name"] != "dee"]  # a check finds nothing itself
    found = [m for m in able if m["status"] == "credible"]
    if found:
        families = result["families"]
        page["findings"] = [_found_by(m, _caveats(m["name"], families[m["name"]] or {}),
                                      result.get("context"), page["title"]) for m in found]
        for m in found:
            m["on_top"] = True
        by = f"{len(found)} finding{'s'[:len(found) - 1]} by {' and '.join(map(_plain, found))}"
        first, _, rest = page["summary"].partition(" · ")
        page["summary"] = (
            f"{by}, none by the search · {rest}" if first == "0 findings" else
            f"{by} · {'the search could test nothing' if result.get('search') else ONLY_METHODS}")
    usable = [f"{m['title']} found a usable design: {m['reason'].rstrip('.')}."
              for m in able if m["status"] == "design"]
    if usable and (said := page.get("nothing")):
        page["nothing"] = " ".join([f"The search: {said[0].lower()}{said[1:]}", *usable])


def survey_page(result: dict) -> dict:
    """The page (see :mod:`natex.report.page`) for the content of ``survey.json``."""
    families = result.get("families") or {}
    names = [n for n in FAMILY_ORDER if n in families]
    names += [n for n in families if n not in FAMILY_ORDER]
    page = dict(result.get("search") or {
        "title": str((result.get("dataset") or {}).get("source") or "Survey"),
        "summary": capitalized(ONLY_METHODS), "findings": []})
    seed = "" if result.get("seed") is None else f", seed {result['seed']}"
    page["methods"] = [_method(n, families[n] or {}) for n in names]
    if not page["findings"]:
        _put_methods_first(page, result)
    page["summary"] = f"{page['summary']} · {SURVEY_BANNER}"
    page["how"] = [*page.get("how", []), *_dataset_lines(result)]
    page["run"] = (f"natex {result.get('natex_version') or ''}{seed}, "
                   f"{str(result.get('created') or '')[:10]}")
    return page


def write_survey_report(result: dict, folder: str | Path) -> Path:
    """Write ``report.html`` and ``report.md`` into ``folder``; returns the HTML file."""
    return write_page(survey_page(result), folder)
