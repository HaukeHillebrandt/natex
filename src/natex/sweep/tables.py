"""Finding the tables to sweep: files, folders, or a plan.

A plan is a JSON list with one entry per table. Only ``file`` is required (a path
relative to the plan); every other key says something about the table that the
data cannot: ``name``, ``about`` (one sentence for the report), ``rows`` (what a
row is, in the plural), ``units`` (what the columns are when each of them is one state,
firm, ...), ``ignore``, ``at`` (cutoffs known in advance: ``["date", "2020-03-16", "lockdown"]``,
or ``["date", ["2020-03-16", "2020-05-31"], "lockdown"]`` for something that ended again),
``assigned`` (columns that somebody set, by lot or on purpose: ``"effort"`` or
``"effort within model"``), and the restrictions ``running``, ``targets``, ``groups`` and
``designs``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from natex.data.files import read_table, separator
from natex.data.parse import plain_columns
from natex.data.shape import by_quantity, longer, stacked

SUFFIXES = (".csv", ".tsv", ".csv.gz", ".tsv.gz", ".csv.zip", ".parquet", ".xlsx", ".dta")
TEXTS = (".txt", ".tab", ".dat")  # a table if there are several cells in every line
UNREAD = (".xls", ".xlsm", ".xlsb", ".ods", ".numbers", ".sav", ".por", ".sas7bdat", ".xpt", ".rds",
          ".rda", ".rdata", ".feather", ".dbf", ".sqlite", ".json", ".jsonl", ".zip", ".gz")
PLAN_KEYS = ("about", "rows", "units", "ignore", "at", "assigned", "running", "targets", "groups",
             "designs")


@dataclass
class TableFile:
    """One table to sweep, with what is known about it beyond the data."""

    path: Path
    name: str
    options: dict = field(default_factory=dict)  # keyword arguments of ``sweep``


def _options(entry: dict) -> dict:
    """What an entry of a plan says, as ``sweep`` takes it. A single word is a list of one, and so
    is a single cutoff. What is null or empty was not said."""
    out = {}
    for k in ("file", "name", *PLAN_KEYS):
        v = entry.get(k)
        if v is None or v == []:
            continue
        if k in ("file", "name", "about", "rows", "units"):
            need, fits = "a text", isinstance(v, str)
        elif k == "at":
            need = ('a list of cutoffs, each of them [column, value] or '
                    '[column, value, "what happened"]')
            v = [v] if isinstance(v, list) and v and isinstance(v[0], str) else v
            fits = isinstance(v, list) and all(
                isinstance(a, list) and len(a) in (2, 3) and isinstance(a[0], str) and
                a[1] is not None and not isinstance(a[-1] if len(a) > 2 else "", (list, dict))
                for a in v)
            v = [(a[0], a[1], str(a[2]) if len(a) > 2 and a[2] is not None else None)
                 for a in v] if fits else v
        else:
            need, v = "a list of names", [v] if isinstance(v, (str, int)) else v
            fits = isinstance(v, list) and all(isinstance(q, (str, int)) for q in v)
            v = [str(q) for q in v] if fits else v
        if not fits:
            raise ValueError(f'"{k}" has to be {need}')
        out[k] = v
    return out


def _from_plan(path: Path) -> list[TableFile]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: this is no valid JSON: {exc}") from None
    if not isinstance(entries, list):
        raise ValueError(f"{path.name}: a plan is a JSON list with one entry per table")
    out = []
    for e in entries:
        if not isinstance(e, dict) or e.get("file") is None:
            raise ValueError(f"{path.name}: every entry needs a 'file'")
        unknown = set(e) - {"file", "name", *PLAN_KEYS}
        if unknown:
            raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}; "
                             f"known: {['file', 'name', *PLAN_KEYS]}")
        try:
            options = _options(e)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {e['file']}: {exc}") from None
        file = path.parent / options.pop("file")
        out.append(TableFile(file, options.pop("name", file.name), options))
    return out


def find_tables(paths: Sequence[str | Path], out: str | Path | None = None) -> list[TableFile]:
    """The tables behind ``paths``: files as they are, folders searched, plans followed.

    What natex wrote is none of them: ``out`` is the folder into which it writes now."""
    tables: list[TableFile] = []
    for p in map(Path, paths):
        if p.is_dir():
            tables += [TableFile(q, str(q.relative_to(p))) for q in _sorted_out(p, out)[0]]
        elif not p.is_file():
            raise ValueError(f"no such file or folder: {p}")
        elif p.suffix.lower() == ".json":
            tables += _from_plan(p)
        else:
            tables.append(TableFile(p, p.name))
    return tables


def left_out(paths: Sequence[str | Path], out: str | Path | None = None) -> list[str]:
    """What else in the folders among ``paths`` may be a table, and why it is not searched."""
    return [q for p in map(Path, paths) if p.is_dir() for q in _sorted_out(p, out)[1]]


def _sorted_out(folder: Path, out: str | Path | None) -> tuple[list[Path], list[str]]:
    """(the tables in a folder, what may be one and is left out)"""
    tables, left = [], {}
    own = None if out is None else Path(out).resolve()
    if own is not None and (own == folder.resolve() or own in folder.resolve().parents):
        own = None  # the reports go to where the data are, or above them
    for q in sorted(q for q in folder.rglob("*") if q.is_file()):
        name, written = q.name.lower(), next((
            d for d in reversed(q.parents) if d.is_relative_to(folder) and (
                d.resolve() == own or _is_report(d))), None)
        if written is not None:
            why = "natex writes there" if written.resolve() == own else "written by natex"
            left[f"{folder if written == folder else written.relative_to(folder)} ({why})"] = None
        elif name.endswith(SUFFIXES) or name.endswith(TEXTS) and separator(q).strip(" "):
            tables.append(q)
        elif name.endswith(UNREAD):
            left[str(q.relative_to(folder))] = None
        elif name.endswith(TEXTS) and separator(q):
            left[f"{q.relative_to(folder)} (spaces between the cells)"] = None
    return tables, [*left]


def _is_report(folder: Path) -> bool:
    """Every table that was searched has a folder with these two."""
    return all((folder / name).is_file() for name in ("findings.json", "tests.csv"))


# "town = Ash", "effort within model"
_MORE = re.compile(r"\s*[<>=\u2264\u2265+]| within | is reported$")


def lacking(files: Sequence[TableFile], said: Mapping[str, Sequence[str]], units: str | None = None
            ) -> list[dict[str, list[str]]]:
    """What ``said`` names and a table does not have although another one does: for every table
    the names in each of the arguments of ``sweep``.

    A name that no table has is no matter of the table. It stays, and whoever reads it says so."""
    columns = [_columns(f, units) for f in files]
    has = [{k: [n for n in names if k in f.options or c is None or n in c or any(
                n.startswith(a) and _MORE.match(n[len(a):]) for a in c)]
            for k, names in said.items()} for f, c in zip(files, columns)]
    known = {k: {n for h, c in zip(has, columns) if c is not None for n in h[k]} for k in said}
    return [{k: gone for k, names in said.items()
             if (gone := [n for n in names if n in known[k] and n not in h[k]])} for h in has]


def column_of(name: str) -> str:
    """The column in "town = Ash", "income < 20000" and "effort within model"."""
    return _MORE.split(name, maxsplit=1)[0]


def _columns(f: TableFile, units: str | None) -> set[str] | None:
    """The names of the columns, before and after a wide table is turned; None if it cannot be
    read, which is said where it is searched."""
    try:
        df = plain_columns(read_table(f.path))
        units = f.options.get("units", units)
        turned = by_quantity(longer(df)[0])[0] if units is None else stacked(df, units)
    except (OSError, ValueError, ImportError):
        return None
    return {*df.columns, *turned.columns}
