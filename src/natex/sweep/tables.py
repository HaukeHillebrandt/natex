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

from natex.data.files import read_table
from natex.data.parse import plain_columns
from natex.data.shape import longer, stacked

SUFFIXES = (".csv", ".tsv", ".csv.gz", ".tsv.gz", ".csv.zip", ".parquet", ".xlsx", ".dta")
PLAN_KEYS = ("about", "rows", "units", "ignore", "at", "assigned", "running", "targets", "groups",
             "designs")


@dataclass
class TableFile:
    """One table to sweep, with what is known about it beyond the data."""

    path: Path
    name: str
    options: dict = field(default_factory=dict)  # keyword arguments of ``sweep``


def _from_plan(path: Path) -> list[TableFile]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path.name}: a plan is a JSON list with one entry per table")
    out = []
    for e in entries:
        if not isinstance(e, dict) or "file" not in e:
            raise ValueError(f"{path.name}: every entry needs a 'file'")
        unknown = set(e) - {"file", "name", *PLAN_KEYS}
        if unknown:
            raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}; "
                             f"known: {['file', 'name', *PLAN_KEYS]}")
        options = {k: e[k] for k in PLAN_KEYS if k in e}
        if "at" in options:
            options["at"] = [(a[0], a[1], a[2] if len(a) > 2 else None) for a in options["at"]]
        file = path.parent / e["file"]
        out.append(TableFile(file, e.get("name", file.name), options))
    return out


def find_tables(paths: Sequence[str | Path]) -> list[TableFile]:
    """The tables behind ``paths``: files as they are, folders searched, plans followed."""
    out: list[TableFile] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(q for q in p.rglob("*") if q.is_file() and q.name.endswith(SUFFIXES))
            out += [TableFile(q, str(q.relative_to(p)) if q.parent != p else q.name)
                    for q in found]
        elif not p.is_file():
            raise ValueError(f"no such file or folder: {p}")
        elif p.suffix == ".json":
            out += _from_plan(p)
        else:
            out.append(TableFile(p, p.name))
    return out


_MORE = re.compile(r"\s*[<>=\u2264\u2265+]| within | is reported$")  # "town = Ash", "effort within model"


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
        turned = longer(df)[0] if units is None else stacked(df, units)
    except (OSError, ValueError, ImportError):
        return None
    return {*df.columns, *turned.columns}
