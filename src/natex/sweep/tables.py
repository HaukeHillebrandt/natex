"""Finding and reading the tables to sweep: files, folders, or a plan.

A plan is a JSON list with one entry per table. Only ``file`` is required (a path
relative to the plan); every other key says something about the table that the
data cannot: ``name``, ``about`` (one sentence for the report), ``rows`` (what a
row is, in the plural), ``units`` (what the columns are when each of them is one state,
firm, ...), ``ignore``, ``at`` (cutoffs known in advance), and the
restrictions ``running``, ``targets``, ``groups`` and ``designs``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SUFFIXES = (".csv", ".tsv", ".csv.gz", ".tsv.gz", ".csv.zip", ".parquet", ".xlsx")
PLAN_KEYS = ("about", "rows", "units", "ignore", "at", "running", "targets", "groups", "designs")


@dataclass
class TableFile:
    """One table to sweep, with what is known about it beyond the data."""

    path: Path
    name: str
    options: dict = field(default_factory=dict)  # keyword arguments of ``sweep``


def _separator(path: Path, encoding: str) -> str:
    if path.name.endswith((".tsv", ".tsv.gz")):
        return "\t"
    if path.suffix in (".gz", ".zip"):
        return ","
    with path.open(encoding=encoding, newline="") as f:
        head = f.read(20_000)
    first = head.splitlines()[0] if head.strip() else ""
    if "," in first and not (";" in first or "\t" in first):
        return ","
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV, TSV, Parquet or Excel file; raise ValueError when it is not a table."""
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".xlsx":
        return pd.read_excel(path)
    for encoding in ("utf-8-sig", "latin-1"):  # latin-1 accepts every byte
        try:
            return pd.read_csv(path, sep=_separator(path, encoding), encoding=encoding,
                               low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}")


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
