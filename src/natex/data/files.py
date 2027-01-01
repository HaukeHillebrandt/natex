"""Reading a file as a table, whichever program wrote it.

A file from a German Excel has semicolons between the cells, one from a statistical office
has titles above the header, one for Stata has words behind its numbers. Read as an ordinary
CSV file, the first is a single column, and nothing in it can be found.
"""

from __future__ import annotations

import csv
import gzip
import re
import statistics
import zipfile
from pathlib import Path

import pandas as pd

HEAD = 50_000  # bytes at the start of a file that show how it is laid out


def _head(path: Path) -> bytes:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
            return f.read(HEAD)
    with (gzip.open if path.suffix.lower() == ".gz" else open)(path, "rb") as f:
        return f.read(HEAD)


def _layout(head: str) -> dict:
    """What separates the cells, and how many lines stand above the header.

    The separator gives the most lines the same number of cells; the comma comes last, because
    names and numbers can contain one. The header is the first line of full length with more
    than half as many filled cells as most lines; a title or a source fills one or two. (R
    writes the names of the rows without a header, so a first line can be one cell short.)
    """
    lines = head.splitlines()
    lines = lines[:-1] if len(lines) > 1 and not head.endswith(("\n", "\r")) else lines
    best, layout = (False, 0.0), {"sep": ",", "skiprows": 0}
    for sep in "\t|;,":
        rows = list(csv.reader(lines, delimiter=sep, skipinitialspace=True))
        sizes = [len(r) for r in rows if r]
        size = statistics.mode(sizes) if sizes else 0
        fit = (size > 1, sizes.count(size) / max(len(sizes), 1))
        if fit > best:
            filled = [sum(bool(cell.strip()) for cell in r) for r in rows]
            usual = statistics.median([n for n in filled if n] or [0])
            header = next((i for i, (row, n) in enumerate(zip(rows, filled, strict=True))
                           if n > usual / 2 and len(row) >= size - (i == 0)), 0)
            best, layout = fit, {"sep": sep, "skiprows": header if size > 2 else 0}
    return layout


def separator(path: Path) -> str:
    """What separates the cells of a text file, or nothing if it is no table: notes and licences
    have commas too, but not as many in every line. A space stands for columns with spaces in
    between, which :func:`read_table` does not read."""
    try:
        head = _head(path)
    except OSError:
        return ""  # nobody asked for this file by name
    wide = head[:2] in (b"\xff\xfe", b"\xfe\xff")
    if b"\0" in head and not wide:
        return ""
    lines = [q for q in head.decode("utf-16" if wide else "latin-1", errors="ignore").splitlines()
             if q.strip()][:-1 if len(head) == HEAD else None]
    for sep in "\t|;, ":
        rows = csv.reader([re.sub(r"\s+", " ", q.strip()) for q in lines] if sep == " " else lines,
                          delimiter=sep, skipinitialspace=True)
        sizes = [len(r) for r in rows]
        size = statistics.mode(sizes) if sizes else 0
        # R writes the names of the rows without a header, so a first line can be one cell short
        if len(sizes) > 2 and size > 1 and sizes.count(size) >= 0.75 * len(sizes):
            return sep
    return ""


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or another text file with one row per line, also compressed (.gz, .zip), an
    Excel (.xlsx), a Stata (.dta) or a Parquet file; ValueError when it is none of these."""
    path = Path(path)
    other = {".parquet": pd.read_parquet, ".xlsx": pd.read_excel, ".dta": pd.read_stata}
    if (kind := path.suffix.lower()) in other:
        return other[kind](path)
    head = _head(path)
    wide = head[:2] in (b"\xff\xfe", b"\xfe\xff")  # Excel's "Unicode text"
    if b"\0" in head and not wide:
        raise ValueError(f"{path.name} is no text file. natex reads CSV and other text files, "
                         "Excel (.xlsx), Stata (.dta) and Parquet files")
    # latin-1 accepts every byte, but has no euro sign
    for encoding in ("utf-16",) if wide else ("utf-8-sig", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding, low_memory=False, skipinitialspace=True,
                             **_layout(head.decode(encoding, errors="ignore")))
            return df.rename(columns=lambda name: " ".join(name.split()))  # "18-34\n(%)"
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}")
