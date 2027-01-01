"""Reading a file as a table, whichever program wrote it.

A file from a German Excel has semicolons between the cells, one from a statistical office
has titles above the header, one for Stata has words behind its numbers. Read as an ordinary
CSV file, the first is a single column, and nothing in it can be found.
"""

from __future__ import annotations

import csv
import gzip
import statistics
import zipfile
from pathlib import Path

import pandas as pd

HEAD = 50_000  # bytes at the start of a file that show how it is laid out


def _head(path: Path) -> bytes:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
            return f.read(HEAD)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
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


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or another text file with one row per line, also compressed (.gz, .zip), an
    Excel (.xlsx), a Stata (.dta) or a Parquet file; ValueError when it is none of these."""
    path = Path(path)
    other = {".parquet": pd.read_parquet, ".xlsx": pd.read_excel, ".dta": pd.read_stata}
    if path.suffix in other:
        return other[path.suffix](path)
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
