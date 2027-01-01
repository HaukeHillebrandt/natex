"""Reading a file as a table, whichever program wrote it.

A file from a German Excel has semicolons between the cells, one from a statistical office
has titles above the header, one for Stata has words behind its numbers. Read as an ordinary
CSV file, the first is a single column, and nothing in it can be found.
"""

from __future__ import annotations

import csv
import gzip
import statistics
import warnings
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import (
    comma_says,
    no_value,
    parse_dates,
    parse_numbers,
    read_value,
    unclear_point,
)
from natex.words import any_of

HEAD = 50_000  # bytes at the start of a file that show how it is laid out


def _head(path: Path) -> bytes:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
            return f.read(HEAD)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return f.read(HEAD)


def _reads(cell: str) -> bool:
    """Is this a number or a date?"""
    try:
        read_value(cell)
    except ValueError:
        return False
    return True


def _below_titles(rows: list[list[str]], size: int, prose: list[bool]) -> int:
    """The header where titles and sources can fill as many cells as it does.

    A title fills one cell, stands above an empty line, or is a sentence, with a blank after each
    comma (``prose``), and the line below it holds names: no numbers or dates in the columns that
    have them further down, and no "never" that comes again there.
    """
    filled = [sum(bool(cell.strip()) for cell in r) for r in rows]
    alone = [n == 1 and bool(r[0].strip()) for r, n in zip(rows, filled, strict=True)]
    body = [r for r in rows[len(rows) // 2:] if len(r) >= size][:40]
    told = []
    for c in range(min(size, 12)):
        cells = pd.Series([r[c] for r in body if not no_value(r[c])], dtype=object)
        if cells.size and (parse_dates(cells) is not None or parse_numbers(cells) is not None):
            told.append(c)

    def numbers(i: int) -> list[bool]:
        cells = [rows[i][c] for c in told] if len(rows[i]) >= size else []
        return [_reads(cell) for cell in cells if not no_value(cell)]

    def names(i: int) -> bool:
        words = {(c, cell) for c, cell in enumerate(rows[i]) if c in told}
        return not any(numbers(i)) and not any(words & set(enumerate(r)) for r in rows[i + 1:])

    first = next((i for i in range(len(rows)) if all(n := numbers(i)) and n and not (
        alone[i] and 0 in filled[i + 1:i + 2])), len(rows))  # "2020" above an empty line: a title
    above = [i for i in range(first) if filled[i]]
    if not above or first < len(rows) and above[-1] < first - 1 and all(alone[i] for i in above):
        return min(first, len(rows) - 1)  # no names at all, or "Country, 2001" below a title
    header = above[0]
    for i, after in zip(above, above[1:]):
        gap = after > i + 1
        if first == len(rows):  # only words: little tells a title from a name
            title = alone[i] and (gap or alone[after] or header > above[0])
        else:
            title = (gap or i == header and (alone[i] or prose[i])) and names(after)
        header = after if title else header
    return header


def _header(rows: list[list[str]], size: int, prose: list[bool]) -> int:
    """The first line of full length with more than half as many filled cells as most lines; a
    title or a source fills one or two. (R writes the names of the rows without a header, so a
    first line can be one cell short.)"""
    filled = [sum(bool(cell.strip()) for cell in r) for r in rows]
    usual = statistics.median([n for n in filled if n] or [0])
    found = next((i for i, (row, n) in enumerate(zip(rows, filled, strict=True))
                  if n > usual / 2 and len(row) >= size - (i == 0)), 0)
    return _below_titles(rows, size, prose) if size == 2 or prose[found] else found


def _layout(head: str) -> dict:
    """What separates the cells, and how many lines stand above the header (:func:`_header`).

    The separator gives the most lines the same number of cells; the comma comes last, because
    names and numbers can contain one.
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
            spaced = [sep == "," and ", " in line for line in lines]
            rare = len(rows) == len(lines) and 2 * sum(spaced) < len(lines)
            used = max((i for r in rows for i, cell in enumerate(r, 1) if cell.strip()), default=0)
            size = min(size, used)  # a line can end with separators that the header does not have
            header = _header(rows, size, spaced if rare else [False] * len(rows)) if size > 1 else 0
            best, layout = fit, {"sep": sep, "skiprows": header}
    return layout


def _all_columns(path: Path, **how) -> pd.DataFrame:
    """Every cell below a name. pandas takes cells beyond the last name for the names of the rows,
    and the first column with them, also where each line only ends with one more separator."""
    df = pd.read_csv(path, **how)
    if isinstance(df.index, pd.RangeIndex):
        return df
    if df.iloc[:, -1].isna().all():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)  # only empty cells are lost
            return pd.read_csv(path, index_col=False, **how)
    return df.reset_index(names=[f"Unnamed: {i}" for i in range(df.index.nlevels)])


def _points(df: pd.DataFrame, again: Callable[..., pd.DataFrame]) -> pd.DataFrame:
    """A German 1.231 is 1,231, but pandas takes the point for a decimal point.

    A decimal comma anywhere in the file settles it, for all its columns. So the cells in doubt
    are read ``again`` as they are written. Where nothing settles it, a note says so.
    """
    def thousandths(x: np.ndarray) -> bool:
        x = 1000 * x[~np.isnan(x)]
        return x.size > 0 and bool(np.all((np.abs(x) < 1e6) & (np.abs(x - np.round(x)) < 1e-6)))

    doubt = [c for c in df.columns if pd.api.types.is_float_dtype(df[c]) and thousandths(
        df[c].to_numpy(dtype=float))]
    said = comma_says(rest := df.drop(columns=doubt))
    if "decimals" not in said:  # else 45.000, which pandas takes for 45, is 45,000
        doubt = [c for c in doubt if (df[c] % 1 > 0).any()]
    cells = again(dtype=dict.fromkeys(doubt, str))[doubt] if doubt else df[[]]
    said |= comma_says(cells)
    if "groups" in said:
        return df
    if "decimals" in said:
        for c in [c for c in doubt if unclear_point(cells[c])]:
            df[c] = pd.to_numeric(cells[c].str.replace(".", "", regex=False))
        return df
    odd = {c: s for c, s in (*cells.items(), *rest.items()) if pd.api.types.is_string_dtype(s)
           and s.str.fullmatch(r"\D*[1-9]\d\d\D*").any() and unclear_point(s)}
    if odd:
        cell = next(x.strip() for x in next(iter(odd.values())).dropna() if "." in x)
        df.attrs["notes"] = [
            f"read as a number with decimals: {cell} in {any_of([' '.join(c.split()) for c in odd])}"
            ". Nothing in the file says whether a point marks decimals or stands between thousands. "
            "If it stands between thousands, take it out"]
    return df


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
            read = partial(_all_columns, path, encoding=encoding, low_memory=False,
                           skipinitialspace=True, **_layout(head.decode(encoding, errors="ignore")))
            df = _points(read(), read)
            return df.rename(columns=lambda name: " ".join(name.split()))  # "18-34\n(%)"
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}")
