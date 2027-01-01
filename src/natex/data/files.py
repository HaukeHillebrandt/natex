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
import warnings
import zipfile
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from natex.data.parse import (
    comma_says,
    no_value,
    parse_dates,
    parse_numbers,
    unclear_point,
)
from natex.words import any_of

HEAD = 50_000  # bytes at the start of a file that show how it is laid out


def _head(path: Path) -> bytes:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as f:
            return f.read(HEAD)
    with (gzip.open if path.suffix.lower() == ".gz" else open)(path, "rb") as f:
        return f.read(HEAD)


def _letters(cell: str) -> str:
    return re.sub(r"[\W\d_]", "", cell)


def _reads(cell: str, units: Collection[str] = ()) -> bool:
    """Is this a number or a date? "2019 sales" is a name, but not in a column where sales are among
    the ``units``, which are the letters behind the other numbers."""
    s, unit = pd.Series([cell]), _letters(cell)
    return parse_dates(s) is not None or (
        parse_numbers(s) is not None and (len(unit) < 3 or unit in units))


def _with_numbers(rows: list[list[str]], size: int) -> list[int]:
    """Which of the first columns hold numbers or dates, going by the lower half of the rows."""
    body = [r for r in rows[len(rows) // 2:] if len(r) >= size][:40]
    told = []
    for c in range(min(size, 12)):
        cells = pd.Series([r[c] for r in body if not no_value(r[c])], dtype=object)
        if cells.size and (parse_dates(cells) is not None or parse_numbers(cells) is not None):
            told.append(c)
    return told


def _below_titles(rows: list[list[str]], size: int, prose: list[bool]) -> int:
    """The header where titles and sources can fill as many cells as it does.

    A title fills one cell, stands above an empty line, or is a sentence, with a blank after each
    comma (``prose``), and the line below it holds names: no numbers or dates in the columns that
    have them further down, and no "never" that comes again there.
    """
    filled = [sum(bool(cell.strip()) for cell in r) for r in rows]
    alone = [n == 1 and bool(r[0].strip()) for r, n in zip(rows, filled, strict=True)]
    told = _with_numbers(rows, size)
    units = {c: {_letters(r[c]) for r in rows[len(rows) // 2:] if len(r) >= size} for c in told}

    def numbers(i: int) -> list[bool]:
        cells = [(rows[i][c], units[c]) for c in told] if len(rows[i]) >= size else []
        return [_reads(*cell) for cell in cells if not no_value(cell[0])]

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


def _sheet_header(cells: pd.DataFrame) -> int | None:
    """The row with the names of the columns in a sheet of an Excel file, which has no header yet.
    None if the sheet holds no table, but remarks or a list of contents."""
    rows = [["" if pd.isna(x) else str(x) for x in r] for r in cells.itertuples(index=False)]
    filled = [n for r in rows if (n := sum(bool(cell.strip()) for cell in r))]
    if len(filled) < 3 or (usual := statistics.median(filled)) < 2 or (
            usual < 4 and not _with_numbers(rows, len(rows[0]))):
        return None
    return _header(rows, len(rows[0]), [False] * len(rows))


def _read_sheets(book: pd.ExcelFile) -> pd.DataFrame:
    """The first sheet that holds a table. A note names the other ones that do."""
    names = book.sheet_names
    header = {s: _sheet_header(book.parse(s, header=None, nrows=100)) for s in names}
    first, *more = [s for s in names if header[s] is not None] or names[:1]
    df = book.parse(first, skiprows=header[first] or 0).dropna(how="all").reset_index(drop=True)
    if more:
        others = "One more sheet holds a table and was" if len(more) == 1 else (
            f"{len(more)} more sheets hold tables and were")
        listed = ", ".join(more[:6]) + ", ..." * (len(more) > 6)
        df.attrs["notes"] = [f"read as one table: the sheet {first}. {others} not read: {listed}. "
                             "To look into another sheet, save it as a file of its own"]
    return df


def _blanks_between(lines: list[str]) -> bool:
    """Whether blanks separate the cells, as R writes a table: the same number of them in each line,
    a name for each or for all but the first, and numbers in the same places from line 2 on. Lines
    that are a date with an hour, "1 234" or "5 km" are one column, unless the names have quotes."""
    lines = [line.strip() for line in lines if line.strip()]
    names, *rows = csv.reader(lines, delimiter=" ", skipinitialspace=True) if lines else [[]]
    size = len(rows[0]) if len(rows) > 1 else 0
    unnamed = size - len(names)  # R leaves out the name of the names of the rows
    quotes = [line[0] == '"' for line in lines]
    if size < 2 or any(len(r) != size for r in rows) or unnamed not in (0, 1) or (
            len(names) == 1 and not all(quotes)):
        return False
    told, whole = [rows[0][c] for c in _with_numbers(rows, size)], pd.Series(lines[1:41])
    return bool(told) and all(_reads(cell) or no_value(cell) for cell in told) and (
        parse_dates(whole) is None and (quotes[0] or parse_numbers(whole) is None))


def _layout(head: str) -> dict:
    """What separates the cells, and how many lines stand above the header (:func:`_header`).

    The separator gives the most lines the same number of cells; the comma comes last, because
    names and numbers can contain one. Blanks are only tried when nothing else separates anything.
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
    return layout if best[0] or not _blanks_between(lines) else {"sep": r"\s+", "skiprows": 0}


def _tidy(name: object) -> object:
    """"18-34\\n(%)" on one line."""
    return " ".join(name.split()) if isinstance(name, str) else name


def _all_columns(path: Path, **how) -> pd.DataFrame:
    """Every cell below a name. pandas takes cells beyond the last name for the names of the rows,
    and the first column with them, also where each line only ends with one more separator."""
    df = pd.read_csv(path, **how)
    if df.index.equals(pd.RangeIndex(len(df))):
        return df
    if df.iloc[:, -1].isna().all():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.ParserWarning)  # only empty cells are lost
            return pd.read_csv(path, index_col=False, **how)
    return df.reset_index(names=[f"Unnamed: {i}" for i in range(df.index.nlevels)])


def _points(df: pd.DataFrame, again: Callable[..., pd.DataFrame]) -> pd.DataFrame:
    """A German 1.231 is 1,231, but pandas takes the point for a decimal point.

    A decimal comma anywhere in the file settles it for all its columns, if no other one has a
    decimal point. So the cells in doubt are read ``again`` as they are written. Where the file
    does not settle it, a note says so.
    """
    def thousandths(x: np.ndarray) -> bool:
        x = 1000 * x[~np.isnan(x)]
        small = x.size > 0 and np.abs(x).max() < 1e6  # and so none is infinite
        return bool(small and np.all(np.abs(x - np.round(x)) < 1e-6))

    doubt = [c for c in df.columns if pd.api.types.is_float_dtype(df[c]) and thousandths(
        df[c].to_numpy(dtype=float))]
    said = comma_says(rest := df.drop(columns=doubt))
    if "decimals" not in said:  # else 45.000, which pandas takes for 45, is 45,000
        if "groups" in said:
            return df
        doubt = [c for c in doubt if (df[c] % 1 > 0).any()]
    cells = again(dtype=dict.fromkeys(doubt, str))[doubt] if doubt else df[[]]
    said = (said | comma_says(cells)) & {"groups", "decimals"}
    if said == {"groups"}:
        return df
    if said == {"decimals"}:
        for c in [c for c in doubt if unclear_point(cells[c])]:
            df[c] = pd.to_numeric(cells[c].str.replace(".", "", regex=False))
        return df
    odd = {c: s for c, s in (*cells.items(), *rest.items()) if pd.api.types.is_string_dtype(s)
           and s.str.fullmatch(r"\D*[1-9]\d\d\D*").any() and unclear_point(s)}
    if odd:
        cell = next(x.strip() for x in next(iter(odd.values())).dropna() if "." in x)
        df.attrs["notes"] = [
            f"read as a number with decimals: {cell} in {any_of([_tidy(c) for c in odd])}. The "
            "file does not tell whether a point marks decimals or stands between thousands. If it "
            "stands between thousands, take it out"]
    return df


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
    try:
        if (kind := path.suffix.lower()) == ".xlsx":
            with pd.ExcelFile(path) as book:
                return _read_sheets(book).rename(columns=_tidy)
        if kind in (other := {".parquet": pd.read_parquet, ".dta": pd.read_stata}):
            return other[kind](path)
    except ImportError as exc:  # natex reads text files without openpyxl and pyarrow
        package = "openpyxl" if kind == ".xlsx" else "pyarrow"
        raise ImportError(f"{kind} files need the package {package}, which comes with "
                          "natex-discovery[files]") from exc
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
            df = _points(read(), read).rename(columns=_tidy)
            if df.shape[1] == 1:
                df.attrs["notes"] = [*df.attrs.get("notes", []), (
                    f"read as one column: {df.columns[0]}. If there are more, separate the cells "
                    "by commas, semicolons, tabs or bars")]
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path.name}")
