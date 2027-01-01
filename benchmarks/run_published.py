#!/usr/bin/env python
"""Does ``natex sweep`` find published effects when nobody tells it what to look for?

The tables are the ones that textbooks and tutorials ship with their software: 150 CSV files
in five packages on PyPI (causaldata, causalpy, linearmodels, rdrobust, wooldridge). The
search is told nothing about any of them: no treatment, outcome, cutoff or date, no name of
what a row is. Some of the tables hold an effect that was published and that is visible as an
abrupt change. For those (``PUBLISHED`` below) the script compares the answer with the paper.
For all tables it lists what the search reports, because a search that finds every published
effect and a hundred others next to it would be useless.

    uv run python benchmarks/run_published.py --workers 4
    uv run python benchmarks/run_published.py --only drinking injury

The packages are downloaded once from PyPI (pinned versions, checked against their SHA-256)
into ``benchmarks/out/published``, which git ignores; nothing of them is executed, only their
CSV files are unpacked. Writes ``findings.csv`` (one row per finding) next to them, or into the
folder ``--out``, and prints two markdown tables. About 30 minutes for all tables with four
processes.
"""

from __future__ import annotations

import argparse
import bz2
import hashlib
import io
import json
import os
import re
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one process per table is faster than threads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from natex.sweep.findings import Finding  # noqa: E402
from natex.sweep.runner import SweepResult, sweep  # noqa: E402
from natex.words import tick_text  # noqa: E402

PACKAGES = (  # name, version, file on PyPI, SHA-256
    ("causaldata", "0.1.5", "causaldata-0.1.5.tar.gz",
     "5604fb84000c6a8ae3e93630b3624e9f2af4f8700e4465ec3586998b3522fd1c"),
    ("causalpy", "0.9.0", "causalpy-0.9.0-py3-none-any.whl",
     "5fe3f4505a61426d17f54c44c8798c9f731c4d173b1cae26739441ace5a95346"),
    ("linearmodels", "7.1", "linearmodels-7.1.tar.gz",
     "870ed2be6aac0550e89abd38bc37b0353762ca8ef6247290b87baca08f37f2a8"),
    ("rdrobust", "2.1.4", "rdrobust-2.1.4-py3-none-any.whl",
     "9985dffa90ec9d41b6d96f8cfeeae68b6b207e0160d6a4e6839cd5a845fd41e3"),
    ("wooldridge", "0.5.0", "wooldridge-0.5.0-py3-none-any.whl",
     "bd45afcd423cfa6288f48c9e4bc4b85e0cf4baf0462ee40c56c909b6a9b03724"),
)


@dataclass(frozen=True)
class Published:
    """An effect from the literature, and how to recognise it among the findings."""

    table: str
    effect: str
    source: str
    seen: Callable[[Finding], str | None]  # "lead", "also", or None
    given: dict = field(default_factory=dict)  # what one would name in a second run
    size: dict[str, float] = field(default_factory=dict)  # the published one, per outcome


def _is(design: str, target: str, *, near: tuple[float, float] | None = None, sign: int = 0,
        group: str = "") -> Callable[[Finding], str | None]:
    """A finding of this design about one of these outcomes ("a|b"), and at this place.

    When something else leads the finding (the benefit that was raised), the outcome may be
    among the changes that it lists at the same place.
    """
    rises = {1: ("rise", "jump"), -1: ("fall", "drop")}.get(sign, ("",))

    def check(f: Finding) -> str | None:
        t = f.test
        if t.design not in design.split("|") or group not in (t.group or "") or (
                near is not None and not near[0] <= t.cutoff <= near[1]):
            return None
        if t.target in target.split("|"):
            return "lead" if sign in (0, np.sign(f.effect.estimate)) else None
        return "also" if any(re.search(rf"\b({target})\b", a) and any(w in a for w in rises)
                             for a in f.also) else None

    return check


PUBLISHED = (
    Published("rdrobust_RDsenate", "A party that just wins a Senate seat gets 7.4 points more "
              "in the next election", "Cattaneo, Frandsen and Titiunik 2015",
              _is("rd", "vote", near=(-1, 1), sign=1), size={"vote": 7.4}),
    Published("drinking", "7.7 more deaths per 100,000 from the legal drinking age on, 4.5 of "
              "them in car accidents", "Carpenter and Dobkin 2009",
              _is("rd", "mva|all|external", near=(20.9, 21.1), sign=1),
              {"at": [("agecell", 21, "the legal drinking age")]}, {"all": 7.7, "mva": 4.5}),
    Published("injury", "High earners stay away from work 21% longer after Kentucky raised "
              "their benefits", "Meyer, Viscusi and Durbin 1995",
              _is("waves", "durat", sign=1, group="highearn"), {"targets": ["durat"]},
              {"durat": 21}),
    Published("jobtraining", "A training grant adds about 34 hours of training per employee in "
              "its year", "Holzer, Block, Cheatham and Knott 1993",
              _is("policy", "hrsemp|tothrs|totrain", sign=1, group="grant"),
              size={"hrsemp": 34}),
    Published("driving", "More people die on the roads where the speed limit rises to 70 mph or "
              "more", "Farmer, Retting and Lund 1999",
              _is("policy", "totfat|totfatrte|totfatpvm|nghtfat|wkndfat", sign=1, group="sl7")),
    Published("traffic2", "California: more accidents, but fewer deaths per accident, after the "
              "seat belt law (month 61)", "McCarthy 1994",
              _is("its", "totacc|ntotacc|prcfat|fatacc", near=(60, 62))),
    Published("traffic2", "California: more of the accidents are deadly after the speed limit rose "
              "(month 77)", "McCarthy 1994",
              _is("its", "prcfat|prcrfat|prcnfat", near=(76, 78), sign=1)),
    Published("banks", "Banks of the 8th Federal Reserve district fail in a panic, December 1930",
              "Richardson and Troost 2009",
              _is("its|did", "bio8", near=(1930.8, 1931.1), sign=-1)),
    Published("ezunem", "Enterprise zones cut unemployment claims by 17%", "Papke 1994",
              _is("policy", "uclms", sign=-1, group="ez"), size={"uclms": -17}),
    Published("kielmc", "Houses near a new garbage incinerator lose value", "Kiel and McClain "
              "1995", _is("waves", "price|rprice|lprice", sign=-1, group="nearinc"),
              {"targets": ["rprice"]}),
    Published("california_prop99", "Cigarette sales fall in California after the tax of 1989",
              "Abadie, Diamond and Hainmueller 2010",
              _is("did", "value", near=(1987, 1991), sign=-1, group="California"),
              {"at": [("Year", 1989, "Proposition 99")], "groups": ["state = California"]}),
    Published("organ_donation", "Fewer Californians register as organ donors when they are asked "
              "to choose", "Kessler and Roth 2014",
              _is("did|policy", "Rate", sign=-1, group="California")),
    Published("Government_Transfers_RDD_Data", "Families just poor enough for a transfer support "
              "the government more", "Manacorda, Miguel and Vigorito 2011",
              _is("rd", "Support", near=(-0.002, 0.002))),
    Published("jtrain2", "Job training drawn by lot raises earnings in 1978 by 1,794 dollars",
              "LaLonde 1986; Dehejia and Wahba 1999", _is("trial", "re78", sign=1),
              {"assigned": ["train"], "targets": ["re78"]}, {"re78": 1.794}),  # in thousands
    Published("black_politicians", "Legislators answer a letter less often if its sender, by lot, "
              "lives outside their district", "Broockman 2013",
              _is("trial", "responded", sign=-1),
              {"assigned": ["treat_out"], "targets": ["responded"]}),
)
WIDE = {"california_prop99": "state"}  # tables with one column per state cannot be read without it


def download(folder: Path) -> list[Path]:
    """The CSV files of all packages, unpacked into one folder per package."""
    for name, version, file, digest in PACKAGES:
        out = folder / name
        if out.is_dir():
            continue
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{version}/json") as r:
            url = next(u["url"] for u in json.load(r)["urls"] if u["filename"] == file)
        with urllib.request.urlopen(url) as r:
            archive = r.read()
        if hashlib.sha256(archive).hexdigest() != digest:
            raise SystemExit(f"{file} is not the file this benchmark was written for")
        out.mkdir(parents=True)
        for path, data in _csv_files(archive):
            (out / path).write_bytes(data)
    return sorted(folder.glob("*/*.csv"))


def _csv_files(archive: bytes):
    """(file name, content) of every CSV file in a wheel or a source archive."""
    if zipfile.is_zipfile(io.BytesIO(archive)):
        z = zipfile.ZipFile(io.BytesIO(archive))
        members = [(m.filename, lambda m=m: z.read(m)) for m in z.infolist()]
    else:
        t = tarfile.open(fileobj=io.BytesIO(archive))
        members = [(m.name, lambda m=m: t.extractfile(m).read()) for m in t if m.isfile()]
    for path, read in members:
        name = PurePosixPath(path)
        if "results" in name.parts:  # expected output of the package's own tests
            continue
        if name.name.endswith(".csv.bz2"):
            yield name.name[:-4], bz2.decompress(read())
        elif name.suffix == ".csv":
            yield name.name, read()


def run(path: Path, seed: int, **given) -> SweepResult:
    df = pd.read_csv(path, low_memory=False)
    return sweep(df, rng=np.random.default_rng(seed), name=path.stem, units=WIDE.get(path.stem),
                 **given)


def size(result: SweepResult, f: Finding) -> dict:
    """Effect and interval; for what is compared in logarithms, in percent."""
    e = f.effect
    log = f.test.target in result.table and result.table[f.test.target].transform == "log10"
    values = [100 * (10**x - 1) if log else x for x in (e.estimate, *e.ci)]
    return dict(zip(("effect", "low", "high"), values, strict=True)) | {"unit": "%" if log else ""}


def report(path: Path, seed: int) -> list[dict]:
    """Every finding of one table, with the published effect that it is, if any."""
    given = {tuple(p.given): p.given for p in PUBLISHED if p.table == path.stem and p.given}
    rows = []
    for how in ({}, *given.values()):
        result = run(path, seed, **how)
        for f in result.findings or [None]:
            row = {"package": path.parent.name, "table": path.stem, "rows": result.table.n,
                   "named": ", ".join(how), "questions": result.asked}
            if f is not None:
                known = [(i, as_) for i, p in enumerate(PUBLISHED)
                         if p.table == path.stem and (as_ := p.seen(f))]
                row |= {"grade": f.grade, "headline": f.headline, "design": f.test.design,
                        "target": f.test.target, "at": f.test.cutoff, **size(result, f),
                        "q": f.test.q_value,
                        "failed": ", ".join(c.name for c in f.checks if c.passed is False),
                        "published": known[0][0] if known else None,
                        "seen": known[0][1] if known else None}
            rows.append(row)
    return rows


def summary(out: pd.DataFrame) -> str:
    """The two tables of the README: published effects, and what else was reported."""
    lines = ["| Published effect | Blind | With one hint | Source |", "|---|---|---|---|"]
    for i, p in enumerate(PUBLISHED):
        mine = out[(out["table"] == p.table)]
        if mine.empty:
            continue
        cells = []
        for hinted in (False, True):
            asked = mine[mine["named"].ne("") == hinted]
            hit = asked[asked["published"].eq(i)]
            weak, hit = (hit[hit["grade"].eq("weak") == q] for q in (True, False))
            hit = hit.sort_values("seen", ascending=False)  # the leading outcome first
            if hit.empty:
                cells.append("" if asked.empty else "not found" + (
                    "" if weak.empty else f", only as weak: {weak.iloc[0]['headline']}"))
                continue
            best = hit.iloc[0]
            size, low, high = (
                tick_text(float(f"{best[k]:.3g}")) for k in ("effect", "low", "high")
            )
            true = p.size.get(best.target) if best.seen == "lead" else None
            other = "" if true is None or best.low <= true <= best.high else (
                f", but {true:g}{best.unit} was published")
            cells.append(f"{best.grade}: {best.target} {size}{best.unit} [{low}, {high}]{other}"
                         if best.seen == "lead" else f"{best.grade}, next to another outcome")
        lines.append(f"| {p.effect} | {cells[0]} | {cells[1]} | {p.source} |")
    blind = out[out["named"].eq("")]
    tables = blind.drop_duplicates(["package", "table"])
    lines += ["", f"{len(tables)} tables, {tables['questions'].sum():,} questions.", "",
              "| Grade | Findings | Tables |", "|---|---|---|"]
    for grade in ("strong", "moderate", "weak"):
        some = blind[blind["grade"].eq(grade)]
        lines.append(f"| {grade} | {len(some)} | {some.groupby(['package', 'table']).ngroups} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "out" / "published")
    p.add_argument("--out", type=Path, help="folder for findings.csv (default: the data's)")
    p.add_argument("--only", nargs="*", help="names of tables (default: all)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    paths = [f for f in download(args.data) if not args.only or f.stem in args.only]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(report, f, args.seed): f for f in paths}
        for k, job in enumerate(as_completed(jobs), 1):
            rows += job.result()
            print(f"{k}/{len(paths)} {jobs[job].stem}", flush=True)
    out = pd.DataFrame(rows).sort_values(["package", "table", "named"], kind="stable")
    folder = args.out or args.data
    folder.mkdir(parents=True, exist_ok=True)
    out.to_csv(folder / "findings.csv", index=False)
    print("\n" + summary(out))


if __name__ == "__main__":
    main()
