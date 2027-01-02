"""natex command-line interface."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
import typer

from natex.data.files import read_table
from natex.data.levels import in_numbers
from natex.data.parse import decimal_comma, plain_columns, read_value, spelled_out, typed_frame
from natex.data.registry import REGISTRY, data_root, verify
from natex.data.spec import FEWEST_VALUES, Dataset, DatasetSpec, measurements
from natex.dee.checks import check_places
from natex.dee.cutoffs import (
    MIN_PLACES,
    NEEDED,
    USABLE,
    Pool,
    agreement,
    by_place,
    listed,
    one_of_each,
    one_row_per_unit,
    settled,
)
from natex.dee.cutoffs import pool as pool_cutoffs
from natex.dee.debias import dee_debias
from natex.dee.vknn import QuasiExperiment, VKNNResult, honest_experiments, strong_experiments
from natex.did.effects import did_effect, placebo_dimension_tests, tau_randomization_test
from natex.did.panel import build_panel, why_left_out
from natex.did.suddds import resolve_default_model, suddds_scan
from natex.discover import DiscoverReport
from natex.discover import discover as run_discover
from natex.estimate.local2sls import EffectEstimate, average_effect, local_2sls, wald_estimate
from natex.intake.analyst import IntakeReport
from natex.intake.analyst import study as run_study
from natex.intake.prep import PrepPlan
from natex.iv.donors import sc_placebo_test, select_donors, unit_time_matrix
from natex.iv.pipeline import discover_instruments
from natex.jsonutil import jsonable
from natex.kink import difference_in_kinks, regression_kink
from natex.llm import AgentBackend, AnthropicBackend, GeminiBackend, GuidanceBackend
from natex.rdd.evidence import ALPHA, RowJump
from natex.rdd.lord3 import Discovery, lord3_scan, separate_places
from natex.report.bundle import ResultsBundle
from natex.report.paper import did_check, render_paper
from natex.report.research_brief import research_brief
from natex.scan.coarse import coarse_to_fine_scan, coarse_to_fine_search
from natex.scan.geometry import build_geometry
from natex.survey import survey as run_survey
from natex.survey.families.common import codes, size_text, with_codes
from natex.survey.families.dee import where_it_differs
from natex.sweep.report import write_report
from natex.sweep.runner import WrongName
from natex.sweep.runner import sweep as run_sweep
from natex.sweep.sisters import ask_again
from natex.sweep.tables import column_of, find_tables, lacking, left_out
from natex.validate.density import density_test
from natex.validate.panel import (
    anticipation_test,
    composition_test,
    panel_randomization_test,
    side_test,
)
from natex.validate.placebo import PlaceboReport, placebo_tests
from natex.validate.randomization import randomization_test
from natex.words import all_of, any_of, format_number

app = typer.Typer(add_completion=False)


@app.callback()
def main() -> None:
    """Automated natural-experiment discovery."""


_clean = jsonable  # extracted to natex.jsonutil; alias kept for the commands below


@app.command()
def datasets(
    root: Path = typer.Option(None, help="benchmark data root; default: env NATEX_DATA"),
):
    """Registry status: one line per dataset — found/missing, rows, ok, fetch source.

    Informational only: always exits 0. Missing entries print the registry's
    fetch-instruction string so the local data root can be reconstructed.
    """
    for name, info in REGISTRY.items():
        st = verify(name, root=root)
        if st.found:
            typer.echo(f"{name}  found  rows={st.n_rows}  ok={st.ok}  path={st.path}")
        else:
            typer.echo(f"{name}  missing  rows=?  ok=False  fetch: {info.source}")


@app.command("fetch-data")
def fetch_data(
    name: str,
    root: Path = typer.Option(None, help="data root; default env NATEX_DATA"),
    force: bool = typer.Option(False, "--force", help="re-download over an existing file"),
):
    """Download a dataset that has a public direct URL into the data root.

    Login-gated datasets print their fetch instructions and exit(1). The
    download streams to a temp file next to the target and is renamed
    atomically; afterwards ``verify(name)`` runs and its result is reported.
    """
    info = REGISTRY.get(name)
    if info is None:
        typer.echo(f"unknown dataset {name!r}; known: {sorted(REGISTRY)}")
        raise typer.Exit(code=1)
    if info.fetch_url is None:
        typer.echo(f"{name} has no public direct download (login-gated).")
        typer.echo(f"How to obtain it: {info.source}")
        raise typer.Exit(code=1)
    try:
        base = data_root(root)
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from None
    dest = base / info.relpath
    if dest.exists() and not force:
        typer.echo(f"{dest} already exists; pass --force to re-download.")
        raise typer.Exit(code=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out_f, urllib.request.urlopen(info.fetch_url) as resp:
            shutil.copyfileobj(resp, out_f)
        os.replace(tmp_name, dest)  # atomic within the same directory
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    typer.echo(f"downloaded {info.fetch_url} -> {dest}")
    st = verify(name, root=base)
    typer.echo(f"verify: rows={st.n_rows}  ok={st.ok}  {st.message}")
    if not st.ok:
        raise typer.Exit(code=1)


_BACKEND_HELP = (
    "null|agent|anthropic|gemini. 'null' (default) needs no network or API key; "
    "anthropic/gemini require: pip install 'natex-discovery\\[llm]'"
)


def _make_backend(
    backend: str, model: str | None, workdir: Path | None
) -> GuidanceBackend | None:
    """Guidance backend from the CLI flags, or None for the no-LLM default.

    ``"null"`` returns None: ``study()``/``discover()`` substitute NullBackend
    internally where needed (``natex study`` ALWAYS uses at least NullBackend
    heuristics), and passing None keeps ``discover`` hook-free for the null
    case. A missing ``[llm]`` extra exits 2 with the install message, no
    traceback; an unknown backend name exits 2 naming it.
    """
    try:
        if backend == "null":
            return None
        if backend == "agent":
            return AgentBackend(workdir)
        if backend == "anthropic":
            return AnthropicBackend(**({"model": model} if model else {}))
        if backend == "gemini":
            return GeminiBackend(**({"model": model} if model else {}))
    except ImportError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    typer.echo(f"--backend must be one of null|agent|anthropic|gemini, got {backend!r}")
    raise typer.Exit(code=2)


@app.command()
def study(
    csv: Path,
    context: str = typer.Option(None, help="free-text dataset context passed to the analyst"),
    backend: str = typer.Option("null", help=_BACKEND_HELP),
    model: str = typer.Option(None, help="LLM model name (--backend anthropic|gemini)"),
    workdir: Path = typer.Option(
        None, help="agent-backend request/response dir; default OUT/guidance"
    ),
    seed: int = typer.Option(0, help="RNG seed (converted once to the run's single numpy "
                                     "Generator)"),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """Stage-0 analyst pass: profile -> understand -> prep plan -> search plan.

    Writes ``out/intake_report.json`` (feed it to ``natex discover --plan``),
    ``out/prep_plan.json`` (the declarative prep plan alone, user-editable —
    feed an edited copy back via ``natex discover --plan ... --prep-plan``) and
    ``out/guidance_log.jsonl`` (every guidance request+response). Works fully
    offline with the default ``--backend null`` — study always applies at
    least the deterministic NullBackend heuristics.
    """
    guidance = _make_backend(
        backend, model, workdir if workdir is not None else out / "guidance"
    )
    try:
        report = run_study(
            csv, context=context, guidance=guidance, rng=np.random.default_rng(seed), out=out
        )
    except (OSError, ValueError, ImportError) as exc:  # a file that is no table
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    report_path = report.save(out)
    und = report.understanding
    typer.echo(f"shape: {und.shape}  unit of observation: {und.unit_of_observation}")
    ranked = report.search_plan.ranked()
    if ranked:
        typer.echo(f"candidates: {len(ranked)}  top: {_candidate_line(ranked[0])}")
    else:
        typer.echo("candidates: 0")
    for err in report.guidance_errors:
        typer.echo(f"warning: {err}")
    typer.echo(f"report: {report_path}")
    typer.echo(f"prep plan: {out / 'prep_plan.json'}")
    typer.echo(f"guidance log: {out / 'guidance_log.jsonl'}")


def _candidate_line(c) -> str:
    """One-line design/treatment/forcing-or-time rendering of a DesignCandidate."""
    where = "forcing=" + ",".join(c.forcing) if c.design == "rdd" else f"time={c.time}"
    return f"{c.design} treatment={c.treatment} {where}"


def _given(ctx: typer.Context, name: str) -> bool:
    """True when the option was explicitly passed on the command line.

    Compared by enum NAME: typer >= 0.16 vendors click, so the
    click.core.ParameterSource class itself is not importable.
    """
    src = ctx.get_parameter_source(name)
    return src is not None and src.name == "COMMANDLINE"


def _parse_col_value_pairs(
    items: list[str] | None, option: str, df: pd.DataFrame
) -> dict[str, list[float]]:
    """Repeatable ``COL=VALUE`` flags -> ``{col: [float(value), ...]}``.

    Repeating a column collects every distinct value in flag order (issue
    #48: repeated flags on one column used to collapse silently to the last
    value); exact duplicates deduplicate. A malformed item (no ``=``, empty
    column, non-numeric value) exits 2 naming the offending item, no
    traceback. 05/10/2016 is what the cells of the column in ``df`` say, and that is printed.
    """
    pairs: dict[str, list[float]] = {}
    comma = bool(items) and decimal_comma(df)
    for item in items or []:
        col, sep, raw = item.partition("=")
        try:
            if not col or not sep:
                raise ValueError(item)
            plain = spelled_out(raw, df[col], comma) if col in df else raw
            value = read_value(plain)
        except ValueError:
            typer.echo(f"{option} expects COL=VALUE with a numeric VALUE or a date, got {item!r}")
            raise typer.Exit(code=2) from None
        if isinstance(plain, str) and plain != raw:
            typer.echo(f"{option} {item} was read as {plain}")
        values = pairs.setdefault(col, [])
        if value not in values:
            values.append(value)
    return pairs


@app.command()
def survey(
    ctx: typer.Context,
    csv: Path,
    context: str = typer.Option(None, help="free-text dataset context passed to the analyst"),
    backend: str = typer.Option("null", help=_BACKEND_HELP),
    model: str = typer.Option(None, help="LLM model name (--backend anthropic|gemini)"),
    workdir: Path = typer.Option(
        None, help="agent-backend request/response dir; default OUT/guidance"
    ),
    out: Path = typer.Option(Path("out/survey"), help="output directory"),
    seed: int = typer.Option(0, help="RNG seed (converted once to the run's single numpy "
                                     "Generator)"),
    time: str = typer.Option(None, help="panel time column (did/sc families)"),
    unit: str = typer.Option(None, help="panel unit column (did/sc families)"),
    treatment: str = typer.Option(
        None, help="treatment or policy column (default: every 0/1 column in turn)"
    ),
    outcome: list[str] = typer.Option(
        None, "--outcome", help="outcome column (repeatable; default: every candidate)"
    ),
    cutoff: list[str] = typer.Option(
        None,
        "--cutoff",
        help="declared cutoff COL=VALUE, a number or a date (repeatable, incl. several per column)",
    ),
    instrument: list[str] = typer.Option(
        None, "--instrument", help="candidate instrument column (repeatable)"
    ),
    threshold: list[str] = typer.Option(
        None,
        "--threshold",
        help="declared bunching threshold COL=VALUE (repeatable, incl. several per column)",
    ),
    k: int = typer.Option(50, help="scan neighborhood size (forwarded into the budget when "
                                   "passed)"),
    q: int = typer.Option(99, help="randomization replicas (forwarded into the budget when "
                                   "passed)"),
    coarse: bool = typer.Option(False, "--coarse/--no-coarse",
                                help="without effect: the survey searches large tables fast "
                                     "anyway (see `natex discover --design lord3`)"),
    n_coarse: int = typer.Option(2000, help="without effect, like --coarse"),
    max_configs: int = typer.Option(
        None, "--max-configs",
        help="scan-attempt budget across configurations; the remainder is "
             "listed as skipped_budget, never dropped",
    ),
    replicas: int = typer.Option(499, help="bootstrap replicas behind each p-value of the search"),
    workers: int = typer.Option(
        0, help="processes of the search; 0 uses every CPU (results do not depend on it)"
    ),
):
    """One table, everything natex can do: the exhaustive search of `natex sweep`,
    then a verdict from each of the seven method families (rdd, did, kink, iv,
    sc, bunching, dee) with what you declare here.

    Writes OUT/report.html and OUT/report.md, which open with the figure of the
    clearest finding, OUT/survey.json with everything on the page, details per
    family under OUT/families/ and what the analyst step understood under
    OUT/intake/. A family that stops with an error is recorded as such; the exit
    code is 0 whenever survey.json was written.
    """
    header = _read(csv)  # survey() re-reads and records the path
    cells = plain_columns(header)
    cutoffs = _parse_col_value_pairs(cutoff, "--cutoff", cells)
    thresholds = _parse_col_value_pairs(threshold, "--threshold", cells)
    named = {
        "--time": [time],
        "--unit": [unit],
        "--treatment": [treatment],
        "--outcome": outcome or [],
    }
    for option, columns in named.items():
        for column in columns:
            if column is None or column in header.columns:
                continue
            if column not in typed_frame(header)[0].columns:  # which makes "tier = gold"
                typer.echo(f"{option}: no column {column!r} in {csv}")
                raise typer.Exit(code=2)
    guidance = _make_backend(
        backend, model, workdir if workdir is not None else out / "guidance"
    )
    budget: dict = {}
    for key, value in (("k", k), ("q", q), ("coarse", coarse), ("n_coarse", n_coarse)):
        if _given(ctx, key):
            budget[key] = value
    if max_configs is not None:
        budget["max_configs"] = max_configs
    try:
        res = run_survey(
            csv, context=context, guidance=guidance, rng=np.random.default_rng(seed),
            out_dir=out, budget=budget or None, time=time, unit=unit,
            cutoffs=cutoffs or None, instruments=list(instrument or []) or None,
            thresholds=thresholds or None, treatment=treatment, outcomes=outcome or None, seed=seed,
            replicas=replicas, workers=_cpus(workers),
        )
    except ValueError as exc:  # something declared that the table does not have
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    if res.search is not None:
        typer.echo(f"{'search':<10}{res.search['summary']}")
        _echo_findings((f["grade"], f["headline"]) for f in res.search["findings"])
    for name, fam in res.families.items():
        typer.echo(fill(fam.reason, 110, initial_indent=f"{name:<10}{fam.status:<14}",
                        subsequent_indent=" " * 24))
    for note in res.coverage.get("notes", []):
        typer.echo(f"note: {note}")
    typer.echo(f"report: {out / (res.report_html or res.report_md)}")
    typer.echo(f"survey: {out / 'survey.json'}")


def _cpus(workers: int) -> int:
    return workers if workers > 0 else (os.cpu_count() or 1)


def _echo_findings(findings: Iterable[tuple[str, str]]) -> None:
    for grade, headline in findings:
        typer.echo(f"  [{grade}] {headline}")


def _option(argument: str) -> str:
    """The option of ``natex sweep`` behind an argument of :func:`natex.sweep.sweep`."""
    return {"targets": "--outcome", "groups": "--group", "designs": "--design"}.get(
        argument, f"--{argument}")


def _parse_known_cutoffs(items: list[str] | None) -> list[tuple[str, str, str | None]]:
    """``COL=VALUE`` or ``COL=VALUE=LABEL`` -> (column, value, label).

    The value ``FIRST..LAST`` is a stretch of time (:func:`natex.sweep.spell_events.both_ends`)."""
    out = []
    for item in items or []:
        col, sep, rest = item.partition("=")
        value, _, label = rest.partition("=")
        if not col or not sep or not value:
            typer.echo(f"--at expects COL=VALUE or COL=VALUE=LABEL, got {item!r}")
            raise typer.Exit(code=2)
        out.append((col, value, label or None))
    return out


@app.command()
def sweep(
    tables: list[Path] = typer.Argument(
        ..., help="CSV/TSV/Parquet/Excel files, folders of them, or a plan (.json, see AGENTS.md)"
    ),
    out: Path = typer.Option(Path("out/sweep"), help="output directory"),
    about: str = typer.Option("", help="one sentence describing the data, for the report"),
    rows: str = typer.Option("rows", help="what one row is, in the plural: patients, models"),
    units: str = typer.Option(
        None, help="what every numeric column is, in tables like 'Year, Ohio, Iowa, ...': state"
    ),
    ignore: list[str] = typer.Option(None, "--ignore", help="column to leave out (repeatable)"),
    outcome: list[str] = typer.Option(
        None, "--outcome", help="look only for breaks in this column (repeatable; default: every "
        "column): fewer questions, so weaker effects can be seen"
    ),
    group: list[str] = typer.Option(
        None, "--group", help="ask only about this group, or this treatment: a yes/no column, "
        "'town = Ash', 'income < 20000', or an amount that units change in steps, such as a "
        "minimum wage (repeatable)"
    ),
    at: list[str] = typer.Option(
        None, "--at", help="cutoff known in advance, written as in the column: COL=VALUE or "
        "COL=VALUE=LABEL; the name of a column as LABEL says that this is the treatment; for "
        "something that ended again COL=FIRST..LAST=LABEL, as in "
        "'date=2020-03-16..2020-05-31=lockdown'; the notes say where nothing clear happened "
        "(repeatable)"
    ),
    assigned: list[str] = typer.Option(
        None, "--assigned", help="column that somebody set, by lot or on purpose: COL, or 'COL "
        "within UNIT' for units seen under several settings (repeatable)"
    ),
    design: list[str] = typer.Option(
        None, "--design", help="only these: rd, within, corner, its, did, subset, exposure, "
        "policy, dose, waves, density, arrivals, trial, feast (repeatable)"
    ),
    fdr: float = typer.Option(0.05, help="expected share of false alarms among the findings"),
    max_findings: int = typer.Option(40, help="most findings per table"),
    replicas: int = typer.Option(499, help="bootstrap replicas behind each p-value"),
    workers: int = typer.Option(0, help="processes; 0 uses every CPU (results do not depend on "
                                        "it)"),
    seed: int = typer.Option(0, help="RNG seed (one numpy Generator per table)"),
):
    """Look for causal evidence everywhere: every column, every running variable, every design.

    Needs no treatment, outcome or cutoff. Searches jumps and bends at unknown
    points along dates and measured variables (regression discontinuity and
    kink, interrupted time series), for all rows, inside each group (a rule of one
    region), below and above values of another column (help from 65 on for low
    incomes) and for each group against the others (difference-in-differences),
    changes along dates that last only for a while (a strike, a rush before a deadline),
    dates from which an amount matters more or less (rents of large and small flats),
    policy columns that switch on, amounts that change in steps (a minimum wage, a tax), jumps in
    the number of rows, rows that pile up at a round value (bunching), and what
    happens at feasts whose date moves every year (Easter, Ramadan, Diwali, Chinese New Year).
    Writes OUT/report.html, which opens with the figures.
    """
    known = _parse_known_cutoffs(at)
    try:
        files, left = find_tables(tables, out), left_out(tables, out)
    except (OSError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    if left:
        typer.echo(f"left out: {', '.join(left[:12])}" + (
            f" and {len(left) - 12} more" if len(left) > 12 else ""))
    if not files:
        typer.echo("no tables found")
        raise typer.Exit(code=2)
    workers = _cpus(workers)
    results, failed = [], {}
    named = {"ignore": list(ignore or []), "at": [c for c, _, _ in known],
             "assigned": list(assigned or []), "targets": list(outcome or []),
             "groups": list(group or [])}
    several = len(files) > 1
    for f, gone in zip(files, lacking(files, named, units) if several and any(named.values())
                       else [{}] * len(files)):
        said = {k: [x for x in names if x not in gone.get(k, ())] for k, names in named.items()}
        options = {"about": about, "rows": rows, "units": units, **said,
                   "at": [a for a in known if a[0] in said["at"]],
                   "targets": said["targets"] or None, "groups": said["groups"] or None,
                   "designs": list(design) if design else None, **f.options}
        if empty := [k for k in ("targets", "groups") if k in gone and not said[k]]:
            missing = dict.fromkeys(map(column_of, gone[empty[0]]))
            failed[f.name] = f"it has no column {any_of([*missing])}"
            typer.echo(f"{f.name}: left out, {failed[f.name]}")
            continue
        try:
            df = read_table(f.path)
        except (OSError, ValueError, ImportError) as exc:  # pandas parser errors are ValueErrors
            failed[f.name] = " ".join(str(exc).split()) or type(exc).__name__
            typer.echo(f"{f.name}: could not be read ({failed[f.name]})")
            continue
        try:
            res = run_sweep(df, rng=np.random.default_rng(seed), fdr=fdr, replicas=replicas,
                            max_findings=max_findings, workers=workers, name=f.name, **options)
        except WrongName as exc:  # a column that does not exist, no dates
            where = f'"{exc.argument}" in the plan' if exc.argument in f.options else (
                _option(exc.argument))
            failed[f.name] = f"{where}: {exc}"
            typer.echo(f"{f.name}: {failed[f.name]}")
            continue
        except Exception as exc:  # noqa: BLE001 - a fault in one table costs the others nothing
            if not several:
                raise
            failed[f.name] = f"natex stopped with {type(exc).__name__}: {exc}"
            typer.echo(f"{f.name}: {failed[f.name]}")
            continue
        unused = [f"{_option(k)} {name} was not used: the table has no such column"
                  for k, names in gone.items() for name in names]
        res.notes += unused
        results.append(res)
        typer.echo(f"{f.name}: {len(df):,} rows, {res.asked:,} questions, {res.count}")
        _echo_findings(("about the table" if f.news else f.grade if f.test.clear else "none",
                        f.headline) for f in res.findings)
        for line in (*unused, *res.remarks):
            typer.echo(fill(line, 110, initial_indent="  ", subsequent_indent="    "))
    if not results:
        raise typer.Exit(code=2)
    if len(results) > 1:
        try:
            for res, f, check in ask_again(results, np.random.default_rng(seed), replicas=replicas):
                typer.echo(fill(f"{res.name}, asked again elsewhere: {f.headline} ({f.grade}): "
                                f"{check.detail}", 110, subsequent_indent="    "))
        except Exception as exc:  # noqa: BLE001 - the report of every table is ready
            typer.echo(f"findings were not asked again in the other tables: natex stopped with "
                       f"{type(exc).__name__}: {exc}")
    page = write_report(results, out, failed=failed, workers=workers)
    typer.echo(f"report: {page}")


def _widths(windows: str | None) -> tuple[float, ...] | None:
    try:
        return tuple(float(w) for w in windows.split(",")) if windows else None
    except ValueError:
        typer.echo(f"--windows takes numbers with commas between them, got {windows!r}")
        raise typer.Exit(code=2) from None


@contextmanager
def _plain_refusal() -> Iterator[None]:
    """A search that refuses its options or its table ends the command with a sentence."""
    try:
        yield
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None


def _discover_plan(
    ctx: typer.Context,
    *,
    csv: Path | None,
    plan: Path,
    prep_plan: Path | None,
    backend: str,
    model: str | None,
    workdir: Path | None,
    max_configs: int | None,
    design: str,
    settings: dict,
    seed: int,
    out: Path,
    fallback_inference: str | None = None,
) -> None:
    """Plan-driven branch of ``discover`` (spec 6b through the CLI).

    Loads the ``natex study`` IntakeReport, re-applies its prep plan to the
    csv (or the report's recorded source), and runs :func:`natex.discover`
    with the report's search plan: ranked candidates first, exhaustive
    remainder still, every budget cut listed as ``skipped_budget``. Budget =
    plan hints overridden by those of the CLI options ``settings`` that the user
    explicitly passed, plus ``--max-configs``. Exits 1 when no
    configuration scanned successfully.
    """

    def given(name: str) -> bool:
        return _given(ctx, name)

    plan_design = design if given("design") else "auto"
    if plan_design not in ("auto", "rdd", "did"):
        typer.echo(f"--design must be 'auto', 'rdd' or 'did' with --plan, got {design!r}")
        raise typer.Exit(code=2)
    try:
        report = IntakeReport.load(plan)
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"could not load --plan {plan}: {exc}")
        raise typer.Exit(code=2) from None
    if prep_plan is not None:
        # Issue #18: out/prep_plan.json is documented as user-editable, so an
        # edited copy must be loadable back — and never silently: the override
        # is echoed and recorded in guidance_errors (carried into the results
        # bundle's intake block). Replaced BEFORE prepare(), so the plan is
        # still validated against the real frame by PrepPlan.apply.
        try:
            content = json.loads(Path(prep_plan).read_text(encoding="utf-8"))
            report.prep_plan = PrepPlan.model_validate(content)
        except (OSError, ValueError) as exc:
            # ValueError covers json.JSONDecodeError and pydantic.ValidationError
            typer.echo(f"could not load --prep-plan {prep_plan}: {exc}")
            raise typer.Exit(code=2) from None
        typer.echo(f"prep plan overridden: {prep_plan}")
        report.guidance_errors.append(
            f"prep plan overridden from {prep_plan} (CLI --prep-plan)"
        )
    df = _read(csv) if csv is not None else None
    try:
        ds = report.prepare(df=df)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    guidance = _make_backend(
        backend,
        model if given("model") else None,  # bare --model default is the did scan model
        workdir if workdir is not None else out / "guidance",
    )
    budget = {key: value for key, value in settings.items() if given(key)}
    if max_configs is not None:
        budget["max_configs"] = max_configs
    if fallback_inference is not None:
        budget["fallback_inference"] = fallback_inference
    # The intake profile drives exhaustive role enumeration (every treatment
    # x forcing pair, coverage recorded) and every design is measured against
    # every candidate outcome; the prep plan's roles are declarations.
    rep = run_discover(
        ds, design=plan_design, guidance=guidance, search_plan=report.search_plan,
        rng=np.random.default_rng(seed), budget=budget, out=out,
        profile=report.profile, outcome_candidates=report.outcome_candidates(ds.df_input),
        known_outcomes=report.known_outcomes(), roles=report.prep_plan.column_roles,
    )
    _finish_discover(rep, out, ds, report, seed)


def _read(csv: Path) -> pd.DataFrame:
    """The table in a file; one that cannot be read ends the command with a sentence."""
    try:
        return read_table(csv)
    except (OSError, ValueError, ImportError) as exc:  # pandas parser errors are ValueErrors
        typer.echo(f"could not read {csv}: {exc}")
        raise typer.Exit(code=2) from None


def _dataset(csv: Path, **roles) -> Dataset:
    """The table with its roles; a column that is missing or cannot be used ends the command."""
    try:
        return Dataset.from_csv(csv, **roles)
    except (OSError, ValueError, ImportError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None


def _effect_block(est: EffectEstimate) -> dict:
    return {"tau": est.tau, "se": est.se, "ci": list(est.ci),
            "first_stage_t": est.first_stage_t, "weak_instrument": est.weak_instrument,
            **({"held_constant": list(est.held)} if est.held else {}),
            **({"reason": est.reason} if est.reason else {})}


def _speaks_against(
    placebo: PlaceboReport, dens: RowJump, effect: EffectEstimate | None,
) -> str | None:
    """Why a place of the paper's scan tells nothing about the treatment; None if it may."""
    if dens.passed is False:
        return "the number of rows jumps there, so rows may have chosen their side"
    if placebo.passed is False:
        jumping = [c for c, p in placebo.p_holm.items() if p <= ALPHA]
        return f"{all_of(jumping)} {'jumps' if len(jumping) == 1 else 'jump'} there, too"
    if effect is not None and not np.isfinite(effect.tau):
        return "no effect can be measured there"
    if effect is not None and effect.weak_instrument:
        return "the treatment jumps too little there to measure an effect"
    return None


def _spread_ties(ds: Dataset, rng: np.random.Generator) -> Dataset:
    """Let the paper's scan cut between rows of the same age or mark, and say so."""
    ds = ds.spread_ties(rng)
    if ds.spread:
        typer.echo(f"values of {', '.join(ds.spread)} that occur more than once were moved apart "
                   "at random, by less than half a step, so that the scan can cut between the rows")
    return ds


def _search_rdd(
    csv: Path, *, treatment: str, outcome: str | None, forcing: list[str],
    covariates: list[str], rng: np.random.Generator, **more,
) -> tuple[DiscoverReport, Dataset, IntakeReport | None]:
    """The search of ``natex survey`` for the cutoffs of one treatment.

    With ``forcing`` only the named running variables are searched, alone and together;
    otherwise every one that the intake finds. ``covariates`` limits the table to the
    named columns.
    """
    frame, read_as = typed_frame(_read(csv))
    missing = [c for c in (treatment, outcome, *forcing, *covariates)
               if c and c not in frame.columns]
    if missing:
        typer.echo(f"columns not in {csv}: {', '.join(missing)}")
        raise typer.Exit(code=2)
    try:
        treatment, outcome = (c and in_numbers(c, frame) for c in (treatment, outcome))
        if covariates:
            frame = frame[[c for c in frame.columns
                           if c in {treatment, outcome, *forcing, *covariates}]]
        ds = Dataset(frame, DatasetSpec(treatment=treatment, outcome=outcome, forcing=forcing,
                                        covariates=[]))
        ds.read_as = read_as
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    intake, found = None, {}
    if not forcing:
        intake = run_study(frame, rng=rng)
        found = {"profile": intake.profile, "known_outcomes": set(),
                 "outcome_candidates": intake.outcome_candidates(frame),
                 "roles": {treatment: "treatment"} | ({outcome: "outcome"} if outcome else {})}
    return run_discover(ds, design="rdd", rng=rng, **more, **found), ds, intake


def _discover_rdd(csv: Path, *, k: int, q: int, seed: int, out: Path, **roles) -> None:
    """Direct CSV mode: the search and the verdict of ``natex survey`` for one treatment."""
    rep, ds, intake = _search_rdd(csv, **roles, rng=np.random.default_rng(seed),
                                  budget={"k": k, "q": q}, out=out)
    params = {**roles, "treatment": ds.spec.treatment, "outcome": ds.spec.outcome,
              "k": k, "q": q, "seed": seed, "csv": str(csv)}
    _finish_discover(rep, out, ds, intake, seed, params)


def _finish_discover(
    rep: DiscoverReport, out: Path, ds: Dataset, intake: IntakeReport | None, seed: int,
    params: dict | None = None,
) -> None:
    """Save the report and the results bundle that ``paper`` and ``brief`` read, and say
    what was found."""
    rep.reason = rep.reason and with_codes(rep.reason, ds.read_as)
    path = rep.save(out)
    bundle_path = ResultsBundle.from_discover(
        rep, out, dataset=ds, intake=intake, seed=seed, params=params
    ).save()
    s = rep.searched
    typer.echo(
        f"scanned {s['n_scanned']}/{s['n_total']} configs "
        f"({s['n_skipped_budget']} skipped by budget)"
    )
    for why, n in Counter(r.error for r in rep.configs if r.error).most_common(3):
        typer.echo(f"{n} could not be tested: {why}")
    for note in s.get("notes", []):
        typer.echo(note)
    best = rep.best()
    if best is None:
        typer.echo("no configuration scanned successfully")
    else:
        corrected = "" if best.p_corrected is None else f"  corrected p={best.p_corrected:.2g}"
        why = best.summary.get("not_tested")
        p = f"named, not tested: {why}" if why else f"p={best.p_value:.2g}{corrected}"
        typer.echo(f"best: {_candidate_line(best.candidate)}  llr={best.llr:.2f}  {p}")
    if rep.status is not None:
        typer.echo(f"{rep.status}: {rep.reason}")
    typer.echo(f"report: {path}")
    if best is None:
        raise typer.Exit(code=1)
    typer.echo(f"results: {bundle_path}")


@app.command()
def discover(
    ctx: typer.Context,
    csv: Path = typer.Argument(None),
    treatment: str = typer.Option(None, help="treatment column (required without --plan)"),
    outcome: str = typer.Option(
        None, help="outcome column (discovery never reads it; needed for effect estimates)"
    ),
    forcing: str = typer.Option(None, help="comma-separated; default: all numeric"),
    covariates: str = typer.Option(
        None, "--covariates", "--dims",
        help="comma-separated columns to use besides treatment and outcome: where to look for "
             "cutoffs (rdd, lord3), which groups to compare (did); default: every one that fits. "
             "The effect of lord3 is measured with those that are not in --forcing held constant, "
             "so name none that the treatment may have changed",
    ),
    k: int = typer.Option(50, help="scan neighborhood size"),
    q: int = typer.Option(99, help="randomization replicas"),
    seed: int = typer.Option(0, help="RNG seed (converted once to the run's single numpy "
                                     "Generator)"),
    degree: int = typer.Option(
        None, help="background polynomial degree of the treatment model (did, lord3); default 1, "
                   "and 0 for a yes/no treatment in did, which moves by a step only"
    ),
    coarse: bool = typer.Option(False, "--coarse/--no-coarse",
                                help="coarse-to-fine scan of large tables (--design lord3)"),
    n_coarse: int = typer.Option(2000, help="coarse-stage center subsample size (lord3)"),
    design: str = typer.Option(
        "rdd", help="rdd (cutoffs, with the verdict of `natex survey`) | did (SuDDDS panel "
                    "scan) | lord3 (the scan of the LoRD3 paper with fixed --k, every place that "
                    "stands out checked and measured by itself)"
    ),
    time: str = typer.Option(None, help="panel time column (required for --design did)"),
    unit: str = typer.Option(None, help="panel unit column (optional; --design did)"),
    bins: int = typer.Option(4, help="quantile bins per numeric covariate (--design did)"),
    windows: str = typer.Option(
        None, help="comma-separated window widths, e.g. '8,10'; default: data-driven (did)"
    ),
    restarts: int = typer.Option(8, help="scan restarts per window (--design did)"),
    method: str = typer.Option(
        "single_delta", help="single_delta|wcc|greedy (--design did)"
    ),
    model: str = typer.Option(
        "auto", help="auto|normal|bernoulli (--design did; audit-19 model matching); "
                     "with --plan: LLM model name for --backend anthropic|gemini"
    ),
    plan: Path = typer.Option(
        None, help="intake_report.json from `natex study`: plan candidates scan first, "
                   "the exhaustive remainder still runs within budget (spec 6b)"
    ),
    prep_plan: Path = typer.Option(
        None, "--prep-plan",
        help="prep_plan.json overriding the plan's embedded prep plan, e.g. an "
             "edited `natex study` out/prep_plan.json (--plan mode only); the "
             "override is echoed and recorded in the bundle's intake provenance",
    ),
    backend: str = typer.Option("null", help=f"{_BACKEND_HELP} (--plan mode)"),
    workdir: Path = typer.Option(
        None, help="agent-backend request/response dir (--plan mode); default OUT/guidance"
    ),
    max_configs: int = typer.Option(
        None, "--max-configs",
        help="scan-attempt budget across configurations (--plan mode); the "
             "remainder is listed as skipped_budget, never dropped",
    ),
    fallback_inference: str = typer.Option(
        "none", "--fallback-inference",
        help="none|permutation — opt-in effect-leg inference when the placebo "
             "pool refuses (issue #55): sharp-null treated-set label "
             "permutation, stamped in results.json beside p_refusal",
    ),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """Search one table for natural experiments: cutoffs of a treatment (rdd, along one running
    variable or several together; lord3, the scan of the LoRD3 paper) or its adoption by a group
    (did), with checks and effect estimates.

    Requires CSV + --treatment, or --plan intake_report.json from `natex study`
    (plan candidates scan first, the exhaustive remainder runs within budget).
    Writes OUT/results.json, and for rdd and with --plan also OUT/discover_report.json
    and OUT/discover_report.md.
    """
    if fallback_inference not in ("none", "permutation"):
        typer.echo(
            f"--fallback-inference must be 'none' or 'permutation', got {fallback_inference!r}"
        )
        raise typer.Exit(code=2)
    fallback = None if fallback_inference == "none" else fallback_inference
    if plan is not None:
        if covariates is not None:
            # Issue #35: never silently ignored — with --plan the scan space
            # comes from the intake report, not this flag.
            typer.echo(
                "--covariates/--dims applies to the direct CSV mode; with "
                "--plan the scan space comes from the intake report — edit "
                "its prep plan (--prep-plan) or search plan instead"
            )
            raise typer.Exit(code=2)
        _discover_plan(
            ctx, csv=csv, plan=plan, prep_plan=prep_plan, backend=backend,
            model=model, workdir=workdir, max_configs=max_configs, design=design,
            settings=dict(k=k, q=q, coarse=coarse, n_coarse=n_coarse, degree=degree, bins=bins,
                          windows=_widths(windows), restarts=restarts, method=method),
            seed=seed, out=out, fallback_inference=fallback,
        )
        return
    if prep_plan is not None:
        typer.echo(
            "--prep-plan requires --plan intake_report.json "
            "(it overrides the plan's embedded prep plan)"
        )
        raise typer.Exit(code=2)
    if csv is None or treatment is None:
        typer.echo(
            "natex discover requires CSV and --treatment COLUMN "
            "(or --plan intake_report.json from `natex study`)"
        )
        raise typer.Exit(code=2)
    if design not in ("rdd", "did", "lord3"):
        typer.echo(f"--design must be 'rdd', 'did' or 'lord3', got {design!r}")
        raise typer.Exit(code=2)
    if design == "rdd":
        _discover_rdd(
            csv, treatment=treatment, outcome=outcome,
            forcing=forcing.split(",") if forcing else [],
            covariates=covariates.split(",") if covariates else [],
            k=k, q=q, seed=seed, out=out,
        )
        return
    if design == "did":
        _discover_did(
            csv, treatment=treatment, outcome=outcome, forcing=forcing,
            covariates=covariates, q=q,
            seed=seed, degree=degree, time=time, unit=unit, bins=bins,
            windows=windows, restarts=restarts, method=method, model=model, out=out,
            fallback_inference=fallback,
        )
        return
    degree = 1 if degree is None else degree
    ds = _dataset(
        csv, treatment=treatment, outcome=outcome,
        forcing=forcing.split(",") if forcing else None,
        # Issue #35: --covariates/--dims restricts the scan space; the spec
        # still auto-unions any explicit forcing back in (issue #39).
        covariates=covariates.split(",") if covariates else "auto",
    )
    treatment, outcome = ds.spec.treatment, ds.spec.outcome
    if degree < 1 or not ds.spec.forcing:
        typer.echo("there is no numeric column besides the treatment to look for a cutoff in"
                   if degree >= 1 else f"--degree must be at least 1 for lord3, got {degree}")
        raise typer.Exit(code=2)
    rng = np.random.default_rng(seed)
    ds = _spread_ties(ds, rng)  # once: every step below reads the same values
    coarse_block, geometry, search = None, None, None
    with _plain_refusal():
        if coarse:
            geometry = build_geometry(ds.Z_std, k)
            ctf = coarse_to_fine_scan(ds, k=k, n_coarse=n_coarse, degree=degree, rng=rng,
                                      geometry=geometry)
            # Validation/estimation below operate on the fine-stage (full-resolution)
            # result; the coverage block reports what was and wasn't searched (spec 6b).
            res = ctf.result
            coarse_block = {"frac_centers_scanned": ctf.frac_centers_scanned, **ctf.params}
            # Issue #21: calibrate the coarse-to-fine observed statistic with
            # coarse-to-fine replicas (frozen coarse subsample, per-replica
            # localization); full-scan replica maxima would inflate the p-value.
            search = coarse_to_fine_search(
                ds, ctf.coarse_result.centers, k=k, top_m=int(ctf.params["top_m"]),
                radius_mult=float(ctf.params["radius_mult"]), model=res.model,
                degree=degree, geometry=geometry,
            )
        else:
            res = lord3_scan(ds, k=k, degree=degree, rng=rng)
    if not res.discoveries:
        # Issue #28: the audit-item-21 fast path skips every treatment-
        # homogeneous neighborhood, so a well-separated dataset can yield an
        # empty scan — exit cleanly (mirrors the did branch) instead of
        # tracebacking inside randomization_test.
        why = "every size-k neighborhood is treatment-homogeneous"
        values = {c: ds.df[c].nunique() for c in ds.spec.forcing}
        if max(values.values()) < FEWEST_VALUES:
            why = ", ".join(f"{c} has only {n} different values" for c, n in values.items())
        typer.echo(
            f"no scoreable neighborhood: {why}; try a larger --k or check the forcing columns"
        )
        raise typer.Exit(code=1)
    with _plain_refusal():
        rand = randomization_test(ds, res, Q=q, rng=rng, scan_kwargs={"k": k, "degree": degree},
                                  geometry=geometry, search=search)
    bar = rand.threshold()
    places = separate_places([d for d in res.discoveries if d.llr > bar])
    shown = places or res.discoveries[:1]  # the best one is described even if it does not stand out
    checks = [(placebo_tests(ds, d), density_test(ds, d, rng)) for d in shown]

    def where(d: Discovery) -> dict:
        return {"center_z": ds.recorded.Z[d.center_index].tolist(), "llr": d.llr,
                "normal": d.normal.tolist(),
                "forcing_influence": dict(zip(ds.spec.forcing, np.abs(d.normal).tolist()))}

    def checked(placebo: PlaceboReport, dens: RowJump) -> dict:
        # Issue #34: a vacuous battery records null + a note, never true with an empty Holm dict.
        return {"placebo_holm": placebo.p_holm, "placebo_passed": placebo.passed,
                "placebo_note": placebo.note, "density_p": dens.p_value, "density_se": dens.se,
                "density_passed": dens.passed, "density_note": dens.note}

    payload = _clean(
        {
            # Issue #29: record the run's roles (the RESOLVED spec forcing, so
            # the default all-numeric list is persisted) — paper/brief read them.
            # Issue #35: covariates likewise records the resolved scan space.
            "params": {"treatment": treatment, "outcome": outcome,
                       "forcing": list(ds.spec.forcing), "spread": list(ds.spread),
                       "covariates": list(ds.spec.covariates),
                       "k": k, "q": q, "seed": seed, "degree": degree,
                       "coarse": coarse, "n_coarse": n_coarse, "csv": str(csv)},
            "scan": {"model": res.model, "p_value": rand.p_value,
                     "observed_max_llr": rand.observed_max_llr, "threshold": bar},
            "discoveries": [where(d) for d in res.top(20)],
            # neighbourhoods above the threshold, one per place
            "places": [{**where(d), "p_value": rand.p_of(d.llr), "validation": checked(*c)}
                       for d, c in zip(places, checks)],
            "validation": checked(*checks[0]),  # of the best place, like the effects
            "effects": {},
            **({"coarse": coarse_block} if coarse_block is not None else {}),
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, indent=1))  # whatever the effects do
    typer.echo(f"model={res.model}  max LLR={rand.observed_max_llr:.2f}  scan p={rand.p_value:.3f}")
    if coarse_block is not None:
        typer.echo(
            f"coarse-to-fine: scanned {coarse_block['frac_centers_scanned']:.1%} of centers "
            f"(n_coarse={n_coarse}, top_m={coarse_block['top_m']}); "
            "the others may hold more cutoffs"
        )
    if np.isnan(bar):
        typer.echo(f"{q} drawn tables are too few to call any place significant at 5%; --q 19 is "
                   "the least")
    else:
        found = {0: "no place stands out", 1: "1 place stands out"}.get(
            len(places), f"{len(places)} places stand out, no two of which share a row")
        typer.echo(f"{found} (95% of {q} tables drawn without a cutoff score at most {bar:.2f})")
    # Only columns that the user names: another one may be a result of the treatment.
    held = [c for c in ds.spec.covariates if c not in ds.spec.forcing] if covariates else []
    measured = []
    for i, (d, (placebo, dens)) in enumerate(zip(shown, checks)):
        name = f"place {i + 1}" if len(shown) > 1 else "top center"
        score = f"  LLR={d.llr:.2f} p={rand.p_of(d.llr):.3f}" if len(shown) > 1 else ""
        typer.echo(f"{name} (raw z): {ds.recorded.Z[d.center_index]}{score}")
        placebo_txt = (
            "— (there is no other column that could be tested)"
            if placebo.passed is None
            else str(placebo.passed)
        )
        density_txt = f"{dens.p_value:.3f}" if dens.note is None else f"— ({dens.note})"
        typer.echo(f"placebo passed: {placebo_txt}   density p: {density_txt}")
        effect = None
        if ds.y is not None:
            slopes, wald = local_2sls(ds, d, held), wald_estimate(ds, d)
            effects = _clean({est.method: _effect_block(est) for est in (slopes, wald)})
            if i == 0:
                payload["effects"] = effects
            name, effect = "2SLS", slopes
            if slopes.reason:
                typer.echo(f"2SLS: {slopes.reason}")
                name, effect = "Wald", wald
            same = f" with {all_of(list(effect.held))} held constant" if effect.held else ""
            typer.echo(f"{name} tau={effect.tau:.3f} CI=({effect.ci[0]:.3f},{effect.ci[1]:.3f}) "
                       f"weak_iv={effect.weak_instrument}{same}")
        why = _speaks_against(placebo, dens, effect) if places else "it does not stand out"
        if why is not None:
            typer.echo(f"this place does not count: {why}")
        elif effect is not None:
            measured.append(effect)
        if places:
            payload["places"][i] |= {"left_out": why, **({"effects": effects} if effect else {})}
    if len(places) > 1 and measured:
        mean, m = average_effect(measured), len(measured)
        payload["effects"]["average"] = _clean({**_effect_block(mean), "n_places": m})
        which = "the one place that counts" if m == 1 else f"average of the {m} places that count"
        typer.echo(f"{which}: tau={mean.tau:.3f} CI=({mean.ci[0]:.3f},{mean.ci[1]:.3f})")
    elif len(places) > 1 and ds.y is not None:
        typer.echo("no place counts, so there is no effect to report")
    (out / "results.json").write_text(json.dumps(payload, indent=1))
    typer.echo(f"results: {out / 'results.json'}")


@app.command()
def kink(
    csv: Path,
    design: str = typer.Option("rkd", help="rkd|dik (known-cutoff kink design)"),
    outcome: str = typer.Option(..., help="outcome column"),
    running: str = typer.Option(..., help="running-variable column"),
    treatment: str = typer.Option(
        None, help="observed policy/treatment column (fuzzy RKD or DiK)"
    ),
    policy_kink: float = typer.Option(
        None, "--policy-kink", help="known right-minus-left policy slope kink (sharp RKD)"
    ),
    policy_kink_change: float = typer.Option(
        None,
        "--policy-kink-change",
        help="known post-minus-pre change in the policy slope kink (sharp DiK)",
    ),
    time: str = typer.Option(None, help="time/period column (--design dik)"),
    t0: float = typer.Option(None, help="first post-policy period (--design dik)"),
    group: str = typer.Option(
        None,
        "--group",
        help=(
            "binary group column for a group DiK (--design dik); alternative to "
            "--time/--t0. The 1-coded group's kink is the contrast's minuend "
            "(group1 minus group0)."
        ),
    ),
    cutoff: float = typer.Option(0.0, help="known running-variable cutoff"),
    bandwidth: float = typer.Option(..., help="required symmetric bandwidth around cutoff"),
    degree: int = typer.Option(1, help="local polynomial degree (>=1)"),
    kernel: str = typer.Option("triangular", help="triangular|uniform|epanechnikov"),
    donut: float = typer.Option(0.0, help="exclude |running-cutoff| below this radius"),
    covariates: str = typer.Option(None, help="comma-separated numeric adjustment columns"),
    weights: str = typer.Option(
        None,
        "--weights",
        help=(
            "per-observation nonnegative precision-weight column, multiplied into "
            "the kernel weights (use 1/sigma^2 for outcomes with published SEs)"
        ),
    ),
    hc: str = typer.Option(
        "hc1",
        "--hc",
        help=(
            "hc1|hc2|hc3 sandwich variant; hc3 (leverage-corrected) for tiny "
            "cells where HC1 z is overstated (issue #56)"
        ),
    ),
    cluster: str = typer.Option(None, help="cluster column for CR1 covariance"),
    hac_lags: int = typer.Option(
        None,
        "--hac-lags",
        help=(
            "Newey-West lags over distinct running values (serially correlated "
            "time-running designs); replaces HC1 and excludes --cluster"
        ),
    ),
    alpha: float = typer.Option(0.05, help="two-sided confidence-set size"),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """Estimate a known-cutoff sharp/fuzzy RKD or difference-in-kinks design.

    The slope convention is always right-minus-left. A fuzzy design estimates
    that slope contrast on ``--treatment``; a sharp design divides by the
    supplied policy kink. DiK forms post-minus-pre before taking the ratio.
    The command requires an explicit bandwidth because no automatic DiK
    bandwidth selector is established; inspect bandwidth, donut, and placebo
    cutoff sensitivity before treating the conventional interval as final.
    """
    if design not in ("rkd", "dik"):
        typer.echo(f"--design must be 'rkd' or 'dik', got {design!r}")
        raise typer.Exit(code=2)
    covariate_names = [c.strip() for c in covariates.split(",") if c.strip()] if covariates else []
    df = _read(csv)

    known: float | None
    if design == "rkd":
        if time is not None or t0 is not None:
            typer.echo("--time/--t0 apply only to --design dik")
            raise typer.Exit(code=2)
        if group is not None:
            typer.echo("--group applies only to --design dik")
            raise typer.Exit(code=2)
        if policy_kink_change is not None:
            typer.echo("--policy-kink-change applies only to --design dik")
            raise typer.Exit(code=2)
        known = policy_kink
    else:
        if group is not None and (time is not None or t0 is not None):
            typer.echo("supply either --group or --time/--t0, not both")
            raise typer.Exit(code=2)
        if group is None and (time is None or t0 is None):
            typer.echo(
                "--design dik requires either --group COLUMN or "
                "both --time COLUMN and --t0 VALUE"
            )
            raise typer.Exit(code=2)
        if policy_kink is not None:
            typer.echo("--policy-kink applies only to --design rkd")
            raise typer.Exit(code=2)
        known = policy_kink_change
    if (treatment is None) == (known is None):
        flag = "--policy-kink" if design == "rkd" else "--policy-kink-change"
        typer.echo(f"supply exactly one of --treatment (fuzzy) or {flag} (sharp)")
        raise typer.Exit(code=2)

    columns = [outcome, running, *covariate_names]
    columns += [c for c in (treatment, time, group, cluster, weights) if c is not None]
    missing = sorted({c for c in columns if c not in df.columns})
    if missing:
        typer.echo(f"columns not in dataframe: {missing}")
        raise typer.Exit(code=2)

    def numeric_column(name: str) -> np.ndarray:
        try:
            return df[name].to_numpy(dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"column {name!r} must be numeric") from None

    try:
        outcome_values = numeric_column(outcome)
        running_values = numeric_column(running)
        treatment_values = None if treatment is None else numeric_column(treatment)
        covariate_values = (
            np.column_stack([numeric_column(name) for name in covariate_names])
            if covariate_names
            else None
        )
        cluster_values = None if cluster is None else df[cluster].to_numpy()
        weight_values = None if weights is None else numeric_column(weights)
        common = {
            "treatment": treatment_values,
            "cutoff": cutoff,
            "bandwidth": bandwidth,
            "degree": degree,
            "kernel": kernel,
            "donut": donut,
            "covariates": covariate_values,
            "clusters": cluster_values,
            "weights": weight_values,
            "hac_lags": hac_lags,
            "hc": hc,
            "alpha": alpha,
        }
        if design == "rkd":
            estimate = regression_kink(
                outcome_values,
                running_values,
                policy_kink=policy_kink,
                **common,
            )
            post = None
        elif group is not None:
            estimate = difference_in_kinks(
                outcome_values,
                running_values,
                group=df[group].to_numpy(),
                policy_kink_change=policy_kink_change,
                **common,
            )
            post = None
        else:
            time_values = numeric_column(time)
            post = np.full(time_values.shape, np.nan, dtype=float)
            finite_time = np.isfinite(time_values)
            post[finite_time] = (time_values[finite_time] >= t0).astype(float)
            estimate = difference_in_kinks(
                outcome_values,
                running_values,
                post,
                policy_kink_change=policy_kink_change,
                **common,
            )
    except (TypeError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None

    caveats = [
        "The cutoff and bandwidth are user-specified; report bandwidth, donut, and placebo-cutoff "
        "sensitivity (natex.kink: sensitivity_grid, placebo_kinks, covariate_kinks, "
        "event_study_kinks, density_kink_difference).",
        "The reported interval is conventional local-polynomial inference and may retain smoothing "
        "bias.",
    ]
    if design == "rkd":
        caveats.append(
            "Causal interpretation requires no kink in the non-policy outcome derivative and a "
            "continuous marginal response at the cutoff."
        )
    elif group is not None:
        caveats.append(
            "This is a cross-group contrast (group1-minus-group0 kink difference), not a "
            "within-series change over time: causal interpretation requires parallel non-policy "
            "slope kinks across groups and a group-stable marginal response at the cutoff."
        )
        if treatment is not None:
            caveats.extend(
                [
                    "Fuzzy group DiK additionally requires stable latent policy-schedule "
                    "composition at the cutoff across groups (or valid reweighting).",
                    "Individual latent policy kink differences must have the same sign for "
                    "positive-weight interpretation.",
                ]
            )
    else:
        caveats.append(
            "Causal interpretation requires parallel changes in non-policy slope kinks and a "
            "time-stable marginal response at the cutoff."
        )
        if treatment is not None:
            caveats.extend(
                [
                    "Fuzzy DiK additionally requires stable latent policy-schedule composition at "
                    "the cutoff (or valid reweighting).",
                    "Individual latent policy kink changes must have the same sign for "
                    "positive-weight interpretation.",
                ]
            )
    payload = _clean(
        {
            "params": {
                "design": design,
                "outcome": outcome,
                "running": running,
                "treatment": treatment,
                "policy_kink": policy_kink,
                "policy_kink_change": policy_kink_change,
                "time": time,
                "t0": t0,
                "group": group,
                "cutoff": cutoff,
                "bandwidth": bandwidth,
                "degree": degree,
                "kernel": kernel,
                "donut": donut,
                "covariates": covariate_names,
                "weights": weights,
                "cluster": cluster,
                "hac_lags": hac_lags,
                "hc": hc,
                "alpha": alpha,
                "contrast": "right_minus_left",
                "csv": str(csv),
            },
            "estimate": asdict(estimate),
            "identification_caveats": caveats,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    path = out / "kink.json"
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tau_text = "undefined" if not np.isfinite(estimate.tau) else f"{estimate.tau:.4f}"
    se_text = "undefined" if not np.isfinite(estimate.se) else f"{estimate.se:.4f}"
    fs_text = (
        "undefined" if not np.isfinite(estimate.first_stage_F) else f"{estimate.first_stage_F:.2f}"
    )
    typer.echo(
        f"{estimate.method}: tau={tau_text} se={se_text} "
        f"first-stage F={fs_text} weak={estimate.weak_first_stage}"
    )
    typer.echo(f"results: {path}")
    for warning_key in ("autocorrelation_warning", "small_cell_warning"):
        warning = estimate.extras.get(warning_key)
        if warning is not None:
            typer.echo(f"warning: {warning}")
    if not np.isfinite(estimate.tau):
        reason = estimate.extras.get(
            "reason", "the estimand is undefined because its denominator is zero or non-finite"
        )
        typer.echo(f"estimation failed: {reason}")
        raise typer.Exit(code=1)


NOT_YES_NO = "rows with and without treatment are compared, but {} is not either on or off"


@dataclass
class _Places:
    """Where ``natex debias`` measures, and what a reader has to know about it."""

    treatment: str
    outcome: str
    params: dict
    said: list[str]
    data: Dataset | None = None  # None when no cutoff can be used
    found: VKNNResult | None = None  # the places at which the treatment clearly jumps
    label: Callable[[QuasiExperiment], str] | None = None
    axes: list[str] = field(default_factory=list)  # names of the forcing columns
    tested: list[str] | None = None  # columns that must not jump at a place
    why_not: str | None = None  # the reason when there are too few places
    pool: Pool | None = None


def _places_at_cutoffs(
    csv: Path, treatment: str, outcome: str, forcing: list[str], covariates: list[str],
    rng: np.random.Generator,
) -> _Places:
    """Places along the cutoffs that the calibrated search of ``natex discover`` finds."""
    rep, ds, intake = _search_rdd(csv, treatment=treatment, outcome=outcome, forcing=forcing,
                                  covariates=covariates, rng=rng)
    treatment, outcome = ds.spec.treatment, ds.spec.outcome
    at = _Places(treatment, outcome, {"places": "search"}, codes((treatment, outcome), ds.read_as))
    usable = [d for d in rep.designs if d.status in USABLE]
    if not usable or not usable[0].yes_no:
        at.why_not = NOT_YES_NO.format(treatment) if usable else rep.reason
        return at
    roles = {} if intake is None else intake.prep_plan.column_roles
    others = rep.searched["role_space"]["forcing"] if not forcing else forcing
    if len(forcing) == 1:  # it says where to look; any other number may divide what is found
        others = [*forcing, *measurements(ds.df_input, list(ds.df_input.columns))]
    p = at.pool = pool_cutoffs(
        ds.df_input, usable, others=[c for c in others if c not in (treatment, outcome)],
        outcomes=[outcome], ignored=[c for c, role in roles.items() if role == "ignore"], rng=rng)
    at.params |= {"cutoffs": [d.where for d in p.designs], "not_used": p.not_used,
                  "alike_in": p.alike}
    at.said.append(f"Cutoffs of {treatment}: {'; '.join(at.params['cutoffs'])}.")
    at.said += [f"{where} is not used: {why}." for where, why in p.not_used.items()] + p.drawn
    if p.lost > 0.1:
        at.said.append(f"{p.lost:.0%} of the rows do not report {listed(p.axes[1:])} and are left "
                       "out.")
    at.data, at.label, at.axes = p.data.with_outcome(outcome), p.label, p.axes
    at.tested = p.recorded
    at.why_not = p.comparable(rng)[1]
    for name in (treatment, outcome):  # the first count reads no outcome
        at.found = p.places(name)
        at.why_not = at.why_not or p.shortage(at.found, name)
    return at


def _places_of_a_scan(
    csv: Path, treatment: str, outcome: str, forcing: list[str], covariates: list[str],
    rng: np.random.Generator, *, k: int = 50, degree: int = 1, m_prime: int | None = None,
    q_null: int | None = None, k_prime: int = 250, t_side: int = 15,
) -> _Places:
    """Places that the scan of the paper (LoRD3) finds in one half of the rows for the other.
    Its test costs ``q_null`` more scans; a fixed number of candidates goes without."""
    keep = {"covariates": list(dict.fromkeys([*forcing, *covariates]))} if covariates else {}
    table = _dataset(csv, treatment=treatment, outcome=outcome, forcing=forcing or None, **keep)
    treatment = table.spec.treatment
    said = codes((treatment, table.spec.outcome), table.read_as)
    if q_null is None:  # a number of candidates is what the test would choose
        q_null = 19 if m_prime is None else 0
    elif q_null and m_prime:
        said.append("--m-prime is not used, because the test of --q-null chooses the number of "
                    "candidates.")
    m_prime = m_prime or 25
    if not table.treatment_is_binary:
        return _Places(treatment, table.spec.outcome, {"places": "scan"}, said,
                       why_not=NOT_YES_NO.format(treatment))
    ds = _spread_ties(one_row_per_unit(table, rng), rng)
    if ds.n < table.n:
        said.append(one_of_each(ds.n, table.n))
    found = honest_experiments(ds, k=k, degree=degree, m_prime=m_prime, q_null=q_null,
                               k_prime=k_prime, t_side=t_side, rng=rng)
    clear = strong_experiments(ds, found)
    said.append(f"The scan found {found.n_places} place{'s' * (found.n_places != 1)}; {treatment} "
                f"clearly jumps at {clear.n_places}.")
    at = _Places(treatment, ds.spec.outcome, {
        "places": "scan", "k": k, "degree": degree, "m_prime": m_prime, "q_null": q_null,
        "m_prime_used": int(found.accepted.size + found.rejected.size),  # both halves together
        "k_prime": k_prime, "t_side": t_side, "spread": list(ds.spread)}, said, ds, clear,
        axes=ds.spec.forcing,  # names and ids tell nothing
        tested=[c for c in ds.spec.covariates if c not in ds.excluded])
    if len(clear.experiments) > clear.n_places:
        said.append("Each half of the rows finds places for the other, so most are listed twice.")
    where = ds.recorded.Z  # as in the table, not moved apart
    at.label = lambda e: ", ".join(  # what matters most for the side comes first
        f"{at.axes[j]} = {format_number(where[e.center_index, j])}"
        for j in np.argsort(-np.abs(e.normal), kind="stable")[:3])
    if q_null == 0:
        said.append("The places were not tested: a steep smooth rise looks the same as a jump. "
                    "Use --q-null 99, or none of the options of the scan.")
    if (n := clear.n_places) < MIN_PLACES:
        at.why_not = f"{treatment} clearly jumps at {n} place{'s' * (n != 1)}; {NEEDED}"
    return at


@app.command()
def debias(
    csv: Path,
    treatment: str = typer.Option(..., help="treatment column"),
    outcome: str = typer.Option(None, help="outcome column (required for debiasing)"),
    forcing: str = typer.Option(
        None, help="comma-separated columns in which to look for cutoffs; default: all that fit"),
    covariates: str = typer.Option(
        None, help="comma-separated columns to keep besides these; default: all. Leave out what "
                   "the treatment may have changed"),
    grid: int = typer.Option(
        None, min=1, help="points per forcing column at which the effect is predicted; default: at "
                          "500 rows of the table"),
    over: str = typer.Option(
        None, "--map", help="comma-separated columns on which the effect may depend, of those that "
                            "cross a cutoff or tell its places apart; default: all of these"),
    k: int = typer.Option(
        None, min=2, help="scan: rows in a neighborhood (50; the paper takes 200)"),
    degree: int = typer.Option(None, min=1, help="scan: degree of the background model of the "
                                                 "treatment (1; the paper takes 4)"),
    m_prime: int = typer.Option(None, "--m-prime", min=1, help="scan: take this many candidates of "
                                                               "each half without a test"),
    q_null: int = typer.Option(None, "--q-null", min=0, help="scan: tables without a jump behind "
                                                             "the test of its places (19)"),
    k_prime: int = typer.Option(
        None, "--k-prime", min=1, help="scan: rows around a place (250; the paper takes 400 or "
                                       "1,000)"),
    t_side: int = typer.Option(
        None, "--t-side", min=1, help="scan: fewest rows on a side of a place (15; the paper takes "
                                      "30 or 40)"),
    weighting: str = typer.Option("stacking", help="stacking|loo|mll"),
    seed: int = typer.Option(
        0, min=0, help="RNG seed (converted once to the run's single numpy Generator)"),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """DEE debiasing: correct the plain comparison by what happens at cutoffs.

    Finds the cutoffs of the treatment as ``natex discover`` does and divides the rows along
    them into places. The jump in the outcome shows the effect at each place, and so by how much
    the comparison of rows that look alike is wrong there; that error is carried over to the
    other rows and taken away. A place counts when the treatment clearly jumps, but neither the
    number of rows nor any other column. A cutoff counts for nothing when most of its places
    fail, or when another column jumps along the whole of it. With fewer than three places left,
    the reason is given instead of an average effect.

    Any option marked "scan" takes the places from the scan of the paper (LoRD3) instead. It also
    follows borders with bends and corners, but needs a much clearer jump and more time, corrects
    both sides of a place by the same error, and its small places draw the answer towards the
    plain comparison.

    Writes ``out/dee_result.json``: the effect at every place, the average over the rows that
    have a counterpart, and what the plain comparison, both models and their mixture say at the
    rows (or on a ``grid``). NaN values are serialized as null, never 0.
    """
    if outcome is None:
        typer.echo("debias requires --outcome COLUMN (the effect being debiased)")
        raise typer.Exit(code=2)
    if weighting not in ("stacking", "loo", "mll"):
        typer.echo(f"--weighting must be stacking, loo or mll, got {weighting!r}")
        raise typer.Exit(code=2)
    named, kept = (c.split(",") if c else [] for c in (forcing, covariates))
    scan = {name: value for name, value in (
        ("k", k), ("degree", degree), ("m_prime", m_prime), ("q_null", q_null),
        ("k_prime", k_prime), ("t_side", t_side)) if value is not None}
    rng = np.random.default_rng(seed)
    find = _places_of_a_scan if scan else _places_at_cutoffs
    at = find(csv, treatment, outcome, named, kept, rng, **scan)

    # --- are the two sides of every place alike? -------------------------------------
    res = on_map = None
    why, said, p = at.why_not, at.said, at.pool
    mapped = list(dict.fromkeys(over.split(","))) if over else at.axes
    in_units = p.in_units if p else np.asarray
    diagnostics: dict = {"places_dropped": []}
    if at.data is not None:
        tested = check_places(at.data, at.found, rng, at.tested, at.label, p.also if p else ())
        said += tested.sentences(at.treatment, " (--covariates names the columns to keep)")
        # at a line in several columns the search counts the rows near one point only
        if tested.few and p and all(d.sorting.passed and len(d.running) == 1 for d in p.designs):
            said.append(f"Along {'the' if len(p.designs) == 1 else 'each'} whole cutoff their "
                        "number does not jump.")
        if why is None and (n := tested.kept.n_places) < MIN_PLACES:
            why = f"{n} place{'s' * (n != 1)} passed these tests; {NEEDED}"
        # --- the correction ----------------------------------------------------------
        if unknown := [c for c in mapped if c not in at.axes]:
            typer.echo(f"--map cannot use {listed(unknown)}: choose from {', '.join(at.axes)}")
            raise typer.Exit(code=2)
        how = {"cutoffs": p.cutoffs if p else (), "weighting": weighting, "balance_alpha": None,
               "over": [at.axes.index(c) for c in mapped]}
        res = on_map = dee_debias(at.data, None, tested.kept, **how, rng=rng)
        diagnostics = res.diagnostics | {"places_dropped": tested.dropped}
        why = why or settled(diagnostics.get("share_comparable", 1.0), at.axes, at.treatment)
        why = why or diagnostics.get("reason")
        lattice = None if grid is None else _lattice(at.data.recorded.Z, grid)
        if grid is not None and lattice is None:
            said.append(f"{grid} points in each of {len(at.axes)} columns would be too many, so "
                        "predictions are made for rows of the table.")
        if lattice is not None or why is not None:  # without an answer there is no map either
            on_map = dee_debias(at.data, lattice, tested.kept if why is None else replace(
                tested.kept, experiments=[], accepted=tested.kept.accepted[:0]), **how, rng=rng)
    if why is not None:
        diagnostics["reason"] = why

    # --- what it says ------------------------------------------------------------------
    average = dict.fromkeys(("plain", "effect", "se", "ci_low", "ci_high", "debiased", "direct"),
                            float("nan")) if why else res.average_effect()
    by_places, by_cutoffs, p_same = [], [], float("nan")
    if res is not None:
        labels = [at.label(e) for e in res.vknn.experiments]
        by_places = by_place(res, [labels[i] for i in np.flatnonzero(res.used)])
        by_cutoffs = p.by_cutoff(res) if p else []
        p_same = agreement(by_cutoffs if len(by_cutoffs) > 1 else by_places)
    yes_no = at.data is not None and set(at.data.y[np.isfinite(at.data.y)]) <= {0.0, 1.0}
    result = [f"no corrected effect: {why}"]
    if why is None:
        divided = p.along[0].name if p and p.along[0] else None
        result = [where_it_differs(by_cutoffs, p_same, divided, average["plain"], yes_no).strip()]
        if others := [c for c in at.axes if c not in mapped]:
            result.append(f"The effect was mapped over {listed(mapped)} alone, assuming that "
                          "neither the effect nor the error of the plain comparison depends on "
                          f"{listed(others)} among rows alike in {listed(mapped)}. If one of them "
                          "does, the average is off and its interval too narrow.")
        elif p and (assumed := p.assumes(res)):
            result.append(assumed)
        if p and (also := [c for c in p.moved if c in p.recorded]):
            result.append(f"Rows were not made alike in {listed(also)}, because that may be a "
                          f"result of {at.treatment}.")
        if p:
            result.append(p.said_by_rule(at.outcome))
        if p is None:
            result.append("A scan finds places, not whole cutoffs, so both sides of a place were "
                          "corrected by the same error: if the plain comparison is wrong by "
                          "different amounts on the two sides, the average is off. Its places hold "
                          "few rows, and luck in who is treated there draws the answer towards the "
                          "plain comparison.")
        share = diagnostics["share_comparable"]
        partly = f" that have a counterpart ({share:.0%})" if share < 0.9 else ""
        plain, effect, low, high = (size_text(average[x], yes_no) for x in (
            "plain", "effect", "ci_low", "ci_high"))
        result.append(f"Average effect over the rows{partly}: plain comparison {plain}, corrected "
                      f"{effect} (95% interval {low} to {high}).")

    def _mean_sd(mean: np.ndarray, posterior) -> dict:
        nothing = np.full(mean.shape[0], np.nan)
        return {"mean": mean, "sd": nothing if posterior is None else np.sqrt(posterior.var)}

    payload = {
        "params": {**at.params, "map": mapped, "grid": grid, "weighting": weighting,
                   "seed": seed, "csv": str(csv)},
        "average": average, "p_same_effect": p_same, "cutoffs": by_cutoffs,
        "said": [*said, *filter(None, result)], "diagnostics": diagnostics, "experiments": [],
        "weights": {"w_debias": float("nan"), "strategy": weighting, "detail": {"reason": why}},
        "grid": {"columns": at.axes, "query": []},
    }
    if res is not None:
        payload["weights"] = {"w_debias": res.weights.w_debias, "strategy": res.weights.strategy,
                              "detail": res.weights.detail}
        centers = in_units(at.data.recorded.Z)
        payload["experiments"] = [
            {
                "place": label,
                "center_z": centers[e.center_index].tolist(),
                "llr": e.llr,
                "n_members": int(len(e.members)),
                "tau": eff.tau,
                "se": eff.se,
                "first_stage_t": eff.first_stage_t,
                "weak_instrument": eff.weak_instrument,
                "used": used,
                "obs_cate": obs,
                "bias_obs": bias,
                "noise_var": nv,
            }
            for label, e, eff, used, obs, bias, nv in zip(
                labels, res.vknn.experiments, res.effects, res.used.tolist(),
                res.obs_at_centers, res.bias_obs, res.noise_var, strict=True,
            )
        ]
        mix = on_map.mixture
        payload["grid"] |= {
            "query": in_units(on_map.query),
            "cate_raw": on_map.cate_raw,
            "cate_debiased": _mean_sd(on_map.cate_debiased, mix and mix.post_a),
            "cate_direct": _mean_sd(on_map.cate_direct, mix and mix.post_b),
            "mixture": _mean_sd(np.full(on_map.cate_raw.shape[0], np.nan) if mix is None
                                else mix.mean, mix),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "dee_result.json").write_text(json.dumps(_clean(payload), indent=1))

    for sentences in (said, result):
        for sentence in filter(None, sentences):
            typer.echo(fill(sentence, 110, subsequent_indent="  "))
        if by_places and sentences is said:
            _echo_places(by_places, yes_no)
    typer.echo(f"results: {out / 'dee_result.json'}")


def _lattice(Z: np.ndarray, n: int) -> np.ndarray | None:
    """``n`` values of every column, from its lowest to its highest, in all combinations; None
    when these are too many."""
    if n ** Z.shape[1] > 20_000:
        return None
    axes = [np.linspace(z.min(), z.max(), n) for z in Z.T]
    return np.column_stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")])


def _echo_places(places: list[dict], yes_no: bool) -> None:
    """The effect at every place as a small table, that on a yes/no outcome in percentage
    points."""
    rows = [("place", "rows", "effect" + " (% points)" * yes_no, "95% interval",
             "plain comparison")] + [
        (e["place"], str(e["rows"]), size_text(e["effect"], yes_no, ""),
         " to ".join(size_text(end, yes_no, "") for end in e["interval"]),
         size_text(e["plain"], yes_no, "")) for e in places]
    wide = [max(len(row[j]) for row in rows) for j in range(5)]
    for first, *rest in rows:
        cells = [text.rjust(w) for text, w in zip(rest, wide[1:], strict=True)]
        typer.echo("  ".join([first.ljust(wide[0]), *cells]))


@app.command()
def instruments(
    csv: Path,
    treatment: str = typer.Option(..., help="treatment column (the endogenous regressor)"),
    pool: str = typer.Option(
        None, help="comma-separated candidate instruments; "
                   "default: all numeric columns except treatment/outcome/controls"
    ),
    controls: str = typer.Option(None, help="comma-separated control columns"),
    outcome: str = typer.Option(
        None, help="outcome column; omit for selection only (discovery never reads the outcome)"
    ),
    honest: bool = typer.Option(
        True, "--honest/--no-honest",
        help="select on one half of the rows, estimate on the other",
    ),
    lam: str = typer.Option("plugin", help="plugin|cv|<positive float>"),
    seed: int = typer.Option(0, help="RNG seed (converted once to the run's single numpy "
                                     "Generator)"),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """Choose instruments from many candidates with the Lasso, then estimate with them.

    One half of the rows picks the instruments that move the treatment, without reading the
    outcome. With ``--outcome``, the other half then gives the 2SLS effect, the
    Anderson-Rubin interval (valid for weak instruments) and, with several instruments, the
    test whether they agree (Hansen J). Rows that share one draw of an instrument stay in the
    same half, and errors count such groups instead of rows. A single instrument needs no
    choice, so all rows are used. ``--no-honest`` picks and estimates on all rows and says so
    in the file. Writes ``out/instruments.json``. The survey (``--instrument``) does the same
    for every treatment and outcome, with a verdict.
    """
    df = _read(csv)
    controls_list = [c.strip() for c in controls.split(",")] if controls else None
    if pool:
        pool_list = [c.strip() for c in pool.split(",")]
    else:
        excluded = {treatment, *(controls_list or []), *([outcome] if outcome else [])}
        pool_list = [
            c for c in df.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
        ]
    lam_arg: float | str = lam
    if lam not in ("plugin", "cv"):
        try:
            lam_arg = float(lam)
        except ValueError:
            typer.echo(f"--lam must be 'plugin', 'cv', or a positive float, got {lam!r}")
            raise typer.Exit(code=2) from None
    rng = np.random.default_rng(seed)
    try:
        res = discover_instruments(
            df, treatment, pool_list, outcome=outcome, controls=controls_list,
            honest=honest, lam=lam_arg, rng=rng,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    search = res.search
    loadings = np.asarray(search.loadings, dtype=float)
    est = res.estimate
    payload = _clean(
        {
            "params": {"treatment": treatment, "pool": pool_list, "controls": controls_list,
                       "outcome": outcome, "honest": honest, "lam": lam, "seed": seed,
                       "csv": str(csv)},
            "selection": {
                "selected": search.selected,
                "lam": search.lam,
                "lam_source": search.extras.get("lam_source"),
                "n_pool": len(pool_list),
                "loadings": {
                    "min": float(loadings.min()) if loadings.size else None,
                    "median": float(np.median(loadings)) if loadings.size else None,
                    "max": float(loadings.max()) if loadings.size else None,
                },
                "first_stage_F": search.first_stage_F,
                "partial_r2": search.partial_r2,
                "weak": search.weak,
                "n_iter": search.n_iter,
                "dropped_zero_variance": search.extras.get("dropped_zero_variance", []),
            },
            "split": {"honest": res.honest, "n_discovery": res.n_discovery,
                      "n_estimation": res.n_estimation},
            "estimate": None if est is None else {
                "tau": est.tau, "se": est.se, "ci": list(est.ci),
                "ar_ci": list(est.ar_ci) if est.ar_ci is not None else None,
                "ar_kind": est.ar_kind,
                "j_stat": est.j_stat, "j_p": est.j_p, "j_df": est.j_df,
                "first_stage_F": est.first_stage_F, "partial_r2": est.partial_r2,
                "weak_instrument": est.weak_instrument, "n_used": est.n_used,
                "redundant_controls": est.extras.get("redundant_controls", 0),
                "reason": est.extras.get("reason"),  # why there is no estimate, else null
            },
            # None when honest; the post-selection warning string when --no-honest.
            "caveat": res.extras.get("caveat"),
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "instruments.json").write_text(json.dumps(payload, indent=1))
    names = ", ".join(search.selected) if search.selected else "(none)"
    typer.echo(f"selected {len(search.selected)}/{len(pool_list)} instruments: {names}")
    typer.echo(
        f"lam={search.lam:.3f} ({search.extras.get('lam_source', 'n/a')})  "
        f"first-stage F={search.first_stage_F:.2f}  "
        f"partial R2={search.partial_r2:.4f}  weak={search.weak}"
    )
    if res.honest:
        typer.echo(f"honest split: {res.n_discovery} discovery / {res.n_estimation} estimation "
                   "rows")
    else:
        typer.echo(f"CAVEAT: {res.extras['caveat']}")
    if est is not None and "reason" in est.extras:
        typer.echo(f"no estimate: {est.extras['reason']}")
    elif est is not None:
        ar = (f"AR CI=({est.ar_ci[0]:.3f},{est.ar_ci[1]:.3f})" if est.ar_ci is not None
              else f"AR set: {est.ar_kind}")
        j_txt = "n/a (just-identified)" if est.j_p is None else f"{est.j_p:.3f}"
        typer.echo(
            f"2SLS tau={est.tau:.3f} CI=({est.ci[0]:.3f},{est.ci[1]:.3f})  {ar}  J p={j_txt}"
        )
        if redundant := est.extras.get("redundant_controls"):
            typer.echo(f"{redundant} of the controls follow from the others and add nothing")
    typer.echo(f"results: {out / 'instruments.json'}")


@app.command()
def donors(
    csv: Path,
    outcome: str = typer.Option(..., help="outcome column (the panel series being matched)"),
    unit: str = typer.Option(..., help="panel unit column"),
    time: str = typer.Option(..., help="panel time column"),
    treated_unit: str = typer.Option(..., "--treated-unit", help="the treated unit's value in the "
                                                                 "UNIT column"),
    t0: float = typer.Option(..., help="first post-treatment time"),
    n_donors: int = typer.Option(
        None, "--n-donors",
        help="top-k donors by pre-trend score; default: all complete candidates",
    ),
    scoring: str = typer.Option("rmse", help="rmse|corr"),
    placebo: bool = typer.Option(
        True, "--placebo/--no-placebo", help="Abadie in-space RMSPE-ratio placebo test"
    ),
    exclude_poor_fit: float = typer.Option(
        None, "--exclude-poor-fit",
        help="drop placebos with pre-RMSPE > MULT x the treated unit's",
    ),
    out: Path = typer.Option(Path("out"), help="output directory"),
):
    """Synthetic-control donor selection, ATT and in-space placebo inference.

    Builds the unit-by-time outcome matrix, scores every complete donor
    candidate against the treated pre-trajectory, fits simplex weights on the
    top pool, and reports the counterfactual gap and post-period ATT
    (:mod:`natex.iv.donors`). With ``--placebo`` (default) every complete
    candidate is refit as pseudo-treated under the identical selection rule
    and the +1-rank two-sided RMSPE-ratio p-value is reported; ``--no-placebo``
    omits the block. Writes ``out/donors.json`` (NaN as null, never 0).
    Deterministic: no rng anywhere in the donor path.
    """
    df = _read(csv)
    try:
        Y, units, times = unit_time_matrix(df, unit, time, outcome)
        treated: object = treated_unit
        if units.dtype.kind in "iuf" and treated_unit not in units:
            # numeric unit labels arrive as a string from the CLI
            try:
                treated = float(treated_unit)
            except ValueError:
                pass  # fall through: select_donors reports the unmatched unit
        res = select_donors(
            Y, units, times, treated, t0, n_donors=n_donors, scoring=scoring
        )
        rep = (
            sc_placebo_test(
                Y, units, times, treated, t0, n_donors=n_donors, scoring=scoring,
                exclude_poor_fit=exclude_poor_fit,
            )
            if placebo
            else None
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    placebo_block = None
    if rep is not None:
        placebo_block = {
            "p_value": rep.p_value,
            "ratio_treated": rep.ratio_treated,
            "n_used": int(rep.ratios.size),
            "n_skipped": rep.n_skipped,
            "n_placebo_candidates": rep.extras["n_placebo_candidates"],
            "poor_fit_units": rep.extras["poor_fit_units"],
            "exclude_poor_fit": exclude_poor_fit,
            # usable placebos sorted by descending post/pre RMSPE ratio
            "ratios": [
                {"unit": u, "ratio": r}
                for u, r in zip(rep.placebo_units, rep.ratios.tolist(), strict=True)
            ],
        }
    payload = _clean(
        {
            "params": {"outcome": outcome, "unit": unit, "time": time,
                       "treated_unit": treated_unit, "t0": t0, "n_donors": n_donors,
                       "scoring": scoring, "placebo": placebo,
                       "exclude_poor_fit": exclude_poor_fit, "csv": str(csv)},
            "treated_unit": res.treated_unit,
            "t0": res.t0,
            "scores": [
                {"unit": s.unit, "pre_rmse": s.pre_rmse, "pre_corr": s.pre_corr,
                 "rank": s.rank}
                for s in res.scores
            ],
            "donors": list(res.donors),
            "weights": [
                {"unit": u, "weight": w}
                for u, w in zip(res.donors, res.weights.tolist(), strict=True)
            ],
            "pre_rmspe": res.pre_rmspe,
            "post_rmspe": res.post_rmspe,
            "att_post": res.att_post,
            "times": res.times,
            "effect_by_time": res.effect_by_time,
            "diagnostics": res.extras,
            **({"placebo": placebo_block} if placebo_block is not None else {}),
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "donors.json").write_text(json.dumps(payload, indent=1))
    if "failure" in res.extras:
        typer.echo(f"donor selection failed: {res.extras['failure']}")
    else:
        top = ", ".join(
            f"{u} w={w:.2f}" for u, w in zip(res.donors[:8], res.weights.tolist(), strict=False)
        )
        typer.echo(
            f"donors {len(res.donors)}/{res.extras['n_candidates']} candidates: {top}"
        )
    typer.echo(
        f"pre RMSPE={res.pre_rmspe:.3f}  post RMSPE={res.post_rmspe:.3f}  "
        f"ATT(post)={res.att_post:.3f}"
    )
    if rep is not None:
        typer.echo(
            f"placebo: p={rep.p_value:.3f}  treated ratio={rep.ratio_treated:.2f}  "
            f"usable placebos={rep.ratios.size} (skipped {rep.n_skipped})"
        )
    typer.echo(f"results: {out / 'donors.json'}")


def _discover_did(
    csv: Path,
    *,
    treatment: str,
    outcome: str | None,
    forcing: str | None,
    covariates: str | None,
    q: int,
    seed: int,
    degree: int | None,
    time: str | None,
    unit: str | None,
    bins: int,
    windows: str | None,
    restarts: int,
    method: str,
    model: str,
    out: Path,
    fallback_inference: str | None = None,
) -> None:
    """SuDDDS branch of ``discover``: scan + validation battery + effects.

    Runs :func:`natex.did.suddds.suddds_scan`, calibrates the max-LLR with
    :func:`natex.validate.panel.panel_randomization_test` (Q=``--q``), runs
    the composition, anticipation and side checks on the top discovery, and — when
    an outcome column is given — :func:`natex.did.effects.did_effect` plus the
    studentized :func:`natex.did.effects.tau_randomization_test` for each of
    the dd/synthetic/gess controls. The results bundle always reports what was
    searched (windows grid, restarts, method, model, dims, bin counts —
    spec 6b obligation) and what was left out.
    """
    if time is None:
        typer.echo("--design did requires --time COLUMN (the panel time variable)")
        raise typer.Exit(code=2)
    ds = _dataset(
        csv, treatment=treatment, outcome=outcome,
        forcing=forcing.split(",") if forcing else [],
        # Issue #35: --covariates/--dims restricts the panel dims (build_panel
        # derives dims from spec.covariates minus time/unit), keeping a string
        # label or NaN-bearing extra metric out of the subset-search space.
        covariates=covariates.split(",") if covariates else "auto",
        time=time, unit=unit,
    )
    treatment, outcome = ds.spec.treatment, ds.spec.outcome
    rng = np.random.default_rng(seed)
    if degree is None:  # as in natex.discover: a trend would take part of a yes/no step away
        degree = 0 if ds.treatment_is_binary else 1
    panel = build_panel(ds, bins=bins)
    if not covariates:  # the file has columns that never became covariates
        used = {*ds.spec.covariates, *panel.left_out, treatment, outcome, time, unit}
        panel.left_out |= why_left_out(
            ds.df_input, [c for c in ds.df_input if c not in used], time, unit)
    # Issue #10: audit-19 Bernoulli auto-matching conflicts with single_delta's
    # Gaussian profile GLR on binary treatments — resolve the default
    # combination exactly as natex.discover does (shared helper, 405a7ae);
    # an explicit --model bernoulli still raises inside suddds_scan.
    model = resolve_default_model(model, method)
    with _plain_refusal():
        res = suddds_scan(
            ds, windows=_widths(windows), restarts=restarts, model=model, method=method,
            bins=bins, degree=degree, rng=rng, panel=panel,
        )
    for note in res.notes:
        typer.echo(note)
    if not res.discoveries:
        typer.echo(f"no qualifying discovery (no group whose {treatment} changed differently from "
                   "the others'); nothing to report")
        raise typer.Exit(code=1)
    with _plain_refusal():
        rand = panel_randomization_test(
            ds, res, Q=q, rng=rng, scan_kwargs={"bins": bins, "degree": degree}
        )
    top = res.discoveries[0]
    comp = composition_test(panel, top)
    antic, side = anticipation_test(panel, top), side_test(panel, top)
    # what describes a unit never changes; without units the mix of the rows in a group can
    mix = None if panel.unit_name else placebo_dimension_tests(panel, top, rng=rng)
    run = {"composition": comp, "anticipation": antic, "side": side} | (
        {"placebo": mix} if mix else {})
    checks = {f"{name}_passed": check.passed for name, check in run.items()} | {
        "check_notes": {name: check.note for name, check in run.items() if check.note}}
    effects = {}
    if ds.y is not None:
        for control in ("dd", "synthetic", "gess"):
            eff = did_effect(panel, top, control=control)
            tau_rand = tau_randomization_test(
                panel, top, control=control, rng=rng, fallback=fallback_inference
            )
            effects[control] = {
                "tau": eff.tau, "se": eff.se, "p": tau_rand.p_value,
                "pre_mse": eff.pre_mse, "dose": eff.dose,
                # Issue #37: when the randomization test refuses (p = NaN,
                # e.g. a few-unit panel), record WHY in the payload.
                **({"p_refusal": tau_rand.extras["refusal"]}
                   if "refusal" in tau_rand.extras else {}),
                # Issue #55: which fallback ran (or why it also refused).
                **({"fallback_inference": tau_rand.extras["fallback_inference"]}
                   if "fallback_inference" in tau_rand.extras else {}),
            }
    payload = _clean(
        {
            # Issue #29: roles recorded alongside time/unit — paper/brief read them.
            # Issue #35: covariates records the resolved scan space.
            "params": {"design": "did", "treatment": treatment, "outcome": outcome,
                       "forcing": list(ds.spec.forcing),
                       "covariates": list(ds.spec.covariates),
                       "q": q, "seed": seed, "degree": degree,
                       "time": time, "unit": unit, "bins": bins, "windows": windows,
                       "restarts": restarts, "method": method, "model": model,
                       "fallback_inference": fallback_inference,
                       "csv": str(csv)},
            "did": {
                "scan": {"model": res.model, "method": res.method,
                         "p_value": rand.p_value,
                         "not_tested": rand.note or None,
                         "observed_max_llr": rand.observed_max_llr,
                         "null_kind": rand.null_kind},
                "discoveries": [
                    {"subset_values": d.subset_values, "t0": d.t0,
                     "window": d.window, "llr": d.llr}
                    for d in res.top(20)
                ],
                "validation": {
                    "composition_p": comp.p_value,
                    "anticipation_shifts": list(antic.shifts),
                    "anticipation_p_holm": antic.p_holm.tolist(),
                    "early_move": {"possible": antic.possible, "change": antic.change},
                    **({"placebo_p_holm": mix.p_holm} if mix else {}),
                    **checks,
                },
                "effects": effects,
                # spec 6b: always report what was searched.
                "searched": {
                    "windows": list(res.windows), "restarts": res.restarts,
                    "method": res.method, "model": res.model,
                    "dims": list(panel.dim_names),
                    "bin_counts": dict(zip(panel.dim_names, panel.dim_sizes)),
                    "left_out": panel.left_out,
                    "complete": res.complete, "notes": res.notes,
                },
            },
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, indent=1))
    p = f"named, not tested: {rand.note}" if rand.note else f"scan p={rand.p_value:.2g}"
    typer.echo(f"model={res.model}  max LLR={rand.observed_max_llr:.2f}  {p}")
    typer.echo(f"top subset: {top.subset_values}  t0={top.t0:g}  W={top.window:g}")
    typer.echo("; ".join(f"{name} check {did_check(checks, name)}"
                         for name in run if name != "side"))
    if side.passed is False:
        typer.echo(f"not clear who changed: {side.note}")
    if effects:
        e = effects["dd"]
        # Issue #37: a bare 'p=nan' hid the randomization-test refusal; name
        # the reason and the manual remedy instead (diagnosis: PR #46).
        if np.isnan(e["p"]):
            p_txt = (
                "— (randomization test refused: "
                f"{e.get('p_refusal', 'see results.json')} — "
                "run a manual placebo-in-space battery)"
            )
        else:
            p_txt = f"{e['p']:.3f}"
        typer.echo(
            f"dd tau={e['tau']:.3f} p={p_txt} "
            f"(synthetic tau={effects['synthetic']['tau']:.3f}, "
            f"gess tau={effects['gess']['tau']:.3f})"
        )
        if e["dose"] is not None:
            typer.echo(f"tau is the effect per unit of {treatment}, which changed by "
                       f"{e['dose']:.3g} in this subset")
    typer.echo(f"results: {out / 'results.json'}")


@app.command()
def paper(
    bundle: Path = typer.Option(..., "--bundle",
        help="results bundle dir (ResultsBundle.save, or a discover --out dir)"),
    format: str = typer.Option("md", help="md|latex; latex also compiles when tectonic is on PATH"),
    out: Path = typer.Option(None, help="output dir; default BUNDLE/paper"),
):
    """Render the AI-draft paper from a results bundle (markdown always works)."""
    if format not in ("md", "latex"):
        typer.echo(f"--format must be md or latex, got {format!r}")
        raise typer.Exit(code=2)
    try:
        loaded = ResultsBundle.load(bundle)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        # ValueError covers json.JSONDecodeError (its subclass).
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    try:
        result = render_paper(loaded, format=format, out_dir=out)
    except ImportError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    artifact = result.markdown if result.markdown is not None else result.tex
    typer.echo(f"paper: {artifact}")
    if result.pdf is not None:
        typer.echo(f"pdf: {result.pdf}")
    elif result.tex is not None:
        typer.echo(result.message)  # tectonic skip/failure message, verbatim
    typer.echo("review before sharing — AI-generated draft")


@app.command()
def brief(
    bundle: Path = typer.Option(..., "--bundle",
        help="results bundle dir (ResultsBundle.save, or a discover --out dir)"),
    out: Path = typer.Option(None,
        help="output dir or .md path; default BUNDLE/research-brief.md"),
):
    """Write the deep-research handoff brief (research-brief.md) from a results bundle."""
    try:
        loaded = ResultsBundle.load(bundle)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        # ValueError covers json.JSONDecodeError (its subclass).
        typer.echo(str(exc))
        raise typer.Exit(code=2) from None
    path = research_brief(loaded, out if out is not None else bundle)
    typer.echo(f"brief: {path}")
    typer.echo("hand this file to your deep-research tooling; verify everything it returns")
