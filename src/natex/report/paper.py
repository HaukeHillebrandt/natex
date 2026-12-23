"""Paper renderer under the ``report`` extra (spec section 7).

Everything here RENDERS numbers already computed by discover/validate/
estimate — no new inference. jinja2 is imported lazily (:func:`_env`), so
importing this module works on a core-only install; calling
:func:`render_paper` without the extra raises ImportError naming
``natex-discovery[report]``.

The context builder :func:`_paper_context` is a pure dict function (fully
testable without jinja2). Every number passes through :func:`_fmt`: finite
values become fixed-significant-digit strings, missing values become an em
dash — the strings "nan" and "None" never reach a rendered page. Locations
(T0, cutoffs, time ranges, subset values) go through :func:`_fmt_loc`, which
does not round them to three digits.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from natex.report.bundle import ResultsBundle

BANNER = "AI-generated draft — verify all claims before circulation"

_CARDS = {"rdd": "lord3.md", "did": "suddds.md"}  # design -> method card file
_EM = "—"
_FORMATS = ("md", "latex")
_REPORT_EXTRA_MSG = (
    'render_paper requires the report extra: pip install "natex-discovery[report]"'
)

_REFERENCES = (
    "Herlands, W., McFowland III, E., Wilson, A. G., & Neill, D. B. (2018). "
    "Automated Local Regression Discontinuity Design Discovery. In Proceedings "
    "of the 24th ACM SIGKDD International Conference on Knowledge Discovery & "
    "Data Mining (KDD '18), 1512-1520.",
    "Herlands, W. (2019). Change modeling for understanding our world and the "
    "counterfactual one(s). PhD thesis, Carnegie Mellon University.",
    "Jakubowski, B., Somanchi, S., McFowland III, E., & Neill, D. B. (2023). "
    "Exploiting Discovered Regression Discontinuities to Debias "
    "Conditioned-on-observable Estimators. Journal of Machine Learning Research.",
)

_CORRECTIONS_NOTE = (
    "Corrections vs the printed papers: natex deviates from the published "
    "formulas wherever the two-model math audit found errors — "
    "`docs/math_audit_final.md` is the authoritative document (it wins every "
    "conflict) and the README section \"Corrections vs the papers\" lists the "
    "headline repairs. In particular, every scan p-value reported here is a "
    "+1-rank Monte Carlo estimate against a fitted null (a parametric "
    "bootstrap), never an exact randomization p-value (audit item 1). It is "
    "valid for one configuration: the p-value of the best of several is also "
    "multiplied by the number of configurations scanned."
)


@dataclass(frozen=True)
class PaperResult:
    markdown: Path | None
    tex: Path | None
    pdf: Path | None
    compiled: bool
    message: str


_TABLE_OMITTED = "(table omitted in LaTeX rendering --- see the markdown card)"
_TECTONIC_MISSING = (
    "tectonic not found — wrote paper.tex; install tectonic "
    "(https://tectonic-typesetting.github.io) to compile, or use --format md"
)

_CODE_RE = re.compile(r"`([^`]*)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_EMPH_RE = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_ITEM_RE = re.compile(r"^[-*]\s+(.*)$")
_HEADINGS = {
    1: r"\section*",
    2: r"\subsection*",
    3: r"\subsubsection*",
    4: r"\paragraph",
}


def texesc(s) -> str:
    """Escape LaTeX specials in ORDER (backslash first): ``\\ { } & % $ # _ ~ ^``.

    Em/en dashes are additionally normalized to the LaTeX en-dash ligature
    ``--`` so :func:`_fmt`'s missing-value em dash renders as an en dash in
    tables (plan contract) and prose stays inside Latin Modern's glyph set.
    NOT idempotent (escaping twice escapes the introduced backslashes) —
    apply exactly once, at render time. No character is ever dropped.
    """
    s = str(s)
    s = s.replace("\\", "\x00")  # sentinel: keep introduced braces unescaped
    s = s.replace("{", r"\{").replace("}", r"\}")
    s = s.replace("\x00", r"\textbackslash{}")
    for ch, rep in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        s = s.replace(ch, rep)
    return s.replace("—", "--").replace("–", "--")


def _tex_emph(text: str) -> str:
    parts = _EMPH_RE.split(text)
    return "".join(
        texesc(p) if i % 2 == 0 else r"\emph{" + texesc(p) + "}"
        for i, p in enumerate(parts)
    )


def _tex_bold(text: str) -> str:
    parts = _BOLD_RE.split(text)
    return "".join(
        _tex_emph(p) if i % 2 == 0 else r"\textbf{" + _tex_emph(p) + "}"
        for i, p in enumerate(parts)
    )


def _tex_prose(text: str) -> str:
    """Non-code fragment: [t](u) -> t\\footnote{\\texttt{u}}, then bold/emph."""
    pieces = _LINK_RE.split(text)  # [text, label, url, text, label, url, ...]
    out: list[str] = []
    i = 0
    while i < len(pieces):
        if i % 3 == 0:
            out.append(_tex_bold(pieces[i]))
            i += 1
        else:
            label, url = pieces[i], pieces[i + 1]
            out.append(_tex_bold(label) + r"\footnote{\texttt{" + texesc(url) + "}}")
            i += 2
    return "".join(out)


def _tex_inline(line: str) -> str:
    """One markdown line -> LaTeX: code spans first, prose rules elsewhere."""
    parts = _CODE_RE.split(line)
    return "".join(
        _tex_prose(p) if i % 2 == 0 else r"\texttt{" + texesc(p) + "}"
        for i, p in enumerate(parts)
    )


def _md_to_tex(md: str) -> str:
    """Minimal, bounded markdown -> LaTeX for method-card bodies ONLY.

    LOSSY BY DESIGN: #/##/###/#### become starred sections (\\paragraph for
    ####); ``code`` -> \\texttt; **b** -> \\textbf; *i* -> \\emph; ``-``/``*``
    bullets -> itemize (blank/indented lines inside a list stay inside it as
    item continuations); [t](u) -> t\\footnote{\\texttt{u}}; markdown tables
    are replaced by one omission marker pointing at the markdown card; every
    other line is texesc'd verbatim. Numbered lists, nesting, and block
    quotes degrade to escaped plain text.
    """
    out: list[str] = []
    in_list = False
    in_table = False
    for line in md.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            if not in_table:
                if in_list:
                    out.append(r"\end{itemize}")
                    in_list = False
                out.append(_TABLE_OMITTED)
                in_table = True
            continue
        in_table = False
        heading = _HEADING_RE.match(stripped)
        item = _ITEM_RE.match(stripped)
        if in_list and not item:
            # blank or indented lines continue the current item; anything
            # else (heading, new paragraph at column 0) closes the list
            if stripped and not line.startswith(" "):
                out.append(r"\end{itemize}")
                in_list = False
        if heading is not None:
            if in_list:
                out.append(r"\end{itemize}")
                in_list = False
            cmd = _HEADINGS[len(heading.group(1))]
            out.append(cmd + "{" + _tex_inline(heading.group(2)) + "}")
        elif item is not None:
            if not in_list:
                out.append(r"\begin{itemize}")
                in_list = True
            out.append(r"\item " + _tex_inline(item.group(1)))
        else:
            out.append(_tex_inline(line))
    if in_list:
        out.append(r"\end{itemize}")
    return "\n".join(out)


def _compile_tex(tex: Path, timeout: int = 300) -> tuple[Path | None, bool, str]:
    """Compile ``tex`` with tectonic when present; NEVER raises for a missing
    or failed compiler. Returns ``(pdf_or_None, compiled, message)``."""
    exe = shutil.which("tectonic")
    if exe is None:
        return None, False, _TECTONIC_MISSING
    try:
        proc = subprocess.run(
            [exe, tex.name], cwd=tex.parent,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, False, f"tectonic timed out after {timeout}s compiling {tex.name}"
    if proc.returncode != 0:
        return None, False, (proc.stdout + proc.stderr)[-2000:]
    pdf = tex.with_suffix(".pdf")
    if not pdf.is_file():
        return None, False, "tectonic reported success but wrote no PDF"
    return pdf, True, "compiled"


def _fmt(x, nd: int = 3) -> str:
    """Render-safe value: finite numbers to ``nd`` significant digits, bools
    to yes/no, missing/non-finite to an em dash — never "nan"/"None"."""
    if x is None:
        return _EM
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        s = str(x)
        return s if s else _EM
    if not math.isfinite(v):
        return _EM
    return f"{v:.{nd}g}"


def _fmt_loc(x) -> str:
    """Render-safe LOCATION or label (T0, cutoff, window, subset value): whole
    numbers in full, other numbers to 10 significant digits, strings unchanged
    ("5112" is a code, not a number); missing/non-finite to an em dash."""
    if isinstance(x, str):
        return _EM if x.strip().lower() in ("", "nan") else x
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return _fmt(x, nd=10)


def _cards_dir(explicit: str | Path | None) -> Path | None:
    """Method-card directory: explicit arg, else the repo checkout relative to
    this file (src layout, works for editable installs), else cwd, else None
    (installed wheel without a checkout -> placeholder text)."""
    if explicit is not None:
        return Path(explicit)
    repo = Path(__file__).resolve().parents[3] / "docs" / "method_cards"
    if repo.is_dir():
        return repo
    cwd = Path.cwd() / "docs" / "method_cards"
    if cwd.is_dir():
        return cwd
    return None


def _candidate_label(cand: dict) -> str:
    """Human-readable one-line label for a candidate dict (coverage lists).

    Missing fields render as an em dash — a plain single-scan bundle (F-D1)
    does not record the treatment column name, and "None" must never reach
    the page.
    """
    treatment = cand.get("treatment") or _EM
    if cand.get("design") == "rdd":
        forcing = ", ".join(cand.get("forcing") or []) or _EM
        return f"rdd: {treatment} ~ {forcing}"
    label = f"did: {treatment} over {cand.get('time') or _EM}"
    unit = cand.get("unit")
    return label if unit is None else f"{label} by {unit}"


def _best_config(results: dict) -> dict | None:
    """The best configuration's record, or None when nothing was scanned."""
    configs = [c for c in (results.get("configs") or []) if isinstance(c, dict)]
    idx = results.get("best_index")
    return configs[int(idx)] if idx is not None and 0 <= int(idx) < len(configs) else None


def _reported_data(results: dict) -> dict | None:
    """The ``data`` block, always describing the best configuration.

    Bundles saved before natex recorded the winner there hold the dataset the
    run STARTED from; roles and row count then come from the winner's own
    record, and its covariates (not recorded) stay missing.
    """
    data, best = results.get("data"), _best_config(results)
    if not isinstance(data, dict) or best is None:
        return data
    cand, n_rows = best.get("candidate") or {}, best.get("n_rows_used")

    def identity(d: dict) -> tuple:
        rdd = cand.get("design") == "rdd"
        own = sorted(d.get("forcing") or []) if rdd else (d.get("time"), d.get("unit"))
        return d.get("treatment"), d.get("outcome"), own

    if identity(data) == identity(cand):
        return data if n_rows is None else {**data, "n_rows": n_rows}
    roles = {k: cand.get(k) for k in ("treatment", "outcome", "forcing", "time", "unit")}
    return {**data, **roles, "n_rows": n_rows, "covariates": None}


def _passfail(x) -> str:
    if x is None:
        return _EM
    return "passed" if x else "failed"


def _did_check(summ: dict, name: str) -> str:
    """A did check: passed, failed, or that it could not be computed and why.

    Files saved before the reason was recorded still show it by having no
    p-value at all."""
    passed, note, p = (summ.get(f"{name}_{key}") for key in ("passed", "note", "p"))
    has_p = f"{name}_p" not in summ or any(
        _fmt(v) != _EM for v in (p if isinstance(p, list) else [p])
    )
    if passed is False and (note or not has_p):
        return "could not be computed" + (f" ({note})" if note else "")
    return _passfail(passed)


# The scan cannot tell which side of the contrast moved; the role recorded by
# natex.did.effects.treatment_shift can. Only one of these is a treated subset.
_SUBSET_LABELS = {
    "treated": "Treated subset",
    "treatment fell": "Subset whose treatment fell relative to the other units",
    "did not adopt": "Side that did not adopt (the treatment rose in the other units)",
    "treatment kept": "Side that kept the treatment (it fell in the other units)",
    "no contrast": "Subset (its treatment moved no differently than in the other units)",
}


def _subset_role(summ: dict) -> str | None:
    """The recorded role; for files saved before it, what the dose says, or None."""
    dose = ((summ.get("effects") or {}).get("dd") or {}).get("dose")
    if summ.get("subset_role") or not isinstance(dose, (int, float)):
        return summ.get("subset_role")
    return "treated" if dose > 0.0 else "treatment fell" if dose < 0.0 else None


def _subset_label(summ: dict) -> str:
    return _SUBSET_LABELS.get(
        _subset_role(summ), "Subset found (how its treatment changed was not recorded)"
    )


def _data_context(data: dict | None) -> dict | None:
    if not isinstance(data, dict):
        return None
    covariates = data.get("covariates")
    return {
        "n_rows": _fmt(data.get("n_rows")),
        "treatment": data.get("treatment") or _EM,
        "outcome": data.get("outcome") or _EM,
        "forcing": ", ".join(data.get("forcing") or []) or _EM,
        "time": data.get("time") or _EM,
        "unit": data.get("unit") or _EM,
        "n_covariates": _fmt(len(covariates)) if isinstance(covariates, list) else _EM,
        "source": data.get("source") or _EM,
    }


def _intake_context(intake: dict | None) -> dict | None:
    if not isinstance(intake, dict):
        return None
    u = intake.get("understanding")
    if not isinstance(u, dict):
        return None
    return {
        "shape": u.get("shape") or _EM,
        "unit_of_observation": u.get("unit_of_observation") or _EM,
        "quirks": [str(q) for q in u.get("quirks") or []],
        "notes": str(u.get("notes") or ""),
    }


def _method_cards(designs: list[str], cards_dir: str | Path | None) -> list[dict]:
    """One card per design: repo card body verbatim, or the placeholder."""
    cdir = _cards_dir(cards_dir)
    cards: list[dict] = []
    for design in designs:
        fname = _CARDS.get(design)
        body = None
        title = f"Method card ({design})"
        if fname is not None and cdir is not None:
            path = cdir / fname
            if path.is_file():
                body = path.read_text(encoding="utf-8").strip()
                for line in body.splitlines():
                    if line.startswith("#"):
                        title = line.lstrip("#").strip()
                        break
        if body is None:
            body = (
                f"(method card `{fname}` not available in this installation — "
                "see the natex repository's docs/method_cards/)"
            )
        cards.append({"design": design, "title": title, "body": body})
    return cards


def _effects_rows(design: str, effects) -> list[dict]:
    """Effects table rows: estimator | tau | SE | 95% CI | flags (all strings).

    rdd flags carry the weak-IV first-stage diagnostic (audit 3/10); did rows
    compute the CI as tau +/- 1.96 se and carry the placebo p in the flags
    (the SE footnote lives in the template)."""
    rows: list[dict] = []
    if not isinstance(effects, dict):
        return rows
    if design == "rdd":
        if "error" in effects:  # the effect step failed after a finished scan
            effects = {"2sls": {"reason": effects["error"]}}
        for name in ("2sls", "wald"):
            block = effects.get(name)
            if not isinstance(block, dict):
                continue
            ci = block.get("ci") or [None, None]
            if block.get("reason"):  # no estimate: say why instead of blaming the instrument
                flags = str(block["reason"])
            elif block.get("weak_instrument"):
                flags = f"weak IV (first-stage t = {_fmt(block.get('first_stage_t'))})"
            else:
                flags = _EM
            rows.append({
                "estimator": name,
                "tau": _fmt(block.get("tau")),
                "se": _fmt(block.get("se")),
                "ci": f"[{_fmt(ci[0])}, {_fmt(ci[1])}]",
                "flags": flags,
            })
        return rows
    for name in ("dd", "synthetic", "gess"):
        block = effects.get(name)
        if not isinstance(block, dict):
            continue
        tau, se = block.get("tau"), block.get("se")
        lo = hi = None
        if (isinstance(tau, (int, float)) and isinstance(se, (int, float))
                and math.isfinite(float(tau)) and math.isfinite(float(se))):
            lo, hi = tau - 1.96 * se, tau + 1.96 * se
        flags = [f"placebo p = {_fmt(block.get('p'))}"]
        if _fmt(block.get("dose")) != _EM:
            flags.append(f"divided by the treatment change {_fmt(block['dose'])}")
        if block.get("vetoed_by_guidance"):
            flags.append("guidance veto (advisory)")
        rows.append({
            "estimator": name,
            "tau": _fmt(tau),
            "se": _fmt(se),
            "ci": f"[{_fmt(lo)}, {_fmt(hi)}]",
            "flags": "; ".join(flags),
        })
    return rows


def _best_note(results: dict) -> str:
    """What the best configuration's p is worth after the search: its own p,
    the number of configurations it was picked from, the corrected p. Empty
    when only one was scanned. A bundle saved before natex corrected for the
    search gets the plain product, without a rerun."""
    block = results.get("multiplicity")
    if not isinstance(block, dict):
        configs = [c for c in (results.get("configs") or []) if isinstance(c, dict)]
        best = results.get("best_index")
        if best is None or not 0 <= int(best) < len(configs):
            return ""
        m = sum(c.get("status") == "scanned" for c in configs)
        p = configs[int(best)].get("p_value")
        block = {"n_configs": m, "p_value": p,
                 "p_corrected": None if p is None else min(m * p, 1.0)}
    m, rerun = block["n_configs"], block.get("p_rerun")
    if m <= 1:
        return ""
    if block.get("unresolved"):
        return (
            f"Corrected p-value not resolved: {block['unresolved']}. The uncorrected "
            f"p-value is the smallest of {m} and is no evidence by itself."
        )
    own = _fmt(block["p_value"]) if rerun is None else (
        f"{_fmt(rerun)}, from {block['q_rerun']} fresh null replicas"
    )
    return (
        f"Corrected p-value = {_fmt(block['p_corrected'])}. This is the best of {m} "
        f"scanned configurations, so its own p-value ({own}) is multiplied by {m}."
    )


def _best_block(cfg: dict) -> dict:
    """Best-config detail: rdd cutoff center/influence/density, did subset/T0."""
    cand = cfg.get("candidate") or {}
    summ = cfg.get("summary") or {}
    design = cand.get("design") or _EM
    best = {
        "design": design,
        "label": _candidate_label(cand),
        "outcome": cand.get("outcome"),
        "llr": _fmt(cfg.get("llr")),
        "p_value": _fmt(cfg.get("p_value")),
    }
    if design == "rdd":
        names = list(cand.get("forcing") or [])
        center = summ.get("center_z") or []
        if names and len(names) == len(center):
            pairs = zip(names, center, strict=True)
            best["center"] = ", ".join(f"{n} = {_fmt_loc(v)}" for n, v in pairs)
        else:
            best["center"] = ", ".join(_fmt_loc(v) for v in center) or _EM
        infl = summ.get("forcing_influence") or {}
        best["forcing_influence"] = (
            ", ".join(f"{k} = {_fmt(v)}" for k, v in infl.items()) or _EM
        )
        best["density_p"] = _fmt(summ.get("density_p"))
    else:
        sv = summ.get("subset_values") or {}
        best["subset"] = (
            "; ".join(
                f"{dim} in {{{', '.join(_fmt_loc(v) for v in vals)}}}"
                for dim, vals in sv.items()
            )
            or "all units"
        )
        best["subset_label"] = _subset_label(summ)
        best["treatment_change"] = _fmt(summ.get("treatment_change"))
        best["t0"] = _fmt_loc(summ.get("t0"))
        best["window"] = _fmt_loc(summ.get("window"))
    return best


def _validation_block(cfg: dict) -> dict:
    """Robustness narrative inputs for the best config, all pre-formatted."""
    cand = cfg.get("candidate") or {}
    summ = cfg.get("summary") or {}
    design = cand.get("design") or _EM
    v = {"design": design, "p_value": _fmt(cfg.get("p_value"))}
    if design == "rdd":
        ties = summ.get("ties") or {}
        no_verdict = ties.get("inconclusive") or ties.get("grouped")
        if no_verdict:  # paper and brief print it beside the p-value it qualifies
            v["p_value"] += f", inconclusive: {no_verdict}"
        v["placebo"] = _passfail(summ.get("placebo_passed"))
        holm = summ.get("placebo_holm")
        if isinstance(holm, dict):
            finite = {k: p for k, p in holm.items()
                      if isinstance(p, (int, float)) and math.isfinite(float(p))}
            if finite:
                worst = min(finite, key=finite.get)
                v["placebo_holm"] = f"{_fmt(finite[worst])} (smallest; covariate {worst})"
            elif not holm:
                # Empty battery: never the dict repr "{}" (F-D3), and say WHY
                # a vacuous battery reports "passed".
                v["placebo_holm"] = f"{_EM} (no covariate was testable)"
            else:
                v["placebo_holm"] = _EM
        else:
            v["placebo_holm"] = _fmt(holm)
        v["density_p"] = _fmt(summ.get("density_p"))
    else:
        v["null_kind"] = str(summ.get("null_kind") or _EM)
        v["composition"] = _did_check(summ, "composition")
        v["anticipation"] = _did_check(summ, "anticipation")
    return v


def _paper_context(bundle: ResultsBundle, fmt: str,
                   cards_dir: str | Path | None = None) -> dict:
    """Pure template context builder — no jinja2, no inference, no file writes
    (method cards are only read). All numbers pre-formatted via :func:`_fmt`."""
    r = bundle.results
    configs = [c for c in (r.get("configs") or []) if isinstance(c, dict)]

    designs: list[str] = []
    for cfg in configs:
        design = (cfg.get("candidate") or {}).get("design")
        if cfg.get("status") == "scanned" and design and design not in designs:
            designs.append(design)

    discovery_rows = [
        {
            "design": (cfg.get("candidate") or {}).get("design") or _EM,
            # candidate identity in every row (dogfood finding: a 13-row scan
            # table with no way to tell which treatment/outcome a row was)
            "label": _candidate_label(cfg.get("candidate") or {}),
            "source": cfg.get("source") or _EM,
            "status": cfg.get("status") or _EM,
            "llr": _fmt(cfg.get("llr")),
            "p_value": _fmt(cfg.get("p_value")),
            "n_discoveries": int(cfg.get("n_discoveries") or 0),
        }
        for cfg in configs
    ]

    best_cfg = _best_config(r)
    best = _best_block(best_cfg) if best_cfg else None
    validation = _validation_block(best_cfg) if best_cfg else None
    effects = (best_cfg.get("summary") or {}).get("effects") if best_cfg else None
    effects_rows = _effects_rows(best["design"], effects) if best else []
    if best:
        best["search_note"] = _best_note(r)

    searched = r.get("searched")
    coverage = None
    if isinstance(searched, dict):
        coverage = {
            key: int(searched.get(key) or 0)
            for key in ("n_total", "n_scanned", "n_skipped_budget",
                        "n_failed", "n_invalid")
        }
        coverage["not_searched"] = [
            f"{_candidate_label(cfg.get('candidate') or {})} ({cfg.get('status')})"
            for cfg in configs
            if cfg.get("status") != "scanned"
        ]

    ext = "pdf" if fmt == "latex" else "png"
    figures = []
    for entry in r.get("figures") or []:
        if not isinstance(entry, dict):
            continue
        rel = entry.get(ext) or entry.get("png")  # pdf preferred for latex
        if not rel:
            continue
        relpath = rel if Path(rel).is_absolute() else f"../{rel}"
        figures.append({"name": entry.get("name") or _EM, "relpath": relpath})

    data = _data_context(_reported_data(r))
    version = r.get("natex_version") or _EM
    title = "Automated natural-experiment discovery report"
    if data is not None and data["treatment"] != _EM:
        title += f": {data['treatment']}"
        if data["outcome"] != _EM:
            title += f" -> {data['outcome']}"

    # No version => plain "natex-discovery", not "natex-discovery — —" (the
    # missing-value em dash must not collide with the separator; dogfood finding).
    software = "natex-discovery" if version == _EM else f"natex-discovery {version}"
    references = [*_REFERENCES,
                  f"{software} — automated natural-experiment "
                  "discovery software (LoRD3 lineage). "
                  "https://github.com/HaukeHillebrandt/natex"]

    return {
        "banner": BANNER,
        "title": title,
        "version": version,
        "seed": _fmt(r.get("seed")),
        "created": r.get("created") or datetime.now(timezone.utc).isoformat(),
        "data": data,
        "intake": _intake_context(r.get("intake")),
        "designs": designs,
        "method_cards": _method_cards(designs, cards_dir),
        "discovery_rows": discovery_rows,
        "best": best,
        "validation": validation,
        "effects_rows": effects_rows,
        "coverage": coverage,
        "figures": figures,
        "references": references,
        "corrections_note": _CORRECTIONS_NOTE,
    }


def _env():
    """Jinja2 environment (lazy import; StrictUndefined so context/template
    drift fails loudly instead of rendering blanks)."""
    try:
        import jinja2
    except ImportError as exc:
        raise ImportError(_REPORT_EXTRA_MSG) from exc
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(Path(__file__).parent / "templates"),
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["fmt"] = _fmt
    env.filters["texesc"] = texesc
    env.filters["md_to_tex"] = _md_to_tex
    return env


def render_paper(bundle: ResultsBundle, format: str = "md",
                 out_dir: str | Path | None = None, *,
                 cards_dir: str | Path | None = None) -> PaperResult:
    """Render the bundle to a paper draft. ``format="md"`` always works with
    the report extra installed. ``format="latex"`` writes ``paper.tex``
    (markdown is NOT written on that branch) and compiles it when tectonic is
    on PATH — a missing/failed compiler degrades to a message, never an
    exception. ``out_dir`` defaults to ``bundle.paper_dir``."""
    if format not in _FORMATS:
        raise ValueError(f"format must be one of {_FORMATS}, got {format!r}")
    env = _env()
    ctx = _paper_context(bundle, format, cards_dir=cards_dir)
    out = Path(out_dir) if out_dir is not None else bundle.paper_dir
    out.mkdir(parents=True, exist_ok=True)
    if format == "latex":
        text = env.get_template("paper.tex.j2").render(**ctx)
        tex_path = out / "paper.tex"
        tex_path.write_text(text, encoding="utf-8")
        pdf, compiled, message = _compile_tex(tex_path)
        return PaperResult(
            markdown=None, tex=tex_path, pdf=pdf, compiled=compiled,
            message=message,
        )
    text = env.get_template("paper.md.j2").render(**ctx)
    path = out / "paper.md"
    path.write_text(text, encoding="utf-8")
    return PaperResult(
        markdown=path, tex=None, pdf=None, compiled=False,
        message=f"markdown paper rendered to {path}",
    )
