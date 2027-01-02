"""Markdown paper renderer (phase report-paper task 4).

Context-builder tests run WITHOUT jinja2 (the builder is a pure dict
function); render tests ``importorskip("jinja2")`` per test so a core-only
install stays green. The figures test additionally skips without matplotlib.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
import sys
from importlib import resources

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.discover import discover
from natex.intake.profiler import profile
from natex.report.bundle import ResultsBundle
from natex.report.paper import (
    BANNER,
    _effect_rows,
    _fmt,
    _full,
    _paper_context,
    _subset,
    render_paper,
)
from natex.report.research_brief import research_brief
from report_helpers import (
    make_did_bundle,
    make_other_winner_bundle,
    make_rdd_bundle,
    make_scan_payload_bundle,
)

CONTEXT_KEYS = {
    "banner", "title", "version", "seed", "created", "data", "intake",
    "designs", "method_cards", "discovery_rows", "best", "validation",
    "effects_rows", "coverage", "figures", "references", "corrections_note", "outcome_note",
    "verdict", "p_note",
}


@pytest.fixture(scope="module")
def rdd(tmp_path_factory):
    return make_rdd_bundle(tmp_path_factory.mktemp("rdd_paper"))


@pytest.fixture(scope="module")
def did(tmp_path_factory):
    return make_did_bundle(tmp_path_factory.mktemp("did_paper"))


# ---------------------------------------------------------------------------
# _fmt: numbers become strings, missing becomes an em dash — never nan/None
# ---------------------------------------------------------------------------


def test_the_paper_says_what_the_scans_read_of_the_outcome():
    """'Discovery never reads the outcome column' was printed above a table with the scan of
    that very column as a treatment."""
    from natex.report.paper import _outcome_note

    def config(treatment, outcome, forcing):
        return {"candidate": {"treatment": treatment, "outcome": outcome, "forcing": forcing}}

    best = config("aid", "pay", ["score"])
    alone = _outcome_note(best, [best, config("aid", "pay", ["age"])])
    assert "never its outcome" in alone and "itself scanned" not in alone
    also = _outcome_note(best, [best, config("pay", "aid", ["age"]), config("x", "y", ["pay"])])
    assert "In 2 other configurations of the same run pay was itself scanned" in also
    assert "itself scanned" not in _outcome_note(None, [])
    # Without a declared outcome the search may have read it, and both drafts called it blind.
    for draft in ("paper.md.j2", "paper.tex.j2"):
        text = (resources.files("natex.report") / "templates" / draft).read_text(encoding="utf-8")
        assert "outcome-blind" not in text
        assert "An outcome that nobody declared is searched like any other column." in text


def test_fmt_helper():
    assert _fmt(2012.0) == "2012" and _fmt(12345.6) == "12,346"
    assert _fmt(None) == "—"
    assert _fmt(float("nan")) == "—"
    assert _fmt(float("inf")) == "—"
    assert _fmt(0.123456) == "0.123"
    assert _fmt(7) == "7"
    assert _fmt(True) == "yes" and _fmt(False) == "no"


def test_places_dates_and_codes_are_written_in_full():
    """The dates of April 2026 became "2.03e+03" once, then "2026"; 59.98 became 60 and the
    county 02139 a number."""
    assert _full(2005.66301369863) == "2005.66"  # was 2006, a year too late
    assert [_full(x) for x in (41313.25, 41313, 2012.0, 59.98, 2.345, 0.7583412)] == [
        "41,313.25", "41,313", "2012", "59.98", "2.345", "0.758"]
    assert _full(2026.291667, clock=True) == "Apr 2026" and _full(2026.0, clock=True) == "2026"
    assert _full(None) == _full(float("nan")) == "—"
    groups = {"county": ["02139", "5112"], "fips": [41313, 6037.0], "share": [0.25]}
    assert _subset({"subset_values": groups}) == (
        "county in {02139, 5112}; fips in {41313, 6037}; share in {0.25}")
    assert _subset({}) == "all units"


# ---------------------------------------------------------------------------
# 1. context builder on the rdd bundle (NO jinja2 needed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["md", "latex"])
def test_the_paper_is_about_the_configuration_that_won(form, tmp_path, monkeypatch):
    """The run began with lottery and age. It found that the grant raises savings, and the
    title said "lottery -> age"."""
    pytest.importorskip("jinja2")
    monkeypatch.setattr("natex.report.paper.shutil.which", lambda _cmd: None)
    bundle, report, _ = make_other_winner_bundle(tmp_path)
    ctx = _paper_context(bundle, form)
    assert ctx["title"].endswith(": grant -> savings")
    assert (ctx["data"]["treatment"], ctx["data"]["forcing"]) == ("grant", "income")
    assert ctx["verdict"] == {"status": "credible", "reason": report.reason}
    assert ctx["best"]["center"] == "income = 41,313.25"
    rows = [(r["outcome"], r["estimator"]) for r in ctx["effects_rows"]]
    assert rows[0] == ("savings", "jump at the cutoff") and ("age", "2sls") in rows
    assert float(ctx["effects_rows"][0]["tau"]) == pytest.approx(-4, abs=1)
    res = render_paper(bundle, form)
    text = (res.markdown or res.tex).read_text(encoding="utf-8")
    assert "credible" in text and "grant drops at income = 41,313" in text
    assert "lottery -> age" not in text and "−" not in (res.tex and text or "")


def test_the_paper_of_a_run_that_found_nothing_says_so(tmp_path):
    """It said that no outcome column was available, and reported the closest place as best."""
    pytest.importorskip("jinja2")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"coin": rng.integers(0, 2, 200), "age": rng.normal(size=200),
                       "y": rng.normal(size=200)})
    ds = Dataset(df, DatasetSpec(treatment="coin", outcome="y", forcing=["age"], covariates=[]))
    report = discover(ds, rng=rng, budget={"k": 25, "q": 9})
    bundle = ResultsBundle.from_discover(report, tmp_path, dataset=ds, seed=0)
    text = render_paper(bundle, "md").markdown.read_text(encoding="utf-8")
    assert "**null**: no treatment switches at a value of a running variable" in text
    assert "No outcome column was available" not in text
    assert "No design was found, so no effect was estimated" in text


def test_context_rdd(rdd):
    bundle, _report, _ds = rdd
    ctx = _paper_context(bundle, "md")
    assert set(ctx) == CONTEXT_KEYS
    assert ctx["designs"] == ["rdd"]
    assert len(ctx["discovery_rows"]) == len(bundle.results["configs"])
    rows = [r for r in ctx["effects_rows"] if r["estimator"] == "2sls"]
    assert len(rows) == 1
    assert rows[0]["tau"] != "—" and np.isfinite(float(rows[0]["tau"]))
    assert "flags" in rows[0]  # weak-IV flag field (audit 3)
    searched = bundle.results["searched"]
    cov = ctx["coverage"]
    for key in ("n_total", "n_scanned", "n_skipped_budget", "n_failed", "n_invalid"):
        assert cov[key] == searched[key]
    assert isinstance(cov["not_searched"], list)
    dump = json.dumps(ctx).replace("\\n", " ")  # a line of the card may begin with "and"
    assert re.search(r"\bnan\b", dump, re.IGNORECASE) is None  # no raw NaN, none in any string
    assert "None" not in dump  # null is fine; the string "None" never renders


# ---------------------------------------------------------------------------
# 2. missing pieces degrade, never crash
# ---------------------------------------------------------------------------


def test_discovery_rows_carry_candidate_label(rdd):
    """Dogfood regression (Fitbit run): a 13-row scan table rendered with no
    candidate identity — every row read 'rdd | plan | scanned | ...' and the
    reader could not tell which treatment/outcome a row belonged to."""
    bundle, _report, _ds = rdd
    ctx = _paper_context(bundle, "md")
    row = ctx["discovery_rows"][0]
    cand = bundle.results["configs"][0]["candidate"]
    assert cand["treatment"] in row["label"]


def test_reference_without_version_has_no_double_dash(rdd, tmp_path):
    """Dogfood regression (Fitbit run): a bundle loaded from a bare
    discover_report.json has no version, and the software reference rendered
    'natex-discovery — — automated ...' (double em dash)."""
    bundle, _, _ = rdd
    results = dict(bundle.results)
    results["natex_version"] = None
    ctx = _paper_context(ResultsBundle(tmp_path, results), "md")
    ref = ctx["references"][-1]
    assert ref.startswith("natex-discovery — automated")
    assert "— —" not in ref


def test_context_no_outcome(tmp_path):
    bundle, _, ds = make_rdd_bundle(tmp_path, with_outcome=False)
    assert ds.y is None
    ctx = _paper_context(bundle, "md")
    assert ctx["effects_rows"] == []
    assert set(ctx) == CONTEXT_KEYS


def test_context_empty_cards_dir(rdd, tmp_path):
    bundle, _, _ = rdd
    ctx = _paper_context(bundle, "md", cards_dir=tmp_path)  # empty dir
    assert len(ctx["method_cards"]) == 1
    body = ctx["method_cards"][0]["body"]
    assert body.startswith("(method card")
    assert "not available in this installation" in body


# ---------------------------------------------------------------------------
# 3. render_paper(bundle, "md") — paths and PaperResult contract
# ---------------------------------------------------------------------------


def test_render_md_paths(rdd):
    pytest.importorskip("jinja2")
    bundle, _, _ = rdd
    res = render_paper(bundle, "md")
    assert res.markdown is not None and res.markdown.is_file()
    assert res.markdown.parent == bundle.paper_dir
    assert res.tex is None and res.pdf is None
    assert res.compiled is False
    assert "markdown" in res.message


# ---------------------------------------------------------------------------
# 4. rendered content: banner, lineage, corrections, coverage, em dashes
# ---------------------------------------------------------------------------


def test_render_md_content(tmp_path):
    pytest.importorskip("jinja2")
    bundle, _, _ = make_rdd_bundle(tmp_path)
    best = bundle.results["configs"][bundle.results["best_index"]]
    best["summary"]["effects"]["2sls"]["se"] = float("nan")  # -> null on save
    bundle.save()
    reloaded = ResultsBundle.load(tmp_path)
    res = render_paper(reloaded, "md")
    text = res.markdown.read_text(encoding="utf-8")
    # banner is the first body line after the title
    lines = [ln for ln in text.splitlines() if ln.strip()]
    assert lines[0].startswith("# ")
    assert lines[1] == f"> **{BANNER}**"
    assert text.count("Herlands") >= 2
    assert text.count("Jakubowski") >= 1
    assert "math_audit_final.md" in text
    assert "Monte Carlo" in text
    s = reloaded.results["searched"]
    sentence = (
        f"Of {s['n_total']} enumerated configurations, {s['n_scanned']} were "
        f"scanned, {s['n_skipped_budget']} skipped by budget, {s['n_failed']} "
        f"failed, {s['n_invalid']} invalid."
    )
    assert sentence in text
    assert "Method card — LoRD3" in text
    (row_2sls,) = [ln for ln in text.splitlines() if ln.startswith("| 2sls ")]
    assert "| — |" in row_2sls  # the NaN'd se renders as an em dash
    assert re.search(r"\bnan\b|\bNone\b", text) is None


# ---------------------------------------------------------------------------
# 5. figures embedded when the manifest is non-empty (plot extra)
# ---------------------------------------------------------------------------


def test_render_md_embeds_figures(tmp_path):
    pytest.importorskip("jinja2")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from natex.rdd.lord3 import lord3_scan
    from natex.report.figures import rdd_figures

    bundle, _, ds = make_rdd_bundle(tmp_path)
    scan = lord3_scan(ds, k=25, rng=np.random.default_rng(0))
    rdd_figures(bundle, ds, scan)
    res = render_paper(bundle, "md")
    text = res.markdown.read_text(encoding="utf-8")
    assert "../figures/discovery_scatter.png" in text


def test_validation_block_empty_holm_renders_em_dash():
    """F-D3: an empty placebo_holm dict must render as an em dash (plus the
    vacuous-battery caveat), never the literal Python repr '{}'; None renders
    as a plain em dash. README promises missing numbers render as '—'."""
    from natex.report.paper import _EM, _validation_block

    cfg = {
        "candidate": {"design": "rdd"},
        "p_value": 0.02,
        "summary": {"placebo_passed": True, "placebo_holm": {}, "density_p": 0.5},
    }
    v = _validation_block(cfg)
    assert "{}" not in v["placebo_holm"]  # legacy: _fmt({}) == "{}"
    assert v["placebo_holm"].startswith(_EM)
    assert "no covariate was testable" in v["placebo_holm"]  # vacuous-pass caveat
    cfg["summary"]["placebo_holm"] = None
    assert _validation_block(cfg)["placebo_holm"] == _EM


def test_render_md_empty_holm_never_prints_dict(tmp_path):
    """F-D3 at the rendered layer: 'Holm-corrected p = {}' never appears."""
    pytest.importorskip("jinja2")
    bundle, _ = make_scan_payload_bundle(tmp_path)
    bundle.results["configs"][0]["summary"]["placebo_holm"] = {}
    res = render_paper(bundle, "md")
    text = res.markdown.read_text(encoding="utf-8")
    assert "= {}" not in text
    assert "Holm-corrected p = —" in text


def test_render_md_plain_scan_bundle(tmp_path):
    """F-D1: `natex paper` on a plain single-scan results.json bundle renders
    the run — discovery row, validation numbers, effects — never the empty
    'No configuration was scanned' document README promises it accepts."""
    pytest.importorskip("jinja2")
    bundle, payload = make_scan_payload_bundle(tmp_path)
    res = render_paper(bundle, "md")
    text = res.markdown.read_text(encoding="utf-8")
    assert "No configuration was scanned" not in text
    assert _fmt(payload["scan"]["p_value"]) in text
    assert _fmt(payload["effects"]["2sls"]["tau"]) in text
    assert _fmt(payload["validation"]["density_p"]) in text
    assert "Method card — LoRD3" in text
    assert re.search(r"\bnan\b|\bNone\b", text) is None


def test_a_date_of_birth_is_written_as_a_date(tmp_path):
    """Dates are counted in years, so a rule from 31 August 2005 on was "birth_date = 2006" in
    the draft, and the brief asked for laws near 2006."""
    pytest.importorskip("jinja2")
    rng = np.random.default_rng(0)
    days = rng.permutation(np.arange(600) % 365)
    born = pd.Timestamp("2005-03-01") + pd.to_timedelta(days, unit="D")
    later = (born >= "2005-08-31").astype(int)
    df = pd.DataFrame({"starts_later": later, "birth_date": born.strftime("%Y-%m-%d"),
                       "score": 2 * later + rng.normal(size=600)})
    df.to_csv(tmp_path / "born.csv", index=False)
    ds = Dataset.from_csv(tmp_path / "born.csv", treatment="starts_later", outcome="score",
                          forcing=["birth_date"])
    report = discover(ds, rng=np.random.default_rng(0), profile=profile(df))
    bundle = ResultsBundle.from_discover(report, tmp_path / "b", dataset=ds, seed=0)
    draft = render_paper(bundle, "md").markdown.read_text(encoding="utf-8")
    brief = research_brief(bundle, tmp_path / "brief.md").read_text(encoding="utf-8")
    assert "Cutoff center (raw forcing coordinates): birth_date = 31 Aug 2005" in draft
    assert "a threshold near birth_date = 31 Aug 2005" in brief
    assert "birth_date = 2" not in draft + brief


@pytest.mark.parametrize("fmt", ["md", "latex"])
def test_a_tiny_p_value_is_not_called_a_rank(fmt, tmp_path):
    """The best of 200 ranks is 0.005, yet the draft called p = 3e-59 a "+1-rank Monte Carlo
    estimate". The paper's own scan does count ranks."""
    pytest.importorskip("jinja2")
    texts = []
    for name, make in (("search", make_other_winner_bundle), ("scan", make_scan_payload_bundle)):
        (tmp_path / name).mkdir()
        render_paper(make(tmp_path / name)[0], fmt)
        (path,) = (tmp_path / name).rglob("paper.md" if fmt == "md" else "paper.tex")
        texts.append(" ".join(path.read_text(encoding="utf-8").split()))
    search, scan = (text[text.index("Discovery scan"):] for text in texts)
    assert re.search(r"3\.16e-59, 6\.\d+e-58 after correction for everything that was searched",
                     search)
    assert "an exponential tail" in search and "rows in random order" in search
    assert "+1-rank" not in search and "+1-rank Monte Carlo p = 0.02" in scan


@pytest.mark.parametrize("fmt", ["md", "latex"])
def test_the_draft_of_a_group_search_tells_its_own_tests(fmt, tmp_path):
    """It told those of a cutoff: replicas of a "fitted null", and "placebo jumps" before the
    date. A policy is moved to other dates, and the last periods are compared with earlier ones."""
    pytest.importorskip("jinja2")
    texts = []
    for design in ("did", "rdd"):
        (tmp_path / design).mkdir()
        render_paper(make_scan_payload_bundle(tmp_path / design, design=design)[0], fmt)
        (path,) = (tmp_path / design).rglob("paper.md" if fmt == "md" else "paper.tex")
        text = " ".join(path.read_text(encoding="utf-8").split())
        texts.append(text[text.index("Discovery scan"):text.index("These checks replace")
                          if design == "did" else None])
    did, rdd = texts
    assert "estimates against tables drawn without a policy" in did and "fitted-null" not in did
    assert "the last periods before" in did and "jumps before" not in did
    assert "estimates against fitted-null replicas" in rdd


def test_a_missing_slope_is_explained_and_the_plain_ratio_takes_its_place(tmp_path):
    """The paper's scan on whole years: only 14 on one side, so there is no 2SLS estimate.
    The draft called that "weak IV (first-stage t = —)" and showed no effect at all."""
    bundle, payload = make_scan_payload_bundle(tmp_path)
    effects = payload["effects"]
    empty = {"tau": None, "se": None, "ci": [None, None], "first_stage_t": None,
             "weak_instrument": True, "reason": "one side has a single value"}
    (cfg,) = bundle.results["configs"]
    cfg["summary"]["effects"] = {"2sls": empty, "wald": effects["wald"]}
    slopes, wald = _paper_context(bundle, "md")["effects_rows"]
    assert (slopes["estimator"], slopes["tau"], slopes["flags"]) == (
        "2sls", "—", "one side has a single value")
    assert (wald["estimator"], wald["tau"], wald["flags"]) == (
        "wald", "2.1", "ignores the trends on both sides")
    cfg["summary"]["effects"] = effects
    assert [r["estimator"] for r in _paper_context(bundle, "md")["effects_rows"]] == ["2sls"]


# ---------------------------------------------------------------------------
# 6. did bundle renders; bad format raises ValueError naming the value
# ---------------------------------------------------------------------------


def test_render_did(did):
    pytest.importorskip("jinja2")
    bundle, _, _ = did
    res = render_paper(bundle, "md")
    text = res.markdown.read_text(encoding="utf-8")
    assert "SuDDDS" in text  # the did method card was pulled in
    assert "Group whose treatment changed" in text
    assert "T0" in text


def test_drafts_of_older_did_files_do_not_guess(tmp_path):
    """Up to 0.3.0 the search could return the states that never adopted (effect -3 instead of
    3), and a check without any p-value was saved as failed. The file does not say which."""
    pytest.importorskip("jinja2")
    bundle, payload = make_scan_payload_bundle(tmp_path, design="did")
    old = copy.deepcopy(payload)
    old["did"]["validation"].update(anticipation_p_holm=[None, None], anticipation_passed=False)
    old["did"]["discoveries"][0]["subset_values"] = {"law": ["never"]}
    (tmp_path / "results.json").write_text(json.dumps(old), encoding="utf-8")
    bundle = ResultsBundle.load(tmp_path)
    for path in (render_paper(bundle, "md").markdown, research_brief(bundle, tmp_path)):
        text = path.read_text(encoding="utf-8")
        assert "Group whose treatment changed" not in text
        assert (
            "Group found, or the side that did not change (old results file): law in {never}"
            in text
        )
        assert "could not be computed" in text and "failed" not in text.split("## Robustness")[-1]


def test_render_bad_format(did):
    bundle, _, _ = did
    with pytest.raises(ValueError, match="banana"):
        render_paper(bundle, "banana")


# ---------------------------------------------------------------------------
# 7. import guard: module imports core-clean; render names the report extra
# ---------------------------------------------------------------------------


def test_render_import_guard(rdd, monkeypatch):
    bundle, _, _ = rdd
    monkeypatch.setitem(sys.modules, "jinja2", None)
    with pytest.raises(ImportError, match=r"natex-discovery\[report\]"):
        render_paper(bundle, "md")


def test_module_import_without_jinja2(monkeypatch):
    monkeypatch.setitem(sys.modules, "jinja2", None)
    monkeypatch.delitem(sys.modules, "natex.report.paper", raising=False)
    import natex.report.paper  # noqa: F401  (must not touch jinja2)


def test_package_export():
    import natex.report

    assert natex.report.render_paper is render_paper


# ---------------------------------------------------------------------------
# 8. texesc: every LaTeX special escaped (backslash first), nothing dropped
# ---------------------------------------------------------------------------


def test_texesc_escapes_every_special():
    from natex.report.paper import texesc

    out = texesc("50% & _x_ #$ ~^ \\")
    assert "\\%" in out
    assert "\\&" in out
    assert "\\_x\\_" in out
    assert "\\#" in out
    assert "\\$" in out
    assert "\\textasciitilde{}" in out
    assert "\\textasciicircum{}" in out
    assert "\\textbackslash{}" in out
    assert "50" in out  # no character dropped
    assert texesc("{a}") == "\\{a\\}"
    assert texesc("—") == "--"  # em dash -> LaTeX en dash (missing table cells)


# ---------------------------------------------------------------------------
# 9. _md_to_tex: bounded method-card converter (lossy by design)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n, name", [(1, "the one place that counts"), (3, "average of 3 places")])
def test_the_average_over_places_says_how_many_count(n, name):
    average = {"tau": 1.0, "se": 0.5, "ci": [0.0, 2.0], "n_places": n}
    assert _effect_rows("rdd", {"average": average})[0]["estimator"] == name


def test_md_to_tex_bounded_converter():
    from natex.report.paper import _md_to_tex

    md = "\n".join([
        "# Head",
        "",
        "Plain foo_bar with **bold** and *ital* and `code_x` and",
        "[audit](../math_audit_final.md).",
        "",
        "- first item",
        "- second `it_em`",
        "",
        "| a | b |",
        "|---|---|",
        "| 1 | 2 |",
        "",
        "tail",
    ])
    tex = _md_to_tex(md)
    assert "\\section*{Head}" in tex
    assert "\\textbf{bold}" in tex
    assert "\\emph{ital}" in tex
    assert "\\texttt{code\\_x}" in tex
    assert "\\begin{itemize}" in tex and "\\end{itemize}" in tex
    assert tex.count("\\item ") == 2
    assert "\\footnote{\\texttt{../math\\_audit\\_final.md}}" in tex
    assert "table omitted in LaTeX rendering" in tex
    assert "| a | b |" not in tex
    assert "foo\\_bar" in tex
    assert re.search(r"(?<!\\)_", tex) is None  # every underscore escaped
    assert "tail" in tex


# ---------------------------------------------------------------------------
# 10. render_paper(bundle, "latex"): tex written, data-derived strings escaped
# ---------------------------------------------------------------------------


def _hostile_rdd_bundle(tmp_path):
    """rdd bundle with a forcing column renamed to the LaTeX-hostile 'x_0%'."""
    bundle, _, _ = make_rdd_bundle(tmp_path)
    r = bundle.results
    r["data"]["forcing"] = ["x_0%" if f == "x0" else f for f in r["data"]["forcing"]]
    for cfg in r["configs"]:
        cand = cfg.get("candidate") or {}
        if cand.get("forcing"):
            cand["forcing"] = ["x_0%" if f == "x0" else f for f in cand["forcing"]]
        infl = (cfg.get("summary") or {}).get("forcing_influence")
        if isinstance(infl, dict) and "x0" in infl:
            infl["x_0%"] = infl.pop("x0")
    return bundle


def test_render_latex_content(tmp_path, monkeypatch):
    pytest.importorskip("jinja2")
    import natex.report.paper as paper_mod

    monkeypatch.setattr(paper_mod.shutil, "which", lambda _cmd: None)
    bundle = _hostile_rdd_bundle(tmp_path)
    res = render_paper(bundle, "latex")
    assert res.markdown is None  # markdown NOT written on the latex branch
    assert res.tex is not None and res.tex.is_file()
    assert res.tex.parent == bundle.paper_dir
    text = res.tex.read_text(encoding="utf-8")
    assert "\\documentclass{article}" in text
    for pkg in ("graphicx", "booktabs", "hyperref"):
        assert f"\\usepackage{{{pkg}}}" in text
    assert "\\fbox{" in text  # framed banner after \maketitle
    assert "AI-generated draft" in text
    for sec in ("Introduction", "Data", "Methods", "Results", "Robustness"):
        assert f"\\section{{{sec}}}" in text
    assert "\\begin{thebibliography}" in text
    assert text.count("Herlands") >= 2
    assert "x\\_0\\%" in text
    assert "x_0%" not in text  # the raw form never survives
    assert re.search(r"\bnan\b|\bNone\b", text) is None


# ---------------------------------------------------------------------------
# 11. tectonic missing: graceful message, tex still written, never raises
# ---------------------------------------------------------------------------


def test_render_latex_tectonic_missing(rdd, monkeypatch):
    pytest.importorskip("jinja2")
    import natex.report.paper as paper_mod

    monkeypatch.setattr(paper_mod.shutil, "which", lambda _cmd: None)
    bundle, _, _ = rdd
    res = render_paper(bundle, "latex")  # must not raise
    assert res.compiled is False
    assert res.pdf is None
    assert "tectonic" in res.message
    assert res.tex is not None and res.tex.is_file()


# ---------------------------------------------------------------------------
# 12. figures manifest -> \includegraphics with the pdf variant preferred
# ---------------------------------------------------------------------------


def test_render_latex_includes_figures(tmp_path, monkeypatch):
    pytest.importorskip("jinja2")
    import natex.report.paper as paper_mod

    monkeypatch.setattr(paper_mod.shutil, "which", lambda _cmd: None)
    bundle, _, _ = make_rdd_bundle(tmp_path)
    png = bundle.figures_dir / "discovery_scatter.png"
    pdf = bundle.figures_dir / "discovery_scatter.pdf"
    png.write_bytes(b"\x89PNG stub")
    pdf.write_bytes(b"%PDF stub")
    bundle.add_figure("discovery_scatter", png, pdf)
    res = render_paper(bundle, "latex")
    text = res.tex.read_text(encoding="utf-8")
    assert "\\includegraphics" in text
    assert "../figures/discovery_scatter.pdf" in text


# ---------------------------------------------------------------------------
# 13. real tectonic compile (skips in CI; runs locally when installed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic not installed")
def test_render_latex_real_compile(tmp_path):
    pytest.importorskip("jinja2")
    bundle, _, _ = make_rdd_bundle(tmp_path)
    res = render_paper(bundle, "latex")
    assert res.compiled is True, res.message
    assert res.pdf is not None and res.pdf.exists()
    assert res.message == "compiled"
