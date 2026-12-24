"""kink, iv, sc, bunching and dee family runners (phase survey task 6).

Contract under test: the five remaining families run REUSING the existing
modules (regression_kink/sensitivity_grid, discover_instruments,
unit_time_matrix/select_donors/sc_placebo_test, binned_poisson_jump,
lord3_scan + dee_debias); verdicts follow the plan's gates (Holm over
declared cutoffs/thresholds at ALPHA, SC placebo at SC_ALPHA, weak-IV
demotion per audit 10, dee's runtime gate on a credible rdd); ambiguous sc
treated units and missing outcomes surface as ``needs_input`` — never a
crash; guidance config hints flow into the declared inputs and the recorded
override.

Stochastic calibration (>= 5 seeds each during implementation; one pinned):

- panel DGP (12 units x 16 years, effect 10, noise 0.5, DGP seed 0; survey
  seeds 0-4 through the full survey): sc credible with p = 1/12 on 5/5
  (rng-free given the DGP; DGP seeds 0-4 gave p in {1/12, 2/12, 4/12} with
  n_used = 11 always); did null with finite p in [0.3, 0.8] on 5/5 at q=9;
  rdd lands on the honest "no rdd configuration could be scanned" null.
  Survey seed 0 pinned.
- kink DGP (n=800, slopes 0.5 -> 2.5 at z=2, noise 0.3, DGP seeds 0-4,
  rng-free): tau in [1.88, 2.19] (gate [1.0, 3.0]), p <= 1e-43; no-kink p
  in [0.078, 0.975] (all above ALPHA). Seed 0 pinned (tau 2.19).
- iv DGP (make_iv_synthetic n=96, p=8, s=3, mu2=180, binarized T, DGP seed
  base 100 per napkin): through the survey, DGP seeds 100-104 at survey
  seed 0 were all credible with estimation-half F in [14.5, 39.9]; survey
  seeds 0-4 at DGP seed 100 gave F in [8.0, 29.9] (seed 1 an honest weak-F
  null — the n=96 honest split halves to 48 rows). Pinned pair (DGP 100,
  survey 0): F = 24.0. The mu2=0 pure-noise pool refused selection on 3/3
  survey seeds.
- bunching reuses the task-4 calibration (tests/test_validation.py,
  recalibrated for issue #42's mean-initialized IRLS): seed-0 tripled-mass
  p < 1e-7, untouched-uniform p > 0.4 (rng-free given the draw).
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from natex.data.synthetic import make_synthetic
from natex.data.synthetic_iv import make_iv_synthetic
from natex.estimate.iv2sls import IVEstimate
from natex.llm import MockBackend
from natex.survey import runner, survey
from natex.survey.registry import FAMILY_ORDER, DeclaredInputs
from natex.survey.runner import ALPHA, FamilyResult

_BUDGET = {"q": 9, "k": 25}  # small explicit test budget (plan task 5 convention)


# ---------------------------------------------------------------- DGP helpers


def _panel_df(seed=0, n_units=12, years=range(1990, 2006), t0=2000,
              effect=10.0, noise=0.5, treated=("u03",)):
    """12 string units x 16 int years; binary T switches on for `treated`
    at t0 with an additive effect on y (tests/test_donors.py DGP idea)."""
    rng = np.random.default_rng(seed)
    units = [f"u{i:02d}" for i in range(n_units)]
    fe = rng.normal(0.0, 2.0, n_units)
    rows = []
    for i, u in enumerate(units):
        for t in years:
            tr = 1 if (u in treated and t >= t0) else 0
            y = fe[i] + 0.3 * (t - 1990) + effect * tr + rng.normal(0.0, noise)
            rows.append((u, t, tr, y))
    return pd.DataFrame(rows, columns=["state", "year", "T", "y"])


def _kink_df(seed=0, n=800, kink=True):
    """Piecewise-linear DGP: slope 0.5 below z=2, 2.5 above (kink 2.0)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.0, 4.0, n)
    if kink:
        y = 1.0 + 0.5 * np.minimum(z, 2.0) + 2.5 * np.maximum(z - 2.0, 0.0)
    else:
        y = 1.0 + 0.5 * z
    return pd.DataFrame({"z": z, "y": y + rng.normal(0.0, 0.3, n)})


def _iv_df(seed=100, mu2=180.0):
    """make_iv_synthetic frame with T binarized at its median so the profiler
    finds a treatment candidate; n=96 keeps every other family below its row
    floor (rdd needs 100, dee 200), isolating the iv runner."""
    d = make_iv_synthetic(n=96, p=8, s=3, mu2=mu2, rng=np.random.default_rng(seed))
    df = d.df.copy()
    df["T"] = (df["T"] > df["T"].median()).astype(int)
    return df, d.pool_names


# ---------------------------------------------------------------- panel e2e


def test_panel_shape_end_to_end(tmp_path):
    df = _panel_df(seed=0)
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET)

    assert list(res.families) == list(FAMILY_ORDER)  # all seven present

    did = res.families["did"]
    # no column groups the states: the scan runs, but has nothing to compare
    assert did.status == "inconclusive", did.reason
    assert np.isfinite(did.key_numbers["p_value"])

    sc = res.families["sc"]
    assert sc.status in {"credible", "null"}, sc.reason
    p = sc.key_numbers["p_value"]
    n_placebos = sc.key_numbers["n_placebos"]
    assert np.isfinite(p)
    # +1-rank granularity: p is an integer multiple of 1/(n_used+1)
    assert abs(p * (n_placebos + 1) - round(p * (n_placebos + 1))) < 1e-9
    assert sc.diagnostics["treated_unit"] == "u03"  # auto-derived from T
    assert sc.diagnostics["t0"] == 2000.0
    assert np.isfinite(sc.key_numbers["att_post"])

    # 192 rows < 200: dee under its row floor regardless of extras
    assert res.families["dee"].status in {"skipped", "needs_input"}


# ---------------------------------------------------------------- kink


def test_kink_declared_cutoff(tmp_path):
    res = survey(_kink_df(seed=0), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "out", cutoffs={"z": 2.0})
    kink = res.families["kink"]
    assert kink.status == "credible", kink.reason
    assert 1.0 <= kink.key_numbers["tau"] <= 3.0  # true slope change 2.0
    assert kink.key_numbers["min_holm_p"] <= ALPHA
    assert np.isfinite(kink.key_numbers["bandwidth"])
    assert kink.key_numbers["n_used"] > 0
    rows = kink.diagnostics["sensitivity"]["z"]
    assert len(rows) == 3  # bandwidths {0.5, 1, 2} x bw
    assert all(set(r) == {"bandwidth", "tau", "se"} for r in rows)

    res0 = survey(_kink_df(seed=0, kink=False), rng=np.random.default_rng(0),
                  out_dir=tmp_path / "out0", cutoffs={"z": 2.0})
    assert res0.families["kink"].status == "null"


# ---------------------------------------------------------------- iv


def test_iv_declared_instruments(tmp_path):
    df, pool = _iv_df(seed=100, mu2=180.0)
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 instruments=pool)
    iv = res.families["iv"]
    assert iv.status == "credible", iv.reason
    assert iv.key_numbers["n_selected"] >= 1
    assert iv.key_numbers["first_stage_F"] > 10
    assert np.isfinite(iv.key_numbers["tau"])
    assert iv.key_numbers["n_discovery"] + iv.key_numbers["n_estimation"] == len(df)

    df0, pool0 = _iv_df(seed=100, mu2=0.0)  # pi = 0: pure-noise pool
    res0 = survey(df0, rng=np.random.default_rng(0), out_dir=tmp_path / "out0",
                  instruments=pool0)
    iv0 = res0.families["iv"]
    assert iv0.status == "null"
    assert "no instrument selected" in iv0.reason


def _two_offers_df(direct, seed=5, n=1200):
    """Two offers move the treatment (true effect 1); offer2 also enters the
    outcome directly with size ``direct`` (0 = both instruments valid)."""
    rng = np.random.default_rng(seed)
    z1, z2, u = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    treatment = (0.7 * z1 + 0.7 * z2 + u > 0).astype(int)
    y = treatment + 0.8 * u + direct * z2 + rng.normal(size=n)
    return pd.DataFrame({"offer1": z1, "offer2": z2, "treatment": treatment, "outcome": y})


def _iv_family(df, tmp_path, seed=0):
    """The iv family alone (the full survey of 1,200 rows also scans rdd: 9 s)."""
    intake = SimpleNamespace(
        profile=SimpleNamespace(
            treatment_candidates=["treatment"], panel_candidates=[],
            columns=[
                SimpleNamespace(name=c, dtype=str(df[c].dtype), is_numeric=True,
                                is_time_like=False, is_monotone=False)
                for c in df.columns
            ],
        ),
        understanding=SimpleNamespace(
            treatments=[], did_structures=[], outcomes=[SimpleNamespace(column="outcome")]
        ),
    )
    return runner._run_iv(
        df, intake, DeclaredInputs(instruments=["offer1", "offer2"]), None, None,
        np.random.default_rng(seed), tmp_path, {},
    )


def test_iv_contradicting_instruments_are_not_credible(tmp_path):
    # Overnight review natex-iv-5 / natex-survey-12: the over-identification
    # test (p ~ 1e-16) and an empty Anderson-Rubin set were printed next to a
    # "credible" verdict.
    good = _iv_family(_two_offers_df(0.0), tmp_path)
    assert good.status == "credible", good.reason
    assert abs(good.key_numbers["tau"] - 1.0) < 0.6
    bad = _iv_family(_two_offers_df(0.8), tmp_path)
    assert bad.status == "inconclusive", bad.reason
    assert "the instruments contradict each other" in bad.reason
    assert bad.key_numbers["n_selected"] == 2
    assert bad.key_numbers["j_p"] < 1e-6  # the numbers stay in the table


@pytest.mark.parametrize(
    ("j_p", "ar_kind", "status", "words"),
    [
        (0.40, "interval", "credible", "first-stage F=50.0"),
        (None, "interval", "credible", "first-stage F=50.0"),  # one instrument: no J
        (0.05, "interval", "inconclusive", "over-identification test p=0.05"),
        (0.40, "empty", "inconclusive", "Anderson-Rubin set is empty"),
        (0.40, "disjoint", "inconclusive", "no finite range of effects"),
        (None, "unbounded", "inconclusive", "no finite range of effects"),
        (0.40, None, "inconclusive", "Anderson-Rubin set is unavailable"),
        (float("nan"), "interval", "inconclusive", "could not be computed"),
    ],
)
def test_iv_verdict_reads_the_estimate_diagnostics(
    tmp_path, monkeypatch, j_p, ar_kind, status, words
):
    estimate = IVEstimate(
        tau=1.0, se=0.1, ci=(0.8, 1.2), method="2sls", first_stage_F=50.0, partial_r2=0.4,
        weak_instrument=False, j_stat=None, j_p=j_p, j_df=0 if j_p is None else 1, n_used=50,
        ar_ci=(0.8, 1.2) if ar_kind == "interval" else None, ar_kind=ar_kind,
    )
    search = SimpleNamespace(
        selected=["offer1", "offer2"], weak=False, first_stage_F=60.0, partial_r2=0.4
    )
    found = SimpleNamespace(search=search, estimate=estimate, n_discovery=50, n_estimation=50)
    monkeypatch.setattr(runner, "discover_instruments", lambda *a, **k: found)
    iv = _iv_family(_two_offers_df(0.0, n=100), tmp_path)
    assert iv.status == status, iv.reason
    assert words in iv.reason


# ---------------------------------------------------------------- bunching


def test_bunching_declared_threshold(tmp_path):
    rng = np.random.default_rng(0)  # task-4 calibrated draw (seed 0)
    s = rng.uniform(-1.0, 1.0, 2000)
    bump = s[(s >= 0.0) & (s < 0.1)]
    gap = np.concatenate([s, bump, bump])  # mass on [0, 0.1] tripled

    res = survey(pd.DataFrame({"v": gap}), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "gap", thresholds={"v": 0.0}, bunching_window=1.0)
    b = res.families["bunching"]
    assert b.status == "credible", b.reason
    assert b.key_numbers["min_holm_p"] <= ALPHA
    assert b.key_numbers["n_finite"] == len(gap)
    assert np.isfinite(b.key_numbers["theta"])
    # issue #41: the per-threshold detail carries the Wald SE alongside theta
    se = b.diagnostics["per_threshold"]["v"]["se"]
    assert se is not None and np.isfinite(se) and se > 0

    res0 = survey(pd.DataFrame({"v": s}), rng=np.random.default_rng(0),
                  out_dir=tmp_path / "null", thresholds={"v": 0.0}, bunching_window=1.0)
    assert res0.families["bunching"].status == "null"

    # audit 18: a threshold on a calendar-time column carries the caveat
    # (exact dates: 15 rows on each of 20 whole years are too coarse for 20 bins)
    years = pd.DataFrame({"year": np.random.default_rng(1).uniform(1990, 2010, 300)})
    resy = survey(years, rng=np.random.default_rng(0),
                  out_dir=tmp_path / "year", thresholds={"year": 2000.0},
                  bunching_window=10.0)
    by = resy.families["bunching"]
    assert by.status in {"credible", "null"}
    assert "information-free" in " ".join(by.diagnostics["caveats"])


def test_bunching_small_side_refusal_surfaces_counts(tmp_path):
    """Issue #44: a declared threshold with almost all mass on one side
    (67/3, above the family's 60-row applicability floor) must refuse with
    NaN — surfaced per threshold as n_left/n_right and a note — and the
    family lands on the degenerate-fit inconclusive verdict (a refusal is
    not a null result), never a fabricated verdict from a 4-parameter GLM on
    <= 2 informative bins."""
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.uniform(20.0, 24.9, 67), rng.uniform(25.0, 26.0, 3)])
    res = survey(pd.DataFrame({"v": x}), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "small", thresholds={"v": 25.0}, bunching_window=5.0)
    b = res.families["bunching"]
    assert b.status == "inconclusive"
    assert "degenerate" in b.reason
    detail = b.diagnostics["per_threshold"]["v"]
    assert detail["p_value"] is None  # NaN -> None via jsonable
    assert detail["n_left"] == 67 and detail["n_right"] == 3
    assert "side" in detail["note"]


def test_bunching_window_threads_through_survey(tmp_path):
    """Issue #42: ``bunching_window`` restricts every declared-threshold
    density fit to |x - threshold| <= window (the EU-AI-Act shape: a wide
    support dilutes a local sub-threshold excess). The per-threshold detail
    must match a direct windowed binned_poisson_jump call bitwise and record
    the window used."""
    from natex.validate.density import binned_poisson_jump

    rng = np.random.default_rng(3)
    x = 25.0 + np.concatenate(
        [rng.uniform(-10.0, 10.0, 4000), rng.uniform(-0.4, 0.0, 300)]
    )
    res = survey(pd.DataFrame({"log10_flops": x}), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "win", thresholds={"log10_flops": 25.0},
                 bunching_window=1.0)
    b = res.families["bunching"]
    assert b.status == "credible", b.reason
    detail = b.diagnostics["per_threshold"]["log10_flops"]
    assert detail["window"] == 1.0
    direct = binned_poisson_jump(x - 25.0, window=1.0)
    assert detail["p_value"] == direct.p_value  # bitwise
    assert detail["theta"] == direct.theta


def _incomes(seed=0, n=4000):
    """Smooth log-normal incomes: no bunching anywhere."""
    return np.random.default_rng(seed).lognormal(10.5, 0.6, n)


def test_bunching_without_a_window_is_inconclusive_and_names_the_option(tmp_path):
    """The density model is a straight line (in logs) on each side of the
    threshold. Over the full range the ordinary curvature of a smooth density
    reads as a jump (p < 1e-20 on these incomes), so without a declared local
    window nothing is tested."""
    df = pd.DataFrame({"income": _incomes()})
    b = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "none",
               thresholds={"income": 50000.0}).families["bunching"]
    assert b.status == "inconclusive"
    assert "--bunching-window income=WIDTH" in b.reason[:70]  # survives the CLI cut
    assert b.key_numbers["p_value"] is None and b.key_numbers["theta"] is None
    detail = b.diagnostics["per_threshold"]["income"]
    assert detail["window"] is None and "window" in detail["note"]

    b = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "local",
               thresholds={"income": 50000.0}, bunching_window=5000.0).families["bunching"]
    assert b.status == "null", b.reason


@pytest.mark.parametrize("below", [True, False])
def test_bunching_reason_states_the_direction(tmp_path, below):
    """A pile-up just below and a pile-up just above are opposite findings."""
    rng = np.random.default_rng(1)
    x = _incomes()
    near = (np.abs(x - 50000.0) < 1500.0) & (rng.random(len(x)) < 0.7)
    x[near] = 50000.0 + (-1 if below else 1) * rng.uniform(1.0, 1000.0, near.sum())
    b = survey(pd.DataFrame({"income": x}), rng=np.random.default_rng(0),
               out_dir=tmp_path / "out", thresholds={"income": 50000.0},
               bunching_window=5000.0).families["bunching"]
    assert b.status == "credible", b.reason
    assert (b.key_numbers["theta"] < 0) is below
    head = "missing mass just above" if below else "excess mass just above"
    assert f"at income=50000: {head}" in b.reason


def test_bunching_windows_per_column(tmp_path):
    """One window per threshold column; a column without one stays untested and
    the reason says so, also when another column is credible."""
    rng = np.random.default_rng(2)
    score = rng.uniform(0.0, 100.0, 4000)
    move = (score > 58.0) & (score < 60.0)
    score[move] = 60.0 + rng.uniform(0.0, 2.0, move.sum())
    df = pd.DataFrame({"score": score, "income": _incomes()})
    b = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
               thresholds={"income": 50000.0, "score": [30.0, 60.0]},
               bunching_window={"score": 10.0}).families["bunching"]
    assert b.status == "credible", b.reason
    assert "at score=60: excess mass just above" in b.reason
    assert "score=30" not in b.reason  # tested, and not a finding
    assert "--bunching-window income=WIDTH" in b.reason
    per = b.diagnostics["per_threshold"]
    assert per["score=30"]["window"] == per["score=60"]["window"] == 10.0
    assert per["income"]["p_value"] is None
    assert b.diagnostics["p_holm"]["income"] is None


# ---------------------------------------------------------------- time roles


def test_declared_time_gets_the_calendar_time_kink_gate(tmp_path):
    """A smooth curve without a bend: the ordinary HC1 p calls the curvature a
    kink. A column declared with ``time=`` is judged by the placebo-calibrated
    p, whatever its name."""
    hour = np.arange(240.0)
    y = 0.25 * (hour / 12.0) ** 2 + np.random.default_rng(1).normal(0.0, 1.0, 240)
    df = pd.DataFrame({"hour": hour, "y": y})
    kink = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "declared",
                  cutoffs={"hour": 120.0}, thresholds={"hour": 120.0}, bunching_window=60.0,
                  time="hour")
    k = kink.families["kink"]
    assert k.status == "null", k.reason
    assert k.diagnostics["per_cutoff"]["hour"]["inference"] == "placebo_calibrated"
    assert any("is calendar time" in c for c in k.diagnostics["caveats"])
    assert "information-free" in " ".join(kink.families["bunching"].diagnostics["caveats"])

    # Undeclared, the report says how to declare it.
    k = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "undeclared",
               cutoffs={"hour": 120.0}).families["kink"]
    assert any("--time hour" in c for c in k.diagnostics["caveats"])


def test_declared_time_is_not_a_forcing_column(tmp_path):
    rng = np.random.default_rng(4)
    df = pd.DataFrame({
        "tick": np.arange(200.0), "x": rng.normal(size=200), "y": rng.normal(size=200),
        "treat": rng.integers(0, 2, 200),
    })
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET, time="tick")
    searched = res.families["rdd"].diagnostics["searched"]
    assert "tick" not in searched["role_space"]["forcing"]
    assert ("tick", "forcing") in {(e["column"], e["role"]) for e in searched["excluded"]}


@pytest.mark.parametrize("column", ["monthly_income", "candidate_vote_margin"])
def test_running_variable_with_a_time_word_inside_its_name_is_scanned(tmp_path, column):
    """A cutoff rule on monthly_income is a textbook discontinuity, not a
    mechanical step in calendar time."""
    rng = np.random.default_rng(9)
    z = rng.gamma(5.0, 500.0, 300)
    treat = (z < 2200.0).astype(int)
    df = pd.DataFrame({
        "savings": 0.1 * z + 80.0 * treat + rng.normal(0.0, 60.0, 300), column: z, "benefit": treat,
    })
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out", budget=_BUDGET)
    rdd = res.families["rdd"]
    assert "mechanical" not in rdd.reason
    assert column in rdd.diagnostics["searched"]["role_space"]["forcing"]
    assert res.dataset["time_column"] is None


def _only(family, monkeypatch):
    """Switch the other families and the charts off, for loops over many files."""
    monkeypatch.setattr(runner, "missing_matplotlib_reason", lambda: "no figures")
    for name in FAMILY_ORDER:
        if name != family:
            off = FamilyResult(family=name, status="skipped", reason="switched off")
            monkeypatch.setattr(runner, f"_run_{name}", lambda *a, _off=off, **k: _off)


def _states_and_years(seed, relevance, per_state):
    """20 states x 30 years; the instrument has one value per state or per row."""
    rng = np.random.default_rng([2026, 12, 6, seed])
    state, year = np.repeat(np.arange(20), 30), np.tile(np.arange(30), 20)
    z = rng.normal(size=20)[state] if per_state else rng.normal(size=600)
    habit, u = rng.normal(size=20)[state], rng.normal(size=600)
    treat = (relevance * z + habit + u + rng.normal(size=600) > 0).astype(int)
    return pd.DataFrame({"state": [f"s{i:02d}" for i in state], "year": 2000 + year,
                         "treat": treat, "z": z, "y": treat + habit + u + rng.normal(size=600)})


@pytest.mark.parametrize("declare", [True, False])
def test_iv_does_not_count_the_years_of_a_state_as_separate_cases(monkeypatch, tmp_path, declare):
    """Random numbers, one per state, looked like a strong instrument: 20 states
    were counted as 600 rows."""
    _only("iv", monkeypatch)
    roles = {"unit": "state", "time": "year"} if declare else {}

    def verdicts(relevance, per_state, seeds=12):
        return [survey(_states_and_years(s, relevance, per_state), rng=np.random.default_rng(s),
                       out_dir=tmp_path, instruments=["z"], **roles).families["iv"]
                for s in range(seeds)]

    random = verdicts(0.0, per_state=True)
    assert "credible" not in {v.status for v in random}
    told = [v for v in random if v.status == "inconclusive"]
    assert told and all("one row per state" in v.reason for v in told)
    assert {v.status for v in verdicts(1.0, per_state=False, seeds=3)} == {"credible"}


@pytest.mark.parametrize("twice", [1, 120])
def test_iv_a_few_people_with_two_rows_do_not_void_a_lottery(monkeypatch, tmp_path, twice):
    """One person entered twice among 800 rows, or the households of a household lottery:
    "800 rows are only 799 separate cases" turned a sound design into "inconclusive"."""
    _only("iv", monkeypatch)
    rng = np.random.default_rng(1)
    who = np.r_[np.arange(800 - twice), np.arange(twice)]
    won, ability = rng.integers(0, 2, 800)[who], rng.normal(size=800)[who]
    enrolled = (1.6 * won + 0.7 * ability + rng.normal(size=800) > 0.8).astype(int)
    df = pd.DataFrame({"person": [f"p{i:03d}" for i in who], "enrolled": enrolled, "won": won,
                       "income": 2.0 * enrolled + 0.8 * ability + rng.normal(size=800)})
    iv = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, instruments=["won"],
                unit="person").families["iv"]
    assert iv.status == "credible", iv.reason
    assert iv.key_numbers["tau"] == pytest.approx(2.0, abs=0.5)


@pytest.mark.parametrize("declare", [True, False])
def test_iv_does_not_count_the_states_of_a_year_as_separate_cases(monkeypatch, tmp_path, declare):
    """An oil price has one value per year for all states: the same fault as one per state."""
    _only("iv", monkeypatch)
    verdicts = []
    for seed in range(12):
        df = _states_and_years(seed, 0.0, per_state=True)  # the same file, roles exchanged
        df = df.assign(state=[f"s{y - 2000:02d}" for y in df["year"]],
                       year=[2000 + int(s[1:]) for s in df["state"]])
        roles = {"unit": "state", "time": "year"} if declare else {}
        verdicts.append(survey(df, rng=np.random.default_rng(seed), out_dir=tmp_path,
                               instruments=["z"], **roles).families["iv"])
    assert "credible" not in {v.status for v in verdicts}
    told = [v for v in verdicts if v.status == "inconclusive"]
    assert told and all("one row per year" in v.reason for v in told)


# ---------------------------------------------------------------- sc


def test_sc_aggregates_two_ever_treated_units(tmp_path):
    """Issue #50: TWO ever-treated units aggregate into one treated series
    (per-time mean) instead of the former needs_input refusal."""
    df = _panel_df(seed=0, treated=("u03", "u07"))
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET)
    sc = res.families["sc"]
    assert sc.status in ("credible", "null"), (sc.status, sc.reason)
    assert sc.diagnostics["treated_units_aggregated"] == ["u03", "u07"]
    assert "aggregate" in str(sc.diagnostics["treated_unit"])
    assert any("aggregat" in c for c in sc.diagnostics["caveats"])


def _policy_in_six_of_22(seed, effect):
    rng = np.random.default_rng([2026, 12, 22, seed])
    unit, year = np.repeat(np.arange(22), 18), np.tile(np.arange(2000, 2018), 22)
    policy = ((unit < 6) & (year >= 2010)).astype(int)
    y = rng.normal(0, 2, 22)[unit] + rng.normal(size=unit.size) + effect * policy
    return pd.DataFrame({"unit": [f"u{u:02d}" for u in unit], "year": year, "policy": policy,
                         "y": y})


def test_sc_ranks_each_of_several_treated_units(monkeypatch, tmp_path):
    """The average of six units is far quieter than one unit. Ranked among
    single donors it came first in a third of all policies without any effect."""
    _only("sc", monkeypatch)

    def credible(effect):
        found = 0
        for seed in range(40):
            sc = survey(_policy_in_six_of_22(seed, effect), rng=np.random.default_rng(seed),
                        out_dir=tmp_path, unit="unit", time="year").families["sc"]
            assert "6 treated units" in sc.reason
            found += sc.status == "credible"
        return found

    assert credible(0.0) <= 5  # the gate allows 5%, so 2 of 40; it was 18
    assert credible(2.0) >= 28


def test_sc_names_a_treated_unit_without_an_outcome_after_the_start(tmp_path):
    """The donors were fine; the reason used to blame them."""
    df = _panel_df(seed=0, treated=("u03",))
    df.loc[df["T"] == 1, "y"] = np.nan
    sc = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                budget=_BUDGET).families["sc"]
    assert sc.status == "inconclusive" and sc.key_numbers["n_placebos"] >= 5
    assert "too few usable placebos" not in sc.reason and "treated unit" in sc.reason


@pytest.mark.parametrize("treated", [("u03", "u05"), ("u03", "u04", "u05")])
def test_sc_leaves_a_treated_unit_without_a_past_out(monkeypatch, tmp_path, treated):
    """u05 has no outcome before the start. It has no rank: with one other unit the
    rank-sum p could not get below 1 / (donors + 1) = 0.09, so an effect of 20 standard
    deviations was "null" at the 5% gate. And in the average its level (30 above the
    others) looked like a part of the effect."""
    _only("sc", monkeypatch)
    df = _panel_df(seed=0, treated=treated)
    df.loc[df["state"] == "u05", "y"] += 30.0
    late = (df["state"] == "u05") & (df["year"] < 2000)
    sc = survey(df[~late], rng=np.random.default_rng(0), out_dir=tmp_path).families["sc"]
    assert sc.status == "credible", sc.reason
    assert f"{len(treated) - 1} of {len(treated)} treated units" in sc.reason
    assert sc.diagnostics["treated_units_left_out"] == ["u05"]
    without = survey(df[df["state"] != "u05"], rng=np.random.default_rng(0),
                     out_dir=tmp_path).families["sc"]
    assert sc.key_numbers == without.key_numbers


def test_sc_does_not_blame_the_treated_unit_for_missing_donors(monkeypatch, tmp_path):
    _only("sc", monkeypatch)
    df = _panel_df(seed=0, treated=("u03",))
    df.loc[(df["state"] != "u03") & (df["year"] >= 2000), "y"] = np.nan
    sc = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path).families["sc"]
    assert sc.status == "inconclusive"
    assert "treated unit has no" not in sc.reason and "donors" in sc.reason


# ---------------------------------------------------------------- dee


def test_dee_gate_no_gp_extra(monkeypatch, tmp_path):
    """find_spec -> None for torch/gpytorch: dee never runs and the reason
    names the extra. With find_spec real and torch actually absent (core-only
    CI) the same skip holds through the identical predicate."""
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a: None if name in ("torch", "gpytorch") else real(name, *a),
    )
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(250, 4)),
                      columns=[f"x{i}" for i in range(4)])
    res = survey(df, rng=np.random.default_rng(1), out_dir=tmp_path / "out")
    dee = res.families["dee"]
    assert dee.status == "skipped"
    assert 'natex-discovery[gp]' in dee.reason
    assert dee.applicability["heuristic"]["status"] == "inapplicable"


def test_issue_34_vacuous_placebo_battery_not_demoted(monkeypatch, tmp_path):
    """Issue #34: ``placebo_passed`` is None (not True) for a vacuous battery;
    the rdd gate must not misread that null as a FAILED battery — a scan that
    clears every other gate stays credible, with the vacuity named in the
    reason instead of the old unconditional 'placebo battery passed'."""
    from types import SimpleNamespace

    from natex.survey import runner as runner_mod

    rng = np.random.default_rng(0)
    n = 120
    z = rng.normal(size=n)
    df = pd.DataFrame({"z": z, "T": (z >= 0).astype(float), "y": rng.normal(size=n)})
    intake = SimpleNamespace(
        search_plan=SimpleNamespace(ranked=lambda: [], budget={}),
        prep_plan=SimpleNamespace(apply=lambda frame: (frame, []), column_roles={}),
        profile=SimpleNamespace(
            treatment_candidates=["T"], forcing_candidates=["z"], columns=[],
            panel_candidates=[],
        ),
        understanding=SimpleNamespace(
            outcomes=[SimpleNamespace(column="y")], did_structures=[]
        ),
    )
    summary = {
        "placebo_passed": None,
        "placebo_note": "no non-forcing covariate was testable; placebo battery vacuous",
        "placebo_holm": {},
        "density_p": 0.5,
        "effects": {},
    }
    best = SimpleNamespace(
        summary=summary, p_value=0.01, llr=5.0,
        candidate=SimpleNamespace(
            model_dump=lambda: {"design": "rdd"}, treatment="T"
        ),
    )
    rep = SimpleNamespace(searched={"n_scanned": 1}, best=lambda: best, configs=[])
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    res = runner_mod._run_rdd(
        df, intake, None, None, None, np.random.default_rng(0), tmp_path, {},
    )
    assert res.status == "credible", res.reason
    assert "placebo battery failed" not in res.reason
    assert "vacuous" in res.reason


def test_dee_skipped_without_credible_rdd(monkeypatch, tmp_path):
    """Runtime gate on top of applicability: rdd forced to 'null' => dee is
    skipped with the exact no-validated-discovery reason (cheap unit — no
    scan, no GP; runs in every environment via the find_spec stub)."""
    from natex.survey import runner as runner_mod

    real = importlib.util.find_spec
    monkeypatch.setattr(  # make dee applicable even without the gp extra
        importlib.util, "find_spec",
        lambda name, *a: object() if name in ("torch", "gpytorch") else real(name, *a),
    )
    monkeypatch.setattr(
        runner_mod, "_run_rdd",
        lambda *a, **k: FamilyResult(family="rdd", status="null",
                                     reason="forced null (test)"),
    )
    ds, _ = make_synthetic(n=300, px=2, pz=2, zeta=6.0, kind="binary",
                           rng=np.random.default_rng(0))
    res = survey(ds.df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET)
    dee = res.families["dee"]
    assert dee.status == "skipped"
    assert dee.reason == "no validated rdd discovery to debias"


def _open_the_dee_gates(monkeypatch):
    """dee applicable without the gp extra, and the real rdd family result
    marked credible: which design dee receives is under test, not the verdict."""
    from natex.survey import runner as runner_mod

    real, real_rdd = importlib.util.find_spec, runner_mod._run_rdd
    monkeypatch.setattr(
        importlib.util, "find_spec",
        lambda name, *a: object() if name in ("torch", "gpytorch") else real(name, *a),
    )

    def credible_rdd(*args, **kwargs):
        res = real_rdd(*args, **kwargs)
        res.status = "credible"
        return res

    monkeypatch.setattr(runner_mod, "_run_rdd", credible_rdd)
    return runner_mod


def test_dee_oversized_query_grid_skipped_rest_kept(monkeypatch, tmp_path):
    """Eight running variables: 8^8 = 16.8 million grid points. dee is skipped
    with the size as the reason, before its scan; the other families and
    survey.json are untouched."""
    import json

    runner_mod = _open_the_dee_gates(monkeypatch)
    monkeypatch.setattr(
        runner_mod, "lord3_scan", lambda *a, **k: pytest.fail("dee scan started")
    )
    monkeypatch.setattr(
        runner_mod, "dee_debias", lambda *a, **k: pytest.fail("dee_debias started")
    )
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"v{i}": rng.normal(size=250) for i in range(8)})
    df["T"] = (df["v0"] > 0).astype(int)
    df["y"] = df["T"] + rng.normal(size=250)
    out = tmp_path / "out"
    # max_configs=1: the reported design is T on all eight columns (v0 is the outcome guess)
    res = survey(df, rng=np.random.default_rng(0), out_dir=out,
                 budget={**_BUDGET, "max_configs": 1})
    dee = res.families["dee"]
    assert dee.status == "skipped", (dee.status, dee.reason, dee.error)
    assert "8^" in dee.reason and "limit" in dee.reason
    assert res.coverage["not_run"]["dee"] == dee.reason
    assert "dee" not in res.coverage["ran"]
    assert res.families["rdd"].status == "credible"
    saved = json.loads((out / "survey.json").read_text(encoding="utf-8"))
    assert saved["families"]["dee"]["reason"] == dee.reason
    assert dee.reason in (out / "report.md").read_text(encoding="utf-8")


def test_dee_never_asks_for_full_covariances(monkeypatch, tmp_path):
    """The survey reports only means and weights, so the ensemble step must
    not build a (grid points) x (grid points) matrix."""
    runner_mod = _open_the_dee_gates(monkeypatch)
    seen = {}

    def spy(ds, query, scan, **kwargs):
        seen.update(kwargs, shape=query.shape)
        raise ValueError("stopped by the test before fitting")

    monkeypatch.setattr(runner_mod, "dee_debias", spy)
    ds, _ = make_synthetic(n=300, px=2, pz=2, zeta=6.0, kind="binary",
                           rng=np.random.default_rng(0))
    survey(ds.df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
           budget={**_BUDGET, "max_configs": 1})  # the first design has an outcome
    assert seen["full_cov"] is False


@pytest.mark.skipif(importlib.util.find_spec("torch") is None
                    or importlib.util.find_spec("gpytorch") is None,
                    reason="gp extra not installed")
def test_dee_runs_after_credible_rdd(tmp_path):
    """When rdd is credible on the synthetic, dee actually executes and lands
    on credible|null (a degenerate surface is an honest null, never a crash).

    q must be >= 19: the +1-rank scan p has floor 1/(q+1), so q=9 can never
    clear ALPHA=0.05. Calibrated across survey seeds 0-4 on
    make_synthetic(n=400, px=2, pz=2, zeta=8.0, DGP seed 0) with budget
    q=19/k=30: rdd credible (p=0.05) on 5/5 seeds; dee reached an honest
    null (2 usable experiments < 3) on 5/5. Survey seed 0 pinned.
    """
    ds, _ = make_synthetic(n=400, px=2, pz=2, zeta=8.0, kind="binary",
                           rng=np.random.default_rng(0))
    res = survey(ds.df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget={"q": 19, "k": 30})
    assert res.families["rdd"].status == "credible", res.families["rdd"].reason
    dee = res.families["dee"]
    # a degenerate experiment ensemble is "could not fit", never a null
    assert dee.status in {"credible", "inconclusive"}, dee.reason
    assert "w_debias" in dee.key_numbers
    assert dee.key_numbers["n_experiments"] >= 0


def _coin_first_df(outcome_is_running=False, seed=0, n=300):
    """'coin' is a coin flip and the first binary column; the valid design is
    admitted = (points >= 55). With ``outcome_is_running`` the first numeric
    column, which natex guesses to be the outcome, is the running variable."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(0.0, 100.0, n)
    admitted = ((points >= 55.0) ^ (rng.random(n) < 0.02)).astype(int)
    salary = rng.normal(30.0, 3.0, n) + 2.0 * admitted
    first, second = ("points", "salary") if outcome_is_running else ("salary", "points")
    cols = {"points": points, "salary": salary}
    return pd.DataFrame({first: cols[first], second: cols[second],
                         "coin": rng.integers(0, 2, n), "admitted": admitted})


def test_dee_debiases_the_validated_treatment(monkeypatch, tmp_path):
    """dee only starts because the rdd family validated a discovery: it must
    debias THAT one, not the configuration the run was started from."""
    from natex.survey import runner as runner_mod

    _open_the_dee_gates(monkeypatch)
    seen = []
    real = runner_mod.dee_debias

    def spy(ds, *args, **kwargs):
        seen.append(ds.spec)
        return real(ds, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "dee_debias", spy)
    out = tmp_path / "out"
    # max_configs=2: only coin ~ points and admitted ~ points, both with an outcome
    res = survey(_coin_first_df(), rng=np.random.default_rng(0), out_dir=out,
                 budget={**_BUDGET, "max_configs": 2})
    best = res.families["rdd"].diagnostics["best_candidate"]
    assert (best["treatment"], best["forcing"]) == ("admitted", ["points"])
    assert [(s.treatment, s.outcome, s.forcing) for s in seen] == [
        ("admitted", "salary", ["points"])
    ]
    dee = res.families["dee"]
    assert dee.status in {"credible", "inconclusive"}, dee.reason
    assert {k: dee.diagnostics[k] for k in ("treatment", "outcome", "forcing")} == {
        "treatment": "admitted", "outcome": "salary", "forcing": ["points"],
    }
    assert "- treatment: admitted" in (out / "report.md").read_text(encoding="utf-8")


def test_dee_uses_a_validated_configuration_of_the_same_treatment_with_an_outcome(
    monkeypatch, tmp_path
):
    """The full scan's winner is admitted ~ salary, points: it uses the guessed
    outcome as a running variable. admitted ~ points passed the same checks,
    so dee debiases that one and says so."""
    _open_the_dee_gates(monkeypatch)
    res = survey(_coin_first_df(), rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 budget=_BUDGET)
    best, dee = res.families["rdd"].diagnostics["best_candidate"], res.families["dee"]
    assert (best["treatment"], best["outcome"]) == ("admitted", None)
    assert dee.diagnostics["treatment"] == "admitted"
    assert dee.diagnostics["outcome"] == "salary"
    assert dee.diagnostics["forcing"] == ["points"]
    assert any("leaves no outcome to debias" in c for c in dee.diagnostics["caveats"])


def test_dee_never_stands_in_a_configuration_that_failed_a_check():
    """Same treatment and an outcome are not enough: a larger scan p, cuts hidden
    by tied values, a failed placebo battery or a rejecting (or missing) density
    test all disqualify. (Its corrected p: tests/test_combined_fixes.py.)"""
    from natex.data.spec import Dataset, DatasetSpec
    from natex.discover import ConfigRecord, DiscoverReport, best_dataset
    from natex.intake.plans import DesignCandidate
    from natex.survey.runner import _validated_design

    df = _coin_first_df(n=60)
    start = Dataset(df, DatasetSpec(treatment="coin", outcome="salary", forcing=["points"],
                                    covariates=["points"]))

    def record(treatment, forcing, outcome, p=0.01, placebo=True, density=0.5, ties=None):
        return ConfigRecord(
            candidate=DesignCandidate(design="rdd", treatment=treatment, forcing=forcing,
                                      outcome=outcome),
            source="exhaustive", status="scanned", llr=9.0, p_value=p,
            summary={"placebo_passed": placebo, "density_p": density,
                     **({"ties": {"noise_seed": 1, "inconclusive": ties}} if ties else {})},
        )

    winner = record("admitted", ["salary", "points"], None)

    def chosen(*others):
        rep = DiscoverReport(configs=[winner, *others], searched={}, best_index=0,
                             guidance_log_path=None)
        headed, caveat = _validated_design(rep)
        ds = best_dataset(start, headed)
        assert ds.spec.treatment == "admitted"  # never the coin
        return ds.spec.outcome, caveat is not None

    good = record("admitted", ["points"], "salary")
    assert chosen(good) == ("salary", True)
    assert chosen(record("admitted", ["points"], "salary", placebo=None)) == ("salary", True)
    for bad in (
        record("coin", ["points"], "salary"),
        record("admitted", ["points"], "salary", p=0.02),
        record("admitted", ["points"], "salary", ties="60 of 60 neighborhoods could not be cut"),
        record("admitted", ["points"], "salary", placebo=False),
        record("admitted", ["points"], "salary", density=0.01),
        record("admitted", ["points"], "salary", density=float("nan")),
    ):
        assert chosen(bad) == (None, False)


def test_dee_is_inconclusive_when_the_validated_design_has_no_outcome(monkeypatch, tmp_path):
    """The guessed outcome turned out to be the running variable: there is no
    outcome left to debias, and dee must not fall back to another treatment."""
    _open_the_dee_gates(monkeypatch)
    res = survey(_coin_first_df(outcome_is_running=True), rng=np.random.default_rng(0),
                 out_dir=tmp_path / "out", budget=_BUDGET)
    best, dee = res.families["rdd"].diagnostics["best_candidate"], res.families["dee"]
    assert (best["treatment"], best["outcome"]) == ("admitted", None)
    assert dee.status == "inconclusive"
    assert "no outcome" in dee.reason
    assert dee.diagnostics["treatment"] == "admitted"


# ---------------------------------------------------------------- guidance


def test_guidance_hint_flows_to_config(tmp_path):
    """A MockBackend kink-cutoff config hint reaches the runner (kink executes
    at the proposed cutoff) and the applicability block records the override.

    MockBackend pops in study()'s fixed task order understand -> prepare ->
    search_plan before method_applicability; three empty dicts fail schema
    validation and fall back to NullBackend heuristics (recorded), leaving
    the fourth reply for method_applicability.
    """
    mock = MockBackend([
        {}, {}, {},  # understand / prepare / search_plan -> heuristic fallback
        {
            "families": [
                {
                    "family": "kink",
                    "run": True,
                    "reason": "policy kink at z=1.5 per context",
                    "config_hints": {"cutoffs": [{"column": "z", "value": 1.5}]},
                }
            ]
        },
    ])
    df = _kink_df(seed=0)  # no declared cutoff: kink is needs_input heuristically
    res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out",
                 guidance=mock)
    kink = res.families["kink"]
    assert kink.status in {"credible", "null"}  # it RAN at the proposed cutoff
    assert kink.diagnostics["cutoffs"] == {"z": 1.5}
    assert kink.applicability["override"] == {
        "heuristic_said": False,
        "analyst_said": True,
        "reason": "policy kink at z=1.5 per context",
    }
    assert res.guidance_log_path == "intake/guidance_log.jsonl"
