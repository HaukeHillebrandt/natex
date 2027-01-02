"""natex.discover: ranked-first, exhaustive-still, coverage always reported (spec 6b)."""

import importlib
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from natex.data.spec import Dataset, DatasetSpec
from natex.data.synthetic import make_synthetic
from natex.data.synthetic_did import make_did_synthetic
from natex.discover import discover, enumerate_configs
from natex.intake.plans import DesignCandidate, SearchPlan
from natex.llm import GuidanceResponse, MockBackend
from natex.sweep.designs import benjamini_hochberg

# `from natex.discover import ...` resolves the submodule, but attribute access
# on the package (`natex.discover`) returns the FUNCTION after __init__ rebinds
# the name — monkeypatching must target the real module object.
discover_mod = importlib.import_module("natex.discover")

SMALL = {"k": 25, "q": 9}  # every scan in this file: n <= 300, q = 9, seeded


def _rdd_dataset():
    ds, _ = make_synthetic(n=300, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
    return ds


def _rdd_dataset_with_decoy():
    """The rdd synthetic plus a decoy binary column usable as a second treatment."""
    ds = _rdd_dataset()
    df = ds.df.copy()
    df["holiday"] = (np.arange(len(df)) % 2).astype(float)
    spec = DatasetSpec(
        treatment="T", outcome="y", forcing=["x0", "x1"],
        covariates=["x0", "x1", "holiday"],
    )
    return Dataset(df, spec)


def _two_candidate_plan():
    return SearchPlan(
        candidates=[
            DesignCandidate(design="rdd", treatment="T", outcome="y",
                            forcing=["x0", "x1"], priority=0),
            DesignCandidate(design="rdd", treatment="holiday", outcome="y",
                            forcing=["x0", "x1"], priority=1),
        ]
    )


# ---------------------------------------------------------------------------
# argument contract
# ---------------------------------------------------------------------------


def test_rng_required():
    with pytest.raises(ValueError, match="Generator"):
        discover(_rdd_dataset())


def test_bad_design_named_in_error():
    with pytest.raises(ValueError, match="banana"):
        discover(_rdd_dataset(), design="banana", rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="banana"):
        enumerate_configs(_rdd_dataset(), design="banana")


def test_unknown_budget_key_named_in_error():
    with pytest.raises(ValueError, match="warp_speed"):
        discover(_rdd_dataset(), rng=np.random.default_rng(0), budget={"warp_speed": 1})


def test_unknown_search_plan_budget_keys_ignored():
    # Epoch dogfood finding 3 (natex-runs/REPORT.md section 3): the search_plan
    # schema_hint declares budget with additionalProperties: true, so agent
    # backends legitimately attach extra keys (e.g. a 'note'); discover must
    # honor the advertised schema — known hints apply, unknown keys are
    # ignored — instead of crashing on the plan it solicited.
    plan = SearchPlan(
        candidates=[DesignCandidate(design="rdd", treatment="T", outcome="y",
                                    forcing=["x0", "x1"])],
        budget={**SMALL, "note": "agent rationale", "warp_speed": 1},
    )
    assert SearchPlan.model_json_schema()["properties"]["budget"]["additionalProperties"]
    rep = discover(_rdd_dataset(), search_plan=plan, rng=np.random.default_rng(0))
    assert rep.searched["budget"]["k"] == SMALL["k"]  # known hints still apply
    assert rep.searched["budget"]["q"] == SMALL["q"]
    assert "note" not in rep.searched["budget"]
    assert "warp_speed" not in rep.searched["budget"]


def test_budget_precedence_explicit_wins_over_plan_hints():
    plan = SearchPlan(
        candidates=[DesignCandidate(design="rdd", treatment="T", outcome="y",
                                    forcing=["x0", "x1"])],
        budget={"k": 40, "q": 9},
    )
    rep = discover(_rdd_dataset(), search_plan=plan,
                   rng=np.random.default_rng(1), budget={"k": 25})
    assert rep.searched["budget"]["k"] == 25  # explicit arg wins
    assert rep.searched["budget"]["q"] == 9  # plan hint kept
    assert rep.searched["budget"]["degree"] is None  # default kept: depends on the treatment


# ---------------------------------------------------------------------------
# rdd auto path
# ---------------------------------------------------------------------------


def test_rdd_auto_single_config(tmp_path):
    rep = discover(_rdd_dataset(), rng=np.random.default_rng(1), budget=SMALL,
                   out=tmp_path / "out")
    assert len(rep.configs) == 1
    rec = rep.configs[0]
    assert rec.source == "exhaustive"
    assert rec.status == "scanned"
    assert rec.llr is not None and rec.llr > 0.0
    assert rec.p_value is not None and 0.0 < rec.p_value <= 1.0
    assert rec.n_discoveries >= 1
    assert rec.summary["design"] == "rdd"
    assert set(rec.summary["forcing_influence"]) == {"x0", "x1"}
    assert rep.best() is rec

    payload = json.loads(rep.to_json())
    searched = payload["searched"]
    assert searched["n_total"] == 1
    assert searched["n_scanned"] == 1
    assert searched["n_skipped_budget"] == 0
    assert searched["n_failed"] == 0
    assert searched["n_invalid"] == 0
    assert searched["budget"]["k"] == 25
    assert searched["plan_candidates"] == 0
    assert searched["exhaustive_candidates"] == 1
    assert (tmp_path / "out" / "discover_report.json").exists()
    # no guidance backend => no log will ever be written: the path must be
    # None, not a phantom file reference (dogfood regression, Fitbit run)
    assert payload["guidance_log_path"] is None


def test_coarse_budget_changes_nothing_for_discontinuities():
    """Issue #21 matched the replicas of a coarse-to-fine scan to the coarse-to-fine
    statistic. The search now always uses all rows, so there is nothing left to match:
    the budget keys of ``lord3_scan`` must not change what is found."""
    def run(budget) -> dict:
        rep = discover(_rdd_dataset(), rng=np.random.default_rng(1), budget=budget)
        return [rec.to_dict() for rec in rep.configs]

    assert str(run({**SMALL, "coarse": True, "n_coarse": 100})) == str(run(SMALL))


def test_no_phantom_guidance_log_path_without_backend(tmp_path):
    """Dogfood regression (Fitbit run): a guidance-free ``out=`` run recorded
    ``out/guidance_log.jsonl`` in the report although the file never exists."""
    out = tmp_path / "out"
    rep = discover(_rdd_dataset(), rng=np.random.default_rng(1), budget=SMALL, out=out)
    assert rep.guidance_log_path is None
    assert not (out / "guidance_log.jsonl").exists()


def _did_binary_dataset():
    """Small panel with a BINARY treatment (the dogfood case that failed)."""
    rng = np.random.default_rng(3)
    n = 300
    codes = rng.integers(0, 3, size=(n, 2))
    t = rng.integers(0, 8, size=n).astype(float)
    p = 0.2 + 0.6 * ((codes[:, 0] == 1) & (t >= 4.0))
    df = pd.DataFrame(
        {
            "d0": codes[:, 0].astype(float),
            "d1": codes[:, 1].astype(float),
            "time": t,
            "T": (rng.random(n) < p).astype(float),
            "y": rng.normal(0.0, 1.0, n),
        }
    )
    spec = DatasetSpec(treatment="T", outcome="y", forcing=[],
                       covariates=["d0", "d1"], time="time")
    return Dataset(df, spec)


def test_did_binary_treatment_scans_under_default_budget(tmp_path):
    """Dogfood regression (Fitbit run): the budget defaults
    ``method='single_delta'`` + ``model='auto'`` failed every binary-treatment
    did config out of the box; the runner resolves auto -> normal (the remedy
    the error message itself prescribes)."""
    rep = discover(_did_binary_dataset(), design="did",
                   rng=np.random.default_rng(0),
                   budget={"q": 9, "bins": 3, "restarts": 2, "windows": (4.0,)})
    rec = rep.configs[0]
    assert rec.status == "scanned", rec.error
    assert rec.summary["design"] == "did"


# ---------------------------------------------------------------------------
# spec 6b: plan orders the scan, never truncates it
# ---------------------------------------------------------------------------


def test_plan_candidates_scanned_first_and_exhaustive_deduped():
    rep = discover(_rdd_dataset_with_decoy(), search_plan=_two_candidate_plan(),
                   rng=np.random.default_rng(2), budget=SMALL)
    # priority-0 plan candidate first; the exhaustive (T, x0, x1) config is
    # absorbed by the identical plan candidate on DesignCandidate.key().
    assert [r.candidate.treatment for r in rep.configs] == ["T", "holiday"]
    assert rep.configs[0].source == "plan"
    assert rep.configs[1].source == "plan"
    assert rep.searched["n_total"] == 2
    assert rep.searched["plan_candidates"] == 2
    assert rep.searched["exhaustive_candidates"] == 0
    assert all(r.status == "scanned" for r in rep.configs)
    assert rep.best().candidate.treatment == "T"  # planted jump beats the decoy


def test_issue_31_plan_candidate_with_other_outcome_never_absorbs_bound_estimation():
    """Issue #31: DesignCandidate.key() is outcome-blind (the scan never reads
    the outcome), but execution IS outcome-specific — a plan candidate naming
    the same treatment/forcing design for y2 (or no outcome at all) must not
    swallow the bound dataset's y execution record (spec 6b: a plan orders the
    search, it never truncates it)."""
    df = _rdd_dataset().df.copy()
    df["y2"] = df["y"] + 1.0
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["x0", "x1"],
                                 covariates=["x0", "x1"]))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="T", outcome="y2",
                        forcing=["x0", "x1"], priority=0),
    ])
    rep = discover(ds, search_plan=plan, rng=np.random.default_rng(2), budget=SMALL)
    assert [(r.source, r.candidate.outcome) for r in rep.configs] == [
        ("plan", "y2"), ("exhaustive", "y"),
    ]
    assert rep.searched["exhaustive_candidates"] == 1
    assert all(r.status == "scanned" for r in rep.configs)
    # one blind scan per outcome-specific record, and both outcomes estimated
    effects = [r.summary["effects"] for r in rep.configs]
    assert all(e for e in effects)

    # a plan candidate with NO outcome must not suppress y estimation either
    blank = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="T", forcing=["x0", "x1"], priority=0),
    ])
    rep2 = discover(ds, search_plan=blank, rng=np.random.default_rng(2), budget=SMALL)
    assert [(r.source, r.candidate.outcome) for r in rep2.configs] == [
        ("plan", None), ("exhaustive", "y"),
    ]
    assert all(r.status == "scanned" for r in rep2.configs)

    # identical outcome still absorbs: no duplicate execution record
    same = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="T", outcome="y",
                        forcing=["x1", "x0"], priority=0),
    ])
    rep3 = discover(ds, search_plan=same, rng=np.random.default_rng(2), budget=SMALL)
    assert [r.source for r in rep3.configs] == ["plan"]
    assert rep3.searched["exhaustive_candidates"] == 0


def test_max_configs_skips_are_still_listed():
    rep = discover(_rdd_dataset_with_decoy(), search_plan=_two_candidate_plan(),
                   rng=np.random.default_rng(2), budget={**SMALL, "max_configs": 1})
    assert rep.configs[0].status == "scanned"
    assert rep.configs[1].status == "skipped_budget"  # cut, NOT dropped (spec 6b)
    assert rep.searched["n_skipped_budget"] == 1
    assert rep.searched["n_total"] == 2
    payload = json.loads(rep.to_json())
    skipped = payload["configs"][1]
    assert skipped["status"] == "skipped_budget"
    assert skipped["llr"] is None
    assert skipped["p_value"] is None


# ---------------------------------------------------------------------------
# invalid / failed isolation
# ---------------------------------------------------------------------------


def test_invalid_plan_candidate_recorded_not_dropped():
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="nonexistent_col", outcome="y",
                        forcing=["x0", "x1"], priority=0),
    ])
    rep = discover(_rdd_dataset(), search_plan=plan,
                   rng=np.random.default_rng(3), budget=SMALL)
    inv = rep.configs[0]
    assert inv.status == "invalid"
    assert "nonexistent_col" in inv.error
    assert inv.llr is None and inv.p_value is None
    scanned = [r for r in rep.configs if r.status == "scanned"]
    assert len(scanned) == 1 and scanned[0].candidate.treatment == "T"
    assert rep.searched["n_invalid"] == 1
    assert rep.searched["n_total"] == 2


def _fail_for_treatment(monkeypatch, names, t):
    """Make the named search functions raise when they are asked about treatment ``t``."""
    for name in names:
        real = getattr(discover_mod, name)

        def flaky(vs, treatment, *args, real=real, **kwargs):
            if np.array_equal(treatment, t):
                raise ValueError("synthetic scan failure")
            return real(vs, treatment, *args, **kwargs)

        monkeypatch.setattr(discover_mod, name, flaky)


def test_failed_config_isolated_and_llr_p_null_in_json(monkeypatch):
    ds = _rdd_dataset_with_decoy()
    _fail_for_treatment(monkeypatch, ["search_along", "search_across"], ds.T)
    rep = discover(ds, search_plan=_two_candidate_plan(),
                   rng=np.random.default_rng(4), budget=SMALL)
    first, second = rep.configs
    assert first.status == "failed"
    assert "synthetic scan failure" in first.error
    assert second.status == "scanned"  # a failed config never kills the sweep
    assert rep.searched["n_failed"] == 1
    payload = json.loads(rep.to_json())
    assert payload["configs"][0]["llr"] is None  # NaN policy: None, never 0.0
    assert payload["configs"][0]["p_value"] is None
    assert rep.best() is second


def test_a_failing_step_never_discards_what_other_steps_found(monkeypatch):
    ds = _rdd_dataset()
    _fail_for_treatment(monkeypatch, ["search_across"], ds.T)
    rep = discover(ds, rng=np.random.default_rng(1), budget=SMALL)
    rec = rep.configs[0]
    assert rec.status == "scanned" and "synthetic scan failure" in rec.error
    # both edges of the treated corner, each found along one variable alone
    assert {d.where for d in rep.designs} == {"x0 = 0.5", "x1 = 0.5"}


def test_issue_19_tiny_table_fails_config_not_sweep():
    """Issue #19: on a tiny dataset the default budget k=50 exceeds n and the sweep died
    with an uncaught IndexError. The configuration must fail with a reason that names the
    number of rows and what is needed, and the sweep must complete."""
    rng = np.random.default_rng(0)
    n = 10
    df = pd.DataFrame({
        "x": np.linspace(-1.0, 1.0, n),
        "z": rng.normal(size=n),
        "T": rng.normal(size=n),  # continuous treatment
        "y": rng.normal(size=n),
    })
    for forcing, needed in ((["x"], "need 20"), (["x", "z"], "need 100 with k=50")):
        ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=forcing,
                                     covariates=forcing))
        rep = discover(ds, rng=np.random.default_rng(1))  # default budget: k=50
        assert [r.status for r in rep.configs] == ["failed"]
        assert "10 complete rows" in rep.configs[0].error and needed in rep.configs[0].error
        assert rep.best_index is None
        assert rep.status == "inconclusive"  # nothing was tested, so nothing is ruled out


def test_issue_7_the_search_is_given_treatment_and_running_variables_only():
    """Issue #7: every column that was no outcome of the candidate entered its background
    model and listwise deletion. Now no column can enter that the question does not name."""
    df = _rdd_dataset().df.copy()
    rng = np.random.default_rng(5)
    y2 = rng.normal(0.0, 1.0, len(df))
    y2[df["x0"].to_numpy() > np.median(df["x0"])] = np.nan  # poison half the rows
    df["y2"] = y2
    df["note"] = [f"free text {i}" for i in range(len(df))]
    data = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["x0", "x1"],
                                   covariates=["x0", "x1", "y2", "note"]))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="T", outcome="y2",
                        forcing=["x0", "x1"], priority=0),
        DesignCandidate(design="rdd", treatment="T", outcome="y",
                        forcing=["x0"], priority=1),
    ])
    rep = discover(data, search_plan=plan, rng=np.random.default_rng(2), budget=SMALL)
    # issue #31: the y2 plan candidate does not absorb the bound (y, x0, x1) record
    assert [r.status for r in rep.configs] == ["scanned"] * 3
    assert all(r.n_rows_used == len(df) and r.row_loss == {} for r in rep.configs)
    for rec in rep.configs:
        ds = discover_mod._dataset_for(data, rec.candidate, {"y", "y2"})
        assert ds.y is None and ds.spec.covariates == rec.candidate.forcing


@pytest.mark.parametrize("extra", [
    lambda rng: {"Unnamed: 0": np.arange(600)},  # the row number that pandas saves
    lambda rng: {"person": [f"p{i:04d}" for i in rng.permutation(600)]},
    lambda rng: {"age": np.where(np.arange(600) < 60, np.nan, rng.integers(18, 65, 600))},
])
def test_the_group_of_a_plan_is_none_of_single_rows_or_of_a_column_with_gaps(extra):
    """The row number was named as the treated group ("Unnamed: 0: 74.875"), a name per person
    ended in "sigma2 must be finite and > 0", and gaps in an age cost their rows."""
    rng = np.random.default_rng(3)
    region, year = np.sort(rng.integers(0, 12, 600)), rng.integers(2000, 2012, 600)
    df = pd.DataFrame({
        "region": [f"r{i:02d}" for i in region], "year": year, "wage": rng.normal(size=600),
        "training": rng.random(600) < 0.2 + 0.6 * ((region < 3) & (year >= 2006))} | extra(rng))
    data = Dataset(df, DatasetSpec(treatment="training", outcome="wage", forcing=[],
                                   covariates=["region"]))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="did", treatment="training", outcome="wage", time="year")])
    rep = discover(data, design="did", search_plan=plan, rng=rng, budget={"q": 9})
    assert (rep.configs[0].status, rep.configs[0].n_rows_used) == ("scanned", 600)
    assert rep.best().summary["subset_values"] == {"region": ["r00", "r01", "r02"]}
    assert rep.best().summary["t0"] == 2006


def test_issue_30_foreign_outcome_missingness_never_truncates_scan_rows():
    """Issue #30: a foreign outcome in the bound spec's covariates listwise-
    deleted rows at Dataset CONSTRUCTION, before the issue-#7 leak guard could
    strip it; both rebuild paths inherited the truncated ``data.df``, so the
    primary outcome's scan sample, LLR, and row bookkeeping silently changed."""
    df = _rdd_dataset().df.copy()
    df["y2"] = df["y"] + 0.1
    df.loc[df.index % 2 == 0, "y2"] = np.nan  # poison half the rows

    plan = SearchPlan(candidates=[
        # bound + leak path: candidate equals the bound spec's roles
        DesignCandidate(design="rdd", treatment="T", outcome="y",
                        forcing=["x0", "x1"], priority=0),
        # unbound rebuild path: different forcing forces a full rebuild
        DesignCandidate(design="rdd", treatment="T", outcome="y",
                        forcing=["x0"], priority=1),
        # declares y2 as an outcome so it is foreign to the two above
        DesignCandidate(design="rdd", treatment="T", outcome="y2",
                        forcing=["x0", "x1"], priority=2),
    ])

    def run(covariates):
        ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["x0", "x1"],
                                     covariates=covariates))
        return discover(ds, search_plan=plan, rng=np.random.default_rng(123),
                        budget=SMALL).configs

    poisoned = run(["x0", "x1", "y2"])
    clean = run(["x0", "x1"])
    for rec_poisoned, rec_clean in zip(poisoned[:2], clean[:2]):
        assert rec_poisoned.status == rec_clean.status == "scanned"
        # y2's missingness must not shrink the scan sample or defeat the
        # issue-#1 row bookkeeping: input rows are the RAW frame's rows.
        assert rec_poisoned.n_rows_input == rec_clean.n_rows_input == len(df)
        assert rec_poisoned.n_rows_used == rec_clean.n_rows_used == len(df)
        assert rec_poisoned.row_loss == rec_clean.row_loss == {}
        assert rec_poisoned.llr == rec_clean.llr


# ---------------------------------------------------------------------------
# did path
# ---------------------------------------------------------------------------


def test_did_path_summary_and_effects():
    ds, _ = make_did_synthetic(n=300, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    rep = discover(ds, design="did", rng=np.random.default_rng(0),
                   budget={"q": 9, "bins": 3, "restarts": 2, "windows": (4.0,)})
    assert rep.searched["n_total"] == 1
    rec = rep.configs[0]
    assert rec.status == "scanned"
    assert rec.llr is not None and rec.llr > 0.0
    assert rec.p_value is not None and 0.0 < rec.p_value <= 1.0
    s = rec.summary
    assert s["design"] == "did"
    assert isinstance(s["subset_values"], dict) and s["subset_values"]
    assert set(s["effects"]) == {"dd", "synthetic", "gess"}
    for block in s["effects"].values():
        assert {"tau", "se", "p", "pre_mse", "dose"} <= set(block)
    assert s["searched_windows"] == [4.0]
    assert s["restarts"] == 2
    assert s["null_kind"] == "shifted"
    json.loads(rep.to_json())  # serializable (NaN -> null, never 0)


# ---------------------------------------------------------------------------
# issue #36: per-discovery localization table in every scanned config summary
# ---------------------------------------------------------------------------


def test_issue_36_rdd_summary_records_per_discovery_table():
    """Issue #36: plan-mode discover kept only the best discovery per config
    (a single center_z), so localization work — top-N centers, the rank of a
    neighborhood near a hypothesized event — forced a Python-API re-run. The
    summary must carry a top-M per-discovery table mirroring the single-scan
    CLI's ``discoveries`` block."""
    rep = discover(_rdd_dataset(), rng=np.random.default_rng(1), budget=SMALL)
    rec = rep.configs[0]
    assert rec.status == "scanned"
    assert rep.searched["budget"]["report_top_m"] == 20  # default matches res.top(20)
    table = rec.summary["top_discoveries"]
    # one row per edge of the treated corner, not one per neighbourhood
    assert len(table) == rec.n_discoveries == 2
    for row in table:
        assert {"center_z", "llr", "normal", "forcing_influence"} <= set(row)
        assert set(row["forcing_influence"]) == {"x0", "x1"}
        assert row["p_corrected"] <= 0.05
    # row 0 IS the summary's top discovery
    assert table[0]["center_z"] == rec.summary["center_z"]
    assert table[0]["normal"] == rec.summary["normal"]
    assert table[0]["llr"] == rec.summary["llr"]
    json.loads(rep.to_json())  # serializable (NaN -> null, never 0)


def test_issue_36_report_top_m_budget_key_configures_table_length():
    ds, _ = make_synthetic(n=1000, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
    rep = discover(ds, rng=np.random.default_rng(1), budget={**SMALL, "report_top_m": 1})
    rec = rep.configs[0]
    assert rec.n_discoveries == 2  # the two edges of the treated corner, x0 = 0.5 and x1 = 0.5
    assert sorted(d.running for d in rep.designs) == [["x0"], ["x1"]]
    assert all(abs(d.cutoff - 0.5) < 0.02 for d in rep.designs)
    assert len(rec.summary["top_discoveries"]) == 1
    assert rep.searched["budget"]["report_top_m"] == 1


def test_issue_36_did_summary_records_per_discovery_table():
    ds, _ = make_did_synthetic(n=300, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    rep = discover(ds, design="did", rng=np.random.default_rng(0),
                   budget={"q": 9, "bins": 3, "restarts": 2, "windows": (4.0,)})
    rec = rep.configs[0]
    assert rec.status == "scanned"
    table = rec.summary["top_discoveries"]
    assert len(table) == min(rec.n_discoveries, 20)
    for row in table:
        assert set(row) == {"subset_values", "t0", "window", "llr"}
    llrs = [row["llr"] for row in table]
    assert llrs == sorted(llrs, reverse=True)
    assert table[0]["subset_values"] == rec.summary["subset_values"]
    assert table[0]["t0"] == rec.summary["t0"]
    assert table[0]["llr"] == rec.summary["llr"]
    json.loads(rep.to_json())


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


def test_identical_seed_bitwise_identical_json():
    def run() -> str:
        ds, _ = make_synthetic(n=300, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
        return discover(ds, rng=np.random.default_rng(7), budget=SMALL).to_json()

    assert run() == run()


# ---------------------------------------------------------------------------
# spec 6c: advisory in-scan guidance hooks — statistics NEVER gated or altered
# ---------------------------------------------------------------------------

INTERP = {"summary": "canned interpretation", "confounded_risk": "low"}
AUDIT_VETO = {"veto": True, "caveats": ["threshold looks confounded"]}
GESS_REVIEW = {"face_valid": False, "veto": True,
               "reason": "expanded into implausible profile"}
DID_BUDGET = {"q": 9, "bins": 3, "restarts": 2, "windows": (4.0,)}
_ADVISORY_KEYS = {"advisory", "advisory_veto", "vetoed_by_guidance"}


def _did_dataset():
    ds, _ = make_did_synthetic(n=300, d=2, V=3, zeta=8.0, rng=np.random.default_rng(1))
    return ds


def _strip_advisory(obj):
    """Remove every advisory-only key so guided vs unguided JSON can be compared."""
    if isinstance(obj, dict):
        return {k: _strip_advisory(v) for k, v in obj.items() if k not in _ADVISORY_KEYS}
    if isinstance(obj, list):
        return [_strip_advisory(v) for v in obj]
    return obj


class _VetoEverything:
    """Vetoes every hook — used to prove hooks never gate statistics."""

    name = "veto-everything"

    def complete(self, request):
        return GuidanceResponse(
            content={"veto": True, "face_valid": False, "reason": "always veto"},
            backend=self.name,
        )


class _SilentBackend:
    """Raises on every hook — used to prove hook failures never kill a config."""

    name = "silent"

    def complete(self, request):
        raise TimeoutError("agent silent")


@pytest.fixture(scope="module")
def rdd_hook_run(tmp_path_factory):
    mock = MockBackend([INTERP, AUDIT_VETO])
    out = tmp_path_factory.mktemp("rdd_hooks")
    rep = discover(_rdd_dataset(), guidance=mock, rng=np.random.default_rng(1),
                   budget=SMALL, out=out)
    return rep, mock, out


@pytest.fixture(scope="module")
def did_hook_run():
    mock = MockBackend([INTERP, {"veto": False}, GESS_REVIEW])
    rep = discover(_did_dataset(), design="did", guidance=mock,
                   rng=np.random.default_rng(0), budget=DID_BUDGET)
    base = discover(_did_dataset(), design="did",
                    rng=np.random.default_rng(0), budget=DID_BUDGET)
    return rep, base, mock


def test_mock_hooks_recorded_veto_is_flag_only(rdd_hook_run):
    rep, mock, _ = rdd_hook_run
    rec = rep.configs[0]
    assert rec.status == "scanned"
    assert rec.advisory["interpret_discovery"] == INTERP
    assert rec.advisory["audit_assumptions"] == AUDIT_VETO
    assert rec.advisory["vetoed"] is True
    assert rec.summary["advisory_veto"] is True
    # veto NEVER gates: effects still computed with finite tau
    assert np.isfinite(rec.summary["effects"]["2sls"]["tau"])
    # hook ORDER is a docstring contract for MockBackend users
    assert [r.task for r in mock.requests] == ["interpret_discovery", "audit_assumptions"]
    interp = mock.requests[0].payload
    assert set(interp) == {"candidate", "summary", "context"}
    assert "effects" not in interp["summary"]  # summary WITHOUT the effects key
    # issue #36: the per-discovery table is appended AFTER the hooks fire, so
    # guidance payloads stay byte-stable across the feature
    assert "top_discoveries" not in interp["summary"]
    assert interp["context"] is None
    assert interp["candidate"]["design"] == "rdd"
    audit = mock.requests[1].payload
    assert set(audit) == {"candidate", "validation"}
    assert {"p_value", "placebo_passed", "placebo_holm", "density_p", "density_se"} <= set(
        audit["validation"]
    )


def test_never_gates_veto_everywhere_vs_none_identical_statistics():
    def run(guidance) -> dict:
        ds, _ = make_synthetic(n=300, zeta=6.0, kind="binary", rng=np.random.default_rng(0))
        return json.loads(
            discover(ds, guidance=guidance, rng=np.random.default_rng(7), budget=SMALL).to_json()
        )

    plain, vetoed = run(None), run(_VetoEverything())
    assert vetoed["configs"][0]["advisory"]["vetoed"] is True  # veto really fired
    assert _strip_advisory(plain) == _strip_advisory(vetoed)  # hooks consume no rng


def test_did_gess_review_veto_flag_only(did_hook_run):
    rep, base, mock = did_hook_run
    rec = rep.configs[0]
    assert rec.status == "scanned"
    gess = rec.summary["effects"]["gess"]
    assert gess["vetoed_by_guidance"] is True
    assert gess["tau"] == base.configs[0].summary["effects"]["gess"]["tau"]  # unchanged
    assert rec.advisory["control_review"] == GESS_REVIEW
    assert [r.task for r in mock.requests] == [
        "interpret_discovery", "audit_assumptions", "review_control_group"]
    assert set(mock.requests[2].payload) == {
        "profile", "expansions", "mse_trace", "subset_values", "n_control", "n_tau"}
    # audit responded veto=False: no flags set
    assert "vetoed" not in rec.advisory
    assert "advisory_veto" not in rec.summary
    # full did-path mutation check: identical JSON once advisory keys are stripped
    assert _strip_advisory(json.loads(base.to_json())) == _strip_advisory(
        json.loads(rep.to_json()))


def test_hook_error_isolated_config_still_scanned():
    rep = discover(_rdd_dataset(), guidance=_SilentBackend(),
                   rng=np.random.default_rng(1), budget=SMALL)
    rec = rep.configs[0]
    assert rec.status == "scanned"
    assert "agent silent" in rec.advisory["interpret_discovery"]["error"]
    assert "agent silent" in rec.advisory["audit_assumptions"]["error"]
    assert rec.llr is not None and rec.p_value is not None  # statistics untouched
    assert np.isfinite(rec.summary["effects"]["2sls"]["tau"])
    assert "advisory_veto" not in rec.summary  # errored hook can never veto


def _assert_no_outcome_key(obj, outcome: str) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert not (k in ("y", outcome) and isinstance(v, list)), f"outcome list under {k!r}"
            _assert_no_outcome_key(v, outcome)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_outcome_key(v, outcome)


def test_hook_payloads_carry_no_raw_outcome_values(rdd_hook_run, did_hook_run):
    for mock, ds in ((rdd_hook_run[1], _rdd_dataset()), (did_hook_run[2], _did_dataset())):
        y_reprs = [repr(float(v)) for v in ds.df[ds.spec.outcome].iloc[:5]]
        assert mock.requests
        for req in mock.requests:
            text = json.dumps(req.payload)  # also proves the payload is JSON-clean
            for y_repr in y_reprs:
                assert y_repr not in text
            _assert_no_outcome_key(req.payload, ds.spec.outcome)


def test_guidance_log_one_line_per_hook(rdd_hook_run):
    rep, mock, out = rdd_hook_run
    assert rep.guidance_log_path == str(out / "guidance_log.jsonl")
    lines = [json.loads(line)
             for line in (out / "guidance_log.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) == len(mock.requests) == 2
    assert [e["task"] for e in lines] == ["interpret_discovery", "audit_assumptions"]
    assert all(e["backend"] == "mock" for e in lines)


# ---------------------------------------------------------------------------
# issue #1: listwise deletion is recorded, never silent
# ---------------------------------------------------------------------------


def test_issue_1_failed_config_record_carries_row_counts():
    """Issue #1: a configuration without enough complete rows must say what missing values
    did to its rows. Only the columns it uses can cost rows: ``bad`` costs the configuration
    along x0 nothing."""
    df = _rdd_dataset().df.copy()
    df["bad"] = np.where(df["T"].to_numpy() == 1.0, np.nan, df["x0"])
    n, n_lost = len(df), int((df["T"] == 1.0).sum())
    data = Dataset(df, DatasetSpec(treatment="T", outcome="y",
                                   forcing=["x0", "x1"], covariates=["x0", "x1"]))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="rdd", treatment="T", outcome="y", forcing=["bad"], priority=0),
        DesignCandidate(design="rdd", treatment="T", outcome="y", forcing=["x0"], priority=1),
    ])
    rep = discover(data, search_plan=plan, rng=np.random.default_rng(0), budget=SMALL)
    failed, along_x0, bound = rep.configs
    assert failed.status == "failed"
    assert failed.n_rows_input == n
    assert failed.n_rows_used == n - n_lost
    assert failed.row_loss == {"bad": n_lost}
    assert "the same in every complete row" in failed.error
    d = failed.to_dict()
    assert d["n_rows_input"] == n and d["n_rows_used"] == n - n_lost
    assert d["row_loss"] == {"bad": n_lost}
    for rec in (along_x0, bound):
        assert rec.status == "scanned"
        assert rec.n_rows_input == rec.n_rows_used == n
        assert rec.row_loss == {}


def test_issue_1_row_loss_reports_top3_columns():
    """Issue #1: the record keeps the TOP row-loss columns (3, descending) so
    a wide dataset cannot flood the report."""
    df = _rdd_dataset().df.copy()
    n = len(df)
    names = ["c1", "c2", "c3", "c4"]
    for name, lost in zip(names, (4, 3, 2, 1), strict=True):
        col = df["x0"].to_numpy(dtype=float) + np.random.default_rng(lost).normal(size=n)
        col[:lost] = np.nan  # overlapping rows: 4 rows dropped in total
        df[name] = col
    data = Dataset(df, DatasetSpec(
        treatment="T", outcome="y", forcing=names, covariates=names))
    rep = discover(data, rng=np.random.default_rng(0), budget=SMALL, design="rdd")
    rec = rep.configs[0]
    assert rec.status == "scanned"
    assert rec.n_rows_input == n and rec.n_rows_used == n - 4
    assert rec.row_loss == {"c1": 4, "c2": 3, "c3": 2}


# ---------------------------------------------------------------------------
# exhaustive role enumeration (profile-driven): every binary treatment x every
# single non-time forcing column is scanned, and every candidate outcome is
# estimated at each discovered boundary. The plan ORDERS; it never truncates.
# ---------------------------------------------------------------------------


def test_profile_enumerates_every_treatment_by_forcing_pair_and_every_outcome():
    from natex.intake.profiler import profile

    ds = _rdd_dataset_with_decoy()  # T + decoy 'holiday'; forcing x0, x1; outcome y
    prof = profile(ds.df)
    rep = discover(ds, rng=np.random.default_rng(2), budget=SMALL, profile=prof,
                   outcome_candidates=["x0", "x1", "y"])
    keys = {(r.candidate.treatment, tuple(r.candidate.forcing)) for r in rep.configs}
    assert ("T", ("x0", "x1")) in keys  # the bound spec, scanned first
    for t in ("T", "holiday"):
        for z in ("x0", "x1"):
            assert (t, (z,)) in keys, (t, z)
    assert ("holiday", ("x0", "x1")) in keys
    # the bound outcome is never recycled as a forcing column (issue #7 lineage)
    assert all("y" not in r.candidate.forcing for r in rep.configs)
    assert rep.searched["exhaustive_candidates"] == 6
    assert rep.searched["role_space"]["treatments"] == ["T", "holiday"]
    assert rep.searched["role_space"]["forcing"] == ["x0", "x1"]
    assert all(r.status == "scanned" for r in rep.configs)
    assert rep.best().candidate.treatment == "T"  # planted jump still wins on LLR

    # per-outcome effects at the discovered boundary: every candidate outcome that is
    # neither treatment nor running variable there
    single = next(r for r in rep.configs if r.candidate.forcing == ["x1"]
                  and r.candidate.treatment == "T")
    by_outcome = single.summary["effects_by_outcome"]
    assert set(by_outcome) == {"x0", "y"}
    for block in by_outcome.values():
        assert set(block) == {"jump", "2sls", "wald"}
        assert "tau" in block["2sls"] and "weak_instrument" in block["2sls"]
        # the plain ratio of means is a diagnostic: without an error it cannot be pooled
        assert np.isfinite(block["wald"]["tau"]) and np.isnan(block["wald"]["se"])
    # and none where no treatment switches
    decoy = next(r for r in rep.configs if r.candidate.treatment == "holiday")
    assert decoy.n_discoveries == 0 and decoy.summary["effects_by_outcome"] == {}


def test_profile_enumeration_excludes_mechanical_time_steps_and_time_like_forcing():
    from natex.intake.profiler import profile

    rng = np.random.default_rng(5)
    year = np.repeat(np.arange(2000, 2060), 4).astype(float)
    n = year.size
    df = pd.DataFrame({
        "year": year,
        "post": (year >= 2030.0).astype(int),  # global deterministic step in time
        "T": rng.integers(0, 2, n),
        "x": rng.normal(size=n),
        "y": rng.normal(size=n),
    })
    ds = Dataset(df, DatasetSpec(treatment="T", outcome="y", forcing=["x"], covariates=["x"]))
    rep = discover(ds, design="rdd", rng=np.random.default_rng(1), budget=SMALL,
                   profile=profile(df))
    assert "post" not in {r.candidate.treatment for r in rep.configs}
    assert all("year" not in r.candidate.forcing for r in rep.configs)
    excluded = rep.searched["excluded"]
    assert any(e["column"] == "post" and "deterministic step" in e["reason"] for e in excluded)
    assert any(e["column"] == "year" and "time" in e["reason"] for e in excluded)


def test_discover_without_profile_is_unchanged():
    rep = discover(_rdd_dataset(), rng=np.random.default_rng(0), budget=SMALL)
    assert rep.searched["n_total"] == 1
    assert rep.searched["excluded"] == []
    assert rep.searched["role_space"] is None


def test_known_outcomes_empty_keeps_a_guessed_outcome_in_the_forcing_space():
    """A heuristic outcome guess is not a known outcome: with
    ``known_outcomes=set()`` it is scanned as a running variable (outcome
    None in that config) and estimated as an outcome wherever it is not a
    role — so a wrong guess can never hide the planted boundary."""
    from natex.intake.profiler import profile

    ds = _rdd_dataset_with_decoy()
    rep = discover(ds, design="rdd", rng=np.random.default_rng(2), budget=SMALL,
                   profile=profile(ds.df), outcome_candidates=["x0", "x1", "y"],
                   known_outcomes=set())
    y_as_forcing = [r for r in rep.configs if r.candidate.forcing == ["y"]]
    assert {r.candidate.treatment for r in y_as_forcing} == {"T", "holiday"}
    assert all(r.candidate.outcome is None for r in y_as_forcing)
    assert all("y" not in r.summary["effects_by_outcome"] for r in y_as_forcing)
    assert not any(e["column"] == "y" for e in rep.searched["excluded"])
    assert rep.best().candidate.treatment == "T"


def test_best_ranks_calibrated_p_before_raw_llr():
    """Raw LLRs are not comparable across forcing dimensions; the calibrated
    p ranks first and LLR only breaks ties."""
    from natex.discover import ConfigRecord, DiscoverReport

    def rec(treatment, llr, p):
        c = DesignCandidate(design="rdd", treatment=treatment, forcing=["x0"])
        return ConfigRecord(candidate=c, source="plan", status="scanned", llr=llr, p_value=p)

    records = [rec("decoy", 40.0, 0.4), rec("T", 12.0, 0.1), rec("tie", 9.0, 0.1)]
    rep = DiscoverReport(configs=records, searched={}, best_index=None,
                         guidance_log_path=None)
    # the same ranking discover() applies
    rep.best_index = min(range(3), key=lambda i: (records[i].p_value, -records[i].llr))
    assert rep.best().candidate.treatment == "T"


# ---------------------------------------------------------------------------
# did: the textbook case under the default budget
# ---------------------------------------------------------------------------


def _states(effect: float = 4.0) -> pd.DataFrame:
    """26 states, 16 years; six pass a law in year 10. ``survey`` is measured late."""
    rng = np.random.default_rng(3)
    s, y = np.repeat(np.arange(26), 16), np.tile(np.arange(16), 26)
    law = ((s < 6) & (y >= 10)).astype(int)
    wage = rng.normal(0, 3, 26)[s] + 0.2 * y + rng.normal(0, 0.8, s.size) + effect * law
    survey = np.where(y >= 6, rng.normal(size=s.size), np.nan)
    return pd.DataFrame({"state": [f"s{i:02d}" for i in s], "year": y, "law": law,
                         "wage": wage, "survey": survey})


def test_did_names_the_adopters_and_their_effect_under_the_default_budget():
    # The linear background of degree 1 used to name the 20 states without the law, and
    # effects had no p-value because no untreated state was left to draw from.
    df = _states()
    ds = Dataset(df, DatasetSpec(treatment="law", outcome="wage", forcing=[],
                                 covariates=["survey"], time="year", unit="state"))
    rec = discover(ds, design="did", rng=np.random.default_rng(0)).best()
    assert rec.summary["subset_values"] == {"state": [f"s{i:02d}" for i in range(6)]}
    assert rec.summary["t0"] == 10.0 and rec.summary["null_kind"] == "order"
    assert all(rec.summary[f"{check}_passed"] for check in ("composition", "anticipation", "side"))
    for control in ("dd", "synthetic"):
        effect = rec.summary["effects"][control]
        assert effect["tau"] == pytest.approx(4.0, abs=0.7) and effect["p"] <= 0.01
    # years without the unrelated survey count too
    assert rec.n_rows_used == len(df)
    assert rec.summary["search_complete"] is True
    assert rec.summary["search_notes"] == [
        "not used to describe the group, because the values change within a unit: survey"]


def test_did_says_which_columns_could_not_describe_the_group():
    # a configuration that is not the bound one goes through every column of the table
    df = _states().assign(coast=lambda d: d["state"].isin(["s01", "s02"]) * 1)
    ds = Dataset(df, DatasetSpec(treatment="wage", outcome=None, forcing=[], covariates=[]))
    plan = SearchPlan(candidates=[DesignCandidate(design="did", treatment="law", outcome="wage",
                                                  time="year", unit="state")])
    rec = next(r for r in discover(ds, design="did", rng=np.random.default_rng(0), search_plan=plan,
                                   budget={"q": 4}).configs if r.candidate.treatment == "law")
    assert rec.summary["search_notes"] == [
        "not used to describe the group, because the values change within a unit: survey"]


def test_did_says_which_columns_tell_the_treatment_once_more():
    df = _states().assign(label=lambda d: np.where(d["law"] == 1, "law", "no law"))
    ds = Dataset(df, DatasetSpec(treatment="law", outcome=None, forcing=[],
                                 covariates=["survey", "label"], time="year", unit="state"))
    rec = discover(ds, design="did", rng=np.random.default_rng(0), budget={"q": 4}).best()
    said = "not used to describe the group, because "
    assert set(rec.summary["search_notes"]) == {said + "the values change within a unit: survey",
                                                said + "it is law in other words: label"}


def test_did_says_when_it_could_not_try_every_group():
    df, rng = _states(), np.random.default_rng(0)
    for column in ("river", "party", "coast"):  # with 13 values each
        df[column] = [f"{column}{v:02d}" for v in np.repeat(rng.permutation(26) % 13, 16)]
    for columns in ([], ["river", "party", "coast"]):
        ds = Dataset(df, DatasetSpec(treatment="wage", outcome=None, forcing=[],
                                     covariates=columns, time="year", unit="state"))
        found = discover(ds, design="did", rng=rng, budget={"q": 4}).best().summary
        assert found["search_complete"] is (columns == [])
        assert [n[:19] for n in found["search_notes"]] == ["search not complete"] * bool(columns)


def test_every_searched_policy_counts_in_the_correction():
    """Four columns are four chances to find something, whichever of them comes out best."""
    df, rng = _states(), np.random.default_rng(0)
    for name in ("coupon", "course", "loan"):  # taken up at random
        df[name] = rng.integers(0, 2, len(df))
    ds = Dataset(df, DatasetSpec(treatment="law", outcome="wage", forcing=[], covariates=[],
                                 time="year", unit="state"))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="did", treatment=t, outcome="wage", forcing=[], unit="state",
                        time="year",
                        priority=i) for i, t in enumerate(("coupon", "course", "loan"))])
    rep = discover(ds, design="did", search_plan=plan, rng=np.random.default_rng(1),
                   budget={"q": 19, "restarts": 2, "windows": (4.0,)})
    p, corrected = (np.array([getattr(r, k) for r in rep.configs])
                    for k in ("p_value", "p_corrected"))
    assert len(p) == 4 and rep.best().candidate.treatment == "law"
    np.testing.assert_allclose(corrected, benjamini_hochberg(p))
    assert corrected.min() > p.min()


def test_a_policy_that_cannot_be_tested_still_counts_in_the_correction(monkeypatch):
    test, seen = discover_mod.panel_randomization_test, []

    def second_is_not_tested(*args, **kwargs):
        seen.append(replace(test(*args, **kwargs), p_value=0.01 * (len(seen) + 1)))
        return seen[-1] if len(seen) != 2 else replace(seen[-1], p_value=np.nan, note="why")

    monkeypatch.setattr(discover_mod, "panel_randomization_test", second_is_not_tested)
    df = _states().assign(**{name: np.random.default_rng(i).normal(size=len(_states()))
                             for i, name in enumerate(("coupon", "loan"))})
    ds = Dataset(df, DatasetSpec(treatment="law", outcome="wage", forcing=[], covariates=[],
                                 time="year", unit="state"))
    plan = SearchPlan(candidates=[
        DesignCandidate(design="did", treatment=t, outcome="wage", forcing=[], unit="state",
                        time="year", priority=i) for i, t in enumerate(("coupon", "loan"))])
    records = discover(ds, design="did", search_plan=plan, rng=np.random.default_rng(1),
                       budget={"q": 1, "windows": (4.0,)}).configs
    assert [r.p_value for r in records] == pytest.approx([0.01, np.nan, 0.03], nan_ok=True)
    assert [r.p_corrected for r in records] == pytest.approx([0.03, np.nan, 0.045], nan_ok=True)
    assert "not_tested" in records[1].summary


def test_a_table_without_units_is_asked_whether_the_mix_of_the_group_jumps():
    """The share of women rises in the group at the date, so its people are not the same."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"year": rng.integers(2000, 2010, 3000), "sex": rng.choice(["m", "f"], 3000),
                       "region": rng.choice(["north", "east", "south", "west"], 3000),
                       "age": rng.choice(list("123"), 3000)})
    after = (df["region"] == "north") & (df["year"] >= 2005)
    df.loc[after & (rng.random(3000) < 0.5), "sex"] = "f"
    df["help"], df["wage"] = 3.0 * after + rng.normal(size=3000), rng.normal(size=3000)
    ds = Dataset(df, DatasetSpec(treatment="help", outcome="wage", forcing=[], time="year",
                                 covariates=["region", "age", "sex"]))
    found = discover(ds, design="did", rng=np.random.default_rng(0),
                     budget={"q": 19}).best().summary
    assert found["subset_values"] == {"region": ["north"]} and found["placebo_passed"] is False
    assert "rows with sex = f jumps" in found["check_notes"]["placebo"]


def test_the_report_has_no_nan_for_a_place_that_repeats_another():
    """It is not corrected, because it is not counted as a second place."""
    rng = np.random.default_rng(0)
    born = np.floor(rng.uniform(1930, 1980, 800))
    pension = (born < 1955).astype(int)
    df = pd.DataFrame({"born": born, "month": 12 * born + rng.integers(0, 12, 800),
                       "pension": pension, "health": 2 * pension + rng.normal(size=800)})
    spec = DatasetSpec(treatment="pension", outcome="health", forcing=["born", "month"],
                       covariates=[])
    said = discover(Dataset(df, spec), design="rdd", rng=rng).to_markdown()
    assert "once more" in said and "| health |" in said and "nan" not in said
