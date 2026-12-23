"""ResultsBundle: results.json with version/seed/coverage metadata (spec 7, 6b)."""

import json

import numpy as np
import pytest

import natex
from natex.report.bundle import ResultsBundle, ivw_pooled
from report_helpers import (
    make_did_bundle,
    make_mismatch_bundle,
    make_rdd_bundle,
    make_scan_payload_bundle,
)

# ---------------------------------------------------------------------------
# session-scoped seeded runs shared across assertions (discover is the slow bit)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rdd(tmp_path_factory):
    return make_rdd_bundle(tmp_path_factory.mktemp("rdd_bundle"))


@pytest.fixture(scope="module")
def did(tmp_path_factory):
    return make_did_bundle(tmp_path_factory.mktemp("did_bundle"))


# ---------------------------------------------------------------------------
# 1. save() writes results.json + figures/ + paper/
# ---------------------------------------------------------------------------


def test_save_writes_layout(rdd):
    bundle, _, _ = rdd
    assert bundle.results_path.exists()
    assert bundle.figures_dir.is_dir()
    assert bundle.paper_dir.is_dir()
    assert bundle.results_path == bundle.out_dir / "results.json"


def test_did_bundle_layout(did):
    bundle, _, _ = did
    assert bundle.results_path.exists()
    assert bundle.figures_dir.is_dir()
    assert bundle.paper_dir.is_dir()


# ---------------------------------------------------------------------------
# 2. metadata: version, seed, coverage verbatim, finite best effects
# ---------------------------------------------------------------------------


def test_metadata_and_coverage(rdd):
    bundle, report, _ = rdd
    r = bundle.results
    assert r["natex_bundle"] == 1
    assert r["natex_version"] == natex.__version__
    assert r["seed"] == 0
    assert r["searched"] == json.loads(report.to_json())["searched"]
    best = r["configs"][r["best_index"]]
    tau = best["summary"]["effects"]["2sls"]["tau"]
    assert isinstance(tau, float) and np.isfinite(tau)


def test_data_block_from_dataset(rdd):
    bundle, _, ds = rdd
    d = bundle.results["data"]
    assert d["n_rows"] == len(ds.df)
    assert d["treatment"] == "T"
    assert d["outcome"] == "y"
    assert d["forcing"] == ["x0", "x1"]
    assert d["time"] is None


def test_issue_1_data_block_reports_input_rows_and_row_loss(rdd):
    """Issue #1: results.json carried only the post-deletion row count; input
    rows vs rows used (and the top per-column losses) must be surfaced."""
    bundle, _, ds = rdd
    d = bundle.results["data"]
    assert d["n_rows_input"] == ds.n_rows_input
    assert d["n_rows"] == ds.n_rows_used
    assert d["row_loss"] == {}  # clean synthetic: nothing was dropped


def test_did_metadata(did):
    bundle, report, ds = did
    r = bundle.results
    assert r["searched"] == json.loads(report.to_json())["searched"]
    assert r["data"]["time"] == "t"
    assert r["data"]["treatment"] == "theta"
    best = r["configs"][r["best_index"]]
    assert set(best["summary"]["effects"]) == {"dd", "synthetic", "gess"}


# ---------------------------------------------------------------------------
# 3. round-trip: load(dir).results == saved.results (JSON-native)
# ---------------------------------------------------------------------------


def test_round_trip_exact(rdd):
    bundle, _, _ = rdd
    loaded = ResultsBundle.load(bundle.out_dir)
    assert loaded.results == bundle.results
    assert loaded.out_dir == bundle.out_dir


# ---------------------------------------------------------------------------
# 4. NaN -> null, never "NaN" in the file, never 0.0
# ---------------------------------------------------------------------------


def test_nan_becomes_null(tmp_path):
    bundle, _, _ = make_rdd_bundle(tmp_path)
    best = bundle.results["configs"][bundle.results["best_index"]]
    best["summary"]["density_p"] = float("nan")
    bundle.save()
    text = bundle.results_path.read_text(encoding="utf-8")
    assert "NaN" not in text
    reloaded = ResultsBundle.load(tmp_path)
    rebest = reloaded.results["configs"][reloaded.results["best_index"]]
    assert rebest["summary"]["density_p"] is None


# ---------------------------------------------------------------------------
# 5. load() adaptation: single-scan payload, discover_report.json, empty dir
# ---------------------------------------------------------------------------


def test_load_adapts_single_scan_payload(tmp_path):
    payload = {
        "params": {"k": 25, "q": 9, "seed": 7},
        "scan": {"model": "normal", "p_value": 0.1, "observed_max_llr": 3.0},
        "discoveries": [],
        "validation": {"placebo_passed": True},
        "effects": {},
    }
    (tmp_path / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    bundle = ResultsBundle.load(tmp_path)
    assert bundle.results["natex_bundle"] == 1
    assert bundle.results["scan"] == payload
    assert bundle.results["seed"] == 7
    assert bundle.results["natex_version"] is None


def test_scan_payload_builds_one_config_view(tmp_path):
    """F-D1: a plain single-scan results.json (rdd path) adapts into ONE
    scanned config with best_index 0, so paper/brief render the run instead
    of an empty document."""
    bundle, payload = make_scan_payload_bundle(tmp_path)
    r = bundle.results
    assert r["scan"] == payload  # raw payload still carried verbatim
    assert r["best_index"] == 0
    (cfg,) = r["configs"]
    assert cfg["status"] == "scanned"
    assert cfg["candidate"]["design"] == "rdd"
    assert cfg["candidate"]["forcing"] == ["x0", "x1"]  # from forcing_influence
    assert cfg["llr"] == payload["scan"]["observed_max_llr"]
    assert cfg["p_value"] == payload["scan"]["p_value"]
    assert cfg["n_discoveries"] == len(payload["discoveries"])
    s = cfg["summary"]
    assert s["center_z"] == payload["discoveries"][0]["center_z"]
    assert s["placebo_passed"] is True
    assert s["placebo_holm"] == {"x2": 0.7}
    assert s["density_p"] == 0.559
    assert s["effects"]["2sls"]["tau"] == 2.047


def test_did_scan_payload_one_config_view(tmp_path):
    """F-D1, did shape: the plain `natex discover --design did` payload."""
    bundle, payload = make_scan_payload_bundle(tmp_path, design="did")
    r = bundle.results
    assert r["best_index"] == 0
    (cfg,) = r["configs"]
    assert cfg["status"] == "scanned"
    assert cfg["candidate"]["design"] == "did"
    assert cfg["candidate"]["time"] == "t"
    assert cfg["candidate"]["unit"] == "state"
    assert cfg["llr"] == payload["did"]["scan"]["observed_max_llr"]
    assert cfg["p_value"] == payload["did"]["scan"]["p_value"]
    s = cfg["summary"]
    assert s["subset_values"] == {"x0": [1, 2]}
    assert s["t0"] == 15.0 and s["window"] == 8.0
    assert s["null_kind"] == "ar1_unit"
    assert s["composition_passed"] is True and s["anticipation_passed"] is True
    assert s["effects"]["dd"]["tau"] == -0.2


def test_issue_29_scan_payload_candidate_roles_from_params(tmp_path):
    """Issue #29: params-recorded treatment/outcome/forcing flow into the
    one-config candidate; a PRE-FIX payload (roles absent from params) keeps
    the forcing_influence-keys fallback instead of an empty forcing list."""
    bundle, payload = make_scan_payload_bundle(tmp_path)
    (cfg,) = bundle.results["configs"]
    assert cfg["candidate"]["treatment"] == "T"
    assert cfg["candidate"]["outcome"] == "y"
    assert cfg["candidate"]["forcing"] == ["x0", "x1"]

    did_dir = tmp_path / "did"
    did_dir.mkdir()
    did_bundle, _ = make_scan_payload_bundle(did_dir, design="did")
    (did_cfg,) = did_bundle.results["configs"]
    assert did_cfg["candidate"]["treatment"] == "theta"
    assert did_cfg["candidate"]["outcome"] == "y"
    assert did_cfg["candidate"]["forcing"] == []

    # params must WIN over the forcing_influence-keys fallback: with zero
    # discoveries the fallback has nothing, but the recorded roles survive.
    empty = dict(payload)
    empty["discoveries"] = []
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "results.json").write_text(json.dumps(empty), encoding="utf-8")
    (empty_cfg,) = ResultsBundle.load(empty_dir).results["configs"]
    assert empty_cfg["candidate"]["forcing"] == ["x0", "x1"]

    old = dict(payload)
    old["params"] = {
        k: v for k, v in payload["params"].items()
        if k not in ("treatment", "outcome", "forcing")
    }
    old_dir = tmp_path / "old"
    old_dir.mkdir()
    (old_dir / "results.json").write_text(json.dumps(old), encoding="utf-8")
    (old_cfg,) = ResultsBundle.load(old_dir).results["configs"]
    assert old_cfg["candidate"]["treatment"] is None
    assert old_cfg["candidate"]["forcing"] == ["x0", "x1"]  # fallback survives


def test_unrecognized_payload_keeps_null_configs(tmp_path):
    """A marker-less results.json that is not a scan payload stays configs=None."""
    (tmp_path / "results.json").write_text(json.dumps({"foo": 1}), encoding="utf-8")
    bundle = ResultsBundle.load(tmp_path)
    assert bundle.results["configs"] is None
    assert bundle.results["best_index"] is None


def test_load_adapts_discover_report(tmp_path, rdd):
    _, report, _ = rdd
    report.save(tmp_path)  # writes ONLY discover_report.json
    bundle = ResultsBundle.load(tmp_path)
    ref = json.loads(report.to_json())
    assert bundle.results["natex_version"] is None
    assert bundle.results["seed"] is None
    assert bundle.results["params"] is None
    assert bundle.results["configs"] == ref["configs"]
    assert bundle.results["searched"] == ref["searched"]
    assert bundle.results["best_index"] == ref["best_index"]


def test_load_empty_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError) as err:
        ResultsBundle.load(tmp_path)
    msg = str(err.value)
    assert "results.json" in msg
    assert "discover_report.json" in msg


# ---------------------------------------------------------------------------
# add_figure manifest
# ---------------------------------------------------------------------------


def test_add_figure_manifest(tmp_path):
    bundle, _, _ = make_rdd_bundle(tmp_path)
    png = bundle.figures_dir / "scatter.png"
    pdf = bundle.figures_dir / "scatter.pdf"
    png.write_bytes(b"png")
    pdf.write_bytes(b"pdf")
    bundle.add_figure("scatter", png, pdf)
    assert bundle.results["figures"] == [
        {"name": "scatter", "png": "figures/scatter.png", "pdf": "figures/scatter.pdf"}
    ]
    # replace by name, never duplicate
    bundle.add_figure("scatter", png, pdf)
    assert len(bundle.results["figures"]) == 1
    bundle.save()
    assert ResultsBundle.load(tmp_path).results["figures"] == bundle.results["figures"]


# ---------------------------------------------------------------------------
# 6. ivw_pooled: presentational combiner, NaN never 0.0
# ---------------------------------------------------------------------------


def test_ivw_pooled_two_equal_weights():
    p = ivw_pooled([1.0, 3.0], [1.0, 1.0])
    assert p.tau == 2.0
    assert p.se == pytest.approx(1 / np.sqrt(2))
    assert p.ci == pytest.approx((2 - 1.96 / np.sqrt(2), 2 + 1.96 / np.sqrt(2)))
    assert p.n_used == 2


def test_ivw_pooled_drops_nonfinite():
    p = ivw_pooled([1.0, np.nan], [1.0, 1.0])
    assert p.n_used == 1
    assert p.tau == 1.0


def test_ivw_pooled_all_nan_stays_nan():
    p = ivw_pooled([np.nan], [np.nan])
    assert p.n_used == 0
    assert np.isnan(p.tau)  # never 0.0
    assert np.isnan(p.se)
    assert np.isnan(p.ci[0]) and np.isnan(p.ci[1])


def test_ivw_pooled_rejects_nonpositive_se():
    p = ivw_pooled([1.0, 5.0], [1.0, 0.0])
    assert p.n_used == 1
    assert p.tau == 1.0


# ---------------------------------------------------------------------------
# 7. intake= wiring (NullBackend study path, no LLM)
# ---------------------------------------------------------------------------


def test_intake_wiring(tmp_path):
    from report_helpers import SMALL

    ds, _ = natex.make_did_synthetic(n=400, d=2, V=3, zeta=8.0, rng=np.random.default_rng(0))
    csv = tmp_path / "panel.csv"
    ds.df.to_csv(csv, index=False)
    intake = natex.study(csv, rng=np.random.default_rng(0), out=tmp_path / "intake")
    report = natex.discover(ds, rng=np.random.default_rng(0), budget=SMALL)
    bundle = ResultsBundle.from_discover(
        report, tmp_path / "bundle", dataset=ds, intake=intake, seed=0
    )
    bundle.save()
    r = ResultsBundle.load(tmp_path / "bundle").results
    assert "shape" in r["intake"]["understanding"]
    assert r["guidance_log_path"] is not None


# ---------------------------------------------------------------------------
# 8. no-outcome bundle: effects {}, still saves and loads
# ---------------------------------------------------------------------------


def test_no_outcome_bundle(tmp_path):
    bundle, _, ds = make_rdd_bundle(tmp_path, with_outcome=False)
    assert ds.y is None
    best = bundle.results["configs"][bundle.results["best_index"]]
    assert best["summary"]["effects"] == {}
    assert bundle.results["data"]["outcome"] is None
    loaded = ResultsBundle.load(tmp_path)
    assert loaded.results == bundle.results


# ---------------------------------------------------------------------------
# top-level export
# ---------------------------------------------------------------------------


def test_top_level_export():
    assert natex.ResultsBundle is ResultsBundle


# ---------------------------------------------------------------------------
# the data block describes the configuration whose effects are reported
# ---------------------------------------------------------------------------


def test_data_block_describes_the_winning_configuration(tmp_path):
    bundle, _, ds = make_mismatch_bundle(tmp_path)
    d = bundle.results["data"]
    assert (d["treatment"], d["outcome"], d["forcing"]) == ("grant", "savings", ["income"])
    assert d["n_rows"] == d["n_rows_input"] == len(ds.df_input)
    assert d["row_loss"] == {}
    # the covariates the winner was scanned with: neither outcome is among them
    assert sorted(d["covariates"]) == ["income", "lottery"]
