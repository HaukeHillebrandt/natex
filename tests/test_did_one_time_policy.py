"""A yes/no policy that starts on one date, in the DEFAULT did path.

A linear time trend in the treatment model absorbs part of the policy's own
step and tilts the units that never adopted the other way. They used to win the
search whenever fewer than about half of the units adopted: wrong subset, wrong
sign, called "Treated subset" in the reports. Contract under test: such a policy
is scanned without a time trend; every run records how the treatment moved in
the subset; a 0/1 effect is divided by that change when it is negative; and a
check that could not be computed is never reported as failed.

Panels: 24 units, true effect +3, unit noise sd 1, one adoption date in the
middle. The scan itself never reads the outcome, so subset and date do not
depend on the noise; tau was within 1.0 of +3 for all seeds tried (0-5).
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from natex.cli import app
from natex.data.spec import Dataset, DatasetSpec
from natex.did.effects import did_effect, treatment_shift
from natex.did.panel import build_panel
from natex.did.suddds import DiDDiscovery, default_panel, policy_dates
from natex.discover import _effective_budget, discover
from natex.intake.plans import SearchPlan
from natex.report.bundle import ResultsBundle
from natex.report.paper import _paper_context, render_paper
from natex.report.research_brief import research_brief
from natex.survey import survey
from natex.validate.panel import anticipation_test, composition_test

_FAST = {"q": 1, "restarts": 2}  # subset, date and effect only; p is not read


def _policy_df(n_adopt=8, years=12, seed=0, group="label", repeal=False, flip=0.0):
    """``law`` switches on for the first ``n_adopt`` of 24 states halfway (with
    ``repeal`` everybody has it and they lose it). ``group``: a two-value label,
    or ``region`` = 12 regions of two states."""
    rng = np.random.default_rng([seed, n_adopt, years])
    start = 2000 + years // 2
    rows = []
    for u, level in enumerate(rng.normal(0.0, 2.0, 24)):
        for year in range(2000, 2000 + years):
            law = int(u < n_adopt and year >= start)
            law = 1 - law if repeal else law
            law = 1 - law if flip and rng.random() < flip else law
            sales = level + 0.3 * (year - 2000) + 3.0 * law + rng.normal()
            label = "adopter" if u < n_adopt else "never"
            rows.append((f"s{u:02d}", year, law, sales, label, f"r{u // 2:02d}",
                         int(year >= start)))
    return pd.DataFrame(
        rows, columns=["state", "year", "law", "sales", "label", "region", "post"]
    ), start


def _dataset(df, covariates, outcome="sales", unit="state"):
    return Dataset(df, DatasetSpec(treatment="law", outcome=outcome, forcing=[],
                                   covariates=covariates, time="year", unit=unit))


def _discover(df, covariates, **budget):
    rep = discover(_dataset(df, covariates), design="did", rng=np.random.default_rng(0),
                   budget={**_FAST, **budget})
    assert rep.best() is not None, [c.error for c in rep.configs]
    return rep.best().summary


def _discovery(mask, t0, subset_values=None):
    return DiDDiscovery(subset_values=subset_values or {}, mask=np.asarray(mask), t0=float(t0),
                        window=5.0, llr=1.0, model="normal", method="single_delta")


# ---------------------------------------------------------------------------
# (a) the default search
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("years", [10, 30])
@pytest.mark.parametrize("n_adopt", [4, 8, 12, 18])
@pytest.mark.parametrize("columns", [["label"], ["region"], ["label", "post"]])
def test_default_search_names_the_adopters_with_the_right_sign(columns, n_adopt, years):
    for seed in (0, 1):
        df, start = _policy_df(n_adopt, years, seed)
        s = _discover(df, columns)
        if columns == ["region"]:
            want = {"region": [f"r{i:02d}" for i in range(n_adopt // 2)]}
        else:
            want = {"label": ["adopter"]}
        assert s["subset_values"] == want and s["t0"] == start
        assert s["degree"] == 0
        assert s["left_out_dims"] == [c for c in columns if c == "post"]
        assert s["treatment_change"] == pytest.approx(1.0) and s["subset_role"] == "treated"
        assert s["effects"]["dd"]["tau"] == pytest.approx(3.0, abs=1.0)
        assert s["effects"]["dd"]["dose"] is None  # a full 0 -> 1 change: nothing to divide


def test_repealed_policy_keeps_the_sign_of_having_it():
    """The states that LOSE the policy fall by 3: the effect of having it is +3."""
    df, start = _policy_df(8, repeal=True)
    s = _discover(df, ["label"])
    assert s["subset_values"] == {"label": ["adopter"]} and s["t0"] == start
    assert s["subset_role"] == "treatment fell"
    for name in ("dd", "synthetic", "gess"):
        assert s["effects"][name]["dose"] == pytest.approx(-1.0)
        assert s["effects"][name]["tau"] == pytest.approx(3.0, abs=1.0)


def test_explicit_degree_wins_and_the_mirror_image_is_named_as_such():
    """``degree=1`` still returns the states that never adopted — now with the
    sign of the policy, and never called treated."""
    s = _discover(_policy_df(8)[0], ["label"], degree=1)
    assert s["degree"] == 1
    assert s["subset_values"] == {"label": ["never"]}
    assert s["subset_role"] == "did not adopt"
    assert s["treatment_change"] == pytest.approx(-1.0)
    assert s["effects"]["dd"]["dose"] == pytest.approx(-1.0)
    assert s["effects"]["dd"]["tau"] == pytest.approx(3.0, abs=1.0)


def test_only_an_explicit_degree_reaches_did():
    hint = SearchPlan(candidates=[], budget={"degree": 2})  # an analyst's hint

    def degrees(plan, budget):
        eff = _effective_budget(plan, budget)
        return eff["degree"], eff["did_degree"]

    assert degrees(None, None) == (1, None)  # None: chosen per treatment
    assert degrees(hint, None) == (2, None)
    assert degrees(hint, {"degree": 0}) == (0, 0)
    assert degrees(None, {"did_degree": 1}) == (1, 1)
    assert degrees(None, {"degree": 2, "did_degree": 1}) == (2, 1)
    assert _discover(_policy_df(8)[0], ["label"], did_degree=1)["degree"] == 1


@pytest.mark.parametrize("starts, degree", [
    ([3, 3, None], 0),  # one date
    ([3, 3, 3], 0),
    ([3, 5, None], 1),  # two dates: degree 0 would merge them into a false one
    ([None, None, None], 1),  # never switches
    ([0, 0, None], 1),  # always on in two units, so nothing switches
])
def test_degree_0_only_for_one_common_date(starts, degree):
    rows = [(u, t, int(s is not None and t >= s)) for u, s in enumerate(starts) for t in range(8)]
    df = pd.DataFrame(rows, columns=["state", "year", "law"])
    assert default_panel(_dataset(df.assign(g="a"), ["g"], outcome=None))[1] == degree


def test_policy_means_yes_no_and_one_switch_per_unit():
    df, start = _policy_df(8)

    def is_policy(frame):
        return policy_dates(build_panel(_dataset(frame, ["label"]))) is not None

    assert is_policy(df)
    assert is_policy(_policy_df(8, repeal=True)[0])
    # a gap around the date in one adopter still leaves one common date
    gap = df[~((df.state == "s00") & df.year.between(start - 1, start + 1))]
    assert is_policy(gap) and default_panel(_dataset(gap, ["label"]))[1] == 0
    assert not is_policy(df.assign(law=df.law * (df.year < start + 2)))  # on, then off again
    assert not is_policy(df.assign(law=df.law * 0.5))  # not yes/no
    assert not is_policy(_policy_df(8, flip=0.02)[0])  # noisy coding
    mixed = df.copy()
    mixed.loc[(mixed.state == "s00") & (mixed.year == start), "law"] = 0
    assert not is_policy(pd.concat([df, mixed]))  # both values in one state-year


def test_default_panel_leaves_out_only_columns_that_split_time():
    df, start = _policy_df(8)
    ds = _dataset(df, ["label", "region", "post"])
    panel, degree, left_out = default_panel(ds)
    assert (panel.dim_names, degree, left_out) == (["label", "region"], 0, ["post"])
    assert default_panel(ds, degree=1)[1] == 1  # an explicit degree is kept
    # no unit column: each profile is one unit, and `post` must not split it
    panel, degree, left_out = default_panel(_dataset(df, ["region", "post"], unit=None))
    assert (panel.dim_names, degree, left_out) == (["region"], 0, ["post"])
    # two starting dates: no degree 0, but the date as text still says nothing about units
    late = df.assign(date=df.year.astype(str) + "-01-01",
                     law=df.law * ((df.state != "s00") | (df.year > start)))
    panel, degree, left_out = default_panel(_dataset(late, ["label", "date"]))
    assert (panel.dim_names, degree, left_out) == (["label"], 1, ["date"])
    # any other treatment: the search is what it always was
    ds = _dataset(_policy_df(8, flip=0.02)[0], ["label", "post"])
    panel, degree, left_out = default_panel(ds)
    assert (panel.dim_names, degree, left_out) == (["label", "post"], 1, [])


def test_searches_that_cannot_return_the_wrong_side_keep_their_settings():
    """The papers' own runs: no groups to choose from, or the Bernoulli model."""
    df, start = _policy_df(8)
    assert default_panel(_dataset(df, []))[1:] == (1, [])
    assert default_panel(_dataset(df, ["post"]))[1:] == (1, ["post"])  # no groups remain
    ds = _dataset(df, ["label", "post"])
    for model in ("bernoulli", "auto"):  # auto: what method="wcc" leaves for a 0/1 treatment
        panel, degree, left_out = default_panel(ds, model=model)
        assert (panel.dim_names, degree, left_out) == (["label", "post"], 1, [])
        assert default_panel(ds, model=model, degree=0)[1] == 0
    s = _discover(df, ["label", "post"], method="wcc")
    assert (s["degree"], s["left_out_dims"], s["t0"]) == (1, [], start)
    assert s["subset_values"]["label"] == ["adopter"] and s["subset_role"] == "treated"
    assert s["effects"]["dd"]["tau"] == pytest.approx(3.0, abs=1.0)


def test_null_replicas_search_the_same_columns(monkeypatch, tmp_path):
    """The p-value compares like with like only if the replicas leave out the same ones."""
    from natex import cli
    from natex.validate.panel import panel_randomization_test as real

    seen = []

    def spy(ds, res, **kwargs):
        seen.append(res.dims)
        return real(ds, res, **kwargs)

    # `natex.discover` is the function; its module is reached through it
    monkeypatch.setitem(discover.__globals__, "panel_randomization_test", spy)
    monkeypatch.setattr(cli, "panel_randomization_test", spy)
    _discover(_policy_df(8)[0], ["label", "post"])
    _cli_did(tmp_path)
    assert seen == [["label"], ["label"]]


def test_default_panel_keeps_columns_when_no_date_is_shared():
    """One row per date: every column has one value per date, which says nothing."""
    df, _ = _policy_df(8)
    df["year"] = df["year"] + np.arange(len(df)) / 1e6  # unique, order kept
    panel, _, left_out = default_panel(_dataset(df, ["label"]))
    assert panel.dim_names == ["label"] and left_out == []


def test_copy_of_the_policy_among_the_columns_is_not_a_null_result():
    df, _ = _policy_df(8)
    s = _discover(df.assign(law_name=np.where(df.law == 1, "ban", "none")), ["label", "law_name"])
    assert "law_name" in s["scan_note"] and "label" not in s["scan_note"]
    assert _discover(df, ["label"])["scan_note"] is None


def test_before_after_dummy_is_no_did_treatment():
    """``post`` switches on in every state at once: nobody is left to compare
    with. A plan candidate used to be scanned, and won over the real policy."""
    df, _ = _policy_df(8)
    ds = Dataset(df, DatasetSpec(treatment="post", outcome="sales", forcing=[],
                                 covariates=["label", "law"], time="year", unit="state"))
    rep = discover(ds, design="did", rng=np.random.default_rng(0), budget=_FAST)
    assert rep.best() is None
    assert rep.configs[0].status == "invalid"
    assert "no comparison" in rep.configs[0].error


# ---------------------------------------------------------------------------
# (a) the change in the treatment: always computed, divided by when negative
# ---------------------------------------------------------------------------


def test_effect_of_the_side_that_did_not_adopt_is_divided_by_its_change():
    df, start = _policy_df(8)
    panel = build_panel(_dataset(df, ["label"]))
    adopters = (df.label == "adopter").to_numpy()
    up = did_effect(panel, _discovery(adopters, start))
    down = did_effect(panel, _discovery(~adopters, start))
    assert up.dose is None and up.extras["treatment_change"] == pytest.approx(1.0)
    assert down.dose == down.extras["treatment_change"] == pytest.approx(-1.0)
    assert down.extras["tau_rf"] == pytest.approx(-up.tau)  # the raw gap is mirrored
    assert down.tau == pytest.approx(up.tau) and down.se == pytest.approx(up.se)
    raw = did_effect(panel, _discovery(~adopters, start), dose_normalize=False)
    assert raw.tau == pytest.approx(-up.tau) and raw.dose is None


def test_partial_take_up_is_shown_but_not_divided():
    df, start = _policy_df(24)
    half = df.state.isin([f"s{u:02d}" for u in range(12)])
    df["law"] = df.law * (df.state.str[1:].astype(int) % 2 == 0) * half  # 6 of 12 adopt
    eff = did_effect(build_panel(_dataset(df, ["label"])), _discovery(half, start))
    assert eff.dose is None and eff.tau == eff.extras["tau_rf"]
    assert eff.extras["treatment_change"] == pytest.approx(0.5)


def test_treatment_shift_names_the_side_and_never_needs_an_outcome():
    df, start = _policy_df(8)
    adopters = (df.label == "adopter").to_numpy()
    panel = build_panel(_dataset(df, ["label"], outcome=None))
    assert treatment_shift(panel, _discovery(adopters, start)) == (pytest.approx(1.0), "treated")
    assert treatment_shift(panel, _discovery(~adopters, start)) == (
        pytest.approx(-1.0), "did not adopt")
    change, role = treatment_shift(panel, _discovery(np.ones(panel.n, bool), start))
    assert np.isnan(change) and role == "no contrast"  # the whole panel
    panel = build_panel(_dataset(_policy_df(8, repeal=True)[0], ["label"], outcome=None))
    assert treatment_shift(panel, _discovery(adopters, start))[1] == "treatment fell"
    assert treatment_shift(panel, _discovery(~adopters, start))[1] == "treatment kept"


# ---------------------------------------------------------------------------
# (b) a check that could not be computed is not a failed check
# ---------------------------------------------------------------------------


def test_checks_say_why_they_could_not_be_computed():
    df, start = _policy_df(8)
    panel = build_panel(_dataset(df, ["label"]))
    top = _discovery((df.label == "adopter").to_numpy(), start)
    antic = anticipation_test(panel, top, model="normal", degree=0)
    assert antic.passed is False and np.isnan(antic.p_holm).all()
    assert "never changes before T0 in any unit" in antic.note
    comp = composition_test(panel, top)
    assert comp.passed is True and comp.note is None
    alone = composition_test(panel, _discovery((df.state == "s00").to_numpy(), start))
    assert alone.passed is False and np.isnan(alone.p_value)
    assert "only one unit" in alone.note
    late = anticipation_test(panel, _discovery(df.state == "s00", 2001), model="normal")
    assert "fewer than two dates" in late.note


def test_a_unit_that_always_had_the_policy_adds_nothing_to_test():
    """It used to leave a noise scale, so jumps of exactly 0 "passed" with p = 1."""
    df, start = _policy_df(8)
    df.loc[df.state == "s23", "law"] = 1
    for degree in (0, 1):
        antic = anticipation_test(build_panel(_dataset(df, ["label"])),
                                  _discovery(df.label == "adopter", start),
                                  model="normal", degree=degree)
        assert antic.passed is False and "never changes before T0" in antic.note


def test_computed_checks_carry_no_note():
    df, start = _policy_df(8, flip=0.05)
    top = _discovery(df.label == "adopter", start)
    antic = anticipation_test(build_panel(_dataset(df, ["label"])), top, model="normal")
    assert np.isfinite(antic.p_holm).any() and antic.note is None
    # every row its own unit (a repeated cross-section): the share still moves over time
    df["state"] = [f"person {i}" for i in range(len(df))]
    antic = anticipation_test(build_panel(_dataset(df, ["label"])), top, model="normal")
    assert np.isfinite(antic.p_holm).any() and antic.note is None


_CLEAN = {
    "subset_role": "treated", "scan_note": None, "composition_passed": True,
    "composition_note": None, "anticipation_passed": True, "anticipation_note": None,
}


@pytest.mark.parametrize("changes, p, status, said", [
    ({}, 0.01, "credible", "checks passed"),
    ({"subset_role": "treatment fell"}, 0.01, "credible", "checks passed"),
    ({"composition_passed": False}, 0.01, "null", "composition check failed"),
    ({"anticipation_passed": False}, 0.01, "null", "anticipation check failed"),
    ({"anticipation_passed": False, "anticipation_note": "nothing moves"}, 0.01,
     "inconclusive", "nothing moves"),
    ({"composition_passed": False, "composition_note": "one unit"}, 0.01,
     "inconclusive", "one unit"),
    # one check failed, the other could not run: failed is what was measured
    ({"composition_passed": False, "anticipation_passed": False,
      "anticipation_note": "nothing moves"}, 0.01, "null", "composition check failed"),
    ({"subset_role": "did not adopt"}, 0.01, "inconclusive", "did not adopt"),
    ({"subset_role": "no contrast"}, 0.01, "inconclusive", "compare"),
    ({"scan_note": "no group could be compared"}, 1.0, "inconclusive", "no group could"),
    ({}, 0.4, "null", "scan p=0.40"),
    ({}, None, "inconclusive", "scan p-value unavailable"),
])
def test_did_verdict_table(monkeypatch, tmp_path, changes, p, status, said):
    from natex.survey import runner as runner_mod

    best = SimpleNamespace(
        summary={**_CLEAN, "effects": {}, **changes}, p_value=p, llr=5.0,
        candidate=SimpleNamespace(model_dump=lambda: {"design": "did"}, treatment="law"),
    )
    rep = SimpleNamespace(searched={"n_scanned": 1}, best=lambda: best, configs=[best])
    monkeypatch.setattr(runner_mod, "discover", lambda *a, **k: rep)
    monkeypatch.setattr(runner_mod, "_did_dataset", lambda *a, **k: None)
    intake = SimpleNamespace(search_plan=None, profile=None,
                             prep_plan=SimpleNamespace(column_roles={}))
    res = runner_mod._run_did(None, intake, None, None, None, np.random.default_rng(0),
                              tmp_path, {})
    assert (res.status, said in res.reason) == (status, True), res.reason


@pytest.mark.parametrize("columns", [["label"], ["label", "post"]])
def test_survey_clean_policy_is_inconclusive_with_the_true_reason(tmp_path, columns):
    """scan p = 1/20 at q = 19 for survey seeds 0-4; the anticipation check has
    nothing to test because nobody has the policy before it starts."""
    df, start = _policy_df(8)
    df = df[["state", "year", "law", "sales", *columns]]
    did = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path, time="year", unit="state",
                 budget={"q": 19, "restarts": 2}).families["did"]
    assert did.diagnostics["best_candidate"]["treatment"] == "law"
    assert did.key_numbers["p_value"] <= 0.05 and did.key_numbers["t0"] == start
    assert did.status == "inconclusive", did.reason
    assert "never changes before T0 in any unit" in did.reason
    assert "trend break" not in did.reason
    assert did.diagnostics["subset_values"] == {"label": ["adopter"]}
    assert did.diagnostics["subset_role"] == "treated"
    assert did.key_numbers["treatment_change"] == pytest.approx(1.0)
    assert did.key_numbers["tau_dd"] == pytest.approx(3.0, abs=1.0)


# ---------------------------------------------------------------------------
# (c) reports
# ---------------------------------------------------------------------------


def _bundle(tmp_path, **budget):
    ds = _dataset(_policy_df(8)[0], ["label"])
    rep = discover(ds, design="did", rng=np.random.default_rng(0), budget={**_FAST, **budget})
    bundle = ResultsBundle.from_discover(rep, tmp_path, dataset=ds, seed=0)
    bundle.save()
    return ResultsBundle.load(tmp_path)


def _texts(bundle, tmp_path):
    pytest.importorskip("jinja2")
    md = render_paper(bundle, "md").markdown.read_text(encoding="utf-8")
    results = md[md.index("## Results"):]  # the method card says "treated subset" too
    return results, research_brief(bundle, tmp_path).read_text(encoding="utf-8")


def test_reports_never_call_the_other_side_treated(tmp_path):
    for text in _texts(_bundle(tmp_path, degree=1), tmp_path):
        assert "Treated subset" not in text
        assert "Side that did not adopt" in text
        assert "divided by the treatment change -1" in text
        assert "switched on for" not in text  # the brief's question


def test_reports_name_the_adopters_and_the_untested_check(tmp_path):
    for text in _texts(_bundle(tmp_path), tmp_path):
        assert "Treated subset: label in {adopter}" in text
        assert "could not be computed" in text and "failed;" not in text
        assert "divided by the treatment change" not in text


def test_reports_of_older_files_do_not_guess_the_side(tmp_path):
    """Files written before the role was recorded: neutral wording, and a check
    without any p-value was not computed."""
    old = {
        "params": {"design": "did", "treatment": "law", "outcome": "sales", "time": "year"},
        "did": {
            "scan": {"p_value": 0.01, "observed_max_llr": 60.0, "null_kind": "ar1_unit"},
            "discoveries": [{"subset_values": {"label": ["never"]}, "t0": 2006.0,
                             "window": 6.0, "llr": 60.0}],
            "validation": {"composition_p": 0.9, "composition_passed": True,
                           "anticipation_p_holm": [None, None, None],
                           "anticipation_passed": False},
            "effects": {"dd": {"tau": -3.0, "se": 0.1, "p": None, "pre_mse": 1.0, "dose": None}},
        },
    }

    def context(payload):
        (tmp_path / "results.json").write_text(json.dumps(payload), encoding="utf-8")
        return _paper_context(ResultsBundle.load(tmp_path), "md")

    ctx = context(old)
    assert "reated" not in ctx["best"]["subset_label"]
    assert ctx["validation"]["composition"] == "passed"
    assert ctx["validation"]["anticipation"] == "could not be computed"
    old["did"]["effects"]["dd"]["dose"] = 0.8  # a measured treatment that rose
    assert context(old)["best"]["subset_label"] == "Treated subset"
    old["did"]["validation"]["anticipation_p_holm"] = [0.01, 0.2, 0.3]
    assert context(old)["validation"]["anticipation"] == "failed"


def test_gap_figure_axis_does_not_call_the_other_side_treated(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from natex.report import figures

    seen = {}
    real = figures.pretrend_plot
    monkeypatch.setattr(figures, "pretrend_plot", lambda *a, **k: seen.update(k) or real(*a, **k))
    df, start = _policy_df(8)
    panel = build_panel(_dataset(df, ["label"]))
    for side, treated in (("adopter", True), ("never", False)):
        top = _discovery((df.label == side).to_numpy(), start, {"label": [side]})
        figures.did_figures(ResultsBundle(tmp_path, {}), panel, top)
        assert (seen["ylabel"] is None) is treated


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------


def _cli_did(tmp_path, *extra):
    df, _ = _policy_df(8)
    csv = tmp_path / "policy.csv"
    df[["state", "year", "law", "sales", "label", "post"]].to_csv(csv, index=False)
    result = CliRunner().invoke(app, [
        "discover", str(csv), "--design", "did", "--treatment", "law", "--outcome", "sales",
        "--time", "year", "--unit", "state", "--q", "1", "--restarts", "2",
        "--out", str(tmp_path / "out"), *extra,
    ])
    assert result.exit_code == 0, result.output
    return result.output, json.loads((tmp_path / "out" / "results.json").read_text())


def test_cli_discover_prints_what_it_did(tmp_path):
    out, payload = _cli_did(tmp_path)
    did = payload["did"]
    assert did["discoveries"][0]["subset_values"] == {"label": ["adopter"]}
    assert payload["params"]["degree"] == 0  # what actually ran
    assert did["searched"]["dims"] == ["label"]
    assert did["searched"]["left_out_dims"] == ["post"]
    assert (did["subset_role"], did["treatment_change"]) == ("treated", pytest.approx(1.0))
    assert "never changes before T0" in did["validation"]["anticipation_note"]
    assert "degree=0" in out and "post" in out
    assert "treatment change" in out and "+1.000" in out
    assert "anticipation passed: not computed" in out
    # paper and brief read the same file
    ctx = _paper_context(ResultsBundle.load(tmp_path / "out"), "md")
    assert ctx["best"]["subset_label"] == "Treated subset"
    assert "could not be computed (" in ctx["validation"]["anticipation"]


def test_cli_discover_degree_flag_overrules_the_choice(tmp_path):
    out, payload = _cli_did(tmp_path, "--degree", "1")
    assert payload["params"]["degree"] == 1 and "degree=1" in out
    assert payload["did"]["subset_role"] == "did not adopt"
    assert "did not adopt" in out and "divided by" in out
    # the Bernoulli search keeps its settings, so earlier runs of it reproduce
    payload = _cli_did(tmp_path, "--method", "wcc")[1]
    assert (payload["params"]["degree"], payload["did"]["searched"]["left_out_dims"]) == (1, [])
    assert payload["did"]["subset_role"] == "treated"


def test_cli_forwards_the_degree_only_when_given(tmp_path, monkeypatch):
    from natex import cli

    seen = {}

    def stop(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_survey", stop)
    monkeypatch.setattr(cli, "run_discover", stop)
    csv, out = str(tmp_path / "policy.csv"), str(tmp_path / "out")
    _policy_df(8)[0].to_csv(csv, index=False)
    CliRunner().invoke(app, ["survey", csv, "--did-degree", "0"])
    assert seen["budget"] == {"did_degree": 0}  # the rdd family keeps its own
    CliRunner().invoke(app, ["survey", csv])
    assert seen["budget"] is None  # automatic
    assert CliRunner().invoke(app, ["study", csv, "--out", out]).exit_code == 0
    plan = ["discover", csv, "--plan", f"{out}/intake_report.json", "--out", out]
    CliRunner().invoke(app, [*plan, "--degree", "0"])
    assert seen["budget"] == {"degree": 0}  # --plan used to ignore the flag
    CliRunner().invoke(app, plan)
    assert seen["budget"] == {}
