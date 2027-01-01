"""Backtest: California Proposition 99 (thesis ch.6 section 6.4.3, spec section 8 row 6).

SuDDDS on the Abadie-Diamond-Hainmueller smoking panel (39 states x 31 years,
1970-2000; binary treatment = California from 1989). Thesis parity target: all
three LLR methods perfectly rediscover (California, 1989); effect signs match
Table 6.1 (DD -10.94, Synthetic Control -8.96, GESS -6.67).

Protocol (fixed before calibration): windows (5, 8, 10), bins=4, restarts=8,
seed 0, and ``degree=0`` for the treatment background. degree=0 is REQUIRED,
not tuning: theta is a pure policy dummy whose ONLY time variation is the
candidate discontinuity, so any global time polynomial can only fit the jump
itself. The thesis never reports its background for this experiment (spec
section 10 unreported-hyperparameter risk); see docs/method_cards/suddds.md.

What the run says (deterministic; measured on the real panel 2026-12-30):

* Every method names the group by its state, ``state = California``, 1989, with
  a net log-likelihood ratio of 10.16 (Bernoulli 10.20): the ratio itself, 13.8,
  minus log 39 for the choice among 39 states. ``single_delta``, which tries more
  groups, gets 11.05: a class of the sales of 1975 and one of 1980, of four each,
  fit California alone and are cheaper to name.
* Difference-in-differences -27.35 (standard error 17.3), synthetic control
  -11.11, GESS -13.65 (control: Montana, Colorado, Nevada and Connecticut, four
  of the five donors ADH publish). Synthetic control and GESS follow the
  movements of sales, not their level. A synthetic control that has to match the
  level as well, as in ADH, gives -19.5 (``natex donors``, test_prop99_donors.py):
  on this panel the answer depends on that choice. The thesis values fit an
  effective window of about five years: the gap grows from -5 packs in 1989 to
  more than -30 by 2000.
* Significance: handing the law to each of the 38 other states moves sales by as
  much in 3 of them for difference-in-differences (p = 4/39 = .10), in 9 for the
  synthetic control and in 5 for GESS. The thesis's "all significant at 5%" does
  not survive: that would require California to be the most extreme state of all.
  The DISCOVERY is significant: a policy that is 0 for 19 years and 1 for the
  last 12 comes up in random order with probability 2 / C(31, 12), and the
  Bernoulli scan beats all replicas drawn from its fitted null.
"""

from math import comb

import numpy as np
import pytest

from natex.did.effects import (
    did_effect,
    placebo_dimension_tests,
    tau_randomization_test,
)
from natex.did.metrics import subset_precision_recall
from natex.did.panel import build_panel
from natex.did.suddds import suddds_scan
from natex.validate.panel import (
    anticipation_test,
    composition_test,
    panel_randomization_test,
)

pytestmark = pytest.mark.backtest

WINDOWS = (5.0, 8.0, 10.0)
BINS = 4
RESTARTS = 8
DEGREE = 0  # unit effects only — see module docstring (a policy dummy has no trend)
METHODS = ("greedy", "wcc", "single_delta")


def _scan(ds, panel, method, model="normal"):
    return suddds_scan(
        ds,
        windows=WINDOWS,
        restarts=RESTARTS,
        model=model,
        method=method,
        bins=BINS,
        degree=DEGREE,
        rng=np.random.default_rng(0),
        panel=panel,
    )


@pytest.fixture(scope="module")
def ds(load_or_skip):
    return load_or_skip("prop99")


@pytest.fixture(scope="module")
def panel(ds):
    return build_panel(ds, bins=BINS)


@pytest.fixture(scope="module")
def california(ds):
    mask = ds.df["state"].to_numpy() == "California"
    assert int(mask.sum()) == 31  # one record per year, 1970-2000
    return mask


@pytest.fixture(scope="module")
def scans(ds, panel):
    """One normal-model scan per method (thesis-parity path, audit 19 forceable)."""
    return {method: _scan(ds, panel, method) for method in METHODS}


@pytest.fixture(scope="module")
def bernoulli_scan(ds, panel):
    return _scan(ds, panel, "wcc", model="bernoulli")


@pytest.fixture(scope="module")
def discovery(scans):
    """The single_delta top discovery conditions the effect/validation tests."""
    return scans["single_delta"].discoveries[0]


# ---------------------------------------------------------------------------
# 1-2: discovery (thesis section 6.4.3: perfect recovery by all methods)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_scan_recovers_california_1989(scans, california, method):
    top = scans[method].discoveries[0]
    assert top.t0 == 1989.0
    assert np.array_equal(top.mask, california)  # exactly the 31 CA records
    precision, recall, _ = subset_precision_recall(top.mask, california)
    assert precision == 1.0 and recall == 1.0


def test_bernoulli_model_recovers(bernoulli_scan, california):
    # Audit 19: the corrected default model for a binary theta. Observed:
    # exact recovery (precision = recall = 1.0, net llr 10.20); the assertion
    # floor (CA subset of mask, precision >= 0.9) is the plan's contract.
    top = bernoulli_scan.discoveries[0]
    assert top.t0 == 1989.0
    assert not np.any(california & ~top.mask)  # California subset of mask
    precision, _, _ = subset_precision_recall(top.mask, california)
    assert precision >= 0.9


# ---------------------------------------------------------------------------
# 3: LLR significance (fitted-null Monte Carlo, +1-rank, audit items 1/2/18)
# ---------------------------------------------------------------------------


def test_llr_significant(ds, bernoulli_scan):
    # Audit-19-consistent calibration: Bernoulli scan against direct
    # Bernoulli(p_hat) null draws (audit 2). Every replica searches the 39
    # states as well as the attributes, about ten seconds each, so 39 of them.
    rep = panel_randomization_test(
        ds,
        bernoulli_scan,
        Q=39,
        rng=np.random.default_rng(1),
        null="bernoulli",
        scan_kwargs={"degree": DEGREE, "bins": BINS},
    )
    assert rep.null_kind == "bernoulli"
    assert rep.p_value <= 0.05


def test_the_date_of_a_clean_policy_needs_no_simulation(ds, scans):
    # The policy is 0 for 19 years and 1 for the last 12, in one state. In random
    # order that happens with probability 2 / C(31, 12), exactly. (The AR(1) null
    # this replaces took the step for slow noise in all 39 states and said p = 1.)
    rep = panel_randomization_test(
        ds,
        scans["single_delta"],
        Q=19,
        rng=np.random.default_rng(2),
        scan_kwargs={"degree": DEGREE, "bins": BINS},
    )
    assert rep.null_kind == "order"
    assert rep.p_value == pytest.approx(2 / comb(31, 12))


# ---------------------------------------------------------------------------
# 4: effects conditioned on the recovered discovery (Table 6.1 comparison)
# ---------------------------------------------------------------------------


def test_effects_in_line_with_table_6_1(panel, discovery):
    # Values of the module docstring. Synthetic control and GESS changed when levels
    # were removed before fitting: with levels they were -19.5 and -26.7.
    dd = did_effect(panel, discovery, control="dd")
    synth = did_effect(panel, discovery, control="synthetic")
    gess = did_effect(panel, discovery, control="gess")
    assert dd.tau == pytest.approx(-27.35, abs=0.05)
    assert synth.tau == pytest.approx(-11.11, abs=0.15)
    assert gess.tau == pytest.approx(-13.65, abs=0.05)
    # Synthetic control exists to fix dd's non-parallel pre fit (ADH's point):
    assert synth.pre_mse < 1.5 < 40.0 < dd.pre_mse  # observed: 0.91 vs 48.6
    # Binary theta: dose normalization auto-skipped (audit 19).
    assert dd.dose is None and synth.dose is None and gess.dose is None

    # Two-sided placebo test in enumerate mode: each of the 38 other states gets the
    # law instead (Abadie's placebo-in-space).
    for control, rank in (("dd", 4), ("synthetic", 10), ("gess", 6)):
        rep = tau_randomization_test(panel, discovery, control=control)
        assert rep.mode == "enumerate" and rep.q == 38
        assert rep.observed < 0  # two-sided statistic, negative effect visible
        assert rep.p_value == pytest.approx(rank / 39, abs=1.01 / 39)


# ---------------------------------------------------------------------------
# 5: validation battery (audit 18 replacements for McCrary-in-time)
# ---------------------------------------------------------------------------


def test_validation_battery(ds, panel, discovery):
    # Composition: the discovery is a single unit (California), seen in 10
    # years before and 10 after. Who is in a group of one cannot change, so
    # there is no test to run (NaN p) and the check passes.
    comp = composition_test(panel, discovery)
    assert comp.passed is True
    assert np.isnan(comp.p_value)
    np.testing.assert_array_equal(comp.table, [[10, 10]])

    # Anticipation: the policy dummy is 0 in every state before 1988, so
    # nobody can have moved early. Nothing to estimate (NaN), passed.
    ant = anticipation_test(panel, discovery)
    assert ant.passed is True
    assert np.all(np.isnan(ant.estimates))
    assert np.all(np.isnan(ant.p_holm))

    # Per-dimension composition placebos, Holm alpha = 0.05: prop99's derived
    # covariates are state-level time-invariant summaries, so composition
    # cannot move at the cutoff — every free dimension's gaps are exactly 0
    # (zero-movement studentization repair) and Holm p = 1.0 for all seven
    # attributes (the group is named by its state, so none of them defines it).
    pdim = placebo_dimension_tests(
        panel, discovery, control="dd", rng=np.random.default_rng(0)
    )
    assert pdim.passed
    assert len(pdim.p_holm) == 7
    usable = [p for p in pdim.p_holm.values() if not np.isnan(p)]
    assert usable and all(p > 0.05 for p in usable)


# ---------------------------------------------------------------------------
# 6: y-blindness — discovery must be bitwise independent of the outcome
# ---------------------------------------------------------------------------


def test_scan_never_reads_outcome(ds, load_or_skip):
    ds_noy = load_or_skip("prop99", outcome=None)
    assert ds_noy.y is None
    res_with = _scan(ds, None, "single_delta")
    res_without = _scan(ds_noy, None, "single_delta")
    assert len(res_with.discoveries) == len(res_without.discoveries)
    for a, b in zip(res_with.discoveries, res_without.discoveries, strict=True):
        assert a.llr == b.llr  # bitwise, not approx
        assert a.t0 == b.t0
        np.testing.assert_array_equal(a.mask, b.mask)
