"""The calendar-time kink gate at the edge of the data and with several dates.

Contract under test:

(a) When the data start or end inside the bandwidth of a declared date, the date must
    stand out in three rankings: by |z| on the plain grid as before, and by |z| and by
    the size of the slope change among placebo dates whose windows are cut to the same
    number of dates before and after. The largest p counts, so the gate is never more
    lenient than the plain grid. With fewer than 19 such dates, or when the short windows
    only partly agree, the verdict is ``inconclusive``. All other dates keep the plain grid.
(b) When Holm's multiplier puts the smallest attainable p above ALPHA, the verdict is
    ``inconclusive`` and says how many placebo dates would be needed.
(c) Dates that could not be tested are named with the reason and never counted as tested.

Stochastic calibration (fixed seeds, 60 series of 240 months without a bend, the date
8 months before the end; in brackets the share called credible over 10,000 simulated
series): plain grid 14/60 (22%), three rankings 2/60 (2%); with noise that grows tenfold
16/60 (23%) and 3/60 (4%). The bound of 6 leaves room for other numpy versions.
"""

import numpy as np
import pandas as pd
import pytest

from natex.kink import placebo_calibrated_p, placebo_kinks, regression_kink
from natex.survey import runner as runner_mod
from natex.survey import survey
from natex.survey.runner import ALPHA, MIN_PLACEBO_CUTOFFS


@pytest.fixture
def kink(tmp_path, monkeypatch):
    """Run survey() on one data set and return its kink family (no figures: speed)."""
    monkeypatch.setattr(runner_mod, "missing_matplotlib_reason", lambda: "skipped in tests")

    def run(df, **cutoffs):
        res = survey(df, rng=np.random.default_rng(0), out_dir=tmp_path / "out", cutoffs=cutoffs)
        return res.families["kink"]

    return run


def _months(n, start=2005.0):
    return start + np.arange(n) / 12.0


def _series(n=240, bend_at=None, kink=0.0, noise=0.1, seed=0, growth=1.0, rows=1):
    """Monthly series: slope 0.1 a year, plus ``kink`` a year from month ``bend_at``
    on; the noise grows by the factor ``growth`` from the first month to the last."""
    rng = np.random.default_rng(seed)
    t = np.repeat(_months(n), rows)
    y = 0.1 * (t - t[0])
    if bend_at is not None:
        y = y + kink * np.maximum(t - _months(n)[bend_at], 0.0)
    scale = noise * growth ** ((t - t[0]) / (t[-1] - t[0]))
    return pd.DataFrame({"year": t, "y": y + scale * rng.standard_normal(t.size)})


# ---------------------------------------------------------------- (a) edge of the data


@pytest.mark.parametrize("growth", [1.0, 10.0])
def test_noise_shortly_before_the_end_of_the_data_is_not_called_a_dated_kink(kink, growth):
    date = float(_months(240)[-8])
    credible = sum(
        kink(_series(seed=seed, growth=growth), year=date).status == "credible"
        for seed in range(60)
    )
    assert credible <= 6  # 5% of 60 is 3; the plain grid gave 14 and 16


def test_smooth_growth_does_not_pass_more_often_than_on_the_plain_grid(kink):
    """Without a bend, but with 22% growth a year: among equally short windows the last
    dates always win, because the curve is steepest there (60% of simulated series).
    The full windows stay a hurdle (0%), and the verdict is not a null either."""
    t = _months(240)
    date = float(t[-24])
    statuses = []
    for seed in range(10):
        noise = 5.0 * np.random.default_rng(seed).standard_normal(240)
        df = pd.DataFrame({"year": t, "y": 100.0 * 1.22 ** (t - t[-1]) + noise})
        statuses.append(kink(df, year=date).status)
    assert statuses.count("credible") == 0
    assert statuses.count("inconclusive") >= 5


@pytest.mark.parametrize("position", [8, 240 - 8])
def test_placebo_windows_have_as_many_dates_on_each_side_as_the_declared_one(position):
    t = _months(240)
    cutoff = float(t[position])
    bandwidth = float(np.median(np.abs(t - cutoff)))
    distance = t - cutoff
    before = np.sum((distance < 0.0) & (distance > -bandwidth))
    after = np.sum((distance >= 0.0) & (distance < bandwidth))
    assert min(before, after) == 8

    windows = runner_mod._matched_placebo_windows(np.repeat(t, 3), cutoff, bandwidth)

    assert MIN_PLACEBO_CUTOFFS <= len(windows) <= 49
    for placebo, low, high in windows:
        inside = t[(t >= low) & (t <= high)]
        assert np.sum(inside < placebo) == before
        assert np.sum(inside >= placebo) == after
        assert abs(placebo - cutoff) > 0.25 * bandwidth


@pytest.mark.parametrize(("left", "windows"), [(56, "matched"), (70, "full")])
def test_short_windows_are_used_once_the_data_end_inside_the_bandwidth(kink, left, windows):
    date = float(_months(240)[-left])  # bandwidth 64.5 and 59.5 months
    pc = kink(_series(), year=date).diagnostics["per_cutoff"]["year"]
    assert (_months(240)[-1] - date < pc["bandwidth"]) == (windows == "matched")
    assert pc["placebo_windows"] == windows


def test_a_date_with_enough_data_on_both_sides_keeps_the_plain_grid(kink):
    df = _series(bend_at=120, kink=2.0)
    date = float(_months(240)[120])
    pc = kink(df, year=date).diagnostics["per_cutoff"]["year"]

    r, y = df["year"].to_numpy(), df["y"].to_numpy()
    grid = placebo_kinks(
        y, r, runner_mod._placebo_cutoff_grid(r, date, pc["bandwidth"]), bandwidth=pc["bandwidth"]
    )
    est = regression_kink(y, r, policy_kink=1.0, cutoff=date, bandwidth=pc["bandwidth"])
    assert pc["placebo_windows"] == "full"
    assert pc["placebo_calibrated_p"] == placebo_calibrated_p(est, grid)
    assert pc["n_placebos"] == grid.n_evaluated


@pytest.mark.parametrize("rows", [1, 4])
def test_a_real_bend_shortly_before_the_end_stays_credible(kink, rows):
    date = float(_months(240)[228])
    fam = kink(_series(bend_at=228, kink=2.0, rows=rows), year=date)
    pc = fam.diagnostics["per_cutoff"]["year"]
    assert fam.status == "credible", fam.reason
    assert pc["placebo_windows"] == "matched"
    assert pc["n_placebos"] >= MIN_PLACEBO_CUTOFFS
    rankings = ("placebo_p_full_windows", "placebo_p_by_z", "placebo_p_by_size")
    assert pc["placebo_calibrated_p"] == max(pc[name] for name in rankings)
    assert all(fam.key_numbers[name] == pc[name] for name in rankings)
    note = (
        f"the data start or end inside the bandwidth of year={date:g} "
        "(228 dates before it, 12 from it on)"
    )
    assert note in pc["inference_note"]
    assert any(note in caveat for caveat in fam.diagnostics["caveats"])  # shown in the report


def test_near_the_edge_the_plain_grid_p_is_kept_beside_the_two_new_ones(kink):
    df = _series(seed=11)
    date = float(_months(240)[-8])
    pc = kink(df, year=date).diagnostics["per_cutoff"]["year"]

    r, y, bandwidth = df["year"].to_numpy(), df["y"].to_numpy(), pc["bandwidth"]
    plain = placebo_kinks(
        y, r, runner_mod._placebo_cutoff_grid(r, date, bandwidth), bandwidth=bandwidth
    )
    est = regression_kink(y, r, policy_kink=1.0, cutoff=date, bandwidth=bandwidth)
    assert pc["placebo_p_full_windows"] == placebo_calibrated_p(est, plain)
    assert pc["placebo_calibrated_p"] >= pc["placebo_p_full_windows"]
    assert pc["placebo_rejection_rate"] == plain.empirical_size


def test_missing_outcomes_at_the_end_count_as_the_end_of_the_data(kink):
    df = _series(bend_at=208, kink=2.0)
    df.loc[220:, "y"] = np.nan  # the last 20 months are not reported yet
    pc = kink(df, year=float(_months(240)[208])).diagnostics["per_cutoff"]["year"]
    assert pc["placebo_windows"] == "matched"
    assert "12 from it on" in pc["inference_note"]


def test_too_few_equally_short_windows_is_inconclusive_and_says_what_is_missing(kink):
    fam = kink(_series(44, bend_at=38, kink=2.0, rows=2), year=float(_months(44)[38]))
    pc = fam.diagnostics["per_cutoff"]["year"]
    assert pc["placebo_windows"] == "matched"
    assert pc["n_placebos"] == 18  # one short of 19
    assert fam.status == "inconclusive", fam.reason
    assert "too few placebo" in fam.reason
    assert "year: 18 with equally short windows" in fam.reason


@pytest.mark.parametrize(
    ("bend", "seed", "passes", "fails"),
    [(0.15, 4, "placebo_p_by_z", "placebo_p_by_size"),
     (0.20, 3, "placebo_p_by_size", "placebo_p_by_z")],
)
def test_standing_out_by_only_one_of_the_short_window_rankings_is_inconclusive(
    kink, bend, seed, passes, fails
):
    """Neither 'credible' nor 'null' would be right when |z| and the size of the slope
    change disagree about a date six months before the end."""
    fam = kink(
        _series(81, bend_at=75, kink=bend, growth=0.1, seed=seed), year=float(_months(81)[75])
    )
    pc = fam.diagnostics["per_cutoff"]["year"]
    assert pc[passes] <= ALPHA < pc[fails]
    assert pc["placebo_calibrated_p"] == pc[fails]
    assert fam.status == "inconclusive", fam.reason
    assert "in some of three rankings only" in fam.reason


def test_the_rankings_are_compared_after_the_correction_for_several_dates(kink):
    """0.02 by z and 0.04 by size are both below 0.05; times two dates only one is."""
    t = _months(240)
    recent = float(t[226])
    df = _series(bend_at=226, kink=0.12, growth=0.3, seed=4)
    fam = kink(df, year=(float(t[100]), recent))
    pc = fam.diagnostics["per_cutoff"][f"year={recent:g}"]
    assert (pc["placebo_p_by_z"], pc["placebo_p_by_size"]) == (0.02, 0.04)
    assert fam.status == "inconclusive", fam.reason
    assert (
        f"year={recent:g} in some of three rankings only (among equally short windows p=0.02 "
        "by z and 0.04 by the size of the slope change, among full windows 0.02 by z; times 2 "
        "for 2 dates)"
    ) in fam.reason


# ---------------------------------------------------------------- (b) several dates


def test_three_declared_dates_are_inconclusive_not_null(kink):
    """49 placebo dates bottom out at p = 0.02; Holm times three is 0.06."""
    df, t = _series(300, bend_at=150, kink=8.0), _months(300)
    one = kink(df, year=float(t[150]))
    two = kink(df, year=(float(t[150]), float(t[200])))
    three = kink(df, year=(float(t[150]), float(t[200]), float(t[100])))
    assert (one.status, two.status) == ("credible", "credible")
    assert three.status == "inconclusive", three.reason
    assert "at least 59 placebo dates" in three.reason
    assert "declare at most 2 date(s)" in three.reason
    assert three.key_numbers["min_holm_p"] == pytest.approx(0.06)


def test_two_dates_on_a_short_series_are_inconclusive_not_null(kink):
    df, t = _series(36, bend_at=18, kink=8.0, rows=2), _months(36)
    assert kink(df, year=float(t[18])).status == "credible"
    two = kink(df, year=(float(t[18]), float(t[24])))
    assert two.status == "inconclusive", two.reason
    assert "at least 39 placebo dates" in two.reason
    assert "declare at most 1 date(s), or use a longer or finer series" in two.reason


def test_a_date_that_beats_all_its_placebos_but_cannot_pass_next_to_another_is_not_null(kink):
    """Two dates need 39 placebo dates each. The recent one has 33 and a real bend:
    the other date's null must not become the verdict for both."""
    df, t = _series(81, bend_at=75, kink=2.0), _months(81)
    recent = float(t[75])
    assert kink(df, year=recent).status == "credible"
    fam = kink(df, year=(float(t[40]), recent))
    assert fam.status == "inconclusive", fam.reason
    assert (
        f"year={recent:g} only on its own (p=0.029; 33 placebo dates, 39 needed with 2 dates)"
    ) in fam.reason


# ---------------------------------------------------------------- (c) untested dates


@pytest.mark.parametrize("recent_first", [False, True])
def test_a_date_too_recent_to_test_is_named_and_not_counted(kink, recent_first):
    df, t = _series(120), _months(120)
    cuts = [float(t[70]), float(t[-2])]  # two months of data from the second date on
    fam = kink(df, year=tuple(reversed(cuts)) if recent_first else tuple(cuts))
    recent = f"year={cuts[1]:g}"
    assert fam.status == "null", fam.reason
    assert "across 1 tested cutoff(s)" in fam.reason
    assert f"not testable: {recent}" in fam.reason
    assert "insufficient residual degrees of freedom" in fam.reason
    pc = fam.diagnostics["per_cutoff"][recent]
    assert pc["p_value"] is None
    assert "insufficient residual degrees of freedom" in pc["fit_reason"]
    assert not any("equally short windows" in caveat for caveat in fam.diagnostics["caveats"])


def test_a_date_with_too_few_placebo_dates_is_named_and_not_counted(kink):
    rng = np.random.default_rng(5)
    wave = rng.integers(1, 13, 300).astype(float)  # twelve waves: at most 8 placebo dates
    df = pd.DataFrame({
        "year": _months(300), "wave": wave,
        "score": 4.0 * np.maximum(wave - 8.0, 0.0) + rng.standard_normal(300),
    })
    fam = kink(df, year=2017.0, wave=8.0)
    assert fam.status == "null", fam.reason
    assert "across 1 tested cutoff(s)" in fam.reason
    assert "not testable: wave (8 placebo dates, 19 needed)" in fam.reason


def test_a_date_that_could_not_pass_next_to_another_one_is_not_a_null_result(kink):
    """Two dates need 39 placebo dates each; the recent one has 33. It could not
    have passed, so the null verdict covers the other date only."""
    df, t = _series(81), _months(81)
    recent = float(t[75])
    fam = kink(df, year=(float(t[40]), recent))
    assert fam.status == "null", fam.reason
    assert "across 1 tested cutoff(s)" in fam.reason
    assert f"not testable: year={recent:g} (33 placebo dates, 39 needed" in fam.reason


def test_an_unusable_declared_column_is_named_as_not_tested(kink):
    fam = kink(_series(), year=float(_months(240)[120]), missing=1.0)
    assert fam.status == "null", fam.reason
    assert "not testable: missing (cutoff column 'missing' not in the dataset)" in fam.reason
