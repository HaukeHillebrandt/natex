"""Raincloud primitive: cloud (density), box (summary) and rain (every observation)."""

import numpy as np
import pytest

from natex.report.raincloud import half_density, rain_offsets, thin

pytest.importorskip("matplotlib", reason="needs natex-discovery[plot]")

from natex.report.raincloud import raincloud, raincloud_plot  # noqa: E402


def test_density_integrates_to_one_and_stays_inside_the_data_range():
    x = np.random.default_rng(0).normal(size=400)
    grid, d = half_density(x)
    assert np.trapezoid(d, grid) == pytest.approx(1.0, abs=0.05)
    assert grid[0] >= x.min() - np.ptp(x) * 0.2 and grid[-1] <= x.max() + np.ptp(x) * 0.2


def test_the_cloud_of_a_share_stays_between_zero_and_one():
    x = np.random.default_rng(0).beta(0.5, 0.5, size=300)
    grid, _ = half_density(x, bounds=(0, 1))
    assert grid[0] >= 0 and grid[-1] <= 1


def test_a_cloud_ends_where_many_values_are_the_same():
    """A third of these people earn nothing, and nobody earns less: no cloud below zero. In a
    sample without such a pile the smallest value is only the smallest that was seen."""
    rng = np.random.default_rng(0)
    pay = np.where(rng.random(300) < 0.3, 0.0, rng.gamma(2, 3, 300))
    assert half_density(pay)[0][0] == 0 and half_density(pay)[0][-1] > pay.max()
    assert half_density(-pay)[0][-1] == 0
    assert half_density(pay[pay > 0])[0][0] < pay[pay > 0].min()


def test_no_cloud_is_invented_for_a_handful_of_values():
    assert half_density(np.array([1.0, 2.0, 3.0])) is None
    assert half_density(np.full(50, 2.0)) is None
    assert half_density(np.array([np.nan, 1.0])) is None


def test_rain_is_jittered_without_random_numbers_and_thinned_evenly():
    a, b = rain_offsets(50), rain_offsets(50)
    np.testing.assert_array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 1 and np.unique(a).size == 50
    x = np.random.default_rng(1).normal(size=5000)
    few = thin(x, 200)
    assert few.size == 200 and few.min() == x.min() and few.max() == x.max()
    assert np.median(few) == pytest.approx(np.median(x), abs=0.02)
    assert thin(x[:50], 200).size == 50


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_every_group_gets_cloud_box_and_rain(orientation):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    rng = np.random.default_rng(2)
    raincloud(ax, [rng.normal(size=80), rng.normal(3, 1, 60), np.array([1.0, np.nan])],
              labels=["before", "after", "tiny"], orientation=orientation)
    points = sum(len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_offsets")
                 and len(c.get_offsets()) > 1)
    assert points >= 140  # every observation is drawn
    names = [t.get_text() for t in (ax.get_xticklabels() if orientation == "vertical"
                                    else ax.get_yticklabels())]
    assert names == ["before", "after", "tiny"]
    plt.close(fig)


def test_the_saved_plot_marks_a_reference_value(tmp_path):
    paths = raincloud_plot([np.random.default_rng(3).normal(size=100)], labels=["placebos"],
                           mark=(4.0, "this effect"), xlabel="effect", title="How unusual?",
                           out_dir=tmp_path, stem="rain")
    assert paths.png.stat().st_size > 5000 and paths.pdf.exists()


def test_nothing_to_draw_is_an_error_not_an_empty_picture(tmp_path):
    with pytest.raises(ValueError, match="no finite"):
        raincloud_plot([np.array([np.nan])], labels=["x"], out_dir=tmp_path)
