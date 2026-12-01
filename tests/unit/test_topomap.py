"""Topographic maps (``viz/compute/topomap``, phase 5): the interpolation,
gradiometer pairs, contours, the measures a map shows, and the shared
diverging colour table."""

from __future__ import annotations

import numpy as np
import pytest

from bidsmgr.viz.compute import colormaps
from bidsmgr.viz.compute.topomap import (
    MEASURES,
    build_grid,
    combine_pairs,
    contour_segments,
    gradiometer_pairs,
    measure_values,
    symmetric_range,
    value_range,
)


def _sensors(n: int = 60, seed: int = 0) -> np.ndarray:
    """Sensors spread over the head (radius up to 0.9, as layouts are)."""
    rng = np.random.default_rng(seed)
    r = 0.9 * np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def _grid_xy(grid):
    axis = np.linspace(-grid.extent, grid.extent, grid.size)
    gx, gy = np.meshgrid(axis, axis[::-1])          # rows from the front (+y) down
    return gx, gy


class TestTheMap:
    def test_a_smooth_field_is_reproduced_inside_the_sensors(self):
        xy = _sensors()
        grid = build_grid([f"S{k}" for k in range(len(xy))], xy)
        field = lambda x, y: 0.5 * x - 0.3 * y + 0.2 * x * y  # noqa: E731
        image = grid.image(field(xy[:, 0], xy[:, 1]))
        gx, gy = _grid_xy(grid)
        centre = np.hypot(gx, gy) < 0.6
        error = np.abs(image[centre] - field(gx, gy)[centre])
        assert np.nanmedian(error) < 0.005 and np.nanmax(error) < 0.03

    def test_the_front_is_up(self):
        xy = np.array([[0.0, 0.8], [0.0, -0.8], [0.8, 0.0], [-0.8, 0.0], [0.0, 0.0]])
        image = build_grid(list("ABCDE"), xy).image([1.0, -1.0, 0.0, 0.0, 0.0])
        rows = image.shape[0]
        assert np.nanmean(image[: rows // 4]) > 0 > np.nanmean(image[-rows // 4:]), \
            "the nose's sensor (y > 0) at the top of the image"

    def test_the_whole_head_and_nothing_outside(self):
        grid = build_grid([f"S{k}" for k in range(40)], _sensors(40, 1))
        image = grid.image(np.random.default_rng(2).normal(size=40))
        gx, gy = _grid_xy(grid)
        inside = np.hypot(gx, gy) <= 1.0
        assert np.isfinite(image[inside]).all(), "filled to the head's edge"
        assert np.isnan(image[~inside]).all()

    def test_a_sensor_without_a_value_is_filled_from_its_neighbours(self):
        xy = _sensors(50, 3)
        grid = build_grid([f"S{k}" for k in range(50)], xy)
        values = np.full(50, 2.0)
        values[[4, 9]] = np.nan
        image = grid.image(values)
        assert np.allclose(image[np.isfinite(image)], 2.0), \
            "neither pulled to zero nor a hole"
        assert np.isnan(grid.image(np.full(50, np.nan))).all()

    def test_too_few_sensors_take_the_nearest(self):
        grid = build_grid(["A", "B"], [[-0.5, 0.0], [0.5, 0.0]])
        image = grid.image([1.0, 3.0])
        finite = image[np.isfinite(image)]
        assert finite.min() >= 1.0 and finite.max() <= 3.0
        assert image[64, 32] == 1.0 and image[64, 96] == 3.0, "each sensor's own side"

    def test_fast_enough_to_follow_the_cursor(self):
        import time

        grid = build_grid([f"S{k}" for k in range(102)], _sensors(102, 4))
        values = np.random.default_rng(5).normal(size=102)
        grid.image(values)
        t0 = time.perf_counter()
        for _ in range(10):
            grid.image(values)
        assert (time.perf_counter() - t0) / 10 < 0.05, "1.3 ms measured; 50 ms is a hitch"


class TestGradiometers:
    def test_pairs_by_location(self):
        names = ["MEG0112", "MEG0113", "MEG0122", "MEG0123", "MEG9999"]
        xy = np.array([[0.1, 0.1], [0.1, 0.1], [0.3, 0.1], [0.3, 0.1], [0.5, 0.5]])
        pairs, where = gradiometer_pairs(names, xy, [1, 1, 2, 2, -1])
        assert pairs == [("MEG0112", "MEG0113"), ("MEG0122", "MEG0123"), ("MEG9999",)]
        assert np.allclose(where, [[0.1, 0.1], [0.3, 0.1], [0.5, 0.5]])

    def test_root_mean_square_of_each_pair(self):
        rms = combine_pairs({"A": 3.0, "B": 4.0, "C": 2.0},
                            [("A", "B"), ("C",), ("D", "E")])
        assert rms[0] == pytest.approx(np.sqrt(12.5)) and rms[1] == 2.0
        assert np.isnan(rms[2])


def test_contours_follow_the_field():
    x = np.linspace(-1, 1, 128)
    gx, gy = np.meshgrid(x, x)
    z = gx ** 2 + gy ** 2
    z[np.hypot(gx, gy) > 1] = np.nan
    for level, segs in zip((0.25, 0.5), contour_segments(z, [0.25, 0.5])):
        assert len(segs) > 100
        u = segs[:, [0, 2]] * 2 - 1
        v = segs[:, [1, 3]] * 2 - 1
        assert np.allclose(np.hypot(u, v), np.sqrt(level), atol=1e-3)
    assert [len(s) for s in contour_segments(z, [5.0])] == [0], "a level the map never reaches"


def test_the_measures_a_map_shows():
    channels = [{"name": "A", "off_share": 0.25, "std_z": -1.5},
                {"name": "B", "off_share": None, "std_z": 2.0}]
    assert np.allclose(measure_values(channels, ["A", "B", "C"], "off_share"),
                       [25.0, np.nan, np.nan], equal_nan=True), "a share in percent"
    assert np.allclose(measure_values(channels, ["B", "A"], "std_z"), [2.0, -1.5])
    keys = [m[0] for m in MEASURES]
    assert len(set(keys)) == len(keys)
    from bidsmgr.qc.explain import lookup

    assert all(lookup(m[5]) is not None for m in MEASURES), "every measure explained"


def test_colour_ranges():
    assert symmetric_range([-1.0, 0.5, np.nan]) == pytest.approx((-0.99, 0.99)), \
        "the 98th percentile of the magnitudes, around zero"
    assert symmetric_range([np.nan]) is None
    lo, hi = value_range(np.arange(101.0))
    assert lo == pytest.approx(2.0) and hi == pytest.approx(98.0)
    lo, hi = value_range([3.0, 3.0])
    assert hi > lo, "a flat map still has a scale"


def test_one_diverging_table_for_every_signed_map():
    table = colormaps.diverging("#0a0e13")
    assert table.shape == (256, 3) and table.dtype == np.uint8
    assert tuple(table[0]) == (59, 130, 246) and tuple(table[-1]) == (239, 68, 68)
    assert tuple(table[127]) == (10, 14, 19) == tuple(table[128]), \
        "the card's own colour where the value is zero"
