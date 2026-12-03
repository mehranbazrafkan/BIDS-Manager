"""Topographic maps (``viz/compute/topomap``, phase 5 and round 2): the
interpolation, gradiometer pairs, contours, the measures a map shows (grouped,
explained, amplitudes in the signal's unit), short names, the edges of the
three kinds of map, and the one colour map every value uses."""

from __future__ import annotations

import numpy as np
import pytest

from bidsmgr.viz.compute import colormaps
from bidsmgr.viz.compute.topomap import (
    BY_KEY,
    box_layout,
    brain_regions,
    region_title,
    separate,
    GROUPS,
    MEASURES,
    SIGNAL,
    SIGNAL_UNIT,
    boundary_for,
    build_grid,
    combine_pairs,
    compact_names,
    contour_segments,
    gradiometer_pairs,
    inside_polygon,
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
    keys = [m.key for m in MEASURES]
    assert len(set(keys)) == len(keys)
    from bidsmgr.qc.explain import lookup

    for m in MEASURES:
        entry = lookup(m.explain)
        assert entry is not None, f"{m.key} explained"
        assert entry.short and entry.computed and entry.reading
    assert {m.group for m in MEASURES} <= set(GROUPS), "each in a group of the chooser"
    assert MEASURES[0] is SIGNAL and SIGNAL.key == "signal"
    assert {"std", "ptp", "std_z", "ptp_z"} <= set(keys), "channel-level amplitudes"


def test_amplitudes_in_the_signals_own_unit():
    channels = [{"name": "M", "std": 2e-13, "ptp": 1e-12}]
    assert measure_values(channels, ["M"], "std", factor=1e15)[0] == pytest.approx(200.0)
    assert measure_values(channels, ["M"], "ptp", factor=1e15)[0] == pytest.approx(1000.0)
    assert BY_KEY["std"].unit == SIGNAL_UNIT and BY_KEY["std_z"].unit == "z"


def test_short_names_on_a_map():
    assert compact_names([("MEG0121",), ("MEG0131",)]) == ["0121", "0131"], \
        "the prefix every name shares left out"
    assert compact_names([("MEG0122", "MEG0123")]) == ["0122/3"], "a pair written once"
    assert compact_names([("Cz",), ("C3",), ("Fp1",)]) == ["Cz", "C3", "Fp1"], \
        "never a part of the name itself"
    assert compact_names([("A1",), ("A2",)]) == ["A1", "A2"], "a bank letter kept"
    assert compact_names([("EEG 001",), ("EEG 002",)]) == ["001", "002"]


def test_the_edge_of_each_kind_of_map():
    xy = np.array([[0.0, 0.0], [0.9, 0.0], [-0.9, 0.2], [0.1, 1.3], [0.0, -1.2]])
    inside = boundary_for(xy, "inside")
    assert np.allclose(np.linalg.norm(inside, axis=1), 1.0), "the head circle"
    around = boundary_for(xy, "around")
    reach = np.linalg.norm(xy, axis=1).max()
    assert np.allclose(np.linalg.norm(around, axis=1), reach * 1.05), \
        "just beyond the outermost sensor"
    edge = boundary_for(xy, "none")
    assert inside_polygon(xy, edge).all(), "the hull holds every sensor"
    assert not inside_polygon([[2.0, 2.0]], edge)[0]
    grid = build_grid(["a", "b", "c", "d", "e"], xy, boundary=edge)
    assert grid.boundary is edge or np.allclose(grid.boundary, edge)
    image = grid.image(np.arange(5.0))
    axis = np.linspace(-grid.extent, grid.extent, grid.size)
    gx, gy = np.meshgrid(axis, axis)
    within = inside_polygon(np.column_stack([gx.ravel(), gy.ravel()]), edge).sum()
    assert within <= np.isfinite(image).sum() <= within * 1.2, \
        "the map fills its edge (a little past it, for the painter to clip smoothly)"
    assert grid.extent >= np.max(np.abs(edge)), "the grid spans the edge"


def test_point_in_polygon():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    pts = [[0.5, 0.5], [1.5, 0.5], [-0.1, 0.2], [0.99, 0.01]]
    assert list(inside_polygon(pts, square)) == [True, False, False, True]


def test_colour_ranges():
    assert symmetric_range([-1.0, 0.5, np.nan]) == pytest.approx((-0.99, 0.99)), \
        "the 98th percentile of the magnitudes, around zero"
    assert symmetric_range([np.nan]) is None
    lo, hi = value_range(np.arange(101.0))
    assert lo == pytest.approx(2.0) and hi == pytest.approx(98.0)
    lo, hi = value_range([3.0, 3.0])
    assert hi > lo, "a flat map still has a scale"


def test_one_colour_map_for_every_value():
    table = colormaps.rdbu()
    assert table.shape == (256, 3) and table.dtype == np.uint8
    assert tuple(table[0]) == (5, 48, 97) and tuple(table[-1]) == (103, 0, 31), \
        "matplotlib's RdBu_r: dark blue to dark red"
    assert min(table[128]) > 240, "near white in the middle"
    ids = [k for k, _label in colormaps.SENSOR_MAPS]
    assert ids[0] == "rdbu" and len(set(ids)) == len(ids)
    for key in ids:
        lut = colormaps.sensor_lut(key, "#0a0e13")
        assert lut.shape == (256, 3) and lut.dtype == np.uint8, key
    assert np.array_equal(colormaps.sensor_lut("rdbu", "#000", reverse=True), table[::-1])
    assert np.array_equal(colormaps.sensor_lut("nonsense", "#000"), table), \
        "an unknown name gives the default"
    from bidsmgr.viz.scene import SensorView

    assert SensorView().colormap == ids[0]


def test_one_diverging_table_for_every_signed_map():
    table = colormaps.diverging("#0a0e13")
    assert table.shape == (256, 3) and table.dtype == np.uint8
    assert tuple(table[0]) == (59, 130, 246) and tuple(table[-1]) == (239, 68, 68)
    assert tuple(table[127]) == (10, 14, 19) == tuple(table[128]), \
        "the card's own colour where the value is zero"


def test_boxes_hold_their_channels():
    boxes = box_layout([("G1", "G2", "M"), ("A",), ("P1", "P2")],
                       [[0.0, 0.0], [0.4, 0.0], [0.0, 0.4]])
    side = boxes[0].side
    assert side == pytest.approx(0.92 * 0.4), "a share of the nearest distance"
    top_left, top_right, bottom = boxes[0].cells
    assert top_left[1] == top_right[1] == 0.0 and bottom[3] == 0.0, \
        "the gradiometers above, the magnetometer below"
    assert boxes[1].cells == ((0.4 - side / 2, -side / 2, 0.4 + side / 2, side / 2),)
    left, right = boxes[2].cells
    assert left[2] == right[0] == 0.0, "a pair side by side"


def test_brain_regions_by_system():
    assert brain_regions(["Fp1", "C4", "T7", "Pz", "O2", "AF7", "TP10"]) == {
        "Fp1": ("left", "frontal"), "C4": ("right", "central"), "T7": ("left", "temporal"),
        "Pz": ("midline", "parietal"), "O2": ("right", "occipital"),
        "AF7": ("left", "frontal"), "TP10": ("right", "temporal")}
    assert brain_regions(["MLF11-4304", "MRO22-4304", "MZC01-4304"]) == {
        "MLF11-4304": ("left", "frontal"), "MRO22-4304": ("right", "occipital"),
        "MZC01-4304": ("midline", "central")}, "CTF by its names"
    assert brain_regions(["E1", "E2"], xy=[[-0.4, 0.6], [0.0, -0.8]]) == {
        "E1": ("left", "frontal"), "E2": ("midline", "occipital")}, "else by position"
    assert region_title("left", "frontal") == "Left frontal"
    assert region_title("midline", "central") == "Central"


def test_overlapping_boxes_are_moved_apart() -> None:
    """Layouts place a few locations closer than a box (MNE's Vectorview:
    nine pairs): they are pushed apart, half each, and the rest stays."""
    side = 0.1
    xy = np.array([[0.0, 0.0], [0.05, 0.02], [0.5, 0.5], [0.52, 0.5], [0.51, 0.53],
                   [0.9, 0.1]])
    out = separate(xy, side)
    d = np.abs(out[:, None, :] - out[None, :, :])
    overlap = (d[..., 0] < side - 1e-6) & (d[..., 1] < side - 1e-6)
    np.fill_diagonal(overlap, False)
    assert not overlap.any()
    np.testing.assert_allclose(out.mean(axis=0), xy.mean(axis=0), atol=1e-9)
    np.testing.assert_allclose(out[5], xy[5]), "a box clear of the others does not move"
    apart = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2]])
    np.testing.assert_allclose(separate(apart, side), apart)


def test_region_zones_tile_the_map() -> None:
    """Round 4, request 4: brain regions as zones. Each location's Voronoi
    cell, clipped to the hull: the cells tile the hull, each location in its
    own, and a region's zone is its locations' cells."""
    from bidsmgr.viz.compute.topomap import clip_convex, hull, region_zones, zone_cells

    rng = np.random.default_rng(4)
    points = rng.uniform(-1.0, 1.0, (60, 2))
    clip = hull(points, margin=0.15)

    def area(poly) -> float:
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))

    cells = zone_cells(points, clip)
    assert len(cells) == len(points)
    assert sum(area(c) for c in cells) == pytest.approx(area(clip), rel=1e-9)
    assert all(inside_polygon(p[None], c)[0] for p, c in zip(points, cells))
    keys = [("left", "frontal") if x < 0 else ("right", "frontal") for x, _y in points]
    keys[0] = None
    zones = region_zones(points, keys, clip)
    assert set(zones) == {("left", "frontal"), ("right", "frontal")}
    assert sum(len(v) for v in zones.values()) == len(points) - 1, "None is in no zone"
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    cut = clip_convex(square, np.array([[1, -1], [3, -1], [3, 3], [1, 3]], float))
    assert area(cut) == pytest.approx(2.0)
    assert not len(clip_convex(square, square + 5.0)), "apart: nothing"


# -- round 5: names and regions ----------------------------------------------------


def test_a_ctf_systems_number_is_left_off_its_names() -> None:
    names = [("MLC11-4304",), ("MRF22-4304",), ("MZO01-4304",)]
    assert compact_names(names) == ["MLC11", "MRF22", "MZO01"]
    assert compact_names([("A-1",), ("B-2",)]) == ["A-1", "B-2"], "only a suffix all share"


def test_neuromag_vertex_sensors_are_central() -> None:
    """MNE's Vertex selection lies inside its parietal ones: the sensors
    over the central sulcus were counted parietal."""
    mne = pytest.importorskip("mne")
    vertex = mne.read_vectorview_selection("Vertex")
    names = sorted({n.replace(" ", "") for s in ("Left-parietal", "Right-parietal", "Vertex",
                                                  "Left-frontal") for n in
                    mne.read_vectorview_selection(s)})
    info = mne.create_info(names, 1000.0, "mag")
    regions = brain_regions(names, info=info)
    central = {n for n, (_side, lobe) in regions.items() if lobe == "central"}
    assert central == {n.replace(" ", "") for n in vertex}
    sides = {regions[n][0] for n in central}
    assert sides == {"left", "right"}, "each on its parietal selection's side"


def test_a_bank_named_cap_is_placed_by_position() -> None:
    """BioSemi's C bank is not the 10-20 C row: by position, not by name."""
    names = [f"{b}{k}" for b in "ABCD" for k in range(1, 33)]
    xy = np.zeros((len(names), 2))
    xy[names.index("C3")] = [0.4, 0.6]                # right front on this cap
    regions = brain_regions(names, xy)
    assert regions["C3"] == ("right", "frontal")
    assert brain_regions(["C3", "Cz", "C4"])["C3"] == ("left", "central"), "a 10-20 cap by name"
