"""Topographic maps: values at MEG or EEG sensors spread over the head.

Phase 5 of the qMRI/MEG plan. Qt-free; scipy is imported on first use.

The map is Clough-Tocher interpolation (piecewise cubic, smooth: what MNE's
topomaps use by default) on a Delaunay triangulation of the sensors' 2-D
positions (``viz.data.sensors.layout_2d``: head units, the head circle at
radius 1), with a ring of points on the head circle whose values are the
inverse-distance mean of the nearest sensors, so the map fills the head
instead of stopping at the outermost sensors. Linear interpolation on the
same triangles was tried first and drew its triangles: facets in the map,
polygons for contours. What depends only on the layout (the triangulation,
the ring's neighbours) is built once (``build_grid``, 4 to 5 ms); a map is
then about 1.4 ms for 102 locations on a 128 x 128 grid (measured
2026-12-01 on TRIUX and Vectorview layouts and 60 EEG electrodes), so it can
follow the time cursor.

Planar gradiometers come in pairs at one location measuring two directions
of one field: a map of them is drawn per location, from the pair's root
mean square (:func:`gradiometer_pairs`, :func:`combine_pairs`), as MNE does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Points per side of the map's grid.
GRID = 128
#: Points on the head circle that extend the map to the head's edge.
RING_POINTS = 48
#: Sensors each ring point (and a sensor without a value) takes its value from.
RING_NEIGHBOURS = 4
#: The grid covers [-EXTENT, EXTENT] in head units (the head circle is 1).
EXTENT = 1.0


@dataclass(frozen=True, eq=False)
class TopoGrid:
    """What a map of one layout needs, worked out once."""

    names: tuple[str, ...]
    xy: np.ndarray                     # (n, 2) sensor positions, head units
    size: int
    extent: float
    inside: np.ndarray                 # (size * size,) bool: in the head circle
    targets: np.ndarray                # (inside points, 2): where the map is computed
    triangulation: object              # scipy Delaunay of the sensors and the ring
    ring_index: np.ndarray             # (RING_POINTS, k) sensors of each ring point
    ring_weight: np.ndarray            # (RING_POINTS, k)
    nearest_node: np.ndarray           # (inside points,) for points outside the hull

    def node_values(self, values) -> Optional[np.ndarray]:
        """The sensors' values with the ring's after them; a sensor without
        a value (NaN) is given its nearest sensors' mean, so it neither pulls
        the map to zero nor leaves a hole. None when no sensor has a value."""
        from scipy.spatial import cKDTree

        v = np.array(values, dtype=float)
        known = np.isfinite(v)
        if not known.any():
            return None
        if not known.all():
            k = min(RING_NEIGHBOURS, int(known.sum()))
            dist, idx = cKDTree(self.xy[known]).query(self.xy[~known], k=k)
            dist = np.asarray(dist, dtype=float).reshape(-1, k)
            idx = np.asarray(idx).reshape(-1, k)
            inv = 1.0 / np.maximum(dist, 1e-6)
            v[~known] = (inv * v[known][idx]).sum(axis=1) / inv.sum(axis=1)
        ring = (self.ring_weight * v[self.ring_index]).sum(axis=1)
        return np.concatenate([v, ring])

    def image(self, values) -> np.ndarray:
        """``values`` (one per sensor, in ``names`` order) as a
        ``(size, size)`` image, rows from the front (+y) down, NaN outside
        the head."""
        from scipy.interpolate import CloughTocher2DInterpolator

        out = np.full(self.size * self.size, np.nan)
        nodes = self.node_values(values)
        if nodes is not None:
            if self.triangulation is None:
                inside = nodes[self.nearest_node]
            else:
                inside = CloughTocher2DInterpolator(self.triangulation, nodes)(self.targets)
                missing = ~np.isfinite(inside)
                inside[missing] = nodes[self.nearest_node[missing]]
            out[self.inside] = inside
        return np.flipud(out.reshape(self.size, self.size))


def build_grid(names, xy, size: int = GRID, extent: float = EXTENT) -> TopoGrid:
    """What the maps of a layout need (``xy`` in head units)."""
    from scipy.spatial import Delaunay, cKDTree

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = xy.shape[0]
    axis = np.linspace(-extent, extent, size)
    gx, gy = np.meshgrid(axis, axis)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    inside = np.hypot(points[:, 0], points[:, 1]) <= 1.0
    targets = points[inside]
    if n == 0:
        return TopoGrid(tuple(names), xy, size, extent, np.zeros_like(inside), targets[:0],
                        None, np.zeros((RING_POINTS, 0), int), np.zeros((RING_POINTS, 0)),
                        np.zeros(0, int))
    # The ring: each point a fixed mix of its nearest sensors.
    angles = np.linspace(0.0, 2.0 * np.pi, RING_POINTS, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    k = min(RING_NEIGHBOURS, n)
    dist, idx = cKDTree(xy).query(ring, k=k)
    dist = np.asarray(dist, dtype=float).reshape(RING_POINTS, k)
    idx = np.asarray(idx).reshape(RING_POINTS, k)
    inv = 1.0 / np.maximum(dist, 1e-6)
    ring_w = inv / inv.sum(axis=1, keepdims=True)
    nodes = np.vstack([xy, ring])
    nearest = cKDTree(nodes).query(targets)[1]
    # Fewer than three sensors have nothing to triangulate: each point takes
    # its nearest node.
    triangulation = Delaunay(nodes) if n >= 3 else None
    return TopoGrid(tuple(names), xy, size, extent, inside, targets, triangulation, idx,
                    ring_w, np.asarray(nearest, dtype=int))


def gradiometer_pairs(names, xy, groups) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """Gradiometers grouped by location (``groups``: the location group of
    each, as ``Sensor.group``): the names at each location and its position
    (their mean)."""
    by_group: dict[int, list[int]] = {}
    for k, g in enumerate(groups):
        by_group.setdefault(int(g), []).append(k)
    pairs, positions = [], []
    for g, members in by_group.items():
        if g < 0:
            for k in members:          # no group: each on its own
                pairs.append((names[k],))
                positions.append(np.asarray(xy[k], dtype=float))
            continue
        pairs.append(tuple(names[k] for k in members))
        positions.append(np.mean([xy[k] for k in members], axis=0))
    return pairs, np.asarray(positions, dtype=float).reshape(-1, 2)


def combine_pairs(values: dict, pairs) -> np.ndarray:
    """One value per location: the root mean square of the pair's values
    (NaN when none of them has one)."""
    out = np.full(len(pairs), np.nan)
    for k, pair in enumerate(pairs):
        v = np.array([values.get(name, np.nan) for name in pair], dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            out[k] = float(np.sqrt(np.mean(v * v)))
    return out


#: What a sensor map can show besides the signal at the cursor: the QC
#: measures of each channel, as (key in a QC channel, title, unit, signed,
#: scale, explanation in ``qc.explain``). Signed values are drawn with a
#: diverging map around zero, the others with a sequential one.
MEASURES: tuple[tuple[str, str, str, bool, float, str], ...] = (
    ("std_z", "Level against its type", "z", True, 1.0, "meeg.level"),
    ("off_share", "Segments off", "%", False, 100.0, "plot.meeg.off"),
    ("line_db", "Line noise over its type", "dB", True, 1.0, "meeg.line_noise"),
    ("follows", "Follows its type", "", False, 1.0, "meeg.follows"),
    ("slope", "Spectral exponent", "", False, 1.0, "meeg.slope"),
    ("cardiac", "Cardiac field", "", False, 1.0, "meeg.cardiac"),
    ("snr_db", "SNR over the empty room", "dB", False, 1.0, "meeg.snr"),
    ("head_mm", "Distance to the head", "mm", False, 1.0, "meeg.head"),
)
MEASURE_KEYS = tuple(m[0] for m in MEASURES)


def measure_values(channels, names, key: str) -> np.ndarray:
    """One QC measure for each of ``names`` (a QC result's ``channels``),
    scaled for display; NaN where the channel has none."""
    meta = {m[0]: m for m in MEASURES}
    scale = meta[key][4] if key in meta else 1.0
    by_name = {c["name"]: c for c in channels}
    out = np.full(len(names), np.nan)
    for k, name in enumerate(names):
        value = (by_name.get(name) or {}).get(key)
        if value is not None and np.isfinite(value):
            out[k] = float(value) * scale
    return out


def contour_segments(image, levels) -> list[np.ndarray]:
    """Contour lines of ``image`` (NaN outside the map) at each of
    ``levels``: per level a ``(k, 4)`` array of segments ``u0, v0, u1, v1``
    in image fractions (0 to 1, columns then rows), by marching squares."""
    z = np.asarray(image, dtype=float)
    rows, cols = z.shape
    if rows < 2 or cols < 2:
        return [np.zeros((0, 4)) for _ in levels]
    a, b = z[:-1, :-1], z[:-1, 1:]          # top-left, top-right
    c, d = z[1:, 1:], z[1:, :-1]            # bottom-right, bottom-left
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    r, q = np.nonzero(ok)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    # Each edge as (value at start, value at end, start point, end point),
    # points as (column, row).
    edges = (
        (a, b, (q, r), (q + 1, r)),             # top
        (b, c, (q + 1, r), (q + 1, r + 1)),     # right
        (c, d, (q + 1, r + 1), (q, r + 1)),     # bottom
        (d, a, (q, r + 1), (q, r)),             # left
    )
    out = []
    for level in levels:
        cross, points = [], []
        for v1, v2, p1, p2 in edges:
            crosses = (v1 > level) != (v2 > level)
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(crosses, (level - v1) / (v2 - v1), 0.0)
            points.append(np.column_stack([p1[0] + t * (p2[0] - p1[0]),
                                           p1[1] + t * (p2[1] - p1[1])]))
            cross.append(crosses)
        cross = np.column_stack(cross)          # (cells, 4)
        pts = np.stack(points, axis=1)          # (cells, 4, 2)
        n = cross.sum(axis=1)
        segs = []
        two = n == 2
        if two.any():
            # The two crossed edges of each cell, in edge order.
            order = np.argsort(~cross[two], axis=1, kind="stable")[:, :2]
            chosen = np.take_along_axis(pts[two], order[:, :, None], axis=1)
            segs.append(chosen.reshape(-1, 4))
        four = n == 4
        if four.any():
            # A saddle: top with left, right with bottom.
            p = pts[four]
            segs.append(np.column_stack([p[:, 0], p[:, 3]]))
            segs.append(np.column_stack([p[:, 1], p[:, 2]]))
        lines = np.vstack(segs) if segs else np.zeros((0, 4))
        lines = lines / np.array([cols - 1, rows - 1, cols - 1, rows - 1], dtype=float)
        out.append(lines)
    return out


def symmetric_range(values) -> Optional[tuple[float, float]]:
    """``(-m, m)`` around zero for a signed map (m the largest magnitude,
    robust: the 98th percentile), None without finite values."""
    v = np.asarray(values, dtype=float)
    v = np.abs(v[np.isfinite(v)])
    if not v.size:
        return None
    m = float(np.percentile(v, 98)) or float(v.max()) or 1.0
    return -m, m


def value_range(values) -> Optional[tuple[float, float]]:
    """``(low, high)`` of a magnitude map: the 2nd and 98th percentiles."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    lo, hi = (float(x) for x in np.percentile(v, [2, 98]))
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0) * 1e-3
    return lo, hi


__all__ = ["EXTENT", "GRID", "MEASURES", "MEASURE_KEYS", "TopoGrid", "build_grid",
           "combine_pairs", "contour_segments", "gradiometer_pairs", "measure_values",
           "symmetric_range", "value_range"]
