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
    inside: np.ndarray                 # (size * size,) bool: inside the boundary
    targets: np.ndarray                # (inside points, 2): where the map is computed
    triangulation: object              # scipy Delaunay of the sensors and the ring
    ring_index: np.ndarray             # (RING_POINTS, k) sensors of each ring point
    ring_weight: np.ndarray            # (RING_POINTS, k)
    nearest_node: np.ndarray           # (inside points,) for points outside the hull
    #: The map's edge, a closed polygon (RING_POINTS, 2): the head circle,
    #: a wider circle, or the sensors' hull.
    boundary: np.ndarray = None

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


def circle(radius: float = 1.0, points: int = RING_POINTS) -> np.ndarray:
    """A circle as a closed polygon (``points`` vertices)."""
    angles = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


#: The sensors' hull is widened by this (head units) for a map with no head.
HULL_MARGIN = 0.07


def hull(xy, margin: float = HULL_MARGIN, points: int = RING_POINTS) -> np.ndarray:
    """The sensors' convex hull widened by ``margin`` with rounded corners
    (the hull of a disc of that radius around each sensor): the edge of a
    map drawn without a head, ``points`` vertices evenly spaced along it.
    Every sensor is inside with its margin; a smoothing of the plain hull
    was tried first and cut its corners inside the outermost sensors."""
    from scipy.spatial import ConvexHull

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 3:
        return circle(1.0, points)
    corners = xy[ConvexHull(xy).vertices]
    angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    disc = margin * np.column_stack([np.cos(angles), np.sin(angles)])
    cloud = (corners[:, None, :] + disc[None, :, :]).reshape(-1, 2)
    rounded = cloud[ConvexHull(cloud).vertices]
    closed = np.vstack([rounded, rounded[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    at = np.concatenate([[0.0], np.cumsum(seg)])
    wanted = np.linspace(0.0, at[-1], points, endpoint=False)
    return np.column_stack([np.interp(wanted, at, closed[:, 0]),
                            np.interp(wanted, at, closed[:, 1])])


def boundary_for(xy, outline: str) -> np.ndarray:
    """The map's edge for a layout drawn ``outline`` (``viz.data.sensors.
    OUTLINES``): the head circle when every sensor is on the head; a circle
    just beyond the outermost sensor when they are placed around it; the
    sensors' hull when there is no head."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if outline == "none":
        return hull(xy)
    if outline == "around" and len(xy):
        reach = float(np.max(np.linalg.norm(xy, axis=1)))
        return circle(max(1.0, reach * 1.05))
    return circle(1.0)


def inside_polygon(points, polygon) -> np.ndarray:
    """Which ``points`` (n, 2) are inside the closed ``polygon`` (k, 2)
    (crossing number, vectorised over the points)."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    x, y = p[:, 0][:, None], p[:, 1][:, None]
    x1, y1 = poly[:, 0][None, :], poly[:, 1][None, :]
    x2, y2 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    straddles = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return (np.sum(straddles & (x < cross_x), axis=1) % 2) == 1


def build_grid(names, xy, size: int = GRID, extent: float = EXTENT,
               boundary=None) -> TopoGrid:
    """What the maps of a layout need (``xy`` in head units). ``boundary``
    is the map's edge (a closed polygon; default the head circle); the grid
    spans it."""
    from scipy.spatial import Delaunay, cKDTree

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    n = xy.shape[0]
    ring = circle(1.0) if boundary is None else np.asarray(boundary, dtype=float).reshape(-1, 2)
    if boundary is not None:
        extent = float(np.max(np.abs(ring))) * 1.05
    axis = np.linspace(-extent, extent, size)
    gx, gy = np.meshgrid(axis, axis)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    # The image reaches a little past the edge: the painter clips it to the
    # edge itself, smoothly (an image cut at its own pixels is jagged).
    if boundary is None:
        inside = np.hypot(points[:, 0], points[:, 1]) <= 1.0
    else:
        inside = inside_polygon(points, ring * 1.04)
    targets = points[inside]
    if n == 0:
        return TopoGrid(tuple(names), xy, size, extent, np.zeros_like(inside), targets[:0],
                        None, np.zeros((len(ring), 0), int), np.zeros((len(ring), 0)),
                        np.zeros(0, int), ring)
    # The ring: each point a fixed mix of its nearest sensors.
    k = min(RING_NEIGHBOURS, n)
    dist, idx = cKDTree(xy).query(ring, k=k)
    dist = np.asarray(dist, dtype=float).reshape(len(ring), k)
    idx = np.asarray(idx).reshape(len(ring), k)
    inv = 1.0 / np.maximum(dist, 1e-6)
    ring_w = inv / inv.sum(axis=1, keepdims=True)
    nodes = np.vstack([xy, ring])
    nearest = cKDTree(nodes).query(targets)[1]
    # Fewer than three sensors have nothing to triangulate: each point takes
    # its nearest node.
    triangulation = Delaunay(nodes) if n >= 3 else None
    return TopoGrid(tuple(names), xy, size, extent, inside, targets, triangulation, idx,
                    ring_w, np.asarray(nearest, dtype=int), ring)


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


@dataclass(frozen=True)
class Measure:
    """A value a sensor map can show for each channel."""

    #: The key in a QC result's channel (``signal``: the signal at the cursor).
    key: str
    #: The purpose it serves, grouping the choices (:data:`GROUPS`).
    group: str
    #: The technical name, in the chooser and on the colour bar's caption.
    title: str
    #: Its unit; ``SIGNAL_UNIT`` is the channel type's own (fT, fT/cm, uV).
    unit: str
    #: Signed values get a range symmetric about zero.
    signed: bool
    #: Multiplies the stored value for display (a fraction as a percentage).
    scale: float
    #: Its explanation in ``bidsmgr.qc.explain``.
    explain: str


#: A measure in the channel type's own unit (converted per type).
SIGNAL_UNIT = "signal"
#: The groups, in the chooser's order.
GROUPS = ("Signal", "Amplitude", "Correlation", "Spectrum", "Physiology", "Geometry")
#: The value a map shows when it is not a QC measure.
SIGNAL = Measure("signal", "Signal", "Amplitude at the time cursor", SIGNAL_UNIT, True, 1.0,
                 "map.signal")
#: What a sensor map can show: the signal at the cursor and the QC measures of
#: each channel. A signed value keeps a range symmetric about zero.
MEASURES: tuple[Measure, ...] = (
    SIGNAL,
    Measure("std", "Amplitude", "Standard deviation (STD)", SIGNAL_UNIT, False, 1.0,
            "meeg.std"),
    Measure("ptp", "Amplitude", "Peak-to-peak amplitude (PtP)", SIGNAL_UNIT, False, 1.0,
            "meeg.ptp"),
    Measure("std_z", "Amplitude", "STD, robust z-score within the type", "z", True, 1.0,
            "meeg.level"),
    Measure("ptp_z", "Amplitude", "PtP, robust z-score within the type", "z", True, 1.0,
            "meeg.ptp_z"),
    Measure("off_share", "Amplitude", "Deviant-segment fraction", "%", False, 100.0,
            "plot.meeg.off"),
    Measure("follows", "Correlation", "Correlation with the type (PREP)", "r", False, 1.0,
            "meeg.follows"),
    Measure("line_db", "Spectrum", "Line-noise power over the type median", "dB", True, 1.0,
            "meeg.line_noise"),
    Measure("slope", "Spectrum", "Aperiodic exponent (1/f slope)", "", False, 1.0,
            "meeg.slope"),
    Measure("slope_r2", "Spectrum", "Aperiodic fit, R squared", "", False, 1.0,
            "meeg.slope_r2"),
    Measure("snr_db", "Spectrum", "SNR against the empty room", "dB", False, 1.0, "meeg.snr"),
    Measure("cardiac", "Physiology", "Cardiac artefact amplitude", "SD", False, 1.0,
            "meeg.cardiac"),
    Measure("head_mm", "Geometry", "Sensor-to-scalp distance", "mm", False, 1.0, "meeg.head"),
)
MEASURE_KEYS = tuple(m.key for m in MEASURES)
BY_KEY = {m.key: m for m in MEASURES}


def measure_values(channels, names, key: str, factor: float = 1.0) -> np.ndarray:
    """One QC measure for each of ``names`` (a QC result's ``channels``),
    scaled for display (``factor``: the channel type's unit factor, for a
    measure in the signal's own unit); NaN where the channel has none."""
    measure = BY_KEY.get(key)
    scale = measure.scale if measure is not None else 1.0
    if measure is not None and measure.unit == SIGNAL_UNIT:
        scale = float(factor)
    by_name = {c["name"]: c for c in channels}
    out = np.full(len(names), np.nan)
    for k, name in enumerate(names):
        value = (by_name.get(name) or {}).get(key)
        if value is not None and np.isfinite(value):
            out[k] = float(value) * scale
    return out


def compact_names(groups) -> list[str]:
    """Short labels for sensors drawn on a map: the prefix every name shares
    left out when it is letters (``MEG``, ``EEG ``), a suffix every name
    shares left out when it is a CTF system's number (``-4304``), and a
    gradiometer pair written once (``0122/3``). ``groups``: per location, its
    channel names."""
    import os
    import re

    flat = [n for g in groups for n in g]
    # A CTF system writes its serial number after every name
    # ("MLC11-4304"): the same for all, so it says nothing on a map.
    suffix = ""
    ends = {m.group(0) for m in (re.search(r"-\d+$", n) for n in flat) if m}
    if len(ends) == 1 and flat and all(n.endswith(next(iter(ends))) for n in flat):
        suffix = next(iter(ends))
        flat = [n[:-len(suffix)] for n in flat]
        groups = [tuple(n[:-len(suffix)] for n in g) for g in groups]
    prefix = os.path.commonprefix(flat) if len(flat) > 1 else ""
    prefix = re.match(r"[A-Za-z _-]*", prefix).group(0) if prefix else ""
    # Never the whole of a name ("Cz" and "C3" share "C"), never one letter
    # (BioSemi's "A1".."A32" would lose their bank).
    if len(prefix.strip(" _-")) < 2 or any(len(n) <= len(prefix) for n in flat):
        prefix = ""
    if prefix and not re.search(r"[0-9]", "".join(n[len(prefix):][:1] for n in flat)):
        prefix = ""

    def short(name: str) -> str:
        return name[len(prefix):].strip() if prefix else name

    out = []
    for g in groups:
        names = [short(n) for n in g]
        if len(names) == 1:
            out.append(names[0])
            continue
        stem = os.path.commonprefix(names)
        out.append("/".join([names[0]] + [n[len(stem):] or n for n in names[1:]]))
    return out


# -- sensor boxes and brain regions ------------------------------------------------


@dataclass(frozen=True)
class Box:
    """A sensor location drawn as a box: its centre and side (head units)
    and one cell per channel, ``(x0, y0, x1, y1)`` with +y the front."""

    centre: tuple[float, float]
    side: float
    channels: tuple[str, ...]
    cells: tuple[tuple[float, float, float, float], ...]


#: A box's side as a share of the distance between near locations (the
#: 15th percentile of each location's nearest: the median let the closer
#: pairs of a Neuromag layout overlap).
BOX_SHARE = 0.92
BOX_PERCENTILE = 15


def box_layout(groups, xy, side: Optional[float] = None) -> list[Box]:
    """Boxes for sensor locations: ``groups`` the channel names at each
    location (a Neuromag location: its two gradiometers, then its
    magnetometer), ``xy`` their positions. One channel fills its box; two
    share it side by side; three put the first two side by side above the
    third, as the Neuromag layout draws a location."""
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if side is None:
        if len(xy) >= 2:
            d, _ = cKDTree(xy).query(xy, k=2)
            side = BOX_SHARE * float(np.percentile(d[:, 1], BOX_PERCENTILE))
        else:
            side = 0.2
    xy = separate(xy, side * 1.06)
    h = side / 2.0
    out = []
    for names, (x, y) in zip(groups, xy):
        names = tuple(names)
        x0, x1, y0, y1 = x - h, x + h, y - h, y + h
        if len(names) == 1:
            cells = ((x0, y0, x1, y1),)
        elif len(names) == 2:
            cells = ((x0, y0, x, y1), (x, y0, x1, y1))
        elif len(names) == 3:
            cells = ((x0, y, x, y1), (x, y, x1, y1), (x0, y0, x1, y))
        else:
            step = side / len(names)
            cells = tuple((x0 + k * step, y0, x0 + (k + 1) * step, y1)
                          for k in range(len(names)))
        out.append(Box((float(x), float(y)), float(side), names, cells))
    return out


def separate(xy, side: float, rounds: int = 60) -> np.ndarray:
    """Positions moved apart until no two squares of ``side`` about them
    overlap: each overlapping pair pushed apart, half each, along the axis
    it overlaps least, so the layout keeps its shape. Layouts place a few
    locations closer than the rest (MNE's Vectorview: 9 pairs overlapped)."""
    p = np.array(xy, dtype=float).reshape(-1, 2)
    for _ in range(rounds):
        moved = False
        d = p[:, None, :] - p[None, :, :]
        overlap = side - np.abs(d)
        both = (overlap[..., 0] > 1e-9) & (overlap[..., 1] > 1e-9)
        np.fill_diagonal(both, False)
        if not both.any():
            break
        push = np.zeros_like(p)
        for i, j in zip(*np.nonzero(np.triu(both))):
            axis = int(np.argmin(overlap[i, j]))
            sign = np.sign(d[i, j, axis]) or (1.0 if i < j else -1.0)
            step = overlap[i, j, axis] / 2.0 + 1e-6
            push[i, axis] += sign * step
            push[j, axis] -= sign * step
            moved = True
        p += push
        if not moved:
            break
    return p


#: The brain regions sensors are grouped by, front to back.
LOBES = ("frontal", "central", "temporal", "parietal", "occipital")
#: MNE's Vectorview selections, as (side, lobe).
_VECTORVIEW = {"Left-frontal": ("left", "frontal"), "Right-frontal": ("right", "frontal"),
               "Left-temporal": ("left", "temporal"), "Right-temporal": ("right", "temporal"),
               "Left-parietal": ("left", "parietal"), "Right-parietal": ("right", "parietal"),
               "Left-occipital": ("left", "occipital"),
               "Right-occipital": ("right", "occipital")}
_CTF_SIDE = {"L": "left", "R": "right", "Z": "midline"}
_CTF_LOBE = {"F": "frontal", "C": "central", "T": "temporal", "P": "parietal",
             "O": "occipital"}


def _ten_twenty(name: str) -> Optional[tuple[str, str]]:
    """An EEG name of the 10-20/10-10/10-05 systems as (side, lobe)."""
    import re

    m = re.match(r"^(Fp|AF|FC|FT|TP|CP|PO|F|C|T|P|O|I|N)(z|\d+)?h?$", name.strip(),
                 re.IGNORECASE)
    if not m:
        return None
    letters, number = m.group(1).upper(), (m.group(2) or "").lower()
    lobe = {"FP": "frontal", "AF": "frontal", "F": "frontal", "N": "frontal",
            "FC": "central", "C": "central",
            "FT": "temporal", "T": "temporal", "TP": "temporal",
            "CP": "parietal", "P": "parietal",
            "PO": "occipital", "O": "occipital", "I": "occipital"}[letters]
    if number in ("", "z"):
        side = "midline"
    else:
        side = "left" if int(number) % 2 else "right"
    return side, lobe


def _by_position(x: float, y: float) -> tuple[str, str]:
    """A region from a 2-D position (head units, +y front, +x right): the
    fallback for a system whose names say nothing."""
    side = "midline" if abs(x) < 0.12 else ("left" if x < 0 else "right")
    if y > 0.35:
        lobe = "frontal"
    elif y < -0.5:
        lobe = "occipital"
    elif abs(x) > 0.6:
        lobe = "temporal"
    elif y > -0.05:
        lobe = "central"
    else:
        lobe = "parietal"
    return side, lobe


def brain_regions(names, xy=None, info=None) -> dict[str, tuple[str, str]]:
    """Each channel's brain region as ``(side, lobe)``: a Neuromag channel by
    MNE's Vectorview selections (its "Vertex" sensors central), a CTF channel
    by its name (``MLF`` left frontal, ``MZC`` midline central), an EEG
    electrode by its 10-20 name, anything else by its position (``xy``)."""
    names = list(names)
    out: dict[str, tuple[str, str]] = {}
    if info is not None:
        try:
            import mne

            # MNE's "Vertex" selection is a subset of the parietal ones: the
            # sensors over the central sulcus, central on every other
            # system (CTF's MLC/MRC, EEG's C row), so central here too, on
            # the side its parietal selection says.
            vertex = set(mne.read_vectorview_selection("Vertex", info=info))
            for selection, region in _VECTORVIEW.items():
                for n in mne.read_vectorview_selection(selection, info=info):
                    if n in names and n not in out:
                        out[n] = (region[0], "central") if n in vertex else region
        except Exception:  # noqa: BLE001 - not a Vectorview/TRIUX recording
            pass
    import re

    # A cap named in banks (BioSemi's A1..D32, A1..H32) shares names with
    # the 10-20 system by accident: its C bank is not the central row. Such
    # a cap's regions come from where its electrodes are.
    banked = sum(1 for n in names if re.fullmatch(r"[ABDEGH]\d{1,2}", n.strip()))
    for k, n in enumerate(names):
        if n in out:
            continue
        ctf = re.match(r"^M([LRZ])([FCTPO])", n)
        if ctf:
            out[n] = (_CTF_SIDE[ctf.group(1)], _CTF_LOBE[ctf.group(2)])
            continue
        word = n.split()[-1] if n.split() else n
        ten = None if (banked >= 8 and re.fullmatch(r"[A-H]\d{1,2}", word)) \
            else _ten_twenty(word)
        if ten is not None:
            out[n] = ten
        elif xy is not None and k < len(xy):
            out[n] = _by_position(float(xy[k][0]), float(xy[k][1]))
    return out


def region_title(side: str, lobe: str) -> str:
    return lobe.capitalize() if side == "midline" else f"{side.capitalize()} {lobe}"


def _ccw(polygon: np.ndarray) -> np.ndarray:
    """``polygon`` with its vertices counter-clockwise."""
    x, y = polygon[:, 0], polygon[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return polygon if area >= 0 else polygon[::-1]


def clip_convex(subject, clip) -> np.ndarray:
    """The part of the convex polygon ``subject`` inside the convex polygon
    ``clip`` (Sutherland-Hodgman): (k, 2), empty when they do not meet."""
    out = _ccw(np.asarray(subject, dtype=float).reshape(-1, 2))
    edges = _ccw(np.asarray(clip, dtype=float).reshape(-1, 2))
    for a, b in zip(edges, np.roll(edges, -1, axis=0)):
        if not len(out):
            break
        edge = b - a
        side = edge[0] * (out[:, 1] - a[1]) - edge[1] * (out[:, 0] - a[0])
        kept = []
        for k in range(len(out)):
            p, q = out[k], out[(k + 1) % len(out)]
            sp, sq = side[k], side[(k + 1) % len(out)]
            if sp >= 0:
                kept.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                kept.append(p + t * (q - p))
        out = np.asarray(kept, dtype=float).reshape(-1, 2)
    return out


def zone_cells(points, clip) -> list[np.ndarray]:
    """Each point's Voronoi cell (where the plane is nearer to it than to
    any other point), clipped to the convex polygon ``clip``: one polygon
    per point, empty where its cell misses the clip. A ring of far points
    closes the outer cells."""
    from scipy.spatial import Voronoi

    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(p):
        return []
    clip = np.asarray(clip, dtype=float).reshape(-1, 2)
    centre = p.mean(axis=0)
    reach = 10.0 * (float(np.max(np.linalg.norm(np.vstack([p, clip]) - centre, axis=1)))
                    + 1.0)
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    far = centre + reach * np.column_stack([np.cos(angles), np.sin(angles)])
    vor = Voronoi(np.vstack([p, far]))
    cells = []
    for k in range(len(p)):
        region = vor.regions[vor.point_region[k]]
        if not region or -1 in region:
            cells.append(np.zeros((0, 2)))
            continue
        poly = vor.vertices[region]
        # Ordered around the cell (a cell is convex): Qhull's order is not
        # promised.
        middle = poly.mean(axis=0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - middle[1], poly[:, 0] - middle[0]))]
        cells.append(clip_convex(poly, clip))
    return cells


def region_zones(points, keys, clip) -> dict:
    """The map divided by region: for each key (a region, ``(side, lobe)``)
    the clipped Voronoi cells of its points (``keys`` per point; None
    belongs to no zone). Together the zones tile ``clip``."""
    out: dict = {}
    for cell, key in zip(zone_cells(points, clip), keys):
        if key is not None and len(cell) >= 3:
            out.setdefault(key, []).append(cell)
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


__all__ = ["BOX_SHARE", "BY_KEY", "Box", "EXTENT", "GRID", "GROUPS", "LOBES", "HULL_MARGIN", "MEASURES", "MEASURE_KEYS",
           "Measure", "SIGNAL", "SIGNAL_UNIT", "TopoGrid", "boundary_for", "build_grid",
           "circle", "combine_pairs", "compact_names", "contour_segments", "gradiometer_pairs",
           "box_layout", "brain_regions", "hull", "inside_polygon", "measure_values",
           "clip_convex", "region_title", "region_zones", "separate", "symmetric_range",
           "value_range", "zone_cells"]
