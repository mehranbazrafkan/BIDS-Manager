"""What the MEG/EEG 3-D view draws, and its camera (phase 5 of the qMRI/MEG
plan, decision D13; round 2 of the sensor maps). Qt-free and GPU-free: the
OpenGL widget in ``gui/viz/meeg3d/`` only uploads and draws what this module
decides, so the geometry, the camera and picking are tested without a GPU.

Everything is in the frame :func:`viz.data.sensors.sensor_geometry` chose
(the head frame when the recording places the head: +x right, +y towards
the nose, +z up), in metres.

What is drawn:

- **MEG sensors as their coils**: a magnetometer is a square tile in the
  plane of its coil, a planar gradiometer a bar along the direction of its
  gradient, raised a little off the tile. At a Neuromag/TRIUX location
  the magnetometer and its two gradiometers make the familiar triplet: a
  square crossed by two bars at right angles. A ROUND coil (the axial
  gradiometers of CTF, KIT and 4D, their magnetometers) is a disc: MNE gives
  such a coil an arbitrary frame in its plane, so squares came out turned
  every which way (round 5). Each tile is picked on its own
  (:func:`pick_tiles`: the ray against the tile's plane).
- **EEG electrodes** (and MEG sensors without a coil frame) as spheres.
- **The helmet** MNE ships for the system, and **the head**: a smooth
  surface fitted to the digitised head points (:func:`fit_head_surface`),
  or for EEG the surface the electrodes sit on.
- **The digitised head points, the fiducials and the head coils** as small
  spheres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

#: Camera presets: (azimuth, elevation) in degrees. Azimuth 0 looks at the
#: face (the camera on +y), 90 at the right side (camera on +x).
PRESETS = {
    "front": (0.0, 0.0),
    "right": (90.0, 0.0),
    "back": (180.0, 0.0),
    "left": (-90.0, 0.0),
    "top": (0.0, 89.0),
}
#: The field of view of the perspective camera, degrees.
FOV = 30.0
#: Degrees the camera turns per pixel dragged.
DRAG_DEGREES = 0.5
#: Head points needed to fit a head surface to them.
MIN_FIT_POINTS = 30


@dataclass(frozen=True, eq=False)
class Points:
    """A set of points to draw as lit spheres."""

    positions: np.ndarray                      # (n, 3) m
    names: tuple[str, ...] = ()
    radius: float = 0.004                      # m
    #: Per point, the channel type it is (sensors drawn as dots).
    kinds: tuple[str, ...] = ()


def _no_points(radius: float = 0.004) -> Points:
    return Points(np.zeros((0, 3)), (), radius)


@dataclass(frozen=True, eq=False)
class Tiles:
    """Flat boxes, one per MEG sensor, each the half-extent vectors of its
    sides: ``u`` and ``v`` in the coil's plane, ``w`` along its normal
    (outwards, away from the head)."""

    centres: np.ndarray                        # (n, 3) m, as drawn
    u: np.ndarray                              # (n, 3)
    v: np.ndarray                              # (n, 3)
    w: np.ndarray                              # (n, 3)
    names: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()                # "mag" | "grad"
    #: Per tile, ``box`` or ``disc`` (a round coil); empty: every one a box.
    shapes: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.names)

    def is_disc(self) -> np.ndarray:
        """Which tiles are discs, as a mask."""
        if len(self.shapes) != len(self.names):
            return np.zeros(len(self.names), dtype=bool)
        return np.asarray([s == "disc" for s in self.shapes], dtype=bool)


#: MNE coil types whose coil is round: 4D/Magnes (4001-4005), CTF (5001-5004),
#: KIT/Yokogawa (6001-6002), BabyMEG and Artemis (7001-7999). Neuromag and
#: TRIUX coils (3xxx) are square; an OPM (8xxx and up) is a small cell.
ROUND_COILS = range(4001, 8000)


def is_round(coil_type: int) -> bool:
    """Whether a coil of this MNE type is round. MNE keeps a CTF channel's
    gradient compensation grade in the upper 16 bits (``5001 | 3 << 16``)."""
    return (int(coil_type) & 0xFFFF) in ROUND_COILS


def meridian_frame(position, middle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A frame at ``position`` on a dome about ``middle`` that does not
    depend on how a file wrote the coil: ``e1`` along the circle of
    latitude, ``e2`` towards the top, ``n`` outwards."""
    n = np.asarray(position, dtype=float) - np.asarray(middle, dtype=float)
    n = n / (np.linalg.norm(n) or 1.0)
    e1 = np.cross([0.0, 0.0, 1.0], n)
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.array([1.0, 0.0, 0.0])
    e1 = e1 / np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def _no_tiles() -> Tiles:
    z = np.zeros((0, 3))
    return Tiles(z, z, z, z)


@dataclass(frozen=True, eq=False)
class Mesh:
    """A surface: ``vertices`` (n, 3) m, ``triangles`` (m, 3)."""

    vertices: np.ndarray
    triangles: np.ndarray
    #: "helmet" | "head" | "scalp" (the T1w's).
    kind: str = ""


@dataclass(frozen=True, eq=False)
class Scene3D:
    """The recording's sensors and head, ready to draw."""

    frame: str
    #: The channel type the map colours.
    kind: str
    #: Spheres: EEG electrodes, and MEG sensors without a coil frame.
    sensors: Points
    #: MEG sensors drawn as their coils.
    tiles: Tiles
    head_points: Points
    landmarks: Points
    coils: Points
    helmet: Optional[Mesh] = None
    #: The head: fitted to the digitised points, or for EEG the surface the
    #: electrodes sit on.
    head: Optional[Mesh] = None
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: Radius of a sphere holding everything drawn, m.
    extent: float = 0.15
    #: The typical distance between neighbouring sensor locations, m.
    spacing: float = 0.03

    @property
    def items(self) -> tuple[str, ...]:
        """Every sensor drawn, spheres then tiles: one colour each."""
        return tuple(self.sensors.names) + tuple(self.tiles.names)

    @property
    def item_kinds(self) -> tuple[str, ...]:
        """The channel type of each of :attr:`items`."""
        spheres = tuple(self.sensors.kinds) or (self.kind,) * len(self.sensors.names)
        return spheres + tuple(self.tiles.kinds)

    @property
    def item_positions(self) -> np.ndarray:
        return np.vstack([self.sensors.positions.reshape(-1, 3),
                          self.tiles.centres.reshape(-1, 3)])

    @property
    def field_surface(self) -> Optional[Mesh]:
        """The surface the mapped values are painted on: the helmet for MEG,
        the head for EEG."""
        return self.head if self.kind == "eeg" else self.helmet


#: Tile sizes as shares of the spacing between locations: a magnetometer's
#: half side, a gradiometer bar's half length and half width, the half
#: thickness, and how far a gradiometer is raised off the magnetometer.
MAG_HALF = 0.36
GRAD_HALF_LENGTH = 0.30
GRAD_HALF_WIDTH = 0.05
HALF_THICKNESS = 0.04
GRAD_RAISE = 0.08
#: A round coil's radius, as a share of the spacing (a CTF coil is 18 mm
#: across with 29 mm between neighbours).
DISC_RADIUS = 0.36


def location_spacing(positions) -> float:
    """The median distance from each sensor location to its nearest
    neighbour (locations shared by several coils counted once)."""
    from scipy.spatial import cKDTree

    p = np.unique(np.round(np.asarray(positions, dtype=float).reshape(-1, 3), 4), axis=0)
    if len(p) < 2:
        return 0.03
    d, _ = cKDTree(p).query(p, k=2)
    return float(np.median(d[:, 1])) or 0.03


#: How MEG sensors are drawn: ``tiles`` (each location's magnetometer a
#: square crossed by its two gradiometers' bars, the coils' own shapes as MNE
#: draws them), ``squares`` (each coil its own square, a location's two
#: gradiometers side by side above its magnetometer, as the Neuromag layout
#: draws them), ``dots`` (one sphere per coil, as Brainstorm does).
STYLES = ("tiles", "squares", "dots")


def build_scene(geometry, kind: str, *, style: str = "tiles") -> Scene3D:
    """The scene of ``kind``'s sensors in ``geometry``: ``mag``, ``grad``,
    ``eeg``, or ``meg`` (every MEG coil: magnetometers and gradiometers),
    MEG coils drawn in ``style`` (:data:`STYLES`); EEG electrodes are always
    spheres."""
    from .data.sensors import _sphere_centre

    meg = kind in ("mag", "grad", "meg")
    kinds = ("mag", "grad") if kind == "meg" else (kind,)
    chosen = [s for s in geometry.sensors if s.kind in kinds
              and np.all(np.isfinite(s.position))]
    head = np.asarray(geometry.head_points, dtype=float).reshape(-1, 3)
    marks = {k: np.asarray(v, dtype=float) for k, v in (geometry.landmarks or {}).items()}
    landmark_points = np.asarray(list(marks.values()), dtype=float).reshape(-1, 3)
    coils = np.asarray(geometry.head_coils, dtype=float).reshape(-1, 3)

    spacing = location_spacing([s.position for s in chosen]) if chosen else 0.03
    tiles = _no_tiles()
    sphere_names, sphere_pos, sphere_kinds = [], [], []
    radius = 0.004 if kind == "eeg" else 0.0045
    if meg and chosen:
        middle = _sphere_centre(np.asarray([s.position for s in chosen]))
        if style == "tiles":
            framed = [s for s in chosen if np.any(s.ex) and np.any(s.ey)]
            tiles = _coil_tiles(framed, spacing, middle)
            for s in chosen:
                if not (np.any(s.ex) and np.any(s.ey)):
                    sphere_names.append(s.name)
                    sphere_pos.append(np.asarray(s.position, dtype=float))
                    sphere_kinds.append(s.kind)
        else:
            placed = _arranged(chosen, spacing, middle)
            if style == "squares":
                tiles = Tiles(np.asarray([c for c, *_r in placed]),
                              np.asarray([e1 * h for _c, e1, _e2, _n, h, _s in placed]),
                              np.asarray([e2 * h for _c, _e1, e2, _n, h, _s in placed]),
                              np.asarray([n * HALF_THICKNESS * spacing
                                          for _c, _e1, _e2, n, _h, _s in placed]),
                              tuple(s.name for *_r, s in placed),
                              tuple(s.kind for *_r, s in placed))
            else:
                sphere_pos = [c for c, *_r in placed]
                sphere_names = [s.name for *_r, s in placed]
                sphere_kinds = [s.kind for *_r, s in placed]
                radius = min(float(np.median([h for *_r, h, _s in placed])) * 0.85,
                             0.16 * spacing)
    else:
        for s in chosen:
            sphere_names.append(s.name)
            sphere_pos.append(np.asarray(s.position, dtype=float))
            sphere_kinds.append(s.kind)
    spheres = Points(np.asarray(sphere_pos, dtype=float).reshape(-1, 3), tuple(sphere_names),
                     radius=radius, kinds=tuple(sphere_kinds))

    helmet = None
    if meg and geometry.helmet_vertices is not None:
        helmet = Mesh(np.asarray(geometry.helmet_vertices, dtype=float),
                      np.asarray(geometry.helmet_triangles, dtype=int), "helmet")
    # The head: fitted to what was digitised on the scalp (for EEG the
    # electrodes are on it too); EEG with too few points sits on a sphere.
    on_scalp = [head, landmark_points]
    if kind == "eeg":
        on_scalp.append(spheres.positions)
    scalp_points = np.vstack([a for a in on_scalp if len(a)]) if any(len(a) for a in on_scalp) \
        else np.zeros((0, 3))
    head_mesh = None
    if geometry.frame == "head" and len(scalp_points) >= MIN_FIT_POINTS:
        head_mesh = fit_head_surface(scalp_points)
    elif kind == "eeg" and len(spheres.positions) >= 4:
        v, t = head_surface(spheres.positions)
        head_mesh = Mesh(v, t, "head")

    everything = [spheres.positions, tiles.centres, head, coils]
    for mesh in (helmet, head_mesh):
        if mesh is not None:
            everything.append(mesh.vertices)
    stacked = np.vstack([a for a in everything if len(a)]) if any(len(a) for a in everything) \
        else np.zeros((1, 3))
    centre = (stacked.min(axis=0) + stacked.max(axis=0)) / 2.0
    extent = float(np.max(np.linalg.norm(stacked - centre, axis=1))) or 0.15
    return Scene3D(
        frame=geometry.frame, kind=kind, sensors=spheres, tiles=tiles,
        head_points=Points(head, radius=0.0015),
        landmarks=Points(landmark_points, tuple(marks.keys()), radius=0.004),
        coils=Points(coils, tuple(f"HPI coil {k + 1}" for k in range(len(coils))),
                     radius=0.003),
        helmet=helmet, head=head_mesh, centre=centre, extent=extent, spacing=spacing)


def _frame(sensors, middle) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A location's own frame: the magnetometer's coil axes (else the first
    framed coil's), else any frame about the outward direction; the normal
    points away from the head."""
    p = np.mean([s.position for s in sensors], axis=0)
    framed = sorted((s for s in sensors if np.any(s.ex) and np.any(s.ey)
                     and not is_round(s.coil_type)),
                    key=lambda s: s.kind != "mag")
    if framed:
        e1, e2 = np.asarray(framed[0].ex, float), np.asarray(framed[0].ey, float)
        n = np.cross(e1, e2)
    else:
        n = p - middle
        e1 = np.cross([0.0, 0.0, 1.0], n)
        if np.linalg.norm(e1) < 1e-9:
            e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.cross(n, e1)
    n = n / (np.linalg.norm(n) or 1.0)
    if np.dot(n, p - middle) < 0:
        n = -n
    e1 = e1 / (np.linalg.norm(e1) or 1.0)
    e2 = np.cross(n, e1)
    return e1, e2, n


def _arranged(sensors, spacing: float, middle) -> list[tuple]:
    """Each coil's place when a location's coils are drawn apart: per coil
    ``(centre, e1, e2, normal, half side, sensor)``. A location holding two
    gradiometers and a magnetometer puts the gradiometers side by side above
    the magnetometer (the Neuromag layout's arrangement); two coils side by
    side; one alone, larger."""
    groups: dict = {}
    for s in sensors:
        key = s.group if s.group >= 0 else ("alone", s.name)
        groups.setdefault(key, []).append(s)
    d = float(spacing)
    out = []
    for members in groups.values():
        members = sorted(members, key=lambda s: (s.kind != "grad", s.name))
        e1, e2, n = _frame(members, middle)
        p = np.mean([s.position for s in members], axis=0)
        m = len(members)
        if m == 1:
            places, half = [(0.0, 0.0)], 0.30
        elif m == 2:
            places, half = [(-0.19, 0.0), (0.19, 0.0)], 0.16
        elif m == 3:
            places, half = [(-0.19, 0.17), (0.19, 0.17), (0.0, -0.19)], 0.15
        else:
            step = 0.8 / m
            places, half = [((k - (m - 1) / 2.0) * step, 0.0) for k in range(m)], step * 0.42
        for (a, b), s in zip(places, members):
            centre = p + e1 * (a * d) + e2 * (b * d)
            out.append((centre, e1, e2, n, half * d, s))
    return out


def _coil_tiles(sensors, spacing: float, middle) -> Tiles:
    """The coils of ``sensors`` (each with a coil frame) as tiles. Coils
    sharing a location stack outwards: the magnetometer on the helmet side,
    then each gradiometer a little higher, so all of them show."""
    centres, us, vs, ws, names, kinds, shapes = [], [], [], [], [], [], []
    raised: dict[int, int] = {}
    d = float(spacing)
    for s in sensors:
        p = np.asarray(s.position, dtype=float)
        n = np.cross(s.ex, s.ey)
        n = n / (np.linalg.norm(n) or 1.0)
        if np.dot(n, p - middle) < 0:
            n = -n
        w = n * HALF_THICKNESS * d
        if is_round(s.coil_type):
            # A disc in the coil's plane; its in-plane axes along the
            # helmet's meridians (the file's are arbitrary).
            e1 = np.cross([0.0, 0.0, 1.0], n)
            if np.linalg.norm(e1) < 1e-9:
                e1 = np.array([1.0, 0.0, 0.0])
            e1 = e1 / np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            centres.append(p)
            us.append(e1 * DISC_RADIUS * d)
            vs.append(e2 * DISC_RADIUS * d)
            ws.append(w)
            names.append(s.name)
            kinds.append(s.kind)
            shapes.append("disc")
            continue
        if s.kind == "grad":
            k = raised.get(s.group, 0)
            raised[s.group] = k + 1
            centre = p + n * d * (GRAD_RAISE + 0.02 * k)
            u = np.asarray(s.ex, dtype=float) * GRAD_HALF_LENGTH * d
            v = np.asarray(s.ey, dtype=float) * GRAD_HALF_WIDTH * d
        else:
            centre = p
            u = np.asarray(s.ex, dtype=float) * MAG_HALF * d
            v = np.asarray(s.ey, dtype=float) * MAG_HALF * d
        centres.append(centre)
        us.append(u)
        vs.append(v)
        ws.append(w)
        names.append(s.name)
        kinds.append(s.kind)
        shapes.append("box")
    if not names:
        return _no_tiles()
    return Tiles(np.asarray(centres), np.asarray(us), np.asarray(vs), np.asarray(ws),
                 tuple(names), tuple(kinds), tuple(shapes))


#: Sensors each surface vertex takes its value from.
FIELD_NEIGHBOURS = 8
#: The width of each sensor's pull on the surface, as a share of the spacing
#: between sensors (Gaussian weights: smooth, no bullseye at a sensor, which
#: inverse-distance weights drew).
FIELD_WIDTH = 0.7


class FieldSpread:
    """How sensors at fixed ``positions`` spread their values over ``mesh``:
    each vertex's nearest sensors and Gaussian weights (their width a share
    of the sensors' spacing, relative to the nearest, so a vertex far from
    every sensor still takes a mean), worked out once; :meth:`spread` then
    costs a weighted sum, so the field can follow the time cursor."""

    def __init__(self, mesh: Mesh, positions) -> None:
        from scipy.spatial import cKDTree

        p = np.asarray(positions, dtype=float).reshape(-1, 3)
        self.count = len(p)
        k = min(FIELD_NEIGHBOURS, len(p))
        width = FIELD_WIDTH * location_spacing(p)
        dist, idx = cKDTree(p).query(mesh.vertices, k=k)
        dist = np.asarray(dist, dtype=float).reshape(-1, k)
        self.index = np.asarray(idx).reshape(-1, k)
        self.weights = np.maximum(
            np.exp(-((dist - dist[:, :1]) / width) ** 2 - (dist[:, :1] / (4 * width)) ** 2),
            1e-12)

    def spread(self, values) -> Optional[np.ndarray]:
        """The field at each vertex; a sensor without a value (NaN) is left
        out of its neighbours' means. None when no sensor has one."""
        v = np.asarray(values, dtype=float)
        if v.size != self.count or not np.isfinite(v).any():
            return None
        near = v[self.index]
        known = np.isfinite(near)
        w = np.where(known, self.weights, 0.0)
        total = w.sum(axis=1)
        out = (w * np.where(known, near, 0.0)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            field = out / total
        # A vertex whose neighbours all lack a value: the mean of the rest.
        missing = total <= 0
        if missing.any():
            field[missing] = float(np.nanmean(v))
        return field


def surface_field(mesh: Optional[Mesh], positions, values) -> Optional[np.ndarray]:
    """The values at ``positions`` spread over ``mesh`` (:class:`FieldSpread`,
    built for this one call). None without a mesh or any value."""
    v = np.asarray(values, dtype=float)
    if mesh is None or v.size != len(np.asarray(positions).reshape(-1, 3)) \
            or not np.isfinite(v).any():
        return None
    known = np.isfinite(v)
    return FieldSpread(mesh, np.asarray(positions, dtype=float).reshape(-1, 3)[known]).spread(
        v[known])


# -- surfaces --------------------------------------------------------------------


def cap_directions(polar_max: float, rings: int, segments: int) -> np.ndarray:
    """Unit directions of a cap from the top (+z) down to the polar angle
    ``polar_max`` (radians): ``rings + 1`` rings of ``segments``, ring by ring."""
    polar = np.linspace(0.0, polar_max, rings + 1)
    azimuth = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    pp, aa = np.meshgrid(polar, azimuth, indexing="ij")
    return np.stack([np.sin(pp) * np.cos(aa), np.sin(pp) * np.sin(aa), np.cos(pp)],
                    axis=-1).reshape(-1, 3)


def cap_triangles(rings: int, segments: int) -> np.ndarray:
    """The triangles joining the vertices of :func:`cap_directions`."""
    i, j = np.meshgrid(np.arange(rings), np.arange(segments), indexing="ij")
    a = i * segments + j
    b = i * segments + (j + 1) % segments
    c = (i + 1) * segments + j
    d = (i + 1) * segments + (j + 1) % segments
    return np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3),
                           np.stack([b, c, d], -1).reshape(-1, 3)])


def cap_mesh(centre, radius, polar_max: float, rings: int, segments: int
             ) -> tuple[np.ndarray, np.ndarray]:
    """A surface around ``centre`` from the top (+z) down to the polar angle
    ``polar_max`` (radians): ``radius(directions) -> radii`` for (k, 3) unit
    directions, an array of one radius per direction, or one number."""
    directions = cap_directions(polar_max, rings, segments)
    if callable(radius):
        r = radius(directions)
    else:
        r = np.broadcast_to(np.asarray(radius, dtype=float), (len(directions),))
    vertices = np.asarray(centre, dtype=float) + directions * np.asarray(r)[:, None]
    return vertices, cap_triangles(rings, segments)


def vertex_normals(vertices, triangles) -> np.ndarray:
    """Per-vertex unit normals: the area-weighted mean of the faces'."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles, dtype=int)
    faces = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    normals = np.zeros_like(v)
    for k in range(3):
        np.add.at(normals, t[:, k], faces)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return normals / length


def head_surface(electrodes, rings: int = 24, segments: int = 48
                 ) -> tuple[np.ndarray, np.ndarray]:
    """A head for EEG electrodes to sit on when too few are placed to fit
    one: a sphere fitted to them, just inside them, from the top down to a
    little below the lowest electrode. Without it the electrodes float, and
    those whose value is near zero vanish."""
    from .data.sensors import _sphere_centre

    p = np.asarray(electrodes, dtype=float)
    centre = _sphere_centre(p)
    radius = float(np.median(np.linalg.norm(p - centre, axis=1))) * 0.97
    lowest = float(np.min((p - centre)[:, 2])) / radius
    bottom = float(np.arccos(np.clip(lowest - 0.15, -1.0, 1.0)))
    return cap_mesh(centre, radius, bottom, rings, segments)


#: The smoothness of a fitted head: the width (radians) of each point's pull
#: on the surface, and how much the fit gives way to the points' noise.
FIT_WIDTH = 0.36
FIT_SMOOTHING = 0.6
#: Points closer than this (m) are averaged before the fit, so a dense
#: digitisation costs no more than a sparse one.
FIT_THIN = 0.006


def fit_head_surface(points, rings: int = 40, segments: int = 80) -> Mesh:
    """A smooth head through digitised scalp points: in directions from the
    centre of their sphere, the radius is the sphere's plus a smooth
    correction fitted to the points (Gaussian kernels on the sphere,
    regularised, so a region with no points stays on the sphere). Cut a
    little below the lowest point. A head is star-shaped about its centre,
    so one radius per direction describes it."""
    from .data.sensors import _sphere_centre

    p = _thin(np.asarray(points, dtype=float).reshape(-1, 3), FIT_THIN)
    centre = _sphere_centre(p)
    d = p - centre
    r = np.linalg.norm(d, axis=1)
    keep = r > 1e-6
    d, r = d[keep], r[keep]
    u = d / r[:, None]
    r0 = float(np.median(r))
    width2 = FIT_WIDTH ** 2
    gram = np.exp((u @ u.T - 1.0) / width2)
    weights = np.linalg.solve(gram + FIT_SMOOTHING * np.eye(len(u)), r - r0)

    def radius(directions: np.ndarray) -> np.ndarray:
        return r0 + np.exp((directions @ u.T - 1.0) / width2) @ weights

    polar = np.arccos(np.clip(u[:, 2], -1.0, 1.0))
    bottom = float(np.clip(np.percentile(polar, 99) + 0.12, 1.2, 2.3))
    vertices, triangles = cap_mesh(centre, radius, bottom, rings, segments)
    return Mesh(vertices, triangles, "head")


def _thin(points: np.ndarray, cell: float) -> np.ndarray:
    """``points`` averaged per cube of side ``cell``."""
    if len(points) < 2:
        return points
    keys = np.floor(points / cell).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((inverse.max() + 1, 3))
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse)
    return sums / counts[:, None]


# -- the camera ----------------------------------------------------------------


def eye_position(centre, distance: float, azimuth: float, elevation: float) -> np.ndarray:
    """Where the camera is: ``distance`` from ``centre``, around the head
    by ``azimuth`` (0 in front, on +y; 90 on the right, +x) and above it by
    ``elevation`` (degrees)."""
    a, e = np.radians(azimuth), np.radians(elevation)
    direction = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])
    return np.asarray(centre, dtype=float) + distance * direction


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The 4 x 4 view matrix (column vectors, OpenGL convention)."""
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    f = target - eye
    f /= np.linalg.norm(f)
    u = np.asarray(up, dtype=float)
    if abs(float(np.dot(f, u))) > 0.999:        # looking straight down: any other up
        u = np.array([0.0, 1.0, 0.0])
    s = np.cross(f, u)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov: float, aspect: float, near: float, far: float) -> np.ndarray:
    """The 4 x 4 projection matrix (OpenGL convention)."""
    t = 1.0 / np.tan(np.radians(fov) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = t / max(aspect, 1e-6)
    m[1, 1] = t
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


@dataclass
class Camera:
    """An orbit camera around the scene's centre, moved off it by ``pan``."""

    azimuth: float = 30.0
    elevation: float = 20.0
    #: The scene's extent fills the view at zoom 1.
    zoom: float = 1.0
    #: Where the camera looks, from the scene's centre (m, in the scene's
    #: frame): a pan (round 5).
    pan: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def target(self, scene: "Scene3D") -> np.ndarray:
        return np.asarray(scene.centre, dtype=float) + np.asarray(self.pan, dtype=float)

    def pan_pixels(self, dx: float, dy: float, scene: "Scene3D", width: int,
                   height: int) -> None:
        """A pan of ``dx``, ``dy`` pixels (right, down): the scene moves with
        the hand, at the depth of what the camera looks at."""
        aspect = width / max(height, 1)
        distance = self.distance(scene, aspect)
        view = look_at(eye_position(self.target(scene), distance, self.azimuth,
                                    self.elevation), self.target(scene))
        right, up = view[0, :3], view[1, :3]
        per_pixel = 2.0 * distance * np.tan(np.radians(FOV) / 2.0) / max(height, 1)
        shift = (-right * dx + up * dy) * per_pixel
        # Never so far that the scene leaves the view for good.
        new = np.asarray(self.pan, dtype=float) + shift
        reach = 1.5 * float(scene.extent)
        length = float(np.linalg.norm(new))
        if length > reach:
            new *= reach / length
        self.pan = tuple(float(v) for v in new)

    def reset(self) -> None:
        """Turn, zoom and pan back to where a view starts."""
        fresh = Camera()
        self.azimuth, self.elevation, self.zoom, self.pan = (
            fresh.azimuth, fresh.elevation, fresh.zoom, fresh.pan)

    def preset(self, name: str) -> None:
        self.azimuth, self.elevation = PRESETS[name]

    def orbit(self, d_azimuth: float, d_elevation: float) -> None:
        self.azimuth = (self.azimuth + d_azimuth + 180.0) % 360.0 - 180.0
        self.elevation = float(np.clip(self.elevation + d_elevation, -89.0, 89.0))

    def drag(self, dx: float, dy: float) -> None:
        """A drag of ``dx``, ``dy`` pixels (right, down): the scene turns
        with the hand, so what is under the pointer follows it (a drag to
        the right turns the face to the right; down tips the top towards
        the viewer)."""
        self.orbit(dx * DRAG_DEGREES, dy * DRAG_DEGREES)

    def zoom_by(self, factor: float) -> None:
        self.zoom = float(np.clip(self.zoom * factor, 0.3, 8.0))

    def distance(self, scene: Scene3D, aspect: float) -> float:
        half = np.radians(FOV) / 2.0
        if aspect < 1.0:
            half = np.arctan(np.tan(half) * max(aspect, 1e-3))
        return float(scene.extent / np.sin(half) / self.zoom * 1.1)

    def matrices(self, scene: Scene3D, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """``(view, projection)`` for ``scene`` in a viewport of ``aspect``
        (width over height). The scene fits the narrower direction: fitted
        to the height alone, a tall narrow panel cut it at both sides."""
        distance = self.distance(scene, aspect)
        target = self.target(scene)
        eye = eye_position(target, distance, self.azimuth, self.elevation)
        view = look_at(eye, target)
        near = max(distance - 2.0 * scene.extent, distance * 0.05)
        far = distance + 2.0 * scene.extent
        return view, perspective(FOV, aspect, near, far)


def project(points, view: np.ndarray, projection: np.ndarray, width: int,
            height: int) -> tuple[np.ndarray, np.ndarray]:
    """``points`` (n, 3) to pixels ``(n, 2)`` (y down, as a widget) and
    their depth (n,) in normalised device units (smaller is nearer)."""
    p = np.c_[np.asarray(points, dtype=float).reshape(-1, 3), np.ones(len(points))]
    clip = (projection @ view @ p.T).T
    w = clip[:, 3:4]
    w[w == 0] = 1e-9
    ndc = clip[:, :3] / w
    px = np.c_[(ndc[:, 0] + 1.0) / 2.0 * width, (1.0 - ndc[:, 1]) / 2.0 * height]
    return px, ndc[:, 2]


def pick(points, view, projection, width: int, height: int, x: float, y: float,
         radius_px: float) -> Optional[int]:
    """The nearest point to the viewer within ``radius_px`` of ``(x, y)``,
    or None."""
    if not len(points):
        return None
    px, depth = project(points, view, projection, width, height)
    d = np.hypot(px[:, 0] - x, px[:, 1] - y)
    near = np.flatnonzero(d <= radius_px)
    if not near.size:
        return None
    return int(near[np.argmin(depth[near])])


def ray(view, projection, width: int, height: int, x: float, y: float
        ) -> tuple[np.ndarray, np.ndarray]:
    """The ray through pixel ``(x, y)``: its origin (on the near plane) and
    unit direction, in the scene's frame."""
    inverse = np.linalg.inv(projection @ view)
    ndc_x = 2.0 * x / max(width, 1) - 1.0
    ndc_y = 1.0 - 2.0 * y / max(height, 1)
    ends = []
    for z in (-1.0, 1.0):
        p = inverse @ np.array([ndc_x, ndc_y, z, 1.0])
        ends.append(p[:3] / p[3])
    direction = ends[1] - ends[0]
    return ends[0], direction / (np.linalg.norm(direction) or 1.0)


def pick_tiles(tiles: Tiles, view, projection, width: int, height: int, x: float,
               y: float, slack: float = 0.0) -> tuple[Optional[int], float]:
    """The tile under pixel ``(x, y)`` nearest the viewer, and how far along
    the ray it is (inf for none). A tile is hit where the ray crosses its
    plane inside its sides, widened by ``slack`` (m) so a thin bar can be hit."""
    if not len(tiles):
        return None, float("inf")
    origin, direction = ray(view, projection, width, height, x, y)
    c, u, v = tiles.centres, tiles.u, tiles.v
    # The face nearer the viewer is the plane raised by the half thickness.
    n = np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    denom = n @ direction
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.einsum("ij,ij->i", c - origin, n) / denom
    hit_at = origin + t[:, None] * direction
    rel = hit_at - c
    lu = np.linalg.norm(u, axis=1)
    lv = np.linalg.norm(v, axis=1)
    a = np.abs(np.einsum("ij,ij->i", rel, u)) / np.maximum(lu, 1e-12)
    b = np.abs(np.einsum("ij,ij->i", rel, v)) / np.maximum(lv, 1e-12)
    inside = (a <= lu + slack) & (b <= lv + slack)
    disc = tiles.is_disc()
    if disc.any():
        inside[disc] = (np.hypot(a[disc], b[disc]) <= lu[disc] + slack)
    hit = np.isfinite(t) & (t > 0) & inside
    if not hit.any():
        return None, float("inf")
    k = int(np.flatnonzero(hit)[np.argmin(t[hit])])
    return k, float(t[k])


def pick_item(scene: Scene3D, view, projection, width: int, height: int, x: float,
              y: float, radius_px: float) -> Optional[int]:
    """The sensor under pixel ``(x, y)``, as an index into ``scene.items``
    (spheres first, then tiles): the nearer of a sphere within ``radius_px``
    and a tile under the pointer."""
    sphere = pick(scene.sensors.positions, view, projection, width, height, x, y, radius_px)
    tile, t_tile = pick_tiles(scene.tiles, view, projection, width, height, x, y,
                              slack=scene.spacing * 0.06)
    if sphere is None:
        return None if tile is None else len(scene.sensors.names) + tile
    if tile is None:
        return sphere
    origin, _direction = ray(view, projection, width, height, x, y)
    t_sphere = float(np.linalg.norm(scene.sensors.positions[sphere] - origin))
    return sphere if t_sphere <= t_tile else len(scene.sensors.names) + tile


def pick_surface(mesh: Mesh, view, projection, width: int, height: int, x: float,
                 y: float) -> Optional[np.ndarray]:
    """Where the ray through pixel ``(x, y)`` first meets ``mesh`` (the
    point, in the scene's frame), or None (Moeller-Trumbore, vectorised over
    the triangles)."""
    origin, direction = ray(view, projection, width, height, x, y)
    v = np.asarray(mesh.vertices, dtype=float)
    t_idx = np.asarray(mesh.triangles, dtype=int)
    v0, v1, v2 = v[t_idx[:, 0]], v[t_idx[:, 1]], v[t_idx[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - v0
    a = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    b = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (a >= 0) & (b >= 0) & (a + b <= 1) & (t > 0)
    if not hit.any():
        return None
    k = int(np.flatnonzero(hit)[np.argmin(t[hit])])
    return origin + t[k] * direction


__all__ = ["Camera", "DISC_RADIUS", "DRAG_DEGREES", "FOV", "FieldSpread", "MIN_FIT_POINTS",
           "Mesh", "PRESETS", "Points", "ROUND_COILS", "STYLES", "is_round", "meridian_frame",
           "Scene3D", "Tiles", "build_scene", "cap_directions", "cap_mesh", "cap_triangles",
           "eye_position", "fit_head_surface", "head_surface", "location_spacing", "look_at",
           "perspective", "pick", "pick_item", "pick_surface", "pick_tiles", "project", "ray",
           "surface_field", "vertex_normals"]
