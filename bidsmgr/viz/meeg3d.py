"""What the MEG/EEG 3-D view draws, and its camera (phase 5 of the qMRI/MEG
plan, decision D13). Qt-free and GPU-free: the OpenGL widget in
``gui/viz/meeg3d/`` only uploads and draws what this module decides, so the
geometry, the camera and picking are tested without a GPU.

Everything is in the frame :func:`viz.data.sensors.sensor_geometry` chose
(the head frame when the recording places the head: +x right, +y towards
the nose, +z up), in metres.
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


@dataclass(frozen=True, eq=False)
class Points:
    """A set of points to draw as lit spheres."""

    positions: np.ndarray                      # (n, 3) m
    names: tuple[str, ...] = ()
    radius: float = 0.004                      # m


@dataclass(frozen=True, eq=False)
class Scene3D:
    """The recording's sensors and head, ready to draw."""

    frame: str
    kind: str
    sensors: Points
    normals: np.ndarray                        # (n, 3) unit, per sensor
    head_points: Points
    landmarks: Points
    coils: Points
    #: A surface drawn as glass behind the sensors: the MEG helmet, or for
    #: EEG a head fitted to the electrodes (``surface_kind``).
    surface_vertices: Optional[np.ndarray] = None
    surface_triangles: Optional[np.ndarray] = None
    surface_kind: str = ""
    centre: np.ndarray = field(default_factory=lambda: np.zeros(3))
    #: Radius of a sphere holding everything drawn, m.
    extent: float = 0.15


def build_scene(geometry, kind: str) -> Scene3D:
    """The scene of ``kind``'s sensors (mag, grad, eeg) in ``geometry``.
    Gradiometers of one location are one sphere (named by the pair)."""
    sensors = [s for s in geometry.sensors if s.kind == kind
               and np.all(np.isfinite(s.position))]
    names: list[str] = []
    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    if kind == "grad":
        by_group: dict[int, list] = {}
        for s in sensors:
            by_group.setdefault(s.group if s.group >= 0 else -1 - len(by_group), []).append(s)
        for members in by_group.values():
            names.append("/".join(m.name for m in members))
            positions.append(np.mean([m.position for m in members], axis=0))
            normals.append(members[0].normal)
    else:
        for s in sensors:
            names.append(s.name)
            positions.append(np.asarray(s.position, dtype=float))
            normals.append(np.asarray(s.normal, dtype=float))
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    head = np.asarray(geometry.head_points, dtype=float).reshape(-1, 3)
    marks = {k: np.asarray(v, dtype=float) for k, v in (geometry.landmarks or {}).items()}
    coils = np.asarray(geometry.head_coils, dtype=float).reshape(-1, 3)
    surface_v = geometry.helmet_vertices if kind in ("mag", "grad") else None
    surface_t = geometry.helmet_triangles if kind in ("mag", "grad") else None
    surface_kind = "helmet" if surface_v is not None else ""
    if kind == "eeg" and len(pos) >= 4:
        surface_v, surface_t = head_surface(pos)
        surface_kind = "head"
    everything = [pos, head, coils] + ([np.asarray(surface_v)] if surface_v is not None else [])
    stacked = np.vstack([a for a in everything if len(a)]) if any(len(a) for a in everything) \
        else np.zeros((1, 3))
    centre = (stacked.min(axis=0) + stacked.max(axis=0)) / 2.0
    extent = float(np.max(np.linalg.norm(stacked - centre, axis=1))) or 0.15
    return Scene3D(
        frame=geometry.frame, kind=kind,
        sensors=Points(pos, tuple(names), radius=0.0045 if kind != "eeg" else 0.004),
        normals=np.asarray(normals, dtype=float).reshape(-1, 3),
        head_points=Points(head, radius=0.0015),
        landmarks=Points(np.asarray(list(marks.values())).reshape(-1, 3),
                         tuple(marks.keys()), radius=0.004),
        coils=Points(coils, tuple(f"coil {k + 1}" for k in range(len(coils))), radius=0.003),
        surface_vertices=None if surface_v is None else np.asarray(surface_v, dtype=float),
        surface_triangles=None if surface_t is None else np.asarray(surface_t, dtype=int),
        surface_kind=surface_kind, centre=centre, extent=extent)


#: Sensors each surface vertex takes its value from (inverse distance).
FIELD_NEIGHBOURS = 4


def surface_field(scene: Scene3D, values) -> Optional[np.ndarray]:
    """The sensors' ``values`` spread over the scene's surface: each vertex
    the inverse-distance mean of its nearest sensors with a value (NaN
    values left out). None without a surface or any value."""
    from scipy.spatial import cKDTree

    if scene.surface_vertices is None:
        return None
    v = np.asarray(values, dtype=float)
    known = np.isfinite(v)
    if v.size != len(scene.sensors.positions) or not known.any():
        return None
    points = scene.sensors.positions[known]
    k = min(FIELD_NEIGHBOURS, int(known.sum()))
    dist, idx = cKDTree(points).query(scene.surface_vertices, k=k)
    dist = np.asarray(dist, dtype=float).reshape(-1, k)
    idx = np.asarray(idx).reshape(-1, k)
    inv = 1.0 / np.maximum(dist, 1e-4) ** 2
    return (inv * v[known][idx]).sum(axis=1) / inv.sum(axis=1)


def head_surface(electrodes, rings: int = 24, segments: int = 48
                 ) -> tuple[np.ndarray, np.ndarray]:
    """A head for EEG electrodes to sit on: a sphere fitted to them, just
    inside them, from the top down to a little below the lowest electrode.
    Without it the electrodes float, and those whose value is near zero
    (drawn in the card's own colour) vanish."""
    from .data.sensors import _sphere_centre

    p = np.asarray(electrodes, dtype=float)
    centre = _sphere_centre(p)
    radius = float(np.median(np.linalg.norm(p - centre, axis=1))) * 0.97
    lowest = float(np.min((p - centre)[:, 2])) / radius
    bottom = np.arccos(np.clip(lowest - 0.15, -1.0, 1.0))   # polar angle of the cut
    polar = np.linspace(0.0, bottom, rings + 1)
    azimuth = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    pp, aa = np.meshgrid(polar, azimuth, indexing="ij")
    vertices = centre + radius * np.stack(
        [np.sin(pp) * np.cos(aa), np.sin(pp) * np.sin(aa), np.cos(pp)], axis=-1).reshape(-1, 3)
    triangles = []
    for i in range(rings):
        for j in range(segments):
            a = i * segments + j
            b = i * segments + (j + 1) % segments
            c = (i + 1) * segments + j
            d = (i + 1) * segments + (j + 1) % segments
            triangles += [(a, c, b), (b, c, d)]
    return vertices, np.asarray(triangles, dtype=int)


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
    """An orbit camera around the scene's centre."""

    azimuth: float = 30.0
    elevation: float = 20.0
    #: The scene's extent fills the view at zoom 1.
    zoom: float = 1.0

    def preset(self, name: str) -> None:
        self.azimuth, self.elevation = PRESETS[name]

    def orbit(self, d_azimuth: float, d_elevation: float) -> None:
        self.azimuth = (self.azimuth + d_azimuth + 180.0) % 360.0 - 180.0
        self.elevation = float(np.clip(self.elevation + d_elevation, -89.0, 89.0))

    def zoom_by(self, factor: float) -> None:
        self.zoom = float(np.clip(self.zoom * factor, 0.3, 8.0))

    def matrices(self, scene: Scene3D, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        """``(view, projection)`` for ``scene`` in a viewport of ``aspect``
        (width over height). The scene fits the narrower direction: fitted
        to the height alone, a tall narrow panel cut it at both sides."""
        half = np.radians(FOV) / 2.0
        if aspect < 1.0:
            half = np.arctan(np.tan(half) * max(aspect, 1e-3))
        distance = scene.extent / np.sin(half) / self.zoom * 1.1
        eye = eye_position(scene.centre, distance, self.azimuth, self.elevation)
        view = look_at(eye, scene.centre)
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


__all__ = ["Camera", "FOV", "PRESETS", "Points", "Scene3D", "build_scene", "eye_position",
           "head_surface", "look_at", "perspective", "pick", "project", "surface_field"]
