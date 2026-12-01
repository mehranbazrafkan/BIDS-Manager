"""Where the sensors of a MEG or EEG recording are, and where the head is.

The shared foundation of the MEG/EEG quality measures that depend on geometry
(how far the head sits from the sensors) and of the sensor views (a 2-D map
and a 3-D scene, phase 5 of the qMRI/MEG plan). Qt-free: it reads an MNE
``Info`` and returns pure data.

- :func:`sensor_geometry`: every MEG and EEG channel's position and normal,
  its coil type and its location group (a Neuromag/TRIUX location holds one
  magnetometer and two planar gradiometers), the helmet surface MNE ships for
  the system, and the digitised head (shape points, NAS/LPA/RPA, head coils),
  all in ONE frame: the head frame when the recording knows where the head
  was (``dev_head_t``), else the device frame. EEG positions come from the
  file, else from the standard 10-05 montage by name (``assumed``).
- :func:`layout_2d`: 2-D positions for a channel kind: MNE's own layout for
  the system when it has one (``find_layout``: TRIUX/Vectorview, CTF, KIT,
  ...), else an azimuthal equidistant projection of the 3-D positions, the
  projection MNE uses for topomaps; plus the head outline (circle, nose, ears)
  in the same units.
- :func:`head_distances`: per sensor, the distance to the nearest point of the
  digitised head shape, and a summary (closest, furthest, mean, and how far
  the top of the head sits below the top of the helmet): what "the head is
  not close to the sensors" is measured by.

MNE is imported lazily; nothing here reads data samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

#: FIFF digitisation kinds.
_DIG_LANDMARK, _DIG_HPI, _DIG_EEG, _DIG_EXTRA = 1, 2, 3, 4
#: FIFF landmark identities (``ident`` of a kind-1 point).
_LANDMARK_NAMES = {1: "LPA", 2: "NAS", 3: "RPA"}
#: The kinds of channel that have a position worth drawing.
KINDS = ("mag", "grad", "eeg")
#: Fewer digitised head points than this outline no head: distances to them
#: say nothing (a CTF file with 10 points put the head 175 mm from a sensor).
MIN_HEAD_POINTS = 30


@dataclass(frozen=True, eq=False)
class Sensor:
    """One channel's place: ``position`` (m) and unit ``normal`` in the
    geometry's frame, its kind (mag/grad/eeg), coil type and location
    group (channels sharing a location, -1 for none)."""

    name: str
    kind: str
    coil_type: int
    position: np.ndarray
    normal: np.ndarray
    group: int = -1
    bad: bool = False


@dataclass(frozen=True, eq=False)
class SensorGeometry:
    """Sensors, helmet and head of one recording, in one frame."""

    frame: str                                   # "head" | "device"
    sensors: tuple[Sensor, ...] = ()
    helmet_vertices: Optional[np.ndarray] = None  # (n, 3) m
    helmet_triangles: Optional[np.ndarray] = None  # (m, 3) vertex indices
    head_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    landmarks: dict = field(default_factory=dict)  # "NAS"/"LPA"/"RPA" -> (3,)
    head_coils: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    #: EEG positions taken from the standard montage, not the file.
    eeg_assumed: bool = False

    def of_kind(self, kind: str) -> tuple[Sensor, ...]:
        return tuple(s for s in self.sensors if s.kind == kind)

    @property
    def kinds(self) -> tuple[str, ...]:
        present = {s.kind for s in self.sensors}
        return tuple(k for k in KINDS if k in present)


@dataclass(frozen=True, eq=False)
class Layout2D:
    """2-D positions of one kind of channel, in head-outline units (the head
    circle has radius 1, the nose points to +y), and the outline."""

    kind: str
    names: tuple[str, ...]
    xy: np.ndarray                               # (n, 2)
    source: str                                  # "MNE layout <name>" | "projection"
    outline: dict = field(default_factory=dict)  # "head"/"nose"/"left_ear"/"right_ear" -> (k, 2)


@dataclass(frozen=True, eq=False)
class HeadDistances:
    """How far the head is from the sensors."""

    names: tuple[str, ...]
    distances: np.ndarray                        # (n,) m, per sensor
    closest_m: float
    furthest_m: float
    mean_m: float
    #: The top of the helmet minus the top of the head shape (m): how far the
    #: head sits below where the helmet is made for; ``None`` without both.
    below_helmet_top_m: Optional[float] = None


# ---------------------------------------------------------------------------
# 3-D
# ---------------------------------------------------------------------------


def _kind_of(info, index: int) -> str:
    import mne

    kind = mne.channel_type(info, index)
    return kind if kind in KINDS else ""


def sensor_geometry(info) -> SensorGeometry:
    """Sensors, helmet and head of the recording described by ``info``."""
    import mne
    from mne.transforms import apply_trans

    to_head = info.get("dev_head_t")
    has_meg = any(_kind_of(info, i) in ("mag", "grad") for i in range(len(info["chs"])))
    # MEG sensors are in the device frame and move to the head frame with the
    # recording's transform; EEG electrodes and the digitisation are in the
    # head frame already, so an EEG recording is in the head frame as it is.
    frame = "head" if (to_head is not None or not has_meg) else "device"
    rotation = to_head["trans"][:3, :3] if to_head is not None else np.eye(3)
    bads = set(info.get("bads") or ())
    sensors: list[Sensor] = []
    groups: dict[tuple, int] = {}
    meg_eeg = [i for i in range(len(info["chs"])) if _kind_of(info, i)]
    eeg_missing: list[int] = []
    for i in meg_eeg:
        ch = info["chs"][i]
        kind = _kind_of(info, i)
        loc = np.asarray(ch["loc"], dtype=float)
        if kind == "eeg":
            position = loc[:3].copy()
            if not np.all(np.isfinite(position)) or not np.any(position):
                eeg_missing.append(len(sensors))
                position = np.full(3, np.nan)       # placed by name, or not at all
            normal = _unit(position)
        else:
            position = loc[:3]
            normal = loc[9:12] if loc.size >= 12 else np.zeros(3)
            if to_head is not None:
                position = apply_trans(to_head, position)
                normal = rotation @ normal
            normal = _unit(normal)
        key = tuple(np.round(loc[:3], 4)) if kind != "eeg" else None
        group = groups.setdefault(key, len(groups)) if key is not None else -1
        sensors.append(Sensor(ch["ch_name"], kind, int(ch.get("coil_type", 0)),
                              np.asarray(position, dtype=float), np.asarray(normal, dtype=float),
                              group, ch["ch_name"] in bads))
    assumed = False
    if eeg_missing:
        sensors, assumed = _standard_eeg(sensors, eeg_missing)

    helmet_vertices = helmet_triangles = None
    if has_meg:
        try:
            surf = mne.surface.get_meg_helmet_surf(info, verbose="ERROR")
            helmet_vertices = np.asarray(surf["rr"], dtype=float)
            helmet_triangles = np.asarray(surf["tris"], dtype=int)
        except Exception:  # noqa: BLE001 - a system MNE has no helmet for
            pass

    points, landmarks, coils = [], {}, []
    for d in info.get("dig") or ():
        r = np.asarray(d["r"], dtype=float)
        if int(d["kind"]) == _DIG_EXTRA:
            points.append(r)
        elif int(d["kind"]) == _DIG_LANDMARK:
            landmarks[_LANDMARK_NAMES.get(int(d["ident"]), str(d["ident"]))] = r
        elif int(d["kind"]) == _DIG_HPI:
            coils.append(r)
    # Digitised points are in the head frame; MEG without a head transform has
    # no way to place them beside its sensors.
    if frame == "device":
        points, landmarks, coils = [], {}, []
    return SensorGeometry(
        frame=frame, sensors=tuple(sensors), helmet_vertices=helmet_vertices,
        helmet_triangles=helmet_triangles,
        head_points=np.asarray(points, dtype=float).reshape(-1, 3),
        landmarks=landmarks, head_coils=np.asarray(coils, dtype=float).reshape(-1, 3),
        eeg_assumed=assumed)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 and math.isfinite(n) else np.zeros(3)


def _plain(name: str) -> str:
    import re

    return re.sub(r"[^0-9a-z]", "", name.lower())


def _standard_eeg(sensors: list[Sensor], missing: list[int]) -> tuple[list[Sensor], bool]:
    """EEG electrodes without a position, placed from the standard 10-05
    montage by name (case-insensitive). Returns whether any was placed."""
    import mne

    try:
        standard = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    except Exception:  # noqa: BLE001
        return sensors, False
    # Matched without case or punctuation: EDF pads names with dots and
    # spaces ("Fc5.", "EEG Cz").
    by_name = {_plain(k): np.asarray(v, dtype=float) for k, v in standard.items()}
    placed = False
    out = list(sensors)
    for i in missing:
        s = out[i]
        pos = by_name.get(_plain(s.name))
        if pos is None and s.name.split():
            pos = by_name.get(_plain(s.name.split()[-1]))
        if pos is not None:
            out[i] = Sensor(s.name, s.kind, s.coil_type, pos, _unit(pos), s.group, s.bad)
            placed = True
    return out, placed


# ---------------------------------------------------------------------------
# 2-D
# ---------------------------------------------------------------------------


def head_outline(points: int = 101) -> dict:
    """The head drawn under a 2-D map, radius 1, nose to +y: a circle, the
    nose and the ears, as polylines."""
    t = np.linspace(0, 2 * np.pi, points)
    head = np.c_[np.cos(t), np.sin(t)]
    nose = np.array([[-0.09, 0.995], [0.0, 1.10], [0.09, 0.995]])
    ear_y = np.array([0.09, 0.12, 0.10, 0.04, -0.06, -0.12, -0.13, -0.09])
    ear_x = np.array([0.995, 1.04, 1.07, 1.085, 1.08, 1.05, 1.01, 0.99])
    return {"head": head, "nose": nose, "right_ear": np.c_[ear_x, ear_y],
            "left_ear": np.c_[-ear_x, ear_y]}


def layout_2d(info, kind: str, geometry: Optional[SensorGeometry] = None) -> Layout2D:
    """2-D positions of ``kind`` (mag, grad, eeg): MNE's layout for the
    system when it has one, else a projection of the 3-D positions."""
    import mne

    geometry = geometry if geometry is not None else sensor_geometry(info)
    # An electrode with no position (none in the file, no standard name) is
    # not drawn: there is nowhere to put it.
    wanted = [s for s in geometry.sensors
              if s.kind == kind and np.all(np.isfinite(s.position))]
    names = tuple(s.name for s in wanted)
    if not wanted:
        return Layout2D(kind, (), np.zeros((0, 2)), "", head_outline())
    if kind in ("mag", "grad"):
        try:
            # Bad channels too: the map marks them, it does not hide them.
            layout = mne.channels.find_layout(info, ch_type=kind, exclude=[])
        except Exception:  # noqa: BLE001 - no layout for this system
            layout = None
        if layout is not None:
            position = {n: p for n, p in zip(layout.names, layout.pos)}
            norm = {n.replace(" ", ""): p for n, p in position.items()}
            rows = [position.get(n, norm.get(n.replace(" ", ""))) for n in names]
            if all(r is not None for r in rows):
                box = np.asarray(rows, dtype=float)
                centres = box[:, :2] + box[:, 2:4] / 2
                return Layout2D(kind, names, _fit_in_head(centres),
                                f"MNE layout {layout.kind}", head_outline())
    return Layout2D(kind, names, _inside_head(_project([s.position for s in wanted])),
                    "projection", head_outline())


#: The outermost projected sensor sits at most here (head circle 1).
PROJECTION_EDGE = 0.95


def _inside_head(xy: np.ndarray) -> np.ndarray:
    """A projection pulled in so that every sensor is on the head: EEG
    electrodes below the head's equator (temporal rows, the neck) project
    beyond radius 1, where the head is not drawn and a map cannot reach
    them (MNE's sample had 9 of 60 there, the furthest at 1.21). Scaled as a whole, so the shape
    of the layout is kept."""
    radius = float(np.max(np.linalg.norm(xy, axis=1))) if len(xy) else 0.0
    return xy * (PROJECTION_EDGE / radius) if radius > PROJECTION_EDGE else xy


def _fit_in_head(xy: np.ndarray) -> np.ndarray:
    """A layout's box positions (0..1) centred and scaled into the head
    circle (radius 0.9 for the outermost sensor)."""
    centred = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = float(np.max(np.linalg.norm(centred, axis=1))) or 1.0
    return centred / radius * 0.9


def _project(positions) -> np.ndarray:
    """Azimuthal equidistant projection about the centre of the positions'
    sphere (the vertex at the origin of the map), radius 1 at the equator."""
    p = np.asarray(positions, dtype=float)
    centre = _sphere_centre(p)
    v = p - centre
    r = np.linalg.norm(v, axis=1)
    r[r == 0] = 1.0
    polar = np.arccos(np.clip(v[:, 2] / r, -1, 1))        # 0 at the vertex
    azimuth = np.arctan2(v[:, 1], v[:, 0])
    rho = polar / (np.pi / 2)
    return np.c_[rho * np.cos(azimuth), rho * np.sin(azimuth)]


def _sphere_centre(p: np.ndarray) -> np.ndarray:
    """Least-squares centre of a sphere through ``p`` (the mean for fewer
    than four points or a degenerate fit)."""
    if len(p) < 4:
        return p.mean(axis=0)
    a = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(axis=1)
    try:
        solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return p.mean(axis=0)
    centre = solution[:3]
    return centre if np.all(np.isfinite(centre)) else p.mean(axis=0)


# ---------------------------------------------------------------------------
# The head and the sensors
# ---------------------------------------------------------------------------


def head_distances(geometry: SensorGeometry, kind: str = "mag") -> Optional[HeadDistances]:
    """Per sensor of ``kind``, the distance to the nearest digitised head
    point; ``None`` without head points or such sensors (or outside the head
    frame, where the head cannot be placed)."""
    from scipy.spatial import cKDTree

    sensors = geometry.of_kind(kind)
    if not sensors or geometry.frame != "head" or len(geometry.head_points) < MIN_HEAD_POINTS:
        return None
    positions = np.array([s.position for s in sensors])
    distances, _ = cKDTree(geometry.head_points).query(positions)
    below = None
    if geometry.helmet_vertices is not None and len(geometry.helmet_vertices):
        below = float(geometry.helmet_vertices[:, 2].max() - geometry.head_points[:, 2].max())
    return HeadDistances(
        names=tuple(s.name for s in sensors), distances=np.asarray(distances, dtype=float),
        closest_m=float(distances.min()), furthest_m=float(distances.max()),
        mean_m=float(distances.mean()), below_helmet_top_m=below)


__all__ = ["KINDS", "MIN_HEAD_POINTS", "HeadDistances", "Layout2D", "Sensor", "SensorGeometry", "head_distances",
           "head_outline", "layout_2d", "sensor_geometry"]
