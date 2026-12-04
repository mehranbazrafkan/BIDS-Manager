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
    #: The coil's own x and y axes (unit; zeros for EEG): the plane it lies in
    #: and, for a planar gradiometer, ``ex`` is the direction of its gradient.
    ex: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ey: np.ndarray = field(default_factory=lambda: np.zeros(3))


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
        ex = ey = np.zeros(3)
        if kind == "eeg":
            position = loc[:3].copy()
            if not np.all(np.isfinite(position)) or not np.any(position):
                eeg_missing.append(len(sensors))
                position = np.full(3, np.nan)       # placed by name, or not at all
            normal = _unit(position)
        else:
            position = loc[:3]
            normal = loc[9:12] if loc.size >= 12 else np.zeros(3)
            if loc.size >= 9:
                ex, ey = loc[3:6], loc[6:9]
            if to_head is not None:
                position = apply_trans(to_head, position)
                normal, ex, ey = rotation @ normal, rotation @ ex, rotation @ ey
            normal, ex, ey = _unit(normal), _unit(ex), _unit(ey)
        key = tuple(np.round(loc[:3], 4)) if kind != "eeg" else None
        group = groups.setdefault(key, len(groups)) if key is not None else -1
        sensors.append(Sensor(ch["ch_name"], kind, int(ch.get("coil_type", 0)),
                              np.asarray(position, dtype=float), np.asarray(normal, dtype=float),
                              group, ch["ch_name"] in bads, np.asarray(ex, dtype=float),
                              np.asarray(ey, dtype=float)))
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
    import re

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
        if pos is None:
            # "EEG Cz", or a channel named with its reference ("Fp1-M2",
            # "C3:A2"): the first word that is an electrode's name.
            for word in re.split(r"[\s\-:/]+", s.name):
                pos = by_name.get(_plain(word))
                if pos is not None:
                    break
        if pos is not None:
            out[i] = Sensor(s.name, s.kind, s.coil_type, pos, _unit(pos), s.group, s.bad, s.ex,
                            s.ey)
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


#: How a 2-D map places the sensors against the head:
#: ``inside``: every sensor on the head (MNE's system layout fitted into the
#: head circle, else the projection pulled in); ``around``: where each sensor
#: really is around the head (the projection about the HEAD's sphere, so the
#: lower rows of a helmet fall outside the head circle, as MNE draws MEG);
#: ``none``: the system's own sensor layout with no head.
OUTLINES = ("inside", "around", "none")
#: Head points needed to fit the head's sphere; fewer: MNE's default sphere.
MIN_SPHERE_POINTS = 10
#: MNE's default head sphere centre in the head frame (m), for a recording
#: without enough digitised points.
DEFAULT_HEAD_CENTRE = np.array([0.0, 0.0, 0.04])


def head_centre(geometry: SensorGeometry) -> np.ndarray:
    """The centre of the head's sphere in the geometry's frame: fitted to the
    digitised head points (with the EEG electrodes when the points are
    few), else MNE's default (0, 0, 40 mm) in the head frame."""
    points = np.asarray(geometry.head_points, dtype=float).reshape(-1, 3)
    if len(points) < MIN_SPHERE_POINTS:
        eeg = [s.position for s in geometry.sensors
               if s.kind == "eeg" and np.all(np.isfinite(s.position))]
        if eeg:
            points = np.vstack([points, np.asarray(eeg, dtype=float)])
    if len(points) >= MIN_SPHERE_POINTS:
        return _sphere_centre(points)
    return DEFAULT_HEAD_CENTRE.copy()


def layout_2d(info, kind: str, geometry: Optional[SensorGeometry] = None,
              outline: str = "inside") -> Layout2D:
    """2-D positions of ``kind`` (mag, grad, eeg) for ``outline`` (see
    :data:`OUTLINES`): MNE's layout for the system when it has one, else a
    projection of the 3-D positions."""
    geometry = geometry if geometry is not None else sensor_geometry(info)
    # An electrode with no position (none in the file, no standard name) is
    # not drawn: there is nowhere to put it.
    wanted = [s for s in geometry.sensors
              if s.kind == kind and np.all(np.isfinite(s.position))]
    names = tuple(s.name for s in wanted)
    shape = {} if outline == "none" else head_outline()
    if not wanted:
        return Layout2D(kind, (), np.zeros((0, 2)), "", shape)
    positions = [s.position for s in wanted]
    if outline == "around":
        if geometry.frame == "head":
            return Layout2D(kind, names, _project(positions, head_centre(geometry)),
                            "projection about the head", shape)
        # No head to place them around: the sensors' own sphere.
        return Layout2D(kind, names, _project(positions), "projection", shape)
    system = _system_layout(info, kind, names)
    if system is not None:
        xy, source = system
        if outline == "none":
            return Layout2D(kind, names, _unit_radius(xy), source, shape)
        return Layout2D(kind, names, _fit_in_head(xy), source, shape)
    xy = _project(positions)
    if outline == "none":
        return Layout2D(kind, names, _unit_radius(xy), "projection", shape)
    return Layout2D(kind, names, _inside_head(xy), "projection", shape)


#: The MNE layouts a map places sensors by: Neuromag and TRIUX
#: (``Vectorview-mag``, ``Vectorview-grad``), drawn for a sensor map. Other
#: systems' layouts (``CTF-275``, ``KIT-157``) are drawn for box plots, with
#: rows squeezed together; their sensors are projected as MNE's own
#: topomaps project them.
SYSTEM_LAYOUTS = ("Vectorview",)


def _system_layout(info, kind: str, names) -> Optional[tuple[np.ndarray, str]]:
    """MNE's own layout of this MEG system: box centres for ``names`` and
    the layout's name, or None (EEG, or a system MNE has no layout for)."""
    import mne

    if kind not in ("mag", "grad"):
        return None
    if kind == "grad":
        # A gradiometer pair at its location's magnetometer (round 6, 9f):
        # MNE's gradiometer layout spreads the pairs over a wider, flatter
        # field, so the gradiometers alone drew another shape than the
        # magnetometers or both types.
        at_mag = _system_layout(info, "mag", [_location_mag(n) for n in names])
        if at_mag is not None:
            return at_mag[0], f"{at_mag[1]} (gradiometers at their location)"
    try:
        # Bad channels too: the map marks them, it does not hide them.
        layout = mne.channels.find_layout(info, ch_type=kind, exclude=[])
    except Exception:  # noqa: BLE001 - no layout for this system
        return None
    if layout is None or not str(layout.kind).startswith(SYSTEM_LAYOUTS):
        return None
    position = {n: p for n, p in zip(layout.names, layout.pos)}
    norm = {_layout_name(n): p for n, p in position.items()}
    rows = [position.get(n, norm.get(_layout_name(n))) for n in names]
    if not all(r is not None for r in rows):
        return None
    box = np.asarray(rows, dtype=float)
    return box[:, :2] + box[:, 2:4] / 2, f"MNE layout {layout.kind}"


def _location_mag(name: str) -> str:
    """The magnetometer of a Neuromag gradiometer's location (``MEG 0112``
    and ``MEG0113`` are at ``MEG0111``)."""
    plain = _layout_name(name)
    return plain[:-1] + "1" if plain[-1:].isdigit() else plain


def _layout_name(name: str) -> str:
    """A channel name as MNE's layouts write it: no spaces (``MEG 0111``),
    no CTF system suffix (``MLC11-4408`` is ``MLC11`` in CTF-275)."""
    import re

    return re.sub(r"-\d+$", "", name.replace(" ", ""))


def _unit_radius(xy: np.ndarray) -> np.ndarray:
    """Positions centred, the outermost at radius 1 (a layout with no head)."""
    centred = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = float(np.max(np.linalg.norm(centred, axis=1))) or 1.0
    return centred / radius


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


def _project(positions, centre=None) -> np.ndarray:
    """Azimuthal equidistant projection about ``centre`` (default: the centre
    of the positions' own sphere), the vertex at the origin of the map,
    radius 1 at the equator (MNE's topomap projection)."""
    p = np.asarray(positions, dtype=float)
    centre = _sphere_centre(p) if centre is None else np.asarray(centre, dtype=float)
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


# ---------------------------------------------------------------------------
# Brain regions
# ---------------------------------------------------------------------------


#: Coil types (``coil_type & 0xFFFF``) that are AXIAL gradiometers though
#: MNE calls their channels ``mag``: 4D/BTi, CTF, KIT/Yokogawa, BabyMEG's
#: inner layer, Artemis123, KRISS, Compumedics.
AXIAL_COILS = frozenset({4002, 5001, 6001, 7001, 7501, 8101, 9001})
#: How each sensor type is named when a sensor is hovered (round 6, 9c).
SENSOR_WORDS = {"mag": "magnetometer", "grad": "planar gradiometer",
                "eeg": "EEG electrode", "seeg": "sEEG contact", "ecog": "ECoG electrode",
                "dbs": "DBS contact", "ref_meg": "reference sensor"}


def sensor_words(info) -> dict[str, str]:
    """Each channel's sensor named in words (``MEG0111``: "magnetometer";
    ``MEG0112``: "planar gradiometer"; a CTF ``MLC11``: "axial
    gradiometer"), from its coil type: MNE files a CTF, KIT or 4D axial
    gradiometer under ``mag``."""
    import mne

    out: dict[str, str] = {}
    for k, ch in enumerate(info["chs"]):
        kind = mne.channel_type(info, k)
        coil = int(ch.get("coil_type", 0)) & 0xFFFF
        if kind == "mag" and coil in AXIAL_COILS:
            out[ch["ch_name"]] = "axial gradiometer"
        elif kind in SENSOR_WORDS:
            out[ch["ch_name"]] = SENSOR_WORDS[kind]
    return out


#: A turn of the head in the helmet worth saying, in degrees.
POSE_WORTH_DEG = 3.0


def head_pose(info) -> Optional[dict]:
    """How the head sat in the MEG helmet (``dev_head_t``), in degrees:
    ``turn`` (positive: the nose to the participant's right of the
    helmet's front), ``nod`` (positive: the chin down) and ``tilt``
    (positive: the right ear down). None without a device-to-head transform
    (EEG). Drawn "around the head", the sensors are where they were around
    THIS head, so a head turned in the helmet shows the helmet turned the
    other way (round 6, 9e: a TRIUX recording's head sat turned 8 degrees)."""
    t = info.get("dev_head_t") if hasattr(info, "get") else None
    if t is None:
        return None
    r = np.asarray(t["trans"], dtype=float)[:3, :3]
    # The columns are the device's axes in the head frame (x right, y the
    # nose, z up). The helmet's front turned to the head's left means the
    # head turned to the right; its front pointing down, the chin up.
    turn = float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))
    nod = float(np.degrees(np.arctan2(r[2, 1], r[2, 2])))
    tilt = float(np.degrees(np.arcsin(np.clip(r[2, 0], -1.0, 1.0))))
    return {"turn": turn, "nod": nod, "tilt": tilt}


def pose_words(pose: Optional[dict], least: float = POSE_WORTH_DEG) -> str:
    """The head's pose in the helmet as a clause ("turned 8 degrees to the
    right and tilted back 4 degrees"), "" when it sat straight (every angle
    under ``least`` degrees)."""
    if not pose:
        return ""
    parts = []
    turn, nod, tilt = pose["turn"], pose["nod"], pose["tilt"]
    if abs(turn) >= least:
        parts.append(f"turned {abs(turn):.0f}\N{DEGREE SIGN} to the "
                     f"{'right' if turn > 0 else 'left'}")
    if abs(nod) >= least:
        parts.append(f"{'bent forward' if nod > 0 else 'tilted back'} {abs(nod):.0f}"
                     "\N{DEGREE SIGN}")
    if abs(tilt) >= least:
        parts.append(f"leaning {abs(tilt):.0f}\N{DEGREE SIGN} to the "
                     f"{'right' if tilt > 0 else 'left'}")
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def channel_regions(info, geometry: Optional[SensorGeometry] = None) -> dict:
    """Each placed MEG or EEG channel's brain region, ``(side, lobe)``, as
    the sensor map draws it (``compute.topomap.brain_regions``: Neuromag by
    MNE's selections, CTF by its names, EEG by the 10-20 names, else by
    where it is on the map)."""
    from ..compute.topomap import brain_regions

    geometry = geometry if geometry is not None else sensor_geometry(info)
    names: list[str] = []
    xy: list = []
    for kind in geometry.kinds:
        layout = layout_2d(info, kind, geometry, "inside")
        names += list(layout.names)
        xy += list(np.asarray(layout.xy, dtype=float))
    return brain_regions(names, xy, info) if names else {}


__all__ = ["AXIAL_COILS", "DEFAULT_HEAD_CENTRE", "KINDS", "MIN_HEAD_POINTS", "OUTLINES",
           "POSE_WORTH_DEG", "SENSOR_WORDS", "HeadDistances", "Layout2D", "Sensor", "SensorGeometry",
           "channel_regions", "head_centre", "head_distances", "head_outline", "head_pose",
           "layout_2d", "pose_words", "sensor_geometry", "sensor_words"]
