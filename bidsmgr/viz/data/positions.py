"""Where the DATASET says the electrodes, the head and its landmarks are
(round 5 of the sensor maps).

A recording file is not the only place positions live. BIDS keeps them beside
it, and a viewer that reads only the file draws the wrong thing:

- ``*_electrodes.tsv`` (with the ``*_coordsystem.json`` of its ``space``):
  where each EEG electrode is. A BioSemi or EGI cap's EDF holds no positions,
  so its 128 electrodes were placed from the standard 10-05 names, and 8 of
  128 (Face13) or 1 of 129 (EEGEyeNet) happened to match.
- ``*_headshape.pos`` (CTF): the digitised head shape (164 points for
  ds000246), the anatomical landmarks (``Nasion``/``LPA``/``RPA``,
  ``nasion``/``left``/``right``) and the head coils (``HPI-N``) as the
  digitiser measured them, in centimetres in the CTF frame.
- ``*_coordsystem.json`` ``AnatomicalLandmarkCoordinates`` and
  ``HeadCoilCoordinates``.

And MNE's CTF reader names the head coils of the ``.hc`` file NAS, LPA and
RPA (cardinal points). Coils are often placed near the landmarks, not on them
(the MNI dataset says so in its coordinate system's description), so drawing
them as the landmarks invents landmarks the data does not state. Here they
are coils, and the landmarks are the dataset's, or none.

:func:`dataset_positions` reads what the dataset states, in MNE's head frame;
:func:`apply_positions` puts it into the recording's ``info`` (electrode
positions, digitised points), so every view of the geometry
(``viz.data.sensors``) and the QC's head distance read it, and returns where
each came from in words.

Qt-free. MNE is imported lazily.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

#: Metres per unit, as BIDS spells units.
SCALES = {"m": 1.0, "mm": 1e-3, "cm": 1e-2}
#: Coordinate systems whose axes ARE MNE's head frame (right, anterior,
#: superior, the origin between the preauricular points).
HEAD_FRAME_SYSTEMS = ("ElektaNeuromag", "CapTrak", "NeuromagElektaMEGIN")
#: Coordinate systems with x to the nose and y to the left ear (anterior,
#: left, superior): turned a quarter about z into the head frame.
ALS_SYSTEMS = ("CTF", "4DBti", "KitYokogawa", "ChietiItab", "EEGLAB", "EEGLAB-HJ")
#: How each landmark is spelled in a digitiser's file.
LANDMARK_NAMES = {
    "NAS": ("nas", "nasion", "nz", "fidnz"),
    "LPA": ("lpa", "left", "leftear", "lpa", "fidt9", "al"),
    "RPA": ("rpa", "right", "rightear", "fidt10", "ar"),
}
#: Digitised head coils: ``HPI-N``, ``coil1``, ``hpi_1``.
_COIL = re.compile(r"^(hpi|coil|chpi)", re.IGNORECASE)
#: Electrodes oriented by their 10-05 names need at least this many names,
#: sitting within this of the standard places once fitted (m, RMS).
MIN_NAMED = 6
NAMED_MISFIT = 0.02


def _plain(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def _landmark(label: str) -> str:
    key = _plain(label)
    for name, spellings in LANDMARK_NAMES.items():
        if key in spellings:
            return name
    return ""


@dataclass(frozen=True, eq=False)
class PosFile:
    """A CTF digitiser file (``*.pos``), in metres in the file's frame."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    landmarks: dict = field(default_factory=dict)
    coils: dict = field(default_factory=dict)
    #: Points named otherwise (an EEG electrode ``Cz``, ``rc``).
    named: dict = field(default_factory=dict)


def read_pos(path, scale: float = 1e-2) -> PosFile:
    """A ``.pos`` file: an optional first line with the count, then one point
    per line, ``label x y z`` or ``index label x y z`` (in centimetres unless
    ``scale`` says otherwise). Numbered points are the head shape; a point
    measured twice (CTF digitises the fiducials twice) is their mean."""
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    numbered: list[np.ndarray] = []
    by_label: dict[str, list[np.ndarray]] = {}
    order: list[str] = []
    for line in text:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            xyz = np.array([float(v) for v in parts[-3:]], dtype=float) * float(scale)
        except ValueError:
            continue
        if not np.all(np.isfinite(xyz)):
            continue
        label = parts[-4]
        if re.fullmatch(r"\d+", label):
            numbered.append(xyz)
            continue
        if label not in by_label:
            order.append(label)
        by_label.setdefault(label, []).append(xyz)
    landmarks: dict[str, list] = {}
    coils: dict[str, np.ndarray] = {}
    named: dict[str, np.ndarray] = {}
    for label in order:
        mean = np.mean(by_label[label], axis=0)
        name = _landmark(label)
        if name:
            landmarks.setdefault(name, []).append(mean)
        elif _COIL.match(label):
            coils[label] = mean
        else:
            named[label] = mean
    return PosFile(points=np.asarray(numbered, dtype=float).reshape(-1, 3),
                   landmarks={k: np.mean(v, axis=0) for k, v in landmarks.items()},
                   coils=coils, named=named)


def read_electrodes(path, scale: Optional[float] = None) -> dict[str, np.ndarray]:
    """``*_electrodes.tsv``: name -> position (m). Rows without a number in
    ``x``, ``y`` and ``z`` are left out. ``scale`` (metres per unit) from the
    coordinate system file; without one it is judged from the sizes (a head
    is about 0.1 m across in metres, 10 in centimetres, 100 in millimetres)."""
    rows = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if not rows:
        return {}
    head = [c.strip().lower() for c in rows[0].split("\t")]
    try:
        n, x, y, z = (head.index(c) for c in ("name", "x", "y", "z"))
    except ValueError:
        return {}
    out: dict[str, np.ndarray] = {}
    for row in rows[1:]:
        cells = row.split("\t")
        if len(cells) <= max(n, x, y, z):
            continue
        try:
            p = np.array([float(cells[x]), float(cells[y]), float(cells[z])], dtype=float)
        except ValueError:
            continue
        if np.all(np.isfinite(p)) and np.any(p):
            out[cells[n].strip()] = p
    if out:
        factor = scale if scale is not None else guess_scale(np.asarray(list(out.values())))
        out = {k: v * factor for k, v in out.items()}
    return out


def guess_scale(points: np.ndarray) -> float:
    """Metres per unit of positions on a head, from their spread."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if not len(p):
        return 1.0
    spread = float(np.median(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    if spread > 20.0:
        return 1e-3
    if spread > 2.0:
        return 1e-2
    return 1.0


# -- frames ----------------------------------------------------------------------

#: x anterior, y left -> x right, y anterior (a quarter turn about z).
_ALS_TO_RAS = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _affine(rotation: np.ndarray, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def apply(trans: np.ndarray, points) -> np.ndarray:
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p @ trans[:3, :3].T + trans[:3, 3]


def landmark_frame(nas, lpa, rpa) -> np.ndarray:
    """The transform into the head frame its landmarks define (origin
    between the preauricular points, +x through RPA, +y towards the nasion,
    +z up): MNE's ``get_ras_to_neuromag_trans``, for points already
    right-anterior-superior."""
    nas, lpa, rpa = (np.asarray(v, dtype=float) for v in (nas, lpa, rpa))
    right = rpa - lpa
    ex = right / (np.linalg.norm(right) or 1.0)
    origin = lpa + ex * float(np.dot(nas - lpa, ex))
    ey = nas - origin
    ey = ey / (np.linalg.norm(ey) or 1.0)
    ez = np.cross(ex, ey)
    rotation = np.vstack([ex, ey, ez])
    return _affine(rotation, -rotation @ origin)


def system_to_head(system: str, info=None, landmarks: Optional[Mapping] = None
                   ) -> tuple[Optional[np.ndarray], str]:
    """The transform from ``system`` to MNE's head frame, and how it was
    found (words), or ``(None, why not)``.

    CTF uses the recording's own transform (the head frame its coils
    define); landmarks stated in the same system define the frame for any
    other system; a head-frame system needs none; an x-to-the-nose system
    without landmarks is turned a quarter about z (its origin kept)."""
    system = (system or "").strip()
    if system == "CTF" and info is not None and info.get("ctf_head_t") is not None:
        return np.asarray(info["ctf_head_t"]["trans"], dtype=float), "the recording's CTF frame"
    marks = {k: np.asarray(v, dtype=float) for k, v in (landmarks or {}).items()}
    if system in HEAD_FRAME_SYSTEMS:
        return np.eye(4), f"{system}, the head frame"
    if all(k in marks for k in ("NAS", "LPA", "RPA")):
        turn = _affine(_ALS_TO_RAS) if system in ALS_SYSTEMS else np.eye(4)
        ras = {k: apply(turn, v)[0] for k, v in marks.items()}
        return landmark_frame(ras["NAS"], ras["LPA"], ras["RPA"]) @ turn, \
            f"{system or 'its system'}, placed by its landmarks"
    if system in ALS_SYSTEMS:
        return _affine(_ALS_TO_RAS), f"{system} (x to the nose), turned to the head frame"
    return None, f"no way to place the {system or 'unstated'} coordinate system"


def orient_unstated(positions: Mapping[str, np.ndarray]) -> tuple[np.ndarray, str]:
    """A frame for electrodes whose coordinate system nobody stated: by their
    10-05 names when at least :data:`MIN_NAMED` have one (a rigid fit onto
    the standard positions: the measured shape kept, only turned and moved),
    else by the cap's shape (up where the cap is, front to back along its
    longest axis, the nose at that axis' positive end as every common
    system has it, left and right as the file has them)."""
    import mne

    from .sensors import _sphere_centre

    names = list(positions)
    p = np.asarray([positions[n] for n in names], dtype=float)
    try:
        standard = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
        lookup = {_plain(k): np.asarray(v, dtype=float) for k, v in standard.items()}
    except Exception:  # noqa: BLE001
        lookup = {}
    pairs = [(p[k], lookup[_plain(n)]) for k, n in enumerate(names) if _plain(n) in lookup]
    if len(pairs) >= MIN_NAMED:
        a = np.asarray([q for q, _r in pairs])
        b = np.asarray([r for _q, r in pairs])
        a0, b0 = a.mean(axis=0), b.mean(axis=0)
        u, s, vt = np.linalg.svd((a - a0).T @ (b - b0))
        d = np.sign(np.linalg.det(u @ vt)) or 1.0
        rotation = (u @ np.diag([1.0, 1.0, d]) @ vt).T
        size = float(np.sum((a - a0) ** 2)) or 1.0
        scale = float(s[0] + s[1] + d * s[2]) / size
        misfit = (scale * (a - a0) @ rotation.T) - (b - b0)
        rms = float(np.sqrt(np.mean(np.sum(misfit ** 2, axis=1))))
        # Believed only when the names sit where their 10-20 places are:
        # a cap numbered A1..D32 (BioSemi) shares names like C3 and A1 with
        # the 10-20 system by accident, and fitting those turned Face13's
        # head by 70 degrees.
        if rms <= NAMED_MISFIT and 0.5 <= scale <= 2.0:
            return _affine(rotation, b0 - rotation @ a0), \
                f"turned to the head frame by its {len(pairs)} 10-20 names"
    centre = _sphere_centre(p)
    up = p.mean(axis=0) - centre
    up = up / (np.linalg.norm(up) or 1.0)
    flat = (p - centre) - np.outer((p - centre) @ up, up)
    _u, _s, vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    front = vt[0] - up * float(vt[0] @ up)
    front = front / (np.linalg.norm(front) or 1.0)
    # Snapped to the file's own axis when it is one (caps are measured in
    # an axis-aligned frame), and pointing along that axis' positive end.
    axis = int(np.argmax(np.abs(front)))
    if abs(front[axis]) > math.cos(math.radians(20.0)):
        # The axis' POSITIVE end, whatever sign the decomposition gave.
        front = np.eye(3)[axis]
        front = front - up * float(front @ up)
        front = front / (np.linalg.norm(front) or 1.0)
    elif front[axis] < 0:
        front = -front
    right = np.cross(front, up)
    rotation = np.vstack([right, front, up])
    return _affine(rotation, -rotation @ centre), \
        "no coordinate system stated: turned by the cap's shape"


# -- the dataset -------------------------------------------------------------------


def _entities(name: str) -> dict:
    from ..bids import parse_entities

    return parse_entities(name)


def beside(recording: Path, suffix: str, extensions=(".tsv",)) -> list[Path]:
    """The ``*_<suffix><ext>`` files beside ``recording`` that belong to it
    (every entity of theirs but ``space`` is the recording's), the most
    specific first."""
    recording = Path(recording)
    mine = _entities(recording.name)
    found = []
    try:
        candidates = sorted(recording.parent.iterdir())
    except OSError:
        return []
    for path in candidates:
        name = path.name
        if not any(name.endswith(f"_{suffix}{ext}") for ext in extensions):
            continue
        theirs = {k: v for k, v in _entities(name).items() if k != "space"}
        if all(mine.get(k) == v for k, v in theirs.items()):
            found.append((len(theirs), path))
    return [p for _n, p in sorted(found, key=lambda t: -t[0])]


def coordsystem_of(recording: Path, space: str = "") -> Optional[Path]:
    """The coordinate system file of ``recording`` (of ``space`` when the
    electrodes have one)."""
    found = beside(recording, "coordsystem", (".json",))
    if space:
        same = [p for p in found if _entities(p.name).get("space") == space]
        if same:
            return same[0]
    return found[0] if found else None


def _read_json(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _landmarks_from(meta: Mapping) -> dict:
    """``AnatomicalLandmarkCoordinates`` as NAS/LPA/RPA (unscaled)."""
    raw = meta.get("AnatomicalLandmarkCoordinates")
    out = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            name = _landmark(key)
            try:
                v = np.asarray(value, dtype=float).reshape(3)
            except (TypeError, ValueError):
                continue
            if name and np.all(np.isfinite(v)):
                out[name] = v
    return out


@dataclass(frozen=True, eq=False)
class DatasetPositions:
    """What the dataset states, in MNE's head frame (metres), and where each
    came from (words; empty when nothing)."""

    electrodes: dict = field(default_factory=dict)
    electrodes_from: str = ""
    head_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    head_points_from: str = ""
    landmarks: dict = field(default_factory=dict)
    landmarks_from: str = ""
    #: Where the landmarks were stated: ``electrodes`` (with the electrode
    #: table, in its system), ``pos`` (the digitiser's file) or
    #: ``coordsystem`` (copied into the coordinate system file, which a
    #: recording digitising its own defers to).
    landmarks_kind: str = ""
    coils: dict = field(default_factory=dict)
    coils_from: str = ""
    #: The electrodes' positions replace the file's (a frame was found).
    electrodes_trusted: bool = True


def _is_ctf(info) -> bool:
    if info is None or info.get("ctf_head_t") is None:
        return False
    # The compensation grade lives in the upper 16 bits of a CTF coil type.
    return any((int(ch.get("coil_type", 0)) & 0xFFFF) in (5001, 5002, 5003, 5004)
               for ch in info.get("chs") or ())


def dataset_positions(recording, info=None) -> DatasetPositions:
    """Everything the dataset states about positions for ``recording``."""
    recording = Path(recording)
    out: dict = {}
    # -- EEG electrodes ---------------------------------------------------
    for path in beside(recording, "electrodes"):
        space = _entities(path.name).get("space", "")
        system_file = coordsystem_of(recording, space)
        meta = _read_json(system_file)
        system = str(meta.get("EEGCoordinateSystem") or meta.get("iEEGCoordinateSystem")
                     or space or "")
        units = str(meta.get("EEGCoordinateUnits") or meta.get("iEEGCoordinateUnits") or "")
        electrodes = read_electrodes(path, SCALES.get(units))
        if not electrodes:
            continue
        marks = {}
        if str(meta.get("AnatomicalLandmarkCoordinateSystem") or system) == system:
            scale = SCALES.get(str(meta.get("AnatomicalLandmarkCoordinateUnits") or units))
            raw_marks = _landmarks_from(meta)
            if raw_marks:
                factor = scale if scale is not None else guess_scale(
                    np.asarray(list(electrodes.values())))
                marks = {k: v * factor for k, v in raw_marks.items()}
        trans, how = system_to_head(system, info, marks) if (system or marks) else (None, "")
        trusted = trans is not None
        if trans is None:
            trans, how = orient_unstated(electrodes)
        out["electrodes"] = {k: apply(trans, v)[0] for k, v in electrodes.items()}
        out["electrodes_from"] = f"{len(electrodes)} from {path.name} ({how})"
        out["electrodes_trusted"] = trusted
        if marks:
            out["landmarks"] = {k: apply(trans, v)[0] for k, v in marks.items()}
            out["landmarks_from"] = (system_file.name if system_file else path.name)
            out["landmarks_kind"] = "electrodes"
        break
    # -- the digitised head (CTF .pos) -------------------------------------
    system_file = coordsystem_of(recording)
    meta = _read_json(system_file)
    for path in beside(recording, "headshape", (".pos",)):
        system = str(meta.get("DigitizedHeadPointsCoordinateSystem") or "CTF")
        units = str(meta.get("DigitizedHeadPointsCoordinateUnits") or "cm")
        pos = read_pos(path, SCALES.get(units, 1e-2))
        trans, how = system_to_head(system, info, pos.landmarks)
        if trans is None:
            break
        if len(pos.points):
            out["head_points"] = apply(trans, pos.points)
            out["head_points_from"] = f"{len(pos.points)} from {path.name}"
        if len(pos.landmarks) and "landmarks" not in out:
            out["landmarks"] = {k: apply(trans, v)[0] for k, v in pos.landmarks.items()}
            out["landmarks_from"] = path.name
            out["landmarks_kind"] = "pos"
        if pos.coils:
            out["coils"] = {k: apply(trans, v)[0] for k, v in pos.coils.items()}
            out["coils_from"] = path.name
        named = {k: apply(trans, v)[0] for k, v in pos.named.items()}
        if named and "electrodes" not in out:
            out["electrodes"] = named
            out["electrodes_from"] = f"{len(named)} named in {path.name}"
        break
    # -- the coordinate system's landmarks ---------------------------------
    if "landmarks" not in out and meta:
        system = str(meta.get("AnatomicalLandmarkCoordinateSystem") or "")
        marks = _landmarks_from(meta)
        scale = SCALES.get(str(meta.get("AnatomicalLandmarkCoordinateUnits") or ""))
        if marks and system and scale is not None:
            marks = {k: v * scale for k, v in marks.items()}
            trans, _how = system_to_head(system, info, None if system == "CTF" else marks)
            if trans is not None:
                out["landmarks"] = {k: apply(trans, v)[0] for k, v in marks.items()}
                out["landmarks_from"] = system_file.name
                out["landmarks_kind"] = "coordsystem"
    return DatasetPositions(**out)


# -- into the recording ------------------------------------------------------------


def _dig_points(landmarks=None, hpi=None, hsp=None):
    """MNE digitisation points (head frame), made through MNE's public API."""
    import mne

    marks = landmarks or {}
    montage = mne.channels.make_dig_montage(
        nasion=marks.get("NAS"), lpa=marks.get("LPA"), rpa=marks.get("RPA"),
        hpi=None if hpi is None or not len(hpi) else np.asarray(hpi, dtype=float),
        hsp=None if hsp is None or not len(hsp) else np.asarray(hsp, dtype=float),
        coord_frame="head")
    return list(montage.dig)


_CARDINAL, _HPI, _EEG, _EXTRA = 1, 2, 3, 4


def apply_positions(info, found: DatasetPositions) -> dict[str, str]:
    """Put what the dataset states into ``info`` (in place), and say where
    the recording's positions now come from: ``electrodes``, ``landmarks``,
    ``head_points``, ``coils`` -> words.

    - EEG channels named in the electrode table take its positions (all of
      them when its frame is known; only those without one otherwise).
    - CTF's coil positions are coils, never landmarks.
    - The landmarks are the dataset's (electrode table's system, ``.pos``,
      ``coordsystem.json``), else the file's own when it states them
      (digitised), else none.
    - The ``.pos`` head points join the file's when the file has fewer."""
    import mne

    said: dict[str, str] = {}
    ctf = _is_ctf(info)
    # -- electrodes -------------------------------------------------------
    if found.electrodes:
        by_plain = {_plain(k): v for k, v in found.electrodes.items()}
        eeg = [i for i in range(len(info["chs"])) if mne.channel_type(info, i) == "eeg"]
        placed_already = sum(1 for i in eeg if _has_position(info["chs"][i]))
        replace = found.electrodes_trusted or placed_already < len(eeg) / 2
        n = 0
        for i in eeg:
            ch = info["chs"][i]
            pos = found.electrodes.get(ch["ch_name"])
            if pos is None:
                pos = by_plain.get(_plain(ch["ch_name"]))
            if pos is None or (not replace and _has_position(ch)):
                continue
            ch["loc"][:3] = pos
            n += 1
        if n:
            said["electrodes"] = found.electrodes_from
    # -- digitised points -------------------------------------------------
    dig = list(info.get("dig") or [])
    file_marks = [d for d in dig if int(d["kind"]) == _CARDINAL]
    rest = [d for d in dig if int(d["kind"]) != _CARDINAL]
    coils_from_marks = []
    if ctf and file_marks:
        # The .hc file's coils, not landmarks.
        coils_from_marks = [np.asarray(d["r"], dtype=float) for d in file_marks]
        file_marks = []
        said["coils"] = f"{len(coils_from_marks)} from the recording (CTF head coils)"
    # The file's own digitisation stands against a copy in the coordinate
    # system file; the electrode table's and the digitiser file's do not.
    use_found = bool(found.landmarks) and not (file_marks and found.landmarks_kind
                                                 == "coordsystem")
    if use_found:
        marks_dig = [d for d in _dig_points(landmarks=found.landmarks)
                     if int(d["kind"]) == _CARDINAL]
        said["landmarks"] = f"from {found.landmarks_from}"
    else:
        marks_dig = file_marks
        if file_marks:
            said["landmarks"] = "from the recording file"
    extra_hpi = list(coils_from_marks)
    have_hpi = sum(1 for d in rest if int(d["kind"]) == _HPI)
    if found.coils and not have_hpi and not coils_from_marks:
        extra_hpi += list(found.coils.values())
        said["coils"] = f"{len(found.coils)} from {found.coils_from}"
    hsp = None
    have_extra = sum(1 for d in rest if int(d["kind"]) == _EXTRA)
    if len(found.head_points) > have_extra:
        hsp = found.head_points
        rest = [d for d in rest if int(d["kind"]) != _EXTRA]
        said["head_points"] = found.head_points_from
    elif have_extra:
        said["head_points"] = f"{have_extra} from the recording file"
    added = _dig_points(hpi=extra_hpi or None, hsp=hsp) if (extra_hpi or hsp is not None) \
        else []
    added = [d for d in added if int(d["kind"]) != _CARDINAL]
    new = list(marks_dig) + rest + added
    if [id(d) for d in new] != [id(d) for d in dig]:
        with info._unlock():
            info["dig"] = new
    if "coils" not in said and have_hpi:
        said["coils"] = f"{have_hpi} from the recording file"
    if "landmarks" not in said:
        said["landmarks"] = "none in the data"
    return said


def _has_position(ch) -> bool:
    p = np.asarray(ch["loc"][:3], dtype=float)
    return bool(np.all(np.isfinite(p)) and np.any(p))


def reader_landmarks(info) -> dict[str, np.ndarray]:
    """NAS/LPA/RPA as MNE reads them from the file (head frame): what MNE
    and mne-bids pair a T1w's ``AnatomicalLandmarkCoordinates`` with
    (``mne_bids.get_head_mri_trans``). On a CTF system these are its head
    coils (MNE's convention); elsewhere the digitised landmarks. A
    coregistration is saved and read back against these, so another tool
    reading the dataset finds the same transform (round 5)."""
    names = {1: "LPA", 2: "NAS", 3: "RPA"}
    out = {}
    for d in info.get("dig") or ():
        if int(d["kind"]) == _CARDINAL and int(d["ident"]) in names:
            out[names[int(d["ident"])]] = np.asarray(d["r"], dtype=float).copy()
    return out


def place_from_dataset(raw, recording) -> dict[str, str]:
    """:func:`dataset_positions` applied to ``raw`` (never raising: a
    dataset whose files cannot be read keeps the recording's own)."""
    try:
        found = dataset_positions(Path(recording), raw.info)
        return apply_positions(raw.info, found)
    except Exception:  # noqa: BLE001 - positions are an addition, never a reason to fail
        import logging

        logging.getLogger(__name__).warning("could not read the dataset's positions for %s",
                                            recording, exc_info=True)
        return {}


__all__ = ["ALS_SYSTEMS", "DatasetPositions", "HEAD_FRAME_SYSTEMS", "LANDMARK_NAMES",
           "MIN_NAMED", "NAMED_MISFIT", "PosFile", "SCALES", "apply", "apply_positions", "beside",
           "coordsystem_of", "dataset_positions", "guess_scale", "landmark_frame",
           "orient_unstated", "place_from_dataset", "read_electrodes", "read_pos",
           "reader_landmarks",
           "system_to_head"]
