"""MEG sidecars completed from the recording, after mne-bids.

mne-bids writes ``DewarPosition: "n/a"``, ``HeadCoilFrequency: []``,
``Manufacturer: "Elekta"`` for a MEGIN TRIUX, no hardware filters, no model
or serial number, and nothing about MaxFilter on a processed copy, although
the recording holds all of it. This pass reads the recording
(``recording_meta.meg_header``) and fills what mne-bids left empty; the
recorded values behind each decision go into ``RecordedValues`` (plan
section 9.1). It never replaces a real value mne-bids wrote, except the two
the recording decides better: the maker of a TRIUX (MEGIN, D9) and whether
the head coils ran (measured). A value the user states is written later by
the metadata step and wins.

It also links each recording to the empty room of its day
(``AssociatedEmptyRoom``, worked out over the whole conversion by
:func:`empty_room_links`) and keeps the coordinate system's two lists apart:
mne-bids lists the head coils among the anatomical landmarks and the
landmarks among the head coils (D7).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from ..recording_meta.meg_config import DEFAULT, MegConfig

log = logging.getLogger(__name__)

#: The anatomical landmarks BIDS names (D7).
LANDMARKS = ("NAS", "LPA", "RPA")
#: A value mne-bids writes when it does not know.
_EMPTY = (None, "", "n/a", [], {})
#: What mne-bids writes as the maker of every MEGIN system.
_OLD_MAKER = "Elekta"
#: The file extension mne-bids keeps for each MEG source.
_EXTENSIONS = {".fif": ".fif", ".ds": ".ds", ".con": ".con", ".sqd": ".sqd", ".kdf": ".kdf"}


def merge_meg_fields(current: dict, found: dict, *, empty_room: str = "") -> dict:
    """``current`` (what mne-bids wrote) completed with ``found`` (from the
    recording, :func:`~bidsmgr.recording_meta.meg_header.sidecar_fields`).
    Returns a new dict; keys keep their order, new ones are appended."""
    out = dict(current)
    for key, value in found.items():
        if key == "Manufacturer":
            if out.get(key) in _EMPTY or out.get(key) == _OLD_MAKER:
                out[key] = value
        elif key == "ContinuousHeadLocalization":
            out[key] = value          # measured, so it replaces mne-bids' reading
        elif key == "SoftwareFilters":
            have = out.get(key)
            merged = dict(have) if isinstance(have, dict) else {}
            merged.update(value)
            out[key] = merged
        elif key == "RecordedValues":
            have = out.get(key)
            merged = dict(have) if isinstance(have, dict) else {}
            merged.update(value)
            out[key] = merged
        elif out.get(key) in _EMPTY:
            out[key] = value
    if empty_room and out.get("AssociatedEmptyRoom") in _EMPTY:
        out["AssociatedEmptyRoom"] = empty_room
    return out


def separate_coordinates(coordsystem: dict) -> dict:
    """The coordinate system with anatomical landmarks only among the
    landmarks and head coils only among the coils (D7)."""
    out = dict(coordsystem)
    marks = out.get("AnatomicalLandmarkCoordinates")
    if isinstance(marks, dict):
        out["AnatomicalLandmarkCoordinates"] = {k: v for k, v in marks.items() if k in LANDMARKS}
    coils = out.get("HeadCoilCoordinates")
    if isinstance(coils, dict):
        out["HeadCoilCoordinates"] = {k: v for k, v in coils.items() if k not in LANDMARKS}
    return out


def empty_room_links(df) -> dict[str, str]:
    """``{bids_name: AssociatedEmptyRoom URI}`` for the MEG recordings of a
    conversion: each is linked to the empty-room recording (``task-noise``) of
    its own day, the nearest in time when there are several, wherever it is
    (the participant's folder or a shared ``sub-emptyroom``). A day without an
    empty room links nothing."""
    if df is None or not len(df) or "datatype" not in df.columns:
        return {}
    meg = df[df["datatype"].astype(str) == "meg"]
    rooms: list[tuple[str, Optional[datetime], str]] = []
    others: list[tuple[str, str, Optional[datetime]]] = []
    for _, row in meg.iterrows():
        name = str(row.get("bids_name") or "")
        when = _time(row.get("recording_time"))
        day = when.date().isoformat() if when else ""
        if "_task-noise_" in f"_{name}_":
            uri = _uri(row, name)
            if uri and day:
                rooms.append((day, when, uri))
        elif name and day:
            others.append((name, day, when))
    out: dict[str, str] = {}
    for name, day, when in others:
        same_day = [(abs((w - when).total_seconds()) if (w and when) else 0.0, uri)
                    for d, w, uri in rooms if d == day]
        if same_day:
            out[name] = min(same_day)[1]
    return out


def _time(value) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when.replace(tzinfo=None)


def _uri(row, name: str) -> str:
    """The ``bids::`` URI of the recording ``row`` will be written as."""
    participant = str(row.get("participant_id") or "")
    if not participant.startswith("sub-"):
        return ""
    session = str(row.get("session") or "")
    source = str(row.get("source_file") or "")
    suffix = Path(source).suffix.lower()
    extension = _EXTENSIONS.get(suffix, ".fif")
    parts = [participant] + ([session] if session.startswith("ses-") else []) + ["meg",
                                                                                 name + extension]
    return "bids::" + "/".join(parts)


def enrich_meg_sidecars(staging: Path, tasks: Iterable, *, config: MegConfig = DEFAULT,
                        empty_rooms: Optional[dict[str, str]] = None) -> int:
    """Complete every staged MEG sidecar of one subject from its recording.
    Returns the number of files changed."""
    from ..recording_meta.meg_header import read_meg_header, sidecar_fields

    changed = 0
    folders: set[Path] = set()
    for task in tasks:
        if getattr(task, "datatype", "") != "meg" or not getattr(task, "basename", ""):
            continue
        sidecar = _find_sidecar(Path(staging), task.basename)
        if sidecar is None:
            continue
        folders.add(sidecar.parent)
        try:
            header = read_meg_header(Path(task.source_files[0]), config=config)
        except Exception as exc:  # noqa: BLE001 - the recording converted; its facts are extra
            log.warning("%s: the MEG header could not be read (%s)", task.basename, exc)
            continue
        current = json.loads(sidecar.read_text(encoding="utf-8"))
        merged = merge_meg_fields(current, sidecar_fields(header, config),
                                  empty_room=(empty_rooms or {}).get(task.basename, ""))
        if merged != current:
            sidecar.write_text(json.dumps(merged, indent=4) + "\n", encoding="utf-8")
            changed += 1
    for folder in sorted(folders):
        for path in sorted(folder.glob("*_coordsystem.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            fixed = separate_coordinates(data)
            if fixed != data:
                path.write_text(json.dumps(fixed, indent=4) + "\n", encoding="utf-8")
                changed += 1
    return changed


def _find_sidecar(staging: Path, basename: str) -> Optional[Path]:
    hits = sorted(staging.rglob(f"{basename}.json"))
    return hits[0] if hits else None


__all__ = ["LANDMARKS", "empty_room_links", "enrich_meg_sidecars", "merge_meg_fields",
           "separate_coordinates"]
