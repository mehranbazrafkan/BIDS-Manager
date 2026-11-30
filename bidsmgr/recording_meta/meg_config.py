"""Every number and choice behind what BIDS Manager reads from a MEG recording.

How a recorded gantry angle becomes BIDS's ``DewarPosition``, how strong a
peak at a head-coil frequency must be to say the coils ran during the
recording, and where an empty-room recording goes. One model for every front
end: Settings > Convert (MEG), ``bidsmgr-scan`` / ``bidsmgr-convert
--meg-config`` (JSON), and Python; the same field hints as ``qc/config.py``,
so the Settings page draws itself. Pure data, Qt-free; validation clamps
rather than rejects.

The defaults are the ones decided with the Oldenburg MEG lab (2026-11-30,
plan ``QMRI_MEG_TOPOGRAPHY_QC_PLAN.md`` section 4.1): MEGIN measures the
gantry angle FROM HORIZONTAL, 0 supine, 60 the lower seated position, 68 the
upper; up to 10 degrees is supine, 31 and above upright, and between them the
liquefaction position, which says nothing about the participant and is asked.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import ConfigDict, Field

from ..qc.config import _hint, _num, _Section


class MegDewar(_Section):
    """How a recorded gantry angle becomes upright or supine."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True,
                              title="Dewar position (MEGIN)")

    use_file_ranges: bool = Field(
        True, title="Use the positions the recording defines",
        description="Newer MEGIN acquisition software writes its own named gantry "
                    "positions into each recording (Supine, Reclined, Upright, with their "
                    "angles); older software writes ranges. When they are there, they "
                    "decide; the numbers below are used only when a recording has none.")
    supine_max_deg: int = _num(
        10, "Supine up to",
        "A gantry angle at or below this, measured from horizontal, is supine.",
        0, 45, step=1, unit="degrees")
    upright_min_deg: int = _num(
        31, "Upright from",
        "A gantry angle at or above this is upright (MEGIN's 60 and 68 degree seated "
        "positions both). Between the two limits is the liquefaction position: the "
        "dewar position is then left for you to state.",
        10, 90, step=1, unit="degrees")


class MegHeadCoils(_Section):
    """When the head-position coils count as running during the recording."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True,
                              title="Head-position coils")

    peak_ratio: int = _num(
        100, "A coil runs when its peak is",
        "The power at a coil's frequency against the median of the frequencies around "
        "it, in the magnetometers. Coils switched on stand out a hundred thousand times "
        "and more; switched off they stay near 1.",
        5, 100000, step=5, unit="times its surroundings")
    windows: int = _num(
        3, "Windows read",
        "Short stretches read from the start, middle and end of the recording; a coil "
        "must run in all of them for continuous head localisation.",
        1, 5, step=1, unit="windows")
    window_s: float = _num(
        2.0, "Each window lasts",
        "Longer reads cost more and separate neighbouring coil frequencies better.",
        0.5, 10.0, step=0.5, unit="s")


class MegEmptyRoom(_Section):
    """What an empty-room recording is called and where it goes."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True,
                              title="Empty-room recordings")

    place: Literal["subject", "shared"] = Field(
        "subject", title="An empty-room recording goes",
        description="Into the participant's own folder as task-noise, linked from the "
                    "recordings of the same day by AssociatedEmptyRoom; or into a shared "
                    "sub-emptyroom/ses-<date> folder that every recording of that day "
                    "points to. Each row can be changed in the table.",
        **_hint(labels={"subject": "The participant's folder (task-noise)",
                        "shared": "A shared sub-emptyroom, one session per day"}))


class MegConfig(_Section):
    """The whole configuration."""

    dewar: MegDewar = Field(default_factory=MegDewar)
    head_coils: MegHeadCoils = Field(default_factory=MegHeadCoils)
    empty_room: MegEmptyRoom = Field(default_factory=MegEmptyRoom)


DEFAULT = MegConfig()


def key(config: MegConfig) -> str:
    """A short fingerprint of a configuration."""
    return hashlib.sha1(config.model_dump_json().encode()).hexdigest()[:12]


def load_json(text: str) -> MegConfig:
    """A configuration from JSON (unknown keys ignored, numbers clamped)."""
    return MegConfig.model_validate(json.loads(text or "{}"))


__all__ = ["DEFAULT", "MegConfig", "MegDewar", "MegEmptyRoom", "MegHeadCoils", "key",
           "load_json"]
