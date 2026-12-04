"""MOUS's T1w in CTF space, placed by the recording's own transform (sensor
maps round 3, request 6).

Gated on ``BIDS_MANAGER_REAL_MEG_DATA``; the data is MOUS (Mother of all
Unification Studies, Donders) subject A2004, at ``$BIDSMGR_MOUS_DATA`` (the
dataset's root: ``sub-A2004/meg/sub-A2004_task-auditory_meg.ds``,
``sub-A2004/anat/sub-A2004_space-CTF_T1w.nii``). MOUS ships no anatomical
landmarks: its T1w is already in the MEG's CTF frame, which its coordinate
system file says (``IntendedFor``) and its head coil coordinates locate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.compute import coreg

MOUS = Path(os.environ.get("BIDSMGR_MOUS_DATA", "missing"))
MEG = MOUS / "sub-A2004" / "meg" / "sub-A2004_task-auditory_meg.ds"

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(not os.environ.get("BIDS_MANAGER_REAL_MEG_DATA"),
                       reason="BIDS_MANAGER_REAL_MEG_DATA not set"),
    pytest.mark.skipif(not MEG.is_dir(), reason="BIDSMGR_MOUS_DATA does not hold MOUS A2004"),
]


def test_the_t1w_in_ctf_space_is_placed_by_the_recording() -> None:
    """The digitised nasion and left ear, carried by the transform found,
    land on the coordinate system's nasion and left-ear coils (CTF, cm)."""
    mne = pytest.importorskip("mne")
    raw = mne.io.read_raw_ctf(str(MEG), verbose="error")
    t1w, how, trans = coreg.recorded_placement(MEG, MOUS, raw.info)
    assert how == "space" and t1w.name == "sub-A2004_space-CTF_T1w.nii"
    system = json.loads((MEG.parent / "sub-A2004_coordsystem.json").read_text())
    coils = {k: np.asarray(v) / 100.0 for k, v in system["HeadCoilCoordinates"].items()}
    fids = {d["ident"]: d["r"] for d in raw.info["dig"] if d["kind"] == 1}
    np.testing.assert_allclose(coreg.apply(trans, fids[2][None])[0], coils["nasion"],
                               atol=1e-3)
    np.testing.assert_allclose(coreg.apply(trans, fids[1][None])[0], coils["left_ear"],
                               atol=1e-3)
