"""Channels shown by brain region (round 5 of the sensor maps, request 7):
``traces.regions`` sets the picks from the regions the sensor map draws; a
pick by name clears them. Qt-free."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.commands.signal import region_map
from bidsmgr.viz.data.signal import SignalSource
from bidsmgr.viz.scene import Scene, SignalLayer, SourceRef, TracesState
from bidsmgr.viz.store import SceneStore

mne = pytest.importorskip("mne")

NAMES = ["Fp1", "Fp2", "Fz", "C3", "Cz", "C4", "T7", "T8", "P3", "Pz", "P4", "O1", "O2", "EOG"]


def _store() -> SceneStore:
    info = mne.create_info(NAMES, 100.0, ["eeg"] * 13 + ["eog"], verbose=False)
    info.set_montage("standard_1020", on_missing="ignore")
    raw = mne.io.RawArray(np.zeros((len(NAMES), 500)), info, verbose=False)
    src = SignalSource(path=Path("sub-01_task-x_eeg.fif"), raw=raw, kind="meeg")
    store = SceneStore()
    store.sources = {"sig0": src}
    scene = Scene()
    scene.sources = {"sig0": SourceRef(id="sig0", path=str(src.path), kind="signal")}
    scene.layers = [SignalLayer(id="sig", source="sig0", name=src.path.name)]
    scene.traces = TracesState()
    store.replace_scene(scene)
    return store


def test_the_regions_as_the_map_draws_them() -> None:
    store = _store()
    regions = region_map(store.sources["sig0"])
    assert regions["Fp1"] == ("left", "frontal") and regions["Cz"] == ("midline", "central")
    assert regions["T8"] == ("right", "temporal") and "EOG" not in regions, "no place, no region"
    assert region_map(store.sources["sig0"]) is regions, "worked out once"


def test_showing_regions_picks_their_channels() -> None:
    store = _store()
    store.run("traces.regions", regions=["left frontal", "midline frontal", "right frontal"])
    assert store.scene.traces.picks == ["Fp1", "Fp2", "Fz"]
    store.run("traces.regions", regions=["left central", "left temporal"])
    assert store.scene.traces.picks == ["C3", "T7"]
    assert store.scene.traces.regions == ["left central", "left temporal"]
    store.run("traces.pick", names=["Cz", "O1"])
    assert store.scene.traces.regions == [], "a pick by name: no longer by region"
    store.run("traces.regions", regions=["left occipital"])
    store.run("traces.regions", regions=[])
    assert store.scene.traces.picks is None, "every channel again"
    with pytest.raises(ValueError):
        store.run("traces.regions", regions=["upper frontal"])
    store.undo()
    assert store.scene.traces.picks == ["O1"], "undoable"
