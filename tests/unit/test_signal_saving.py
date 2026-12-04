"""Keeping a MEG/EEG view (round 5 of the sensor maps, request 11): a look
applied in one step, a scene of a recording, the command line. Qt-free."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz import reproduce, scenes
from bidsmgr.viz.commands.signal import LOOK_KEYS
from bidsmgr.viz.data.signal import SignalSource
from bidsmgr.viz.scene import Scene, SignalLayer, SourceRef, TracesState
from bidsmgr.viz.store import SceneStore

mne = pytest.importorskip("mne")


def _store(path: Path = Path("/data/ds/sub-01/eeg/sub-01_task-x_eeg.fif")) -> SceneStore:
    names = ["Fz", "Cz", "Pz", "T7", "T8"]
    info = mne.create_info(names, 250.0, "eeg", verbose=False)
    info.set_montage("standard_1020")
    raw = mne.io.RawArray(np.zeros((5, 250 * 60)), info, verbose=False)
    src = SignalSource(path=path, raw=raw, kind="meeg")
    store = SceneStore()
    store.sources = {"sig0": src}
    scene = Scene()
    scene.sources = {"sig0": SourceRef(id="sig0", path=str(path), kind="signal")}
    scene.layers = [SignalLayer(id="sig", source="sig0", name=path.name)]
    scene.traces = TracesState()
    store.replace_scene(scene)
    return store


def test_a_look_in_one_undoable_step_what_cannot_apply_left_out() -> None:
    store = _store()
    look = {"count": 3, "scale": 2.5, "butterfly": True, "sensors": True,
            "sensor_view": {"outline": "around", "names": True}, "ch_type": "grad",
            "lp": 400.0, "t0": 30.0}
    store.run("traces.look_apply", state=look)
    tr = store.scene.traces
    assert (tr.count, tr.scale, tr.butterfly, tr.sensors) == (3, 2.5, True, True)
    assert tr.sensor_view.outline == "around" and tr.sensor_view.names
    assert tr.ch_type == "all", "a type this recording lacks is not applied"
    assert tr.lp is None, "a cut-off above its Nyquist frequency is not applied"
    assert tr.t0 == 0.0, "the stretch is not a look"
    store.undo()
    assert store.scene.traces == TracesState()


def test_a_scene_of_a_recording(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    rec = root / "sub-01" / "eeg" / "sub-01_task-x_eeg.fif"
    store = _store(rec)
    store.run("traces.look_apply", state={"count": 4, "sensors": True})
    store.run("time.set", t0=12.0)
    store.run("traces.regions", regions=["left temporal", "right temporal"])
    data = scenes.signal_snapshot(store.scene, rec, root, "temporal check")
    assert data["kind"] == "signal" and data["base"] == "sub-01/eeg/sub-01_task-x_eeg.fif"
    assert data["look"]["count"] == 4 and set(data["look"]) == set(LOOK_KEYS)
    assert data["t0"] == 12.0 and data["regions"] == ["left temporal", "right temporal"]
    assert data["picks"] is None, "regions say it; the picks follow from them"
    path = scenes.save(root, data)
    image_scene = scenes.scene_path(root, "an image")
    image_scene.write_text(json.dumps({"name": "an image", "base": "x.nii.gz"}))
    assert scenes.list_scenes(root, kind="signal") == [("temporal check", path)]
    assert scenes.list_scenes(root) == [("an image", image_scene)], "images by default"


def test_the_command_line_of_a_recording() -> None:
    store = _store()
    store.run("traces.look_apply", state={"count": 4, "sensors": True})
    store.run("time.set", t0=12.0)
    store.run("traces.pick", names=["Fz", "Cz"])
    plan = reproduce.signal_plan(store)
    assert plan["commands"] == [("traces.look_apply", {"state": {"count": 4, "sensors": True}}),
                                ("time.set", {"t0": 12.0}),
                                ("traces.pick", {"names": ["Fz", "Cz"]})]
    text = reproduce.signal_shell(store, style="posix", screenshot="out.png")
    assert text.startswith("bidsmgr-view /data/ds/sub-01/eeg/sub-01_task-x_eeg.fif \\\n")
    assert "--run traces.look_apply 'state={\"count\":4,\"sensors\":true}'" in text
    assert text.endswith("--screenshot out.png")
    args = reproduce.parse_shell(text)
    assert args[0] == "/data/ds/sub-01/eeg/sub-01_task-x_eeg.fif" and "--screenshot" in args, \
        "the arguments bidsmgr-view's main() takes"
    assert reproduce.signal_shell(store, style="windows").count("\n") == 0
