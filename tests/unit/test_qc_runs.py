"""QC runs kept with the dataset, and QC's own marks (round 5 of the sensor
maps, requests 2 and 3): ``viz.qc_runs`` and the ``qc.mark`` / ``qc.unmark``
commands. Qt-free."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz import qc_runs
from bidsmgr.viz.commands.signal import bad_channels, bad_spans
from bidsmgr.viz.data.signal import SignalSource
from bidsmgr.viz.scene import Scene, SignalLayer, SourceRef, Span, TracesState
from bidsmgr.viz.settings import MeegQcSettings
from bidsmgr.viz.store import SceneStore

mne = pytest.importorskip("mne")


def _result() -> dict:
    return {"summary": "2 channels flagged", "channels": [
        {"name": "a", "reasons": ["flat"]}, {"name": "b", "reasons": ["noisy", "line noise"]},
        {"name": "c", "reasons": []}],
        "flagged": np.array([True, False, True]),
        "segment_kinds": [["muscle"], [], ["jump", "muscle"]]}


def test_a_run_says_what_it_found_and_how_it_differed() -> None:
    settings = MeegQcSettings().model_dump(mode="json")
    run = qc_runs.make_run(settings, _result(), now=dt.datetime(2026, 1, 2, 9, 5))
    assert run["found"]["channels"] == {"flat": ["a"], "noisy": ["b"], "line noise": ["b"]}
    assert run["found"]["segments"] == {"BAD_muscle": 2}, "jump and muscle: labelled muscle"
    title, detail = qc_runs.describe(run)
    assert title == "02 Jan 2026 09:05: 2 channels, 2 segments flagged"
    assert detail.startswith("Default parameters.")
    stricter = dict(settings, noisy_z=2.5, segment_s=4.0)
    _t, detail = qc_runs.describe(qc_runs.make_run(stricter, _result()))
    assert detail.startswith("Parameters: Segment (epoch) length: 4 (default 2); "
                             "Noisy-channel threshold: 2.5 (default 3)")


def test_runs_kept_in_the_dataset_newest_first(tmp_path: Path) -> None:
    rec = tmp_path / "sub-01" / "meg" / "sub-01_task-x_meg.fif"
    a = qc_runs.make_run({"x": 1}, _result(), now=dt.datetime(2026, 1, 1))
    b = qc_runs.make_run({"x": 2}, _result(), now=dt.datetime(2026, 1, 2))
    runs = qc_runs.add_run(qc_runs.add_run([], a), b)
    path = qc_runs.save_runs(tmp_path, rec, runs)
    assert path == tmp_path / ".bidsmgr/viz/qc/sub-01__meg__sub-01_task-x_meg.fif.json"
    assert [r["id"] for r in qc_runs.load_runs(tmp_path, rec)] == [b["id"], a["id"]]
    again = qc_runs.make_run({"x": 1}, _result(), now=dt.datetime(2026, 1, 3))
    runs = qc_runs.add_run(runs, again)
    assert [r["id"] for r in runs] == [again["id"], b["id"]], "the same parameters: one run"
    marked = qc_runs.with_marks(runs, b["id"], {"channels": ["a"], "segments": [(1, 2, "BAD_")]})
    assert marked[1]["marks"] == {"channels": ["a"], "segments": [[1, 2, "BAD_"]]}
    assert qc_runs.without(marked, b["id"])[0]["id"] == again["id"]
    qc_runs.save_runs(tmp_path, rec, [])
    assert not path.exists() and qc_runs.load_runs(tmp_path, rec) == []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ not json")
    assert qc_runs.load_runs(tmp_path, rec) == [], "an unreadable file: no runs, no error"
    assert json.dumps(runs)


def _store() -> SceneStore:
    info = mne.create_info(["a", "b", "c"], 100.0, "eeg", verbose=False)
    raw = mne.io.RawArray(np.zeros((3, 6000)), info, verbose=False)
    src = SignalSource(path=Path("sub-01_task-x_eeg.fif"), raw=raw, kind="meeg")
    store = SceneStore()
    store.sources = {"sig0": src}
    scene = Scene()
    scene.sources = {"sig0": SourceRef(id="sig0", path=str(src.path), kind="signal")}
    scene.layers = [SignalLayer(id="sig", source="sig0", name=src.path.name)]
    scene.traces = TracesState()
    store.replace_scene(scene)
    return store


def test_qc_marks_are_its_own_and_come_back_off_in_one_step() -> None:
    store = _store()
    store.run("channels.toggle_bad", name="c")                       # by hand
    changed = store.run("qc.mark", channels=["a", "c"],
                        segments=[(1.0, 2.0, "muscle"), (3.0, 1.0, "BAD_muscle"),
                                  (10.0, 1.0, "jump")])
    assert "traces.qc_marks" in changed
    marks = store.scene.traces.qc_marks
    assert marks.channels == ["a"], "a channel marked by hand stays the user's"
    assert [(sp.onset, sp.duration, sp.label) for sp in marks.segments] == [
        (1.0, 3.0, "BAD_muscle"), (10.0, 1.0, "BAD_jump")], "touching ones merged"
    store.run("annotate.add", onset=20.0, duration=1.0, label="eye")
    store.run("qc.unmark")
    assert bad_channels(store) == {"c"}
    assert [sp.label for sp in bad_spans(store)] == ["BAD_eye"]
    assert not store.scene.traces.qc_marks.channels
    store.undo()
    assert bad_channels(store) == {"a", "c"} and len(bad_spans(store)) == 3, "one step"


def test_unmark_part_of_what_qc_marked() -> None:
    store = _store()
    store.run("qc.mark", channels=["a", "b"], segments=[(1.0, 1.0, "muscle"),
                                                        (5.0, 1.0, "jump")])
    store.run("qc.unmark", channels=["a"], segments=False)
    assert bad_channels(store) == {"b"} and len(bad_spans(store)) == 2
    store.run("qc.unmark", channels=[], labels=["jump"])
    assert [sp.label for sp in bad_spans(store)] == ["BAD_muscle"]
    assert store.scene.traces.qc_marks.segments == [Span(onset=1.0, duration=1.0,
                                                         label="BAD_muscle")]
    assert store.run("qc.unmark", channels=["c"], segments=False) == frozenset(), \
        "never a channel QC did not mark"
