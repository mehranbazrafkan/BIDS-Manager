"""Round 6 of the sensor maps, the Qt-free half: results kept with the
dataset (request 7), QC runs found by parameters and inputs, layouts by
levels with the user's own kept (request 3), the sensor map's defaults and
words (9a to 9f), and the coregistration handles (request 10)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz import dock as dk
from bidsmgr.viz import qc_cache, qc_runs
from bidsmgr.viz.gizmo import AXES, Gizmo, Handle, rotation
from bidsmgr.viz.scene import DockNode, Scene, SensorView


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "t"}))
    rec = tmp_path / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    rec.parent.mkdir(parents=True)
    rec.write_bytes(b"0123456789")
    return tmp_path


def _rec(root: Path) -> Path:
    return root / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"


# -- the cache ------------------------------------------------------------------------


def test_anything_a_check_returns_packs_and_comes_back() -> None:
    value = {"times": np.arange(5.0), "flags": np.array([True, False]),
             "kinds": np.array([["a"], ["b", "c"]], dtype=object),
             "band": (1.0, 40.0), "by_int": {1: "one", 2: (3, 4)}, "nan": float("nan"),
             "scalar": np.float32(2.5), "nested": [{"x": np.zeros((2, 2))}], "none": None,
             "path": Path("/x/y")}
    arrays: dict = {}
    text = json.dumps(qc_cache.pack(value, arrays))
    back = qc_cache.unpack(json.loads(text), arrays)
    assert np.array_equal(back["times"], value["times"])
    assert back["flags"].dtype == bool
    assert back["kinds"].dtype == object and list(back["kinds"][1]) == ["b", "c"]
    assert back["band"] == (1.0, 40.0) and back["by_int"] == {1: "one", 2: (3, 4)}
    assert np.isnan(back["nan"]) and back["scalar"] == 2.5 and back["none"] is None
    assert np.array_equal(back["nested"][0]["x"], np.zeros((2, 2)))
    assert back["path"] == "/x/y"


def test_a_kept_result_holds_while_file_key_and_version_do(dataset: Path, monkeypatch) -> None:
    rec = _rec(dataset)
    root = qc_cache.writable_root(dataset)
    assert root == dataset
    key = {"settings": {"a": 1}, "exclude": ["X"]}
    path = qc_cache.store(root, rec, "meeg-qc-1", key, {"v": np.arange(3)})
    assert path == dataset / ".bidsmgr/viz/cache/sub-01__meg__sub-01_task-rest_meg.fif.meeg-qc-1.npz"
    assert np.array_equal(qc_cache.fetch(root, rec, "meeg-qc-1", key)["v"], np.arange(3))
    assert qc_cache.has(root, rec, "meeg-qc-1", key)
    # Other parameters: not this result.
    assert qc_cache.fetch(root, rec, "meeg-qc-1", {**key, "exclude": []}) is None
    # The recording changed: computed again.
    stat = rec.stat()
    os.utime(rec, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    assert qc_cache.fetch(root, rec, "meeg-qc-1", key) is None
    qc_cache.store(root, rec, "meeg-qc-1", key, {"v": 1})
    # Another version of the checks: computed again.
    monkeypatch.setattr(qc_cache, "VERSION", qc_cache.VERSION + 1)
    assert qc_cache.fetch(root, rec, "meeg-qc-1", key) is None


def test_nothing_is_kept_outside_a_dataset_or_in_a_folder_open_view_only(tmp_path: Path,
                                                                         dataset: Path) -> None:
    assert qc_cache.writable_root(tmp_path / "nowhere") is None
    assert qc_cache.writable_root(dataset, read_only=True) is None
    assert qc_cache.store(None, _rec(dataset), "x", {}, 1) is None
    assert qc_cache.fetch(None, _rec(dataset), "x", {}) is None
    assert not (dataset / ".bidsmgr").exists()


def test_a_directory_recording_is_identified_by_its_files(tmp_path: Path) -> None:
    ds = tmp_path / "x_meg.ds"
    ds.mkdir()
    (ds / "a.meg4").write_bytes(b"12")
    first = qc_cache.identity(ds)
    (ds / "a.meg4").write_bytes(b"1234")
    assert qc_cache.identity(ds) != first and qc_cache.identity(ds)["files"] == 1


def test_drop_removes_the_named_entries_only(dataset: Path) -> None:
    rec = _rec(dataset)
    for what in ("meeg-qc-1", "meeg-qc-2", "check"):
        qc_cache.store(dataset, rec, what, {}, 1)
    assert qc_cache.drop(dataset, rec, "meeg-qc-", keep=("meeg-qc-2",)) == 1
    left = sorted(p.name.split(".")[-2] for p in (dataset / qc_cache.CACHE).glob("*.npz"))
    assert left == ["check", "meeg-qc-2"]


# -- QC runs ------------------------------------------------------------------------


def _result() -> dict:
    return {"summary": "2 channels", "channels": [{"name": "A", "reasons": ["flat"]}],
            "flagged": np.array([True, False]), "segment_kinds": [["muscle"], []],
            "times": np.array([0.0, 2.0])}


def test_a_run_is_found_by_its_parameters_and_what_it_ran_on(dataset: Path) -> None:
    rec = _rec(dataset)
    inputs = {"sfreq": 1000.0, "n_times": 5, "exclude": [], "line_freq": 50.0}
    run = qc_runs.make_run({"segment_s": 2.0}, _result(), inputs=inputs)
    runs = qc_runs.add_run([], run)
    assert qc_runs.find_run(runs, {"segment_s": 2.0}, inputs) is run
    assert qc_runs.find_run(runs, {"segment_s": 2.0}, {**inputs, "exclude": ["A"]}) is None
    other = qc_runs.make_run({"segment_s": 2.0}, _result(), inputs={**inputs, "exclude": ["A"]})
    runs = qc_runs.add_run(runs, other)
    assert len(runs) == 2, "the same parameters on other inputs is another run"
    qc_runs.keep_result(dataset, rec, run, _result())
    back = qc_runs.kept_result(dataset, rec, run)
    assert back["summary"] == "2 channels" and back["flagged"].tolist() == [True, False]
    # A deleted run's result goes with it.
    qc_runs.save_runs(dataset, rec, [other])
    assert qc_runs.kept_result(dataset, rec, run) is None


# -- layouts by levels ------------------------------------------------------------


def test_a_large_view_on_any_side() -> None:
    views = ["axial", "sagittal", "coronal"]
    for side, (split, first) in {"left": ("row", "axial"), "right": ("row", None),
                                 "top": ("column", "axial"),
                                 "bottom": ("column", None)}.items():
        tree = dk.views_block(views, hero=True, hero_side=side)
        assert tree.split == split
        assert (tree.items[0].panel == "axial") == (first == "axial")
        rects = dk.rects(tree, 0, 0, 1, 1)
        big = rects["axial"]
        assert big[2] * big[3] > 0.5, f"{side}: the large view is large"


def test_the_time_course_and_quality_panel_along_any_edge() -> None:
    shown = {"sagittal", "coronal", "axial", "graph", "quality"}
    for graph in dk.EDGES:
        for quality in dk.EDGES:
            tree = dk.volume_tree(graph=graph, quality=quality)
            assert dk.edge_of(tree, "quality", dk.VOLUME, shown=shown) == quality
            # With the quality panel hidden, the time course is along its edge.
            assert dk.edge_of(tree, "graph", dk.VOLUME, shown=shown - {"quality"}) == graph


def test_large_view_tiles_on_the_right_and_bottom() -> None:
    from bidsmgr.viz import layouts as L

    right = L.tile_rects(3, 1000, 600, hero=True, hero_fraction=0.6, hero_side="right", gap=0)
    assert right[0] == (400.0, 0.0, 600.0, 600.0) and right[1][0] == 0.0
    bottom = L.tile_rects(3, 1000, 600, hero=True, hero_fraction=0.5, hero_side="bottom", gap=0)
    assert bottom[0][1] == 300.0 and bottom[1][1] == 0.0


def _store():
    from bidsmgr.viz.store import SceneStore

    return SceneStore(Scene())


def test_the_users_arrangement_is_kept_when_another_is_chosen() -> None:
    store = _store()
    own = dk.insert(dk.volume_tree(), "graph", "sagittal", "left", spec=dk.VOLUME)
    store.run("layout.dock", layout=own.model_dump())
    lay = store.scene.layout
    assert lay.dock is not None and dk.same(lay.custom, lay.dock)
    store.run("layout.set", arrangement="grid")
    assert lay.dock is None and lay.custom is not None, "set aside, not forgotten"
    store.run("layout.dock", own=True)
    assert lay.dock is not None and dk.describe(lay.dock) == dk.describe(dk.normalise(
        own, dk.VOLUME))
    store.run("layout.dock", auto=True)
    assert lay.dock is None and lay.custom is not None
    store.run("layout.dock", forget=True)
    assert lay.custom is None
    with pytest.raises(ValueError):
        store.run("layout.dock", own=True)


def test_the_signal_viewers_own_arrangement_is_kept_beside_the_presets() -> None:
    store = _store()
    tr = store.scene.traces
    assert dk.preset_of(tr.dock) == "sensors-right" and tr.dock_custom is None
    store.run("traces.dock", move="sensors", target="traces", side="left")
    own = tr.dock.model_copy(deep=True)
    assert dk.preset_of(own) == "" and dk.same(tr.dock_custom, own)
    store.run("traces.dock", preset="columns")
    assert dk.preset_of(tr.dock) == "columns" and dk.same(tr.dock_custom, own)
    store.run("traces.dock", own=True)
    assert dk.same(tr.dock, own)
    store.run("traces.dock", forget=True)
    assert tr.dock_custom is None


def test_a_remembered_own_arrangement_comes_back() -> None:
    from bidsmgr.viz.memory import restore_traces

    own = dk.insert(dk.preset("sensors-right"), "sensors", "traces", "left")
    state = restore_traces({"width": 10.0}, {"dock_custom": own.model_dump()}, None)
    assert dk.same(DockNode.model_validate(state["dock_custom"]), dk.normalise(own))
    state = restore_traces({"width": 10.0}, {"dock_custom": {"split": "bad"}}, None)
    assert state.get("dock_custom") is None


# -- the sensor map ---------------------------------------------------------------


def test_the_sensor_maps_defaults() -> None:
    view = SensorView()
    assert view.outline == "none" and view.boxes_bare, "2-D: no head, sensors as boxes"
    assert view.style == "squares", "3-D: each coil its own square"
    assert "off" not in SensorView.model_fields["mri"].annotation.__args__


def _neuromag_info():
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    info = mne.create_info(["MEG0111", "MEG0112", "MLC11-4408", "EEG001"], 1000.0,
                           ["mag", "grad", "mag", "eeg"])
    with info._unlock():
        info["chs"][0]["coil_type"] = FIFF.FIFFV_COIL_VV_MAG_T3
        info["chs"][1]["coil_type"] = FIFF.FIFFV_COIL_VV_PLANAR_T1
        info["chs"][2]["coil_type"] = FIFF.FIFFV_COIL_CTF_GRAD
    return info


def test_a_sensor_is_named_by_its_type() -> None:
    from bidsmgr.viz.data.sensors import sensor_words

    words = sensor_words(_neuromag_info())
    assert words == {"MEG0111": "magnetometer", "MEG0112": "planar gradiometer",
                     "MLC11-4408": "axial gradiometer", "EEG001": "EEG electrode"}


def test_how_the_head_sat_in_the_helmet() -> None:
    from bidsmgr.viz.data.sensors import head_pose, pose_words

    from mne.transforms import Transform

    info = _neuromag_info()
    assert head_pose({}) is None and pose_words(None) == ""
    trans = np.eye(4)
    trans[:3, :3] = rotation(2, np.radians(8.0))                # the helmet's front turned left
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", trans)
    pose = head_pose(info)
    assert pose["turn"] == pytest.approx(8.0) and abs(pose["nod"]) < 1e-9
    assert pose_words(pose) == "turned 8\N{DEGREE SIGN} to the right"
    tilted = np.eye(4)
    tilted[:3, :3] = rotation(0, np.radians(-5.0))              # the helmet's front down
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", tilted)
    assert pose_words(head_pose(info)) == "tilted back 5\N{DEGREE SIGN}"
    with info._unlock():
        info["dev_head_t"] = Transform("meg", "head", np.eye(4))
    assert pose_words(head_pose(info)) == "", "a head sitting straight says nothing"


def test_qc_marks_what_it_finds_by_default() -> None:
    from bidsmgr.viz.settings import QcSettings

    assert QcSettings().mark_found is True


# -- the coregistration handles -----------------------------------------------------


def _camera():
    """A camera on +z looking down at the origin (x right, y up on screen)."""
    view = np.eye(4)
    view[2, 3] = -1.0
    f, near, far = 1.0 / np.tan(np.radians(15.0)), 0.1, 10.0
    proj = np.array([[f, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])
    return view, proj


def test_a_handle_is_found_where_it_is_drawn() -> None:
    view, proj = _camera()
    g = Gizmo(np.zeros(3), 0.1, turns=True)
    s = g.screen(view, proj, 400, 400)
    tip_x = s["tips"][0]
    mid = (s["centre"] + tip_x) / 2
    assert g.handle_at(view, proj, 400, 400, *mid, 6) == Handle("move", 0)
    # The z arrow points at the camera: drawn as a dot, never picked.
    assert np.hypot(*(s["tips"][2] - s["centre"])) < 4.0
    ring = s["rings"][2][9]
    assert g.handle_at(view, proj, 400, 400, *ring, 6) == Handle("turn", 2)
    assert g.handle_at(view, proj, 400, 400, 5, 5, 6) is None


def test_a_drag_measures_along_the_arrow_and_about_the_ring() -> None:
    view, proj = _camera()
    g = Gizmo(np.zeros(3), 0.1, turns=True)
    s = g.screen(view, proj, 400, 400)
    c, tip = s["centre"], s["tips"][0]
    assert g.move_amount(0, view, proj, 400, 400, c, tip) == pytest.approx(0.1)
    assert g.move_amount(0, view, proj, 400, 400, tip, c) == pytest.approx(-0.1)
    # Counter-clockwise as seen from +z is a right-handed turn about z.
    start = c + np.array([50.0, 0.0])
    now = c + np.array([0.0, -50.0])                         # screen y runs down
    assert g.turn_amount(2, view, proj, 400, 400, start, now) == pytest.approx(np.pi / 2)


def test_rotation_is_right_handed() -> None:
    assert np.allclose(rotation(2, np.pi / 2) @ AXES[0], AXES[1])
    assert np.allclose(rotation(0, np.pi / 2) @ AXES[1], AXES[2])


def test_a_turn_by_the_ring_keeps_the_move_and_composes_the_angles() -> None:
    from bidsmgr.viz.compute import coreg

    t, r = [1.0, 2.0, 3.0], [5.0, -3.0, 10.0]
    assert np.allclose(coreg.rotation_degrees(coreg.rigid(t, r)), r)
    moved, turned = coreg.rigid_turned(t, r, 0, np.radians(7.0))
    assert moved == t
    assert np.allclose(coreg.rigid((0, 0, 0), turned)[:3, :3],
                       rotation(0, np.radians(7.0)) @ coreg.rigid((0, 0, 0), r)[:3, :3])


# -- the MRI check kept with its maps --------------------------------------------------


def test_the_anatomical_check_is_kept_with_its_maps(dataset: Path) -> None:
    from bidsmgr.qc import live
    from bidsmgr.qc.config import DEFAULT
    from bidsmgr.qc.types import Finding, Metric, QCMap, QCResult

    image = dataset / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"not read")
    res = QCResult(path=str(image), kind="anat", suffix="T1w",
                   metrics=[Metric(key="snr", title="SNR", value=12.5)],
                   findings=[Finding("x", "X", "warning", "words", None)],
                   maps={"brain": QCMap("brain", "Brain", np.ones((3, 3, 3), np.uint8),
                                        np.eye(4), labels={1: "brain"})},
                   facts={"shape": [3, 3, 3]})
    assert live.keep(dataset, image, res, DEFAULT) is not None
    assert live.has_kept(dataset, image, DEFAULT)
    back = live.kept(dataset, image, DEFAULT)
    assert back.value("snr") == 12.5 and back.findings[0].level == "warning"
    assert back.maps["brain"].data.shape == (3, 3, 3) and back.maps["brain"].labels == {1: "brain"}
    changed = DEFAULT.model_copy(update={"bold": DEFAULT.bold.model_copy(
        update={"tsnr_low": DEFAULT.bold.tsnr_low + 5.0})})
    assert live.kept(dataset, image, changed) is None, "another configuration checks again"
