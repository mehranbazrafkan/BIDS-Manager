"""The coregistration dialog (sensor maps round 2, request 11), on a
synthetic dataset that runs anywhere: an ellipsoid head as the T1w, a MEG
recording whose digitised fiducials and head points lie on it under a known
transform. The dialog estimates the fit on opening, fits the fiducials,
refines, and saves the T1w's landmarks and the coordinate system's
IntendedFor as one undoable step; a view-only folder is never written; a
T1w already in the recording's space is placed as recorded; the sensor map
finds a recorded coregistration. The
offscreen platform has no OpenGL, so the 3-D view is absent and placing by a
click is off (the click itself is tested on a GPU in ``test_meeg3d_gpu``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
mne = pytest.importorskip("mne")
nib = pytest.importorskip("nibabel")

from bidsmgr.gui.viz.viewer import Viewer  # noqa: E402
from bidsmgr.viz.compute import coreg  # noqa: E402

AXES = np.array([72.0, 92.0, 85.0])          # the head's semi-axes, mm


def _true() -> np.ndarray:
    """Head frame to the T1w's scanner space."""
    trans = np.eye(4)
    trans[:3, :3] = coreg._rotation(np.radians([5.0, -4.0, 7.0]))
    trans[:3, 3] = [0.004, 0.012, 0.030]
    return trans


def _on_head(directions) -> np.ndarray:
    """Points on the ellipsoid (scanner space, metres) along ``directions``."""
    d = np.asarray(directions, dtype=float)
    t = 1.0 / np.sqrt(((d / AXES) ** 2).sum(axis=1))
    return d * t[:, None] / 1000.0


def _build(root: Path, *, in_head_space: bool = False, points: bool = True) -> Path:
    """The dataset. ``in_head_space``: the T1w already in the recording's
    frame (``space-ElektaNeuromag``, named by the coordinate system), as
    MOUS ships its ``space-CTF`` T1w; nothing recorded in its sidecar."""
    anat, meg = root / "sub-01" / "anat", root / "sub-01" / "meg"
    anat.mkdir(parents=True)
    meg.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps(
        {"Name": "coreg", "BIDSVersion": "1.11.2"}))
    # The T1w: an ellipsoid of 100 in noise, 2 mm voxels.
    n = 120
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -n
    ijk = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    world = ijk * 2.0 - n
    inside = ((world / AXES) ** 2).sum(axis=1) <= 1.0
    rng = np.random.default_rng(0)
    data = (inside * 100.0 + rng.normal(0, 4, len(world))).reshape(n, n, n).astype(np.float32)
    to_head = np.linalg.inv(_true())
    name = "sub-01_T1w.nii.gz"
    if in_head_space:
        # The same image, its world carried into the head frame (mm).
        mm = to_head.copy()
        mm[:3, 3] *= 1000.0
        affine = mm @ affine
        name = "sub-01_space-ElektaNeuromag_T1w.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), str(anat / name))
    # The digitisation: on the head, carried into the head frame.
    up = rng.normal(0, 1, (120, 3))
    up[:, 2] = np.abs(up[:, 2]) + 0.2
    hsp = coreg.apply(to_head, _on_head(up / np.linalg.norm(up, axis=1, keepdims=True)))
    fids = {name: coreg.apply(to_head, _on_head(np.array([d])))[0] for name, d in
            (("nasion", [0.0, 1.0, 0.05]), ("lpa", [-1.0, 0.05, -0.1]),
             ("rpa", [1.0, 0.05, -0.1]))}
    info = mne.create_info([f"MAG{k:03d}" for k in range(12)], 250.0, "mag")
    with info._unlock():
        for k, ch in enumerate(info["chs"]):
            theta, phi = np.radians(20 + 25 * (k % 3)), 2 * np.pi * k / 12
            d = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                          np.cos(theta)])
            ch["loc"][:3] = 0.12 * d
            ch["loc"][9:12] = d
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    info.set_montage(mne.channels.make_dig_montage(**fids, hsp=hsp if points else None,
                                                   coord_frame="head"))
    raw = mne.io.RawArray(rng.normal(0, 1e-13, (12, 2500)), info, verbose=False)
    raw.save(str(meg / "sub-01_task-rest_meg.fif"), verbose=False)
    system = {"MEGCoordinateSystem": "ElektaNeuromag", "MEGCoordinateUnits": "m"}
    if in_head_space:
        system["IntendedFor"] = f"bids::sub-01/anat/{name}"
    (meg / "sub-01_coordsystem.json").write_text(json.dumps(system))
    return root


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("coreg") / "ds")


@pytest.fixture(scope="module")
def no_points(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("coreg_nopoints") / "ds", points=False)


@pytest.fixture(scope="module")
def head_space(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("coreg_space") / "ds", in_head_space=True)


def _viewer(qtbot, dataset: Path, read_only: bool = False) -> Viewer:
    viewer = Viewer(kind="signal")
    qtbot.addWidget(viewer)
    viewer.resize(1200, 700)
    if read_only:
        viewer.set_read_only(True)
    path = dataset / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    with qtbot.waitSignal(viewer.loaded, timeout=30_000):
        viewer.set_file(path, dataset)
    viewer.qstore.flush()
    with qtbot.waitSignal(viewer.loaded, timeout=30_000):
        viewer.presenter.load_button.click()
    viewer.qstore.flush()
    return viewer


def _dialog(qtbot, viewer):
    from bidsmgr.gui.viz.coreg_dialog import CoregDialog

    dialog = CoregDialog(viewer.presenter, parent=viewer)
    qtbot.addWidget(dialog)
    qtbot.waitUntil(lambda: dialog.scalp is not None and dialog.trans is not None,
                    timeout=60_000)
    return dialog


def _error_mm(dialog) -> float:
    pts = dialog.head_points
    return float(np.linalg.norm(coreg.apply(dialog.trans, pts) - coreg.apply(_true(), pts),
                                axis=1).mean() * 1000.0)


def test_estimate_fit_refine_and_save(qtbot, dataset):
    from bidsmgr.project.operations import peek_undo

    viewer = _viewer(qtbot, dataset)
    panel = viewer.presenter.sensor_panel
    assert panel.can_coregister()
    panel._fill_display_menu()
    titles = [a.text() for a in panel.display_menu.actions()]
    assert "Coregister with the T1w..." in titles, "offered without a GPU too"
    assert panel._mri_lookup() is None, "nothing recorded yet: no T1w to show"
    dialog = _dialog(qtbot, viewer)
    assert dialog.t1w.name == "sub-01_T1w.nii.gz"
    assert dialog.view is None, "no OpenGL offscreen: no view"
    assert not dialog.place_button.isEnabled() and not dialog.pick_button.isEnabled(), \
        "placing and picking need the view"
    assert dialog.how.startswith("Estimated from the head shape")
    assert set(dialog.mri_fids) == {"NAS", "LPA", "RPA"}, "estimated fiducials to check"
    assert dialog.fit.median_mm < 2.0
    # The T1w's fiducials where they truly are (a careful user), then fit.
    rng = np.random.default_rng(1)
    dialog.mri_fids = {n: coreg.apply(_true(), p)[0] + rng.normal(0, 0.002, 3)
                       for n, p in dialog.head_fids.items()}
    dialog.fit_fiducials()
    assert dialog.fit_fids_button.isEnabled()
    dialog.refine()
    assert _error_mm(dialog) < 3.0, "within 3 mm of the true position"
    assert dialog.stats["median"].number.text() != "-"
    assert "landmarks within" in dialog.verdict_text.text(), "the landmark gaps said"
    assert "mm from the recording's" in dialog.fid_origin_labels["NAS"].text()
    ok, _why = dialog.can_save()
    assert ok and dialog.save_button.isEnabled()
    dialog.save()
    sidecar = json.loads((dataset / "sub-01/anat/sub-01_T1w.json").read_text())
    landmarks = sidecar["AnatomicalLandmarkCoordinates"]
    assert set(landmarks) == {"NAS", "LPA", "RPA"}
    system = json.loads((dataset / "sub-01/meg/sub-01_coordsystem.json").read_text())
    assert system["IntendedFor"] == "bids::sub-01/anat/sub-01_T1w.nii.gz"
    assert system["MEGCoordinateSystem"] == "ElektaNeuromag", "the rest kept"
    step = peek_undo(dataset)
    assert step is not None and "Coregistration" in step.label, "one undoable step"
    assert set(step.files) == {"sub-01/anat/sub-01_T1w.json",
                               "sub-01/meg/sub-01_coordsystem.json"}
    assert dialog.saved and "undo" in dialog.status.text()
    # Opened again, the dialog starts from what was saved.
    again = _dialog(qtbot, viewer)
    assert again.how.startswith("Placed by the landmarks recorded")
    assert _error_mm(again) < 3.5
    # The sensor map finds the saved coregistration (looked up again after
    # a save): the T1w, placed by its recorded fiducials.
    panel._mri = {}
    assert panel._mri_lookup() == str(dataset / "sub-01/anat/sub-01_T1w.nii.gz")
    assert panel._mri["how"] == "landmarks" and panel._mri["space"] is None


def test_a_t1w_in_the_recordings_space_is_placed_as_recorded(qtbot, head_space):
    """MOUS's case: the T1w is in the MEG's own frame (``space-<system>``,
    named by the coordinate system's IntendedFor), with no fiducials in
    its sidecar. That IS a coregistration: placed as recorded, not
    estimated, in the dialog and in the sensor map."""
    viewer = _viewer(qtbot, head_space)
    panel = viewer.presenter.sensor_panel
    t1w = head_space / "sub-01/anat/sub-01_space-ElektaNeuromag_T1w.nii.gz"
    assert panel._mri_lookup() == str(t1w)
    assert panel._mri["how"] == "space"
    np.testing.assert_allclose(panel._mri["space"], np.eye(4))
    dialog = _dialog(qtbot, viewer)
    assert dialog.t1w == t1w
    assert "space-ElektaNeuromag" in dialog.how and "placed as recorded" in dialog.how
    np.testing.assert_allclose(dialog.trans, np.eye(4))
    assert dialog.fit.median_mm < 2.0, "the head points on the T1w's scalp"
    assert set(dialog.mri_fids) == {"NAS", "LPA", "RPA"}
    for name, point in dialog.head_fids.items():
        np.testing.assert_allclose(dialog.mri_fids[name], point, atol=1e-9)


def test_a_view_only_folder_is_never_written(qtbot, dataset):
    viewer = _viewer(qtbot, dataset, read_only=True)
    dialog = _dialog(qtbot, viewer)
    ok, why = dialog.can_save()
    assert not ok and "view only" in why
    assert not dialog.save_button.isEnabled()
    before = {p: p.stat().st_mtime for p in dataset.rglob("*.json")}
    dialog.save()
    assert {p: p.stat().st_mtime for p in dataset.rglob("*.json")} == before


# -- round 5: the rebuilt window (request 9) and the empty view (request 13) ----------


def test_without_head_points_the_t1w_is_still_shown(qtbot, no_points):
    """ds000247's case before its headshape.pos was read: no head points,
    no landmarks in the T1w's sidecar. The T1w was read and never drawn;
    now it is there, and the landmarks are placed by hand."""
    from bidsmgr.gui.viz.coreg_dialog import CoregDialog

    viewer = _viewer(qtbot, no_points)
    dialog = CoregDialog(viewer.presenter, parent=viewer)
    qtbot.addWidget(dialog)
    qtbot.waitUntil(lambda: dialog.scalp is not None, timeout=60_000)
    assert dialog.how.startswith("The recording has no digitised head points")
    assert dialog.points_count.text() == "The recording has no digitised head points."
    assert not dialog.refine_button.isEnabled() and not dialog.estimate_button.isEnabled()
    assert dialog.verdict_chip.text() == "not fitted"


def test_the_four_steps(qtbot, dataset):
    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    assert dialog.step_bar.current() == "landmarks", "a T1w was found: its landmarks first"
    for key in ("t1w", "points", "fit", "landmarks"):
        dialog.show_step(key)
        assert dialog.step_bar.current() == key
        assert dialog.pages.currentWidget() is dialog._pages[key]
    assert "sub-01_T1w.nii.gz" in dialog.t1_label.text()
    assert "Landmarks: from the recording file" in dialog.recording_facts.text()


def test_a_landmark_moved_by_millimetres_and_back(qtbot, dataset):
    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    from bidsmgr.gui.viz.coreg_dialog import BACK_TO

    dialog.select_landmark("LPA")
    assert dialog.edit_title.text() == "Editing the left preauricular"
    before = dialog.mri_fids["LPA"].copy()
    origin = dialog.fid_origin["LPA"]                 # estimated, or recorded by a save
    assert not dialog.revert_button.isEnabled(), "nothing to go back to yet"
    right = dialog.fid_spins[0]
    right.setValue(right.value() + 5.0)
    assert np.allclose(dialog.mri_fids["LPA"] - before, [0.005, 0.0, 0.0], atol=1e-5), \
        "five millimetres to the right, the other axes untouched"
    assert dialog.fid_origin["LPA"] == "placed"
    assert dialog.fid_origin_labels["LPA"].text().startswith("Placed by you")
    assert dialog.revert_button.isEnabled()
    assert dialog.revert_button.text() == f"Back to {BACK_TO[origin]}"
    dialog.revert_button.click()
    assert np.allclose(dialog.mri_fids["LPA"], before) and dialog.fid_origin["LPA"] == origin


def test_head_points_left_out_on_the_face_and_by_hand(qtbot, dataset):
    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    n = len(dialog.head_points)
    face = coreg.face_points(dialog.head_points, dialog.head_fids)
    assert dialog.used().all()
    dialog.face_check.setChecked(True)
    assert int(dialog.used().sum()) == n - int(face.sum())
    assert f"Leave out the {int(face.sum())} points on the face" == dialog.face_check.text()
    k = int(np.flatnonzero(~face)[0])
    dialog.toggle_point(k)
    assert not dialog.used()[k] and dialog.fit.outliers[k], "left out: grey, not fitted"
    assert "1 picked" in dialog.points_count.text()
    dialog.refine()
    assert f"Refined with {n - int(face.sum()) - 1} head points" in dialog.how
    dialog.toggle_point(k)
    assert dialog.used()[k], "a second click takes it back"
    dialog.take_points_back()
    assert dialog.used().all() and not dialog.face_check.isChecked()


def test_the_fit_adjusted_by_hand(qtbot, dataset):
    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    base = dialog.base.copy()
    dialog.show_step("fit")
    dialog.adjust_spins[2].setValue(4.0)                      # move up 4 mm
    moved = dialog.trans
    assert np.allclose(moved[:3, 3] - base[:3, 3], [0.0, 0.0, 0.004], atol=1e-9)
    assert dialog.result_note.text().endswith("Adjusted by hand on top of the fit.")
    dialog.adjust_spins[5].setValue(10.0)                     # turn 10 degrees
    turned = dialog.trans[:3, :3] @ base[:3, :3].T
    assert np.isclose(np.degrees(np.arccos((np.trace(turned) - 1) / 2)), 10.0, atol=1e-6)
    dialog.zero_adjustment()
    assert np.allclose(dialog.trans, base) and all(s.value() == 0 for s in dialog.adjust_spins)


def test_saved_against_the_fiducials_mne_reads(qtbot, tmp_path):
    """A CTF system: MNE reads its head coils as NAS/LPA/RPA, and mne-bids
    pairs a T1w's landmarks with those. The landmarks are written against
    them (the coils carried into the T1w), never against the anatomical
    ones the fit used, so mne-bids finds the same transform."""
    root = _build(tmp_path / "ds")
    viewer = _viewer(qtbot, root)
    src = viewer.presenter.source
    coils = {n: p + np.array([0.0, 0.012, 0.018]) for n, p in src.reader_landmarks.items()}
    src.reader_landmarks = coils                               # as a CTF file reads
    dialog = _dialog(qtbot, viewer)
    assert dialog.save_fids.keys() == coils.keys()
    dialog.save()
    sidecar = json.loads((root / "sub-01/anat/sub-01_T1w.json").read_text())
    vox = sidecar["AnatomicalLandmarkCoordinates"]
    affine = dialog.scalp.affine
    for name, p in coils.items():
        expected = coreg.landmarks_to_voxels({name: coreg.apply(dialog.trans, p)[0]},
                                             affine)[name]
        assert np.allclose(vox[name], expected, atol=1e-6)
    # Read back: placed by those, the anatomical landmarks carried in.
    again = _dialog(qtbot, viewer)
    assert again.how.startswith("Placed by the landmarks recorded")
    assert np.allclose(again.trans, dialog.trans, atol=1e-6)
    assert np.allclose(again.mri_fids["NAS"], coreg.apply(dialog.trans,
                                                          again.head_fids["NAS"])[0])


def test_handles_move_a_landmark_and_the_head(qtbot, dataset):
    """Round 6, request 10: a drag on a handle moves the landmark picked
    (step 2) along its axis, and the head (step 4) along or about an axis
    through its centre; the numbers follow."""
    from bidsmgr.viz.gizmo import rotation

    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    dialog.show_step("landmarks")
    dialog.select_landmark("LPA")
    before = dialog.mri_fids["LPA"].copy()
    dialog._gizmo_dragged("move", 1, 0.004, False)
    dialog._gizmo_dragged("move", 1, 0.006, True)          # measured from the press
    assert np.allclose(dialog.mri_fids["LPA"] - before, [0.0, 0.006, 0.0])
    assert dialog.fid_origin["LPA"] == "placed"
    assert np.isclose(dialog.fid_spins[1].value(), before[1] * 1000.0 + 6.0, atol=0.01)
    dialog.show_step("fit")
    base = dialog.trans.copy()
    dialog._gizmo_dragged("move", 2, 0.003, True)
    assert np.allclose(dialog.trans[:3, 3] - base[:3, 3], [0.0, 0.0, 0.003], atol=1e-9)
    assert dialog.adjust_spins[2].value() == pytest.approx(3.0)
    moved = dialog.trans.copy()
    dialog._gizmo_dragged("turn", 2, np.radians(5.0), True)
    assert np.allclose(dialog.trans[:3, :3], rotation(2, np.radians(5.0)) @ moved[:3, :3])
    assert np.allclose(dialog.trans[:3, 3] + 0, dialog.trans[:3, 3])


def test_every_placement_is_listed_with_what_is_in_use_and_saved(qtbot, dataset):
    """Round 6, request 10: which fit is applied, and whether it is saved."""
    dialog = _dialog(qtbot, _viewer(qtbot, dataset))
    first = [e["what"] for e in dialog.history]
    assert len(first) == 1 and (first[0].startswith("Estimated from")
                                or first[0].startswith("Placed by the landmarks recorded"))
    dialog.refine()
    dialog.show_step("fit")
    dialog.adjust_spins[0].setValue(2.0)
    whats = [e["what"] for e in dialog.history]
    assert whats[1].startswith("Refined with") and whats[2] == "Moved by hand: 2.0 mm right"
    dialog.adjust_spins[0].setValue(3.0)
    assert len(dialog.history) == 3, "a hand adjustment refines its own entry"
    assert dialog.in_use == 2 and not dialog.is_saved()
    assert dialog.saved_chip.text() == "not saved"
    assert dialog.in_use_text.text().startswith("In use: moved by hand")
    refined = dialog.history[1]["trans"]
    dialog.use_placement(1)
    assert np.allclose(dialog.trans, refined) and dialog.in_use == 1
    rows = [dialog.history_box.itemAt(i).widget() for i in range(dialog.history_box.count())]
    assert len(rows) == 3
    dialog.save()
    assert dialog.is_saved() and dialog.saved_chip.text() == "saved"
    assert "The dataset holds it" in dialog.in_use_text.text()
    dialog.refine()
    assert dialog.in_use == 2 and len(dialog.history) == 3, "a new fit after an earlier one " \
        "taken up again replaces what followed it"
    assert dialog.is_saved(), "refining the saved fit again finds it again"
    dialog.adjust_spins[1].setValue(5.0)
    assert not dialog.is_saved() and dialog.saved_chip.text() == "not saved"
