"""The coregistration dialog (sensor maps round 2, request 11), on a
synthetic dataset that runs anywhere: an ellipsoid head as the T1w, a MEG
recording whose digitised fiducials and head points lie on it under a known
transform. The dialog estimates the fit on opening, fits the fiducials,
refines, and saves the T1w's landmarks and the coordinate system's
IntendedFor as one undoable step; a view-only folder is never written. The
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


@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("coreg") / "ds"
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
    nib.save(nib.Nifti1Image(data, affine), str(anat / "sub-01_T1w.nii.gz"))
    # The digitisation: on the head, carried into the head frame.
    to_head = np.linalg.inv(_true())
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
    info.set_montage(mne.channels.make_dig_montage(**fids, hsp=hsp, coord_frame="head"))
    raw = mne.io.RawArray(rng.normal(0, 1e-13, (12, 2500)), info, verbose=False)
    raw.save(str(meg / "sub-01_task-rest_meg.fif"), verbose=False)
    (meg / "sub-01_coordsystem.json").write_text(json.dumps(
        {"MEGCoordinateSystem": "ElektaNeuromag", "MEGCoordinateUnits": "m"}))
    return root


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
    dialog = _dialog(qtbot, viewer)
    assert dialog.t1w.name == "sub-01_T1w.nii.gz"
    assert dialog.view is None, "no OpenGL offscreen: no view"
    assert not any(b.isEnabled() for b in dialog.place_buttons.values()), \
        "placing needs the view"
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
    assert "NAS" in dialog.result_note.text(), "the fiducial gaps said"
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
    assert again.how.startswith("From the fiducials recorded")
    assert _error_mm(again) < 3.5


def test_a_view_only_folder_is_never_written(qtbot, dataset):
    viewer = _viewer(qtbot, dataset, read_only=True)
    dialog = _dialog(qtbot, viewer)
    ok, why = dialog.can_save()
    assert not ok and "view only" in why
    assert not dialog.save_button.isEnabled()
    before = {p: p.stat().st_mtime for p in dataset.rglob("*.json")}
    dialog.save()
    assert {p: p.stat().st_mtime for p in dataset.rglob("*.json")} == before
