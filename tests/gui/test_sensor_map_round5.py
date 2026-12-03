"""Round 5 of the sensor maps, in the real signal viewer: each QC run its
own (request 2), QC runs kept with the dataset and opened again or deleted,
the QC parameters kept and restored (request 3), and the map opening on the
amplitude when the remembered measure needs QC (request 8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pyqtgraph")
mne = pytest.importorskip("mne")

from bidsmgr.gui.viz.bridge import SettingsHub  # noqa: E402
from bidsmgr.viz import qc_runs  # noqa: E402

from .test_sensor_map import _loaded, _write, earlier_defaults  # noqa: E402,F401

NAMES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
         "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


@pytest.fixture
def dataset(tmp_path) -> Path:
    """A recording in a BIDS dataset (runs are kept only in one)."""
    (tmp_path / "dataset_description.json").write_text(json.dumps(
        {"Name": "t", "BIDSVersion": "1.10.0"}))
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    return _write(eeg / "sub-01_task-rest_eeg.fif", NAMES, True)


def _qc(qtbot, viewer):
    p = viewer.presenter
    if not viewer.scene.traces.quality:
        viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: p.quality_result() is not None, timeout=30_000)
    viewer.qstore.flush()
    return p.quality_result()


def _flag(res, names):
    """QC's findings made deterministic: ``names`` flat, nothing else."""
    for c in res["channels"]:
        c["reasons"] = ["flat"] if c["name"] in names else []


def _rerun(qtbot, viewer):
    p = viewer.presenter
    old = p.quality_result()
    p.recheck_quality()
    qtbot.waitUntil(lambda: p.quality_result() is not None and p.quality_result() is not old,
                    timeout=30_000)
    viewer.qstore.flush()
    return p.quality_result()


def test_a_new_run_takes_back_what_the_last_one_marked(qtbot, dataset):
    """Request 2: re-run with other parameters and the channels the last run
    marked stayed bad, grey, left out of the new check and out of reach of
    Unmark. Now a run takes back the last one's marks first; a channel marked
    by hand stays, and only it is left out of the new check."""
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    res = _qc(qtbot, viewer)
    _flag(res, {"Fp1", "T7"})
    assert p.mark_channels() == 2
    viewer.run("channels.toggle_bad", name="O2")                  # by hand
    viewer.qstore.flush()
    assert {"Fp1", "T7", "O2"} <= set(viewer.scene.traces.bads)
    res = _rerun(qtbot, viewer)
    tr = viewer.scene.traces
    assert set(tr.bads) == {"O2"}, "the last run's marks taken back, the hand's kept"
    assert not tr.qc_marks.channels
    checked = {c["name"] for c in res["channels"]}
    assert {"Fp1", "T7"} <= checked and "O2" not in checked, "checked again, all but O2"
    viewer.store.undo()                                          # the take-back is undoable
    viewer.qstore.flush()


def test_qc_runs_are_kept_opened_again_and_deleted(qtbot, dataset):
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    res = _qc(qtbot, viewer)
    root = dataset.parents[2]
    runs = qc_runs.load_runs(root, dataset)
    assert len(runs) == 1 and runs[0]["id"] == p._qc_run_id
    assert (root / ".bidsmgr" / "viz" / "qc").is_dir()
    _flag(res, {"Fp1", "T7"})
    p.mark_channels()
    viewer.qstore.flush()
    first = qc_runs.load_runs(root, dataset)[0]
    assert sorted(first["marks"]["channels"]) == ["Fp1", "T7"], "the run keeps what was marked"
    # Another run, stricter.
    SettingsHub.instance().update(lambda s: setattr(s.meeg_qc, "noisy_z", 2.0))
    qtbot.waitUntil(lambda: len(qc_runs.load_runs(root, dataset)) == 2, timeout=30_000)
    viewer.qstore.flush()
    assert not viewer.scene.traces.bads, "the first run's marks taken back"
    # The menu lists both, the one on screen ticked.
    p._fill_qc_runs_menu()
    titles = [a for a in p._qc_runs_menu.actions() if a.isCheckable()]
    assert len(titles) == 2 and titles[0].isChecked() and not titles[1].isChecked()
    assert "Kept in the dataset" in p._qc_runs_menu.actions()[-1].text()
    # Opened again: its parameters, computed again, its marks back.
    assert p.open_qc_run(first["id"])
    qtbot.waitUntil(lambda: p._qc_run_id == first["id"] and p.quality_result() is not None,
                    timeout=30_000)
    viewer.qstore.flush()
    assert SettingsHub.instance().settings.meeg_qc.noisy_z == 3.0
    assert {"Fp1", "T7"} <= set(viewer.scene.traces.bads)
    assert sorted(viewer.scene.traces.qc_marks.channels) == ["Fp1", "T7"]
    # Deleted: one, then every run.
    other = next(r for r in qc_runs.load_runs(root, dataset) if r["id"] != first["id"])
    assert p.delete_qc_runs(other["id"]) == 1
    assert [r["id"] for r in qc_runs.load_runs(root, dataset)] == [first["id"]]
    assert p.delete_qc_runs() == 1
    assert qc_runs.load_runs(root, dataset) == [] and p._qc_run_id is None
    assert {"Fp1", "T7"} <= set(viewer.scene.traces.bads), "only the record goes"


def test_outside_a_dataset_runs_stay_in_memory(qtbot, tmp_path):
    path = _write(tmp_path / "sub-01_task-rest_eeg.fif", NAMES, True)
    viewer = _loaded(qtbot, path)
    p = viewer.presenter
    _qc(qtbot, viewer)
    assert len(p.qc_runs()) == 1
    assert not (tmp_path / ".bidsmgr").exists(), "nothing written into the folder"
    p._fill_qc_runs_menu()
    assert "Kept for this session" in p._qc_runs_menu.actions()[-1].text()


def test_qc_parameters_are_kept_and_can_be_restored(qtbot, dataset):
    """Request 3: the parameters are the viewer's settings, kept for the
    next recording and the next session; said in the QC section, with
    Restore defaults beside Check again."""
    viewer = _loaded(qtbot, dataset)
    controls = viewer.presenter.controls
    assert "next time BIDS Manager opens" in controls.qc_kept.text()
    SettingsHub.instance().update(lambda s: setattr(s.meeg_qc, "noisy_z", 2.25))
    SettingsHub.reset_instance()                         # a new session reads the store
    assert SettingsHub.instance().settings.meeg_qc.noisy_z == 2.25
    viewer2 = _loaded(qtbot, dataset)
    assert viewer2.ctx.settings.meeg_qc.noisy_z == 2.25, "the next recording too"
    viewer2.presenter.controls.qc_restore.click()
    viewer2.qstore.flush()
    assert SettingsHub.instance().settings.meeg_qc.noisy_z == 3.0


def test_a_remembered_qc_measure_opens_as_the_amplitude(qtbot, dataset):
    """Request 8: the map was empty, saying to run QC; it opens on the
    amplitude at the cursor, ready to use, and its menu runs QC."""
    viewer = _loaded(qtbot, dataset)
    _qc(qtbot, viewer)
    viewer.run("traces.sensors", value=True, show="std_z")
    viewer.qstore.flush()
    viewer.presenter._remember()                        # as the 400 ms timer does
    viewer2 = _loaded(qtbot, dataset)
    tr = viewer2.scene.traces
    assert tr.sensors and tr.sensors_value == "signal"
    panel = viewer2.presenter.sensor_panel
    qtbot.waitUntil(lambda: bool(panel.canvas.scales) and not panel.canvas.message,
                    timeout=20_000)
    assert panel.canvas.caption.startswith("EEG: amplitude at")
    panel._fill_value_menu()
    run = next(a for a in panel.value_menu.actions() if a.text().startswith("Run QC"))
    assert run.isEnabled()
    run.trigger()
    viewer2.qstore.flush()
    assert viewer2.scene.traces.quality, "choosing it runs QC"


def test_restore_defaults_in_the_sensor_window(qtbot, dataset):
    """Request 4: one button puts the display, the zoom and the 3-D turn
    back; the channel type and what is mapped stay."""
    from bidsmgr.viz.scene import SensorView

    viewer = _loaded(qtbot, dataset)
    panel = viewer.presenter.sensor_panel
    viewer.run("traces.sensors", value=True, show="signal")
    viewer.run("traces.sensor_view", outline="around", names=True, colormap="viridis",
               reverse=True, regions=False)
    viewer.qstore.flush()
    canvas = panel.canvas
    qtbot.waitUntil(lambda: bool(canvas.scales), timeout=20_000)
    canvas.zoom_at(canvas.width() / 2, canvas.height() / 2, 3.0)
    assert canvas.zoom > 1
    assert panel.restore_button.toolTip().startswith("Restore defaults")
    panel.restore_button.click()
    viewer.qstore.flush()
    assert viewer.scene.traces.sensor_view == SensorView()
    assert canvas.zoom == 1.0 and viewer.scene.traces.sensors


def test_channels_shown_by_brain_region(qtbot, dataset):
    """Request 7: the Regions menu shows only the channels of chosen lobes,
    on a side; the button says so; Every region lifts the filter."""
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    menu = p._region_buttons[0].menu()
    p._fill_regions_menu(menu)
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert "Frontal (7)" in texts and "Occipital (2)" in texts
    frontal = next(a for a in menu.actions() if a.text().startswith("Frontal"))
    frontal.trigger()
    viewer.qstore.flush()
    assert viewer.scene.traces.picks == ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"]
    assert p._region_buttons[0].text() == "Regions: Frontal"
    p._fill_regions_menu(menu)
    left = next(a for a in menu.actions() if a.text() == "Left")
    left.trigger()
    viewer.qstore.flush()
    assert viewer.scene.traces.picks == ["Fp1", "F7", "F3"]
    assert p._region_buttons[0].text() == "Regions: Frontal (left)"
    p._fill_regions_menu(menu)
    next(a for a in menu.actions() if a.text().startswith("Every region")).trigger()
    viewer.qstore.flush()
    assert viewer.scene.traces.picks is None and p._region_buttons[0].text() == "Regions"


def test_a_click_on_the_legend_shows_that_region(qtbot, dataset):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    viewer = _loaded(qtbot, dataset)
    panel = viewer.presenter.sensor_panel
    viewer.run("traces.sensors", value=True, show="signal")
    viewer.run("traces.sensor_view", outline="none", regions=True)
    viewer.qstore.flush()
    canvas = panel.canvas
    qtbot.waitUntil(lambda: bool(canvas._legend_hits), timeout=20_000)
    rect, lobe = next((r, lb) for r, lb in canvas._legend_hits if lb == "temporal")
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     rect.center().toPoint())
    viewer.qstore.flush()
    assert viewer.scene.traces.picks == ["T7", "T8"]
    qtbot.waitUntil(lambda: canvas.chosen_regions == ["temporal"], timeout=5000)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     rect.center().toPoint())
    viewer.qstore.flush()
    assert viewer.scene.traces.picks is None, "clicked again: every channel"


# -- request 11: keeping a MEG/EEG view -------------------------------------------------


def _save_titles(p):
    menu = p.save_button.menu()
    p._fill_save_menu(menu)
    return menu, [a.text() for a in menu.actions() if not a.isSeparator()]


def test_the_save_menu_offers_what_the_image_viewer_does(qtbot, dataset):
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    _menu, titles = _save_titles(p)
    for title in ("Save a screenshot...", "Save a figure of a panel",
                  "Save the look as a preset...", "Save a scene in this dataset...",
                  "Show the command line...", "Restore every viewer default..."):
        assert title in titles, title
    assert p.figure_widget() is p.dock, "the screenshot is the whole arrangement"


def test_a_look_saved_applied_and_deleted(qtbot, dataset):
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    viewer.run("traces.count", n=5)
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    p.save_look("five with the map")
    assert SettingsHub.instance().settings.signal_presets["five with the map"]["count"] == 5
    viewer.run("traces.count", n=12)
    viewer.run("traces.sensors", value=False)
    viewer.qstore.flush()
    _menu, titles = _save_titles(p)
    assert "Apply a preset" in titles and "Delete a preset" in titles
    assert p.apply_look("five with the map")
    tr = viewer.scene.traces
    assert tr.count == 5 and tr.sensors
    p.delete_look("five with the map")
    assert "five with the map" not in SettingsHub.instance().settings.signal_presets


def test_a_scene_of_the_recording_saved_and_opened(qtbot, dataset):
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    viewer.run("time.set", t0=20.0)
    viewer.run("traces.regions", regions=["left frontal", "right frontal",
                                          "midline frontal"])
    viewer.qstore.flush()
    path = p.save_scene("frontal at 20 s")
    root = dataset.parents[2]
    assert path == root / ".bidsmgr" / "viz" / "scenes" / "frontal at 20 s.json"
    viewer2 = _loaded(qtbot, dataset)
    p2 = viewer2.presenter
    _menu, titles = _save_titles(p2)
    assert "Open a scene of this dataset" in titles
    assert p2.open_scene(path)
    viewer2.qstore.flush()
    tr = viewer2.scene.traces
    assert tr.t0 == 20.0 and tr.regions == ["left frontal", "midline frontal", "right frontal"]
    assert tr.picks == ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"]


def test_the_command_line_and_a_panel_figure(qtbot, dataset, tmp_path):
    from PyQt6.QtGui import QImage

    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    viewer.run("traces.sensors", value=True, show="signal")
    viewer.qstore.flush()
    dlg = p.show_command_line()
    qtbot.addWidget(dlg)
    assert list(dlg.texts) == ["Open", "Screenshot"]
    assert "--run traces.look_apply" in dlg.texts["Open"]
    assert dlg.texts["Screenshot"].rstrip().endswith("--screenshot figure.png")
    canvas = p.sensor_panel.canvas
    qtbot.waitUntil(lambda: bool(canvas.scales), timeout=20_000)
    out = p.save_panel_figure("map", tmp_path / "map.png", scale=2.0, transparent=False)
    image = QImage(str(out))
    assert image.width() == 2 * canvas.width() and image.height() == 2 * canvas.height()
    traces = p.save_panel_figure("traces", tmp_path / "traces.png", scale=1.0,
                                 transparent=True)
    assert QImage(str(traces)).hasAlphaChannel()
