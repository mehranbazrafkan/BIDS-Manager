"""The sensor map beside the traces (phase 5): offered when a recording has
positions, the signal at the cursor and QC measures mapped, a click shows
the channel, bad channels crossed, hidden from its corner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
mne = pytest.importorskip("mne")

from bidsmgr.gui.viz.viewer import Viewer  # noqa: E402

SFREQ = 250.0
NAMES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
         "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def _write(path: Path, names, montage: bool) -> Path:
    rng = np.random.default_rng(0)
    n = int(60 * SFREQ)
    t = np.arange(n) / SFREQ
    # A field that rises from back to front, plus noise of each electrode's own.
    info = mne.create_info(list(names), SFREQ, "eeg", verbose=False)
    if montage:
        info.set_montage("standard_1020", on_missing="ignore")
        front = np.array([ch["loc"][1] for ch in info["chs"]])
        front = front / (np.abs(front).max() or 1.0)
    else:
        front = np.linspace(-1, 1, len(names))
    data = 20e-6 * front[:, None] * np.sin(2 * np.pi * 0.2 * t)[None, :]
    data += 2e-6 * rng.normal(0, 1, (len(names), n))
    mne.io.RawArray(data, info, verbose=False).save(str(path), verbose=False)
    return path


@pytest.fixture
def placed(tmp_path) -> Path:
    return _write(tmp_path / "sub-01_task-rest_eeg.fif", NAMES, True)


@pytest.fixture
def unplaced(tmp_path) -> Path:
    return _write(tmp_path / "sub-02_task-rest_eeg.fif", [f"E{k}" for k in range(8)], False)


def _loaded(qtbot, path: Path) -> Viewer:
    viewer = Viewer(kind="signal")
    qtbot.addWidget(viewer)
    viewer.resize(1200, 700)
    with qtbot.waitExposed(viewer):
        viewer.show()
    with qtbot.waitSignal(viewer.loaded, timeout=30_000):
        viewer.set_file(path, path.parent)
    viewer.qstore.flush()
    with qtbot.waitSignal(viewer.loaded, timeout=30_000):
        viewer.presenter.load_button.click()
    viewer.qstore.flush()
    return viewer


def _map_shown(qtbot, viewer):
    canvas = viewer.presenter.sensor_panel.canvas
    qtbot.waitUntil(lambda: canvas._image is not None, timeout=20_000)
    return canvas


def test_offered_only_where_sensors_are_placed(qtbot, placed, unplaced):
    viewer = _loaded(qtbot, unplaced)
    assert not viewer.action("traces.sensors").isEnabled(), "no positions, no map"
    viewer = _loaded(qtbot, placed)
    action = viewer.action("traces.sensors")
    assert action.isEnabled() and not action.isChecked()
    assert not viewer.presenter.sensor_panel.isVisible()


def test_the_signal_at_the_cursor(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    assert viewer.action("traces.sensors").isChecked()
    assert p.sensor_panel.isVisible()
    canvas = _map_shown(qtbot, viewer)
    assert len(canvas.pairs) == len(NAMES)
    assert canvas.signed and canvas.unit == "µV"
    assert "EEG at" in canvas.caption and "mean over the page" in canvas.caption
    first = canvas.values.copy()
    # The field turns over every 2.5 s: another moment, another map, from
    # the page already read.
    viewer.run("cursor.time", t=1.25)
    viewer.qstore.flush()
    assert not viewer.ctx.jobs.running("sensors")
    assert "1.25" in canvas.caption
    later = canvas.values.copy()
    assert not np.allclose(first, later)
    fz, oz = NAMES.index("Fz"), NAMES.index("O1")
    assert np.sign(later[fz]) != np.sign(later[oz]), "front and back opposite"


def test_a_click_shows_the_channel(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    canvas.repaint()
    k = NAMES.index("Cz")
    xs, ys = canvas._to_px(canvas._square, canvas.xy[k, 0], canvas.xy[k, 1])
    assert canvas.sensor_at(float(xs), float(ys)) == k
    assert canvas.describe(k).startswith("Cz: ")
    canvas.clicked.emit(("Cz",))
    viewer.qstore.flush()
    assert viewer.scene.traces.focus.channel == "Cz"
    canvas.repaint()
    assert canvas.focus == "Cz", "the outlined channel is ringed on the map"


def test_bad_channels_are_crossed(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    viewer.run("channels.toggle_bad", name="T7")
    viewer.qstore.flush()
    assert "T7" in canvas.bad


def test_a_qc_measure(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    combo = p.sensor_panel.value_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["signal"], \
        "measures only once QC has run"
    viewer.run("traces.sensors", show="std_z")
    viewer.qstore.flush()
    assert p.sensor_panel.canvas.message.startswith("Run QC")
    viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: p.quality_result() is not None, timeout=30_000)
    viewer.qstore.flush()
    canvas = p.sensor_panel.canvas
    qtbot.waitUntil(lambda: canvas._image is not None, timeout=10_000)
    assert canvas.caption == "EEG: Level against its type" and canvas.signed
    offered = [combo.itemData(i) for i in range(combo.count())]
    assert offered[0] == "signal" and "std_z" in offered and "slope" in offered
    assert "head_mm" not in offered, "no head distance for EEG"


def test_hidden_from_its_corner_and_with_the_traces(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    p.sensor_panel.close_button.click()
    viewer.qstore.flush()
    assert not viewer.scene.traces.sensors and not p.sensor_panel.isVisible()
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    p._maximise_qc(True)
    assert not p.map_split.isVisible(), "QC maximised takes the map's room too"
    p._maximise_qc(False)
    assert p.sensor_panel.isVisible()


def test_remembered_for_the_next_recording(qtbot, placed, tmp_path):
    viewer = _loaded(qtbot, placed)
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    viewer.presenter._memory_timer.timeout.emit()
    other = _write(tmp_path / "sub-03_task-rest_eeg.fif", NAMES, True)
    again = _loaded(qtbot, other)
    assert again.scene.traces.sensors
    _map_shown(qtbot, again)


def test_without_a_gpu_the_map_stays_2d(qtbot, placed):
    """The offscreen test platform has no OpenGL: no 3-D view is made, none
    offered, and asking for it keeps the map (the real GPU render is checked
    with QOffscreenSurface on a Mac, see QMRI_MEG_PROGRESS.md)."""
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    panel = p.sensor_panel
    assert panel.view3d is None and panel.three_d_button is None
    viewer.run("traces.sensors", value=True, three_d=True)
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    assert viewer.scene.traces.sensors_3d, "remembered for a machine that can draw it"
    assert panel.stack.currentWidget() is panel.canvas
    assert not panel.view_button.isVisible()
