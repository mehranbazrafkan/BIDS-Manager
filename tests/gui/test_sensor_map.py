"""The sensor map beside the traces (phase 5 and round 2): offered when a
recording has positions, the signal at the cursor and QC measures mapped
(grouped, explained), a click shows the channel highlighted, bad channels
crossed, three outlines, names, one colour map, hidden from its corner."""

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
    assert "EEG: amplitude at" in canvas.caption and "mean over the page" in canvas.caption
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


def _menu_titles(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_a_qc_measure(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    panel = p.sensor_panel
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    assert [m.key for m in panel.available_measures("eeg")] == ["signal"], \
        "measures only once QC has run"
    panel._fill_value_menu()
    titles = _menu_titles(panel.value_menu)
    assert "Amplitude at the time cursor" in titles and "QUALITY MEASURES" in titles
    viewer.run("traces.sensors", show="std_z")
    viewer.qstore.flush()
    assert panel.canvas.message.startswith("Run QC")
    viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: p.quality_result() is not None, timeout=30_000)
    viewer.qstore.flush()
    canvas = panel.canvas
    qtbot.waitUntil(lambda: canvas._image is not None, timeout=10_000)
    assert canvas.caption == "EEG: STD, robust z-score within the type" and canvas.signed
    assert panel.value_button.text().startswith("STD, robust z-score")
    offered = [m.key for m in panel.available_measures("eeg")]
    assert offered[0] == "signal" and {"std", "ptp", "std_z", "ptp_z", "slope"} <= set(offered)
    assert "head_mm" not in offered, "no head distance for EEG"
    # Grouped by purpose, each choice explained.
    panel._fill_value_menu()
    titles = _menu_titles(panel.value_menu)
    for heading in ("SIGNAL", "AMPLITUDE", "SPECTRUM"):
        assert heading in titles
    assert titles.index("AMPLITUDE") < titles.index("Standard deviation (STD)") < \
        titles.index("SPECTRUM") < titles.index("Aperiodic exponent (1/f slope)")
    chosen = [a for a in panel.value_menu.actions() if a.isCheckable() and a.isChecked()]
    assert [a.text() for a in chosen] == ["STD, robust z-score within the type"]
    assert all(a.toolTip() for a in panel.value_menu.actions() if a.isCheckable())
    # STD in the signal's own unit.
    viewer.run("traces.sensors", show="std")
    viewer.qstore.flush()
    assert canvas.unit == "µV" and not canvas.signed
    assert np.nanmax(canvas.values) > 1.0, "microvolts, not volts"


def test_what_the_map_shows_is_explained(qtbot, placed):
    from bidsmgr.gui.viz.panels import explain_popup

    viewer = _loaded(qtbot, placed)
    panel = viewer.presenter.sensor_panel
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    panel.info_button.click()
    menu, label = explain_popup.last_shown()
    assert "Amplitude at the time cursor" in label.text()
    assert "Clough-Tocher" in label.text(), "how it is computed"
    menu.close()
    assert panel.value_button.toolTip(), "the chooser says what it is too"


def test_the_three_outlines_and_names(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    panel = viewer.presenter.sensor_panel
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    assert canvas.outline and np.allclose(np.linalg.norm(canvas.grid.boundary, axis=1), 1.0)
    viewer.run("traces.sensor_view", outline="around")
    viewer.qstore.flush()
    qtbot.waitUntil(lambda: canvas._image is not None, timeout=10_000)
    assert np.linalg.norm(canvas.xy, axis=1).max() > 1.0, "the lowest electrodes outside"
    assert np.linalg.norm(canvas.grid.boundary, axis=1).min() > 1.0, "and the map with them"
    viewer.run("traces.sensor_view", outline="none", names=True)
    viewer.qstore.flush()
    qtbot.waitUntil(lambda: canvas._image is not None, timeout=10_000)
    assert canvas.outline == {}, "no head"
    canvas.repaint()
    assert canvas.labels[NAMES.index("Cz")] == "Cz"
    assert canvas.names_drawn >= len(NAMES) // 2, "the names painted"
    panel._fill_display_menu()
    titles = _menu_titles(panel.display_menu)
    assert {"Sensors inside the head", "Sensors around the head, as placed",
            "Sensor layout, no head", "Channel names", "Colour map"} <= set(titles)
    checked = [a.text() for a in panel.display_menu.actions() if a.isChecked()]
    assert "Sensor layout, no head" in checked and "Channel names" in checked


def test_one_colour_map_for_every_value(qtbot, placed):
    from bidsmgr.viz.compute import colormaps

    viewer = _loaded(qtbot, placed)
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    background = viewer.ctx.theme.plot_background
    assert np.array_equal(canvas.lut(), colormaps.sensor_lut("rdbu", background)), \
        "red-blue by default, for a signed value"
    viewer.run("traces.sensor_view", colormap="viridis", reverse=True)
    viewer.qstore.flush()
    assert np.array_equal(canvas.lut(), colormaps.sensor_lut("viridis", background, True))
    viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: viewer.presenter.quality_result() is not None, timeout=30_000)
    viewer.run("traces.sensors", show="std")
    viewer.qstore.flush()
    qtbot.waitUntil(lambda: canvas._image is not None and "STD" in canvas.caption,
                    timeout=10_000)
    assert not canvas.signed
    assert np.array_equal(canvas.lut(), colormaps.sensor_lut("viridis", background, True)), \
        "an unsigned value in the same colour map"


def test_a_clicked_sensor_highlights_its_trace(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    viewer.trigger("traces.sensors")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    canvas.clicked.emit(("Cz",))
    viewer.qstore.flush()
    traces = viewer.presenter.traces
    shown = [traces.source.ch_names[c] for c in traces._shown]
    k = shown.index("Cz")
    pen = traces._curves[k].opts["pen"]
    warning = viewer.ctx.theme.token("warning", "#d29922").lower()
    assert pen.color().name() == warning, "the whole trace in the highlight colour"
    other = traces._curves[(k + 1) % len(shown)].opts["pen"]
    assert other.color().name() != warning and pen.widthF() > other.widthF()
    assert traces._curves[k].zValue() > traces._curves[(k + 1) % len(shown)].zValue()
    assert traces.focus_rect() is None, "no stretch outlined: the trace itself is"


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


@pytest.fixture
def meg_and_eeg(tmp_path) -> Path:
    """12 magnetometers on a sphere (head frame) and 19 EEG electrodes."""
    rng = np.random.default_rng(1)
    names = [f"MAG{k:03d}" for k in range(12)] + NAMES
    info = mne.create_info(names, SFREQ, ["mag"] * 12 + ["eeg"] * len(NAMES), verbose=False)
    info.set_montage("standard_1020", on_missing="ignore")
    with info._unlock():
        for k in range(12):
            theta, phi = np.deg2rad(20 + 40 * (k % 3) / 2), 2 * np.pi * k / 12
            d = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                          np.cos(theta)])
            info["chs"][k]["loc"][:3] = 0.12 * d
            info["chs"][k]["loc"][9:12] = d
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    n = int(30 * SFREQ)
    data = rng.normal(0, 1, (len(names), n)) * np.r_[np.full(12, 2e-13), np.full(19, 1e-5)][:, None]
    path = tmp_path / "sub-04_task-rest_meg.fif"
    mne.io.RawArray(data, info, verbose=False).save(str(path), verbose=False)
    return path


def test_another_type_never_shows_the_last_types_map(qtbot, meg_and_eeg):
    viewer = _loaded(qtbot, meg_and_eeg)
    p = viewer.presenter
    viewer.run("traces.sensors", value=True, ch_type="mag")
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    assert len(canvas.pairs) == 12 and "MEG mag" in canvas.caption
    combo = p.sensor_panel.type_combo
    assert [combo.itemData(i) for i in range(combo.count())] == ["mag", "eeg"]
    viewer.run("traces.sensors", ch_type="eeg")
    viewer.qstore.flush()
    assert canvas.message == "Reading the page..." or "EEG" in canvas.caption, \
        "while EEG is read, never the magnetometers' map under the electrodes"
    qtbot.waitUntil(lambda: canvas._image is not None and "EEG" in canvas.caption,
                    timeout=20_000)
    assert len(canvas.pairs) == len(NAMES) == canvas.values.size


def test_without_a_gpu_the_map_stays_2d(qtbot, placed):
    """The offscreen test platform has no OpenGL: no 3-D view is made, none
    offered, and asking for it keeps the map (the real GPU render is checked
    in ``test_meeg3d_gpu.py`` on a desktop session)."""
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    panel = p.sensor_panel
    assert panel.view3d is None and panel.layout_button is None
    viewer.run("traces.sensors", value=True)
    viewer.run("traces.sensor_view", layout="both")
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    assert viewer.scene.traces.sensor_view.layout == "both", \
        "remembered for a machine that can draw it"
    assert panel.canvas.isVisible()
    panel._fill_display_menu()
    titles = _menu_titles(panel.display_menu)
    assert "3-D VIEW" not in titles and "No transparency" not in titles
