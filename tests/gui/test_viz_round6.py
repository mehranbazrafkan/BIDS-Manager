"""Round 6 of the sensor maps, in the real viewers: the Layout menus by levels
with diagrams at their own size and a legend (requests 1, 3, 4, 5), menus
that never act on opening (2, 9d), QC read back instead of computed again
and marked at once (7, 8), the sensor map's defaults and words (9a, 9c),
and presets and scenes that keep their QC (9g)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
pytest.importorskip("nibabel")
mne = pytest.importorskip("mne")

from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QLabel, QStyle, QWidgetAction  # noqa: E402

from bidsmgr.gui.viz.bridge import SettingsHub  # noqa: E402
from bidsmgr.viz import qc_cache  # noqa: E402

from .test_sensor_map import NAMES, _loaded, _write  # noqa: E402
from .test_viz_viewer import _bold, _open, _t1, _viewer, ds, no_gpu  # noqa: E402,F401


def _rows(menu) -> list:
    """The widget rows of a menu (diagram and text rows)."""
    return [a.defaultWidget() for a in menu.actions()
            if isinstance(a, QWidgetAction) and a.defaultWidget() is not None]


def _button(menu, key: str, *, nth: int = 0):
    found = [row.buttons[key] for row in _rows(menu) if key in getattr(row, "buttons", {})]
    return found[nth]


def _click(qtbot, widget) -> None:
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
    qtbot.wait(20)                        # the menu is rebuilt after the click


def _popup(qtbot, viewer, menu):
    menu.popup(viewer.mapToGlobal(QPoint(40, 40)))
    qtbot.waitUntil(menu.isVisible, timeout=2000)
    return menu


# -- the image viewer's Layout menu ---------------------------------------------------


def test_the_layout_menu_by_levels(qtbot, ds, no_gpu):
    """Request 3: what is shown (ticked), under it how its views are
    arranged, then where the panels go; diagrams in rows, icons at the size
    of every menu's (request 1); a legend (request 5)."""
    viewer = _open(qtbot, _viewer(qtbot), _bold(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.run("view.graph", value=True)
    viewer.qstore.flush()
    p = viewer.presenter
    menu = p.layout_button.menu()
    p._fill_layout_menu(menu)
    assert menu.style().pixelMetric(QStyle.PixelMetric.PM_SmallIconSize) <= 20, \
        "a menu's own icon size: no diagram-sized icons on every item"
    multi = viewer.action("view.multi")
    assert multi.isChecked() and menu.property("marks-current")
    texts = [a.text() for a in menu.actions()]
    at = texts.index(multi.text())
    first_row = next(i for i, a in enumerate(menu.actions()) if isinstance(a, QWidgetAction))
    assert first_row == at + 1, "the arrangements sit right under the view they arrange"
    for key in ("auto", "row", "column", "grid"):
        assert _button(menu, key).isEnabled()
    for key in ("bottom", "top", "left", "right"):
        _button(menu, key)                                    # the time course's places
    legend = _rows(menu)[-1]
    words = [w.text() for w in legend.findChildren(QLabel)]
    assert words == ["Views", "Time course"], "a legend of the diagrams' colours"
    _popup(qtbot, viewer, menu)
    _click(qtbot, _button(menu, "grid"))
    viewer.qstore.flush()
    assert viewer.scene.layout.arrangement == "grid" and menu.isVisible(), \
        "chosen, and the menu stays open"
    _click(qtbot, _button(menu, "left"))
    viewer.qstore.flush()
    assert viewer.scene.layout.graph == "left"
    assert p.panel_side("graph") == "left"
    menu.hide()


def test_a_large_view_on_the_right_and_which_view(qtbot, ds, no_gpu):
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="hero")
    viewer.qstore.flush()
    p = viewer.presenter
    menu = p.layout_button.menu()
    p._fill_layout_menu(menu)
    _popup(qtbot, viewer, menu)
    for side in ("left", "right", "top", "bottom"):
        _button(menu, side)
    _click(qtbot, _button(menu, "right"))
    viewer.qstore.flush()
    assert viewer.scene.layout.hero_side == "right"
    rects = p.views.rects()
    hero = p.views.hero
    assert rects[hero].left() > max(r.left() for k, r in rects.items() if k != hero), \
        "the large view on the right"
    _click(qtbot, _button(menu, "coronal"))
    viewer.qstore.flush()
    assert viewer.scene.layout.hero == "coronal"
    menu.hide()


def test_opening_the_layout_menu_changes_nothing(qtbot, ds, no_gpu):
    """Request 2: the release of the click that opened the menu landed on
    "Axial" and put three planes back to one."""
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.qstore.flush()
    p = viewer.presenter
    menu = p.layout_button.menu()
    p._fill_layout_menu(menu)
    _popup(qtbot, viewer, menu)
    axial = viewer.action("view.axial")
    QTest.mouseRelease(menu, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       menu.actionGeometry(axial).center())
    viewer.qstore.flush()
    assert viewer.scene.mode == "multi"
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     menu.actionGeometry(axial).center())
    viewer.qstore.flush()
    assert viewer.scene.mode == "single" and viewer.scene.plane == "axial", "a click still acts"
    menu.hide()


def test_your_arrangement_stays_offered(qtbot, ds, no_gpu):
    """Request 3: the user's own arrangement vanished from the menu once a
    row or a column was chosen."""
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.qstore.flush()
    p = viewer.presenter
    from bidsmgr.viz import dock as dk

    own = dk.insert(p.views.tree(), "axial", "sagittal", "top", spec=dk.VOLUME)
    viewer.run("layout.dock", layout=own.model_dump())
    viewer.run("layout.set", arrangement="row")
    viewer.qstore.flush()
    menu = p.layout_button.menu()
    p._fill_layout_menu(menu)
    _popup(qtbot, viewer, menu)
    own_button = _button(menu, "own")
    assert not own_button.isChecked(), "kept, not in use"
    _click(qtbot, own_button)
    viewer.qstore.flush()
    assert viewer.scene.layout.dock is not None
    assert _button(menu, "own").isChecked()
    forget = next(a for a in menu.actions() if a.text() == "Forget your arrangement")
    forget.trigger()
    viewer.qstore.flush()
    assert viewer.scene.layout.custom is None
    menu.hide()


def test_the_view_modes_have_their_own_icons():
    from bidsmgr.gui import icons

    assert icons.NAMES["layout_multi"][0] == "mdi6.view-column-outline", "three panes"
    assert icons.NAMES["layout_combo"][0] == "mdi6.view-grid-outline", "four panes"
    assert len({icons.NAMES[k][0] for k in ("layout_single", "layout_multi", "layout_combo",
                                            "layout_3d", "layout_hero", "layout_mosaic",
                                            "dock_layout")}) == 7


# -- the signal viewer ---------------------------------------------------------------


@pytest.fixture
def dataset(tmp_path) -> Path:
    (tmp_path / "dataset_description.json").write_text(json.dumps(
        {"Name": "t", "BIDSVersion": "1.10.0"}))
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    return _write(eeg / "sub-01_task-rest_eeg.fif", NAMES, True)


def test_the_signal_layout_menu_keeps_the_users_own(qtbot, dataset):
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    viewer.run("traces.dock", move="sensors", target="traces", side="left")
    viewer.qstore.flush()
    p._fill_layout_menu()
    menu = p._layout_menu
    _popup(qtbot, viewer, menu)
    assert _button(menu, "own").isChecked()
    _click(qtbot, _button(menu, "columns"))
    viewer.qstore.flush()
    assert _button(menu, "columns").isChecked() and not _button(menu, "own").isChecked()
    _click(qtbot, _button(menu, "own"))
    viewer.qstore.flush()
    from bidsmgr.viz import dock as dk

    assert dk.preset_of(viewer.scene.traces.dock) == ""
    legend = [w.text() for w in _rows(menu)[-1].findChildren(QLabel)]
    assert legend == ["Traces", "QC plots", "Sensor map"]
    menu.hide()


def _qc(qtbot, viewer):
    p = viewer.presenter
    if not viewer.scene.traces.quality:
        viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: p.quality_result() is not None, timeout=30_000)
    viewer.qstore.flush()
    return p.quality_result()


def test_qc_is_read_back_when_the_recording_opens_again(qtbot, dataset, monkeypatch):
    """Request 7: QC computed once per parameters, kept with the dataset,
    read back on opening the recording again (no job)."""
    viewer = _loaded(qtbot, dataset)
    first = _qc(qtbot, viewer)
    root = dataset.parents[2]
    kept = list((root / qc_cache.CACHE).glob("*.meeg-qc-*.npz"))
    assert len(kept) == 1
    viewer.close()
    again = _loaded(qtbot, dataset)
    started = []
    jobs = again.presenter.ctx.jobs
    real = jobs.start
    monkeypatch.setattr(jobs, "start", lambda tag, *a, **k: (started.append(tag),
                                                               real(tag, *a, **k))[1])
    second = _qc(qtbot, again)
    assert "quality" not in started, "read back, not computed"
    assert second["summary"] == first["summary"]
    assert np.array_equal(second["flagged"], first["flagged"])
    assert again.presenter._qc_run_id is not None


def test_what_qc_finds_is_marked_at_once(qtbot, dataset):
    """Request 8, and the switch to turn it off."""
    hub = SettingsHub.instance()
    hub.update(lambda st: setattr(st.qc, "mark_found", True))
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    res = _qc(qtbot, viewer)
    suggested = [c["name"] for c in res["channels"]
                 if {"flat", "noisy", "uncorrelated"} & set(c["reasons"])]
    tr = viewer.scene.traces
    assert set(tr.qc_marks.channels) == set(suggested)
    flagged = int(np.sum(res["flagged"]))
    assert len(tr.qc_marks.segments) <= flagged
    p._fill_qc_mark_menu()
    auto = next(a for a in p._qc_mark_menu.actions() if a.text() == "Mark what it finds at once")
    assert auto.isChecked()
    auto.trigger()
    assert hub.settings.qc.mark_found is False
    hub.update(lambda st: setattr(st.qc, "mark_found", True))


def test_a_look_keeps_its_qc_parameters(qtbot, dataset):
    """9g: a saved look carries the QC parameters and puts them back."""
    hub = SettingsHub.instance()
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    before = hub.settings.meeg_qc
    hub.update(lambda st: setattr(st, "meeg_qc", before.model_copy(update={"segment_s": 4.0})))
    p.save_look("round6")
    hub.update(lambda st: setattr(st, "meeg_qc", before))
    assert hub.settings.signal_presets["round6"]["qc_settings"]["segment_s"] == 4.0
    p.apply_look("round6")
    assert hub.settings.meeg_qc.segment_s == 4.0
    hub.update(lambda st: (setattr(st, "meeg_qc", before),
                           st.signal_presets.pop("round6", None)))


def test_a_signal_scene_keeps_its_qc_parameters(qtbot, dataset):
    hub = SettingsHub.instance()
    viewer = _loaded(qtbot, dataset)
    p = viewer.presenter
    before = hub.settings.meeg_qc
    hub.update(lambda st: setattr(st, "meeg_qc", before.model_copy(update={"segment_s": 3.0})))
    path = p.save_scene("with qc")
    data = json.loads(Path(path).read_text())
    assert data["qc_settings"]["segment_s"] == 3.0
    hub.update(lambda st: setattr(st, "meeg_qc", before))
    p._apply_scene(data)
    assert hub.settings.meeg_qc.segment_s == 3.0
    hub.update(lambda st: setattr(st, "meeg_qc", before))


def test_the_sensor_map_says_each_sensors_type(qtbot, dataset):
    """9c: the hover names the sensor's type; 9a: no head by default."""
    viewer = _loaded(qtbot, dataset)
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    panel = viewer.presenter.sensor_panel
    canvas = panel.canvas
    qtbot.waitUntil(lambda: bool(canvas.scales), timeout=20_000)
    assert viewer.scene.traces.sensor_view.outline == "none"
    text = canvas.describe_channel("Fz") if canvas.boxes else canvas.describe(0)
    assert "EEG electrode" in text


# -- the image viewer: presets and scenes keep their QC --------------------------------


def test_a_view_preset_keeps_the_qc_configuration(qtbot, ds, no_gpu):
    hub = SettingsHub.instance()
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    p = viewer.presenter
    before = hub.settings.qc_bold
    hub.update(lambda st: setattr(st, "qc_bold", before.model_copy(
        update={"tsnr_low": before.tsnr_low + 3.0})))
    p.save_view("round6")
    state = hub.settings.view_presets["round6"]
    assert state["qc"]["config"]["bold"]["tsnr_low"] == before.tsnr_low + 3.0
    hub.update(lambda st: setattr(st, "qc_bold", before))
    assert p.apply_view("round6")
    assert hub.settings.qc_bold.tsnr_low == before.tsnr_low + 3.0
    hub.update(lambda st: (setattr(st, "qc_bold", before), st.view_presets.pop("round6", None)))


def test_the_bold_qc_plots_are_kept(qtbot, ds, no_gpu, monkeypatch):
    """Request 7 for a series: the QC rows under the time course computed
    once, then read back (another viewer, the same file)."""
    from bidsmgr.gui.viz.canvases import graph as G

    (ds / "dataset_description.json").write_text(json.dumps({"Name": "t"}))
    viewer = _open(qtbot, _viewer(qtbot), _bold(ds), ds)
    src = viewer.presenter.source
    calls = []
    real = G._compute_qc_rows
    monkeypatch.setattr(G, "_compute_qc_rows",
                        lambda *a, **k: (calls.append(a[1]), real(*a, **k))[1])
    got = G.qc_for_graph(src, ["global"], _bold(ds), ds, cache_root=ds)
    assert "global" in got["rows"] and calls == [["global"]]
    again = G.qc_for_graph(src, ["global"], _bold(ds), ds, cache_root=ds)
    assert calls == [["global"]], "read back"
    assert np.allclose(np.asarray(again["rows"]["global"]["ys"][0], dtype=float),
                       np.asarray(got["rows"]["global"]["ys"][0], dtype=float), equal_nan=True)
    G.qc_for_graph(src, ["global", "dvars"], _bold(ds), ds, cache_root=ds)
    assert calls[-1] == ["dvars"], "only what is missing is computed"
