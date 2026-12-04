"""Round 4 of the sensor maps: the panels arranged as the user likes (dragged
by a grip, from presets, by their handles, folded, maximised), the 2-D map
zoomed and panned, region zones, names that say when they do not fit,
markers the same in every theme, menus that stay open while several options
are chosen, and what QC marked unmarked again."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyqtgraph")
mne = pytest.importorskip("mne")

from PyQt6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QColor  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

from bidsmgr.viz import dock as dk  # noqa: E402

from .test_sensor_map import NAMES, _loaded, _map_shown, placed, triplets, earlier_defaults  # noqa: E402,F401


def _drag(qtbot, area, widget, to: QPoint) -> None:
    """A real drag from ``widget`` (a grip or a title) to ``to`` (area
    coordinates): press, a few moves, release."""
    start = widget.rect().center()
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    target = widget.mapFrom(area, to)
    for k in range(1, 6):
        at = start + (target - start) * k / 5
        QTest.mouseMove(widget, at)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       target)


def test_a_panel_dragged_by_its_grip_onto_a_side(qtbot, placed):
    """Requests 8 and 9: the sensor map dragged by the grip before its title
    under the traces, then along the viewer's bottom edge by its title; the
    preview says where while dragging; the panels never overlap."""
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    area = p.dock
    assert dk.describe(viewer.scene.traces.dock) == "row(column(traces, qc), sensors)"
    traces = area._rects["traces"]
    assert area._rects["sensors"].height() == area.height(), "the whole height by default"
    # The preview, mid-drag.
    area.begin_drag("sensors")
    below = QPoint(traces.center().x(), traces.top() + int(traces.height() * 0.8))
    area.drag_to(QPointF(area.mapToGlobal(below)))
    assert area.preview.isVisible() and area.preview.text == "Sensors: below the traces"
    assert area.preview.target.bottom() == pytest.approx(traces.bottom() + 1, abs=2)
    area.cancel_drag()
    assert not area.preview.isVisible()
    grip = area._buttons["sensors"]["grip"]
    _drag(qtbot, area, grip, below)
    viewer.qstore.flush()
    assert dk.describe(viewer.scene.traces.dock) == "column(traces, sensors, qc)"
    s, t = area._rects["sensors"], area._rects["traces"]
    assert s.top() > t.bottom() and s.width() == area.width()
    _drag(qtbot, area, p.sensor_panel.title, QPoint(area.width() - 4, area.height() // 2))
    viewer.qstore.flush()
    assert dk.describe(viewer.scene.traces.dock) == "row(column(traces, qc), sensors)", \
        "along the right edge: the whole height again"
    rects = [r for k, r in area._rects.items() if area.is_shown(k)]
    for a in rects:
        for b in rects:
            assert a is b or not a.intersects(b), "never overlapping"


def test_handles_folds_and_maximise(qtbot, placed):
    """A handle dragged shares the room anew (committed when released);
    the sensor map folds to a strip with its name down it and opens again
    on a click; maximised it takes the whole viewer (request 6); all of it
    remembered for the next recording."""
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    area = p.dock
    handle = next(h for h in area._handles if h.isVisible() and h.across)
    before = area._rects["sensors"].width()
    centre = handle.rect().center()
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, centre)
    QTest.mouseMove(handle, centre - QPoint(120, 0))
    assert area._rects["sensors"].width() == pytest.approx(before + 120, abs=3), "live"
    QTest.mouseRelease(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       centre - QPoint(120, 0))
    viewer.qstore.flush()
    sizes = [c.size for c in viewer.scene.traces.dock.items]
    assert sizes[1] / sum(sizes) == pytest.approx((before + 120) / (area.width() - 6),
                                                  abs=0.02)
    area._buttons["sensors"]["fold"].click()
    viewer.qstore.flush()
    assert viewer.scene.traces.folded == ["sensors"] and p.sensor_panel.isHidden()
    tab = area._tabs["sensors"]
    assert tab.isVisible() and tab.width() < 40 and tab.height() == area.height(), \
        "in a row: a strip with its name down it"
    qtbot.mouseClick(tab, Qt.MouseButton.LeftButton)
    viewer.qstore.flush()
    assert viewer.scene.traces.folded == [] and p.sensor_panel.isVisible()
    big = area._buttons["sensors"]["max"]
    big.click()
    assert p.sensor_panel.geometry() == area.rect() and big.isChecked()
    area._buttons["sensors"]["fold"].click()
    viewer.qstore.flush()
    assert not big.isChecked(), "folding gives the room back first"
    qtbot.mouseClick(area._tabs["sensors"], Qt.MouseButton.LeftButton)
    viewer.qstore.flush()
    # The next recording opens arranged the same way.
    viewer.run("traces.dock", preset="under")
    viewer.qstore.flush()
    viewer.presenter._remember()
    other = _loaded(qtbot, placed)
    assert dk.describe(other.scene.traces.dock) == "column(traces, row(qc, sensors))"


def test_the_layout_menu_offers_the_presets(qtbot, placed):
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    p._fill_layout_menu()
    # Rows of diagrams since round 6 (the menu's icons stay 16 px).
    from .test_viz_round6 import _rows

    buttons = [b for row in _rows(p._layout_menu) for b in getattr(row, "buttons", {}).values()]
    assert [b.choice.key for b in buttons] == list(dk.PRESET_KEYS)
    assert all(b.toolTip() and b.choice.tree is not None for b in buttons)
    assert buttons[0].isChecked(), "the current one ringed"
    buttons[1].click()
    viewer.qstore.flush()
    assert dk.describe(viewer.scene.traces.dock) == "column(row(traces, sensors), qc)"


def test_the_map_zooms_about_the_pointer_and_pans(qtbot, placed):
    """Request 5: the wheel zooms about the pointer (the head point under
    it stays there), a drag pans once zoomed, a click still shows its
    channel, a double-click fits; a resize keeps the zoom."""
    viewer = _loaded(qtbot, placed)
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    canvas.resize(500, 500)
    canvas.repaint()
    k = NAMES.index("C3")
    x, y = canvas._to_px(canvas._square, canvas.xy[k, 0], canvas.xy[k, 1])
    canvas.zoom_at(float(x), float(y), 3.0)
    canvas.repaint()
    assert canvas.zoom == pytest.approx(3.0)
    x2, y2 = canvas._to_px(canvas._square, canvas.xy[k, 0], canvas.xy[k, 1])
    assert (float(x2), float(y2)) == (pytest.approx(float(x), abs=0.5),
                                     pytest.approx(float(y), abs=0.5)), "stays under it"
    canvas.zoom_at(float(x), float(y), 100.0)
    assert canvas.zoom == 12.0, "at most twelve times"
    canvas.zoom_at(float(x), float(y), 0.25)
    pan = canvas.pan.copy()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(250, 250))
    QTest.mouseMove(canvas, QPoint(290, 250))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       QPoint(290, 250))
    assert canvas.pan[0] < pan[0], "dragged right, the map follows the hand"
    canvas.resize(700, 700)
    canvas.repaint()
    assert canvas.zoom == pytest.approx(3.0), "the zoom is relative to the fit"
    xs, ys = canvas._to_px(canvas._square, canvas.xy[:, 0], canvas.xy[:, 1])
    j = int(np.argmin(np.hypot(xs - 350, ys - 350)))
    with qtbot.waitSignal(canvas.clicked, timeout=2000) as hit:
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                         QPoint(int(xs[j]), int(ys[j])))
    assert hit.args[0] == (NAMES[j],)
    QTest.mouseDClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      QPoint(10, 10))
    assert canvas.zoom == 1.0 and not canvas.pan.any()


def test_markers_and_names(qtbot, placed):
    """Requests 2, 10 and 13: the field's markers are a light dot ringed in
    black on every theme; names that do not fit are counted and the map
    says how to read them."""
    from bidsmgr.gui.viz.panels import sensor_canvas as sc

    viewer = _loaded(qtbot, placed)
    viewer.run("traces.sensors", value=True)
    viewer.run("traces.sensor_view", names=True)
    viewer.qstore.flush()
    canvas = _map_shown(qtbot, viewer)
    canvas.resize(160, 160)
    image = canvas.grab().toImage()
    edge, fill = canvas._marker_pens(3.0)
    assert edge.color() == QColor(sc.MARKER_EDGE) and fill == QColor(sc.MARKER_FILL)
    assert canvas.names_left_out > 0, "a small map cannot hold every name"
    assert not image.isNull()
    canvas.resize(900, 900)
    canvas.repaint()
    assert canvas.names_left_out == 0 and canvas.names_drawn == len(NAMES)


def test_boxes_name_their_cells_whole_or_their_location(qtbot, triplets):
    """Request 3: gradiometers alone are named in full or not at all (their
    location over the box), never by one digit; both MEG types by their
    digits with the location over the box, as the Neuromag layout labels a
    triplet; zones drawn under the boxes (request 4)."""
    viewer = _loaded(qtbot, triplets)
    panel = viewer.presenter.sensor_panel
    viewer.run("traces.sensors", value=True, ch_type="grad")
    viewer.run("traces.sensor_view", outline="none", names=True, regions=True)
    viewer.qstore.flush()
    canvas = panel.canvas
    qtbot.waitUntil(lambda: canvas.mode == "boxes" and bool(canvas.scales), timeout=20_000)
    import os

    from PyQt6.QtGui import QFontMetrics

    from bidsmgr.gui.viz import fonts

    metrics = QFontMetrics(fonts.font(fonts.SMALL_PX))     # as the names are painted

    def forms(box) -> list:
        """What the box is labelled at each zoom, from fitted to 12x."""
        seen = []
        for zoom in (1.0, 2.0, 4.0, 8.0, 12.0):
            canvas.fit()
            canvas.zoom_at(150, 150, zoom)
            canvas.repaint()
            seen.append(canvas.box_texts(canvas._square, box, metrics))
        return seen

    canvas.resize(300, 300)
    box = canvas.boxes[0]
    labels = [canvas.box_labels[n] for n in box.channels]
    stem = os.path.commonprefix(labels)
    seen = forms(box)
    assert seen[0] == (None, stem), "small: the location's number over the box"
    assert seen[-1] == (labels, ""), "room enough: each cell its whole name"
    assert all(texts in (None, labels) for texts, _over in seen), "never bare digits"
    assert len(canvas.zone_paths()) >= 1
    viewer.run("traces.sensors", ch_type="meg")
    viewer.qstore.flush()
    qtbot.waitUntil(lambda: len(canvas.scales) == 2, timeout=20_000)
    box = canvas.boxes[0]
    labels = [canvas.box_labels[n] for n in box.channels]
    stem = os.path.commonprefix(labels)
    digits = [t[len(stem):] for t in labels]
    seen = forms(box)
    assert (digits, stem) in seen, "both types: the digits under the location's number"
    assert seen[-1] == (labels, "")


def test_the_display_menu_stays_open(qtbot, placed):
    """Request 15: ticking options in the display menu leaves it open, its
    ticks and enabled items following each change; an item that opens
    something else still closes it."""
    from bidsmgr.gui.viz.menus import stays_open

    viewer = _loaded(qtbot, placed)
    panel = viewer.presenter.sensor_panel
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    menu = panel.display_menu
    panel._fill_display_menu()
    menu.popup(panel.mapToGlobal(QPoint(10, 10)))
    qtbot.waitUntil(menu.isVisible, timeout=2000)
    names = next(a for a in menu.actions() if a.text() == "Channel names")
    contours = next(a for a in menu.actions() if a.text() == "Contour lines")
    boxes = next(a for a in menu.actions() if a.text() == "Sensors as boxes")
    assert stays_open(names) and contours.isEnabled()
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     menu.actionGeometry(names).center())
    assert menu.isVisible() and viewer.scene.traces.sensor_view.names and names.isChecked()
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     menu.actionGeometry(boxes).center())
    viewer.qstore.flush()
    assert menu.isVisible() and viewer.scene.traces.sensor_view.boxes_head
    assert boxes.isChecked() and not contours.isEnabled(), "the open menu follows the change"
    done = menu.actions()[-1]
    assert done.text() == "Done" and not stays_open(done)
    QTest.mouseClick(menu, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     menu.actionGeometry(done).center())
    qtbot.waitUntil(lambda: not menu.isVisible(), timeout=2000)


def test_what_qc_marked_is_unmarked(qtbot, placed):
    """Request 12: the QC menu marks and unmarks, both halves counted."""
    viewer = _loaded(qtbot, placed)
    p = viewer.presenter
    viewer.trigger("traces.quality")
    qtbot.waitUntil(lambda: p.quality_result() is not None, timeout=30_000)
    viewer.qstore.flush()
    res = p.quality_result()
    for c in res["channels"]:
        c["reasons"] = []
    res["channels"][0]["reasons"] = ["flat"]
    res["channels"][1]["reasons"] = ["noisy"]
    name0, name1 = res["channels"][0]["name"], res["channels"][1]["name"]
    assert p.mark_channels() == 2
    viewer.qstore.flush()
    assert {name0, name1} <= set(viewer.scene.traces.bads)
    p._fill_qc_mark_menu()
    texts = [a.text() for a in p._qc_mark_menu.actions()]
    assert "Suggested channels (0)" in texts, "nothing left to mark"
    assert "Everything QC marked (2)" in texts and "Channels (2)" in texts
    assert p.unmark_channels(("flat",)) == 1
    viewer.qstore.flush()
    assert name0 not in viewer.scene.traces.bads and name1 in viewer.scene.traces.bads
    viewer.store.undo()
    viewer.qstore.flush()
    assert name0 in viewer.scene.traces.bads, "undoable"
    flagged = res["flagged"]
    if not any(flagged):
        flagged[0] = True
        res["segment_kinds"][0] = ["muscle"]
    marked = p.mark_segments()
    viewer.qstore.flush()
    added = len(p.qc_marked_segments())
    assert marked and added, "touching flagged segments are merged into fewer bad ones"
    assert p.unmark_segments() == added
    viewer.qstore.flush()
    assert not p.qc_marked_segments()


def test_the_t1w_being_read_says_so_over_the_3d_view(qtbot, placed):
    """Request 14: while the T1w is read or its brain found, a spinner with
    words sits in the 3-D view's corner; gone when it is ready. (The 3-D
    view needs a GPU: a plain widget stands in for it here.)"""
    from PyQt6.QtWidgets import QWidget

    viewer = _loaded(qtbot, placed)
    panel = viewer.presenter.sensor_panel
    viewer.run("traces.sensors", value=True)
    viewer.qstore.flush()
    _map_shown(qtbot, viewer)
    stand_in = QWidget()
    panel.split.addWidget(stand_in)
    panel.view3d = stand_in
    stand_in.show()
    panel._mri = {"key": "t1w", "state": "reading"}
    panel._sync_busy()
    assert panel.busy.isVisible() and panel.busy.text == "Reading the T1w..."
    at = stand_in.mapTo(panel, stand_in.rect().topLeft())
    assert panel.busy.pos().x() >= at.x() and panel.busy.pos().y() >= at.y()
    viewer.scene.traces.sensor_view.mri = "brain"     # no refresh: the stand-in cannot draw
    panel._mri = {"key": "t1w", "state": "ready", "brain_state": "reading"}
    panel._sync_busy()
    assert panel.busy.text.startswith("Finding the brain")
    panel._mri["brain_state"] = "ready"
    panel._sync_busy()
    assert not panel.busy.isVisible()
    panel.view3d = None
