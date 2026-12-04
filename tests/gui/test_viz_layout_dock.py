"""The image viewer's panels arranged as the user likes (round 5 of the
sensor maps, request 10): each plane, the 3-D view, the mosaic, the time
course and the quality panel in one dock area; dragged by the grip before a
view's name, folded, maximised; the Layout menu in the toolbar (it replaces
Controls > Layout); the arrangement remembered for its kind of image; a
screenshot of the views and the time course."""

from __future__ import annotations

import pytest

pytest.importorskip("nibabel")

from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

from bidsmgr.viz import dock as dk  # noqa: E402

from .test_viz_viewer import _bold, _open, _t1, _viewer, _with_graph, ds, no_gpu  # noqa: E402,F401


def _drag(qtbot, area, grip, to: QPoint) -> None:
    """A real drag: press on the grip, move a few steps, release."""
    start = grip.rect().center()
    QTest.mousePress(grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    for k in range(1, 6):
        target = grip.mapFromGlobal(area.mapToGlobal(to)) * k / 5 + start * (5 - k) / 5
        QTest.mouseMove(grip, target)
    QTest.mouseRelease(grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       grip.mapFromGlobal(area.mapToGlobal(to)))


def test_every_view_is_a_panel_with_its_name(qtbot, ds, no_gpu):
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.qstore.flush()
    p = viewer.presenter
    assert p.views.tiles == ["sagittal", "coronal", "axial"]
    for plane in p.views.tiles:
        frame = p.dock.panels[plane]
        assert frame.title.text() == plane.capitalize() and frame.isVisible()
        assert set(p.dock._buttons[plane]) == {"grip", "fold", "max"}
    assert not p.dock.is_shown("render") and not p.dock.is_shown("mosaic")
    rects = p.views.rects()
    assert len({(r.width(), r.height()) for r in rects.values()}) <= 2, "shared evenly"


def test_a_view_dragged_beside_the_time_course(qtbot, ds, no_gpu):
    viewer, graph = _with_graph(qtbot, ds)
    viewer.presenter.set_inspector(False, remember=False)
    viewer.resize(1200, 800)
    qtbot.wait(50)
    p = viewer.presenter
    area = p.dock
    g = area._rects["graph"]
    # Inside the time course's right part (within 28 px of the viewer's edge
    # would be "along the whole edge").
    _drag(qtbot, area, area._buttons["axial"]["grip"],
          QPoint(g.right() - g.width() // 8, g.center().y()))
    viewer.qstore.flush()
    lay = viewer.scene.layout
    assert lay.dock is not None, "the user's own now"
    a, g = area._rects["axial"], area._rects["graph"]
    assert a.left() > g.left() and abs(a.center().y() - g.center().y()) < 4, \
        "the axial plane right of the time course"
    viewer.store.undo()
    viewer.qstore.flush()
    assert viewer.scene.layout.dock is None, "one undoable step"


def test_fold_maximise_and_the_menu(qtbot, ds, no_gpu):
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.qstore.flush()
    p = viewer.presenter
    p.dock._buttons["coronal"]["fold"].click()
    viewer.qstore.flush()
    assert viewer.scene.layout.folded == ["coronal"]
    assert not p.dock.panels["coronal"].isVisible() and p.dock._tabs["coronal"].isVisible()
    menu = p.layout_button.menu()
    p._fill_layout_menu(menu)
    open_again = next(a for a in menu.actions() if a.text() == "Open Coronal")
    open_again.trigger()
    viewer.qstore.flush()
    assert viewer.scene.layout.folded == []
    p.dock._buttons["sagittal"]["max"].click()
    assert p.dock.maximised == "sagittal" and not p.dock.panels["axial"].isVisible()
    p.dock._buttons["sagittal"]["max"].click()
    assert p.dock.maximised == ""
    p._fill_layout_menu(menu)
    # The arrangements are a row of diagrams under the view they arrange
    # (round 6), the planes a row of choices.
    from .test_viz_round6 import _button

    _button(menu, "grid").click()
    viewer.qstore.flush()
    assert viewer.scene.layout.arrangement == "grid"
    rects = p.views.rects()
    assert rects["axial"].top() > rects["sagittal"].bottom(), "two rows"
    p._fill_layout_menu(menu)
    _button(menu, "axial").click()
    viewer.qstore.flush()
    assert viewer.scene.layout.planes == ["sagittal", "coronal"]


def test_the_screenshot_is_the_views_and_the_time_course(qtbot, ds, no_gpu):
    viewer, graph = _with_graph(qtbot, ds)
    p = viewer.presenter
    viewer.trigger("qc.check") if viewer.action("qc.check").isEnabled() else None
    p.set_quality_open(True)
    p._ensure_quality_panel()
    p.apply_quality()
    qtbot.waitUntil(lambda: p.dock.is_shown("quality"), timeout=5000)
    crop = p.figure_crop()
    assert crop is not None and not crop.contains(p.dock._rects["quality"].center())
    image = viewer.grab_figure()
    assert image.width() == pytest.approx(crop.width() * image.devicePixelRatio(), abs=2)


def test_the_arrangement_follows_the_window_until_made_ones_own(qtbot, ds, no_gpu):
    viewer = _open(qtbot, _viewer(qtbot), _t1(ds), ds)
    viewer.run("view.mode", mode="multi")
    viewer.run("layout.set", arrangement="auto")
    viewer.qstore.flush()
    p = viewer.presenter
    viewer.presenter.set_inspector(False, remember=False)
    viewer.resize(1400, 420)
    qtbot.wait(80)
    wide = dk.describe(p.dock.tree)
    viewer.resize(420, 1200)
    qtbot.wait(80)
    tall = dk.describe(p.dock.tree)
    assert wide != tall, "a row in a wide window, a column in a tall one"
    assert viewer.scene.layout.dock is None
