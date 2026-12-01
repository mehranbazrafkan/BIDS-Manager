"""The MEG/EEG 3-D view drawn on a real GPU (skipped without one: the
offscreen test platform has no OpenGL). Run on a desktop session with the
native platform: ``QT_QPA_PLATFORM=cocoa pytest tests/gui/test_meeg3d_gpu.py``
on a Mac. The widget is never shown; ``grabFramebuffer`` renders it."""

from __future__ import annotations

import numpy as np
import pytest

mne = pytest.importorskip("mne")


@pytest.fixture
def gpu(qapp):
    from bidsmgr.gui.viz.canvases.render import gpu_available

    if not gpu_available():
        pytest.skip("no OpenGL 3.3 core context on real hardware here")


class _Ctx:
    @property
    def theme(self):
        from bidsmgr.gui.viz.bridge import ThemeHub

        return ThemeHub.instance().theme


def _scene():
    from tests.unit.test_sensors import _meg_info

    from bidsmgr.viz.data.sensors import sensor_geometry
    from bidsmgr.viz.meeg3d import build_scene

    info = _meg_info(24)
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    return build_scene(sensor_geometry(info), "mag")


def _pixels(image) -> np.ndarray:
    """RGBA rows (a grab is 32-bit ARGB: B, G, R, A in memory here)."""
    from PyQt6.QtGui import QImage

    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    raw = image.bits().asstring(image.sizeInBytes())
    return np.frombuffer(raw, np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)


def test_spheres_are_drawn_in_their_colours(qtbot, gpu) -> None:
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    scene = _scene()
    view.set_scene(scene)
    view.set_colours(np.tile([1.0, 0.0, 0.0, 1.0], (len(scene.sensors.positions), 1)))
    pixels = _pixels(view.grabFramebuffer())
    assert view.gl_ok, view.gl_error
    red = (pixels[..., 0] > 150) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)
    assert red.sum() > 200, "the red sensors are on screen"
    view.set_colours(np.tile([0.0, 0.0, 1.0, 1.0], (len(scene.sensors.positions), 1)))
    pixels = _pixels(view.grabFramebuffer())
    blue = (pixels[..., 2] > 150) & (pixels[..., 0] < 80)
    assert blue.sum() > 200 and not ((pixels[..., 0] > 150) & (pixels[..., 1] < 80)).sum() > 50


def test_a_click_on_a_sensor_names_it(qtbot, gpu) -> None:
    from bidsmgr.gui.viz.meeg3d import MeegView3D
    from bidsmgr.viz.meeg3d import project

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    scene = _scene()
    view.set_scene(scene)
    view.grabFramebuffer()
    v, p = view.matrices()
    px, depth = project(scene.sensors.positions, v, p, view.render_width(), view.height())
    k = int(np.argmin(depth))
    assert view.sensor_at(*px[k]) == k
    view.describe = lambda name: f"{name}: 1.0 fT"
    names = []
    from PyQt6.QtWidgets import QToolTip

    original = QToolTip.showText
    try:
        QToolTip.showText = staticmethod(lambda _pos, text, *_a: names.append(text))
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QMouseEvent
        from PyQt6.QtCore import Qt as _Qt

        move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(*px[k]), QPointF(*px[k]),
                           _Qt.MouseButton.NoButton, _Qt.MouseButton.NoButton,
                           _Qt.KeyboardModifier.NoModifier)
        view.mouseMoveEvent(move)
    finally:
        QToolTip.showText = original
    assert names == [f"{scene.sensors.names[k]}: 1.0 fT"], "hover names it and its value"

