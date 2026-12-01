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


def _scene(frames: bool = False):
    """24 magnetometers on a sphere: spheres, or with ``frames`` tiles in
    their coils' planes."""
    from tests.unit.test_sensors import _meg_info

    from bidsmgr.viz.data.sensors import sensor_geometry
    from bidsmgr.viz.meeg3d import build_scene

    info = _meg_info(24)
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
        if frames:
            for ch in info["chs"]:
                n = ch["loc"][9:12]
                ex = np.cross([0.0, 0.0, 1.0], n)
                ex = ex / (np.linalg.norm(ex) or 1.0) if np.linalg.norm(ex) > 1e-6 \
                    else np.array([1.0, 0.0, 0.0])
                ch["loc"][3:6] = ex
                ch["loc"][6:9] = np.cross(n, ex)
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


def test_the_field_is_painted_on_the_surface(qtbot, gpu) -> None:
    from bidsmgr.gui.viz.meeg3d import MeegView3D
    from bidsmgr.viz.meeg3d import Mesh, Points, Scene3D, Tiles, head_surface

    rng = np.random.default_rng(0)
    polar = rng.uniform(0, 1.4, 30)
    azimuth = rng.uniform(0, 2 * np.pi, 30)
    electrodes = 0.09 * np.c_[np.sin(polar) * np.cos(azimuth),
                              np.sin(polar) * np.sin(azimuth), np.cos(polar)]
    vertices, triangles = head_surface(electrodes)
    none = Points(np.zeros((0, 3)))
    z = np.zeros((0, 3))
    scene = Scene3D(frame="device", kind="eeg",
                    sensors=Points(electrodes, tuple(f"E{k}" for k in range(30))),
                    tiles=Tiles(z, z, z, z), head_points=none, landmarks=none, coils=none,
                    head=Mesh(vertices, triangles, "head"), extent=0.11)
    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_scene(scene)
    view.set_colours(np.tile([0.5, 0.5, 0.5, 1.0], (30, 1)))
    plain = _pixels(view.grabFramebuffer())
    view.set_surface_colours(np.tile([0.0, 0.9, 0.0, 0.85], (len(vertices), 1)))
    painted = _pixels(view.grabFramebuffer())
    green = lambda px: ((px[..., 1] > 120) & (px[..., 0] < 90) & (px[..., 2] < 90)).sum()  # noqa: E731
    assert green(plain) < 50 and green(painted) > 2000, "the head takes the field's colour"



def test_coil_tiles_are_drawn_in_their_colours(qtbot, gpu) -> None:
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    scene = _scene(frames=True)
    assert len(scene.tiles) == 24 and not len(scene.sensors.names), "tiles, not spheres"
    view.set_scene(scene)
    view.set_colours(np.tile([0.0, 0.8, 0.0, 1.0], (len(scene.items), 1)))
    pixels = _pixels(view.grabFramebuffer())
    assert view.gl_ok, view.gl_error
    green = (pixels[..., 1] > 120) & (pixels[..., 0] < 80) & (pixels[..., 2] < 80)
    assert green.sum() > 300, "the tiles are on screen in their colour"


def test_the_frame_is_opaque_and_the_cube_turns(qtbot, gpu) -> None:
    """Every pixel's alpha is 1 (glass and painted text left it lower, and a
    light theme then showed garbage through the gaps); the orientation cube
    is drawn in the corner only while it is shown."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_scene(_scene(frames=True))
    pixels = _pixels(view.grabFramebuffer())
    assert (pixels[..., 3] == 255).all(), "an opaque frame"
    side = view.cube_size()
    h = pixels.shape[0]
    scale = h / 400
    corner = pixels[int(h - (8 + side) * scale):int(h - 8 * scale),
                    int(8 * scale):int((8 + side) * scale), :3].astype(int)
    background = pixels[5, 5, :3].astype(int)
    assert (np.abs(corner - background).sum(axis=2) > 30).mean() > 0.2, "the cube is drawn"
    view.set_show(cube=False)
    pixels = _pixels(view.grabFramebuffer())
    corner = pixels[int(h - (8 + side) * scale):int(h - 8 * scale),
                    int(8 * scale):int((8 + side) * scale), :3].astype(int)
    assert (np.abs(corner - background).sum(axis=2) > 30).mean() < 0.02, "and hidden"


def test_names_are_painted_over_the_render(qtbot, gpu) -> None:
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(500, 500)
    scene = _scene(frames=True)
    view.set_scene(scene)
    view.labels = list(scene.items)
    painted = []
    real = view._paint_names

    def counted(p, *args):
        draw = p.drawText
        p.drawText = lambda *a: (painted.append(a[-1]), draw(*a))
        real(p, *args)

    view._paint_names = counted
    view.grabFramebuffer()
    assert not painted, "names off by default"
    view.set_show(names=True)
    view.grabFramebuffer()
    assert painted and set(painted) <= set(scene.items)
    assert len(painted) < len(scene.items), "only the sensors facing the viewer"


def test_a_click_while_placing_finds_the_scalp(qtbot, gpu) -> None:
    """Coregistration places a fiducial by a click on the scalp: the view
    reports where the pointer meets the surface, and no sensor click."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QMouseEvent

    from bidsmgr.gui.viz.meeg3d import MeegView3D
    from bidsmgr.viz.meeg3d import Mesh, Points, Scene3D, Tiles, cap_mesh, project

    vertices, triangles = cap_mesh(np.zeros(3), 0.09, 2.4, 40, 80)
    z = np.zeros((0, 3))
    scene = Scene3D(frame="mri", kind="mri", sensors=Points(z), tiles=Tiles(z, z, z, z),
                    head_points=Points(z), landmarks=Points(z), coils=Points(z),
                    head=Mesh(vertices, triangles, "scalp"), extent=0.1)
    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_scene(scene)
    view.view_preset("front")
    view.grabFramebuffer()
    view.placing = True
    hits, clicks = [], []
    view.surface_clicked.connect(hits.append)
    view.clicked.connect(clicks.append)
    target = np.array([0.0, 0.09, 0.0])                      # the front of the head
    v, p = view.matrices()
    px = project(target[None], v, p, view.render_width(), view.height())[0][0]
    for kind, buttons in ((QMouseEvent.Type.MouseButtonPress, _Qt.MouseButton.LeftButton),
                          (QMouseEvent.Type.MouseButtonRelease, _Qt.MouseButton.NoButton)):
        event = QMouseEvent(kind, QPointF(*px), QPointF(*px), _Qt.MouseButton.LeftButton,
                            buttons, _Qt.KeyboardModifier.NoModifier)
        (view.mousePressEvent if kind == QMouseEvent.Type.MouseButtonPress
         else view.mouseReleaseEvent)(event)
    assert len(hits) == 1 and np.linalg.norm(hits[0] - target) < 0.002
    assert not clicks, "placing is not a sensor click"
