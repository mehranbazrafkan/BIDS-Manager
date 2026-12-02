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


# -- round 3: the hovered coil, the T1w in 3-D -------------------------------------------


def test_the_hovered_sensor_is_drawn_in_the_accent(qtbot, gpu) -> None:
    """Hovering a coil marks it: drawn in the theme's accent, ringed."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D
    from bidsmgr.viz.meeg3d import project
    from bidsmgr.viz.theme import parse_colour

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(400, 400)
    scene = _scene()
    view.set_scene(scene)
    view.set_colours(np.tile([0.5, 0.5, 0.5, 1.0], (len(scene.sensors.positions), 1)))
    view.grabFramebuffer()
    v, p = view.matrices()
    px, depth = project(scene.sensors.positions, v, p, view.render_width(), view.height())
    k = int(np.argmin(depth))
    view._set_hover(k)
    pixels = _pixels(view.grabFramebuffer()).astype(int)
    accent = np.array(parse_colour(_Ctx().theme.accent)[:3])
    dpr = view.devicePixelRatioF()
    x, y = int(px[k][0] * dpr), int(px[k][1] * dpr)
    patch = pixels[y - 2:y + 3, x - 2:x + 3, :3].reshape(-1, 3)
    assert np.abs(patch - accent).sum(axis=1).min() < 90, "the hovered coil in the accent"
    view.leaveEvent(None)
    assert view._hover is None


def _head(mirrored: bool = False, n: int = 100):
    """An ellipsoid head volume (2 mm voxels, ``n`` a side) about the
    origin; ``mirrored``: the same head with its first axis stored
    backwards (a negative determinant, as FreeSurfer's T1.mgz has)."""
    from bidsmgr.viz.compute import coreg

    axes = np.array([72.0, 92.0, 85.0])
    ijk = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = -n + 1.0
    world = ijk @ affine[:3, :3].T + affine[:3, 3]
    data = (((world / axes) ** 2).sum(axis=1) <= 1.0).reshape(n, n, n) * 100.0
    if mirrored:
        data = data[::-1]
        flip = np.diag([-1.0, 1.0, 1.0, 1.0])
        flip[0, 3] = n - 1
        affine = affine @ flip
    return coreg.prepare_volume(data.astype(np.float32), affine, threshold=50.0)


def _empty_scene():
    from bidsmgr.viz.meeg3d import Points, Scene3D, Tiles

    z = np.zeros((0, 3))
    return Scene3D(frame="mri", kind="mri", sensors=Points(z), tiles=Tiles(z, z, z, z),
                   head_points=Points(z), landmarks=Points(z), coils=Points(z), extent=0.11)


def _drawn(pixels) -> np.ndarray:
    """Where something is drawn: off the background (the corner's colour)."""
    corner = pixels[2, 2, :3].astype(int)
    return np.abs(pixels[..., :3].astype(int) - corner).sum(axis=2) > 24


def test_the_t1w_skin_is_ray_cast_whichever_way_it_is_stored(qtbot, gpu) -> None:
    """The skin of a head volume fills the head's outline; a volume stored
    mirrored (negative determinant) draws the same head: its box's faces
    turned towards the camera are culled by the determinant's sign."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.set_scene(_empty_scene())
    view.set_show(cube=False)
    view.view_preset("front")
    view.set_volume(_head(), np.eye(4), mode="skin", cut=None)
    plain = _drawn(_pixels(view.grabFramebuffer()))
    assert view.gl_ok, view.gl_error
    h, w = plain.shape
    assert plain[h // 2, w // 2], "the head at the centre"
    assert plain.mean() > 0.1, "a head, not a speck"
    view.set_volume(_head(mirrored=True), np.eye(4), mode="skin", cut=None)
    mirrored = _drawn(_pixels(view.grabFramebuffer()))
    overlap = (plain & mirrored).sum() / max((plain | mirrored).sum(), 1)
    assert overlap > 0.97, f"the same head drawn ({overlap:.3f})"


def test_the_t1w_cut_and_sliced(qtbot, gpu) -> None:
    """A cut takes the near half away (the cut face drawn where the head
    was); slices draw the head's planes and leave the air out."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.set_scene(_empty_scene())
    view.set_show(cube=False)
    view.view_preset("front")
    volume = _head()
    view.set_volume(volume, np.eye(4), mode="skin", cut=None)
    whole = _pixels(view.grabFramebuffer())
    view.set_volume(volume, np.eye(4), mode="skin",
                    cut=(np.array([0.0, 1.0, 0.0]), 0.0))       # the front half away
    cut = _pixels(view.grabFramebuffer())
    h, w = cut.shape[:2]
    assert _drawn(cut)[h // 2, w // 2], "the cut face where the head was"
    assert not np.array_equal(whole, cut), "the cut changes the picture"
    view.set_volume(volume, np.eye(4), mode="slices", slice_point=np.zeros(3))
    sliced = _drawn(_pixels(view.grabFramebuffer()))
    assert sliced[h // 2, w // 2], "the coronal plane through the head's centre"
    assert sliced.mean() < _drawn(whole).mean() * 1.2, "the air around the head left out"
    view.set_volume(None)
    assert not _drawn(_pixels(view.grabFramebuffer())).any(), "nothing left once removed"


def test_the_t1w_is_drawn_with_the_camera_inside_its_box(qtbot, gpu) -> None:
    """Zoomed in, the camera enters the image's box (not the head): the
    box's near faces are behind the eye, so the far ones carry the march."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D
    from bidsmgr.viz.compute import coreg

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(300, 300)
    view.set_scene(_empty_scene())
    view.set_show(cube=False)
    view.view_preset("front")
    for mirrored in (False, True):
        volume = _head(mirrored=mirrored, n=150)           # 300 mm a side
        view.set_volume(volume, np.eye(4), mode="skin", cut=None)
        view.camera.zoom = 1.0
        view.camera.zoom = view.camera.distance(view.scene, 1.0) / 0.125
        v, _p = view.matrices()
        eye = np.linalg.inv(v)[:3, 3]
        tex = coreg.apply(coreg.texture_matrix(volume, np.eye(4)), eye[None])[0]
        assert np.all((tex > 0) & (tex < 1)), "the eye inside the box"
        assert np.linalg.norm(eye) > 0.092, "and outside the head"
        drawn = _drawn(_pixels(view.grabFramebuffer()))
        h, w = drawn.shape
        assert drawn[h // 2, w // 2], f"the head ahead is drawn (mirrored={mirrored})"


def _triplet_scene(style: str):
    """18 Neuromag-like locations (a magnetometer and two gradiometers
    each), both MEG types, in ``style``."""
    from bidsmgr.viz.data.sensors import sensor_geometry
    from bidsmgr.viz.meeg3d import build_scene

    names, types, places = [], [], []
    for k in range(18):
        theta, phi = np.deg2rad(15 + 25 * (k % 3)), 2 * np.pi * k / 18
        d = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        for j, kind in ((1, "mag"), (2, "grad"), (3, "grad")):
            names.append(f"MEG{k + 1:02d}{j}")
            types.append(kind)
            places.append(d)
    info = mne.create_info(names, 250.0, types, verbose=False)
    with info._unlock():
        for ch, d in zip(info["chs"], places):
            ex = np.cross([0.0, 0.0, 1.0], d)
            ex = ex / np.linalg.norm(ex) if np.linalg.norm(ex) > 1e-6 else np.array([1.0, 0, 0])
            ch["loc"][:3] = 0.11 * d
            ch["loc"][3:6] = ex
            ch["loc"][6:9] = np.cross(d, ex)
            ch["loc"][9:12] = d
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    return build_scene(sensor_geometry(info), "meg", style=style)


@pytest.mark.parametrize("style", ["tiles", "squares", "dots"])
def test_both_meg_types_are_named_in_every_style(qtbot, gpu, style) -> None:
    """Round 4, request 2: with both MEG types the coils were never named
    in tiles or squares (only tiles of the scene's kind were, and "meg" is
    neither); each location is named once, on its magnetometer."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(500, 500)
    scene = _triplet_scene(style)
    view.set_scene(scene)
    view.labels = [n[3:5] if n.endswith("1") else "" for n in scene.items]
    painted = []
    real = view._paint_names

    def counted(p, *args):
        draw = p.drawText
        p.drawText = lambda *a: (painted.append(a[-1]), draw(*a))
        real(p, *args)

    view._paint_names = counted
    view.set_show(names=True)
    view.grabFramebuffer()
    assert painted, f"names in the {style} style"
    assert set(painted) <= {label for label in view.labels if label}


def test_a_bad_coil_is_crossed_over_its_own_colour(qtbot, gpu) -> None:
    """Round 4, request 11: a bad channel keeps its value's colour (it is
    never painted over in the error colour) and is crossed on top, as on
    the map; one on the far side is not crossed through the head."""
    from bidsmgr.gui.viz.meeg3d import MeegView3D

    view = MeegView3D(_Ctx())
    qtbot.addWidget(view)
    view.resize(500, 500)
    scene = _scene(frames=True)
    view.set_scene(scene)
    n = len(scene.items)
    view.set_colours(np.tile([0.1, 0.3, 1.0, 1.0], (n, 1)))
    view.set_show(helmet=False, head=False, cube=False)
    clean = _pixels(view.grabFramebuffer())

    def red(pixels) -> int:
        return int(((pixels[..., 0] > 200) & (pixels[..., 1] < 120)
                    & (pixels[..., 2] < 120)).sum())

    assert red(clean) == 0
    view_m, _proj = view.matrices()
    facing = view.facing_items(view_m)
    front = [scene.items[k] for k in np.flatnonzero(facing)[:3]]
    back = [scene.items[k] for k in np.flatnonzero(~facing)[:3]]
    view.bad = set(back)
    assert red(_pixels(view.grabFramebuffer())) == 0, "the far side: no cross"
    view.bad = set(front)
    assert view.bad_items() == [scene.items.index(n) for n in front]
    assert np.allclose(view.item_colours()[:, :3], [0.1, 0.3, 1.0], atol=1e-6), \
        "the coils keep their colours"
    assert red(_pixels(view.grabFramebuffer())) > 30, "crossed"
