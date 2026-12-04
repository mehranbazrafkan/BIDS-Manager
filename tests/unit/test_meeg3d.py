"""The MEG/EEG 3-D scene and camera (``viz/meeg3d``, phase 5 and round 2 of
the sensor maps): GPU-free. The drag turns the head with the hand, MEG coils
are tiles in their own planes (a Neuromag location a magnetometer crossed by
two gradiometers), each tile picked on its own, a head fitted to the
digitised points."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.meeg3d import (
    Camera,
    Mesh,
    Points,
    Scene3D,
    Tiles,
    build_scene,
    eye_position,
    fit_head_surface,
    location_spacing,
    look_at,
    perspective,
    pick,
    pick_item,
    pick_surface,
    pick_tiles,
    project,
    ray,
    surface_field,
)

SAMPLE = Path.home() / "mne_data" / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"
_NONE = Points(np.zeros((0, 3)))


def _scene(points, tiles=None, head=None) -> Scene3D:
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    z = np.zeros((0, 3))
    return Scene3D(frame="head", kind="mag", sensors=Points(p, tuple(f"S{k}" for k in
                                                                   range(len(p)))),
                   tiles=tiles if tiles is not None else Tiles(z, z, z, z),
                   head_points=_NONE, landmarks=_NONE, coils=_NONE, head=head,
                   centre=np.zeros(3), extent=0.1)


def _sphere_points(n: int, radius: float, centre, polar_max: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    polar = np.arccos(rng.uniform(np.cos(polar_max), 1.0, n))
    azimuth = rng.uniform(0, 2 * np.pi, n)
    return np.asarray(centre) + radius * np.c_[np.sin(polar) * np.cos(azimuth),
                                               np.sin(polar) * np.sin(azimuth), np.cos(polar)]


# -- the camera ----------------------------------------------------------------


def test_the_view_looks_at_its_target() -> None:
    view = look_at([0.0, 1.0, 0.0], [0.0, 0.0, 0.0])
    at = view @ np.array([0.0, 0.0, 0.0, 1.0])
    assert np.allclose(at[:3], [0.0, 0.0, -1.0]), "the target straight ahead, one metre away"
    assert np.allclose(view[:3, :3] @ view[:3, :3].T, np.eye(3)), "a rotation"
    top = look_at([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    assert np.isfinite(top).all(), "looking straight down still has an up"


def test_presets_put_the_camera_where_they_say() -> None:
    assert np.allclose(eye_position(np.zeros(3), 1.0, 0.0, 0.0), [0, 1, 0]), "front: +y"
    assert np.allclose(eye_position(np.zeros(3), 1.0, 90.0, 0.0), [1, 0, 0]), "right: +x"
    camera = Camera()
    camera.preset("right")
    scene = _scene([[0.08, 0.0, 0.0], [-0.08, 0.0, 0.0]])
    view, proj = camera.matrices(scene, 1.0)
    px, depth = project(scene.sensors.positions, view, proj, 200, 200)
    assert depth[0] < depth[1], "from the right, the right ear is nearer"
    assert np.allclose(px[:, 0], 100.0, atol=1.0), "both on the line of sight"


def test_the_nose_is_up_from_the_front() -> None:
    camera = Camera()
    camera.preset("front")
    scene = _scene([[0.0, 0.1, 0.05], [0.0, 0.1, -0.05], [0.05, 0.1, 0.0]])
    view, proj = camera.matrices(scene, 1.0)
    px, _depth = project(scene.sensors.positions, view, proj, 200, 200)
    assert px[0, 1] < px[1, 1], "up is up"
    assert px[2, 0] < 100.0, "the participant's right on the viewer's left, facing them"


@pytest.mark.parametrize("azimuth, elevation", [(0.0, 0.0), (30.0, 20.0), (-120.0, -30.0)])
def test_a_drag_turns_the_head_with_the_hand(azimuth, elevation) -> None:
    """What is under the pointer follows it: dragged right, the point on the
    surface nearest the viewer moves right; dragged down, it moves down.
    The first version turned the scene against the hand horizontally."""
    scene = _scene([[0.0, 0.0, 0.0]])
    scene = Scene3D(**{**scene.__dict__, "extent": 0.1})
    camera = Camera(azimuth=azimuth, elevation=elevation)
    view, _proj = camera.matrices(scene, 1.0)
    eye = np.linalg.inv(view)[:3, 3]
    front = 0.08 * eye / np.linalg.norm(eye)          # the point facing the viewer
    for dx, dy, axis, sign in ((20.0, 0.0, 0, 1), (-20.0, 0.0, 0, -1), (0.0, 20.0, 1, 1),
                               (0.0, -20.0, 1, -1)):
        cam = Camera(azimuth=azimuth, elevation=elevation)
        before = project(front[None], *cam.matrices(scene, 1.0), 400, 400)[0][0]
        cam.drag(dx, dy)
        after = project(front[None], *cam.matrices(scene, 1.0), 400, 400)[0][0]
        assert np.sign(after[axis] - before[axis]) == sign, (dx, dy)


def test_the_scene_fills_the_view() -> None:
    scene = _scene([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, -0.1, 0.0],
                    [0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
    view, proj = Camera(azimuth=10.0, elevation=15.0).matrices(scene, 1.0)
    px, depth = project(scene.sensors.positions, view, proj, 400, 400)
    assert ((px > 0) & (px < 400)).all(), "everything on screen"
    assert (np.abs(depth) < 1.0).all(), "between the clipping planes"
    assert np.ptp(px[:, 0]) > 150, "and large"


def test_a_tall_narrow_view_still_holds_the_scene() -> None:
    scene = _scene([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, -0.1]])
    camera = Camera()
    camera.preset("front")
    view, proj = camera.matrices(scene, 0.4)
    px, _d = project(scene.sensors.positions, view, proj, 200, 500)
    assert ((px[:, 0] > 0) & (px[:, 0] < 200)).all(), "left and right on screen"


def test_the_camera_stays_sensible() -> None:
    camera = Camera()
    camera.orbit(0.0, 500.0)
    assert camera.elevation == 89.0
    camera.orbit(400.0, 0.0)
    assert -180.0 <= camera.azimuth < 180.0
    camera.zoom_by(100.0)
    assert camera.zoom == 8.0
    camera.zoom_by(1e-6)
    assert camera.zoom == 0.3
    assert perspective(30.0, 2.0, 0.1, 1.0)[0, 0] == pytest.approx(
        perspective(30.0, 1.0, 0.1, 1.0)[0, 0] / 2.0)


# -- picking ---------------------------------------------------------------------


def test_picking_takes_the_nearest_of_two_on_one_ray() -> None:
    camera = Camera()
    camera.preset("front")
    scene = _scene([[0.0, 0.05, 0.0], [0.0, -0.05, 0.0], [0.05, 0.0, 0.0]])
    view, proj = camera.matrices(scene, 1.0)
    px, _d = project(scene.sensors.positions, view, proj, 300, 300)
    assert pick(scene.sensors.positions, view, proj, 300, 300, *px[0], 6.0) == 0, \
        "the front one, though the back one is under the pointer too"
    assert pick(scene.sensors.positions, view, proj, 300, 300, 5.0, 5.0, 6.0) is None


def test_the_ray_through_a_pixel_passes_through_what_projects_there() -> None:
    scene = _scene([[0.03, 0.02, -0.01]])
    view, proj = Camera(azimuth=40.0, elevation=10.0).matrices(scene, 1.5)
    point = scene.sensors.positions[0]
    px, _d = project(point[None], view, proj, 600, 400)
    origin, direction = ray(view, proj, 600, 400, *px[0])
    offset = point - origin
    assert np.linalg.norm(offset - direction * (offset @ direction)) < 1e-6


def _cross_tiles():
    """One location facing +y: a magnetometer square and two gradiometer
    bars across it, x and z, each raised a little more."""
    d = 0.03
    centre = np.array([0.0, 0.1, 0.0])
    n = np.array([0.0, 1.0, 0.0])
    return Tiles(
        centres=np.array([centre, centre + n * 0.0024, centre + n * 0.003]),
        u=np.array([[0.36 * d, 0, 0], [0.30 * d, 0, 0], [0, 0, 0.30 * d]]),
        v=np.array([[0, 0, 0.36 * d], [0, 0, 0.05 * d], [0.05 * d, 0, 0]]),
        w=np.tile(n * 0.0012, (3, 1)),
        names=("MEG0111", "MEG0112", "MEG0113"), kinds=("mag", "grad", "grad"))


def test_each_coil_of_a_triplet_is_picked_on_its_own() -> None:
    tiles = _cross_tiles()
    scene = _scene(np.zeros((0, 3)), tiles=tiles)
    camera = Camera()
    camera.preset("front")
    view, proj = camera.matrices(scene, 1.0)
    w = h = 600

    def at(point):
        return project(np.asarray(point)[None], view, proj, w, h)[0][0]

    c = tiles.centres[0]
    corner = at(c + 0.9 * tiles.u[0] + 0.9 * tiles.v[0])
    assert pick_tiles(tiles, view, proj, w, h, *corner)[0] == 0, "the square's corner"
    along_x = at(tiles.centres[1] + 0.8 * tiles.u[1])
    assert pick_tiles(tiles, view, proj, w, h, *along_x)[0] == 1, "the bar along x"
    along_z = at(tiles.centres[2] + 0.8 * tiles.u[2])
    assert pick_tiles(tiles, view, proj, w, h, *along_z)[0] == 2, "the bar along z"
    middle = at(c)
    assert pick_tiles(tiles, view, proj, w, h, *middle)[0] == 2, \
        "where both bars cross the square, the one on top"
    assert pick_tiles(tiles, view, proj, w, h, 2.0, 2.0)[0] is None
    assert scene.items == tiles.names
    assert pick_item(scene, view, proj, w, h, *along_x, 8.0) == 1


def test_a_sphere_in_front_of_a_tile_wins() -> None:
    tiles = _cross_tiles()
    scene = _scene([[0.0, 0.12, 0.0]], tiles=tiles)
    camera = Camera()
    camera.preset("front")
    view, proj = camera.matrices(scene, 1.0)
    px = project(scene.sensors.positions, view, proj, 500, 500)[0][0]
    assert pick_item(scene, view, proj, 500, 500, *px, 8.0) == 0, "the sphere, nearer"
    assert scene.items[0] == "S0" and scene.items[1:] == tiles.names


def test_a_click_on_a_surface_finds_where_it_is() -> None:
    vertices = np.array([[-0.04, 0.05, -0.04], [0.04, 0.05, -0.04], [0.04, 0.05, 0.04],
                         [-0.04, 0.05, 0.04]])
    mesh = Mesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]), "head")
    scene = _scene([[0.0, 0.0, 0.0]], head=mesh)
    camera = Camera()
    camera.preset("front")
    view, proj = camera.matrices(scene, 1.0)
    target = np.array([0.02, 0.05, -0.03])
    px = project(target[None], view, proj, 400, 400)[0][0]
    hit = pick_surface(mesh, view, proj, 400, 400, *px)
    assert hit is not None and np.allclose(hit, target, atol=1e-6)
    assert pick_surface(mesh, view, proj, 400, 400, 1.0, 1.0) is None


# -- what is drawn -----------------------------------------------------------------


def test_a_synthetic_meg_recording() -> None:
    mne = pytest.importorskip("mne")
    from tests.unit.test_sensors import _meg_info

    from bidsmgr.viz.data.sensors import sensor_geometry

    info = _meg_info()
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    geometry = sensor_geometry(info)
    scene = build_scene(geometry, "mag")
    assert len(scene.tiles) + len(scene.sensors.names) == 12
    assert 0.05 < scene.extent < 0.3


def test_the_spacing_counts_each_location_once() -> None:
    grid = np.array([[x, y, 0.0] for x in (0.0, 0.03, 0.06) for y in (0.0, 0.03)])
    stacked = np.vstack([grid, grid, grid])          # three coils per location
    assert location_spacing(stacked) == pytest.approx(0.03)


@pytest.mark.skipif(not SAMPLE.is_file(), reason="MNE sample data not downloaded")
def test_a_vectorview_recording() -> None:
    from bidsmgr.util.recordings import open_recording
    from bidsmgr.viz.data.sensors import sensor_geometry

    geometry = sensor_geometry(open_recording(SAMPLE).info)
    every = build_scene(geometry, "meg")
    mag = build_scene(geometry, "mag")
    grad = build_scene(geometry, "grad")
    eeg = build_scene(geometry, "eeg")
    assert len(every.tiles) == 306 and every.tiles.kinds.count("grad") == 204, \
        "both MEG types: the triplets"
    assert len(mag.tiles) == 102 and set(mag.tiles.kinds) == {"mag"}
    assert len(grad.tiles) == 204, "each gradiometer its own bar"
    assert 0.025 < every.spacing < 0.045, "Vectorview locations about 34 mm apart"
    # A gradiometer's bar lies along its gradient, at right angles to its
    # partner's, and above the magnetometer of its location.
    k = grad.tiles.kinds.index("grad")
    u = grad.tiles.u / np.linalg.norm(grad.tiles.u, axis=1, keepdims=True)
    assert abs(u[k] @ u[k + 1]) < 0.05
    mag_at = mag.tiles.centres[0]
    near = np.argsort(np.linalg.norm(grad.tiles.centres - mag_at, axis=1))[:2]
    out = mag_at - every.centre
    assert all((grad.tiles.centres[j] - mag_at) @ out > 0 for j in near), "raised outwards"
    assert len(eeg.sensors.names) == 60 and not len(eeg.tiles)
    assert every.helmet is not None and every.field_surface is every.helmet
    assert eeg.helmet is None and eeg.field_surface is eeg.head
    assert every.head is not None, "a head fitted to the 78 digitised points"
    assert sorted(mag.landmarks.names) == ["LPA", "NAS", "RPA"]
    assert len(mag.coils.positions) == 4 and len(mag.head_points.positions) > 30
    nas = mag.landmarks.positions[list(mag.landmarks.names).index("NAS")]
    assert nas[1] > 0.05, "the nasion in front (+y) in the head frame"


# -- the head ----------------------------------------------------------------------


def test_a_head_fitted_to_scalp_points_passes_near_them() -> None:
    from scipy.spatial import cKDTree

    centre = np.array([0.0, 0.01, 0.04])
    # An ellipsoid head, wider than deep, digitised over its top.
    unit = _sphere_points(400, 1.0, np.zeros(3), 1.9)
    points = centre + unit * np.array([0.075, 0.095, 0.085])
    mesh = fit_head_surface(points)
    d, _ = cKDTree(mesh.vertices).query(points)
    assert np.median(d) < 0.004, "within a few millimetres of the points"
    assert mesh.vertices[:, 2].min() < points[:, 2].min(), "down past the lowest point"
    assert mesh.triangles.max() < len(mesh.vertices) and mesh.kind == "head"
    dense = fit_head_surface(np.vstack([points] * 10 + [points + 1e-4]))
    assert len(dense.vertices) == len(mesh.vertices), "a dense digitisation costs no more"


def test_the_field_over_the_surface() -> None:
    sensors = np.array([[0.05, 0.0, 0.1], [-0.05, 0.0, 0.1], [0.0, 0.05, 0.1]])
    surface = Mesh(np.array([[0.05, 0.0, 0.11], [-0.05, 0.0, 0.11], [0.0, 0.0, 0.11]]),
                   np.array([[0, 1, 2]]), "helmet")
    field = surface_field(surface, sensors, [1.0, -1.0, 0.0])
    assert field[0] > 0.7 and field[1] < -0.7, "each vertex near its nearest sensor's value"
    assert abs(field[2]) < 0.2, "between them, between their values"
    gap = surface_field(surface, sensors, [1.0, np.nan, 0.0])
    assert np.isfinite(gap).all() and gap[1] < 0.6, "a sensor without a value is left out"
    assert surface_field(surface, sensors, [np.nan] * 3) is None
    assert surface_field(None, sensors, [1.0, 2.0, 3.0]) is None, "no surface, no field"


def test_the_field_has_no_bullseye_at_a_sensor() -> None:
    """Inverse-distance weights pulled every vertex at a sensor to that
    sensor's value alone: a ring around each one. The Gaussian weights keep
    a vertex on a sensor near its neighbours' mean as well."""
    grid = np.array([[x, y, 0.1] for x in np.linspace(-0.06, 0.06, 5)
                     for y in np.linspace(-0.06, 0.06, 5)])
    values = np.zeros(len(grid))
    values[12] = 1.0                                      # the middle one alone
    surface = Mesh(grid + [0.0, 0.0, 0.005], np.array([[0, 1, 2]]), "helmet")
    field = surface_field(surface, grid, values)
    assert field[12] < 0.9, "smoothed, not the sensor's value exactly"
    assert field[12] > field[0], "still highest where the sensor is"


# -- the display options -------------------------------------------------------------


def test_the_sensor_commands_keep_each_choice() -> None:
    from bidsmgr.viz.store import SceneStore

    store = SceneStore()
    tr = store.scene.traces
    store.run("traces.sensors")
    assert tr.sensors and tr.sensor_view.layout == "map", "no arguments: show or hide"
    store.run("traces.sensor_view", layout="both", outline="none", names=True,
              colormap="viridis", style="squares", opaque=True, regions=False)
    view = tr.sensor_view
    assert (view.layout, view.outline, view.names, view.colormap, view.style,
            view.opaque, view.regions) == ("both", "none", True, "viridis", "squares", True,
                                           False)
    assert view.boxes_bare and not view.boxes_head, "boxes by default with no head only"
    store.run("traces.sensors", ch_type="grad", show="std_z")
    assert (tr.sensors_type, tr.sensors_value) == ("grad", "std_z")
    with pytest.raises(ValueError):
        store.run("traces.sensor_view", layout="sideways")
    assert tr.sensor_view.layout == "both", "a refused change changes nothing"
    store.run("traces.sensors")
    assert not tr.sensors and tr.sensor_view.layout == "both", "hidden, the choices kept"


def test_the_display_is_remembered_field_by_field() -> None:
    from bidsmgr.viz.memory import TRACE_KEYS, restore_traces, trace_prefs
    from bidsmgr.viz.scene import TracesState

    assert {"sensors", "sensors_type", "sensors_value", "sensor_view"} <= set(TRACE_KEYS)
    state = TracesState()
    state.sensor_view.colormap = "magma"
    state.sensor_view.layout = "3d"
    prefs = trace_prefs(state)

    class Src:
        duration, sfreq, ch_names, available_types = 60.0, 1000.0, ["A"], ["mag"]

        def event_sources(self):
            return []

    opening = TracesState().model_dump()
    restored = restore_traces(opening, prefs, Src())
    assert restored["sensor_view"]["colormap"] == "magma"
    assert restored["sensor_view"]["layout"] == "3d"
    # From an older or newer version: an unknown field or a value this one
    # does not take is dropped, the rest kept.
    odd = {**prefs, "sensor_view": {"colormap": "magma", "layout": "upside", "spin": 3}}
    restored = restore_traces(opening, odd, Src())
    assert restored["sensor_view"]["colormap"] == "magma"
    assert restored["sensor_view"]["layout"] == "map"


@pytest.mark.skipif(not SAMPLE.is_file(), reason="MNE sample data not downloaded")
def test_the_coil_styles() -> None:
    """Tiles (the coils' shapes), separate squares (a location's two
    gradiometers above its magnetometer), dots; each coil its own item, of
    its own type."""
    from bidsmgr.util.recordings import open_recording
    from bidsmgr.viz.data.sensors import sensor_geometry
    from bidsmgr.viz.meeg3d import STYLES

    geometry = sensor_geometry(open_recording(SAMPLE).info)
    for style in STYLES:
        both = build_scene(geometry, "meg", style=style)
        assert len(both.items) == 306 and both.item_kinds.count("grad") == 204, style
        mag = build_scene(geometry, "mag", style=style)
        assert set(mag.item_kinds) == {"mag"} and len(mag.items) == 102, style
    squares = build_scene(geometry, "meg", style="squares")
    k = squares.tiles.names.index("MEG 0111")
    location = [i for i, n in enumerate(squares.tiles.names) if n in
                ("MEG 0112", "MEG 0113", "MEG 0111")]
    centres = squares.tiles.centres[location]
    assert len({tuple(np.round(c, 6)) for c in centres}) == 3, "three separate squares"
    spread = np.linalg.norm(centres - centres.mean(axis=0), axis=1).max()
    assert spread < squares.spacing * 0.5, "close together, one location"
    assert np.allclose(np.linalg.norm(squares.tiles.u[k]), np.linalg.norm(squares.tiles.v[k]))
    dots = build_scene(geometry, "meg", style="dots")
    assert len(dots.sensors.names) == 306 and not len(dots.tiles)
    assert set(dots.sensors.kinds) == {"mag", "grad"}
    assert dots.sensors.radius < dots.spacing * 0.2, "dots small enough not to touch"


# -- round 5: round coils ------------------------------------------------------------


def test_round_coils_whatever_their_compensation() -> None:
    from bidsmgr.viz.meeg3d import is_round

    assert is_round(5001) and is_round(5001 | (3 << 16)), "CTF, any gradient compensation"
    assert is_round(6001) and is_round(4001)
    assert not is_round(3012) and not is_round(3024), "Neuromag's coils are square"


def test_ctf_coils_are_discs_in_their_plane_whatever_frame_the_file_gave() -> None:
    from bidsmgr.viz.data.sensors import Sensor, SensorGeometry
    from bidsmgr.viz.meeg3d import build_scene

    rng = np.random.default_rng(0)
    sensors = []
    for k, d in enumerate(_sphere_points(40, 0.12, (0, 0, 0.0), np.radians(70), seed=1)):
        n = d / np.linalg.norm(d)
        # An arbitrary frame in the coil's plane, as MNE's CTF reader gives.
        a = rng.standard_normal(3)
        ex = np.cross(n, a)
        ex /= np.linalg.norm(ex)
        sensors.append(Sensor(f"MLC{k:02d}-4304", "mag", 5001 | (3 << 16), d, n, k,
                              ex=ex, ey=np.cross(n, ex)))
    scene = build_scene(SensorGeometry(frame="head", sensors=tuple(sensors)), "mag")
    tiles = scene.tiles
    assert set(tiles.shapes) == {"disc"} and tiles.is_disc().all()
    up = np.array([0.0, 0.0, 1.0])
    for c, u, v, w in zip(tiles.centres, tiles.u, tiles.v, tiles.w):
        assert abs(np.dot(u, up)) < 1e-9, "u along the circle of latitude, the same every time"
        assert np.isclose(np.linalg.norm(u), np.linalg.norm(v))
        assert np.dot(w, c) > 0, "the thickness outwards"


def test_a_disc_is_hit_inside_its_circle_not_its_corners() -> None:
    d = 0.03
    centre = np.array([0.0, 0.1, 0.0])
    n = np.array([0.0, 1.0, 0.0])
    disc = Tiles(centres=centre[None], u=np.array([[0.36 * d, 0, 0]]),
                 v=np.array([[0, 0, 0.36 * d]]), w=(n * 0.0012)[None], names=("MLC11",),
                 kinds=("mag",), shapes=("disc",))
    camera = Camera(azimuth=0.0, elevation=0.0)
    scene = _scene(np.zeros((0, 3)), tiles=disc)
    view, proj = camera.matrices(scene, 1.0)
    px, _ = project(np.array([centre, centre + [0.36 * d * 0.95, 0, 0.36 * d * 0.95]]),
                    view, proj, 400, 400)
    hit, _t = pick_tiles(disc, view, proj, 400, 400, *px[0])
    assert hit == 0
    corner, _t = pick_tiles(disc, view, proj, 400, 400, *px[1])
    assert corner is None, "a square's corner is outside the disc"


# -- round 5: pan ------------------------------------------------------------------


def test_a_pan_moves_the_scene_with_the_hand_and_a_reset_undoes_it() -> None:
    scene = _scene([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])
    camera = Camera(azimuth=0.0, elevation=0.0)
    view, proj = camera.matrices(scene, 1.0)
    before, _ = project(np.array([[0.0, 0.0, 0.0]]), view, proj, 400, 400)
    camera.pan_pixels(40.0, -25.0, scene, 400, 400)
    view, proj = camera.matrices(scene, 1.0)
    after, _ = project(np.array([[0.0, 0.0, 0.0]]), view, proj, 400, 400)
    assert np.allclose(after[0] - before[0], [40.0, -25.0], atol=0.5), \
        "the point under the hand follows it"
    camera.zoom_by(2.0)
    camera.reset()
    assert camera.pan == (0.0, 0.0, 0.0) and camera.zoom == 1.0
    camera.pan_pixels(1e6, 0.0, scene, 400, 400)
    assert np.linalg.norm(camera.pan) <= 1.5 * scene.extent + 1e-9, "never lost off screen"
