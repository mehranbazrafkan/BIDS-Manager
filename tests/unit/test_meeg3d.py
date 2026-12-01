"""The MEG/EEG 3-D scene and camera (``viz/meeg3d``, phase 5): GPU-free."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.meeg3d import (
    Camera,
    Points,
    Scene3D,
    build_scene,
    eye_position,
    look_at,
    perspective,
    pick,
    project,
)

SAMPLE = Path.home() / "mne_data" / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"


def _scene(points) -> Scene3D:
    p = np.asarray(points, dtype=float)
    return Scene3D(frame="head", kind="mag", sensors=Points(p), normals=np.zeros_like(p),
                   head_points=Points(np.zeros((0, 3))), landmarks=Points(np.zeros((0, 3))),
                   coils=Points(np.zeros((0, 3))), centre=np.zeros(3), extent=0.1)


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


def test_picking_takes_the_nearest_of_two_on_one_ray() -> None:
    camera = Camera()
    camera.preset("front")
    scene = _scene([[0.0, 0.05, 0.0], [0.0, -0.05, 0.0], [0.05, 0.0, 0.0]])
    view, proj = camera.matrices(scene, 1.0)
    px, _d = project(scene.sensors.positions, view, proj, 300, 300)
    assert pick(scene.sensors.positions, view, proj, 300, 300, *px[0], 6.0) == 0, \
        "the front one, though the back one is under the pointer too"
    assert pick(scene.sensors.positions, view, proj, 300, 300, 5.0, 5.0, 6.0) is None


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


def test_a_synthetic_meg_recording() -> None:
    mne = pytest.importorskip("mne")
    from tests.unit.test_sensors import _meg_info

    from bidsmgr.viz.data.sensors import sensor_geometry

    info = _meg_info()
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
    scene = build_scene(sensor_geometry(info), "mag")
    assert scene.sensors.positions.shape == (12, 3) and len(scene.sensors.names) == 12
    assert np.allclose(np.linalg.norm(scene.normals, axis=1), 1.0)
    assert 0.05 < scene.extent < 0.3


@pytest.mark.skipif(not SAMPLE.is_file(), reason="MNE sample data not downloaded")
def test_a_vectorview_recording() -> None:
    from bidsmgr.util.recordings import open_recording
    from bidsmgr.viz.data.sensors import sensor_geometry

    geometry = sensor_geometry(open_recording(SAMPLE).info)
    mag, grad, eeg = (build_scene(geometry, k) for k in ("mag", "grad", "eeg"))
    assert len(mag.sensors.names) == 102 and len(eeg.sensors.names) == 60
    assert len(grad.sensors.names) == 102 and all("/" in n for n in grad.sensors.names), \
        "one sphere per gradiometer pair"
    assert mag.surface_kind == "helmet" and eeg.surface_kind == "head"
    radius = np.linalg.norm(eeg.surface_vertices - eeg.surface_vertices.mean(axis=0), axis=1)
    assert radius.std() / radius.mean() < 0.5, "a head, not a sheet"
    assert sorted(mag.landmarks.names) == ["LPA", "NAS", "RPA"]
    assert len(mag.coils.positions) == 4 and len(mag.head_points.positions) > 30
    nas = mag.landmarks.positions[list(mag.landmarks.names).index("NAS")]
    assert nas[1] > 0.05, "the nasion in front (+y) in the head frame"


def test_the_sensor_command_keeps_each_choice() -> None:
    from bidsmgr.viz.store import SceneStore

    store = SceneStore()
    tr = store.scene.traces
    store.run("traces.sensors")
    assert tr.sensors and not tr.sensors_3d, "no arguments: show or hide"
    store.run("traces.sensors", three_d=True)
    assert tr.sensors and tr.sensors_3d, "choosing 3-D does not hide the map"
    store.run("traces.sensors", ch_type="grad", show="std_z")
    assert (tr.sensors_type, tr.sensors_value, tr.sensors_3d) == ("grad", "std_z", True)
    assert tr.sensors_field, "the field on by default"
    store.run("traces.sensors", field=False)
    assert tr.sensors and not tr.sensors_field
    store.run("traces.sensors")
    assert not tr.sensors and tr.sensors_3d, "hidden, the choices kept"
    from bidsmgr.viz.memory import TRACE_KEYS

    assert {"sensors", "sensors_type", "sensors_value", "sensors_3d",
            "sensors_field"} <= set(TRACE_KEYS)


def test_eeg_electrodes_sit_on_a_head() -> None:
    from bidsmgr.viz.meeg3d import head_surface

    rng = np.random.default_rng(0)
    polar = rng.uniform(0, 1.9, 40)
    azimuth = rng.uniform(0, 2 * np.pi, 40)
    centre = np.array([0.0, 0.01, 0.04])
    electrodes = centre + 0.09 * np.c_[np.sin(polar) * np.cos(azimuth),
                                       np.sin(polar) * np.sin(azimuth), np.cos(polar)]
    vertices, triangles = head_surface(electrodes)
    r = np.linalg.norm(vertices - centre, axis=1)
    assert np.allclose(r, 0.09 * 0.97, rtol=0.02), "just inside the electrodes"
    assert vertices[:, 2].min() < electrodes[:, 2].min(), "down past the lowest electrode"
    assert triangles.max() < len(vertices) and triangles.shape[1] == 3


def test_the_field_over_the_surface() -> None:
    from bidsmgr.viz.meeg3d import surface_field

    sensors = np.array([[0.05, 0.0, 0.1], [-0.05, 0.0, 0.1], [0.0, 0.05, 0.1]])
    surface = np.array([[0.05, 0.0, 0.11], [-0.05, 0.0, 0.11], [0.0, 0.0, 0.11]])
    scene = Scene3D(frame="head", kind="mag", sensors=Points(sensors),
                    normals=np.zeros_like(sensors), head_points=Points(np.zeros((0, 3))),
                    landmarks=Points(np.zeros((0, 3))), coils=Points(np.zeros((0, 3))),
                    surface_vertices=surface, surface_triangles=np.array([[0, 1, 2]]),
                    surface_kind="helmet")
    field = surface_field(scene, [1.0, -1.0, 0.0])
    assert field[0] > 0.8 and field[1] < -0.8, "each vertex takes its nearest sensor's value"
    assert abs(field[2]) < 0.2, "between them, between their values"
    gap = surface_field(scene, [1.0, np.nan, 0.0])
    assert np.isfinite(gap).all() and gap[1] < 0.6, "a sensor without a value is left out"
    assert surface_field(scene, [np.nan] * 3) is None
    bare = Scene3D(frame="head", kind="mag", sensors=Points(sensors),
                   normals=np.zeros_like(sensors), head_points=Points(np.zeros((0, 3))),
                   landmarks=Points(np.zeros((0, 3))), coils=Points(np.zeros((0, 3))))
    assert surface_field(bare, [1.0, 2.0, 3.0]) is None, "no surface, no field"

