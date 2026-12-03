"""Sensor geometry and head position (``viz/data/sensors``, phase 3).

Synthetic recordings for what must always run; MNE's sample and testing data
(skipped when not downloaded) for the real systems: TRIUX/Vectorview layouts,
the helmet, Neuromag location groups. Checked by hand on 2026-12-01 against
MNE's own topomap coordinates (shape disparity 0.004-0.025).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from bidsmgr.viz.data.sensors import (  # noqa: E402
    MIN_HEAD_POINTS,
    Sensor,
    SensorGeometry,
    head_distances,
    head_outline,
    layout_2d,
    sensor_geometry,
)

SAMPLE = Path.home() / "mne_data" / "MNE-sample-data" / "MEG" / "sample" / "sample_audvis_raw.fif"


def _eeg(names, montage=None):
    info = mne.create_info(list(names), 250.0, "eeg")
    if montage:
        info.set_montage(montage, on_missing="ignore")
    return info


def test_eeg_positions_from_the_file() -> None:
    info = _eeg(["Fz", "Cz", "Pz", "Oz", "C3", "C4"], "standard_1020")
    geometry = sensor_geometry(info)
    assert geometry.frame == "head" and not geometry.eeg_assumed
    assert geometry.kinds == ("eeg",)
    cz = next(s for s in geometry.sensors if s.name == "Cz")
    assert np.isclose(np.linalg.norm(cz.normal), 1.0)
    layout = layout_2d(info, "eeg", geometry)
    assert layout.source == "projection" and layout.xy.shape == (6, 2)
    fz, cz_xy, pz = (layout.xy[layout.names.index(n)] for n in ("Fz", "Cz", "Pz"))
    assert fz[1] > cz_xy[1] > pz[1], "front at +y, back at -y"
    assert abs(cz_xy[0]) < 0.1 and np.linalg.norm(cz_xy) < 0.2, "the vertex near the centre"


def test_names_without_positions_are_placed_from_the_standard_and_said() -> None:
    geometry = sensor_geometry(_eeg(["Fc5.", "Fc3.", "EEG Cz", "Pz", "Mystery"]))
    assert geometry.eeg_assumed
    layout = layout_2d(None, "eeg", geometry)
    assert set(layout.names) == {"Fc5.", "Fc3.", "EEG Cz", "Pz"}, "a name it cannot place is not drawn"


def test_nothing_to_place_draws_nothing() -> None:
    geometry = sensor_geometry(_eeg(["A1x", "B2y"]))
    assert not geometry.eeg_assumed
    assert layout_2d(None, "eeg", geometry).names == ()


def test_the_projection_agrees_with_mnes_topomap() -> None:
    from mne.channels.layout import _find_topomap_coords
    from scipy.spatial import procrustes

    names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
             "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
    info = _eeg(names, "standard_1020")
    layout = layout_2d(info, "eeg")
    reference = _find_topomap_coords(info, list(range(len(names))))
    assert procrustes(reference, layout.xy)[2] < 0.03


def test_electrodes_below_the_equator_stay_on_the_head() -> None:
    names = ["Fz", "Cz", "Pz", "T7", "T8", "TP9", "TP10", "P9", "P10", "Iz", "O1", "O2"]
    layout = layout_2d(_eeg(names, "standard_1020"), "eeg")
    radius = np.linalg.norm(layout.xy, axis=1)
    assert radius.max() == pytest.approx(0.95), "the outermost at the edge, all inside"
    cz = layout.xy[layout.names.index("Cz")]
    assert np.linalg.norm(cz) < 0.2, "the shape kept: the vertex still at the centre"


def test_the_head_outline() -> None:
    outline = head_outline()
    assert set(outline) == {"head", "nose", "left_ear", "right_ear"}
    assert np.allclose(np.linalg.norm(outline["head"], axis=1), 1.0)
    assert outline["nose"][:, 1].max() > 1.0, "the nose points to +y"
    assert outline["left_ear"][:, 0].max() < -0.9 < 0.9 < outline["right_ear"][:, 0].min()


def _meg_info(n: int = 12):
    info = mne.create_info([f"MAG{i:03d}" for i in range(n)], 1000.0, "mag")
    with info._unlock():
        for i, ch in enumerate(info["chs"]):
            theta = np.deg2rad(20 + 50 * (i % 3) / 2)
            phi = 2 * np.pi * i / n
            direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                                  np.cos(theta)])
            ch["loc"][:3] = 0.12 * direction
            ch["loc"][9:12] = direction
    return info


def test_meg_sensors_move_to_the_head_frame() -> None:
    info = _meg_info()
    shift = np.eye(4)
    shift[:3, 3] = [0.0, 0.0, -0.04]
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", shift)
    geometry = sensor_geometry(info)
    assert geometry.frame == "head" and geometry.kinds == ("mag",)
    first = geometry.sensors[0]
    assert np.isclose(first.position[2], info["chs"][0]["loc"][2] - 0.04)
    assert np.allclose(first.normal, info["chs"][0]["loc"][9:12])
    assert len({s.group for s in geometry.sensors}) == 12, "one location each"
    assert layout_2d(info, "mag", geometry).xy.shape == (12, 2)


def test_without_a_head_transform_meg_stays_in_the_device_frame() -> None:
    info = _meg_info()
    with info._unlock():
        info["dev_head_t"] = None
    geometry = sensor_geometry(info)
    assert geometry.frame == "device" and not len(geometry.head_points)
    assert head_distances(geometry) is None, "the head cannot be placed"


def _geometry(points, helmet_top=None) -> SensorGeometry:
    sensors = (Sensor("MEG0111", "mag", 3022, np.array([0.0, 0.0, 0.10]), np.array([0, 0, 1.0])),
               Sensor("MEG0121", "mag", 3022, np.array([0.05, 0.0, 0.08]), np.array([1, 0, 0.0])))
    helmet = None if helmet_top is None else np.array([[0, 0, helmet_top], [0.1, 0, 0.0]])
    return SensorGeometry(frame="head", sensors=sensors, head_points=np.asarray(points, float),
                          helmet_vertices=helmet)


def test_head_distances() -> None:
    points = [[0.0, 0.0, 0.07]] + [[-0.08, 0.0, -0.02 - 0.001 * i] for i in range(MIN_HEAD_POINTS)]
    result = head_distances(_geometry(points, helmet_top=0.11))
    assert result.names == ("MEG0111", "MEG0121")
    assert np.allclose(result.distances, [0.03, np.hypot(0.05, 0.01)])
    assert np.isclose(result.closest_m, 0.03) and np.isclose(result.furthest_m, np.hypot(0.05, 0.01))
    assert np.isclose(result.below_helmet_top_m, 0.04)


def test_too_few_head_points_measure_nothing() -> None:
    assert head_distances(_geometry([[0.0, 0.0, 0.07]] * (MIN_HEAD_POINTS - 1))) is None


@pytest.mark.skipif(not SAMPLE.is_file(), reason="MNE sample data not downloaded")
def test_a_vectorview_recording() -> None:
    from bidsmgr.util.recordings import open_recording

    info = open_recording(SAMPLE).info
    geometry = sensor_geometry(info)
    assert {k: len(geometry.of_kind(k)) for k in geometry.kinds} == {"mag": 102, "grad": 204,
                                                                     "eeg": 60}
    meg_groups = {s.group for s in geometry.sensors if s.kind in ("mag", "grad")}
    assert len(meg_groups) == 102, "a magnetometer and two gradiometers per location"
    assert geometry.helmet_vertices is not None and len(geometry.helmet_triangles)
    assert sorted(geometry.landmarks) == ["LPA", "NAS", "RPA"] and len(geometry.head_coils) == 4
    grad = layout_2d(info, "grad", geometry)
    assert grad.source == "MNE layout Vectorview-mag (gradiometers at their location)" \
        and len(grad.names) == 204, "bad channels kept on the map"
    # Round 6, 9f: the gradiometers alone draw the magnetometers' shape.
    mag = layout_2d(info, "mag", geometry)
    for outline in ("none", "inside"):
        a = layout_2d(info, "grad", geometry, outline=outline).xy
        b = layout_2d(info, "mag", geometry, outline=outline).xy
        assert np.allclose(np.ptp(a, axis=0), np.ptp(b, axis=0))
    assert mag.source == "MNE layout Vectorview-mag"
    distances = head_distances(geometry)
    assert 0.02 < distances.closest_m < distances.mean_m < distances.furthest_m < 0.08


def test_coil_axes_move_with_the_head_transform() -> None:
    info = _meg_info(3)
    with info._unlock():
        for ch in info["chs"]:
            ch["loc"][3:6] = [1.0, 0.0, 0.0]
            ch["loc"][6:9] = [0.0, 1.0, 0.0]
        turn = np.eye(4)
        turn[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]   # 90 deg about z
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", turn)
    sensor = sensor_geometry(info).sensors[0]
    assert np.allclose(sensor.ex, [0.0, 1.0, 0.0]) and np.allclose(sensor.ey, [-1.0, 0.0, 0.0])
    eeg = sensor_geometry(_eeg(["Cz", "Pz"], "standard_1020")).sensors[0]
    assert not eeg.ex.any() and not eeg.ey.any(), "an electrode has no coil frame"


def test_the_head_centre() -> None:
    from bidsmgr.viz.data.sensors import DEFAULT_HEAD_CENTRE, head_centre

    rng = np.random.default_rng(1)
    polar = rng.uniform(0, 1.6, 60)
    azimuth = rng.uniform(0, 2 * np.pi, 60)
    centre = np.array([0.002, 0.015, 0.042])
    points = centre + 0.09 * np.c_[np.sin(polar) * np.cos(azimuth),
                                   np.sin(polar) * np.sin(azimuth), np.cos(polar)]
    geometry = SensorGeometry(frame="head", head_points=points)
    assert np.allclose(head_centre(geometry), centre, atol=1e-6)
    assert np.allclose(head_centre(SensorGeometry(frame="head")), DEFAULT_HEAD_CENTRE), \
        "no digitisation: MNE's default sphere"


@pytest.mark.skipif(not SAMPLE.is_file(), reason="MNE sample data not downloaded")
def test_the_three_outlines() -> None:
    """Inside the head (the layout fitted in), around it as placed (lower
    rows outside the head circle, as MNE draws MEG), and no head (the
    system's layout alone)."""
    from bidsmgr.util.recordings import open_recording

    info = open_recording(SAMPLE).info
    geometry = sensor_geometry(info)
    inside = layout_2d(info, "mag", geometry, "inside")
    around = layout_2d(info, "mag", geometry, "around")
    none = layout_2d(info, "mag", geometry, "none")
    r_in, r_around, r_none = (np.linalg.norm(x.xy, axis=1) for x in (inside, around, none))
    assert r_in.max() == pytest.approx(0.9) and inside.outline
    assert (r_around > 1.0).sum() > 10 and around.outline, "the lowest rows outside the head"
    assert around.source == "projection about the head"
    assert r_none.max() == pytest.approx(1.0) and none.outline == {}, "no head drawn"
    assert none.source.startswith("MNE layout"), "the system's own layout"
    eeg = layout_2d(info, "eeg", geometry, "around")
    assert (np.linalg.norm(eeg.xy, axis=1) > 1.0).any(), "electrodes below the equator"


def test_a_name_with_its_reference_is_placed_at_its_electrode() -> None:
    """A sleep recording writes "Fp1-M2": the electrode is Fp1 (3 of 24 of
    ds007181's were placed before)."""
    geometry = sensor_geometry(_eeg(["Fp1-M2", "C3:A2", "EEG O1-REF", "Chin1-Chin2"]))
    placed = {s.name for s in geometry.sensors if np.all(np.isfinite(s.position))}
    assert placed == {"Fp1-M2", "C3:A2", "EEG O1-REF"}
    assert geometry.eeg_assumed


def test_only_neuromag_layouts_place_a_map() -> None:
    """MNE's CTF-275 layout is drawn for box plots, rows squeezed together:
    a CTF map projects its sensors, as MNE's topomaps do."""
    from bidsmgr.viz.data.sensors import SYSTEM_LAYOUTS

    assert SYSTEM_LAYOUTS == ("Vectorview",)
