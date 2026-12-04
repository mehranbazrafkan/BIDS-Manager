"""Positions the DATASET states beside a recording (``viz/data/positions``,
round 5 of the sensor maps): electrode tables, CTF digitiser files and the
coordinate system's landmarks, in MNE's head frame; CTF's head coils kept
as coils, never as landmarks.

Built from what a 2026-12-02 survey of 21 datasets found: Face13's 128
BioSemi electrodes (8 placed from their names before), EEGEyeNet's 129 EGI
electrodes (1), the CTF sets' ``*_headshape.pos`` (164 head points never
read), and MNE naming the CTF coils NAS/LPA/RPA.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from mne.transforms import Transform, rotation  # noqa: E402

from bidsmgr.viz.data import positions as pz  # noqa: E402
from bidsmgr.viz.data.sensors import layout_2d, sensor_geometry  # noqa: E402


def _cap(n_rings: int = 6, per_ring: int = 16, radius: float = 0.09) -> np.ndarray:
    """A cap of electrodes on the upper half of an ellipsoid longer front to
    back (+y) than across (x), in metres, right-anterior-superior."""
    pts = [[0.0, 0.0, radius]]
    for r in range(1, n_rings + 1):
        polar = np.radians(100.0 * r / n_rings)
        for k in range(per_ring):
            az = 2 * np.pi * k / per_ring
            pts.append([0.8 * radius * np.sin(polar) * np.cos(az),
                        1.1 * radius * np.sin(polar) * np.sin(az),
                        radius * np.cos(polar)])
    return np.asarray(pts)


# -- reading ------------------------------------------------------------------------


def test_a_ctf_pos_file_in_every_spelling(tmp_path: Path) -> None:
    pos = tmp_path / "sub-01_headshape.pos"
    pos.write_text(
        "5\n"
        "1\t\t1.0\t2.0\t3.0\n"
        "2\tCz\t0.0\t0.0\t14.0\n"                       # an electrode with its index
        "3\t\t-1.0\t-2.0\t3.0\n"
        "Nasion\t9.0\t0.0\t-2.0\n"
        "LPA\t-0.5\t7.0\t0.5\n"
        "RPA\t-0.5\t-7.0\t0.5\n"
        "Nasion\t9.2\t0.0\t-2.2\n"                      # CTF digitises them twice
        "HPI-N\t10.6\t0.0\t0.0\n"
        "nonsense line\n")
    found = pz.read_pos(pos)
    assert found.points.shape == (2, 3), "numbered points are the head shape"
    assert np.allclose(found.points[0], [0.01, 0.02, 0.03]), "centimetres to metres"
    assert np.allclose(found.landmarks["NAS"], [0.091, 0.0, -0.021]), "measured twice: the mean"
    assert set(found.landmarks) == {"NAS", "LPA", "RPA"}
    assert set(found.coils) == {"HPI-N"} and set(found.named) == {"Cz"}


def test_donders_spells_its_fiducials_otherwise(tmp_path: Path) -> None:
    pos = tmp_path / "sub-A_headshape.pos"
    pos.write_text(" 2 \n 1  1.0  1.0  1.0 \nrc  -0.3  -5.6  -0.9 \n"
                   "nasion  9.17  1.2E-17  1.1E-16 \nleft  -0.04  5.97  0 \nright  0.04  -5.97  0 \n")
    found = pz.read_pos(pos)
    assert set(found.landmarks) == {"NAS", "LPA", "RPA"}
    assert "rc" in found.named and len(found.points) == 1


def test_an_electrode_table(tmp_path: Path) -> None:
    tsv = tmp_path / "sub-01_electrodes.tsv"
    tsv.write_text("name\tx\ty\tz\ttype\nFz\t0\t60\t70\tcup\nCz\t0\t0\t95\tcup\n"
                   "REF\tn/a\tn/a\tn/a\tcup\nGND\t0\t0\t0\tcup\n")
    found = pz.read_electrodes(tsv)
    assert set(found) == {"Fz", "Cz"}, "no number, or the origin: not a position"
    assert np.allclose(found["Cz"], [0.0, 0.0, 0.095]), "millimetres judged from the sizes"
    assert np.allclose(pz.read_electrodes(tsv, 0.01)["Cz"], [0, 0, 0.95]), "a stated unit wins"


# -- frames ---------------------------------------------------------------------------


def test_head_frame_systems_need_nothing_and_landmarks_define_any() -> None:
    trans, how = pz.system_to_head("CapTrak")
    assert np.allclose(trans, np.eye(4)) and "head frame" in how
    # Landmarks stated in an unknown system, turned and shifted: they make
    # the frame, the nasion on +y, the ears on the x axis.
    rot = rotation(0.3, -0.2, 0.9)[:3, :3]
    marks = {"NAS": [0.0, 0.1, 0.0], "LPA": [-0.07, 0.0, 0.0], "RPA": [0.07, 0.0, 0.0]}
    moved = {k: rot @ np.asarray(v) + [0.01, 0.02, 0.03] for k, v in marks.items()}
    trans, how = pz.system_to_head("Other", landmarks=moved)
    back = {k: pz.apply(trans, v)[0] for k, v in moved.items()}
    assert np.allclose(back["NAS"], marks["NAS"], atol=1e-9)
    assert np.allclose(back["LPA"], marks["LPA"], atol=1e-9)
    assert "landmarks" in how
    trans, how = pz.system_to_head("EEGLAB")
    assert np.allclose(pz.apply(trans, [0.1, 0.0, 0.0])[0], [0.0, 0.1, 0.0]), \
        "x to the nose turned to y to the nose"
    assert pz.system_to_head("MNI152NLin2009cAsym")[0] is None


def test_an_unstated_cap_by_its_names() -> None:
    standard = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    names = ["Fz", "Cz", "Pz", "Oz", "T7", "T8", "F3", "F4", "P3", "P4", "Fp1", "O2"]
    rot = rotation(0.0, 0.0, np.radians(73.0))[:3, :3]
    turned = {n: rot @ standard[n] + [0.02, -0.01, 0.0] for n in names}
    trans, how = pz.orient_unstated(turned)
    assert "10-20 names" in how
    for n in names:
        assert np.allclose(pz.apply(trans, turned[n])[0], standard[n], atol=1e-6)


def test_names_that_are_not_where_their_names_say_do_not_orient() -> None:
    """BioSemi's banks share C1..C6, A1, A2 with the 10-20 system by
    accident; fitting those turned Face13's head by 70 degrees."""
    cap = _cap()
    names = [f"{b}{k}" for b in "ABCD" for k in range(1, 33)][:len(cap)]
    rng = np.random.default_rng(3)
    shuffled = {n: cap[i] for n, i in zip(names, rng.permutation(len(cap)))}
    _trans, how = pz.orient_unstated(shuffled)
    assert "shape" in how


def test_an_unstated_cap_by_its_shape() -> None:
    """Longest front to back along the file's x (an x-to-the-nose system):
    the nose at +x, the top where the cap is."""
    cap = _cap()
    als = cap[:, [1, 0, 2]] * [1.0, -1.0, 1.0]            # RAS -> ALS (x front, y left)
    trans, how = pz.orient_unstated({f"E{k}": p for k, p in enumerate(als)})
    assert "shape" in how
    head = pz.apply(trans, als)
    assert np.ptp(head[:, 1]) > np.ptp(head[:, 0]), "front to back is the long axis"
    front = np.argmax(als[:, 0])
    assert head[front, 1] > 0.05, "the file's +x end is the front"
    left = np.argmax(als[:, 1])
    assert head[left, 0] < -0.05, "and its +y the left (right-handed)"
    assert head[0, 2] > 0.05, "the vertex on top"


# -- the dataset, and into the recording ----------------------------------------------


def _eeg_raw(names) -> "mne.io.RawArray":
    info = mne.create_info(list(names), 100.0, "eeg")
    return mne.io.RawArray(np.zeros((len(names), 10)), info, verbose=False)


def test_an_electrode_table_places_a_bank_named_cap(tmp_path: Path) -> None:
    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    rec = eeg / "sub-01_task-x_eeg.edf"
    cap = _cap()
    names = [f"{b}{k}" for b in "ABCD" for k in range(1, 33)][:len(cap)]
    rows = "\n".join(f"{n}\t{x:.4f}\t{y:.4f}\t{z:.4f}" for n, (x, y, z) in zip(names, cap))
    (eeg / "sub-01_space-CapTrak_electrodes.tsv").write_text("name\tx\ty\tz\n" + rows + "\n")
    (eeg / "sub-01_space-CapTrak_coordsystem.json").write_text(json.dumps({
        "EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m",
        "AnatomicalLandmarkCoordinates": {"NAS": [0, 0.1, 0], "LPA": [-0.07, 0, 0],
                                          "RPA": [0.07, 0, 0]},
        "AnatomicalLandmarkCoordinateSystem": "CapTrak",
        "AnatomicalLandmarkCoordinateUnits": "m"}))
    raw = _eeg_raw(names)
    assert len(layout_2d(raw.info, "eeg").names) == 8, \
        "before: only the 8 names that are also 10-20 names (A1, A2, C1..C6), as on Face13"
    said = pz.place_from_dataset(raw, rec)
    assert "CapTrak" in said["electrodes"] and str(len(names)) in said["electrodes"]
    assert said["landmarks"].startswith("from sub-01_space-CapTrak_coordsystem.json")
    geometry = sensor_geometry(raw.info)
    assert not geometry.eeg_assumed and len(layout_2d(raw.info, "eeg", geometry).names) == len(names)
    assert np.allclose(geometry.landmarks["NAS"], [0, 0.1, 0])


def test_an_unknown_frame_never_replaces_positions_the_file_has(tmp_path: Path) -> None:
    rec = tmp_path / "sub-01_task-x_eeg.fif"
    raw = _eeg_raw(["Fz", "Cz", "Pz", "Oz", "C3", "C4"])
    raw.set_montage("standard_1020")
    before = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    (tmp_path / "sub-01_electrodes.tsv").write_text(
        "name\tx\ty\tz\n" + "".join(f"{n}\t{i}\t{i}\t{i}\n" for i, n in
                                   enumerate(["Fz", "Cz", "Pz", "Oz", "C3", "C4"], 1)))
    pz.place_from_dataset(raw, rec)
    after = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    assert np.allclose(before, after)


def _ctf_info(grade: int = 3):
    """A CTF-like recording: axial gradiometers (5001, compensation grade in
    the upper bits), a CTF head transform, and MNE's coil-made cardinals."""
    info = mne.create_info([f"MLC{k:02d}-4304" for k in range(1, 9)], 600.0, "mag")
    turn = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    coils = mne.channels.make_dig_montage(
        nasion=[0, 0.105, 0], lpa=[-0.07, 0, 0], rpa=[0.07, 0, 0], coord_frame="head")
    with info._unlock():
        for k, ch in enumerate(info["chs"]):
            ch["coil_type"] = 5001 | (grade << 16)
            ch["loc"][:3] = [0.03 * np.cos(k), 0.03 * np.sin(k), 0.1]
            ch["loc"][9:12] = [0, 0, 1]
        info["dev_head_t"] = Transform("meg", "head", np.eye(4))
        info["ctf_head_t"] = Transform("ctf_head", "head", turn)
        info["dig"] = list(coils.dig)
    return info


def test_ctf_coils_are_coils_and_the_landmarks_the_digitisers(tmp_path: Path) -> None:
    meg = tmp_path / "sub-01" / "meg"
    meg.mkdir(parents=True)
    rec = meg / "sub-01_task-x_meg.ds"
    rec.mkdir()
    head = "\n".join(f"{k}\t\t{x:.3f}\t{y:.3f}\t{z:.3f}" for k, (x, y, z) in
                     enumerate(_cap(3, 12, 9.0)[:, [1, 0, 2]], 1))
    (meg / "sub-01_headshape.pos").write_text(
        "40\n" + head + "\nNAS\t8.97\t0.02\t-2.68\nLPA\t-0.4\t6.8\t0.4\nRPA\t-0.8\t-6.6\t0.6\n"
        "HPI-N\t10.5\t0\t0\n")
    (meg / "sub-01_coordsystem.json").write_text(json.dumps({
        "MEGCoordinateSystem": "CTF", "DigitizedHeadPointsCoordinateSystem": "CTF",
        "DigitizedHeadPointsCoordinateUnits": "cm"}))
    info = _ctf_info()
    said = pz.apply_positions(info, pz.dataset_positions(rec, info))
    assert said["coils"] == "3 from the recording (CTF head coils)"
    assert said["landmarks"] == "from sub-01_headshape.pos"
    assert said["head_points"].startswith("37 from")
    geometry = sensor_geometry(info)
    assert len(geometry.head_coils) == 3, "the .hc coils, drawn as coils"
    # The nasion 2.68 cm below the coil, turned from CTF (x to the nose)
    # into the head frame (y to the nose).
    assert np.allclose(geometry.landmarks["NAS"], [-0.0002, 0.0897, -0.0268], atol=1e-6)


def test_without_a_digitisers_file_ctf_has_no_landmarks(tmp_path: Path) -> None:
    rec = tmp_path / "sub-01_task-x_meg.ds"
    info = _ctf_info()
    said = pz.apply_positions(info, pz.dataset_positions(rec, info))
    assert said["landmarks"] == "none in the data"
    assert sensor_geometry(info).landmarks == {}, "never the coils under another name"


def test_a_files_own_digitisation_stands_against_a_copy(tmp_path: Path) -> None:
    """A FIF digitises its landmarks; the coordinate system file repeats
    them. The file's stand (and say so)."""
    rec = tmp_path / "sub-01_task-x_meg.fif"
    raw = _eeg_raw(["Fz", "Cz"])
    raw.set_montage(mne.channels.make_dig_montage(
        ch_pos={"Fz": [0, 0.06, 0.07], "Cz": [0, 0, 0.09]}, nasion=[0, 0.1, 0],
        lpa=[-0.07, 0, 0], rpa=[0.07, 0, 0], coord_frame="head"))
    (tmp_path / "sub-01_coordsystem.json").write_text(json.dumps({
        "AnatomicalLandmarkCoordinates": {"NAS": [0, 0.5, 0], "LPA": [-0.5, 0, 0],
                                          "RPA": [0.5, 0, 0]},
        "AnatomicalLandmarkCoordinateSystem": "ElektaNeuromag",
        "AnatomicalLandmarkCoordinateUnits": "m"}))
    said = pz.place_from_dataset(raw, rec)
    assert said["landmarks"] == "from the recording file"
    assert np.allclose(sensor_geometry(raw.info).landmarks["NAS"], [0, 0.1, 0])


def test_the_viewer_opens_with_the_datasets_positions(tmp_path: Path) -> None:
    from bidsmgr.viz.data.signal import open_meeg

    eeg = tmp_path / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    raw = _eeg_raw(["A1", "A2", "B1", "B2", "C1", "C2"])
    path = eeg / "sub-01_task-x_eeg.fif"
    raw.save(path, overwrite=True, verbose=False)
    (eeg / "sub-01_task-x_electrodes.tsv").write_text(
        "name\tx\ty\tz\nA1\t0\t0\t0.1\nA2\t0.05\t0\t0.08\nB1\t-0.05\t0\t0.08\n"
        "B2\t0\t0.05\t0.08\nC1\t0\t-0.05\t0.08\nC2\t0.03\t0.03\t0.09\n")
    src = open_meeg(path)
    assert src.positions_from["electrodes"].startswith("6 from sub-01_task-x_electrodes.tsv")
    assert src.positions_from["landmarks"] == "none in the data"
    assert len(layout_2d(src.raw.info, "eeg").names) == 6
