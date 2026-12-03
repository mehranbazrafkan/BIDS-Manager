"""Coregistration with the T1w (``viz/compute/coreg``, sensor maps round 2):
the scalp of a synthetic head is where the head is; a known transform is
recovered from fiducials and from head points; landmarks go to voxels and
back; saving writes BIDS's two fields and keeps the rest. On MNE's sample
(skipped when not downloaded): the fit against MNE's own transform, and
mne-bids reading our saved landmarks back as our transform."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.compute import coreg

BASE = Path.home() / "mne_data" / "MNE-sample-data"
SAMPLE = BASE / "MEG" / "sample" / "sample_audvis_raw.fif"
T1 = BASE / "subjects" / "sample" / "mri" / "T1.mgz"
TRANS = BASE / "MEG" / "sample" / "sample_audvis_raw-trans.fif"

#: The synthetic head: an ellipsoid (semi-axes in mm) about this centre.
AXES = np.array([72.0, 92.0, 85.0])
CENTRE = np.array([3.0, 10.0, 20.0])


def _head_volume(voxel: float = 2.0):
    """An ellipsoid head of intensity 100 in noise of 5, voxel size
    ``voxel`` mm, with a turned and shifted affine (a scanner's)."""
    rng = np.random.default_rng(0)
    n = int(260 / voxel)
    turn = coreg._rotation(np.radians([8.0, -5.0, 12.0]))
    affine = np.eye(4)
    affine[:3, :3] = turn * voxel
    affine[:3, 3] = CENTRE - turn @ (np.array([n, n, n]) * voxel / 2.0)
    ijk = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), -1).reshape(-1, 3)
    world = ijk @ affine[:3, :3].T + affine[:3, 3]
    inside = (((world - CENTRE) / AXES) ** 2).sum(axis=1) <= 1.0
    data = (inside * 100.0 + rng.normal(0, 5, len(world))).reshape(n, n, n)
    return data.astype(np.float32), affine


def _on_ellipsoid(directions) -> np.ndarray:
    """Where rays from the centre leave the ellipsoid (mm)."""
    d = np.asarray(directions, dtype=float)
    t = 1.0 / np.sqrt(((d / AXES) ** 2).sum(axis=1))
    return CENTRE + d * t[:, None]


@pytest.fixture(scope="module")
def head():
    data, affine = _head_volume()
    return coreg.scalp_surface(data, affine), affine


def test_otsu_splits_two_classes() -> None:
    rng = np.random.default_rng(1)
    values = np.r_[rng.normal(10, 3, 5000), rng.normal(90, 8, 3000)]
    assert 30 < coreg.otsu(values) < 70


def test_the_scalp_is_where_the_head_ends(head) -> None:
    scalp, _affine = head
    vertices_mm = scalp.mesh.vertices * 1000.0
    expected = _on_ellipsoid(vertices_mm - CENTRE)
    error = np.linalg.norm(vertices_mm - expected, axis=1)
    # Vertices whose ray leaves the ellipsoid above the cut: all of them
    # (the cut is below the ellipsoid's bottom only near its pole).
    assert np.median(error) < 1.5 and np.percentile(error, 95) < 3.0, "within the voxels"
    out = np.einsum("ij,ij->i", scalp.normals, scalp.mesh.vertices - scalp.centre)
    assert (out > 0).mean() > 0.99, "normals point outwards"
    assert 30 < scalp.threshold < 70


def test_landmarks_to_voxels_and_back(head) -> None:
    scalp, affine = head
    points = {"NAS": np.array([0.003, 0.101, 0.02]), "LPA": np.array([-0.07, 0.01, 0.0]),
              "RPA": np.array([0.075, 0.012, -0.004])}
    voxels = coreg.landmarks_to_voxels(points, affine)
    assert set(voxels) == {"NAS", "LPA", "RPA"} and all(len(v) == 3 for v in voxels.values())
    back = coreg.landmarks_from_sidecar({"AnatomicalLandmarkCoordinates": voxels}, affine)
    for name in points:
        assert np.allclose(back[name], points[name], atol=0.0002 * 2), name
    long_names = {"AnatomicalLandmarkCoordinates": {"Nasion": voxels["NAS"],
                                                    "LeftPreauricular": voxels["LPA"],
                                                    "RightPreauricular": voxels["RPA"]}}
    assert set(coreg.landmarks_from_sidecar(long_names, affine)) == {"NAS", "LPA", "RPA"}
    assert coreg.landmarks_from_sidecar({}, affine) == {}
    assert coreg.landmarks_from_sidecar({"AnatomicalLandmarkCoordinates": {"NAS": "x"}},
                                        affine) == {}


def _known_transform() -> np.ndarray:
    trans = np.eye(4)
    trans[:3, :3] = coreg._rotation(np.radians([4.0, -3.0, 6.0]))
    trans[:3, 3] = [0.004, 0.012, 0.031]
    return trans


def test_a_rigid_fit_is_exact() -> None:
    rng = np.random.default_rng(2)
    source = rng.normal(0, 0.05, (10, 3))
    trans = _known_transform()
    fitted = coreg.fit_points(source, coreg.apply(trans, source))
    assert np.allclose(fitted, trans, atol=1e-9)
    assert np.isclose(np.linalg.det(fitted[:3, :3]), 1.0), "a rotation, never a mirror"


def test_icp_recovers_a_known_head_position(head) -> None:
    """Head points sampled on the scalp, moved into a 'head frame' by the
    inverse of a known transform: ICP from a start 4 degrees and 8 mm off
    finds the transform again."""
    scalp, _affine = head
    rng = np.random.default_rng(3)
    trans = _known_transform()
    on_scalp = scalp.mesh.vertices[rng.choice(len(scalp.mesh.vertices), 150, replace=False)]
    on_scalp = on_scalp[on_scalp[:, 2] > scalp.centre[2] - 0.03]   # digitised above the ears
    head_points = coreg.apply(np.linalg.inv(trans), on_scalp)
    head_points += rng.normal(0, 0.0008, head_points.shape)
    off = np.eye(4)
    off[:3, :3] = coreg._rotation(np.radians([0.0, 0.0, 4.0]))
    off[:3, 3] = [0.008, 0.0, 0.0]
    fit = coreg.icp(scalp, head_points, off @ trans)
    error = np.linalg.norm(coreg.apply(fit.trans, head_points)
                           - coreg.apply(trans, head_points), axis=1)
    assert error.mean() < 0.003, "within 3 mm of the true position"
    assert fit.median_mm < 1.5 and not fit.outliers.any()


def test_fiducials_hold_the_fit(head) -> None:
    scalp, _affine = head
    trans = _known_transform()
    head_fids = {"NAS": np.array([0.0, 0.09, 0.0]), "LPA": np.array([-0.075, 0.0, 0.0]),
                 "RPA": np.array([0.075, 0.0, 0.0])}
    mri_fids = coreg.anatomical_landmarks(trans, head_fids)
    assert np.allclose(coreg.fit_fiducials(head_fids, mri_fids), trans, atol=1e-9)
    assert coreg.fit_fiducials(head_fids, {"NAS": mri_fids["NAS"]}) is None, "three needed"


def test_what_saving_writes(tmp_path, head) -> None:
    scalp, affine = head
    root = tmp_path / "ds"
    anat = root / "sub-01" / "anat"
    meg = root / "sub-01" / "meg"
    anat.mkdir(parents=True)
    meg.mkdir(parents=True)
    t1 = anat / "sub-01_T1w.nii.gz"
    t1.write_bytes(b"")
    (anat / "sub-01_T1w.json").write_text(json.dumps({"RepetitionTime": 2.3}))
    recording = meg / "sub-01_task-rest_meg.fif"
    recording.write_bytes(b"")
    (meg / "sub-01_coordsystem.json").write_text(json.dumps(
        {"MEGCoordinateSystem": "ElektaNeuromag", "IntendedFor": "bids::sub-01/anat/old.nii"}))
    head_fids = {"NAS": np.array([0.0, 0.09, 0.0]), "LPA": np.array([-0.075, 0.0, 0.0]),
                 "RPA": np.array([0.075, 0.0, 0.0])}
    trans = _known_transform()
    plan = dict(coreg.save_plan(root, recording, t1, trans, head_fids, affine))
    sidecar = plan[anat / "sub-01_T1w.json"]
    assert sidecar["RepetitionTime"] == 2.3, "every other field kept"
    back = coreg.landmarks_from_sidecar(sidecar, affine)
    again = coreg.fit_fiducials(head_fids, back, {n: 1.0 for n in back})
    probe = np.random.default_rng(4).normal(0, 0.08, (50, 3))
    assert np.abs(coreg.apply(again, probe) - coreg.apply(trans, probe)).max() < 1e-4, \
        "the saved landmarks give back the fitted transform (within 0.1 mm; stored to a " \
        "hundredth of a voxel)"
    system = plan[meg / "sub-01_coordsystem.json"]
    assert system["MEGCoordinateSystem"] == "ElektaNeuromag"
    assert system["IntendedFor"] == ["bids::sub-01/anat/old.nii",
                                     "bids::sub-01/anat/sub-01_T1w.nii.gz"], \
        "the T1w named beside what was named"


def test_the_t1w_for_a_recording(tmp_path) -> None:
    root = tmp_path / "ds"
    for folder in ("sub-01/ses-1/anat", "sub-01/ses-2/anat", "sub-01/ses-2/meg"):
        (root / folder).mkdir(parents=True)
    one = root / "sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz"
    two = root / "sub-01/ses-2/anat/sub-01_ses-2_T1w.nii.gz"
    for p in (one, two):
        p.write_bytes(b"")
    recording = root / "sub-01/ses-2/meg/sub-01_ses-2_task-rest_meg.fif"
    recording.write_bytes(b"")
    assert coreg.t1w_for(recording, root) == two, "the same session's first"
    (root / "sub-01/ses-2/meg/sub-01_ses-2_coordsystem.json").write_text(
        json.dumps({"IntendedFor": "bids::sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz"}))
    assert coreg.coordsystem_for(recording).name == "sub-01_ses-2_coordsystem.json"
    assert coreg.t1w_for(recording, root) == one, "the one the coordinate system names"


@pytest.mark.skipif(not (SAMPLE.is_file() and T1.is_file() and TRANS.is_file()),
                    reason="MNE sample data not downloaded")
def test_mnes_sample() -> None:
    """Against the transform MNE ships with its sample (made by hand): with
    MRI fiducials placed where MNE's transform puts the digitised ones
    (3 mm of noise), the refined fit lies within a few millimetres of it."""
    mne = pytest.importorskip("mne")
    nib = pytest.importorskip("nibabel")
    from bidsmgr.viz.data.sensors import sensor_geometry

    geometry = sensor_geometry(mne.io.read_raw_fif(SAMPLE, verbose="error").info)
    image = nib.load(str(T1))
    to_scanner = image.affine @ np.linalg.inv(image.header.get_vox2ras_tkr())
    to_scanner[:3, 3] /= 1000.0
    true = to_scanner @ mne.read_trans(TRANS)["trans"]
    data, affine = coreg.read_image(T1)
    scalp = coreg.scalp_surface(data, affine)
    rng = np.random.default_rng(0)
    mri = {n: coreg.apply(true, p)[0] + rng.normal(0, 0.003, 3)
           for n, p in geometry.landmarks.items()}
    start = coreg.fit_fiducials(geometry.landmarks, mri)
    fit = coreg.icp(scalp, geometry.head_points, start, fiducials=(geometry.landmarks, mri))
    points = np.vstack([geometry.head_points, list(geometry.landmarks.values())])
    error = np.linalg.norm(coreg.apply(fit.trans, points) - coreg.apply(true, points), axis=1)
    assert fit.median_mm < 1.5, "the head points on the scalp"
    assert error.mean() < 0.006, "within 6 mm of MNE's transform on average"
    estimate = coreg.estimate(scalp, geometry.head_points, geometry.landmarks)
    assert estimate.median_mm < 1.5, "the head shape alone fits the scalp too"


@pytest.mark.skipif(not (SAMPLE.is_file() and T1.is_file()), reason="MNE sample data not "
                    "downloaded")
def test_mne_bids_reads_the_saved_landmarks_as_our_transform(tmp_path) -> None:
    """Saved as BIDS records it, the fit is the one mne-bids computes from
    the files: ``get_head_mri_trans`` (to FreeSurfer surface coordinates)
    equals ours once carried to the scanner's."""
    mne = pytest.importorskip("mne")
    mne_bids = pytest.importorskip("mne_bids")
    nib = pytest.importorskip("nibabel")
    from bidsmgr.viz.data.sensors import sensor_geometry

    raw = mne.io.read_raw_fif(SAMPLE, verbose="error").crop(0, 5)
    raw.info["line_freq"] = 60
    root = tmp_path / "ds"
    meg = mne_bids.BIDSPath(subject="01", task="audvis", datatype="meg", root=root)
    mne_bids.write_raw_bids(raw, meg, overwrite=True, verbose=False, allow_preload=True,
                            format="FIF")
    t1 = mne_bids.BIDSPath(subject="01", datatype="anat", suffix="T1w", extension=".nii.gz",
                           root=root)
    mne_bids.write_anat(nib.load(str(T1)), t1, overwrite=True, verbose=False)
    geometry = sensor_geometry(raw.info)
    trans = _known_transform()
    trans[:3, 3] = [0.0, 0.01, 0.04]
    data, affine = coreg.read_image(t1.fpath)
    del data
    recording = Path(meg.fpath)
    for path, payload in coreg.save_plan(root, recording, Path(t1.fpath), trans,
                                         geometry.landmarks, affine):
        path.write_text(json.dumps(payload, indent=4))
    theirs = mne_bids.get_head_mri_trans(meg, t1_bids_path=t1, fs_subject="sample",
                                         fs_subjects_dir=BASE / "subjects", verbose=False)
    image = nib.load(str(T1))
    to_scanner = image.affine @ np.linalg.inv(image.header.get_vox2ras_tkr())
    to_scanner[:3, 3] /= 1000.0
    assert np.allclose(to_scanner @ theirs["trans"], trans, atol=1e-4)


# -- the T1w in 3-D (round 3, request 6) -----------------------------------------------


def test_a_volume_is_ready_to_draw() -> None:
    data, affine = _head_volume(voxel=2.0)          # 130 a side
    volume = coreg.prepare_volume(data, affine, threshold=50.0)
    assert volume.data.dtype == np.uint8 and volume.data.shape == data.shape
    np.testing.assert_allclose(volume.affine, affine)
    assert volume.iso == pytest.approx(50.0 / volume.top)
    # Over VOLUME_MAX a side: halved, the affine following (the first
    # voxel stays where it was, each voxel twice the size).
    big = np.zeros((300, 120, 80), np.float32)
    big[100:200, 40:80, 20:60] = 100.0
    halved = coreg.prepare_volume(big, np.eye(4), threshold=50.0)
    assert halved.data.shape == (150, 60, 40)
    np.testing.assert_allclose(halved.affine[:3, :3], np.eye(3) * 2.0)
    np.testing.assert_allclose(halved.affine[:3, 3], 0.0)
    # With a brain mask: only the brain kept.
    mask = np.zeros(data.shape, bool)
    mask[50:80, 50:80, 50:80] = True
    brain = coreg.prepare_volume(data, affine, threshold=50.0, brain=mask)
    assert not brain.data[~mask].any() and brain.data[mask].any()


def test_the_volumes_texture_and_corners_agree() -> None:
    data, affine = _head_volume(voxel=2.0)
    volume = coreg.prepare_volume(data, affine, threshold=50.0)
    to_scanner = np.eye(4)
    to_scanner[:3, :3] = coreg._rotation(np.radians([10.0, 0.0, -20.0]))
    to_scanner[:3, 3] = [0.01, -0.02, 0.03]
    to_tex = coreg.texture_matrix(volume, to_scanner)
    size = np.array(data.shape, float)
    # A voxel's centre (scanner mm) seen from the frame drawn lands at the
    # middle of its texel.
    ijk = np.array([[0, 0, 0], [7, 30, 99], [129, 129, 129]], float)
    scanner_m = (ijk @ affine[:3, :3].T + affine[:3, 3]) / 1000.0
    drawn = coreg.apply(np.linalg.inv(to_scanner), scanner_m)
    np.testing.assert_allclose(coreg.apply(to_tex, drawn), (ijk + 0.5) / size, atol=1e-9)
    # The corners are the texture's 0 and 1.
    corners = coreg.apply(to_tex, coreg.volume_corners(volume, to_scanner))
    np.testing.assert_allclose(np.sort(np.unique(np.round(corners, 9))), [0.0, 1.0])


def test_a_ray_finds_the_skin() -> None:
    data, affine = _head_volume(voxel=2.0)
    volume = coreg.prepare_volume(data, affine, threshold=50.0)
    to_tex = coreg.texture_matrix(volume, np.eye(4))
    centre = CENTRE / 1000.0
    for direction in ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.3, 0.4, 0.86]):
        d = np.asarray(direction) / np.linalg.norm(direction)
        origin = centre + d * 0.2                     # 20 cm out, looking in
        hit = coreg.march(volume, to_tex, origin, -d)
        assert hit is not None
        surface = _on_ellipsoid(d[None])[0] / 1000.0
        assert np.linalg.norm(hit - surface) < 0.003, "within a voxel and a half"
    assert coreg.march(volume, to_tex, centre + [0.3, 0.0, 0.0], [1.0, 0.0, 0.0]) is None, \
        "a ray that misses the head"


class _Info(dict):
    """What ``space_transform`` reads of an MNE ``Info``."""


def test_a_t1w_in_the_recordings_space() -> None:
    turn = np.eye(4)
    turn[:3, :3] = coreg._rotation(np.radians([0.0, 0.0, 90.0]))
    turn[:3, 3] = [0.0, 0.002, 0.0]
    ctf = _Info(ctf_head_t={"trans": turn})            # MNE: CTF frame to head
    meg = {"MEGCoordinateSystem": "CTF"}
    got = coreg.space_transform(Path("sub-01_space-CTF_T1w.nii"), meg, ctf)
    np.testing.assert_allclose(got, np.linalg.inv(turn)), "head frame to CTF"
    np.testing.assert_allclose(
        coreg.space_transform(Path("sub-01_space-ElektaNeuromag_T1w.nii.gz"),
                              {"MEGCoordinateSystem": "ElektaNeuromag"}, _Info()), np.eye(4))
    np.testing.assert_allclose(
        coreg.space_transform(Path("sub-01_space-CapTrak_T1w.nii.gz"),
                              {"EEGCoordinateSystem": "CapTrak"}, _Info()), np.eye(4))
    assert coreg.space_transform(Path("sub-01_space-CTF_T1w.nii"),
                                 {"MEGCoordinateSystem": "ElektaNeuromag"}, ctf) is None, \
        "another system's space"
    assert coreg.space_transform(Path("sub-01_T1w.nii"), meg, ctf) is None, "no space"
    assert coreg.space_transform(Path("sub-01_space-CTF_T1w.nii"), meg, _Info()) is None, \
        "a CTF space without the recording's CTF transform"
    assert coreg.space_transform(Path("sub-01_space-KitYokogawa_T1w.nii"),
                                 {"MEGCoordinateSystem": "KitYokogawa"}, ctf) is None


def test_how_a_coregistration_is_recorded(tmp_path) -> None:
    root = tmp_path / "ds"
    anat, meg = root / "sub-01" / "anat", root / "sub-01" / "meg"
    anat.mkdir(parents=True)
    meg.mkdir(parents=True)
    recording = meg / "sub-01_task-rest_meg.fif"
    recording.write_bytes(b"")
    info = _Info()
    assert coreg.recorded_placement(recording, root, info) == (None, "", None)
    t1w = anat / "sub-01_T1w.nii.gz"
    t1w.write_bytes(b"")
    assert coreg.recorded_placement(recording, root, info) == (t1w, "", None)
    (anat / "sub-01_T1w.json").write_text(json.dumps(
        {"AnatomicalLandmarkCoordinates": {"NAS": [1, 2, 3], "LPA": [1, 2, 3],
                                           "RPA": [1, 2, 3]}}))
    assert coreg.recorded_placement(recording, root, info) == (t1w, "landmarks", None)
    space = anat / "sub-01_space-ElektaNeuromag_T1w.nii.gz"
    space.write_bytes(b"")
    (meg / "sub-01_coordsystem.json").write_text(json.dumps(
        {"MEGCoordinateSystem": "ElektaNeuromag",
         "IntendedFor": "bids::sub-01/anat/sub-01_space-ElektaNeuromag_T1w.nii.gz"}))
    found, how, trans = coreg.recorded_placement(recording, root, info)
    assert (found, how) == (space, "space")
    np.testing.assert_allclose(trans, np.eye(4))



# -- round 5 ---------------------------------------------------------------------------


def test_the_face_a_defaced_t1w_lacks() -> None:
    nas = {"NAS": np.array([0.0, 0.1, -0.01])}
    points = np.array([[0.0, 0.09, -0.03],      # the nose: front, below the nasion
                       [0.0, 0.09, 0.03],       # the forehead: above it
                       [0.0, -0.08, -0.03],     # the back of the head, low
                       [0.07, 0.0, -0.02]])     # by an ear: not in front
    assert coreg.face_points(points, nas).tolist() == [True, False, False, False]
    assert coreg.face_points(points).tolist() == [True, False, False, False], \
        "without a nasion: its usual level"


def test_a_hand_adjustment_turns_about_the_centre() -> None:
    centre = np.array([0.01, 0.02, 0.03])
    m = coreg.rigid((1.0, 2.0, 3.0), (0.0, 0.0, 90.0), centre)
    assert np.allclose(coreg.apply(m, centre)[0], centre + [0.001, 0.002, 0.003])
    assert np.allclose(m[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12), "about up: x to y"
    assert np.allclose(coreg.rigid(), np.eye(4))


def test_a_fit_judged_in_words() -> None:
    def fit(mm):
        d = np.full(10, mm / 1000.0)
        return coreg.Fit(np.eye(4), d, np.zeros(10, dtype=bool))

    assert coreg.verdict(None) == ("", "Not fitted yet.")
    assert coreg.verdict(fit(1.2), {"NAS": 2.0})[0] == "good"
    level, words = coreg.verdict(fit(4.0))
    assert level == "fair" and words.startswith("Worth a look")
    assert coreg.verdict(fit(8.0))[0] == "poor"
    assert coreg.verdict(None, {"NAS": 3.0, "LPA": 4.0})[1].startswith(
        "Fitted to the landmarks alone: the furthest pair 4.0 mm")
