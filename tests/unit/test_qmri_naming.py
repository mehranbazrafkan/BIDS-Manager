"""Quantitative MRI for the hMRI toolbox (phase 1, 2026-11-30).

Tina Schmitt's session (``raw_data/MRI/Tina_QMRI/OL_4061``): three MPM
contrasts (PDw, T1w, MTw; 6 echoes each), a head/body receive-field
correction pair before each, Siemens ``rf_map``, and every image also
reconstructed without distortion correction (``_ND``). The targets are the
qMRI-BIDS example's names (plan ``QMRI_MEG_TOPOGRAPHY_QC_PLAN.md`` section
3.3). These tests rebuild the session's facts synthetically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from bidsmgr.classifier import qmri
from bidsmgr.classifier.acquisition.features import SeriesFeatures
from bidsmgr.classifier.types import Classification
from bidsmgr.inventory.types import InventoryRow

TES = [2.57, 5.82, 9.86, 13.9, 17.94, 21.98]


def _row(uid: str, description: str, time: str, session: str = "") -> InventoryRow:
    return InventoryRow(modality="mri", source=Path("/tmp/x"), subject_hint="001",
                        session_hint=session, series_description=description,
                        series_uid=uid, acq_time=time, image_type="M")


def _cls(row: InventoryRow, suffix: str, datatype: str = "anat", **entities) -> Classification:
    return Classification(row_id=row.row_id, classifier="acquisition", datatype=datatype,
                          suffix=suffix, candidate_entities={"echo": "1", "part": "mag",
                                                             **entities},
                          confidence=0.6)


def _tina(*, mt_on_mtw: bool = True, names: bool = True):
    """The MPM, RB1COR and rf_map series of the session, in time order."""
    series = [
        # uid, description, time, kind, flip, mt, coil, distortion
        ("h1", "acq-headT1w_RB1COR", "095500", "rb", 6, False, "HeadNeck_64", "DIS2D"),
        ("b1", "acq-bodyT1w_RB1COR", "095530", "rb", 6, False, "Body", "DIS2D"),
        ("t1", "acq-T1w_MPM", "095600", "mpm", 21, False, "HeadNeck_64", "DIS2D"),
        ("t1nd", "acq-T1w_MPM_ND", "095600", "mpm", 21, False, "HeadNeck_64", "ND"),
        ("h2", "acq-headPDw_RB1COR", "100000", "rb", 6, False, "HeadNeck_64", "DIS2D"),
        ("b2", "acq-bodyPDw_RB1COR", "100030", "rb", 6, False, "Body", "DIS2D"),
        ("pd", "acq-PDw_MPM", "100100", "mpm", 4, False, "HeadNeck_64", "DIS2D"),
        ("h3", "acq-headMTw_RB1COR", "100600", "rb", 6, False, "HeadNeck_64", "DIS2D"),
        ("b3", "acq-bodyMTw_RB1COR", "100630", "rb", 6, False, "Body", "DIS2D"),
        ("mt", "acq-MTw_MPM", "100700", "mpm", 6, mt_on_mtw, "HeadNeck_64", "DIS2D"),
        ("rf", "rf_map", "094500", "rf", 90, False, "", "ND"),
    ]
    rows, chosen, features = [], {}, {}
    for uid, desc, time, kind, flip, mt, coil, dist in series:
        if not names:
            desc = f"series{uid}"
        row = _row(uid, desc, time)
        rows.append(row)
        if kind == "mpm":
            chosen[row.row_id.hex] = _cls(row, "MEGRE", acquisition=f"fa{flip}")
            features[uid] = SeriesFeatures(is_gre=True, echo_times=TES, flip_angle=flip, mt=mt,
                                           repetition_time=0.026, receive_coil=coil,
                                           distortion=dist, protocol=desc.removesuffix("_ND"),
                                           part="mag")
        elif kind == "rb":
            chosen[row.row_id.hex] = _cls(row, "T1w")
            features[uid] = SeriesFeatures(is_gre=True, echo_times=[1.99], flip_angle=flip,
                                           repetition_time=0.0041, receive_coil=coil,
                                           n_slices=44, pixel_spacing=4.0, distortion=dist,
                                           protocol=desc)
        else:
            chosen[row.row_id.hex] = _cls(row, "PDw")
            features[uid] = SeriesFeatures(echo_times=[14.0], flip_angle=flip, protocol=desc,
                                           frame_types=["M", "P"], is_enhanced=True)
    return rows, chosen, features


def _by_uid(rows, chosen):
    return {r.series_uid: chosen[r.row_id.hex] for r in rows}


# -- MPM -----------------------------------------------------------------------------


def test_the_mpm_set_is_named_as_the_qmri_example() -> None:
    rows, chosen, features = _tina()
    named = _by_uid(rows, qmri.name_mpm_sets(rows, chosen, features))
    assert (named["pd"].suffix, named["pd"].candidate_entities) == (
        "MPM", {"acquisition": "PDw", "echo": "1", "flip": "1", "mtransfer": "off"})
    assert named["mt"].candidate_entities == {"acquisition": "MTw", "echo": "1", "flip": "2",
                                              "mtransfer": "on"}
    assert named["t1"].candidate_entities == {"acquisition": "T1w", "echo": "1", "flip": "3",
                                              "mtransfer": "off"}
    assert "flip angles 4, 6, 21" in named["t1"].rationale


def test_without_names_the_physics_gives_the_contrasts() -> None:
    rows, chosen, features = _tina(names=False)
    named = _by_uid(rows, qmri.name_mpm_sets(rows, chosen, features))
    assert {u: named[u].candidate_entities.get("acquisition") for u in ("pd", "mt", "t1")} == \
        {"pd": "PDw", "mt": "MTw", "t1": "T1w"}


def test_two_flip_angles_without_mt_or_a_name_stay_megre() -> None:
    """A QSM session at 35 and 14 degrees is not an MPM set."""
    rows, chosen, features = _tina(mt_on_mtw=False, names=False)
    named = _by_uid(rows, qmri.name_mpm_sets(rows, chosen, features))
    assert {named[u].suffix for u in ("pd", "mt", "t1")} == {"MEGRE"}


def test_a_set_with_phase_images_keeps_part() -> None:
    rows, chosen, features = _tina()
    features["pd"].part = "phase"
    named = _by_uid(rows, qmri.name_mpm_sets(rows, chosen, features))
    assert named["t1"].candidate_entities.get("part") == "mag"


# -- RB1COR ---------------------------------------------------------------------------


def test_the_coil_pairs_are_named_by_coil_and_contrast() -> None:
    rows, chosen, features = _tina()
    chosen = qmri.name_mpm_sets(rows, chosen, features)
    named = _by_uid(rows, qmri.name_rb1cor_pairs(rows, chosen, features))
    got = {u: (named[u].datatype, named[u].suffix, named[u].candidate_entities)
           for u in ("h1", "b1", "h2", "b2", "h3", "b3")}
    assert got == {
        "h1": ("fmap", "RB1COR", {"acquisition": "headT1w"}),
        "b1": ("fmap", "RB1COR", {"acquisition": "bodyT1w"}),
        "h2": ("fmap", "RB1COR", {"acquisition": "headPDw"}),
        "b2": ("fmap", "RB1COR", {"acquisition": "bodyPDw"}),
        "h3": ("fmap", "RB1COR", {"acquisition": "headMTw"}),
        "b3": ("fmap", "RB1COR", {"acquisition": "bodyMTw"}),
    }


def test_without_names_the_contrast_is_the_next_mpm_images() -> None:
    rows, chosen, features = _tina(names=False)
    chosen = qmri.name_mpm_sets(rows, chosen, features)
    named = _by_uid(rows, qmri.name_rb1cor_pairs(rows, chosen, features))
    assert named["b2"].candidate_entities["acquisition"] == "bodyPDw"
    assert named["h3"].candidate_entities["acquisition"] == "headMTw"


def test_a_pair_needs_both_coils() -> None:
    rows, chosen, features = _tina()
    for uid in ("b1", "b2", "b3"):
        features[uid].receive_coil = "HeadNeck_64"
    chosen = qmri.name_mpm_sets(rows, chosen, features)
    named = _by_uid(rows, qmri.name_rb1cor_pairs(rows, chosen, features))
    assert named["h1"].suffix == "T1w"


# -- rf_map ----------------------------------------------------------------------------


@pytest.mark.parametrize("mode, suffix", [("TB1RFM", "TB1RFM"), ("magnitude", "magnitude1")])
def test_rf_map_is_a_b1_map(mode, suffix) -> None:
    rows, chosen, features = _tina()
    named = _by_uid(rows, qmri.name_rf_maps(rows, chosen, features, mode))
    assert (named["rf"].datatype, named["rf"].suffix, named["rf"].candidate_entities) == (
        "fmap", suffix, {})


def test_rf_map_needs_its_two_kinds_of_frame() -> None:
    rows, chosen, features = _tina()
    features["rf"].frame_types = ["M"]
    assert _by_uid(rows, qmri.name_rf_maps(rows, chosen, features))["rf"].suffix == "PDw"


@pytest.mark.parametrize("base, suffix, kind, expected", [
    ("sub-001_ses-01_TB1RFM", "TB1RFM", "M", "sub-001_ses-01_acq-anat_TB1RFM"),
    ("sub-001_ses-01_TB1RFM", "TB1RFM", "P", "sub-001_ses-01_acq-famp_TB1RFM"),
    ("sub-001_acq-x_TB1RFM", "TB1RFM", "P", "sub-001_acq-fampx_TB1RFM"),
    ("sub-001_magnitude1", "magnitude1", "M", "sub-001_magnitude1"),
    ("sub-001_magnitude1", "magnitude1", "P", "sub-001_magnitude2"),
])
def test_the_names_of_the_two_rf_map_images(base, suffix, kind, expected) -> None:
    from bidsmgr.converter.backends.dcm2niix_direct import rf_map_basename

    assert rf_map_basename(base, suffix, kind) == expected


def _enhanced_rf_map(path: Path) -> None:
    """An rf_map-like enhanced file: 3 M frames then 3 P frames, at three
    positions stored interleaved (20, 0, 10 mm), pixel values encoding
    kind and position."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.ImageType = ["ORIGINAL", "PRIMARY", "M", "NONE"]
    ds.Rows = ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.PixelRepresentation = 0
    shared = Dataset()
    orientation = Dataset()
    orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    shared.PlaneOrientationSequence = Sequence([orientation])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    frames, data = [], []
    for kind in ("M", "P"):
        for z in (20.0, 0.0, 10.0):
            item = Dataset()
            frame_type = Dataset()
            frame_type.FrameType = ["ORIGINAL", "PRIMARY", kind, "NONE"]
            item.MRImageFrameTypeSequence = Sequence([frame_type])
            position = Dataset()
            position.ImagePositionPatient = [0, 0, z]
            item.PlanePositionSequence = Sequence([position])
            frames.append(item)
            data.append(np.full((2, 2), (100 if kind == "M" else 200) + int(z), dtype=np.uint16))
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)
    ds.NumberOfFrames = len(frames)
    ds.PixelData = np.stack(data).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def test_rf_map_frames_are_split_by_kind_and_put_in_space_order(tmp_path: Path) -> None:
    """dcm2niix keeps an enhanced file's frame order, and rf_map stores its
    frames interleaved: the split sorts each kind by position."""
    from bidsmgr.converter.backends.dcm2niix_direct import split_frame_kinds

    src = tmp_path / "src"
    src.mkdir()
    _enhanced_rf_map(src / "rf.dcm")
    parts = split_frame_kinds(src, tmp_path / "parts")
    assert list(parts) == ["M", "P"]
    for kind, base in (("M", 100), ("P", 200)):
        (file,) = list(parts[kind].iterdir())
        ds = pydicom.dcmread(str(file))
        assert int(ds.NumberOfFrames) == 3 and ds.ImageType[2] == kind
        z = [float(f.PlanePositionSequence[0].ImagePositionPatient[2])
             for f in ds.PerFrameFunctionalGroupsSequence]
        assert z == [0.0, 10.0, 20.0]
        assert [int(frame[0, 0]) for frame in ds.pixel_array] == [base, base + 10, base + 20]


def test_a_file_with_one_kind_is_not_split(tmp_path: Path) -> None:
    from bidsmgr.converter.backends.dcm2niix_direct import split_frame_kinds

    src = tmp_path / "src"
    src.mkdir()
    (src / "notes.txt").write_text("not a DICOM")
    assert split_frame_kinds(src, tmp_path / "parts") == {}


# -- uncorrected reconstructions ---------------------------------------------------------


@pytest.mark.parametrize("leave_out", [True, False])
def test_an_uncorrected_twin_is_named_rec_nd(leave_out) -> None:
    rows, chosen, features = _tina()
    chosen = qmri.name_mpm_sets(rows, chosen, features)
    gone: dict = {}
    named = _by_uid(rows, qmri.name_uncorrected(rows, chosen, features,
                                                leave_out=leave_out, left_out=gone))
    assert named["t1nd"].candidate_entities["reconstruction"] == "nd"
    assert "reconstruction" not in named["t1"].candidate_entities
    nd_key = next(r.row_id.hex for r in rows if r.series_uid == "t1nd")
    assert (nd_key in gone) is leave_out
    if leave_out:
        assert "acq-T1w_MPM" in gone[nd_key]


def test_an_uncorrected_series_alone_is_left_as_it_is() -> None:
    rows, chosen, features = _tina()
    rows = [r for r in rows if r.series_uid == "t1nd"]
    chosen = {r.row_id.hex: chosen[r.row_id.hex] for r in rows}
    gone: dict = {}
    named = _by_uid(rows, qmri.name_uncorrected(rows, chosen, features, left_out=gone))
    assert "reconstruction" not in named["t1nd"].candidate_entities and not gone


# -- the header ------------------------------------------------------------------------


def _xa_header(*, mt: str, coil: str) -> Dataset:
    ds = Dataset()
    ds.Manufacturer = "Siemens Healthineers"
    shared = Dataset()
    modifier = Dataset()
    modifier.MagnetizationTransfer = mt
    shared.MRImagingModifierSequence = Sequence([modifier])
    receive = Dataset()
    receive.ReceiveCoilName = coil
    shared.MRReceiveCoilSequence = Sequence([receive])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    return ds


def test_mt_and_the_coil_are_read_from_an_enhanced_header() -> None:
    from bidsmgr.classifier.acquisition.features import series_facts

    on = series_facts(_xa_header(mt="OFF_RESONANCE", coil="HeadNeck_64"))
    off = series_facts(_xa_header(mt="NONE", coil="Body"))
    assert (on["mt"], on["receive_coil"]) == (True, "HeadNeck_64")
    assert (off["mt"], off["receive_coil"]) == (False, "Body")


def test_raw_data_storage_is_no_image(tmp_path: Path) -> None:
    from bidsmgr.inventory.mri_dicom import RAW_DATA_STORAGE, _read_one

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = RAW_DATA_STORAGE
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(tmp_path / "raw.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = RAW_DATA_STORAGE
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesDescription = "rf_map"
    ds.Rows = ds.Columns = 64
    ds.save_as(str(tmp_path / "raw.dcm"), enforce_file_format=True)
    assert _read_one(str(tmp_path / "raw.dcm"), tmp_path)["has_pixels"] is False


# -- the sidecar ---------------------------------------------------------------------------


def test_mpm_sidecars_get_mtstate_and_the_excitation_time(tmp_path: Path) -> None:
    import json

    from bidsmgr.metadata.engine import run_metadata

    root = tmp_path / "ds"
    anat = root / "sub-001" / "anat"
    anat.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps(
        {"Name": "x", "BIDSVersion": "1.11.2", "DatasetType": "raw"}))
    for name in ("sub-001_acq-MTw_echo-1_flip-2_mt-on_MPM", "sub-001_acq-tfl_T1w"):
        (anat / f"{name}.nii.gz").write_bytes(b"")
        (anat / f"{name}.json").write_text(json.dumps({"RepetitionTime": 0.044, "FlipAngle": 6}))
    # An MP2RAGE's TR is the time between inversions, not between excitations.
    mp2rage = "sub-001_inv-1_MP2RAGE"
    (anat / f"{mp2rage}.nii.gz").write_bytes(b"")
    (anat / f"{mp2rage}.json").write_text(json.dumps(
        {"RepetitionTime": 5, "InversionTime": 0.822, "FlipAngle": 4}))
    run_metadata(root)
    mpm = json.loads((anat / "sub-001_acq-MTw_echo-1_flip-2_mt-on_MPM.json").read_text())
    t1 = json.loads((anat / "sub-001_acq-tfl_T1w.json").read_text())
    assert mpm["MTState"] is True and mpm["RepetitionTimeExcitation"] == 0.044
    assert "RepetitionTimeExcitation" not in t1
    prepared = json.loads((anat / f"{mp2rage}.json").read_text())
    assert prepared.get("RepetitionTimeExcitation") != 5


# -- the preview ----------------------------------------------------------------------------


def test_the_preview_predicts_both_rf_map_images_and_the_nii_note() -> None:
    from bidsmgr.converter.output_plan import HMRI_NII_NOTE, PlanOptions, approximate, plan_output

    base = {"participant_id": "sub-001", "session": "", "include": "1", "modality": "mri",
            "source_file": "", "acq_time": "", "study_date": "", "dataset": "ds"}
    rows = [
        {**base, "datatype": "fmap", "bids_name": "sub-001_TB1RFM", "series_uid": "u1",
         "sequence": "rf_map", "bids_guess_suffix": "TB1RFM",
         "bids_guess_classifier": "acquisition+rf_map"},
        {**base, "datatype": "anat", "bids_name": "sub-001_acq-PDw_echo-1_flip-1_mt-off_MPM",
         "series_uid": "u2", "sequence": "acq-PDw_MPM", "bids_guess_suffix": "MPM",
         "bids_guess_classifier": "acquisition+mpm"},
    ]
    df = pd.DataFrame(rows)
    plan = plan_output(df, options=PlanOptions(dataset="ds"))
    paths = {f.path for f in plan.files}
    assert "sub-001/fmap/sub-001_acq-anat_TB1RFM.nii.gz" in paths
    assert "sub-001/fmap/sub-001_acq-famp_TB1RFM.nii.gz" in paths
    assert "sub-001/fmap/sub-001_TB1RFM.nii.gz" not in paths
    sidecar = plan.find("sub-001/anat/sub-001_acq-PDw_echo-1_flip-1_mt-off_MPM.json")
    assert HMRI_NII_NOTE in approximate(df, sidecar, PlanOptions(dataset="ds")).note
    plain = approximate(df, sidecar, PlanOptions(dataset="ds", compress=False)).note
    assert HMRI_NII_NOTE not in plain


# -- the Overview ----------------------------------------------------------------------------


def test_the_overview_says_what_the_mpm_set_is_and_what_it_lacks() -> None:
    from bidsmgr.inventory.overview import build_overview

    base = {"participant_id": "sub-001", "session": "", "include": "1", "modality": "mri",
            "dataset": "ds"}
    names = [("anat", f"sub-001_acq-{c}_echo-1_flip-1_mt-off_MPM") for c in ("PDw", "T1w")]
    names += [("fmap", f"sub-001_acq-{coil}{c}_RB1COR") for c in ("PDw", "T1w")
              for coil in ("head", "body")]
    df = pd.DataFrame([{**base, "datatype": d, "bids_name": n} for d, n in names])
    texts = {f.key: f.text for f in build_overview(df).findings}
    assert "PDw and T1w, each with its head and body receive-field pair" in texts["mpm-set"]
    assert "mpm-pairs" not in texts
    df = df[df["bids_name"] != "sub-001_acq-bodyT1w_RB1COR"]
    texts = {f.key: f.text for f in build_overview(df).findings}
    assert "T1w has no complete head and body receive-field pair" in texts["mpm-pairs"]
