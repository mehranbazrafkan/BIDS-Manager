"""Each image of a Dixon acquisition gets its own BIDS name.

Since v1.0.20261029 dcm2niix writes the water, fat, in-phase and out-phase
images of a Dixon series as separate files with its own tails
(``<basename>_fat``, per echo ``<basename>_e2_inphase``); before, the four came
out as ONE image holding them all as volumes. Written as they are, the tails
make names the standard does not define (``sub-040_T2w_fat``, the Philips
Dixon QA sets of the vendor test data, 2026-11-30). The backend now turns each
tail into ``rec-<kind>`` (and ``echo-<n>``), the labels dcm2niix's own
BidsGuess proposes, and the BIDS preview predicts the same names.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bidsmgr.classifier.acquisition.features import SeriesFeatures
from bidsmgr.converter.backends.dcm2niix_direct import (
    _name_dixon,
    _name_echoes,
    dixon_basename,
)
from bidsmgr.converter.output_plan import plan_output
from bidsmgr.converter.types import ConvertTask


def _task(tmp_path: Path, basename: str, datatype: str, suffix: str) -> ConvertTask:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    dcm = src / "IMG0001.dcm"
    dcm.write_bytes(b"DICM")
    return ConvertTask(
        row_id="r1", series_uid="1.2.3", source_dicom_files=(dcm,), dataset="study",
        bids_root=tmp_path / "bids" / "study", subject="01", session=None,
        datatype=datatype, suffix=suffix, entities={"sub": "01"}, basename=basename,
        expected_outputs=(".nii.gz", ".json"),
    )


def _staged(folder: Path, names: list[str]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        path = folder / name
        path.write_text(json.dumps({}) if name.endswith(".json") else "image")
        out.append(path)
    return out


@pytest.mark.parametrize("basename, datatype, suffix, kind, echo, expected", [
    ("sub-040_acq-SKRMTSEp21_T2w", "anat", "T2w", "fat", None,
     "sub-040_acq-SKRMTSEp21_rec-fat_T2w"),
    ("sub-040_acq-SKRMTSEp21_T2w", "anat", "T2w", "outphase", None,
     "sub-040_acq-SKRMTSEp21_rec-outphase_T2w"),
    ("sub-039_acq-SSRMFFEp15_echo-1_MEGRE", "anat", "MEGRE", "inphase", 2,
     "sub-039_acq-SSRMFFEp15_rec-inphase_echo-2_MEGRE"),
    ("sub-01_rec-norm_T1w", "anat", "T1w", "water", None, "sub-01_rec-normwater_T1w"),
    ("sub-01_magnitude1", "fmap", "magnitude1", "water", None, None),
    ("sub-01_T1w", "anat", "T1w", "bone", None, None),
])
def test_the_name_of_one_dixon_image(basename, datatype, suffix, kind, echo, expected) -> None:
    assert dixon_basename(basename, datatype, suffix, kind, echo) == expected


def test_the_four_images_are_named_by_rec(tmp_path: Path) -> None:
    base = "sub-040_acq-SKRMTSEp21_T2w"
    out = tmp_path / "anat"
    names = [f"{base}_{k}{e}" for k in ("water", "fat", "inphase", "outphase")
             for e in (".nii.gz", ".json")]
    staged = _name_dixon(_staged(out, names), _task(tmp_path, base, "anat", "T2w"))
    assert sorted(p.name for p in staged) == sorted(
        f"sub-040_acq-SKRMTSEp21_rec-{k}_T2w{e}" for k in ("water", "fat", "inphase", "outphase")
        for e in (".nii.gz", ".json"))
    assert all(p.exists() for p in staged)


def test_a_dixon_tail_with_an_echo_is_named_before_the_echoes(tmp_path: Path) -> None:
    """``_e2_inphase`` is a Dixon image of echo 2; the echo naming that runs
    after must leave it alone (its tail is not ``_e<n>`` or ``_e<n>_ph``)."""
    base = "sub-039_acq-SSRMFFEp15_echo-1_MEGRE"
    task = _task(tmp_path, base, "anat", "MEGRE")
    names = [f"{base}_e1_fat.nii.gz", f"{base}_e1_water.nii.gz", f"{base}_e2_inphase.nii.gz",
             f"{base}_e3_outphase.nii.gz"]
    staged = _name_echoes(_name_dixon(_staged(tmp_path / "anat", names), task), task)
    assert sorted(p.name for p in staged) == sorted([
        "sub-039_acq-SSRMFFEp15_rec-fat_echo-1_MEGRE.nii.gz",
        "sub-039_acq-SSRMFFEp15_rec-water_echo-1_MEGRE.nii.gz",
        "sub-039_acq-SSRMFFEp15_rec-inphase_echo-2_MEGRE.nii.gz",
        "sub-039_acq-SSRMFFEp15_rec-outphase_echo-3_MEGRE.nii.gz",
    ])


def test_a_taken_name_is_never_overwritten(tmp_path: Path) -> None:
    base = "sub-01_T2w"
    out = tmp_path / "anat"
    staged = _staged(out, [f"{base}_fat.nii.gz", "sub-01_rec-fat_T2w.nii.gz"])
    result = _name_dixon(staged, _task(tmp_path, base, "anat", "T2w"))
    assert {p.name for p in result} == {f"{base}_fat.nii.gz", "sub-01_rec-fat_T2w.nii.gz"}


def test_files_that_are_not_dixon_images_are_left_alone(tmp_path: Path) -> None:
    base = "sub-01_T1w"
    staged = _staged(tmp_path / "anat", [f"{base}.nii.gz", f"{base}.json", f"{base}_e1.nii.gz"])
    assert _name_dixon(staged, _task(tmp_path, base, "anat", "T1w")) == staged


def test_a_fieldmap_is_left_to_the_fieldmap_fixup(tmp_path: Path) -> None:
    base = "sub-01_magnitude1"
    staged = _staged(tmp_path / "fmap", [f"{base}_water.nii.gz"])
    assert _name_dixon(staged, _task(tmp_path, base, "fmap", "magnitude1")) == staged


def test_the_preview_predicts_one_image_per_dixon_kind() -> None:
    row = {"participant_id": "sub-040", "session": "", "datatype": "anat",
           "bids_name": "sub-040_acq-SKRMTSEp21_T2w", "bids_guess_suffix": "T2w", "include": "1",
           "modality": "mri", "series_uid": "u1", "source_file": "", "sequence": "TSEDix",
           "acq_time": "", "study_date": "", "dataset": "ds"}
    feats = {"u1": SeriesFeatures(image_type=["ORIGINAL", "PRIMARY", "DIXON", "MIXED", "WATER",
                                              "FAT", "IN_PHASE", "OUT_OF_PHASE"])}
    paths = {f.path for f in plan_output(pd.DataFrame([row]), features=feats).files}
    for kind in ("water", "fat", "inphase", "outphase"):
        assert f"sub-040/anat/sub-040_acq-SKRMTSEp21_rec-{kind}_T2w.nii.gz" in paths
    assert "sub-040/anat/sub-040_acq-SKRMTSEp21_T2w.nii.gz" not in paths
