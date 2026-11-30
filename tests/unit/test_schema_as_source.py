"""BIDS facts asked of the schema, not restated by hand (phase 0c, 2026-11-30).

An audit of the code (plan ``QMRI_MEG_TOPOGRAPHY_QC_PLAN.md`` section 2c.1)
found 57 places that restated the standard in a hand list; 24 of them already
disagreed with BIDS 1.11.2. Each test here pins one answer to the schema.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bidsmgr import schema


# -- the adapter ------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("sub-01_T1w.nii.gz", ("sub-01_T1w", ".nii.gz")),
    ("sub-01_sample-a_SEM.ome.tif", ("sub-01_sample-a_SEM", ".ome.tif")),
    ("sub-01_task-a_recording-x_physio.tsv.gz", ("sub-01_task-a_recording-x_physio", ".tsv.gz")),
    ("sub-01_task-a_meg.ds/", ("sub-01_task-a_meg", ".ds")),
    ("README", ("README", "")),
])
def test_a_name_splits_at_its_first_dot(name, expected) -> None:
    assert schema.split_name(name) == expected


def test_the_suffix_is_the_last_part_of_the_stem() -> None:
    assert schema.name_suffix("sub-01_task-a_nirs.snirf") == "nirs"
    assert schema.name_suffix("sub-01_task-a_meg.con") == "meg"


def test_the_mri_datatypes_come_from_the_modalities() -> None:
    assert set(schema.modality_datatypes("mri")) == {"anat", "dwi", "fmap", "func", "perf"}
    assert schema.modality_datatypes("no such") == ()


def test_the_datatypes_of_an_extension() -> None:
    assert schema.datatypes_with_extension(".fif") == ("meg",)
    assert set(schema.datatypes_with_extension(".edf")) == {"eeg", "emg", "ieeg"}
    assert "asl" in schema.suffixes_with_extension("perf", ".nii.gz")
    assert "aslcontext" not in schema.suffixes_with_extension("perf", ".nii.gz")


def test_the_tables_that_hold_a_participant() -> None:
    assert set(schema.tables_with_column("participant_id")) == {
        "participants.tsv", "samples.tsv", "phenotype/*.tsv"}


# -- the column order tool ---------------------------------------------------

@pytest.mark.parametrize("rel, header, expected", [
    ("sub-01/ieeg/sub-01_task-a_channels.tsv",
     ["name", "type", "high_cutoff", "units", "low_cutoff", "extra"],
     ["name", "type", "units", "low_cutoff", "high_cutoff", "extra"]),
    ("sub-01/nirs/sub-01_task-a_channels.tsv",
     ["name", "type", "units", "source", "detector", "wavelength_nominal"],
     ["name", "type", "source", "detector", "wavelength_nominal", "units"]),
    ("participants.tsv", ["age", "participant_id", "sex"], ["participant_id", "age", "sex"]),
    ("sub-01/func/sub-01_task-a_events.tsv", ["trial_type", "duration", "onset"],
     ["onset", "duration", "trial_type"]),
])
def test_tables_are_put_in_the_order_their_rule_declares(rel, header, expected) -> None:
    """It used to call an adapter that did not exist and fall back to a
    table keyed by suffix alone: iEEG and NIRS channels came out in orders
    the standard forbids."""
    from bidsmgr.editor.tsv_edit import _ordered_header

    root = Path("/d")
    assert _ordered_header(root / rel, header, root) == expected


# -- the validator's supplements ----------------------------------------------

@pytest.mark.parametrize("rel, datatype, suffix", [
    ("sub-01/nirs/sub-01_task-a_nirs.snirf", "nirs", "nirs"),
    ("sub-01/meg/sub-01_task-a_meg.con", "meg", "meg"),
    ("sub-01/micr/sub-01_sample-a_SEM.ome.tif", "micr", "SEM"),
    ("sub-01/func/sub-01_task-a_recording-x_physio.tsv.gz", "func", "physio"),
])
def test_a_findings_suffix_is_read_from_the_name(rel, datatype, suffix) -> None:
    from bidsmgr.editor.bidsmgr_checks import infer_datatype_suffix

    root = Path("/d")
    assert infer_datatype_suffix(root / rel, root) == (datatype, suffix)


@pytest.mark.parametrize("rel, sidecar", [
    ("sub-01/nirs/sub-01_task-a_nirs.snirf", "sub-01_task-a_nirs.json"),
    ("sub-01/motion/sub-01_task-a_tracksys-x_motion.tsv", "sub-01_task-a_tracksys-x_motion.json"),
    ("sub-01/func/sub-01_task-a_recording-x_physio.tsv.gz", "sub-01_task-a_recording-x_physio.json"),
    ("sub-01/anat/sub-01_T1w.nii.gz", "sub-01_T1w.json"),
])
def test_every_data_file_has_its_sidecar(rel, sidecar) -> None:
    """Its findings reach the editable JSON (the fix button)."""
    from bidsmgr.editor.bidsmgr_checks import sibling_json

    assert sibling_json(Path("/d") / rel).name == sidecar
    assert sibling_json(Path("/d/sub-01/anat/sub-01_T1w.json")) is None


# -- companions: what is a recording ----------------------------------------------

def test_side_files_are_not_offered_companions() -> None:
    """A hand list missed headshape, optodes, aslcontext and physioevents:
    the repair asked for a channels.tsv for a headshape.pos."""
    from bidsmgr.fixups.associations import missing_for

    files = ["sub-01/meg/sub-01_headshape.pos", "sub-01/nirs/sub-01_optodes.tsv",
             "sub-01/perf/sub-01_aslcontext.tsv",
             "sub-01/func/sub-01_task-a_physioevents.tsv.gz"]
    assert missing_for(files) == []
    sources = {source for _t, _k, source, _d in missing_for(
        files + ["sub-01/meg/sub-01_task-a_meg.fif"])}
    assert sources == {"sub-01/meg/sub-01_task-a_meg.fif"}


# -- "Read as" in Write sidecars ---------------------------------------------------

def test_read_as_offers_what_the_extension_allows() -> None:
    from bidsmgr.editor.sidecars import kind_choices

    nifti = dict(kind_choices(Path("/x/scan.nii.gz")))
    assert "aslcontext" not in nifti["perf"] and "asl" in nifti["perf"]
    assert "blood" not in nifti["pet"]
    assert [d for d, _ in kind_choices(Path("/x/rec.fif"))] == ["meg"]
    assert {d for d, _ in kind_choices(Path("/x/rec.edf"))} == {"eeg", "emg", "ieeg"}


def test_physio_in_any_folder_the_standard_allows_is_read_there(tmp_path: Path) -> None:
    from bidsmgr.editor.sidecars import kind_of

    path = tmp_path / "x" / "ieeg" / "rec_physio.tsv.gz"
    assert kind_of(tmp_path, path).datatype == "ieeg"


# -- the guard: product choices may only name what the standard defines -------------

def _datatypes() -> set[str]:
    return set(schema.list_datatypes())


def _suffixes() -> set[str]:
    return set(schema.list_suffixes())


def _product_datatype_lists():
    from bidsmgr.converter import output_plan
    from bidsmgr.deface import select
    from bidsmgr.editor import headers, linkage
    from bidsmgr.inventory import overview
    from bidsmgr.qc import run

    yield "qc.run.DATATYPES", run.DATATYPES
    yield "deface.select.FACE_BEARING_DATATYPES", select.FACE_BEARING_DATATYPES
    yield "inventory.overview._DATATYPE_ORDER", overview._DATATYPE_ORDER
    yield "converter.output_plan._MNE_DATATYPES", output_plan._MNE_DATATYPES
    yield "editor.headers.NIFTI_DATATYPES", headers.NIFTI_DATATYPES
    yield "editor.headers.MEG_DATATYPES", headers.MEG_DATATYPES
    yield "editor.headers.EEG_DATATYPES", headers.EEG_DATATYPES
    for field, allowed in {**linkage._FIELD_DATATYPES, **linkage._TARGET_DATATYPES}.items():
        if allowed:
            yield f"editor.linkage[{field}]", allowed


def _product_suffix_lists():
    from bidsmgr.cli import scan
    from bidsmgr.deface import select
    from bidsmgr.editor import sidecars
    from bidsmgr.fixups import associations, dummy_volumes

    yield "cli.scan._PLANNED_VOLUME_SUFFIXES", scan._PLANNED_VOLUME_SUFFIXES
    yield "fixups.dummy_volumes.DROPPABLE_SUFFIXES", dummy_volumes.DROPPABLE_SUFFIXES
    yield "fixups.associations._NO_COMPANIONS", associations._NO_COMPANIONS
    yield "editor.sidecars._NOT_RECORDINGS", sidecars._NOT_RECORDINGS
    yield "deface.select.NOT_HEAD_IMAGES", select.NOT_HEAD_IMAGES


def test_every_datatype_a_product_choice_names_exists() -> None:
    """A choice of datatypes is ours; the datatypes are the standard's. A
    typo (``asl`` listed as a datatype) or a datatype a new BIDS version
    renames fails here instead of quietly matching nothing."""
    unknown = {name: sorted(set(values) - _datatypes())
               for name, values in _product_datatype_lists()}
    assert not {k: v for k, v in unknown.items() if v}, unknown


def test_every_suffix_a_product_choice_names_exists() -> None:
    unknown = {name: sorted(set(values) - _suffixes())
               for name, values in _product_suffix_lists()}
    assert not {k: v for k, v in unknown.items() if v}, unknown


def test_the_runs_a_fieldmap_corrects_are_real_pairs() -> None:
    from bidsmgr.editor.headers import _DEFAULT_SUFFIX
    from bidsmgr.fixups.intended_for import TARGETS

    pairs = [(d, s) for d, ss in TARGETS.items() for s in ss] + list(_DEFAULT_SUFFIX.items())
    assert [p for p in pairs if p[1] not in schema.list_suffixes(p[0])] == []
