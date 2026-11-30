"""MEG sidecars completed from the recording (``fixups/meg_sidecar``).

The values mne-bids writes are those it wrote for the Oldenburg TRIUX click
task (2026-11-30): ``DewarPosition: "n/a"``, ``HeadCoilFrequency: []``,
``Manufacturer: "Elekta"``, a coordinate system with the coils among the
landmarks and the landmarks among the coils.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bidsmgr.fixups.meg_sidecar import (
    empty_room_links,
    enrich_meg_sidecars,
    merge_meg_fields,
    separate_coordinates,
)

MNE_BIDS = {"Manufacturer": "Elekta", "SoftwareFilters": {"SpatialCompensation": {"GradientOrder": 0}},
            "DewarPosition": "n/a", "ContinuousHeadLocalization": True, "HeadCoilFrequency": [],
            "PowerLineFrequency": 50}
FOUND = {"DewarPosition": "upright", "Manufacturer": "MEGIN",
         "ManufacturersModelName": "TRIUX NM23900N", "DeviceSerialNumber": "3127",
         "HeadCoilFrequency": [261.3, 278.0], "ContinuousHeadLocalization": False,
         "PowerLineFrequency": 60,
         "SoftwareFilters": {"MaxFilter": {"Description": "temporal signal space separation"}},
         "RecordedValues": {"GantryAngle": {"Value": 68.0}}}


def test_what_mne_bids_left_empty_is_filled() -> None:
    out = merge_meg_fields(MNE_BIDS, FOUND)
    assert out["DewarPosition"] == "upright"
    assert out["HeadCoilFrequency"] == [261.3, 278.0]
    assert out["ManufacturersModelName"] == "TRIUX NM23900N"
    assert out["DeviceSerialNumber"] == "3127"


def test_a_real_value_is_kept_except_two_the_recording_decides_better() -> None:
    out = merge_meg_fields(MNE_BIDS, FOUND)
    assert out["PowerLineFrequency"] == 50, "mne-bids' real value stays"
    assert out["Manufacturer"] == "MEGIN", "a TRIUX is MEGIN's, not Elekta's (D9)"
    assert out["ContinuousHeadLocalization"] is False, "measured replaces read"
    kept = merge_meg_fields({**MNE_BIDS, "Manufacturer": "Something"}, FOUND)
    assert kept["Manufacturer"] == "Something"


def test_maxfilter_joins_the_software_filters() -> None:
    out = merge_meg_fields(MNE_BIDS, FOUND)
    assert out["SoftwareFilters"] == {
        "SpatialCompensation": {"GradientOrder": 0},
        "MaxFilter": {"Description": "temporal signal space separation"}}
    out = merge_meg_fields({**MNE_BIDS, "SoftwareFilters": "n/a"}, FOUND)
    assert list(out["SoftwareFilters"]) == ["MaxFilter"]


def test_recorded_values_are_merged_and_order_is_kept() -> None:
    out = merge_meg_fields({**MNE_BIDS, "RecordedValues": {"Other": 1}}, FOUND)
    assert out["RecordedValues"] == {"Other": 1, "GantryAngle": {"Value": 68.0}}
    assert list(out)[:len(MNE_BIDS)] == list(MNE_BIDS), "new keys are appended"
    assert merge_meg_fields(MNE_BIDS, FOUND) is not MNE_BIDS
    assert MNE_BIDS["DewarPosition"] == "n/a", "the input is not changed"


def test_the_empty_room_link_never_replaces_one() -> None:
    uri = "bids::sub-001/meg/sub-001_task-noise_meg.fif"
    assert merge_meg_fields(MNE_BIDS, {}, empty_room=uri)["AssociatedEmptyRoom"] == uri
    stated = {**MNE_BIDS, "AssociatedEmptyRoom": "bids::sub-emptyroom/x.fif"}
    assert merge_meg_fields(stated, {}, empty_room=uri)["AssociatedEmptyRoom"] == \
        "bids::sub-emptyroom/x.fif"


def test_landmarks_and_coils_are_kept_apart() -> None:
    both = {"NAS": [0, 1, 0], "LPA": [-1, 0, 0], "RPA": [1, 0, 0], "coil1": [0, 0, 1]}
    data = {"MEGCoordinateSystem": "ElektaNeuromag", "HeadCoilCoordinates": dict(both),
            "AnatomicalLandmarkCoordinates": dict(both)}
    out = separate_coordinates(data)
    assert list(out["AnatomicalLandmarkCoordinates"]) == ["NAS", "LPA", "RPA"]
    assert list(out["HeadCoilCoordinates"]) == ["coil1"]
    assert out["MEGCoordinateSystem"] == "ElektaNeuromag"
    assert separate_coordinates({"MEGCoordinateSystem": "CTF"}) == {"MEGCoordinateSystem": "CTF"}


def _row(name, when, *, participant="sub-001", session="", source="x.fif"):
    return {"datatype": "meg", "bids_name": name, "recording_time": when,
            "participant_id": participant, "session": session, "source_file": source}


def test_each_recording_links_the_empty_room_of_its_day() -> None:
    df = pd.DataFrame([
        _row("sub-001_task-click_meg", "2026-11-25T15:17:56+00:00"),
        _row("sub-001_task-click_proc-tsss_meg", "2026-11-25T15:17:56+00:00"),
        _row("sub-001_task-noise_meg", "2026-11-25T14:52:59+00:00"),
        _row("sub-002_task-click_meg", "2026-11-26T10:00:00+00:00", participant="sub-002"),
        {"datatype": "anat", "bids_name": "sub-001_T1w", "recording_time": ""},
    ])
    links = empty_room_links(df)
    assert links == {
        "sub-001_task-click_meg": "bids::sub-001/meg/sub-001_task-noise_meg.fif",
        "sub-001_task-click_proc-tsss_meg": "bids::sub-001/meg/sub-001_task-noise_meg.fif",
    }, "the empty room itself, another day and other datatypes link nothing"


def test_a_shared_empty_room_and_the_nearest_in_time() -> None:
    df = pd.DataFrame([
        _row("sub-001_task-a_meg", "2026-11-25T09:00:00"),
        _row("sub-002_task-a_meg", "2026-11-25T17:00:00", participant="sub-002"),
        _row("sub-emptyroom_ses-20261125_task-noise_meg", "2026-11-25T08:30:00",
             participant="sub-emptyroom", session="ses-20261125"),
        _row("sub-emptyroom_ses-20261125_task-noise_run-2_meg", "2026-11-25T16:30:00",
             participant="sub-emptyroom", session="ses-20261125", source="erm.ds"),
    ])
    links = empty_room_links(df)
    assert links["sub-001_task-a_meg"] == \
        "bids::sub-emptyroom/ses-20261125/meg/sub-emptyroom_ses-20261125_task-noise_meg.fif"
    assert links["sub-002_task-a_meg"].endswith("task-noise_run-2_meg.ds"), "nearest, CTF kept"
    assert empty_room_links(pd.DataFrame()) == {}


def test_the_staged_files_are_completed(tmp_path: Path, monkeypatch) -> None:
    from bidsmgr.recording_meta import meg_header
    from bidsmgr.recording_meta.meg_header import MegHeader

    meg = tmp_path / "sub-001" / "meg"
    meg.mkdir(parents=True)
    sidecar = meg / "sub-001_task-click_meg.json"
    sidecar.write_text(json.dumps(MNE_BIDS))
    coords = meg / "sub-001_coordsystem.json"
    coords.write_text(json.dumps({"AnatomicalLandmarkCoordinates": {"NAS": [0], "coil1": [1]}}))
    monkeypatch.setattr(meg_header, "read_meg_header",
                        lambda path, **kw: MegHeader(system="TRIUX", gantry_angle=68.0,
                                                     gantry_limits=(("Upright", 68.0),)))

    class Task:
        datatype, basename = "meg", "sub-001_task-click_meg"
        source_files = (tmp_path / "raw.fif",)

    changed = enrich_meg_sidecars(tmp_path, [Task()],
                                  empty_rooms={Task.basename: "bids::sub-001/meg/n.fif"})
    assert changed == 2
    data = json.loads(sidecar.read_text())
    assert data["DewarPosition"] == "upright" and data["Manufacturer"] == "MEGIN"
    assert data["AssociatedEmptyRoom"] == "bids::sub-001/meg/n.fif"
    assert json.loads(coords.read_text())["AnatomicalLandmarkCoordinates"] == {"NAS": [0]}
    assert enrich_meg_sidecars(tmp_path, [Task()]) == 0, "a second pass changes nothing"


def test_a_stated_value_wins_over_the_recordings(tmp_path: Path) -> None:
    """The conversion fills DewarPosition from the gantry angle; a position
    the user states (Dataset metadata) is written over it by the metadata
    step, and the recorded angle stays in RecordedValues."""
    from bidsmgr.fixups.sidecar_schema import apply_stated_metadata
    from bidsmgr.recording_meta import AcquisitionSpec, RecordingMetaSpec

    folder = tmp_path / "sub-01" / "meg"
    folder.mkdir(parents=True)
    sidecar = folder / "sub-01_task-click_meg.json"
    sidecar.write_text(json.dumps(merge_meg_fields(MNE_BIDS, FOUND)))
    (tmp_path / "dataset_description.json").write_text(json.dumps(
        {"Name": "t", "BIDSVersion": "1.10.0"}))
    apply_stated_metadata(tmp_path, RecordingMetaSpec(
        defaults=AcquisitionSpec(dewar_position="supine")))
    data = json.loads(sidecar.read_text())
    assert data["DewarPosition"] == "supine"
    assert data["RecordedValues"]["GantryAngle"] == {"Value": 68.0}
    assert data["Manufacturer"] == "MEGIN", "what the user did not state stays"
