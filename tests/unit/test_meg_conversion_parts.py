"""The parts of phase 2 around the MEG reader: the words Properties shows,
the BIDS preview's MEG names and fields, MaxFilter's log as source data, and
the ``--meg-config`` flags."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bidsmgr.recording_meta.meg_header import MaxFilterStep, MegHeader, describe

TRIUX = dict(system="TRIUX", model="NM23900N", serial="3127", format="fif",
             gantry_angle=68.0, gantry_source="FIF gantry_angle",
             gantry_limits=(("Upright", 68.0),), highpass_hz=0.1, lowpass_hz=330.0,
             coil_freqs=(261.3, 278.0, 294.7), coils_accepted=(1, 3), coils_running=True,
             coil_peak_ratios=(1e5, 2e5, 3e5), n_landmarks=3, n_hpi_points=5,
             n_head_points=220, has_device_to_head=True,
             identifiers=("first_name", "his_id"))


def test_what_properties_says() -> None:
    facts = {f.key: f for f in describe(MegHeader(**TRIUX))}
    assert facts["System"].value == "MEGIN TRIUX NM23900N, serial 3127"
    assert facts["Dewar"].value == "upright" and not facts["Dewar"].attention
    assert facts["Head coils"].value == "3 coils, 2 accepted (1, 3); ran during the recording"
    assert "261.3, 278, 294.7 Hz" in facts["Head coils"].why
    assert facts["Identity"].attention
    assert "first name, hospital ID" in facts["Identity"].why
    assert "Empty room" not in facts and "MaxFilter" not in facts


def test_what_properties_says_of_a_processed_empty_room() -> None:
    header = MegHeader(system="TRIUX", gantry_angle=25.0,
                       gantry_limits=(("Liquefaction", 25.0),),
                       maxfilter=(MaxFilterStep(tsss=True, movement_compensation=True,
                                                buffer_s=4.0, correlation_limit=0.9),))
    facts = {f.key: f for f in describe(header, name="erm.fif")}
    assert facts["Dewar"].value == "not decided" and facts["Dewar"].attention
    assert facts["MaxFilter"].value == "tSSS, buffer 4 s, correlation 0.9, movement compensated"
    assert "proc-tsssmc" in facts["MaxFilter"].why
    assert "Empty room" in facts


# ---------------------------------------------------------------------------
# The preview
# ---------------------------------------------------------------------------


def test_the_preview_names_meg_files_as_the_backend_writes_them() -> None:
    from bidsmgr.converter.output_plan import _mne_basename

    assert _mne_basename("sub-001_task-click_proc-tsss_meg") == "sub-001_task-click_proc-tsss_meg"
    assert _mne_basename("sub-001_ses-1_task-a_acq-x_run-01_proc-sss_meg") == \
        "sub-001_ses-1_task-a_acq-x_run-1_proc-sss_meg"
    assert _mne_basename("sub-001_task-a_rec-y_eeg") == "sub-001_task-a_eeg", \
        "an entity mne-bids is not handed is not written"


def _meg_row(name: str, source: str, when: str, derived: dict) -> dict:
    return {"participant_id": "sub-001", "session": "", "include": "1", "modality": "meg",
            "datatype": "meg", "bids_name": name, "bids_path": name,
            "bids_guess_suffix": "meg", "entities": json.dumps({"subject": "001"}),
            "source_file": source, "series_uid": "", "recording_time": when,
            "dataset": "ds", "format": "FIF", "_derived_fields": json.dumps(derived)}


def test_the_preview_completes_a_meg_sidecar_as_the_conversion_does() -> None:
    from bidsmgr.converter.output_plan import approximate, plan_output

    derived = {"DewarPosition": "upright", "Manufacturer": "MEGIN",
               "HeadCoilFrequency": [261.3], "ContinuousHeadLocalization": False,
               "RecordedValues": {"GantryAngle": {"Value": 68.0}}}
    df = pd.DataFrame([
        _meg_row("sub-001_task-click_meg", "a/task_click.fif", "2026-11-25T15:17:56", derived),
        _meg_row("sub-001_task-noise_meg", "a/task_empty.fif", "2026-11-25T14:52:59", {}),
    ])
    plan = plan_output(df)
    sidecar = next(f for f in plan.files if f.path.endswith("task-click_meg.json"))
    fields = {k: (v, src) for k, v, src in approximate(df, sidecar).fields}
    assert fields["DewarPosition"] == ("upright", "scan"), "not mne-bids' n/a"
    assert fields["Manufacturer"][0] == "MEGIN"
    assert fields["ContinuousHeadLocalization"][0] is False
    assert fields["RecordedValues"][0] == {"GantryAngle": {"Value": 68.0}}
    assert fields["AssociatedEmptyRoom"][0] == "bids::sub-001/meg/sub-001_task-noise_meg.fif"
    noise = next(f for f in plan.files if f.path.endswith("task-noise_meg.json"))
    assert "AssociatedEmptyRoom" not in {k for k, _v, _s in approximate(df, noise).fields}


# ---------------------------------------------------------------------------
# MaxFilter's log
# ---------------------------------------------------------------------------


def test_a_fif_brings_its_maxfilter_log(tmp_path: Path) -> None:
    from bidsmgr.converter.sourcedata import recording_files

    fif = tmp_path / "task_click_tsss.fif"
    fif.write_bytes(b"x")
    (tmp_path / "task_click_tsss.TXT").write_text("Static bad channels (1): 113")
    (tmp_path / "task_click.txt").write_text("not this one")
    names = [p.name for p in recording_files(fif)]
    assert names == ["task_click_tsss.fif", "task_click_tsss.TXT"]


def test_the_log_of_a_processed_copy_is_kept_alone(tmp_path: Path) -> None:
    from bidsmgr.cli.convert import _maxfilter_logs
    from bidsmgr.converter.types import ConvertTask

    for name in ("task_click.fif", "task_click_tsss.fif", "task_click_tsss.txt"):
        (tmp_path / name).write_bytes(b"x")

    def task(source, **entities):
        return ConvertTask(row_id=source, series_uid="", source_files=(tmp_path / source,),
                           dataset="ds", bids_root=tmp_path, subject="001", datatype="meg",
                           suffix="meg", modality="meg", basename=source,
                           entities={"task": "click", **entities})

    logs = _maxfilter_logs([task("task_click.fif"),
                            task("task_click_tsss.fif", processing="tsss")])
    assert [t.source_files[0].name for t in logs] == ["task_click_tsss.txt"]


# ---------------------------------------------------------------------------
# The flags
# ---------------------------------------------------------------------------


def test_print_and_read_the_meg_settings(tmp_path: Path, capsys) -> None:
    from bidsmgr.cli.scan import load_meg_config, main

    assert main(["--print-meg-config", str(tmp_path), str(tmp_path / "x.tsv")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dewar"]["upright_min_deg"] == 31
    path = tmp_path / "meg.json"
    path.write_text(json.dumps({"empty_room": {"place": "shared"}}))
    assert load_meg_config(path).empty_room.place == "shared"
    assert load_meg_config(None).empty_room.place == "subject"


def test_an_unreadable_meg_settings_file_is_refused(tmp_path: Path) -> None:
    from bidsmgr.cli.convert import main

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(SystemExit):
        main([str(tmp_path / "x.tsv"), str(tmp_path / "out"), "--meg-config", str(bad)])


# ---------------------------------------------------------------------------
# Opening a recording, and what is not one
# ---------------------------------------------------------------------------

_MAXSHIELD = Path.home() / "mne_data" / "MNE-testing-data" / "SSS" / "test_move_anon_raw.fif"


@pytest.mark.skipif(not _MAXSHIELD.is_file(), reason="MNE testing data not downloaded")
def test_a_maxshield_recording_opens() -> None:
    """MNE refuses a MEGIN file recorded with active shielding unless asked;
    the scan listed one as an unreadable format (2026-11-30)."""
    mne = pytest.importorskip("mne")
    from bidsmgr.util.recordings import open_recording

    with pytest.raises(Exception):
        mne.io.read_raw(str(_MAXSHIELD), preload=False, verbose="ERROR")
    raw = open_recording(_MAXSHIELD)
    assert raw.info["sfreq"] > 0


def test_maxfilters_cross_talk_file_is_not_a_recording(tmp_path: Path) -> None:
    from bidsmgr.inventory.eeg_meg import candidate_paths

    for name in ("rest_raw.fif", "ct_sparse.fif", "ct_sparse_mgh.fif", "sss_cal.dat"):
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in candidate_paths(tmp_path)] == ["rest_raw.fif"]
