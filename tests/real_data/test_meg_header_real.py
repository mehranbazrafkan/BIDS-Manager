"""The MEG header reader on the Oldenburg TRIUX recordings.

Gated on ``BIDS_MANAGER_REAL_MEG_DATA``; the data is
``$BIDSMGR_TEST_DATA/MEG/sub_us04rt22/261125`` (a click task, its MaxFilter
tSSS copy with the log, an empty room; 2025 acquisition software) and
``MEG/MEG_Elekta_sample_data/sub_us04rt22/220215`` (2022 software, head coils
running). What each file holds was checked with MNE 1.12.1 (2026-11-30).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.fixtures.data_root import dataset, have, why_missing

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(not os.environ.get("BIDS_MANAGER_REAL_MEG_DATA"),
                       reason="BIDS_MANAGER_REAL_MEG_DATA not set"),
    pytest.mark.skipif(not have("MEG", "sub_us04rt22"), reason=why_missing("MEG", "sub_us04rt22")),
]

NEW = (dataset("MEG", "sub_us04rt22") or Path("missing")) / "261125"
OLD = (dataset("MEG", "MEG_Elekta_sample_data") or Path("missing")) / "sub_us04rt22" / "220215"


def test_the_click_recording() -> None:
    from bidsmgr.recording_meta.meg_header import dewar_position, read_meg_header, sidecar_fields

    header = read_meg_header(NEW / "task_click.fif")
    assert (header.system, header.model, header.serial) == ("TRIUX", "NM23900N", "3127")
    assert header.gantry_angle == 68.0 and dewar_position(header).value == "upright"
    assert header.coils_running is False, "the coils were off: no peak at any coil frequency"
    assert header.coils_accepted == (1, 3, 4)
    assert (header.n_landmarks, header.n_hpi_points, header.n_head_points) == (3, 5, 220)
    assert header.processing_label == ""
    assert {"first_name", "last_name", "birthday"} <= set(header.identifiers)
    fields = sidecar_fields(header)
    assert fields["Manufacturer"] == "MEGIN"
    assert fields["HeadCoilFrequency"] == [261.3, 278.0, 294.7, 311.4, 328.1]


def test_the_tsss_copy_and_its_log() -> None:
    from bidsmgr.recording_meta.meg_header import parse_maxfilter_log, read_meg_header

    header = read_meg_header(NEW / "task_click_tsss.fif")
    assert header.processing_label == "tsss"
    assert header.coils_running is None, "MaxFilter subtracted the coils: not judged"
    step = header.maxfilter[-1]
    assert step.version.startswith("maxfilter") and step.correlation_limit == 0.98
    log = parse_maxfilter_log((NEW / "task_click_tsss.txt").read_text(errors="replace"))
    assert log.bad_channels == ("MEG0113", "MEG0121", "MEG0143", "MEG1431")


def test_the_empty_room() -> None:
    from bidsmgr.recording_meta.meg_header import is_empty_room, read_meg_header

    header = read_meg_header(NEW / "task_empty.fif")
    assert not header.has_device_to_head and not header.coil_freqs
    assert is_empty_room(header) and is_empty_room(header, "task_empty.fif")


@pytest.mark.skipif(not have("MEG", "MEG_Elekta_sample_data"),
                    reason=why_missing("MEG", "MEG_Elekta_sample_data"))
def test_older_software_with_the_coils_running() -> None:
    from bidsmgr.recording_meta.meg_header import dewar_position, read_meg_header

    header = read_meg_header(OLD / "task_driving_run_01_00.fif")
    assert header.coils_running is True
    assert min(header.coil_peak_ratios) > 1000
    decision = dewar_position(header)
    assert decision.value == "upright" and "range 31-90" in decision.why


def test_the_triux_geometry_and_head_position() -> None:
    """Phase 3: sensors, helmet and head of the click recording, measured
    2026-12-01 (head 18.5-56.3 mm from the magnetometers, mean 35.9 mm, the
    top of the head 26.9 mm below the top of the helmet)."""
    from bidsmgr.util.recordings import open_recording
    from bidsmgr.viz.data.sensors import head_distances, layout_2d, sensor_geometry

    info = open_recording(NEW / "task_click.fif").info
    geometry = sensor_geometry(info)
    assert geometry.frame == "head"
    assert (len(geometry.of_kind("mag")), len(geometry.of_kind("grad"))) == (102, 204)
    assert len(geometry.head_points) == 220 and len(geometry.head_coils) == 5
    assert layout_2d(info, "mag", geometry).source == "MNE layout Vectorview-mag"
    distances = head_distances(geometry)
    assert round(distances.closest_m * 1000, 1) == 18.5
    assert round(distances.mean_m * 1000, 1) == 35.9
    assert round(distances.below_helmet_top_m * 1000, 1) == 26.9
