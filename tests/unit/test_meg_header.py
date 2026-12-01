"""What a MEG recording says about its acquisition (``recording_meta/meg_header``).

The decisions are checked on header values shaped like the real Oldenburg
TRIUX recordings and MNE's MaxFilter test files (both read 2026-11-30); the
coil test on synthetic recordings with and without coil signals.
"""

from __future__ import annotations

import numpy as np
import pytest

from bidsmgr.recording_meta.meg_config import MegConfig
from bidsmgr.recording_meta.meg_header import (
    MaxFilterStep,
    MegHeader,
    _gantry_definitions,
    _maxfilter_steps,
    coil_peak_ratios,
    dewar_position,
    is_empty_room,
    parse_maxfilter_log,
    sidecar_fields,
)

NEW_SOFTWARE = "ACQgantryPosition 68\nDEFgantryPosLimits Supine(0):Liquefaction(25):Reclined(60):Upright(68)\n"
OLD_SOFTWARE = ("DEFgantryPosLimits Supine(0):Upright(60):Upright(68)\n"
                "DEFgantryPosRanges Supine(0,10):Liquefaction(10,30):Upright(31,90)\n")


def _triux(**kw) -> MegHeader:
    ranges, limits = _gantry_definitions(kw.pop("acq_pars", NEW_SOFTWARE))
    base = dict(system="TRIUX", model="NM23900N", serial="3127", format="fif",
                gantry_angle=68.0, gantry_source="FIF gantry_angle", gantry_ranges=ranges,
                gantry_limits=limits, highpass_hz=0.1, lowpass_hz=330.0,
                coil_freqs=(261.3, 278.0, 294.7, 311.4, 328.1), coils_running=False,
                has_device_to_head=True)
    base.update(kw)
    return MegHeader(**base)


# ---------------------------------------------------------------------------
# The gantry
# ---------------------------------------------------------------------------


def test_both_conventions_of_the_acquisition_software_are_read() -> None:
    ranges, limits = _gantry_definitions(OLD_SOFTWARE)
    assert ranges == (("Supine", 0, 10), ("Liquefaction", 10, 30), ("Upright", 31, 90))
    assert ("Upright", 68.0) in limits
    ranges, limits = _gantry_definitions(NEW_SOFTWARE)
    assert ranges == () and limits[-2:] == (("Reclined", 60.0), ("Upright", 68.0))


@pytest.mark.parametrize("angle, software, word", [
    (68.0, NEW_SOFTWARE, "upright"),
    (60.0, NEW_SOFTWARE, "upright"),      # Reclined, the lower seated position: decided upright
    (0.0, NEW_SOFTWARE, "supine"),
    (68.0, OLD_SOFTWARE, "upright"),
    (5.0, OLD_SOFTWARE, "supine"),
])
def test_the_recordings_own_positions_decide(angle, software, word) -> None:
    decision = dewar_position(_triux(gantry_angle=angle, acq_pars=software))
    assert decision.value == word
    assert decision.recorded["GantryAngle"] == {"Value": angle, "Units": "degree",
                                                "Reference": "from horizontal",
                                                "Source": "FIF gantry_angle"}
    assert f"{angle:g} degrees" in decision.why


def test_liquefaction_is_asked() -> None:
    decision = dewar_position(_triux(gantry_angle=25.0))
    assert decision.value is None and "Liquefaction" in decision.why


def test_without_definitions_the_settings_decide() -> None:
    header = _triux(gantry_angle=45.0, acq_pars="")
    assert dewar_position(header).value == "upright"
    strict = MegConfig.model_validate({"dewar": {"upright_min_deg": 50}})
    assert dewar_position(header, strict).value is None, "between the limits: asked"
    assert dewar_position(_triux(gantry_angle=8.0, acq_pars="")).value == "supine"
    ignoring = MegConfig.model_validate({"dewar": {"use_file_ranges": False}})
    assert "at least 31" in dewar_position(_triux(gantry_angle=60.0), ignoring).why


def test_without_an_angle_nothing_is_invented() -> None:
    ctf = MegHeader(format="ctf")
    assert dewar_position(ctf).value is None
    kit = dewar_position(MegHeader(format="kit"))
    assert kit.value is None and "supine is likely" in kit.why, "suggested, never written"
    assert dewar_position(MegHeader(coil_types=frozenset({8101}))).value == "n/a", "OPM"


# ---------------------------------------------------------------------------
# MaxFilter
# ---------------------------------------------------------------------------


def _history(sss_job, st_job=None, **extra) -> list:
    sss = {"job": sss_job, "in_order": 8, "out_order": 3,
           "origin": np.array([-0.0013, -0.0038, 0.049])}
    max_info = {"sss_info": sss, "max_st": {"job": st_job, "subspcorr": 0.98, "buflen": 10.0}
                if st_job else {}, **extra}
    return [{"creator": "maxfilter 2.2.29", "max_info": max_info},
            {"creator": None, "max_info": {}}]       # a step that is not MaxFilter


@pytest.mark.parametrize("sss_job, st_job, label", [
    (2, None, "sss"), (2, 10, "tsss"), (5, None, "sssmc"), (5, 10, "tsssmc"),
    (3, None, "ssstrans"), (3, 10, "tssstrans"),
])
def test_the_processing_label_follows_what_maxfilter_did(sss_job, st_job, label) -> None:
    steps = _maxfilter_steps(_history(sss_job, st_job))
    assert len(steps) == 1, "only MaxFilter's own steps"
    assert steps[0].label == label


def test_the_maxfilter_parameters_are_kept() -> None:
    step = _maxfilter_steps(_history(2, 10, sss_cal={"cal_chans": 1}, sss_ctc={"x": 1}))[0]
    assert step.tsss and step.buffer_s == 10.0 and step.correlation_limit == 0.98
    assert step.origin_mm == (-1.3, -3.8, 49.0)
    assert step.fine_calibration and step.cross_talk
    fields = sidecar_fields(_triux(maxfilter=(step,)))
    maxfilter = fields["SoftwareFilters"]["MaxFilter"]
    assert maxfilter["Description"] == "temporal signal space separation"
    assert maxfilter["BufferSeconds"] == 10.0 and maxfilter["CorrelationLimit"] == 0.98
    assert maxfilter["Software"] == "maxfilter 2.2.29"


LOG = """No processing records found.
#o head -1.3 -3.8 49.0 mm
Applying the fine-calibration in /neuro/databases/sss/sss_cal.dat.
Using the cross-talk matrix in /neuro/databases/ctc/ct_sparse.fif.
HPIFIT: 5 coils digitized in order 1 5 2 3 4
HPIFIT: 3 coils accepted: 1 3 4
Autobad scan found 4 bad channels.
Static bad channels (4): 113 121 143 1431
"""


def test_the_maxfilter_log_is_read() -> None:
    log = parse_maxfilter_log(LOG)
    assert log.bad_channels == ("MEG0113", "MEG0121", "MEG0143", "MEG1431")
    assert log.coils_digitised == 5 and log.coils_accepted == (1, 3, 4)
    assert log.calibration_file == "/neuro/databases/sss/sss_cal.dat"
    assert log.cross_talk_file == "/neuro/databases/ctc/ct_sparse.fif"
    assert parse_maxfilter_log("") .bad_channels == ()


# ---------------------------------------------------------------------------
# Fields, empty room
# ---------------------------------------------------------------------------


def test_the_sidecar_fields_of_a_triux_recording() -> None:
    fields = sidecar_fields(_triux(helium_percent=67.14, coil_goodness=(0.999, 0.99),
                                   coils_accepted=(1, 3, 4)))
    assert fields["DewarPosition"] == "upright"
    assert fields["Manufacturer"] == "MEGIN"
    assert fields["ManufacturersModelName"] == "TRIUX NM23900N"
    assert fields["DeviceSerialNumber"] == "3127"
    assert fields["HardwareFilters"] == {"HighpassFilter": {"CutoffFrequency": 0.1},
                                         "LowpassFilter": {"CutoffFrequency": 330.0}}
    assert fields["HeadCoilFrequency"] == [261.3, 278.0, 294.7, 311.4, 328.1]
    assert fields["ContinuousHeadLocalization"] is False
    recorded = fields["RecordedValues"]
    assert recorded["GantryAngle"]["Value"] == 68.0
    assert recorded["HeliumLevel"] == {"Value": 67.14, "Units": "%",
                                       "Source": "FIF helium_info he_level_raw"}
    assert recorded["HeadCoilsAccepted"]["Value"] == [1, 3, 4]


def test_what_is_not_known_is_not_written() -> None:
    fields = sidecar_fields(MegHeader(format="fif"))
    assert fields == {}, "an older Vectorview keeps mne-bids' Manufacturer; no coils, no field"


@pytest.mark.parametrize("name, header, empty", [
    ("task_empty.fif", _triux(), True),
    ("sub01_erm_raw.fif", _triux(), True),
    ("task_click.fif", _triux(has_device_to_head=False, coil_freqs=()), True),
    ("task_click.fif", _triux(), False),
    ("task_click.fif", _triux(has_device_to_head=False), False),   # coils measured: a person
])
def test_an_empty_room_recording_is_known(name, header, empty) -> None:
    assert is_empty_room(header, name) is empty


# ---------------------------------------------------------------------------
# Whether the coils ran
# ---------------------------------------------------------------------------


def _raw_with_coils(freqs, *, on: bool, seconds=12.0, sfreq=1000.0):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(0)
    n = int(seconds * sfreq)
    t = np.arange(n) / sfreq
    data = rng.normal(0, 1e-12, (6, n))
    if on:
        for k, f in enumerate(freqs):
            data += (5e-11 / (k + 1)) * np.sin(2 * np.pi * f * t)
    info = mne.create_info([f"MEG{i:04d}" for i in range(6)], sfreq, "mag")
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_coils_switched_on_stand_out_and_switched_off_do_not() -> None:
    freqs = (83.0, 143.0, 203.0)
    on = coil_peak_ratios(_raw_with_coils(freqs, on=True), freqs)
    off = coil_peak_ratios(_raw_with_coils(freqs, on=False), freqs)
    assert len(on) == 3 and all(min(w) > 1e4 for w in on)
    assert all(max(w) < 20 for w in off)


def test_the_windows_follow_the_settings() -> None:
    freqs = (83.0,)
    config = MegConfig.model_validate({"head_coils": {"windows": 1, "window_s": 1.0}})
    assert len(coil_peak_ratios(_raw_with_coils(freqs, on=True), freqs, config)) == 1
    short = _raw_with_coils(freqs, on=True, seconds=0.5)
    assert coil_peak_ratios(short, freqs) == (), "shorter than one window: not measured"


def test_settings_are_clamped_not_refused() -> None:
    config = MegConfig.model_validate({"dewar": {"supine_max_deg": 500},
                                       "head_coils": {"peak_ratio": -3},
                                       "empty_room": {"place": "elsewhere"}})
    assert config.dewar.supine_max_deg == 45 and config.head_coils.peak_ratio == 5
    assert config.empty_room.place == "subject"


def test_a_step_without_extras_is_plain_sss() -> None:
    assert MaxFilterStep().label == "sss"
