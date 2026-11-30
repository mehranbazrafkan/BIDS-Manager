"""What a MEG recording says about its own acquisition.

mne-bids writes the MEG sidecar from the recording, but leaves out what it
does not interpret: the dewar position (MEGIN records the gantry angle), the
hardware filters, the system's model and serial number, the head-coil
frequencies, whether the coils ran during the recording, and what MaxFilter
did to a processed copy. All of it is in the file. This module reads it once
into a pure-data :class:`MegHeader` and decides, by stated rules, what each
BIDS field is; the conversion writes those fields (``fixups/meg_sidecar``),
the scan names a MaxFilter output ``proc-<label>`` and an empty-room
recording ``task-noise``, and Properties shows the facts.

Every decision says how it was made (``Decision.why``) and keeps the value it
was made from (``RecordedValues``, plan section 9.1): BIDS's vocabulary is
coarser than what the device recorded, and nothing recorded is lost.

Qt-free. MNE is imported lazily. Measured on the Oldenburg TRIUX recordings
and MNE's testing data (2026-11-30): the coil peaks stand 10^5 to 10^6 above
their surroundings with the coils on, 1 to 2 with them off.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .meg_config import DEFAULT, MegConfig

#: FIFF codes MaxFilter writes into its processing history.
_SSS_JOB_TRANS = 3          # FIFFV_SSS_JOB_VIRT: head position transformed (-trans)
_SSS_JOB_MOVEC = (5, 6)     # FIFFV_SSS_JOB_MOVEC_FIT / _QUA: movement compensation
_ST_JOB = 10                # FIFFV_SSS_JOB_ST: temporal extension (tSSS)
#: Digitisation kinds (FIFFV_POINT_*).
_DIG_LANDMARK, _DIG_HPI, _DIG_EXTRA = 1, 2, 4
#: The participant's identity in ``subject_info`` (sex and handedness are
#: demographics, kept for participants.tsv).
_IDENTIFYING = ("first_name", "middle_name", "last_name", "birthday", "his_id", "id")
#: How Properties names each of them.
_IDENTIFIER_WORDS = {"first_name": "first name", "middle_name": "middle name",
                     "last_name": "last name", "birthday": "birthday",
                     "his_id": "hospital ID", "id": "ID"}
#: Coil types of optically pumped magnetometers: no dewar at all.
_OPM_COIL_TYPES = frozenset({8001, 8002, 8101, 8201})
#: A file name that says "no participant in the room".
_EMPTY_ROOM_NAME = re.compile(r"(^|[^a-z])(empty|emptyroom|noise|erm)([^a-z]|$)", re.I)


@dataclass(frozen=True)
class MaxFilterStep:
    """One MaxFilter run recorded in the file's processing history."""

    version: str = ""
    tsss: bool = False
    movement_compensation: bool = False
    head_transform: bool = False
    buffer_s: Optional[float] = None
    correlation_limit: Optional[float] = None
    origin_mm: tuple[float, ...] = ()
    inside_order: Optional[int] = None
    outside_order: Optional[int] = None
    fine_calibration: bool = False
    cross_talk: bool = False

    @property
    def label(self) -> str:
        """The ``proc`` label: ``sss`` or ``tsss``, then ``trans`` and ``mc``
        for what else was done, in that order (``tsssmc``). The schema names
        the parts and gives no rule for combining them; one alphanumeric
        label is what an entity allows."""
        return ("tsss" if self.tsss else "sss") + ("trans" if self.head_transform else "") \
            + ("mc" if self.movement_compensation else "")


@dataclass(frozen=True)
class MegHeader:
    """The acquisition facts of one MEG recording (empty when absent)."""

    system: str = ""                    # device_info type (TRIUX)
    model: str = ""                     # device_info model (NM23900N)
    serial: str = ""
    site: str = ""
    format: str = ""                    # fif, ctf, kit, bti, ...
    coil_types: frozenset = frozenset()
    gantry_angle: Optional[float] = None
    gantry_source: str = ""             # where the angle was read
    gantry_ranges: tuple[tuple[str, float, float], ...] = ()   # DEFgantryPosRanges
    gantry_limits: tuple[tuple[str, float], ...] = ()          # DEFgantryPosLimits
    helium_percent: Optional[float] = None
    highpass_hz: Optional[float] = None
    lowpass_hz: Optional[float] = None
    line_freq_hz: Optional[float] = None
    sfreq: Optional[float] = None
    coil_freqs: tuple[float, ...] = ()
    coil_goodness: tuple[float, ...] = ()
    coils_accepted: tuple[int, ...] = ()
    #: Whether the coils ran during the recording: measured, or ``None``
    #: when not measured (no coils, or not asked).
    coils_running: Optional[bool] = None
    coil_peak_ratios: tuple[float, ...] = ()
    n_landmarks: int = 0
    n_hpi_points: int = 0
    n_head_points: int = 0
    has_device_to_head: bool = False
    maxfilter: tuple[MaxFilterStep, ...] = ()
    identifiers: tuple[str, ...] = ()   # subject_info keys that identify the person

    @property
    def manufacturer(self) -> str:
        """``MEGIN`` for a TRIUX (D9; mne-bids writes ``Elekta``), else ""
        (what mne-bids writes stays: an older Vectorview is Elekta's)."""
        return "MEGIN" if self.system.upper().startswith("TRIUX") else ""

    @property
    def is_opm(self) -> bool:
        return bool(self.coil_types & _OPM_COIL_TYPES)

    @property
    def processing_label(self) -> str:
        """``proc`` for a MaxFilter output ("" for a raw recording): the last
        MaxFilter step, the one whose output this file is."""
        return self.maxfilter[-1].label if self.maxfilter else ""


@dataclass(frozen=True)
class Decision:
    """A field's value and how it was decided. ``value`` is ``None`` when
    the recording cannot decide (the user is asked)."""

    value: Optional[str]
    why: str
    recorded: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_meg_header(path: Path, *, measure_coils: bool = True,
                    config: MegConfig = DEFAULT, raw: Any = None) -> MegHeader:
    """Read ``path`` (any format MNE opens) into a :class:`MegHeader`.

    ``measure_coils`` reads a few seconds of data to say whether the head
    coils ran (``coils_running``); without it only the header is read.
    ``raw``, when given, is an already open recording of ``path``.
    """
    if raw is None:
        from ..util.recordings import open_recording

        raw = open_recording(path)
    info = raw.info
    device = info.get("device_info") or {}
    angle, source = _gantry_angle(info)
    ranges, limits = _gantry_definitions(info.get("acq_pars") or "")
    freqs = _coil_freqs(info)
    steps = _maxfilter_steps(info.get("proc_history") or ())
    running, ratios = None, ()
    if steps:
        # MaxFilter subtracts the coil signals, so a processed copy cannot
        # show whether they ran; movement compensation says they did.
        running = True if any(s.movement_compensation for s in steps) else None
    elif measure_coils and freqs:
        windows = coil_peak_ratios(raw, freqs, config)
        if windows:
            # Continuous localisation needs three coils; one broken coil does
            # not stop it.
            need = min(3, len(freqs))
            limit = config.head_coils.peak_ratio
            running = all(sum(r >= limit for r in window) >= need for window in windows)
            ratios = tuple(min(w[i] for w in windows) for i in range(len(freqs)))
    hpi = (info.get("hpi_results") or [{}])[0] if info.get("hpi_results") else {}
    kinds = [int(d.get("kind", 0)) for d in (info.get("dig") or [])]
    helium = (info.get("helium_info") or {}).get("he_level_raw")
    return MegHeader(
        system=str(device.get("type") or ""),
        model=str(device.get("model") or ""),
        serial=str(device.get("serial") or ""),
        site=str(device.get("site") or ""),
        format=_format_of(Path(path)),
        coil_types=frozenset(int(ch.get("coil_type", 0)) for ch in info["chs"]),
        gantry_angle=angle,
        gantry_source=source,
        gantry_ranges=ranges,
        gantry_limits=limits,
        helium_percent=float(helium) if helium is not None else None,
        highpass_hz=_positive(info.get("highpass")),
        lowpass_hz=_positive(info.get("lowpass")),
        line_freq_hz=_positive(info.get("line_freq")),
        sfreq=_positive(info.get("sfreq")),
        coil_freqs=freqs,
        coil_goodness=tuple(round(float(g), 4) for g in _items(hpi.get("goodness"))),
        coils_accepted=tuple(int(u) for u in _items(hpi.get("used"))),
        coils_running=running,
        coil_peak_ratios=tuple(round(float(r), 1) for r in ratios),
        n_landmarks=kinds.count(_DIG_LANDMARK),
        n_hpi_points=kinds.count(_DIG_HPI),
        n_head_points=kinds.count(_DIG_EXTRA),
        has_device_to_head=info.get("dev_head_t") is not None,
        maxfilter=steps,
        identifiers=tuple(k for k in _IDENTIFYING
                          if (info.get("subject_info") or {}).get(k) not in (None, "", 0)),
    )


def coil_peak_ratios(raw: Any, freqs: tuple[float, ...],
                     config: MegConfig = DEFAULT) -> tuple[tuple[float, ...], ...]:
    """For each window (start, middle, end), the power at each coil frequency
    against the median of its surroundings (2 to 8 Hz away), averaged over the
    magnetometers (over every MEG sensor when there are none)."""
    import mne
    import numpy as np

    types = set(raw.get_channel_types())
    picks = mne.pick_types(raw.info, meg="mag" if "mag" in types else True)
    sfreq = float(raw.info["sfreq"])
    if not len(picks) or not sfreq:
        return ()
    n = int(config.head_coils.window_s * sfreq)
    total = int(raw.n_times)
    if n < 16 or total < n:
        return ()
    shares = (0.05, 0.5, 0.95, 0.25, 0.75)[:config.head_coils.windows]
    freq_axis = np.fft.rfftfreq(n, 1.0 / sfreq)
    taper = np.hanning(n)
    out = []
    for share in shares:
        start = max(0, min(int(total * share), total - n))
        data = raw.get_data(picks=picks, start=start, stop=start + n)
        data = data - data.mean(axis=1, keepdims=True)
        power = (np.abs(np.fft.rfft(data * taper, axis=1)) ** 2).mean(axis=0)
        ratios = []
        for f in freqs:
            near = np.abs(freq_axis - f)
            peak = power[near <= 0.6]
            ring = power[(near > 2) & (near <= 8)]
            ratios.append(float(peak.max() / max(np.median(ring), 1e-300))
                          if peak.size and ring.size else 0.0)
        out.append(tuple(ratios))
    return tuple(out)


def _items(value) -> list:
    """A header value that may be a numpy array, a list or missing, as a list
    (an array cannot be tested with ``or``)."""
    return [] if value is None else list(value)


def _positive(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _format_of(path: Path) -> str:
    name = path.name.lower()
    if name.endswith((".fif", ".fif.gz")):
        return "fif"
    if name.endswith(".ds"):
        return "ctf"
    if name.endswith((".con", ".sqd", ".mrk")):
        return "kit"
    if name.endswith(".bin") and "artemis" in name:
        return "artemis123"
    if path.is_dir() or name.startswith(("c,rf", "e,rf")):
        return "bti"
    return ""


def _gantry_angle(info) -> tuple[Optional[float], str]:
    """The gantry angle from wherever this MNE version and this acquisition
    software put it, as a float, and where it was found."""
    for value, source in ((info.get("gantry_angle"), "FIF gantry_angle"),
                          ((info.get("helium_info") or {}).get("gantry_angle"),
                           "FIF helium_info gantry_angle")):
        if value is not None:
            try:
                return float(value), source
            except (TypeError, ValueError):
                pass
    match = re.search(r"ACQgantryPosition\s+(-?\d+(?:\.\d+)?)", info.get("acq_pars") or "")
    if match:
        return float(match.group(1)), "FIF acq_pars ACQgantryPosition"
    return None, ""


def _gantry_definitions(acq_pars: str):
    """The named positions the acquisition software defined, if any."""
    ranges: list = []
    limits: list = []
    match = re.search(r"DEFgantryPosRanges\s+(\S+)", acq_pars)
    if match:
        for name, lo, hi in re.findall(r"([A-Za-z]+)\((-?[\d.]+),(-?[\d.]+)\)", match.group(1)):
            ranges.append((name, float(lo), float(hi)))
    match = re.search(r"DEFgantryPosLimits\s+(\S+)", acq_pars)
    if match:
        for name, angle in re.findall(r"([A-Za-z]+)\((-?[\d.]+)\)", match.group(1)):
            limits.append((name, float(angle)))
    return tuple(ranges), tuple(limits)


def _coil_freqs(info) -> tuple[float, ...]:
    """The head coils' frequencies, in Hz, in the recording's coil order."""
    import numpy as np

    measures = info.get("hpi_meas") or []
    out = []
    for coil in (measures[0].get("hpi_coils") or []) if measures else []:
        try:
            out.append(round(float(np.atleast_1d(coil.get("coil_freq"))[0]), 2))
        except (TypeError, ValueError, IndexError):
            continue
    return tuple(out)


def _maxfilter_steps(history) -> tuple[MaxFilterStep, ...]:
    steps = []
    for entry in history:
        max_info = entry.get("max_info") or {}
        sss = max_info.get("sss_info") or {}
        if not sss:
            continue    # not a MaxFilter step (an anonymisation, a recorded note)
        st = max_info.get("max_st") or {}
        job = sss.get("job")
        origin = sss.get("origin")
        steps.append(MaxFilterStep(
            version=str(entry.get("creator") or ""),
            tsss=st.get("job") == _ST_JOB,
            movement_compensation=job in _SSS_JOB_MOVEC,
            head_transform=job == _SSS_JOB_TRANS,
            buffer_s=_positive(st.get("buflen")),
            correlation_limit=round(float(st["subspcorr"]), 4)
            if st.get("subspcorr") is not None else None,
            origin_mm=tuple(round(float(v) * 1000, 1) for v in origin)
            if origin is not None else (),
            inside_order=int(sss["in_order"]) if sss.get("in_order") is not None else None,
            outside_order=int(sss["out_order"]) if sss.get("out_order") is not None else None,
            fine_calibration=bool(max_info.get("sss_cal")),
            cross_talk=bool(max_info.get("sss_ctc")),
        ))
    return tuple(steps)


# ---------------------------------------------------------------------------
# Deciding
# ---------------------------------------------------------------------------


def dewar_position(header: MegHeader, config: MegConfig = DEFAULT) -> Decision:
    """``DewarPosition`` from the recording, by the rules of plan section
    4.1, with how it was decided. ``value`` is ``None`` when it must be asked;
    ``"n/a"`` for a system without a dewar."""
    if header.is_opm:
        return Decision("n/a", "optically pumped magnetometers have no dewar")
    angle = header.gantry_angle
    if angle is None:
        if header.format in ("kit", "artemis123"):
            return Decision(None, "not recorded; these systems have a horizontal dewar, so "
                                  "supine is likely: state it to write it")
        return Decision(None, "not recorded in the file: state it")
    recorded = {"GantryAngle": {"Value": angle, "Units": "degree",
                                "Reference": "from horizontal", "Source": header.gantry_source}}
    defined = _defined_position(header) if config.dewar.use_file_ranges else None
    if defined is not None:
        name, how = defined
        word = _WORDS.get(name.lower())
        if word:
            return Decision(word, f"recorded {angle:g} degrees, {how}", recorded)
        return Decision(None, f"recorded {angle:g} degrees, {how}: not a seated or lying "
                              "position, so state it", recorded)
    lo, hi = config.dewar.supine_max_deg, config.dewar.upright_min_deg
    if angle <= lo:
        return Decision("supine", f"recorded {angle:g} degrees, at most {lo} (supine)", recorded)
    if angle >= hi:
        return Decision("upright", f"recorded {angle:g} degrees, at least {hi} (upright)",
                        recorded)
    return Decision(None, f"recorded {angle:g} degrees, between {lo} and {hi} (the "
                          "liquefaction position): state it", recorded)


#: MEGIN's position names and the BIDS word for each. Reclined (60 degrees,
#: the lower seated position) is upright: decided with the lab, 2026-11-30.
_WORDS = {"supine": "supine", "upright": "upright", "reclined": "upright"}


def _defined_position(header: MegHeader) -> Optional[tuple[str, str]]:
    angle = header.gantry_angle
    for name, lo, hi in header.gantry_ranges:
        if lo <= angle <= hi:
            return name, f"within the recording's {name} range {lo:g}-{hi:g}"
    for name, limit in header.gantry_limits:
        if abs(angle - limit) <= 1.0:
            return name, f"the recording's {name} position ({limit:g})"
    return None


def is_empty_room(header: MegHeader, name: str = "") -> bool:
    """No participant in the room: said by the file name, or no head
    position and no head coils in the recording."""
    if name and _EMPTY_ROOM_NAME.search(Path(name).stem.replace("_", " ")):
        return True
    return not header.has_device_to_head and not header.coil_freqs and not header.is_opm


#: The key that keeps the recorded value behind each decided field (plan
#: section 9.1): ours, not the standard's, so the schema does not declare it.
RECORDED_VALUES = "RecordedValues"
#: Every field :func:`sidecar_fields` can decide (what the conversion
#: completes and the preview predicts from the scan's stored facts).
SIDECAR_FIELDS = frozenset({
    "DewarPosition", "Manufacturer", "ManufacturersModelName", "DeviceSerialNumber",
    "HardwareFilters", "HeadCoilFrequency", "ContinuousHeadLocalization", "SoftwareFilters",
    "RecordedValues"})


def sidecar_fields(header: MegHeader, config: MegConfig = DEFAULT) -> dict:
    """The MEG sidecar fields the recording decides, by BIDS name. A field
    the recording cannot decide is absent (the conversion leaves what is
    there)."""
    out: dict = {}
    dewar = dewar_position(header, config)
    if dewar.value is not None:
        out["DewarPosition"] = dewar.value
    if header.manufacturer:
        out["Manufacturer"] = header.manufacturer
    model = " ".join(x for x in (header.system, header.model) if x)
    if model:
        out["ManufacturersModelName"] = model
    if header.serial:
        out["DeviceSerialNumber"] = header.serial
    filters = {}
    if header.highpass_hz:
        filters["HighpassFilter"] = {"CutoffFrequency": round(header.highpass_hz, 4)}
    if header.lowpass_hz:
        filters["LowpassFilter"] = {"CutoffFrequency": round(header.lowpass_hz, 4)}
    if filters:
        out["HardwareFilters"] = filters
    if header.coil_freqs:
        out["HeadCoilFrequency"] = list(header.coil_freqs)
    if header.coils_running is not None:
        out["ContinuousHeadLocalization"] = bool(header.coils_running)
    if header.maxfilter:
        out["SoftwareFilters"] = {"MaxFilter": _maxfilter_description(header.maxfilter[-1])}
    recorded = dict(dewar.recorded)
    if header.helium_percent is not None:
        recorded["HeliumLevel"] = {"Value": round(header.helium_percent, 2), "Units": "%",
                                   "Source": "FIF helium_info he_level_raw"}
    if header.coil_goodness:
        recorded["HeadCoilFitGoodness"] = {"Value": list(header.coil_goodness),
                                           "Source": "FIF hpi_results goodness"}
    if header.coils_accepted:
        recorded["HeadCoilsAccepted"] = {"Value": list(header.coils_accepted),
                                         "Source": "FIF hpi_results used"}
    if recorded:
        out["RecordedValues"] = recorded
    return out


def _maxfilter_description(step: MaxFilterStep) -> dict:
    out: dict = {"Description": ("temporal " if step.tsss else "")
                 + "signal space separation"
                 + (", head position transformed" if step.head_transform else "")
                 + (", movement compensated" if step.movement_compensation else "")}
    if step.version:
        out["Software"] = step.version
    if step.inside_order is not None:
        out["InternalExpansionOrder"] = step.inside_order
    if step.outside_order is not None:
        out["ExternalExpansionOrder"] = step.outside_order
    if step.origin_mm:
        out["OriginMillimetres"] = list(step.origin_mm)
    if step.tsss:
        if step.buffer_s:
            out["BufferSeconds"] = step.buffer_s
        if step.correlation_limit is not None:
            out["CorrelationLimit"] = step.correlation_limit
    out["FineCalibration"] = step.fine_calibration
    out["CrossTalkCompensation"] = step.cross_talk
    return out


@dataclass(frozen=True)
class Fact:
    """One line of what a recording says, as Properties shows it: a key, the
    value, how it was decided (the tooltip), and whether it needs the user."""

    key: str
    value: str
    why: str = ""
    attention: bool = False


def describe(header: MegHeader, config: MegConfig = DEFAULT, *, name: str = "") -> list[Fact]:
    """What ``header`` says, in words, for the Properties panel."""
    facts: list[Fact] = []
    system = " ".join(x for x in (header.manufacturer, header.system, header.model) if x)
    if system or header.serial:
        facts.append(Fact("System", system + (f", serial {header.serial}" if header.serial else ""),
                          f"From the recording's device information"
                          f"{' (site ' + header.site + ')' if header.site else ''}."))
    dewar = dewar_position(header, config)
    facts.append(Fact("Dewar", dewar.value or "not decided", dewar.why[:1].upper() + dewar.why[1:]
                      + ("." if not dewar.why.endswith(".") else ""),
                      attention=dewar.value is None))
    if header.highpass_hz or header.lowpass_hz:
        facts.append(Fact("Filters", f"{header.highpass_hz or 0:g} to "
                                     f"{header.lowpass_hz or 0:g} Hz",
                          "The acquisition's hardware filters (HardwareFilters)."))
    if header.coil_freqs:
        state = {True: "ran during the recording", False: "off during the recording",
                 None: "not judged"}[header.coils_running]
        accepted = (f", {len(header.coils_accepted)} accepted "
                    f"({', '.join(str(c) for c in header.coils_accepted)})"
                    if header.coils_accepted else "")
        why = ("Judged from the power at each coil's frequency in the magnetometers "
               f"(at least {config.head_coils.peak_ratio} times its surroundings to count)."
               if header.coil_peak_ratios else
               "A MaxFilter output: MaxFilter removed the coil signals, so only movement "
               "compensation would show that they ran." if header.maxfilter else
               "Not measured.")
        facts.append(Fact("Head coils", f"{len(header.coil_freqs)} coils{accepted}; {state}",
                          why + " Frequencies: " + ", ".join(f"{f:g}" for f in header.coil_freqs)
                          + " Hz."))
    if header.n_landmarks or header.n_hpi_points or header.n_head_points:
        facts.append(Fact("Digitised", f"{header.n_landmarks} landmarks, {header.n_hpi_points} "
                                       f"coils, {header.n_head_points} head points",
                          "The head digitisation stored in the recording."))
    if header.maxfilter:
        step = header.maxfilter[-1]
        parts = ["tSSS" if step.tsss else "SSS"]
        if step.tsss and step.buffer_s:
            parts.append(f"buffer {step.buffer_s:g} s")
        if step.correlation_limit is not None:
            parts.append(f"correlation {step.correlation_limit:g}")
        if step.movement_compensation:
            parts.append("movement compensated")
        if step.head_transform:
            parts.append("head position transformed")
        facts.append(Fact("MaxFilter", ", ".join(parts),
                          f"{step.version or 'MaxFilter'}: named proc-{step.label}, its "
                          "parameters written into SoftwareFilters."))
    if is_empty_room(header, name):
        facts.append(Fact("Empty room", "no participant in the room",
                          "Named task-noise; the recordings of the same day point to it "
                          "(AssociatedEmptyRoom)."))
    if header.identifiers:
        facts.append(Fact("Identity", "the header names the participant",
                          "The recording's header holds "
                          + ", ".join(_IDENTIFIER_WORDS.get(k, k) for k in header.identifiers)
                          + ". Anonymise metadata (Editor, Tools) removes them from the "
                            "written files.", attention=True))
    return facts


# ---------------------------------------------------------------------------
# The MaxFilter log
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaxFilterLog:
    """What a MaxFilter text log says that the processed file does not."""

    bad_channels: tuple[str, ...] = ()
    coils_digitised: int = 0
    coils_accepted: tuple[int, ...] = ()
    calibration_file: str = ""
    cross_talk_file: str = ""


def parse_maxfilter_log(text: str) -> MaxFilterLog:
    """Read MaxFilter's console log (the ``.txt`` saved beside its output).
    Channel numbers become MEGIN names (``113`` -> ``MEG0113``)."""
    bads = re.search(r"Static bad channels \(\d+\):\s*([\d ]+)", text)
    digitised = re.search(r"HPIFIT:\s*(\d+)\s+coils digitized", text)
    accepted = re.search(r"HPIFIT:\s*\d+\s+coils accepted:\s*([\d ]+)", text)
    cal = re.search(r"fine-calibration in\s+(\S+?)\.?\s*$", text, re.M)
    ctc = re.search(r"cross-talk matrix in\s+(\S+?)\.?\s*$", text, re.M)
    return MaxFilterLog(
        bad_channels=tuple(f"MEG{int(n):04d}" for n in bads.group(1).split()) if bads else (),
        coils_digitised=int(digitised.group(1)) if digitised else 0,
        coils_accepted=tuple(int(n) for n in accepted.group(1).split()) if accepted else (),
        calibration_file=cal.group(1) if cal else "",
        cross_talk_file=ctc.group(1) if ctc else "",
    )


__all__ = ["RECORDED_VALUES", "SIDECAR_FIELDS", "Decision", "Fact", "MaxFilterLog", "MaxFilterStep", "MegHeader",
           "coil_peak_ratios", "describe", "dewar_position", "is_empty_room",
           "parse_maxfilter_log", "read_meg_header", "sidecar_fields"]
