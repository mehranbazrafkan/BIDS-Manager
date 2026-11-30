"""Heartbeats and blinks in a MEG or EEG recording, and the heart's field.

Phase 4 of the qMRI/MEG plan. Qt-free; MNE is imported lazily; run on the
QC worker (a QThread: it ends in filters and FFTs, guard 8b).

Heartbeats are found by MNE's QRS detector (``find_ecg_events``) on an ECG
channel when the recording has one, and on a synthetic ECG otherwise: the
mean of the magnetometers, built in chunks so a long recording is never held
whole. A beat series is believed only when it is REGULAR: most intervals
within the physiological range and near their median. Measured 2026-12-01:
the 2022 Oldenburg rest recordings (no ECG channel) give 66.6 and 74.3 bpm
from the magnetometers, 5th to 95th percentile within 8 bpm; the 2025 click
task's ECG003 (2.8 mV, no steady rhythm, likely a loose electrode) gives
intervals from 42 to 1,058 bpm, which is reported as no clear heartbeat
rather than as a heart rate.

Blinks come from the EOG channels (``find_eog_events``). The cardiac field
of each channel is the size of its beat-locked average against how much the
single beats vary around it (the average's signal over its noise): what a
topomap of "where the heart shows" draws. Dividing by the channel's whole
spread in the windows instead saturates, because the heartbeat is part of
that spread: a channel that is all heart and one that is half heart scored
alike.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

#: A heart rate outside this is not a heartbeat (bpm).
RATE_RANGE = (35.0, 200.0)
#: A beat interval within this share of the median is regular.
REGULAR_TOLERANCE = 0.25
#: A beat series with at least this share of regular intervals is believed.
MIN_REGULAR = 0.7
#: Seconds read at a time to build the synthetic ECG.
CHUNK_S = 60.0
#: Beat-locked window for the cardiac field, seconds around the R peak.
FIELD_WINDOW = (-0.05, 0.05)
#: At most this many beats are averaged for the cardiac field.
FIELD_BEATS = 300
#: Seconds of beats the heart rate over time is read from, around each segment.
RATE_WINDOW_S = 10.0
#: Seconds of blinks the blink rate over time is counted in, around each segment.
BLINK_WINDOW_S = 30.0


@dataclass(frozen=True, eq=False)
class Beats:
    """Heartbeats found in one source."""

    source: str                         # the ECG channel, or "magnetometers"
    times: np.ndarray                   # seconds from the recording's first sample
    rate_bpm: float                     # median of the beat-to-beat rates
    low_bpm: float                      # 5th percentile
    high_bpm: float                     # 95th percentile
    regular: float                      # share of regular intervals
    believed: bool


@dataclass(frozen=True, eq=False)
class Blinks:
    channels: tuple[str, ...]
    times: np.ndarray
    per_minute: float


@dataclass(frozen=True, eq=False)
class Heart:
    """What the recording says about the heart."""

    ecg: Optional[Beats] = None         # from an ECG channel
    synthetic: Optional[Beats] = None   # from the magnetometers
    #: The series used (the ECG when it is believed, else the synthetic when
    #: it is), or None: no clear heartbeat.
    chosen: Optional[Beats] = None
    #: The share of ECG beats with a synthetic beat within 50 ms, when both exist.
    agreement: Optional[float] = None
    note: str = ""
    #: Per channel (name -> value): the beat-locked average's peak over the
    #: residual's standard deviation (each beat minus the average).
    field: dict = field(default_factory=dict)
    #: Where beats were looked for (the ECG channel, "magnetometers"); empty:
    #: the recording has neither, so nothing was measured.
    searched: tuple = ()


def _beats(raw, channel: str, source: str) -> Optional[Beats]:
    import mne

    sfreq = float(raw.info["sfreq"])
    try:
        events = mne.preprocessing.find_ecg_events(raw, ch_name=channel, verbose="ERROR")[0]
    except Exception:  # noqa: BLE001 - too short, flat, or no peaks at all
        return None
    if len(events) < 3:
        return None
    times = (events[:, 0] - raw.first_samp) / sfreq
    return describe_beats(times, source)


def describe_beats(times, source: str) -> Optional[Beats]:
    """A beat series' rate and how regular it is (``times`` in seconds)."""
    times = np.sort(np.asarray(times, dtype=float))
    if times.size < 3:
        return None
    intervals = np.diff(times)
    intervals = intervals[intervals > 0]
    if not intervals.size:
        return None
    rates = 60.0 / intervals
    median = float(np.median(rates))
    lo, hi = RATE_RANGE
    regular = float(np.mean((rates >= lo) & (rates <= hi)
                            & (np.abs(rates - median) <= REGULAR_TOLERANCE * median)))
    return Beats(source=source, times=times, rate_bpm=median,
                 low_bpm=float(np.percentile(rates, 5)),
                 high_bpm=float(np.percentile(rates, 95)), regular=regular,
                 believed=bool(regular >= MIN_REGULAR and lo <= median <= hi))


def _synthetic(raw) -> Optional[Beats]:
    """Beats from the mean of the magnetometers, read in chunks."""
    import mne

    picks = mne.pick_types(raw.info, meg="mag", exclude="bads")
    if len(picks) < 3:
        return None
    sfreq = float(raw.info["sfreq"])
    step = max(1, int(CHUNK_S * sfreq))
    parts = [raw.get_data(picks=picks, start=a, stop=min(raw.n_times, a + step)).mean(axis=0)
             for a in range(0, raw.n_times, step)]
    signal = np.concatenate(parts)[None, :]
    synthetic = mne.io.RawArray(signal, mne.create_info(["MAG_MEAN"], sfreq, "ecg"),
                                verbose="ERROR")
    return _beats(synthetic, "MAG_MEAN", "magnetometers")


def heart(raw, *, cardiac_field: bool = True) -> Heart:
    """Heartbeats from the ECG channel and from the magnetometers, which of
    the two is believed, and each channel's cardiac field."""
    types = raw.get_channel_types()
    ecg_names = [n for n, t in zip(raw.ch_names, types) if t == "ecg" and n not in raw.info["bads"]]
    ecg = _beats(raw, ecg_names[0], ecg_names[0]) if ecg_names else None
    synthetic = _synthetic(raw) if "mag" in types else None
    searched = tuple(ecg_names[:1]) + (("magnetometers",) if "mag" in types else ())
    agreement = None
    if ecg is not None and synthetic is not None:
        near = np.abs(synthetic.times[None, :] - ecg.times[:, None]).min(axis=1) <= 0.05
        agreement = float(near.mean())
    chosen = ecg if (ecg is not None and ecg.believed) else \
        synthetic if (synthetic is not None and synthetic.believed) else None
    if chosen is None:
        tried = [b.source for b in (ecg, synthetic) if b is not None]
        note = ("no clear heartbeat: " + " and ".join(tried) + " give no steady rhythm"
                if tried else "no ECG channel and no magnetometers to find the heart in")
    elif chosen is ecg:
        note = f"from {ecg.source}"
    else:
        note = ("from the magnetometers"
                + (f"; {ecg.source} gives no steady rhythm" if ecg is not None else ""))
    values = (_cardiac_field(raw, chosen.times) if cardiac_field and chosen is not None else {})
    return Heart(ecg=ecg, synthetic=synthetic, chosen=chosen, agreement=agreement, note=note,
                 field=values, searched=searched)


def _cardiac_field(raw, beat_times) -> dict:
    """Per MEG/EEG channel: the beat-locked average's largest absolute value
    over the standard deviation of the single beats around it."""
    import mne

    picks = mne.pick_types(raw.info, meg=True, eeg=True, exclude=())
    if not len(picks):
        return {}
    sfreq = float(raw.info["sfreq"])
    a, b = (int(round(w * sfreq)) for w in FIELD_WINDOW)
    centres = np.round(np.asarray(beat_times) * sfreq).astype(int)
    centres = centres[(centres + a >= 0) & (centres + b < raw.n_times)]
    if centres.size > FIELD_BEATS:
        centres = centres[np.linspace(0, centres.size - 1, FIELD_BEATS).astype(int)]
    if not centres.size:
        return {}
    total = np.zeros((len(picks), b - a))
    squares = np.zeros((len(picks), b - a))
    for c in centres:
        window = raw.get_data(picks=picks, start=c + a, stop=c + b)
        window = window - window.mean(axis=1, keepdims=True)
        total += window
        squares += window * window
    average = total / centres.size
    residual = np.sqrt(np.maximum(squares / centres.size - average * average, 0.0).mean(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.abs(average).max(axis=1) / residual
    names = [raw.ch_names[p] for p in picks]
    return {n: float(v) for n, v in zip(names, ratio) if np.isfinite(v)}


def blinks(raw) -> Optional[Blinks]:
    """Blinks from the EOG channels, or None without them."""
    import mne

    types = raw.get_channel_types()
    names = [n for n, t in zip(raw.ch_names, types) if t == "eog" and n not in raw.info["bads"]]
    if not names:
        return None
    try:
        events = mne.preprocessing.find_eog_events(raw, ch_name=names, verbose="ERROR")
    except Exception:  # noqa: BLE001
        return None
    sfreq = float(raw.info["sfreq"])
    times = (events[:, 0] - raw.first_samp) / sfreq if len(events) else np.zeros(0)
    minutes = raw.n_times / sfreq / 60.0
    return Blinks(channels=tuple(names), times=times,
                  per_minute=float(len(times) / minutes) if minutes > 0 else 0.0)


def rate_over_time(beats: Beats, edges, window_s: float = RATE_WINDOW_S) -> np.ndarray:
    """The heart rate around each segment (``edges`` in seconds, n+1): the
    median of the beat-to-beat intervals whose middle is within ``window_s``
    / 2 of the segment's centre, intervals no heart beats at (a missed or an
    extra beat) left out. NaN where fewer than three remain. A segment of a
    few seconds holds two or three beats, too few for a rate of its own:
    measured on the 2025 click task, 2 s segments alone swung between 47 and
    101 bpm around a steady 64."""
    edges = np.asarray(edges, dtype=float)
    centres = (edges[:-1] + edges[1:]) / 2.0
    out = np.full(centres.size, np.nan)
    t = np.asarray(beats.times, dtype=float)
    if t.size < 2:
        return out
    intervals = np.diff(t)
    middles = (t[:-1] + t[1:]) / 2.0
    lo, hi = RATE_RANGE
    keep = (intervals >= 60.0 / hi) & (intervals <= 60.0 / lo)
    intervals, middles = intervals[keep], middles[keep]
    half = window_s / 2.0
    starts = np.searchsorted(middles, centres - half, side="left")
    stops = np.searchsorted(middles, centres + half, side="right")
    for i, (a, b) in enumerate(zip(starts, stops)):
        if b - a >= 3:
            out[i] = 60.0 / float(np.median(intervals[a:b]))
    return out


def events_per_minute(times, edges, window_s: float = BLINK_WINDOW_S,
                      duration: float | None = None) -> np.ndarray:
    """Events (blinks) per minute around each segment: those within
    ``window_s`` / 2 of its centre, over the part of that window inside the
    recording (``duration``, else the last edge)."""
    edges = np.asarray(edges, dtype=float)
    centres = (edges[:-1] + edges[1:]) / 2.0
    t = np.sort(np.asarray(times, dtype=float))
    end = float(edges[-1] if duration is None else duration)
    lo = np.maximum(centres - window_s / 2.0, float(edges[0]))
    hi = np.minimum(centres + window_s / 2.0, end)
    counts = np.searchsorted(t, hi, side="right") - np.searchsorted(t, lo, side="left")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hi > lo, counts / ((hi - lo) / 60.0), np.nan)


__all__ = ["Beats", "Blinks", "Heart", "MIN_REGULAR", "RATE_RANGE", "blinks", "describe_beats",
           "events_per_minute", "heart", "rate_over_time"]
