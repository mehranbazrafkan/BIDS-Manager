"""A quick quality check of an MEG or EEG recording, computed when asked.

The signal counterpart of the 4-D volume's QC rows: what a reviewer looks
for before analysis, so the viewer can say WHICH channels to doubt and
WHERE in the recording to look, before a full pipeline such as MEEGqc is
run. The measures are MEEGqc's and MNE's: the standard deviation (STD) and
the peak-to-peak amplitude (PtP) of each channel in short segments, MNE's
muscle detector, and line noise against its neighbourhood.

EVERY measure is taken within ONE channel type. Magnetometers (T),
gradiometers (T/m) and EEG (V) measure different things in different units,
so a channel is only ever compared with channels of its own type, and a
segment is judged type by type: "20 % of the gradiometers are off here" is a
statement; "20 % of all channels" mixing gradiometers and EEG is not. No
fixed amplitude threshold suits every cap, system and montage either:
everything is RELATIVE, to the channel's own level and to its type's.

Measured after a zero-phase high-pass (``highpass_hz``, 1 Hz by default,
applied in the frequency domain on padded chunks):
slow drifts differ from sensor to sensor and, left in, decided which
magnetometer looked noisy on a resting recording (17 of 102 flagged).

Per channel, against the other channels of its type:

* **noisy**: its level, log STD or log PtP, more than ``noisy_z`` robust
  standard deviations above its type's (a spread of at least a tenth of a
  decade is assumed, so "noisy" means at least about twice the type's level)
  AND it does not follow the other channels of its type: the 98th
  percentile of its absolute correlation with them (the PREP pipeline's
  measure) below ``min_correlation``. Without that second condition the
  check flagged 16 of 102 magnetometers of a raw resting recording that
  MNE's ``find_bad_channels_maxwell`` passes: every one correlated at 0.79
  to 1.00 with the others, because what made them loud was the room's
  field, which they share;
* **uncorrelated**: at a normal level but not following its type;
* **flat**: its level below ``flat_ratio`` of its type's median;
* **line noise**: power at the line frequency more than ``line_db`` dB above
  its type's typical, after the ratio to its neighbourhood.

A channel's level is its QUIET level (the 20th percentile over segments):
blinks, frequent enough to lift the median of the frontal channels, are not
a reason to drop them, while a truly noisy channel is noisy even then.

Per segment (``segment_s`` seconds), per type:

* **off**: the share of the type's channels whose STD or PtP in the segment
  is more than ``segment_factor`` times their own usual level (or less than
  its inverse): movement, a jump, a loose reference;
* **muscle**: the muscle band's share of the power, z-scored over time per
  channel and averaged over the type. MNE's ``annotate_muscle_zscore``
  z-scores the band's own envelope; the SHARE is used here so that a
  broadband burst (movement, a loose electrode), which raises every band
  alike, is reported as channels off and not as muscle.

A segment is FLAGGED when one type has ``segment_share`` of its channels off,
or a mean muscle z above ``muscle_z``. The parameters are
:class:`~bidsmgr.viz.settings.MeegQcSettings`, set by the user.

Qt-free. Runs on a worker: it reads every sample of every data channel.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from ..settings import MeegQcSettings

#: The least spread (decades) the channels of a type are taken to have.
MIN_LOG_SD = 0.1
#: The percentile of a channel's segment levels taken as its level.
QUIET_PERCENTILE = 20.0
#: Channels a quality check is about (not triggers, not housekeeping).
DATA_TYPES = frozenset({"eeg", "mag", "grad", "seeg", "ecog", "dbs"})
#: How each type is named on screen.
TYPE_LABELS = {"mag": "MEG mag", "grad": "MEG grad", "eeg": "EEG", "seeg": "SEEG",
               "ecog": "ECoG", "dbs": "DBS"}
#: Values (channels x samples) read and filtered at once: about 80 MB.
CHUNK_VALUES = 10_000_000
#: Welch window of the spectral slope (seconds): long enough for 0.5 Hz.
SLOPE_WINDOW_S = 4.0
#: MaxFilter logs looked at beside a recording: at most this many, this large.
MAXFILTER_LOGS = 50
MAXFILTER_LOG_BYTES = 5_000_000
#: Windows read from each recording for the SNR against the empty room, at
#: most (spread evenly; SLOPE_WINDOW_S each).
SNR_WINDOWS = 60
#: Segments the channel correlations are measured in, at most (spread
#: evenly over the recording).
CORRELATION_SEGMENTS = 120

HELP = {
    "off": "The share of this type's channels whose STD or peak-to-peak range in the "
           "segment is beyond their usual level by the factor set (movement, a jump, a "
           "loose reference). The dashed line is the share that flags a segment.",
    "muscle": "The muscle band's share of the power, z-scored over time per channel and "
              "averaged over this type (after MNE's muscle detector, as a share so that "
              "movement is not called muscle). Above the dashed line is likely muscle: "
              "jaw clench, swallowing, frowning.",
    "channels": "Each channel is compared ONLY with the channels of its own type "
                "(magnetometers, gradiometers and EEG measure different things in "
                "different units). Noisy: its STD or peak-to-peak well above its type's "
                "AND it does not follow the other channels of its type (a large signal "
                "the others share is the brain, the heart or the room, not a broken "
                "sensor). Uncorrelated: it does not follow them at a normal level. Flat: "
                "far below its type. Line noise: power at the line frequency well above "
                "its type's typical.",
    "reading": "A quick check, relative to THIS recording: a uniformly noisy recording "
               "flags nothing, and the thresholds are yours to set (QC settings). Use it "
               "to decide where to look before a full pipeline such as MEEGqc.",
}


def _robust(values: np.ndarray) -> tuple[float, float]:
    """Median and robust standard deviation (1.4826 x MAD)."""
    v = values[np.isfinite(values)]
    if not v.size:
        return 0.0, 1.0
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826
    return med, (mad if mad > 0 else (float(np.std(v)) or 1.0))


def _log_z(levels: np.ndarray) -> np.ndarray:
    """Robust z of log levels within one type (spread at least MIN_LOG_SD)."""
    logs = np.log10(np.maximum(levels, 1e-30))
    med, sd = _robust(logs)
    return (logs - med) / max(sd, MIN_LOG_SD)


def _projector(src, names: list[str]) -> Optional[np.ndarray]:
    """The recording's SSP projectors over ``names`` as ``U``, an
    orthonormal basis of the projection vectors (the projector is
    ``I - U U^T``, as MNE builds it), or None when none is stored. Raw MEG
    carries them to remove the room's field."""
    raw = getattr(src, "raw", None)
    info = getattr(raw, "info", None)
    projs = list(info.get("projs") or []) if info is not None else []
    vectors = []
    for proj in projs:
        try:
            data = proj["data"]
            where = {name: j for j, name in enumerate(data["col_names"])}
            rows = np.atleast_2d(np.asarray(data["data"], dtype=float))
        except (KeyError, TypeError, ValueError):
            continue
        for row in rows:
            v = np.array([row[where[name]] if name in where else 0.0 for name in names])
            norm = float(np.linalg.norm(v))
            if norm > 0:
                vectors.append(v / norm)
    if not vectors:
        return None
    u, sv, _vt = np.linalg.svd(np.asarray(vectors).T, full_matrices=False)
    return u[:, sv > sv.max() * 1e-6]


def _highpass(x: np.ndarray, sfreq: float, hz: float) -> np.ndarray:
    """Zero-phase high-pass of each row: the magnitude response of a
    forward-backward 4th-order Butterworth (``1 / (1 + (hz / f)^8)``) applied
    in the frequency domain, several times cheaper than filtering twice in
    time. Each row's end-to-end line is taken out first so the transform
    does not see a step where the end wraps round to the start."""
    n = x.shape[1]
    if n < 4:
        return x
    ramp = np.linspace(0.0, 1.0, n)
    x = x - x[:, :1] - (x[:, -1:] - x[:, :1]) * ramp
    freqs = np.fft.rfftfreq(n, 1.0 / sfreq)
    with np.errstate(divide="ignore", over="ignore"):
        gain = 1.0 / (1.0 + (hz / np.maximum(freqs, 1e-12)) ** 8)
    gain[0] = 0.0
    return np.fft.irfft(np.fft.rfft(x, axis=1) * gain, n=n, axis=1)


def _follow(x: np.ndarray) -> np.ndarray:
    """How well each row follows the others: the 98th percentile of its
    absolute correlation with them (the PREP pipeline's measure)."""
    z = x - x.mean(axis=1, keepdims=True)
    sd = np.sqrt((z * z).sum(axis=1, keepdims=True))
    sd[sd == 0] = np.inf
    z = z / sd
    c = np.abs(z @ z.T)
    # The row's own 1 is replaced by 0: one low value among the row's moves
    # its 98th percentile by nothing that matters, and a plain percentile is
    # a hundred times faster than a NaN-aware one.
    np.fill_diagonal(c, 0.0)
    return np.percentile(c, 98, axis=1)


def type_label(ch_type: str) -> str:
    return TYPE_LABELS.get(ch_type, ch_type.upper())


def quality(src, *, settings: Optional[MeegQcSettings] = None,
            line_freq: Optional[float] = None, exclude: Optional[set] = None,
            cancel=None, progress=None) -> dict:
    """The quality check of ``src`` (a :class:`~bidsmgr.viz.data.signal.SignalSource`).

    ``exclude``: channel names left out (those already marked bad).
    Raises ``ValueError`` when there is nothing to check."""
    s = settings if settings is not None else MeegQcSettings()
    if not (s.use_std or s.use_ptp):
        raise ValueError("choose at least one measure: STD or peak-to-peak")
    exclude = set(exclude or ())
    picks = [i for i, t in enumerate(src.ch_types)
             if t in DATA_TYPES and src.ch_names[i] not in exclude]
    if not picks:
        raise ValueError("no MEG or EEG channel to check")
    # Only the types asked for (none of them in this recording: all of them,
    # rather than nothing).
    wanted = [i for i in picks if src.ch_types[i] in set(s.types)] if s.types else []
    picks = wanted or picks
    sfreq = float(src.sfreq)
    seg = max(8, int(round(s.segment_s * sfreq)))
    # Rectangular: segments side by side. Gaussian: windows of the same
    # length every half segment, so an event on an edge has one centred on it.
    gaussian = s.window == "gaussian"
    hop = seg // 2 if gaussian else seg
    n_seg = int((src.n_times - seg) // hop + 1) if src.n_times >= seg else 0
    if n_seg < 3:
        raise ValueError(f"the recording is too short for {s.segment_s:g} s segments")
    weights = _gaussian_weights(seg) if gaussian else None
    freqs = np.fft.rfftfreq(seg, 1.0 / sfreq)
    window = np.hanning(seg).astype(np.float32)
    lo_band, hi_band = sorted((float(s.muscle_low), float(s.muscle_high)))
    muscle_ok = bool(s.muscle and sfreq / 2.0 > hi_band and hi_band > lo_band)
    band = (freqs >= lo_band) & (freqs <= hi_band) if muscle_ok else None
    line = None
    if line_freq and 0 < float(line_freq) < sfreq / 2.0 - 6.0:
        lf = float(line_freq)
        line = ((np.abs(freqs - lf) <= 0.6),
                ((np.abs(freqs - lf) >= 1.5) & (np.abs(freqs - lf) <= 6.0)))
    highpass = (float(s.highpass_hz) if s.highpass_hz and 0 < float(s.highpass_hz) < sfreq / 2.0
                else 0.0)
    # Room for the filter to settle at each chunk's edges.
    pad = int(min(10.0, 4.0 / highpass) * sfreq) if highpass else 0
    names = [src.ch_names[i] for i in picks]
    types = [src.ch_types[i] for i in picks]
    by_type: dict[str, np.ndarray] = {}
    for k, t in enumerate(types):
        by_type.setdefault(t, []).append(k)
    by_type = {t: np.asarray(rows) for t, rows in by_type.items()}
    projector = _projector(src, names) if s.apply_proj else None
    n = len(picks)
    std = np.full((n, n_seg), np.nan)
    ptp = np.full((n, n_seg), np.nan)
    muscle = np.full((n, n_seg), np.nan) if muscle_ok else None
    power_sum = np.zeros((n, freqs.size)) if line is not None else None
    # How well each channel follows the others of its type, in a bounded
    # sample of segments (the cost is channels squared per segment).
    corr_every = max(1, n_seg // CORRELATION_SEGMENTS)
    corr = np.full((n, n_seg), np.nan)
    chunk = max(1, int(CHUNK_VALUES // max(n * seg, 1)))
    # The spectral slope: Welch spectra of SLOPE_WINDOW_S windows of the
    # signal BEFORE the high-pass (which would bend the slope's low end).
    slope_ok = bool(s.slope and sfreq / 2.0 > float(s.slope_high_hz) > float(s.slope_low_hz))
    slope_len = int(SLOPE_WINDOW_S * sfreq)
    slope_sum: Optional[np.ndarray] = None
    slope_count = 0
    slope_left: Optional[np.ndarray] = None
    consumed = 0                      # samples the slope has read
    for c0 in range(0, n_seg, chunk):
        if cancel is not None and getattr(cancel, "cancelled", False):
            raise RuntimeError("cancelled")
        c1 = min(n_seg, c0 + chunk)
        a0, a1 = c0 * hop, (c1 - 1) * hop + seg
        r0, r1 = max(0, a0 - pad), min(int(src.n_times), a1 + pad)
        x = src.read(picks, r0, r1)
        if projector is not None:
            # x - U (U^T x): a few vectors, never the channels-squared matrix.
            x -= projector @ (projector.T @ x)
        if slope_ok:
            # Each sample once: overlapping windows read some twice.
            fresh = max(a0, consumed)
            unfiltered = np.nan_to_num(x[:, fresh - r0:a1 - r0])
            consumed = a1
            if slope_left is not None:
                unfiltered = np.concatenate([slope_left, unfiltered], axis=1)
            whole = unfiltered.shape[1] // slope_len * slope_len
            if whole:
                windows = unfiltered[:, :whole].reshape(n, -1, slope_len)
                windows = windows - windows.mean(axis=2, keepdims=True)
                taper = np.hanning(slope_len)
                p = (np.abs(np.fft.rfft(windows * taper, axis=2)) ** 2).sum(axis=1)
                slope_sum = p if slope_sum is None else slope_sum + p
                slope_count += windows.shape[1]
            slope_left = unfiltered[:, whole:]
        if highpass:
            x = _highpass(np.nan_to_num(x), sfreq, highpass)
        x = x[:, a0 - r0:a1 - r0]
        mask = src.gap_mask(picks, a0, a1)
        gaps = bool(mask is not None and mask.shape == x.shape and mask.any())
        if gaps:
            x[mask] = np.nan
        if hop == seg:
            segs = x.reshape(n, c1 - c0, seg)
        else:
            segs = np.lib.stride_tricks.sliding_window_view(x, seg, axis=1)[:, ::hop]
        cols = slice(c0, c1)
        if weights is not None:
            std[:, cols] = _weighted_std(segs, weights)
            with np.errstate(invalid="ignore"):
                ptp[:, cols] = np.nanmax(segs, axis=2) - np.nanmin(segs, axis=2)
        elif gaps:
            with np.errstate(invalid="ignore"):
                std[:, cols] = np.nanstd(segs, axis=2)
                ptp[:, cols] = np.nanmax(segs, axis=2) - np.nanmin(segs, axis=2)
        else:
            # Without gaps the plain reductions, several times faster.
            std[:, cols] = segs.std(axis=2)
            ptp[:, cols] = np.ptp(segs, axis=2)
        if muscle_ok or line is not None:
            mean = (np.nanmean(segs, axis=2, keepdims=True) if gaps
                    else segs.mean(axis=2, keepdims=True))
            centred = (segs - mean).astype(np.float32)
            if gaps:
                centred = np.nan_to_num(centred)
            power = np.abs(np.fft.rfft(centred * window, axis=2)) ** 2
            if muscle_ok:
                # The band's SHARE of the power above 1 Hz: a broadband burst
                # (movement, a loose electrode) raises every band alike and
                # is not muscle; muscle tilts the spectrum upwards.
                total = power[..., freqs >= 1.0].sum(axis=2) + 1e-30
                muscle[:, cols] = np.log10(power[..., band].sum(axis=2) / total + 1e-30)
            if power_sum is not None:
                power_sum += power.sum(axis=1)
        for i in range(c0, c1):
            if i % corr_every:
                continue
            for rows in by_type.values():
                if rows.size >= 3:
                    corr[rows, i] = _follow(np.nan_to_num(segs[rows, i - c0]))
        if progress is not None:
            progress(c1, n_seg)
    line_db = np.full(n, np.nan)
    if line is not None:
        mean_power = power_sum / n_seg
        at, around = line
        line_db = 10.0 * np.log10((mean_power[:, at].mean(axis=1) + 1e-30)
                                  / (np.median(mean_power[:, around], axis=1) + 1e-30))
    follows = np.nanmedian(corr, axis=1)
    slopes = None
    slope_method, slope_note = "", ""
    if slope_ok and slope_count:
        mean_power = slope_sum / slope_count
        if s.slope_method == "specparam":
            slopes, slope_note = _specparam_slopes(mean_power, sfreq, slope_len, s, line_freq)
            slope_method = "specparam" if slopes is not None else ""
        if slopes is None:
            slopes = _slopes(mean_power, sfreq, slope_len, s, line_freq)
            slope_method = "linear"

    quiet_std = np.nanpercentile(std, QUIET_PERCENTILE, axis=1)
    quiet_ptp = np.nanpercentile(ptp, QUIET_PERCENTILE, axis=1)
    std_z = np.zeros(n)
    ptp_z = np.zeros(n)
    flat = np.zeros(n, dtype=bool)
    line_excess = np.full(n, np.nan)
    # -- segments, per type ---------------------------------------------------
    with np.errstate(invalid="ignore", divide="ignore"):
        own_std = np.nanmedian(std, axis=1, keepdims=True)
        own_ptp = np.nanmedian(ptp, axis=1, keepdims=True)
        f = float(s.segment_factor)
        off = np.zeros((n, n_seg), dtype=bool)
        if s.use_std:
            r = std / own_std
            off |= (r > f) | (r < 1.0 / f)
        if s.use_ptp:
            r = ptp / own_ptp
            off |= (r > f) | (r < 1.0 / f)
    per_type: dict[str, dict] = {}
    flagged = np.zeros(n_seg, dtype=bool)
    reasons_seg: list[list[str]] = [[] for _ in range(n_seg)]
    kinds_seg: list[set] = [set() for _ in range(n_seg)]
    for t, rows in by_type.items():
        # Channels, against their type only.
        std_z[rows] = _log_z(quiet_std[rows])
        ptp_z[rows] = _log_z(quiet_ptp[rows])
        if s.use_std:
            flat[rows] |= quiet_std[rows] <= s.flat_ratio * float(np.nanmedian(quiet_std[rows]))
        if s.use_ptp:
            flat[rows] |= quiet_ptp[rows] <= s.flat_ratio * float(np.nanmedian(quiet_ptp[rows]))
        if line is not None:
            line_med, _sd = _robust(line_db[rows])
            line_excess[rows] = line_db[rows] - line_med
        # Segments: a flat channel is off everywhere and says nothing about when.
        live = rows[~flat[rows]]
        share = (off[live].mean(axis=0) if live.size else np.zeros(n_seg))
        muscle_t = None
        if muscle is not None and live.size:
            zs = np.empty((live.size, n_seg))
            for j, k in enumerate(live):
                med, sd = _robust(muscle[k])
                zs[j] = (muscle[k] - med) / sd
            muscle_t = np.nanmean(zs, axis=0)
        label = type_label(t)
        t_flag = share >= s.segment_share
        for i in np.flatnonzero(t_flag):
            reasons_seg[i].append(f"{label}: {share[i] * 100:.0f} % of channels off")
            # Which measure: a jump moves the peak-to-peak range far more
            # than the standard deviation.
            if s.use_ptp and s.use_std:
                bad = live[off[live, i]]
                ratio_std = np.nanmedian(std[bad, i] / own_std[bad, 0])
                ratio_ptp = np.nanmedian(ptp[bad, i] / own_ptp[bad, 0])
                kinds_seg[i].add("jump" if ratio_ptp > 1.5 * ratio_std else "noise")
            else:
                kinds_seg[i].add("noise")
        if muscle_t is not None:
            m_flag = muscle_t > s.muscle_z
            for i in np.flatnonzero(m_flag):
                reasons_seg[i].append(f"{label}: muscle z {muscle_t[i]:.1f}")
                kinds_seg[i].add("muscle")
            t_flag = t_flag | m_flag
        flagged |= t_flag
        with np.errstate(invalid="ignore", divide="ignore"):
            std_rel = (np.nanmedian(std[live] / own_std[live], axis=0) if live.size
                       else np.full(n_seg, np.nan))
            ptp_rel = (np.nanmedian(ptp[live] / own_ptp[live], axis=0) if live.size
                       else np.full(n_seg, np.nan))
            channel_map = np.clip(np.log2(std[rows] / own_std[rows]), -3.0, 3.0)
        per_type[t] = {"label": label, "n": int(rows.size), "share": share,
                       "muscle": muscle_t, "flagged": t_flag, "std": std_rel,
                       "ptp": ptp_rel, "map": channel_map.astype(np.float32),
                       "names": [names[k] for k in rows]}

    channels = []
    for k in range(n):
        reasons = []
        loud = (s.use_std and std_z[k] > s.noisy_z) or (s.use_ptp and ptp_z[k] > s.noisy_z)
        # A channel that follows the others of its type is picking up real
        # fields (the brain, the heart, the room), however large; one that
        # does not, at a normal level, is broken in a quieter way. Judged for
        # EEG (PREP's measure) and for MEG only when asked: gradiometers do
        # not follow each other, so the measure condemned nearly all of them.
        judged = bool(s.min_correlation > 0 and np.isfinite(follows[k])
                      and (types[k] not in ("mag", "grad") or s.correlation_meg))
        alone = bool(judged and follows[k] < s.min_correlation)
        if flat[k]:
            reasons.append("flat")
        elif loud and (alone or not judged):
            reasons.append("noisy")
        elif alone:
            reasons.append("uncorrelated")
        if np.isfinite(line_excess[k]) and line_excess[k] > s.line_db:
            reasons.append("line noise")
        channels.append({
            "name": names[k], "type": types[k], "label": type_label(types[k]),
            "std_z": float(std_z[k]), "ptp_z": float(ptp_z[k]),
            "std": float(quiet_std[k]), "ptp": float(quiet_ptp[k]),
            "line_db": float(line_excess[k]) if np.isfinite(line_excess[k]) else None,
            "off_share": float(np.mean(off[k])),
            "follows": float(follows[k]) if np.isfinite(follows[k]) else None,
            "loud": bool(loud),
            "reasons": reasons,
            "slope": (float(slopes[0][k]) if slopes is not None and np.isfinite(slopes[0][k])
                      else None),
            "slope_r2": (float(slopes[1][k]) if slopes is not None
                         and np.isfinite(slopes[1][k]) else None),
        })

    times = src.start_time + np.arange(n_seg) * (hop / sfreq)
    parts = []
    for t, info in per_type.items():
        rows = by_type[t]
        counted = {r: sum(r in channels[k]["reasons"] for k in rows)
                   for r in ("noisy", "flat", "uncorrelated", "line noise")}
        parts.append(f"{info['label']}: {counted['noisy']} noisy, {counted['flat']} flat, "
                     f"{counted['uncorrelated']} uncorrelated, {counted['line noise']} with "
                     f"line noise of {info['n']}")
    n_flag = int(flagged.sum())
    # The time covered: overlapping windows counted once.
    covered = sum(d for _t, d in flagged_segments(
        {"segment_s": seg / sfreq, "times": times, "flagged": flagged}))
    word = "windows" if gaussian else "segments"
    summary = ("; ".join(parts) + f". {n_flag} of {n_seg} {word} flagged "
               # Non-breaking spaces: a wrapped title never parts a number
               # from its unit.
               f"({100.0 * n_flag / n_seg:.0f}\u00a0%, {covered:.0f}\u00a0s)")
    centres = (np.arange(n_seg) * hop + seg / 2.0) / sfreq
    extra = _recording_level(src, s, channels, centres)
    heart = extra.get("heart")
    if heart and heart.get("believed"):
        summary += f". Heart {heart['rate_bpm']:.0f} bpm, {heart['note']}"
    elif heart:
        summary += f". {heart['note'][0].upper()}{heart['note'][1:]}"
    if extra.get("blinks"):
        summary += f"; {extra['blinks']['per_minute']:.0f} blinks per minute"
    room = extra.get("empty_room") or {}
    if room.get("median_db"):
        summary += "; SNR against the empty room " + ", ".join(
            f"{type_label(t)} {v:.0f}\u00a0dB" for t, v in room["median_db"].items())
    if (extra.get("head") or {}).get("far"):
        summary += f"; the head {extra['head']['mean_mm']:.0f} mm from the sensors, far"
    return {
        **extra,
        "segment_s": seg / sfreq, "step_s": hop / sfreq, "window": s.window,
        "times": times, "flagged": flagged,
        "segment_reasons": reasons_seg, "segment_kinds": kinds_seg, "types": per_type,
        "channels": channels,
        "suggested_bads": [c["name"] for c in channels
                           if {"noisy", "flat", "uncorrelated"} & set(c["reasons"])],
        "projected": projector is not None,
        "summary": summary, "help": HELP,
        "line_freq": float(line_freq) if line is not None else None,
        "muscle_checked": muscle_ok, "settings": s.model_dump(),
        "slope_method": slope_method, "slope_note": slope_note,
        "start_time": float(src.start_time),
    }


def _spectral_model():
    """specparam's model class and how to read a fit, else fooof's (its
    predecessor, the same model), else None."""
    try:
        from specparam import SpectralModel

        def read(model):
            return (float(model.get_params("aperiodic", "exponent")),
                    float(model.get_metrics("gof_rsquared")))

        return lambda: SpectralModel(aperiodic_mode="fixed", max_n_peaks=6, verbose=False), read
    except ImportError:
        pass
    try:
        from fooof import FOOOF

        def read(model):
            return (float(model.get_params("aperiodic_params", "exponent")),
                    float(model.r_squared_))

        return lambda: FOOOF(aperiodic_mode="fixed", max_n_peaks=6, verbose=False), read
    except ImportError:
        return None


def _specparam_slopes(power: np.ndarray, sfreq: float, length: int, s, line_freq) -> tuple:
    """Per channel, specparam's aperiodic exponent and its fit's R squared
    between the settings' limits, line-frequency bins bridged in log power
    (a mains peak is not the brain's). ``(None, why)`` when neither specparam
    nor fooof is installed."""
    found = _spectral_model()
    if found is None:
        return None, ("specparam is not installed, so the exponents are the straight-line "
                      "fit's (pip install specparam)")
    make, read = found
    freqs = np.fft.rfftfreq(length, 1.0 / sfreq)
    lo, hi = float(s.slope_low_hz), float(s.slope_high_hz)
    keep = (freqs >= lo) & (freqs <= hi)
    f = freqs[keep]
    logs = np.log10(power[:, keep] + 1e-300)
    if line_freq:
        line = np.zeros(f.size, dtype=bool)
        for k in range(1, int(hi // float(line_freq)) + 1):
            line |= np.abs(f - k * float(line_freq)) <= 2.0
        if line.any() and (~line).sum() >= 2:
            for row in logs:
                row[line] = np.interp(f[line], f[~line], row[~line])
    exponent = np.full(power.shape[0], np.nan)
    r2 = np.full(power.shape[0], np.nan)
    for k, row in enumerate(logs):
        model = make()
        try:
            model.fit(f, 10.0 ** row, [lo, hi])
            exponent[k], r2[k] = read(model)
        except Exception:  # noqa: BLE001 - a channel the model cannot fit stays empty
            continue
    return (exponent, r2), ""


def _gaussian_weights(length: int) -> np.ndarray:
    """A Gaussian over ``length`` samples, standard deviation a quarter of it."""
    k = np.arange(length) - (length - 1) / 2.0
    w = np.exp(-0.5 * (k / (length / 4.0)) ** 2)
    return w / w.sum()


def _weighted_std(segs: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The standard deviation of each window (last axis) under weights ``w``
    (summing to 1); samples in a gap (NaN) left out and the rest re-weighted."""
    valid = np.isfinite(segs)
    if valid.all():
        mean = segs @ w
        return np.sqrt(np.maximum(((segs - mean[..., None]) ** 2) @ w, 0.0))
    ww = np.where(valid, w, 0.0)
    total = ww.sum(axis=-1)
    x = np.where(valid, segs, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (x * ww).sum(axis=-1) / total
        var = (((x - mean[..., None]) ** 2) * ww).sum(axis=-1) / total
    return np.where(total > 0, np.sqrt(np.maximum(var, 0.0)), np.nan)


def _slopes(power: np.ndarray, sfreq: float, length: int, s, line_freq) -> tuple:
    """Per channel, the spectral exponent (minus the slope of log10 power on
    log10 frequency between the settings' limits, line-frequency peaks left
    out) and the fit's R squared."""
    freqs = np.fft.rfftfreq(length, 1.0 / sfreq)
    band = (freqs >= float(s.slope_low_hz)) & (freqs <= float(s.slope_high_hz))
    if line_freq:
        for k in range(1, int(float(s.slope_high_hz) // float(line_freq)) + 1):
            band &= np.abs(freqs - k * float(line_freq)) > 2.0
    if band.sum() < 4:
        nan = np.full(power.shape[0], np.nan)
        return nan, nan
    x = np.log10(freqs[band])
    y = np.log10(power[:, band] + 1e-300)
    xc = x - x.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    fit = y.mean(axis=1, keepdims=True) + slope[:, None] * xc
    residual = ((y - fit) ** 2).sum(axis=1)
    total = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1.0 - residual / total
    return -slope, r2


def _recording_level(src, s, channels: list, centres: np.ndarray) -> dict:
    """What the QC says about the whole recording besides its channels and
    segments: heartbeats and blinks, how far the head is from the sensors,
    and the bad channels MaxFilter's log names. Each part is left out when
    the recording cannot say (no raw, no magnetometers, no digitised head, no
    log); a part that fails is said, never fatal."""
    out: dict = {"heart": None, "blinks": None, "head": None, "maxfilter_bads": None,
                 "empty_room": None}
    raw = getattr(src, "raw", None)
    by_name = {c["name"]: c for c in channels}
    if raw is not None and s.heart:
        from .heartbeats import blinks as find_blinks
        from .heartbeats import events_per_minute, rate_over_time
        from .heartbeats import heart as find_heart

        try:
            found = find_heart(raw)
            chosen = found.chosen
            rate = rate_over_time(chosen, centres) if chosen else None
            # The range is the rate over time's (5th to 95th percentile), not
            # the single intervals': one missed beat is not a rate of 30.
            steady = rate[np.isfinite(rate)] if rate is not None else np.zeros(0)
            low, high = ((float(np.percentile(steady, 5)), float(np.percentile(steady, 95)))
                         if steady.size else
                         (chosen.low_bpm, chosen.high_bpm) if chosen else (None, None))
            out["heart"] = None if not found.searched else {
                "note": found.note, "believed": chosen is not None,
                "source": chosen.source if chosen else "",
                "rate_bpm": chosen.rate_bpm if chosen else None,
                "low_bpm": low, "high_bpm": high,
                "beats": chosen.times if chosen else np.zeros(0),
                # A cross-check of two believed series; beside an ECG with no
                # rhythm it says nothing.
                "rate": rate,
                "agreement": (found.agreement if found.ecg is not None and found.ecg.believed
                              and found.synthetic is not None and found.synthetic.believed
                              else None),
            }
            for name, value in found.field.items():
                if name in by_name:
                    by_name[name]["cardiac"] = value
            eyes = find_blinks(raw)
            if eyes is not None:
                out["blinks"] = {"channels": list(eyes.channels), "times": eyes.times,
                                 "per_minute": eyes.per_minute,
                                 "rate": events_per_minute(
                                     eyes.times, centres,
                                     duration=float(src.n_times) / float(src.sfreq))}
        except Exception as exc:  # noqa: BLE001 - a measure that cannot run is said
            out["heart"] = {"note": f"heartbeats not measured: {exc}", "believed": False,
                            "source": "", "rate_bpm": None, "rate": None,
                            "beats": np.zeros(0), "agreement": None}
    if raw is not None:
        out["head"] = _head(raw, s, by_name)
        out["maxfilter_bads"] = _maxfilter_bads(getattr(src, "path", None), by_name)
        if s.snr:
            try:
                out["empty_room"] = _against_empty_room(src, s, by_name)
            except Exception as exc:  # noqa: BLE001 - a measure that cannot run is said
                out["empty_room"] = {"note": f"not compared with the empty room: {exc}",
                                     "name": "", "how": "", "median_db": {}}
    return out


def empty_room_for(path) -> tuple[Optional[Path], str]:
    """The empty-room recording to compare ``path`` with, and how it was
    found: the sidecar's ``AssociatedEmptyRoom`` (a ``bids::`` URI or a path
    from the dataset root), else an empty-room FIF in the same folder (by
    the name rule the scan uses), the nearest in recording date when there
    are several. ``(None, "")`` when there is none, or when ``path`` is
    itself an empty room."""
    import json

    from ...recording_meta.meg_header import _EMPTY_ROOM_NAME

    if path is None:
        return None, ""
    p = Path(path)
    if _EMPTY_ROOM_NAME.search(p.stem.replace("_", " ")):
        return None, ""
    stem = re.sub(r"_split-\d+", "", p.name.split(".")[0])
    sidecar = p.with_name(stem + ".json")
    root = next((d for d in p.parents if (d / "dataset_description.json").is_file()), None)
    if sidecar.is_file():
        try:
            linked = json.loads(sidecar.read_text(encoding="utf-8-sig")).get("AssociatedEmptyRoom")
        except (OSError, ValueError):
            linked = None
        if isinstance(linked, list):
            linked = linked[0] if linked else None
        if isinstance(linked, str) and linked.strip():
            text = linked.strip()
            body = text[len("bids::"):] if text.startswith("bids::") else text
            for base in ([root] if root is not None else []) + [p.parent]:
                candidate = base / body
                if candidate.exists():
                    return candidate, "AssociatedEmptyRoom"
    if root is not None:
        return None, ""            # in a dataset, only a stated link counts
    rooms = [q for q in p.parent.iterdir()
             if q != p and q.suffix.lower() == ".fif" and q.is_file()
             and _EMPTY_ROOM_NAME.search(q.stem.replace("_", " "))]
    if not rooms:
        return None, ""
    if len(rooms) > 1:
        rooms.sort(key=lambda q: abs(_measured(q) - _measured(p)))
    return rooms[0], "the empty-room recording in the same folder"


def _measured(path) -> float:
    """A recording's measurement time in seconds (inf when unknown)."""
    from ...util.recordings import open_recording

    try:
        when = open_recording(path, preload=False).info.get("meas_date")
        return when.timestamp() if when is not None else float("inf")
    except Exception:  # noqa: BLE001
        return float("inf")


def _welch(read, picks, n_times: int, sfreq: float, projector, low: float, high: float):
    """Each channel's mean power density between ``low`` and ``high`` Hz,
    from up to SNR_WINDOWS Hann windows of SLOPE_WINDOW_S spread evenly."""
    length = int(SLOPE_WINDOW_S * sfreq)
    if n_times < length:
        return None
    starts = np.unique(np.linspace(0, n_times - length,
                                   min(SNR_WINDOWS, n_times // length)).astype(int))
    taper = np.hanning(length)
    freqs = np.fft.rfftfreq(length, 1.0 / sfreq)
    band = (freqs >= low) & (freqs <= high)
    if not band.any():
        return None
    total = np.zeros((len(picks), int(band.sum())))
    for a in starts:
        x = np.nan_to_num(read(picks, int(a), int(a) + length))
        if projector is not None:
            x -= projector @ (projector.T @ x)
        x -= x.mean(axis=1, keepdims=True)
        total += (np.abs(np.fft.rfft(x * taper, axis=1)) ** 2)[:, band]
    # Density: the same scale whatever either recording's sampling rate.
    return total.mean(axis=1) / (starts.size * sfreq * float((taper ** 2).sum()))


def _against_empty_room(src, s, by_name: dict) -> Optional[dict]:
    """Each MEG channel's power over the empty room's (dB), and the median
    per type; None without an empty room."""
    from ...util.recordings import open_recording

    room_path, how = empty_room_for(getattr(src, "path", None))
    if room_path is None:
        return None
    room = open_recording(room_path, preload=False)
    names = [n for n, c in by_name.items() if c["type"] in ("mag", "grad")
             and n in room.ch_names]
    if not names:
        return None
    low, high = sorted((float(s.snr_low_hz), float(s.snr_high_hz)))
    projector = _projector(src, names) if s.apply_proj else None
    mine = _welch(src.read, [src.ch_names.index(n) for n in names], int(src.n_times),
                  float(src.sfreq), projector, low, high)

    def read_room(picks, a, b):
        return np.asarray(room.get_data(picks=picks, start=a, stop=b), dtype=np.float64)

    sfreq_room = float(room.info["sfreq"])
    theirs = _welch(read_room, [room.ch_names.index(n) for n in names], int(room.n_times),
                    sfreq_room, projector, low, high)
    if mine is None or theirs is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = 10.0 * np.log10(mine / theirs)
    per_type: dict[str, list] = {}
    for name, value in zip(names, snr):
        if np.isfinite(value):
            by_name[name]["snr_db"] = float(value)
            per_type.setdefault(by_name[name]["type"], []).append(float(value))
    processed = [bool(getattr(r, "info", {}).get("proc_history")) for r in (src.raw, room)]
    note = ""
    if processed[0] != processed[1]:
        note = ("processed differently: " + ("the recording" if processed[0] else "the empty room")
                + " went through MaxFilter, the other did not")
    return {"name": room_path.name, "how": how, "note": note,
            "band": (low, high),
            "median_db": {t: float(np.median(v)) for t, v in per_type.items()}}


def _head(raw, s, by_name: dict) -> Optional[dict]:
    from ..data.sensors import head_distances, sensor_geometry

    try:
        geometry = sensor_geometry(raw.info)
    except Exception:  # noqa: BLE001
        return None
    found = head_distances(geometry, "mag") or head_distances(geometry, "grad")
    if found is None:
        return None
    group_of = {sensor.name: sensor.group for sensor in geometry.sensors}
    by_group = {group_of[n]: d for n, d in zip(found.names, found.distances)}
    for name, channel in by_name.items():
        distance = by_group.get(group_of.get(name, -2))
        if distance is not None:
            channel["head_mm"] = float(distance * 1000.0)
    mean_mm = found.mean_m * 1000.0
    return {"closest_mm": found.closest_m * 1000.0, "furthest_mm": found.furthest_m * 1000.0,
            "mean_mm": mean_mm,
            "below_helmet_top_mm": (None if found.below_helmet_top_m is None
                                    else found.below_helmet_top_m * 1000.0),
            "far": bool(mean_mm > float(s.head_far_mm))}


def _maxfilter_bads(path, by_name: dict) -> Optional[list]:
    """The static bad channels named by a MaxFilter log beside the recording,
    marked on the channels; None without one. A log counts when it names
    this recording as the file MaxFilter read or the file it wrote: its
    autobad scan describes the raw recording, and the log is saved beside the
    output (``task_click_tsss.txt`` for ``task_click.fif``)."""
    if path is None:
        return None
    from ...recording_meta.meg_header import parse_maxfilter_log

    p = Path(path)
    if not p.is_file():
        return None
    try:
        candidates = sorted(q for q in p.parent.iterdir()
                            if q.suffix.lower() in (".txt", ".log") and q.is_file()
                            and q.stat().st_size < MAXFILTER_LOG_BYTES)[:MAXFILTER_LOGS]
    except OSError:
        return None
    for log in candidates:
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        if not _log_names(text, p.name):
            continue
        plain = {n.replace(" ", ""): n for n in by_name}
        out = []
        for bad in parse_maxfilter_log(text).bad_channels:
            name = plain.get(bad)
            if name is not None:
                by_name[name]["maxfilter_bad"] = True
                out.append(name)
        return out
    return None


def _log_names(text: str, name: str) -> bool:
    """Whether a MaxFilter log read or wrote the file ``name``."""
    for match in re.finditer(r"(?:Opened|result) FIFF file\s+(\S+)", text[:20000]):
        if match.group(1).replace("\\", "/").rsplit("/", 1)[-1] == name:
            return True
    return False


#: The plots the QC panel can show, per channel type, in their default
#: order: (id, title, unit, what it shows).
METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("off", "channels off", "%",
     "The share of this type's channels whose STD or peak-to-peak range in each segment "
     "is beyond their usual level by the factor set. The dashed line is the share that "
     "flags a segment."),
    ("muscle", "muscle", "z",
     "The muscle band's share of the power, z-scored over time per channel and averaged "
     "over the type. Above the dashed line is likely muscle."),
    ("std", "STD", "x its level",
     "The median, over this type's channels, of each segment's standard deviation over "
     "the channel's own usual level: 1 is typical, the dashed line the factor that marks "
     "a channel off."),
    ("ptp", "peak-to-peak", "x its level",
     "The same for the peak-to-peak range, which a jump or a pop moves far more than the "
     "standard deviation."),
    ("map", "channel map", "",
     "Every channel of this type (rows) in every segment (columns): its STD over its own "
     "level, on a log2 scale from a quarter (dark) to four times (light). A bright row is "
     "a channel that is often off; a bright column, a moment many channels were. Click a "
     "cell to see that channel in that segment on the traces."),
    ("heart", "heart rate", "bpm",
     "The heart rate over time, from the beats found in the ECG channel, or in the mean of "
     "the magnetometers when there is no ECG or it gives no steady rhythm: the median "
     "beat-to-beat interval within 5 s either side of each segment, missed and extra beats "
     "left out. Gaps are where too few beats were found."),
    ("blinks", "blinks", "per minute",
     "Blinks found in the EOG channels, counted within 15 s either side of each segment, "
     "as a rate per minute."),
)
#: The metrics of the whole recording, drawn once rather than per channel type.
RECORDING_METRICS = ("heart", "blinks")
METRIC_IDS = tuple(m[0] for m in METRICS)


def tracks(result: dict, metrics=("off", "muscle"), types=None) -> list[dict]:
    """The QC as tracks (``gui.viz.canvases.tracks``) on the recording's own
    time axis (seconds from its start): one per chosen metric and channel
    type, never a metric of two types on one axis. ``types`` None: all."""
    s = result.get("settings") or {}
    seg = float(result["segment_s"])
    # The windows' spacing: the segment length, or half of it (Gaussian).
    step = float(result.get("step_s", seg))
    start = float(result.get("start_time", 0.0))
    x = np.asarray(result["times"], dtype=float) - start + seg / 2.0
    meta = {m[0]: m for m in METRICS}
    word = "windows" if result.get("window") == "gaussian" else "segments"
    out = []
    for metric in metrics:
        if metric not in meta:
            continue
        _mid, name, unit, note = meta[metric]
        if metric in RECORDING_METRICS:
            track = _recording_track(result, metric, name, unit, note, x, step)
            if track is not None:
                out.append(track)
            continue
        for t, info in result["types"].items():
            if types and t not in types:
                continue
            label = info["label"]
            flagged = x[np.asarray(info["flagged"], dtype=bool)]
            track = {"id": f"{metric}:{t}", "title": f"{label}: {name}", "unit": unit,
                     "kind": "line", "x": x, "ticks": flagged, "colour": t,
                     "movable": True, "closable": True, "note": note, "near": step / 2.0,
                     "fmt": "{:.3g}", "explain": f"plot.meeg.{metric}"}
            if metric == "off":
                share = np.asarray(info["share"], dtype=float) * 100.0
                limit = float(s.get("segment_share", 0.2)) * 100.0
                track.update(ys=[share], rule=limit,
                             y_range=(0.0, max(float(np.nanmax(share)) if share.size else 0.0,
                                               limit * 1.2) * 1.05),
                             summary=(f"{flagged.size} {word} flagged, at most "
                                      f"{float(np.nanmax(share)) if share.size else 0:.0f} % "
                                      f"of {info['n']} channels off"))
            elif metric == "muscle":
                if info["muscle"] is None:
                    continue
                m = np.asarray(info["muscle"], dtype=float)
                track.update(ys=[m], rule=float(s.get("muscle_z", 4.0)),
                             summary=f"highest {float(np.nanmax(m)):.1f} z")
            elif metric in ("std", "ptp"):
                v = np.asarray(info[metric], dtype=float)
                track.update(ys=[v], rule=float(s.get("segment_factor", 4.0)),
                             summary=f"highest {float(np.nanmax(v)):.2f} x")
            else:
                image = np.asarray(info["map"], dtype=np.float32)
                track.update(kind="image", image=image,
                             image_x=(float(x[0] - step / 2.0), float(x[-1] + step / 2.0)),
                             levels=(-2.0, 2.0), rows=list(info["names"]),
                             value_name="log2 of STD over its level", fmt="{:+.2f}",
                             height=2.5, ticks=np.empty(0),
                             summary=(f"{info['n']} channels, light = louder than usual; "
                                      "click a cell to go there"))
            out.append(track)
    return out


def _recording_track(result: dict, metric: str, name: str, unit: str, note: str,
                     x: np.ndarray, step: float) -> Optional[dict]:
    """The heart or blink rate as one track (None when not measured)."""
    part = result.get(metric) or {}
    values = part.get("rate")
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.size != x.size or not np.isfinite(values).any():
        return None
    if metric == "heart":
        summary = (f"{part['rate_bpm']:.0f} bpm ({part['low_bpm']:.0f} to {part['high_bpm']:.0f}), "
                   f"{part['note']}")
        colour = "ecg"
    else:
        summary = f"{part['per_minute']:.1f} per minute, from {', '.join(part['channels'])}"
        colour = "eog"
    return {"id": metric, "title": name.capitalize(), "unit": unit, "kind": "line", "x": x,
            "ys": [values], "ticks": np.empty(0), "colour": colour, "movable": True,
            "closable": True, "note": note, "near": step / 2.0, "fmt": "{:.3g}",
            "summary": summary, "explain": f"plot.meeg.{metric}"}


def qc_events(result: dict) -> list:
    """The heartbeats and blinks of a QC result as events (seconds from the
    recording's first sample), for the traces' event source."""
    from ..data.events import Event

    out = []
    heart = result.get("heart") or {}
    if heart.get("believed"):
        out += [Event(float(t), 0.0, "heartbeat", "qc") for t in heart.get("beats", ())]
    blinks = result.get("blinks") or {}
    out += [Event(float(t), 0.0, "blink", "qc") for t in blinks.get("times", ())]
    return sorted(out, key=lambda e: e.onset)


def bad_label(kinds: set) -> str:
    """The BAD_ label a flagged segment gets, by why it was flagged."""
    if "muscle" in kinds:
        return "BAD_muscle"
    if kinds == {"jump"}:
        return "BAD_jump"
    return "BAD_noise"


def flagged_segments(result: dict) -> list[tuple[float, float]]:
    """``(onset, duration)`` of every flagged segment, neighbours and
    overlapping windows merged."""
    out: list[list[float]] = []
    length = float(result["segment_s"])
    for t, bad in zip(result["times"], result["flagged"]):
        if not bad:
            continue
        t = float(t)
        if out and t <= out[-1][0] + out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], t + length - out[-1][0])
        else:
            out.append([t, length])
    return [(a, b) for a, b in out]


def window_at(result: dict, x: float) -> tuple[float, float]:
    """The window whose centre is nearest ``x`` (seconds from the start of
    the recording, as the QC plots' axis): ``(start, end)`` in the same
    seconds. Rectangular: the segment ``x`` falls in."""
    length = float(result["segment_s"])
    step = float(result.get("step_s", length))
    n = len(result["times"])
    k = int(np.clip(np.floor((float(x) - length / 2.0) / step + 0.5), 0, max(n - 1, 0)))
    return k * step, k * step + length


__all__ = ["DATA_TYPES", "HELP", "METRICS", "METRIC_IDS", "RECORDING_METRICS", "TYPE_LABELS",
           "qc_events",
           "bad_label",
           "flagged_segments", "quality", "tracks", "type_label", "window_at"]
