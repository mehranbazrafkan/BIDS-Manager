"""Heartbeats, blinks and the heart's field (``viz/compute/heartbeats``, phase 4).

Synthetic recordings where the answer is known: a QRS-shaped beat at a set
rate on the magnetometers (each with its own gain), an ECG channel that
beats with it or at random, an EOG channel with blinks. Checked by hand on
2026-12-01 on the Oldenburg TRIUX recordings (rest: 66.6 and 74.3 bpm from
the magnetometers; the click task's ECG003 gives no steady rhythm).
"""

from __future__ import annotations

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from bidsmgr.viz.compute.heartbeats import (  # noqa: E402
    MIN_REGULAR,
    blinks,
    describe_beats,
    events_per_minute,
    heart,
    rate_over_time,
)

SFREQ = 500.0
SECONDS = 120.0


def _qrs(n: int, beat_times, width_s: float = 0.012) -> np.ndarray:
    """A train of QRS complexes: a small Q dip, a tall R, an S dip."""
    t = np.arange(n) / SFREQ
    out = np.zeros(n)
    for b in beat_times:
        near = np.abs(t - b) < 0.1
        tt = t[near] - b
        out[near] += (np.exp(-(tt / width_s) ** 2)
                      - 0.25 * np.exp(-((tt + 0.025) / width_s) ** 2)
                      - 0.3 * np.exp(-((tt - 0.03) / width_s) ** 2))
    return out


def _regular_beats(bpm: float, seed: int = 0, jitter: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    step = 60.0 / bpm
    intervals = step * (1 + rng.uniform(-jitter, jitter, int(SECONDS / step) + 2))
    times = 0.5 + np.cumsum(intervals)
    return times[times < SECONDS - 0.5]


def _recording(bpm: float = 72.0, *, ecg: str = "regular", mags: int = 12, eog=None,
               seed: int = 0):
    """Magnetometers carrying the heart (gain rising with the channel index)
    over noise of their own; an ECG channel that beats regularly, at random
    or not at all; optionally an EOG channel with blinks at ``eog`` seconds."""
    rng = np.random.default_rng(seed)
    n = int(SECONDS * SFREQ)
    beats = _regular_beats(bpm, seed)
    heart_wave = _qrs(n, beats)
    gains = np.linspace(0.2, 2.0, mags)
    data = [2e-13 * (g * heart_wave + 0.15 * rng.normal(0, 1, n)) for g in gains]
    names = [f"MEG{k:04d}" for k in range(mags)]
    types = ["mag"] * mags
    if ecg != "none":
        if ecg == "regular":
            trace = _qrs(n, beats)
        else:
            trace = _qrs(n, np.sort(rng.uniform(1, SECONDS - 1, 90)))
        data.append(1e-3 * (trace + 0.05 * rng.normal(0, 1, n)))
        names.append("ECG003")
        types.append("ecg")
    if eog is not None:
        t = np.arange(n) / SFREQ
        wave = np.zeros(n)
        for b in eog:
            wave += np.exp(-((t - b) / 0.08) ** 2)
        data.append(300e-6 * wave + 5e-6 * rng.normal(0, 1, n))
        names.append("EOG061")
        types.append("eog")
    info = mne.create_info(names, SFREQ, types, verbose=False)
    return mne.io.RawArray(np.asarray(data), info, verbose=False), beats


class TestDescribeBeats:
    def test_a_regular_rhythm_is_believed(self):
        b = describe_beats(_regular_beats(75.0), "ECG")
        assert b.believed and b.regular >= MIN_REGULAR
        assert b.rate_bpm == pytest.approx(75.0, rel=0.03)
        assert b.low_bpm < b.rate_bpm < b.high_bpm

    def test_beats_at_random_intervals_are_not(self):
        """A loose electrode: peaks, but no rhythm (the 2025 click task's
        ECG003 gave intervals from 42 to 1,058 bpm)."""
        times = np.cumsum(np.random.default_rng(3).uniform(0.05, 1.5, 120))
        b = describe_beats(times, "ECG")
        assert not b.believed and b.regular < MIN_REGULAR

    def test_a_steady_rhythm_no_heart_beats_at_is_not(self):
        assert not describe_beats(np.arange(0, 60, 0.2), "ECG").believed, "300 bpm"
        assert not describe_beats(np.arange(0, 60, 3.0), "ECG").believed, "20 bpm"

    def test_too_few_beats(self):
        assert describe_beats([1.0, 2.0], "ECG") is None
        assert describe_beats([], "ECG") is None

    def test_rate_over_time(self):
        b = describe_beats(np.arange(0.25, 30, 1.0), "ECG")
        rates = rate_over_time(b, [5, 15, 25, 35])
        assert np.allclose(rates[:3], 60.0)
        assert np.isnan(rates[3]), "no beats near the last segment"

    def test_short_segments_read_a_steady_rate(self):
        """Two-second segments hold two or three beats: the rate comes from
        the beats around each one, not from its own few."""
        b = describe_beats(_regular_beats(64.0, seed=4, jitter=0.15), "ECG")
        rates = rate_over_time(b, np.arange(1.0, SECONDS, 2.0))
        inside = rates[np.isfinite(rates)]
        assert inside.size > 50
        assert inside.min() > 58 and inside.max() < 71

    def test_a_missed_or_an_extra_beat_does_not_move_it(self):
        times = list(np.arange(0.5, 60, 1.0))
        del times[20]                  # a missed beat: one interval of 2 s
        times += [30.55, 40.52]        # two extra: intervals of 0.05 s
        b = describe_beats(np.sort(times), "ECG")
        rates = rate_over_time(b, np.arange(1.0, 60.0, 2.0))
        assert np.allclose(rates[np.isfinite(rates)], 60.0)


class TestHeart:
    def test_from_the_ecg_channel(self):
        raw, beats = _recording(72.0)
        h = heart(raw)
        assert h.chosen is h.ecg and h.ecg.source == "ECG003"
        assert h.note == "from ECG003"
        assert h.chosen.rate_bpm == pytest.approx(72.0, rel=0.05)
        assert h.agreement is not None and h.agreement > 0.9, "the magnetometers agree"

    def test_from_the_magnetometers_when_the_ecg_has_no_rhythm(self):
        raw, _beats = _recording(66.0, ecg="random")
        h = heart(raw)
        assert h.ecg is not None and not h.ecg.believed
        assert h.chosen is h.synthetic and h.chosen.source == "magnetometers"
        assert h.searched == ("ECG003", "magnetometers")
        assert h.note == "from the magnetometers; ECG003 gives no steady rhythm"
        assert h.chosen.rate_bpm == pytest.approx(66.0, rel=0.05)

    def test_from_the_magnetometers_without_an_ecg(self):
        raw, _beats = _recording(80.0, ecg="none")
        h = heart(raw)
        assert h.ecg is None and h.note == "from the magnetometers"
        assert h.chosen.rate_bpm == pytest.approx(80.0, rel=0.05)

    def test_nothing_to_find_it_in(self):
        info = mne.create_info(["Fz", "Cz"], SFREQ, "eeg", verbose=False)
        raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (2, 6000)), info,
                              verbose=False)
        h = heart(raw)
        assert h.chosen is None and h.field == {} and h.searched == ()
        assert h.note == "no ECG channel and no magnetometers to find the heart in"

    def test_the_cardiac_field_follows_each_channels_share_of_the_heart(self):
        raw, _beats = _recording(72.0)
        field = heart(raw).field
        mags = [field[f"MEG{k:04d}"] for k in range(12)]
        assert np.corrcoef(mags, np.linspace(0.2, 2.0, 12))[0, 1] > 0.9
        assert mags[-1] > 3 * mags[0]
        assert "ECG003" not in field, "only MEG and EEG channels"

    def test_the_field_can_be_skipped(self):
        raw, _beats = _recording(72.0)
        assert heart(raw, cardiac_field=False).field == {}


class TestBlinks:
    def test_blinks_per_minute(self):
        times = np.arange(3.0, SECONDS - 1, 4.0)
        raw, _beats = _recording(eog=times)
        found = blinks(raw)
        assert found.channels == ("EOG061",)
        assert len(found.times) == pytest.approx(len(times), abs=2)
        assert found.per_minute == pytest.approx(len(times) / 2.0, abs=1.0)

    def test_the_rate_over_time_is_counted_around_each_segment(self):
        times = np.arange(2.0, SECONDS, 4.0)          # 15 per minute
        centres = np.arange(1.0, SECONDS, 2.0)
        rates = events_per_minute(times, centres, SECONDS)
        assert rates.size == 60
        assert np.all((rates > 12) & (rates < 18)), "steady, also at the ends"
        quiet = events_per_minute(times[times < 60], centres, SECONDS)
        assert quiet[-1] == 0 and quiet[0] > 12

    def test_no_eog_channel(self):
        raw, _beats = _recording()
        assert blinks(raw) is None
