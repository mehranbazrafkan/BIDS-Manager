"""The MEG/EEG quality check: what it flags, and what it must not.

``bidsmgr.viz.compute.meeg_qc``. Synthetic recordings where the answer is
known. Qt-free.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bidsmgr.viz.compute.meeg_qc import bad_label, flagged_segments, quality
from bidsmgr.viz.data.signal import SignalSource
from bidsmgr.viz.settings import MeegQcSettings

mne = pytest.importorskip("mne")

SFREQ = 500.0
SECONDS = 120.0


def _src(data: np.ndarray, types=None) -> SignalSource:
    names = [f"E{i:02d}" for i in range(data.shape[0])]
    info = mne.create_info(names, SFREQ, types or ["eeg"] * len(names), verbose=False)
    raw = mne.io.RawArray(data, info, verbose=False)
    return SignalSource(path=Path("sub-01_task-x_eeg.fif"), raw=raw, kind="meeg")


def _noise(n_ch: int = 16, seed: int = 0, scale: float = 10e-6) -> np.ndarray:
    """Channels of one type as real ones are: a field they all see (with
    their own gains) plus a little noise of their own, so they correlate."""
    rng = np.random.default_rng(seed)
    n = int(SECONDS * SFREQ)
    shared = rng.normal(0, 1, (3, n))
    gains = rng.uniform(0.5, 1.0, (n_ch, 3))
    return scale * (gains @ shared + 0.3 * rng.normal(0, 1, (n_ch, n)))


class TestChannels:
    def test_a_noisy_and_a_flat_channel(self):
        data = _noise()
        data[3] += np.random.default_rng(9).normal(0, 80e-6, data.shape[1])
        data[7] *= 1e-5
        r = quality(_src(data))
        verdict = {c["name"]: c["reasons"] for c in r["channels"]}
        assert verdict["E03"] == ["noisy"]
        assert verdict["E07"] == ["flat"]
        assert sorted(r["suggested_bads"]) == ["E03", "E07"]
        assert sum(bool(v) for v in verdict.values()) == 2

    def test_blinks_do_not_condemn_a_channel(self):
        """Large, frequent but intermittent artefacts (blinks on the frontal
        channels) lift a channel's median; its quiet level stays normal."""
        data = _noise()
        n = data.shape[1]
        for start in range(0, n, int(3.0 * SFREQ)):
            data[0:2, start:start + int(0.4 * SFREQ)] += 150e-6
        r = quality(_src(data))
        assert r["suggested_bads"] == []

    def test_line_noise_against_its_type(self):
        data = _noise()
        t = np.arange(data.shape[1]) / SFREQ
        data[5] += 60e-6 * np.sin(2 * np.pi * 50.0 * t)
        r = quality(_src(data), line_freq=50.0)
        assert [c["name"] for c in r["channels"] if "line noise" in c["reasons"]] == ["E05"]
        assert quality(_src(data))["line_freq"] is None, "no frequency stated, not checked"

    def test_bad_channels_are_left_out(self):
        data = _noise()
        data[3] += np.random.default_rng(9).normal(0, 80e-6, data.shape[1])
        r = quality(_src(data), exclude={"E03"})
        assert "E03" not in [c["name"] for c in r["channels"]]


class TestSegments:
    def test_a_burst_is_flagged_where_it_happened(self):
        data = _noise()
        burst = slice(int(60 * SFREQ), int(64 * SFREQ))
        data[:, burst] *= 6.0
        r = quality(_src(data))
        assert flagged_segments(r) == [(60.0, 4.0)]
        assert "EEG: 100 % of channels off" in r["segment_reasons"][30]
        assert bad_label(r["segment_kinds"][30]) == "BAD_noise"

    def test_muscle_in_its_band(self):
        data = _noise()
        t = np.arange(data.shape[1]) / SFREQ
        rng = np.random.default_rng(1)
        hf = rng.normal(0, 1, data.shape[1])
        win = slice(int(80 * SFREQ), int(82 * SFREQ))
        burst = np.zeros(data.shape[1])
        burst[win] = 1.0
        # 125 Hz bursts on every channel, small in amplitude (real EMG in
        # EEG is tens of microvolts).
        data += 15e-6 * burst * np.sin(2 * np.pi * 125.0 * t) * (1 + 0.1 * hf)
        r = quality(_src(data))
        assert r["types"]["eeg"]["muscle"] is not None
        assert r["flagged"][40] and any("muscle" in x for x in r["segment_reasons"][40])
        assert bad_label(r["segment_kinds"][40]) == "BAD_muscle"

    def test_a_jump_on_many_channels(self):
        data = _noise()
        at = int(30 * SFREQ)
        data[:4, at:at + 5] += 2e-3
        r = quality(_src(data))
        assert r["flagged"][15] and "jump" in r["segment_kinds"][15]
        assert bad_label(r["segment_kinds"][15]) == "BAD_jump"

    def test_a_clean_recording_flags_little(self):
        r = quality(_src(_noise(seed=5)))
        assert r["flagged"].sum() <= 1
        assert r["suggested_bads"] == []

    def test_neighbours_merge(self):
        r = {"segment_s": 2.0, "times": np.array([0.0, 2.0, 4.0, 6.0, 8.0]),
             "flagged": np.array([False, True, True, False, True])}
        assert flagged_segments(r) == [(2.0, 4.0), (8.0, 2.0)]


def test_too_short_or_nothing_to_check():
    with pytest.raises(ValueError):
        quality(_src(_noise()[:, :1000]))
    with pytest.raises(ValueError):
        quality(_src(_noise(2), types=["stim", "misc"]))


def _meg_eeg():
    """Magnetometers (~1e-13 T), gradiometers (~1e-11 T/m) and EEG
    (~1e-5 V) in one recording: units a hundred million apart."""
    mag = _noise(8, seed=2, scale=2e-13)
    grad = _noise(10, seed=3, scale=4e-12)
    eeg = _noise(8, seed=4, scale=10e-6)
    return np.vstack([mag, grad, eeg]), ["mag"] * 8 + ["grad"] * 10 + ["eeg"] * 8


class TestTypesNeverMix:
    def test_units_alone_flag_nothing(self):
        data, types = _meg_eeg()
        r = quality(_src(data, types))
        assert r["suggested_bads"] == []
        assert set(r["types"]) == {"mag", "grad", "eeg"}
        assert "MEG mag: 0 noisy" in r["summary"] and "EEG: 0 noisy" in r["summary"]

    def test_a_channel_is_judged_against_its_own_type(self):
        data, types = _meg_eeg()
        # A gradiometer with noise of its own, noisy among gradiometers.
        data[10] += np.random.default_rng(5).normal(0, 30e-12, data.shape[1])
        r = quality(_src(data, types))
        assert r["suggested_bads"] == ["E10"]
        assert [c["type"] for c in r["channels"] if c["reasons"]] == ["grad"]

    def test_a_segment_is_judged_per_type(self):
        data, types = _meg_eeg()
        burst = slice(int(50 * SFREQ), int(52 * SFREQ))
        data[8:12, burst] *= 8.0  # 4 of 10 gradiometers, 4 of 26 channels overall
        r = quality(_src(data, types))
        assert r["flagged"][25]
        assert r["segment_reasons"][25] == ["MEG grad: 40 % of channels off"]
        assert not r["types"]["eeg"]["flagged"][25] and not r["types"]["mag"]["flagged"][25]
        from bidsmgr.viz.compute.meeg_qc import tracks

        ids = [t["id"] for t in tracks(r, ["off"])]
        assert ids == ["off:mag", "off:grad", "off:eeg"]


class TestSettings:
    def test_thresholds_are_the_users(self):
        data = _noise()
        data[3] += np.random.default_rng(9).normal(0, 40e-6, data.shape[1])
        assert quality(_src(data))["suggested_bads"] == ["E03"]
        relaxed = MeegQcSettings(noisy_z=8.0, min_correlation=0.0)
        assert quality(_src(data), settings=relaxed)["suggested_bads"] == []

    def test_one_measure_alone(self):
        data = _noise()
        at = int(30 * SFREQ)
        data[:6, at:at + 5] += 2e-3
        only_std = quality(_src(data), settings=MeegQcSettings(use_ptp=False))
        only_ptp = quality(_src(data), settings=MeegQcSettings(use_std=False))
        assert only_ptp["flagged"][15]
        assert only_ptp["settings"]["use_std"] is False
        assert only_std["settings"]["use_ptp"] is False
        with pytest.raises(ValueError):
            quality(_src(data), settings=MeegQcSettings(use_std=False, use_ptp=False))

    def test_segment_length_and_muscle_off(self):
        r = quality(_src(_noise()), settings=MeegQcSettings(segment_s=4.0, muscle=False))
        assert r["segment_s"] == pytest.approx(4.0) and len(r["times"]) == 30
        assert r["types"]["eeg"]["muscle"] is None and not r["muscle_checked"]


class TestCorrelation:
    def test_a_loud_channel_that_follows_its_type_is_not_noisy(self):
        """A sensor near the heart or the room's field is loud with what the
        others also see: not a broken sensor (MNE's Maxwell check agrees)."""
        data = _noise()
        data[3] *= 8.0
        r = quality(_src(data))
        e03 = [c for c in r["channels"] if c["name"] == "E03"][0]
        assert e03["loud"] and e03["follows"] > 0.9 and e03["reasons"] == []
        level_only = quality(_src(data), settings=MeegQcSettings(min_correlation=0.0))
        assert level_only["suggested_bads"] == ["E03"]

    def test_a_channel_at_a_normal_level_that_follows_nothing(self):
        data = _noise()
        data[5] = np.random.default_rng(11).normal(0, data[5].std(), data.shape[1])
        r = quality(_src(data))
        assert {c["name"]: c["reasons"] for c in r["channels"]}["E05"] == ["uncorrelated"]
        assert r["suggested_bads"] == ["E05"]

    def test_the_rooms_field_is_projected_away(self):
        """An SSP projector stored with the recording is applied."""
        data = _noise()
        src = _src(data)
        vec = np.ones(16) / 4.0
        proj = mne.Projection(data=dict(nrow=1, ncol=16, row_names=None,
                                        col_names=src.ch_names, data=vec[None]),
                              kind=1, desc="room", active=False)
        src.raw.add_proj([proj])
        assert quality(src)["projected"]
        assert not quality(src, settings=MeegQcSettings(apply_proj=False))["projected"]


class TestTracksAndTypes:
    def test_qc_on_chosen_types_only(self):
        data, types = _meg_eeg()
        r = quality(_src(data, types), settings=MeegQcSettings(types=["grad"]))
        assert set(r["types"]) == {"grad"}
        assert {c["type"] for c in r["channels"]} == {"grad"}
        # A type this recording does not have: every type, not nothing.
        r = quality(_src(data, types), settings=MeegQcSettings(types=["seeg"]))
        assert set(r["types"]) == {"mag", "grad", "eeg"}

    def test_tracks_never_put_two_types_on_one_axis(self):
        from bidsmgr.viz.compute.meeg_qc import tracks

        data, types = _meg_eeg()
        r = quality(_src(data, types))
        made = tracks(r, ["off", "std", "map"], ["mag", "eeg"])
        assert [t["id"] for t in made] == ["off:mag", "off:eeg", "std:mag", "std:eeg",
                                           "map:mag", "map:eeg"]
        off = made[0]
        assert off["unit"] == "%" and off["rule"] == pytest.approx(20.0)
        assert off["x"][0] == pytest.approx(1.0), "segment centres, from the start"
        channel_map = made[-1]
        assert channel_map["kind"] == "image"
        assert channel_map["image"].shape == (8, len(r["times"]))
        assert channel_map["rows"][0] == "E18"


def _power_law(n_ch: int, exponent: float, seed: int) -> np.ndarray:
    """Noise whose power falls as 1/f^exponent (shaped in the frequency domain)."""
    n = int(SECONDS * SFREQ)
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.normal(0, 1, (n_ch, n)), axis=1)
    freqs = np.fft.rfftfreq(n, 1.0 / SFREQ)
    freqs[0] = freqs[1]
    out = np.fft.irfft(spectrum * freqs ** (-exponent / 2.0), n=n, axis=1)
    return 10e-6 * out / out.std()


class TestGaussianWindow:
    """D11: rectangular segments by default; Gaussian-weighted windows every
    half segment on request, so an event on an edge is not split in two."""

    def _edge_burst(self) -> np.ndarray:
        data = _noise()
        # Six times louder for 1 s centred on the edge between two segments.
        burst = slice(int(59.5 * SFREQ), int(60.5 * SFREQ))
        data[:, burst] *= 6.0
        return data

    def test_rectangular_by_default_on_a_grid_of_segments(self):
        r = quality(_src(_noise()))
        assert MeegQcSettings().window == "rectangular" and r["window"] == "rectangular"
        assert r["step_s"] == r["segment_s"] == pytest.approx(2.0)
        assert len(r["times"]) == 60

    def test_an_event_on_an_edge_is_split_by_segments_and_found_by_windows(self):
        level = MeegQcSettings(use_ptp=False)
        split = quality(_src(self._edge_burst()), settings=level)
        assert not split["flagged"].any(), "half in each segment, neither off"
        found = quality(_src(self._edge_burst()),
                        settings=MeegQcSettings(use_ptp=False, window="gaussian"))
        assert found["step_s"] == pytest.approx(1.0) and len(found["times"]) == 119
        centre = int(np.argmin(np.abs(np.asarray(found["times"]) + 1.0 - 60.0)))
        assert found["flagged"][centre], "the window centred on the edge"
        from bidsmgr.viz.compute.meeg_qc import flagged_segments

        spans = flagged_segments(found)
        assert len(spans) == 1 and spans[0][0] <= 59.5 and sum(spans[0]) >= 60.5, \
            "overlapping windows merged into one stretch"
        assert "windows flagged" in found["summary"]

    def test_the_plots_and_clicks_follow_the_windows(self):
        from bidsmgr.viz.compute.meeg_qc import tracks, window_at

        r = quality(_src(_noise()), settings=MeegQcSettings(window="gaussian"))
        made = {t["id"]: t for t in tracks(r, ["off", "map"])}
        x = made["off:eeg"]["x"]
        assert x[0] == pytest.approx(1.0) and np.allclose(np.diff(x), 1.0), \
            "a value at every window's centre"
        assert made["off:eeg"]["near"] == pytest.approx(0.5)
        assert made["map:eeg"]["image_x"] == pytest.approx((0.5, x[-1] + 0.5))
        assert window_at(r, 10.2) == pytest.approx((9.0, 11.0))
        assert window_at(r, 10.6) == pytest.approx((10.0, 12.0))
        assert window_at(quality(_src(_noise())), 10.6) == pytest.approx((10.0, 12.0)), \
            "rectangular: the segment it falls in"

    def test_weighted_level_with_a_gap(self):
        from bidsmgr.viz.compute.meeg_qc import _gaussian_weights, _weighted_std

        w = _gaussian_weights(200)
        assert w.sum() == pytest.approx(1.0) and w.argmax() in (99, 100)
        x = np.random.default_rng(0).normal(0, 2.0, (3, 4, 200))
        assert np.allclose(_weighted_std(x, w), 2.0, atol=0.4)
        x[0, 0, :50] = np.nan
        out = _weighted_std(x, w)
        assert np.isfinite(out).all() and out[0, 0] == pytest.approx(2.0, abs=0.6)
        x[1, 1] = np.nan
        assert np.isnan(_weighted_std(x, w)[1, 1]), "a window all in a gap has no level"

    def test_heart_and_blinks_at_the_windows(self):
        from tests.unit.test_heartbeats import _recording

        raw, _beats = _recording(72.0, eog=np.arange(3.0, SECONDS - 1, 4.0))
        src = SignalSource(path=Path("sub-01_task-x_meg.fif"), raw=raw, kind="meeg")
        r = quality(src, settings=MeegQcSettings(window="gaussian"))
        assert len(r["heart"]["rate"]) == len(r["times"]) == len(r["blinks"]["rate"])
        assert np.nanmedian(r["heart"]["rate"]) == pytest.approx(72.0, rel=0.08)


class TestSpectralSlope:
    def test_the_exponent_of_each_channel(self):
        data = np.vstack([_power_law(6, 1.0, 1), _power_law(2, 2.0, 2)])
        r = quality(_src(data))
        slope = {c["name"]: c["slope"] for c in r["channels"]}
        for name in ("E00", "E03", "E05"):
            assert slope[name] == pytest.approx(1.0, abs=0.15)
        for name in ("E06", "E07"):
            assert slope[name] == pytest.approx(2.0, abs=0.15)
        assert all(c["slope_r2"] > 0.8 for c in r["channels"])

    def test_measured_before_the_high_pass(self):
        """The high-pass that keeps drifts out of the levels would bend the
        spectrum's low end; the slope is read from the signal as recorded."""
        data = _power_law(4, 2.0, 3)
        r = quality(_src(data), settings=MeegQcSettings(highpass_hz=5.0))
        assert all(c["slope"] == pytest.approx(2.0, abs=0.15) for c in r["channels"])

    def test_line_noise_is_left_out_of_the_fit(self):
        clean = _power_law(4, 1.0, 4)
        t = np.arange(clean.shape[1]) / SFREQ
        hum = clean + 100e-6 * np.sin(2 * np.pi * 50.0 * t)
        wide = MeegQcSettings(slope_high_hz=100.0)

        def slopes(data, line_freq):
            r = quality(_src(data), line_freq=line_freq, settings=wide)
            return np.array([c["slope"] for c in r["channels"]])

        assert np.allclose(slopes(hum, 50.0), slopes(clean, 50.0), atol=1e-9), \
            "the line's bins are not in the fit"
        assert not np.allclose(slopes(hum, None), slopes(clean, None), atol=1e-3), \
            "they are when the line frequency is not known"

    def test_off(self):
        r = quality(_src(_noise()), settings=MeegQcSettings(slope=False))
        assert all(c["slope"] is None for c in r["channels"])

    def test_specparam_falls_back_to_the_line_and_says_so(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "specparam", None)
        monkeypatch.setitem(sys.modules, "fooof", None)
        r = quality(_src(_power_law(4, 1.0, 7)),
                    settings=MeegQcSettings(slope_method="specparam"))
        assert r["slope_method"] == "linear"
        assert "pip install specparam" in r["slope_note"]
        assert all(c["slope"] == pytest.approx(1.0, abs=0.15) for c in r["channels"])

    def test_specparam_is_not_pulled_by_a_rhythm(self):
        """An alpha rhythm pulls a straight line; specparam fits it as a peak."""
        from bidsmgr.viz.compute.meeg_qc import _spectral_model

        if _spectral_model() is None:
            pytest.skip("neither specparam nor fooof is installed")
        data = _power_law(4, 1.5, 8)
        t = np.arange(data.shape[1]) / SFREQ
        rng = np.random.default_rng(9)
        for row in data:
            row += 6e-6 * np.sin(2 * np.pi * (10.0 + 0.3 * rng.normal()) * t)
        line = quality(_src(data))
        fitted = quality(_src(data), settings=MeegQcSettings(slope_method="specparam"))
        assert fitted["slope_method"] == "specparam" and fitted["slope_note"] == ""
        assert all(c["slope"] == pytest.approx(1.5, abs=0.15) for c in fitted["channels"])
        assert all(c["slope_r2"] > 0.9 for c in fitted["channels"])
        assert all(abs(a["slope"] - 1.5) > abs(b["slope"] - 1.5)
                   for a, b in zip(line["channels"], fitted["channels"]))

    def test_the_same_with_overlapping_windows(self):
        """Each sample is read once for the slope, whatever the windows."""
        data = _power_law(3, 1.5, 6)
        a = [c["slope"] for c in quality(_src(data))["channels"]]
        b = [c["slope"] for c in quality(_src(data), settings=MeegQcSettings(
            window="gaussian"))["channels"]]
        assert np.allclose(a, b, atol=0.02)


class TestMegCorrelation:
    def _independent_grads(self) -> np.ndarray:
        """Planar gradiometers measure local gradients: at one level, but
        not following each other (MNE's Vectorview sample: 203 of 204 under
        0.6 after the projectors)."""
        n = int(SECONDS * SFREQ)
        return 4e-12 * np.random.default_rng(8).normal(0, 1, (12, n))

    def test_meg_channels_are_judged_by_level_alone(self):
        r = quality(_src(self._independent_grads(), ["grad"] * 12))
        assert r["suggested_bads"] == []
        assert all("uncorrelated" not in c["reasons"] for c in r["channels"])

    def test_unless_asked(self):
        r = quality(_src(self._independent_grads(), ["grad"] * 12),
                    settings=MeegQcSettings(correlation_meg=True))
        assert sum("uncorrelated" in c["reasons"] for c in r["channels"]) >= 10

    def test_a_loud_meg_channel_is_noisy_whatever_it_follows(self):
        data = self._independent_grads()
        data[4] += np.random.default_rng(9).normal(0, 30e-12, data.shape[1])
        r = quality(_src(data, ["grad"] * 12))
        assert r["suggested_bads"] == ["E04"]


class TestTheRecording:
    def _with_heart(self, ecg_regular: bool = True):
        from tests.unit.test_heartbeats import _recording

        raw, _beats = _recording(72.0, ecg="regular" if ecg_regular else "random",
                                 eog=np.arange(3.0, SECONDS - 1, 4.0))
        return SignalSource(path=Path("sub-01_task-x_meg.fif"), raw=raw, kind="meeg")

    def test_heart_and_blinks(self):
        r = quality(self._with_heart())
        assert r["heart"]["believed"] and r["heart"]["source"] == "ECG003"
        assert r["heart"]["rate_bpm"] == pytest.approx(72.0, rel=0.05)
        assert np.nanmedian(r["heart"]["rate"]) == pytest.approx(72.0, rel=0.08)
        assert r["blinks"]["per_minute"] == pytest.approx(14.5, abs=1.0)
        assert "Heart 72 bpm, from ECG003" in r["summary"]
        assert "blinks per minute" in r["summary"]
        assert all(c.get("cardiac") is not None for c in r["channels"])

    def test_no_heartbeat_is_said(self):
        r = quality(self._with_heart(ecg_regular=False),
                    settings=MeegQcSettings(heart=True))
        assert r["heart"]["source"] == "magnetometers"
        assert "ECG003 gives no steady rhythm" in r["summary"]

    def test_off(self):
        r = quality(self._with_heart(), settings=MeegQcSettings(heart=False))
        assert r["heart"] is None and r["blinks"] is None
        assert "Heart" not in r["summary"]

    def test_heart_and_blink_tracks(self):
        from bidsmgr.viz.compute.meeg_qc import tracks

        r = quality(self._with_heart())
        made = tracks(r, ["heart", "blinks", "off"])
        assert [t["id"] for t in made] == ["heart", "blinks", "off:mag"], \
            "one track each for the whole recording, before the per-type ones"
        heart, blink = made[0], made[1]
        assert heart["colour"] == "ecg" and heart["unit"] == "bpm"
        assert [t["explain"] for t in made] == ["plot.meeg.heart", "plot.meeg.blinks",
                                                "plot.meeg.off"]
        assert blink["colour"] == "eog" and blink["unit"] == "per minute"
        assert heart["ys"][0].shape == heart["x"].shape
        assert "72 bpm" in heart["summary"]
        eeg_only = quality(_src(_noise()))
        assert eeg_only["heart"] is None, "no ECG, no magnetometers: nowhere to look"
        assert "eart" not in eeg_only["summary"]
        assert tracks(eeg_only, ["heart", "blinks"]) == [], "nothing to draw without them"

    def test_beats_and_blinks_become_an_event_source(self):
        from bidsmgr.viz.compute.meeg_qc import qc_events
        from bidsmgr.viz.data.signal import QC_EVENTS, resampled

        src = self._with_heart()
        src.start_time = 100.0
        r = quality(src)
        events = qc_events(r)
        beats = [e for e in events if e.label == "heartbeat"]
        blinks = [e for e in events if e.label == "blink"]
        assert len(beats) == len(r["heart"]["beats"]) and len(blinks) == len(r["blinks"]["times"])
        assert [e.onset for e in events] == sorted(e.onset for e in events)
        from typing import get_args

        from bidsmgr.viz.scene import EventSource

        assert QC_EVENTS in get_args(EventSource), "a source the scene can hold"
        assert QC_EVENTS not in src.event_sources(), "nothing before QC has run"
        src.events_qc = events
        assert src.event_sources()[-1] == QC_EVENTS
        assert all(e not in src.events("auto") for e in src.events(QC_EVENTS)), \
            "never among the automatic events"
        shown = src.events(QC_EVENTS)
        assert shown[0].onset == pytest.approx(events[0].onset + 100.0), "in run time"
        assert resampled(src, 250.0).events_qc == events
        unbelieved = quality(self._with_heart(ecg_regular=False),
                             settings=MeegQcSettings(heart=True))
        unbelieved["heart"]["believed"] = False
        assert all(e.label == "blink" for e in qc_events(unbelieved)), \
            "beats nobody believes are not drawn"

    def test_maxfilter_log_beside_the_recording(self, tmp_path):
        from tests.unit.test_heartbeats import _recording

        raw, _beats = _recording(72.0, mags=8)
        raw.rename_channels({f"MEG{k:04d}": f"MEG{(k + 1) * 10 + 1:04d}" for k in range(8)})
        recording = tmp_path / "task_click.fif"
        recording.write_bytes(b"")
        (tmp_path / "notes.txt").write_text("not a log")
        (tmp_path / "task_click_tsss.txt").write_text(
            "Opened FIFF file /data/meg/task_click.fif\n"
            "Static bad channels (2): 11 31\n")
        src = SignalSource(path=recording, raw=raw, kind="meeg")
        r = quality(src)
        assert r["maxfilter_bads"] == ["MEG0011", "MEG0031"]
        marked = sorted(c["name"] for c in r["channels"] if c.get("maxfilter_bad"))
        assert marked == ["MEG0011", "MEG0031"]
        other = tmp_path / "task_rest_meg.fif"
        other.write_bytes(b"")
        assert quality(SignalSource(path=other, raw=raw, kind="meeg"))["maxfilter_bads"] is None, \
            "a log of another recording is not this one's"


class TestEmptyRoom:
    """The SNR of each MEG channel over the same channel in the empty room."""

    def _write(self, path, scale_signal: float, sfreq: float = SFREQ, noise: float = 1.0,
               seed: int = 0) -> Path:
        rng = np.random.default_rng(seed)
        n = int(60 * sfreq)
        data = noise * rng.normal(0, 1, (8, n))
        if scale_signal:
            shared = rng.normal(0, 1, (2, n))
            data += scale_signal * (rng.uniform(0.7, 1.0, (8, 2)) @ shared) / np.sqrt(1.4)
        info = mne.create_info([f"MEG{k:04d}" for k in range(8)], sfreq, "mag", verbose=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        mne.io.RawArray(1e-13 * data, info, verbose=False).save(str(path), verbose=False)
        return path

    def _qc(self, path, **settings):
        from bidsmgr.viz.data.signal import open_meeg

        return quality(open_meeg(path), settings=MeegQcSettings(**settings))

    def test_against_the_room_in_the_same_folder(self, tmp_path):
        rec = self._write(tmp_path / "task_rest_meg.fif", 3.0)
        self._write(tmp_path / "task_empty_meg.fif", 0.0, seed=1)
        r = self._qc(rec)
        room = r["empty_room"]
        assert room["name"] == "task_empty_meg.fif"
        assert room["how"] == "the empty-room recording in the same folder"
        assert room["median_db"]["mag"] == pytest.approx(10.0, abs=1.5), \
            "signal nine times the noise's power: 10 dB"
        assert all(c["snr_db"] == pytest.approx(10.0, abs=2.5) for c in r["channels"])
        assert "SNR against the empty room MEG mag 10\u00a0dB" in r["summary"]

    def test_a_room_at_another_sampling_rate(self, tmp_path):
        """Power DENSITY: white noise of the same density at half the rate
        reads the same."""
        rec = self._write(tmp_path / "task_rest_meg.fif", 3.0)
        self._write(tmp_path / "task_noise_meg.fif", 0.0, sfreq=SFREQ / 2, noise=np.sqrt(0.5),
                    seed=1)
        assert self._qc(rec)["empty_room"]["median_db"]["mag"] == pytest.approx(10.0, abs=1.5)

    def test_in_a_dataset_only_the_stated_link(self, tmp_path):
        import json

        (tmp_path / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.11.2"}')
        rec = self._write(tmp_path / "sub-01/meg/sub-01_task-rest_meg.fif", 3.0)
        self._write(tmp_path / "sub-01/meg/sub-01_task-noise_meg.fif", 0.0, seed=1)
        assert self._qc(rec)["empty_room"] is None, "no AssociatedEmptyRoom: none guessed"
        shared = "sub-emptyroom/ses-20261125/meg/sub-emptyroom_ses-20261125_task-noise_meg.fif"
        self._write(tmp_path / shared, 0.0, seed=2)
        sidecar = rec.with_name("sub-01_task-rest_meg.json")
        sidecar.write_text(json.dumps({"AssociatedEmptyRoom": "bids::" + shared}))
        room = self._qc(rec)["empty_room"]
        assert room["how"] == "AssociatedEmptyRoom"
        assert room["name"] == "sub-emptyroom_ses-20261125_task-noise_meg.fif"

    def test_an_empty_room_is_not_compared_with_itself(self, tmp_path):
        self._write(tmp_path / "task_rest_meg.fif", 3.0)
        room = self._write(tmp_path / "task_empty_meg.fif", 0.0, seed=1)
        assert self._qc(room)["empty_room"] is None

    def test_off(self, tmp_path):
        rec = self._write(tmp_path / "task_rest_meg.fif", 3.0)
        self._write(tmp_path / "task_empty_meg.fif", 0.0, seed=1)
        r = self._qc(rec, snr=False)
        assert r["empty_room"] is None and all("snr_db" not in c for c in r["channels"])

