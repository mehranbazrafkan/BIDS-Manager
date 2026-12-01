"""The aperiodic (1/f) fit shown in the spectrum window (sensor maps round
3, request 7; ``viz/compute/aperiodic``): a known power law is recovered;
the line frequency and its harmonics are left out (and would bias the fit if
they were not); specparam's path reads its exponent, offset and peaks and
draws the model; without specparam the straight line is used and says so."""

from __future__ import annotations

import numpy as np
import pytest

from bidsmgr.viz.compute import aperiodic

FREQS = np.arange(0.0, 100.25, 0.25)


def _power(exponent: float, offset: float = 1.0, *, line: float | None = 50.0) -> np.ndarray:
    """A power law, 10^offset / f^exponent, with mains at ``line`` and its
    harmonics a hundred times the background."""
    f = np.where(FREQS > 0, FREQS, 1.0)
    p = 10.0 ** offset / f ** exponent
    if line:
        for k in (1, 2):
            p[np.abs(FREQS - k * line) < 1.0] *= 100.0
    return p


def test_a_power_law_is_recovered_with_the_line_left_out() -> None:
    power = np.vstack([_power(1.7), _power(2.2, 0.5)])
    out = aperiodic.fit(FREQS, power, ["A", "B"], ["mag", "mag"], low=2.0, high=99.0,
                        line_freq=50.0)
    assert out.method == "linear" and out.note == ""
    np.testing.assert_allclose(out.exponent, [1.7, 2.2], atol=1e-9)
    np.testing.assert_allclose(out.offset, [1.0, 0.5], atol=1e-9)
    np.testing.assert_allclose(out.r2, [1.0, 1.0], atol=1e-9)
    assert out.left_out == (50.0, 100.0), \
        "100 Hz is past the range, but its 2 Hz either side reaches into it"
    assert out.freqs.min() >= 2.0 and out.freqs.max() <= 99.0
    # The fitted curve is the power law itself, line bins included.
    clean = np.log10(_power(1.7, line=None))[(FREQS >= 2.0) & (FREQS <= 99.0)]
    np.testing.assert_allclose(out.aperiodic[0], clean, atol=1e-9)
    # Left in, the mains peak pulls the line: the exclusion matters.
    biased = aperiodic.fit(FREQS, power, ["A", "B"], ["mag", "mag"], low=2.0, high=99.0)
    assert abs(biased.exponent[0] - 1.7) > 0.01


def test_the_line_range_and_its_harmonics() -> None:
    band, used, lines = aperiodic.fit_range(FREQS, 1.0, 100.0, 50.0)
    assert lines == (50.0, 100.0)
    assert not used[np.abs(FREQS - 50.0) <= aperiodic.LINE_HALF_WIDTH].any()
    assert not used[np.abs(FREQS - 100.0) <= aperiodic.LINE_HALF_WIDTH].any()
    assert band[np.abs(FREQS - 50.0) <= aperiodic.LINE_HALF_WIDTH].all(), \
        "left out of the fit, still in the range drawn"
    _band, _used, none = aperiodic.fit_range(FREQS, 1.0, 40.0, 50.0)
    assert none == (), "a line past the range is not said"


def test_a_type_summary() -> None:
    power = np.vstack([_power(e) for e in (1.0, 1.5, 2.0, 3.0)])
    out = aperiodic.fit(FREQS, power, list("abcd"), ["mag", "mag", "mag", "grad"],
                        low=2.0, high=45.0)
    mag = out.summary("mag")
    assert mag["n"] == 3 and mag["median"] == pytest.approx(1.5)
    assert mag["q1"] == pytest.approx(1.25) and mag["q3"] == pytest.approx(1.75)
    assert out.summary("grad")["median"] == pytest.approx(3.0)
    assert out.summary("eeg") == {}


def test_too_few_frequencies_say_so() -> None:
    out = aperiodic.fit(FREQS, _power(1.0)[None], ["A"], ["eeg"], low=10.0, high=10.5)
    assert np.isnan(out.exponent).all() and "too few" in out.note


def test_without_specparam_the_line_is_used_and_said(monkeypatch) -> None:
    monkeypatch.setattr(aperiodic, "_spectral_model", lambda: None)
    out = aperiodic.fit(FREQS, _power(1.7)[None], ["A"], ["mag"], low=2.0, high=45.0,
                        line_freq=50.0, method="specparam")
    assert out.method == "linear" and "not installed" in out.note
    assert out.exponent[0] == pytest.approx(1.7)


class _Model:
    """specparam's interface, enough of it: a line through log power and
    one peak at 10 Hz."""

    fail = False

    def fit(self, freqs, power, _range) -> None:
        if _Model.fail and power[0] > 1e3:
            raise RuntimeError("cannot fit")
        slope, intercept = np.polyfit(np.log10(freqs), np.log10(power), 1)
        self.exponent, self.offset = -slope, intercept

    def get_params(self, *what):
        if what == ("aperiodic", "offset"):
            return self.offset
        if what == ("peak",):
            return [[10.0, 0.3, 2.0]]
        raise ValueError(what)


def test_specparams_model_and_peaks_are_drawn(monkeypatch) -> None:
    monkeypatch.setattr(aperiodic, "_spectral_model",
                        lambda: (_Model, lambda m: (m.exponent, 0.97)))
    _Model.fail = False
    power = np.vstack([_power(1.7), _power(1.2, 4.0)])
    out = aperiodic.fit(FREQS, power, ["A", "B"], ["mag", "mag"], low=2.0, high=45.0,
                        line_freq=50.0, method="specparam")
    assert out.method == "specparam" and out.note == ""
    np.testing.assert_allclose(out.exponent, [1.7, 1.2], atol=1e-6)
    np.testing.assert_allclose(out.r2, [0.97, 0.97])
    assert out.peaks[0] == [(10.0, 0.3, 2.0)]
    at10 = int(np.argmin(np.abs(out.freqs - 10.0)))
    assert out.model[0, at10] - out.aperiodic[0, at10] == pytest.approx(0.3), \
        "the model is the aperiodic part plus its peaks"
    # A channel the model cannot fit stays empty; the others are fitted.
    _Model.fail = True
    out = aperiodic.fit(FREQS, power, ["A", "B"], ["mag", "mag"], low=2.0, high=45.0,
                        method="specparam")
    assert np.isfinite(out.exponent[0]) and np.isnan(out.exponent[1])
    assert out.peaks[1] == []
    _Model.fail = False
