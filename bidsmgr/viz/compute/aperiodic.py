"""The aperiodic (1/f) part of a power spectrum, per channel (round 3 of the
sensor maps, request 7): what the QC's "Aperiodic exponent" measures, shown
on the spectrum it is measured from. Qt-free.

Two methods, the QC's own (``MeegQcSettings.slope_method``):

* ``linear``: a least-squares line through log10 power against log10
  frequency inside the fit range, the bins within 2 Hz of the line frequency
  and its harmonics left out. Power ~ 10^offset / f^exponent, so the
  exponent is minus the slope (Gao, Peterson and Voytek 2017).
* ``specparam``: specparam's model (Donoghue et al. 2020), the aperiodic
  part fitted apart from the rhythmic peaks, which a straight line is pulled
  by; fooof (its predecessor) when specparam is not installed. Neither is a
  dependency: without them the straight line is used and the result says so.

The fit's curves are returned in log10 power on the frequencies of the fit
range, for drawing over the spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

#: Bins this close to the line frequency or a harmonic are left out (Hz).
LINE_HALF_WIDTH = 2.0


@dataclass(frozen=True, eq=False)
class AperiodicFit:
    """Per channel, the aperiodic fit of its spectrum."""

    names: tuple[str, ...]
    types: tuple[str, ...]
    #: The fit range (Hz) and the method used (``linear`` or ``specparam``).
    low: float
    high: float
    method: str
    exponent: np.ndarray                       # (n,)
    offset: np.ndarray                         # (n,) log10 power at 1 Hz
    r2: np.ndarray                             # (n,)
    #: The frequencies of the fit range, and the fitted aperiodic curve on
    #: them (log10 power), per channel.
    freqs: np.ndarray                          # (k,)
    aperiodic: np.ndarray                      # (n, k)
    #: specparam's whole model (aperiodic part plus peaks), log10 power;
    #: None for the straight line.
    model: Optional[np.ndarray] = None         # (n, k)
    #: specparam's peaks per channel: (centre Hz, height over the aperiodic
    #: part in log10 power, bandwidth Hz).
    peaks: list = field(default_factory=list)
    #: Why the method asked for was not used ("" when it was).
    note: str = ""
    #: The line frequencies left out of the fit (Hz).
    left_out: tuple[float, ...] = ()

    def summary(self, ch_type: str) -> dict:
        """The type's median exponent, its interquartile range and the
        median R squared, over the channels with a fit."""
        keep = np.array([t == ch_type for t in self.types]) & np.isfinite(self.exponent)
        if not keep.any():
            return {}
        e = self.exponent[keep]
        q1, med, q3 = np.percentile(e, [25, 50, 75])
        return {"n": int(keep.sum()), "median": float(med), "q1": float(q1), "q3": float(q3),
                "r2": float(np.nanmedian(self.r2[keep]))}


def fit_range(freqs, low: float, high: float, line_freq: Optional[float]) -> tuple:
    """The bins inside ``[low, high]`` and, of those, the ones the fit uses
    (the line frequency and its harmonics left out)."""
    f = np.asarray(freqs, dtype=float)
    band = (f >= low) & (f <= high) & (f > 0)
    used = band.copy()
    lines: list[float] = []
    if line_freq:
        k = 1
        while k * float(line_freq) <= high + LINE_HALF_WIDTH:
            centre = k * float(line_freq)
            if centre >= low - LINE_HALF_WIDTH:
                lines.append(centre)
            used &= np.abs(f - centre) > LINE_HALF_WIDTH
            k += 1
    return band, used, tuple(lines)


def fit(freqs, power, names, types, *, low: float, high: float,
        line_freq: Optional[float] = None, method: str = "linear") -> AperiodicFit:
    """The aperiodic fit of each row of ``power`` (channels by ``freqs``)."""
    f = np.asarray(freqs, dtype=float)
    p = np.atleast_2d(np.asarray(power, dtype=float))
    band, used, lines = fit_range(f, low, high, line_freq)
    n = p.shape[0]
    fb = f[band]
    nan = np.full(n, np.nan)
    if used.sum() < 4:
        return AperiodicFit(tuple(names), tuple(types), low, high, "linear", nan, nan.copy(),
                            nan.copy(), fb, np.full((n, fb.size), np.nan),
                            note="too few frequencies in the fit range", left_out=lines)
    note = ""
    if method == "specparam":
        found = _spectral_model()
        if found is None:
            note = ("specparam is not installed, so the straight-line fit is shown "
                    "(pip install specparam)")
        else:
            out = _specparam(f, p, band, used, lines, found, low, high, names, types)
            if out is not None:
                return out
            note = "specparam could not fit these spectra, so the straight line is shown"
    x = np.log10(f[used])
    y = np.log10(np.maximum(p[:, used], 1e-300))
    xc = x - x.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    intercept = y.mean(axis=1) - slope * x.mean()
    fitted = intercept[:, None] + slope[:, None] * x[None, :]
    residual = ((y - fitted) ** 2).sum(axis=1)
    total = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1.0 - residual / total
    curve = intercept[:, None] + slope[:, None] * np.log10(fb)[None, :]
    return AperiodicFit(tuple(names), tuple(types), low, high, "linear", -slope, intercept, r2,
                        fb, curve, note=note, left_out=lines)


def _spectral_model():
    """specparam's model class, else fooof's (its predecessor, the same
    model), else None: as the QC finds it."""
    from .meeg_qc import _spectral_model as found

    return found()


def _specparam(f, p, band, used, lines, found, low, high, names, types) -> Optional[AperiodicFit]:
    """specparam's fit of each channel: the aperiodic part, the peaks, the
    whole model; line-frequency bins bridged in log power (a mains peak is
    not the brain's)."""
    make, read = found
    fb = f[band]
    logs = np.log10(np.maximum(p[:, band], 1e-300))
    keep = used[band]
    if (~keep).any():
        for row in logs:
            row[~keep] = np.interp(fb[~keep], fb[keep], row[keep])
    n = p.shape[0]
    exponent, offset, r2 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    aperiodic = np.full((n, fb.size), np.nan)
    model = np.full((n, fb.size), np.nan)
    peaks: list = []
    fitted_any = False
    for k, row in enumerate(logs):
        m = make()
        try:
            m.fit(fb, 10.0 ** row, [low, high])
            exponent[k], r2[k] = read(m)
        except Exception:  # noqa: BLE001 - a channel the model cannot fit stays empty
            peaks.append([])
            continue
        fitted_any = True
        offset[k] = _offset(m)
        aperiodic[k] = offset[k] - exponent[k] * np.log10(fb)
        mine = _peaks(m)
        peaks.append(mine)
        curve = aperiodic[k].copy()
        for centre, height, width in mine:
            sd = max(width / 2.0, 1e-6)
            curve += height * np.exp(-((fb - centre) ** 2) / (2.0 * sd * sd))
        model[k] = curve
    if not fitted_any:
        return None
    return AperiodicFit(tuple(names), tuple(types), low, high, "specparam", exponent, offset, r2,
                        fb, aperiodic, model=model, peaks=peaks, left_out=lines)


def _offset(model) -> float:
    for args in (("aperiodic", "offset"), ("aperiodic_params", "offset")):
        try:
            return float(model.get_params(*args))
        except Exception:  # noqa: BLE001 - the other library's spelling
            continue
    return float("nan")


def _peaks(model) -> list:
    for args in (("peak",), ("peak_params",)):
        try:
            rows = np.atleast_2d(np.asarray(model.get_params(*args), dtype=float))
            return [tuple(float(v) for v in r[:3]) for r in rows if np.all(np.isfinite(r[:3]))]
        except Exception:  # noqa: BLE001 - no peaks, or the other library's spelling
            continue
    return []


__all__ = ["AperiodicFit", "LINE_HALF_WIDTH", "fit", "fit_range"]
