"""Loss strength of a detection: Lorentzian fit to the excess-relaxation curve.

I_TLS = pi * A * gamma  (Hz^2) is the area of a Lorentzian of peak A (s^-1) and half-width gamma (Hz). In the weak-coupling limit
I_TLS = pi^2 g^2. Both detectors are quantified on the SAME curve (the 1D-DRF excess rate), so the strengths of a matched pair
are not independent. See docs/methods.md for where the estimate is reliable.
"""
import numpy as np
from scipy.optimize import curve_fit

from .config import STRENGTH


def lorentzian(f, a, f0, gam):
    return a / (1.0 + ((f - f0) / gam) ** 2)


def channel_edges(x):
    m = (x[1:] + x[:-1]) / 2
    return np.concatenate([[x[0] - (m[0] - x[0])], m, [x[-1] + (x[-1] - m[-1])]])


def span_loss_khz(excess, freqs):
    """Span-integrated loss: sum of the excess rate over the channels, divided by the tuning range (result in kHz)."""
    span = freqs[-1] - freqs[0]
    return float(np.sum(excess * np.diff(channel_edges(freqs))) / span / 1e3)


def fit_lorentzian(freqs, curve, f_guess, sigma=None, half_window=STRENGTH.half_window, significance_at="fit"):
    """Lorentzian fit around a detection (+- half_window channels).

    Returns dict(I, A, hw, f0, sig). `sig` is the significance flag A >= sigma_local, where sigma_local is `sigma` interpolated at
    the fitted centre (significance_at='fit') or at the detection (significance_at='detection'). The analysis behind the paper used
    'fit' for 1D-DRF and 'detection' for 2D-CV (see "Known limitations" in docs/methods.md).
    """
    step = np.median(np.diff(freqs))
    idx = int(np.clip(np.searchsorted(freqs, f_guess), 0, len(freqs) - 1))
    lo, hi = max(0, idx - half_window), min(len(freqs), idx + half_window + 1)
    bad = dict(I=np.nan, A=np.nan, hw=np.nan, f0=np.nan, sig=False)
    if hi - lo < 4:
        return bad
    try:
        p, _ = curve_fit(lorentzian, freqs[lo:hi], curve[lo:hi], p0=[max(float(curve[idx]), 1e-6), f_guess, 3 * step],
                         bounds=([0, freqs.min(), 0], [np.inf, freqs.max(), freqs.max() - freqs.min()]), maxfev=2000)
    except Exception:
        return bad
    out = dict(I=float(np.pi * p[0] * p[2]), A=float(p[0]), hw=float(p[2]), f0=float(p[1]), sig=False)
    if sigma is not None:
        at = p[1] if significance_at == "fit" else f_guess
        out["sig"] = bool(np.isfinite(p[0]) and p[0] >= float(np.interp(at, freqs, sigma)))
    return out


def fit_score_calibration(score, true_strength, n_bins=8):
    """Monotone calibration from the integrated rate S (Hz^2) of a 2D-CV run to the strength pi^2 g^2 (Hz^2), from simulation: the median
    of log10(true strength) in quantile bins of log10(S), made non-decreasing. Returns a dict that can be stored as JSON.
    The curve is flat above its last node: S stops growing near I = 1e12 Hz^2 (g about 340 kHz), stronger defects are underestimated."""
    lx, ly = np.log10(score), np.log10(true_strength)
    q = np.quantile(lx, np.linspace(0, 1, n_bins + 1))
    nodes, medians = [], []
    for a, b in zip(q[:-1], q[1:]):
        m = (lx >= a) & (lx <= b)
        nodes.append(float(np.median(lx[m])))
        medians.append(float(np.median(ly[m])))
    return dict(log10_score=nodes, log10_strength=[float(v) for v in np.maximum.accumulate(medians)])


def apply_score_calibration(score, calibration):
    """Strength (Hz^2) of 2D-CV runs with integrated rate `score` (Hz^2)."""
    return 10 ** np.interp(np.log10(np.maximum(score, 1e3)), calibration["log10_score"], calibration["log10_strength"])
