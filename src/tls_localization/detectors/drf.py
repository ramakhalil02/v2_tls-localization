"""1D decay-rate fitting (1D-DRF).

Every frequency channel is fitted with a single exponential, P(t) = A exp(-t/tau); Gamma_1 = 1/tau. A baseline (rolling low
percentile) and a local noise level (rolling median absolute deviation) turn Gamma_1(f) into an excess rate
    Gamma_TLS(f) = max(Gamma_1 - baseline - k sigma, 0),
and every contiguous run of Gamma_TLS > 0 is one detection, located at the maximum of the run.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from ..config import DRF
from ._peaks import peak_positions, runs


def fit_exp_decay(t_s, signal, t_min=50e-9):
    """Single exponential without offset. Returns (tau, amplitude, converged)."""
    m = t_s >= t_min
    t_fit, s_fit = t_s[m], signal[m]
    if len(t_fit) < 5 or np.all(s_fit < 0.01):
        return np.nan, np.nan, False
    early = s_fit[t_fit <= 2e-6]
    a0 = float(np.mean(early)) if len(early) else float(s_fit[0])
    a0 = np.clip(a0, 0.1, 10.0)
    try:
        p, _ = curve_fit(lambda t, a, tau: a * np.exp(-t / tau), t_fit, s_fit, p0=[a0, 40e-6],
                         bounds=([0.1, 0.0], [10.0, 1.0]), maxfev=5000)
        return p[1], p[0], True
    except Exception:
        return np.nan, np.nan, False


def decay_rate_curve(record):
    """Gamma_1(f) in s^-1 from per-channel fits; channels whose fit fails are interpolated."""
    Z, t_s = record["Z"], record["t_s"]
    G = np.full(Z.shape[1], np.nan)
    for i in range(Z.shape[1]):
        tau, _, ok = fit_exp_decay(t_s, np.asarray(Z[:, i], float))
        if ok and tau > 0:
            G[i] = 1.0 / tau
    bad = ~np.isfinite(G)
    if bad.any() and (~bad).any():
        G[bad] = np.interp(np.where(bad)[0], np.where(~bad)[0], G[~bad])
    return G


def drf_background(G, window=DRF.rolling_window, quantile=DRF.baseline_quantile):
    """Baseline (rolling quantile) and local noise (rolling MAD of the residual), both in s^-1."""
    s = pd.Series(G)
    base = s.rolling(window, center=True, min_periods=window // 3).quantile(quantile)
    resid = s - base
    mad = (resid - resid.rolling(window, center=True, min_periods=window // 3).median()).abs()
    return base, 1.4826 * mad.rolling(window, center=True, min_periods=window // 3).median()


def detect_drf(G, freqs, k=DRF.k, base=None, sigma=None):
    """Detections of 1D-DRF. Returns (frequencies of the detections, excess-rate curve Gamma_TLS)."""
    if base is None or sigma is None:
        base, sigma = drf_background(G)
    bg = (base + k * sigma).ffill().bfill().to_numpy()
    excess = np.maximum(G - bg, 0.0)
    return freqs[peak_positions(runs(excess > 0), excess)], excess
