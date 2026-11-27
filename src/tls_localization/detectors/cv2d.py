"""2D computer-vision detector: weighted temporal persistence of the population residual.

For every time t the background of a frequency channel is the median over its spectral neighbours (defects are narrow, the
background varies slowly). The residual R = B - Z of a channel with an excess decay rate Gamma and a free amplitude offset a is
    R(t) ~ a B(t) + Gamma t B(t).
Weighted least squares over all rows (weights 1/s(t)^2, s the noise of row t) gives Gamma_hat(f) with its uncertainty; the offset a
is profiled out, so column-to-column amplitude differences (the early-time structure) cannot be mistaken for decay.
A channel is a detection if z = Gamma_hat / sigma exceeds a per-map permutation cut and Gamma_hat exceeds a floor in physical units.
No smoothing along the (non-uniform) time axis is used.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from ..config import CV2D
from ._peaks import localise, runs


@dataclass
class Cv2dResult:
    z: np.ndarray            # significance of the excess rate, per channel
    rate: np.ndarray         # estimated excess decay rate Gamma_hat (s^-1), per channel
    rate_sigma: np.ndarray   # its uncertainty
    background: np.ndarray   # B(t, f)
    residual: np.ndarray     # R(t, f) = B - Z (positive where the population is below the background)
    row_noise: np.ndarray    # s(t)
    weight: np.ndarray       # profiled weights, w = tB - B <B, tB> / <B, B>
    norm: np.ndarray         # <w, w>


def weighted_persistence(Z, t_s, window=CV2D.window):
    """Excess decay rate and its significance for every channel of a map Z(t, f) sampled at times t_s (s)."""
    B = median_filter(Z, size=(1, window), mode="reflect")
    R = B - Z
    s = np.maximum(1.4826 * np.median(np.abs(R - np.median(R, axis=1, keepdims=True)), axis=1), 1e-3)
    W = t_s[:, None] * np.clip(B, 0, None)
    om = 1.0 / s[:, None] ** 2
    Bc = np.clip(B, 0, None)
    bb = (om * Bc * Bc).sum(0)
    bw = (om * Bc * W).sum(0)
    Wp = W - Bc * (bw / np.maximum(bb, 1e-12))
    den = np.maximum((om * Wp * Wp).sum(0), 1e-12)
    num = (om * Wp * R).sum(0)
    return Cv2dResult(z=num / np.sqrt(den), rate=num / den, rate_sigma=1 / np.sqrt(den), background=B, residual=R, row_noise=s, weight=Wp, norm=den)


def run_scores(result, regions, freqs):
    """Integrated excess rate of every run, S = sum of Gamma_hat over the channels of the run times the channel spacing (Hz^2, the units
    of I_TLS = pi^2 g^2). It is estimated by the 2D detector alone and does not use the 1D excess-rate curve."""
    step = float(np.median(np.diff(freqs)))
    return np.array([result.rate[a:b + 1].sum() * step for a, b in regions], dtype=float)


def permutation_cut(result, rng, n_permutations=CV2D.n_permutations, alpha=CV2D.alpha):
    """Per-map significance cut: the residual is shuffled across channels within each row (this keeps the noise of every row and
    destroys the persistence of a channel); the cut is the (1 - alpha) quantile of max_f z over the shuffles."""
    om = 1.0 / result.row_noise[:, None] ** 2
    mx = []
    for _ in range(n_permutations):
        Rp = np.take_along_axis(result.residual, np.argsort(rng.random(result.residual.shape), axis=1), axis=1)
        mx.append(((om * result.weight * Rp).sum(0) / np.sqrt(result.norm)).max())
    return float(np.quantile(mx, 1 - alpha))


def detect_cv2d(record, rng, window=CV2D.window, floor_rate=CV2D.floor_rate, alpha=CV2D.alpha, n_permutations=CV2D.n_permutations,
                localisation=CV2D.localisation):
    """Detections of the 2D detector: one per contiguous run above the cut, placed at the middle of the run (or at the maximum of z).
    Returns (frequencies, Cv2dResult, significance cut)."""
    res = weighted_persistence(record["Z"], record["t_s"], window)
    cut = permutation_cut(res, rng, n_permutations, alpha)
    mask = (res.z > cut) & (res.rate >= floor_rate)
    return localise(runs(mask), res.z, record["freqs"], localisation), res, cut
