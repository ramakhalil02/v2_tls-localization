"""Physics-based simulator of SWAP maps with known defects.

A map is built on the acquisition grid of an experimental map (time axis, frequency axis, late-time noise, background T1).
At every frequency the dominant defect is solved exactly in the single-excitation subspace of the qubit-TLS system with
Lindblad decay (a 4x4 linear system); further defects add their weak-coupling decay. Readout noise is Gaussian with the
measured dependence on the signal level. Not modelled: spectral diffusion, T1 fluctuations, flux-pulse distortion.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import lfilter

from .config import ACQUISITION, NOISE, NUISANCE, POPULATION

_G_NODES = np.array(POPULATION.g_nodes_khz, float) * 1e3
_N_CUM = np.array(POPULATION.n_cum_per_ghz, float)


def build_time_axis(n_coarse, t_max_us, dt_ns=ACQUISITION.fine_dt_ns, t_fine_end_us=ACQUISITION.fine_t_end_us):
    """Pulse durations in s: 4 ns steps from 8 ns to 2 us, then n_coarse geometric steps up to t_max."""
    n_fine = int(round(t_fine_end_us * 1e3 / dt_ns))
    fine = dt_ns * 1e-3 * np.arange(2, n_fine + 1)
    coarse = np.geomspace(t_fine_end_us, t_max_us, int(n_coarse) + 1)[1:]
    return np.concatenate([fine, coarse]) * 1e-6


def build_freq_axis(f0_ghz, span_mhz, n_freq):
    return f0_ghz * 1e9 + np.linspace(0.0, span_mhz * 1e6, int(n_freq))


def sample_population(span_hz, f0_hz, rng, hwhm_median_mhz=None):
    """Draw the defects of one map: frequency, splitting g, HWHM and energy-relaxation time. This is the ground truth."""
    p = POPULATION
    lc, lg = np.log(_N_CUM), np.log(_G_NODES)
    lc_min = np.interp(np.log(p.g_min_khz * 1e3), lg, lc)
    n = rng.poisson(np.exp(lc_min) * span_hz / 1e9)
    u = rng.uniform(0.0, 1.0, n)
    g = np.exp(np.interp(-(lc_min + np.log(u)), -lc, lg))            # P(G > g) = N(>g) / N(>g_min)
    median = p.hwhm_median_mhz if hwhm_median_mhz is None else hwhm_median_mhz
    hw = np.clip(median * np.exp(p.hwhm_sigma_ln * rng.standard_normal(n)), *p.hwhm_clip_mhz) * 1e6
    t1 = np.clip(p.tls_t1_median_us * np.exp(p.tls_t1_sigma_ln * rng.standard_normal(n)), *p.tls_t1_clip_us) * 1e-6
    return dict(f=f0_hz + rng.uniform(0.0, span_hz, n), g=g, hwhm=hw, t1_tls=t1)


def _smooth_field(n, corr, rng):
    x = gaussian_filter(rng.standard_normal(n), corr, mode="reflect")
    return (x - x.mean()) / x.std()


def simulate_map(freqs, t_s, tls, T1_in_us, noise_late_sigma, amp_mod_sd, seed, noisy=True, coherent=True,
                 col_jitter=None, amp=None, offset=None, band_amp=None):
    """Simulate one map. Returns dict(Z, Z_clean, truth, freqs, t_s, t_us).

    amp_mod_sd   standard deviation of the early-time column-to-column amplitude structure (0: scenario A)
    coherent     False keeps the same extra decay rate but removes the oscillations (control for strongly coupled defects)
    The keyword overrides are for validation only.
    """
    nu = NUISANCE
    col_jitter = nu.col_jitter if col_jitter is None else col_jitter
    amp = nu.amp if amp is None else amp
    offset = nu.offset if offset is None else offset
    band_amp = nu.band_amp if band_amp is None else band_amp
    rng = np.random.default_rng(seed)
    n_f = len(freqs)
    s = _smooth_field(n_f, 30, rng)
    gq = 1.0 / (T1_in_us * 1e-6 * np.exp(band_amp * s))                       # qubit decay rate (1/s)
    if col_jitter > 0:
        gq = gq * np.exp(col_jitter * rng.standard_normal(n_f))
    A_f = np.full(n_f, amp)
    if amp_mod_sd > 0:                                                       # early-time amplitude structure (left-skewed AR(1))
        u = lfilter([np.sqrt(1 - nu.ar_phi ** 2)], [1, -nu.ar_phi], rng.standard_normal(n_f + 200))[200:]
        u = (u - u.mean()) / u.std()
        dd = np.exp(0.25 * u)
        A_f = amp - amp_mod_sd * (dd - np.median(dd)) / dd.std()
    nk = len(tls["f"])
    J = np.pi * tls["g"]                       # half the coupling in angular units
    Gc = 2 * np.pi * tls["hwhm"]               # decoherence rate of the defect
    gt = 1.0 / tls["t1_tls"]
    Gc = np.maximum(Gc, 0.5 * (gq.mean() + gt))
    D = 2 * np.pi * (freqs[:, None] - tls["f"][None, :])
    if nk:
        S = J[None, :] ** 2 / (D ** 2 + Gc[None, :] ** 2)
        main = np.argmax(S, axis=1)
        ar = np.arange(n_f)
        purcell = 2 * J[None, :] ** 2 * Gc[None, :] / (D ** 2 + Gc[None, :] ** 2)
        gq_eff = gq + purcell.sum(axis=1) - purcell[ar, main]
        Jm, Gcm, gtm, Dm = J[main], Gc[main], gt[main], D[ar, main]
    else:
        gq_eff, Jm, Gcm, gtm, Dm = gq, np.zeros(n_f), np.full(n_f, 1e6), np.full(n_f, 1e5), np.zeros(n_f)
    if coherent:
        M = np.zeros((n_f, 4, 4))
        M[:, 0, 0] = -gq_eff; M[:, 0, 3] = -2 * Jm
        M[:, 1, 1] = -gtm;    M[:, 1, 3] = 2 * Jm
        M[:, 2, 2] = -Gcm;    M[:, 2, 3] = Dm
        M[:, 3, 0] = Jm; M[:, 3, 1] = -Jm; M[:, 3, 2] = -Dm; M[:, 3, 3] = -Gcm
        w, V = np.linalg.eig(M)
        v0 = np.zeros((n_f, 4), complex)
        v0[:, 0] = 1
        c = np.linalg.solve(V, v0[:, :, None])[:, :, 0]
        x = np.real(np.einsum("fk,fk,fkt->ft", V[:, 0, :], c, np.exp(w[:, :, None] * t_s[None, None, :]))).T
    else:
        x = np.exp(-t_s[:, None] * (gq_eff + 2 * Jm ** 2 * Gcm / (Dm ** 2 + Gcm ** 2))[None, :])
    Zc = A_f[None, :] * x + offset
    Z = Zc
    if noisy:
        lev, sig = np.array(NOISE.levels), np.array(NOISE.sigma)
        Z = Zc + np.interp(Zc, lev, sig) * (noise_late_sigma / sig[NOISE.ref_index]) * rng.standard_normal(Zc.shape)
    truth = dict(f_hz=tls["f"], g_hz=tls["g"], hwhm_hz=tls["hwhm"], I_true=np.pi ** 2 * tls["g"] ** 2,
                 oscillatory=(np.pi * tls["g"] > Gc / 2) if nk else np.array([], bool))
    return dict(Z=Z, Z_clean=Zc, freqs=freqs, t_s=t_s, t_us=t_s * 1e6, truth=truth)


def make_record(grid, amp_mod_sd, seed, noisy=True, tls=None, coherent=True, noise_mult=1.0, hwhm_median_mhz=None, defect_free=False):
    """One synthetic record on the acquisition grid `grid` (a row of the grid table, see benchmark.load_grids).
    The same seed and tls give the noise-free and the noisy twin of one map."""
    t_s = build_time_axis(grid.n_coarse, grid.t_max_us)
    fr = build_freq_axis(grid.f0_GHz, grid.span_MHz, grid.n_freq)
    if defect_free:
        tls = dict(f=np.array([]), g=np.array([]), hwhm=np.array([]), t1_tls=np.array([]))
    elif tls is None:
        tls = sample_population(fr[-1] - fr[0], fr[0], np.random.default_rng(seed), hwhm_median_mhz)
    rec = simulate_map(fr, t_s, tls, grid.T1_in_us, grid.noise_late_sigma * noise_mult, amp_mod_sd, seed + 7, noisy=noisy, coherent=coherent)
    rec.update(grid_id=grid.grid_id, f0=fr[0], span=fr[-1] - fr[0])
    return rec
