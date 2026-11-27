"""Why does 2D-CV miss strongly coupled and weak defects?  Diagnostic on simulated maps (development grids)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from tls_localization.benchmark import load_grids, simulate, split_grids
from tls_localization.config import CV2D, SCENARIOS, SEED_OFFSET, STRONG_DEFECT_SEED
from tls_localization.detectors import permutation_cut, weighted_persistence
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map

dev, held = split_grids(load_grids()); pd.set_option("display.width", 200)
FLOOR = CV2D.floor_rate

def unprofiled_rate(Z, t):
    """Linear estimate WITHOUT the free amplitude (the earlier matched filter)."""
    from scipy.ndimage import median_filter
    B = median_filter(Z, size=(1, CV2D.window), mode="reflect"); R = B - Z
    s = np.maximum(1.4826 * np.median(np.abs(R - np.median(R, axis=1, keepdims=True)), axis=1), 1e-3); W = t[:, None] * np.clip(B, 0, None); om = 1 / s[:, None] ** 2
    return (om * W * R).sum(0) / (om * W * W).sum(0)

# ---------- D1: strongly coupled defects (same defects as benchmark.strong_defect_test, oscillating case)
g = dev.iloc[7]; t_s = build_time_axis(g.n_coarse, g.t_max_us); fr = build_freq_axis(g.f0_GHz, g.span_MHz, g.n_freq); rows = []
for n in range(12):
    rng = np.random.default_rng(STRONG_DEFECT_SEED + n); K = 8; f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
    tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)), t1_tls=np.full(K, 10e-6))
    sm = simulate_map(fr, t_s, tls, g.T1_in_us, g.noise_late_sigma, 0.0, 100 + n, noisy=True, coherent=True)
    res = weighted_persistence(sm["Z"], t_s); cut = permutation_cut(res, np.random.default_rng(n)); r0 = unprofiled_rate(sm["Z"], t_s)
    for j in range(K):
        c = int(np.argmin(np.abs(fr - f_t[j]))); w = slice(max(c - 2, 0), c + 3); k_ = w.start + int(np.argmax(res.z[w]))
        rows.append(dict(g_MHz=tls["g"][j] / 1e6, z=res.z[k_], cut=cut, rate_kHz=res.rate[k_] / 1e3, rate_unprofiled_kHz=r0[w].max() / 1e3, z_ok=res.z[k_] > cut, floor_ok=res.rate[k_] >= FLOOR))
S = pd.DataFrame(rows); S["detected"] = S.z_ok & S.floor_ok; S["bin"] = pd.cut(S.g_MHz, [0.3, 0.6, 1.0, 3.1])
print("D1  strongly coupled (oscillating) defects, window of +-2 channels around the true position")
print(S.groupby("bin", observed=True).agg(n=("z", "size"), detected=("detected", "mean"), z_above_cut=("z_ok", "mean"), rate_above_floor=("floor_ok", "mean"), median_rate_kHz=("rate_kHz", "median"), median_rate_without_amplitude_kHz=("rate_unprofiled_kHz", "median")).round(2).to_string())
print("missed:", S[~S.detected][["g_MHz", "z", "cut", "rate_kHz", "rate_unprofiled_kHz"]].round(2).to_string(index=False))

# ---------- D2: weak defects, scenario B development maps
rows, free = [], []
for n, gr in dev.iterrows():
    rec, seed = simulate(1, SCENARIOS["B"], gr, n, SEED_OFFSET["development"]); res = weighted_persistence(rec["Z"], rec["t_s"]); cut = permutation_cut(res, np.random.default_rng(seed + 5)); tr = rec["truth"]; fr_ = rec["freqs"]
    for j in np.where((tr["g_hz"] >= 30e3) & (tr["g_hz"] < 200e3))[0]:
        c = int(np.argmin(np.abs(fr_ - tr["f_hz"][j]))); w = slice(max(c - 1, 0), c + 2); k_ = w.start + int(np.argmax(res.z[w]))
        rows.append(dict(g_kHz=tr["g_hz"][j] / 1e3, expected_peak_rate_kHz=np.pi * tr["g_hz"][j] ** 2 / tr["hwhm_hz"][j] / 1e3, rate_kHz=res.rate[k_] / 1e3, z=res.z[k_], cut=cut, z_ok=res.z[k_] > cut, floor_ok=res.rate[k_] >= FLOOR))
    rf, sf = simulate(1, SCENARIOS["B"], gr, n, SEED_OFFSET["defect_free_2d"], defect_free=True); rs = weighted_persistence(rf["Z"], rf["t_s"])
    free.append(dict(robust_sd_rate_kHz=1.4826 * np.median(np.abs(rs.rate - np.median(rs.rate))) / 1e3, median_sigma_stat_kHz=np.median(rs.rate_sigma) / 1e3, robust_sd_z=1.4826 * np.median(np.abs(rs.z - np.median(rs.z))), cut=permutation_cut(rs, np.random.default_rng(sf + 5))))
W = pd.DataFrame(rows); W["bin"] = pd.cut(W.g_kHz, [30, 50, 100, 200]); W["detected"] = W.z_ok & W.floor_ok
print("\nD2  weak defects (scenario B): what removes them?")
print(W.groupby("bin", observed=True).agg(n=("z", "size"), expected_peak_rate_kHz=("expected_peak_rate_kHz", "median"), measured_rate_kHz=("rate_kHz", "median"), z_above_cut=("z_ok", "mean"), rate_above_2kHz_floor=("floor_ok", "mean"), detected=("detected", "mean")).round(2).to_string())
F = pd.DataFrame(free).median()
print("\nDefect-free maps, medians over 20:", F.round(3).to_dict(), "\n -> scatter of the estimated rate across channels is %.1fx its statistical uncertainty" % (F.robust_sd_rate_kHz / F.median_sigma_stat_kHz))
