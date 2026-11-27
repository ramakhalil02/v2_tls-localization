"""Candidate improvements of 2D-CV, scored on the development maps (not on held-out maps; nothing here is selected yet).

  base_argmax       current detector: z > permutation cut and rate >= 2 kHz, position = maximum of z in the run
  base_mid          same detections, position = middle of the run (tests whether strong defects are missed by localisation)
  mf_f<floor>       frequency matched filter on the rate spectrum: Lorentzian templates (HWHM 1.2, 2.4, 4.8 MHz), noise =
                    statistical uncertainty plus the empirical channel-to-channel scatter of the rate (robust, per map), cut from
                    permuting the (winsorised) rate spectrum, optional floor on the template amplitude; position = middle of the run
"""
import argparse, pickle, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from scipy.ndimage import median_filter
from tls_localization.benchmark import load_grids, pooled, recall_by_g, simulate, split_grids
from tls_localization.config import SCENARIOS, SEED_OFFSET, STRONG_DEFECT_SEED
from tls_localization.detectors import peak_positions, permutation_cut, runs, weighted_persistence
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map

OUT = ROOT / "results" / "explore"; OUT.mkdir(parents=True, exist_ok=True)
FLOORS = (0.0, 1.0, 1.5, 2.0); WIDTHS = (1.2, 2.4, 4.8)
ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["defects", "free_and_strong"], required=True); args = ap.parse_args()
dev, _ = split_grids(load_grids()); pd.set_option("display.width", 220)

def mid_positions(mask, freqs): return np.array([0.5 * (freqs[a] + freqs[b]) for a, b in runs(mask)])

def freq_matched_filter(res, freqs, rng, n_perm=200, alpha=0.05):
    """z(f), amplitude(f) of the best Lorentzian template, and the per-map cut.
    Defects only add positive rate, so the negative half of the (baseline-subtracted) rate spectrum is defect-free: it gives the
    empirical channel-to-channel scatter, and its mirror image is the pool from which the null spectra are drawn."""
    G = res.rate - median_filter(res.rate, size=51, mode="reflect"); s_stat = res.rate_sigma
    neg = G[G < 0]; sd = np.sqrt(np.mean(neg ** 2)); s2 = s_stat ** 2 + max(sd ** 2 - np.median(s_stat) ** 2, 0.0)       # statistical + empirical scatter
    step = np.median(np.diff(freqs)) / 1e6
    T = [1 / (1 + (np.arange(-int(np.ceil(3 * w / step)), int(np.ceil(3 * w / step)) + 1) * step / w) ** 2) for w in WIDTHS]
    den = [np.sqrt(np.convolve(1 / s2, t ** 2, "same")) for t in T]
    def filt(g):
        num = [np.convolve(g / s2, t, "same") for t in T]; zs = np.array([n / d for n, d in zip(num, den)]); k = np.argmax(zs, axis=0)
        return zs.max(axis=0), np.choose(k, [n / (d ** 2) for n, d in zip(num, den)])
    z, amp = filt(G); pool = np.concatenate([neg, -neg])
    cut = float(np.quantile([filt(rng.choice(pool, len(G), replace=len(pool) < len(G)))[0].max() for _ in range(n_perm)], 1 - alpha))
    return z, amp, cut

def detect_variants(rec, seed, truth_free=False):
    res = weighted_persistence(rec["Z"], rec["t_s"]); fr = rec["freqs"]; cut = permutation_cut(res, np.random.default_rng(seed + 5)); out = {}
    mask = (res.z > cut) & (res.rate >= 2e3); out["base_argmax"] = fr[peak_positions(runs(mask), res.z)]; out["base_mid"] = mid_positions(mask, fr)
    z, amp, cut2 = freq_matched_filter(res, fr, np.random.default_rng(seed + 9))
    for fl in FLOORS: out[f"mf_f{fl:g}"] = mid_positions((z > cut2) & (amp >= fl * 1e3), fr)
    return out

if args.part == "defects":
    for s in SCENARIOS:
        f = OUT / f"variants_defects_{s}.pkl"
        if f.exists(): continue
        runs_ = []
        for n, g in dev.iterrows():
            rec, seed = simulate(list(SCENARIOS).index(s), SCENARIOS[s], g, n, SEED_OFFSET["development"])
            runs_.append(dict(f0=rec["f0"], span=rec["span"], truth=rec["truth"], detections=detect_variants(rec, seed)))
        pickle.dump(runs_, open(f, "wb"))
    names = ["base_argmax", "base_mid"] + [f"mf_f{fl:g}" for fl in FLOORS]; BN = ["10-20", "20-30", "30-50", "50-100", "100-200", "200-500", "500-1000", "1000-3100"]; rows = []
    for s in SCENARIOS:
        res = pickle.load(open(OUT / f"variants_defects_{s}.pkl", "rb"))
        for nm in names:
            q = pooled(res, nm); rc, _ = recall_by_g(res, nm); rows.append(dict(scenario=s, variant=nm, recall=q["recall"], precision=q["precision"], FP_per_map=q["FP_per_map"], F1=q["F1"], det_per_map=q["detections_per_map"], **{f"r{b}": rc[BN.index(b)] for b in ("30-50", "50-100", "100-200", "200-500")}))
    T = pd.DataFrame(rows); T.to_csv(OUT / "variants_defects.csv", index=False); print("Development maps with defects (20 per scenario); r<bin> = recall in that g bin (kHz)"); print(T.round(2).to_string(index=False))
else:
    names = ["base_argmax", "base_mid"] + [f"mf_f{fl:g}" for fl in FLOORS]; rows = []
    for s in SCENARIOS:
        cnt = {nm: [] for nm in names}
        for n, g in dev.iterrows():
            rec, seed = simulate(list(SCENARIOS).index(s), SCENARIOS[s], g, n, SEED_OFFSET["defect_free_2d"], defect_free=True); d = detect_variants(rec, seed)
            for nm in names: cnt[nm].append(len(d[nm]))
        rows += [dict(scenario=s, variant=nm, defect_free_detections_per_map=np.mean(cnt[nm]), share_of_maps_with_a_detection=np.mean(np.array(cnt[nm]) > 0)) for nm in names]
    F = pd.DataFrame(rows); F.to_csv(OUT / "variants_defect_free.csv", index=False); print("Defect-free development maps (20 per scenario)"); print(F.round(2).to_string(index=False))
    g = dev.iloc[7]; t_s = build_time_axis(g.n_coarse, g.t_max_us); fr = build_freq_axis(g.f0_GHz, g.span_MHz, g.n_freq); rows = []
    for n in range(12):
        rng = np.random.default_rng(STRONG_DEFECT_SEED + n); K = 8; f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
        tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)), t1_tls=np.full(K, 10e-6))
        sm = simulate_map(fr, t_s, tls, g.T1_in_us, g.noise_late_sigma, 0.0, 100 + n, noisy=True, coherent=True); det = detect_variants(dict(Z=sm["Z"], freqs=fr, t_s=t_s), n - 5)
        for j in range(K): rows.append(dict(g_MHz=tls["g"][j] / 1e6, **{nm: bool(len(det[nm]) and np.min(np.abs(det[nm] - f_t[j])) <= 5e6) for nm in names}))
    S = pd.DataFrame(rows); S["bin"] = pd.cut(S.g_MHz, [0.3, 0.6, 1.0, 3.1]); print("\nStrongly coupled oscillating defects: fraction detected within 5 MHz"); print(S.groupby("bin", observed=True)[names].mean().round(2).to_string()); print("overall", S[names].mean().round(3).to_dict())
