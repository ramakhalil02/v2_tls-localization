"""Fairness check: 1D-DRF with the same localisation rule (middle of the run of Gamma_TLS > 0) as 2D-CV.  Held-out maps and strong defects."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from tls_localization.benchmark import load_grids, pooled, recall_by_g, simulate, split_grids
from tls_localization.config import DRF, SCENARIOS, SEED_OFFSET, STRONG_DEFECT_SEED
from tls_localization.detectors import decay_rate_curve, detect_drf, drf_background, localise, runs
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map
dev, held = split_grids(load_grids()); pd.set_option("display.width", 200); rows = []
def both(rec):
    G = decay_rate_curve(rec); base, sigma = drf_background(G); f_arg, excess = detect_drf(G, rec["freqs"], DRF.k, base, sigma)
    return f_arg, localise(runs(excess > 0), excess, rec["freqs"], "midpoint")
for s in SCENARIOS:
    res = []
    for n, g in held.iterrows():
        rec, seed = simulate(list(SCENARIOS).index(s), SCENARIOS[s], g, n, SEED_OFFSET["held_out"]); a, m = both(rec); res.append(dict(f0=rec["f0"], span=rec["span"], truth=rec["truth"], detections={"argmax": a, "midpoint": m}))
    for nm in ("argmax", "midpoint"):
        q = pooled(res, nm); rc, _ = recall_by_g(res, nm); rows.append(dict(scenario=s, rule=nm, recall=q["recall"], precision=q["precision"], FP_per_map=q["FP_per_map"], F1=q["F1"], r100_200=rc[4], r200_500=rc[5]))
print("1D-DRF on the held-out maps, two localisation rules"); print(pd.DataFrame(rows).round(3).to_string(index=False))
g = dev.iloc[7]; t_s = build_time_axis(g.n_coarse, g.t_max_us); fr = build_freq_axis(g.f0_GHz, g.span_MHz, g.n_freq); out = []
for n in range(12):
    rng = np.random.default_rng(STRONG_DEFECT_SEED + n); K = 8; f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
    tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)), t1_tls=np.full(K, 10e-6))
    sm = simulate_map(fr, t_s, tls, g.T1_in_us, g.noise_late_sigma, 0.0, 100 + n, noisy=True, coherent=True); a, m = both(dict(Z=sm["Z"], freqs=fr, t_s=t_s))
    for j in range(K): out.append(dict(g_MHz=tls["g"][j] / 1e6, argmax=bool(len(a) and np.min(np.abs(a - f_t[j])) <= 5e6), midpoint=bool(len(m) and np.min(np.abs(m - f_t[j])) <= 5e6)))
O = pd.DataFrame(out); print("\n1D-DRF, oscillating strongly coupled defects: fraction detected"); print(O.assign(big=O.g_MHz > 1).groupby("big")[["argmax", "midpoint"]].mean().round(2).to_string())
pd.DataFrame(rows).to_csv(ROOT / "results" / "explore" / "drf_localisation_rule.csv", index=False)
