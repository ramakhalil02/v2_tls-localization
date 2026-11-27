"""Why does the midpoint rule lose the non-oscillating control at g > 1 MHz?  Widths of the detected runs, coherent versus control."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from tls_localization.benchmark import load_grids, split_grids
from tls_localization.config import CV2D
from tls_localization.config import STRONG_DEFECT_SEED
from tls_localization.detectors import permutation_cut, runs, weighted_persistence
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map
dev, _ = split_grids(load_grids()); g = dev.iloc[7]; t_s = build_time_axis(g.n_coarse, g.t_max_us); fr = build_freq_axis(g.f0_GHz, g.span_MHz, g.n_freq); rows = []
for n in range(12):
    rng = np.random.default_rng(STRONG_DEFECT_SEED + n); K = 8; f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
    tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)), t1_tls=np.full(K, 10e-6))
    for coh in (True, False):
        sm = simulate_map(fr, t_s, tls, g.T1_in_us, g.noise_late_sigma, 0.0, 100 + n, noisy=True, coherent=coh); res = weighted_persistence(sm["Z"], t_s); cut = permutation_cut(res, np.random.default_rng(n))
        for a, b in runs((res.z > cut) & (res.rate >= CV2D.floor_rate)):
            inside = int(((f_t >= fr[a] - 1e6) & (f_t <= fr[b] + 1e6)).sum()); rows.append(dict(coherent=coh, width_MHz=(fr[b] - fr[a]) / 1e6, defects_inside=inside, peak_rate_kHz=res.rate[a:b + 1].max() / 1e3))
R = pd.DataFrame(rows); print(R.groupby("coherent").agg(runs=("width_MHz", "size"), median_width_MHz=("width_MHz", "median"), max_width_MHz=("width_MHz", "max"), share_with_2plus_defects=("defects_inside", lambda x: (x >= 2).mean()), median_peak_rate_kHz=("peak_rate_kHz", "median")).round(1).to_string())
