#!/usr/bin/env python
"""Analytic checks of the simulator (the same checks run in tests/test_generator_physics.py). Writes results/generator/validation.csv."""
import numpy as np
import pandas as pd
from _common import out_dir

from tls_localization.benchmark import load_grids
from tls_localization.config import NOISE
from tls_localization.detectors import fit_exp_decay
from tls_localization.generator import _G_NODES, _N_CUM, build_freq_axis, build_time_axis, make_record, sample_population, simulate_map

t_s, fr = build_time_axis(199, 500.0), build_freq_axis(3.3, 600, 300)
f0 = fr[150]
checks = []

tls = dict(f=np.array([f0]), g=np.array([40e3]), hwhm=np.array([1.5e6]), t1_tls=np.array([20e-6]))
sim = simulate_map(fr, t_s, tls, 90.0, 0.035, 0.0, 1, noisy=False, col_jitter=0.0, offset=0.0, amp=1.0)
gam = np.array([1 / fit_exp_decay(t_s, sim["Z"][:, i])[0] for i in range(len(fr))])
win = np.abs(fr - f0) <= 60e6
ratio = np.trapezoid((gam - np.median(gam[~win]))[win], fr[win]) / (np.pi ** 2 * 40e3 ** 2)
checks.append(("weak coupling: fitted area / (pi^2 g^2)", ratio, "0.9 - 1.1", 0.9 <= ratio <= 1.1))

tls = dict(f=np.array([f0]), g=np.array([2e6]), hwhm=np.array([0.3e6]), t1_tls=np.array([20e-6]))
sim = simulate_map(fr, t_s, tls, 90.0, 0.035, 0.0, 1, noisy=False, col_jitter=0.0)
fine = (t_s >= 0.02e-6) & (t_s <= 3e-6)
tf = t_s[fine]
y = sim["Z"][fine, 150]
y = y - np.polyval(np.polyfit(tf * 1e6, y, 3), tf * 1e6)
spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), len(y) * 16))
q = np.fft.rfftfreq(len(y) * 16, np.median(np.diff(tf))) / 1e6
f_osc = q[1:][np.argmax(spec[1:])]
checks.append(("strong coupling: oscillation frequency / g", f_osc / 2.0, "0.95 - 1.05", 0.95 <= f_osc / 2.0 <= 1.05))

rng = np.random.default_rng(0)
span = 0.7e9
draws = [sample_population(span, 3.3e9, rng)["g"] for _ in range(400)]
for gk, tol in ((100, 0.12), (250, 0.12), (500, 0.2)):
    dens = np.mean([(g >= gk * 1e3).sum() for g in draws]) / (span / 1e9)
    target = np.exp(np.interp(np.log(gk * 1e3), np.log(_G_NODES), np.log(_N_CUM)))
    checks.append((f"defect density above {gk} kHz (per GHz)", dens, f"{target:.2f} +- {int(tol * 100)}%", abs(dens / target - 1) <= tol))

grid = load_grids().iloc[0]
rec = make_record(grid, 0.05, 5, noisy=True)
diff, level = (rec["Z"] - rec["Z_clean"]).ravel(), rec["Z_clean"].ravel()
for lo, hi in ((0.3, 0.5), (0.85, 1.05)):
    m = (level >= lo) & (level < hi)
    expected = np.mean(np.interp(level[m], NOISE.levels, NOISE.sigma)) * grid.noise_late_sigma / NOISE.sigma[NOISE.ref_index]
    checks.append((f"noise at signal level {lo}-{hi}", diff[m].std(), f"{expected:.4f} +- 5%", abs(diff[m].std() / expected - 1) <= 0.05))

table = pd.DataFrame(checks, columns=["check", "value", "expected", "pass"])
table.to_csv(out_dir("generator") / "validation.csv", index=False)
print(table.to_string(index=False))
raise SystemExit(0 if table["pass"].all() else 1)
