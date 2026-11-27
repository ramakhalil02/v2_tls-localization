#!/usr/bin/env python
"""Convergence of the single-exponential fits and run time of the two pipelines on the experimental maps (needs $TLS_DATA_ROOT).

Fits every channel of every map, counts the fits that do not converge, and times both pipelines on one map. Writes results/timing.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tls_localization.detectors import decay_rate_curve, detect_cv2d, detect_drf, drf_background, fit_exp_decay  # noqa: E402
from tls_localization.io import load_swap_maps_from_root  # noqa: E402

maps = load_swap_maps_from_root(os.environ["TLS_DATA_ROOT"])
fits = failed = 0
per_map = []
for rec in maps:
    t0 = time.time()
    for i in range(rec["Z"].shape[1]):
        tau, _, ok = fit_exp_decay(rec["t_s"], np.asarray(rec["Z"][:, i], float))
        fits += 1
        failed += (not ok) or not (tau > 0)
    per_map.append(time.time() - t0)

rec = max(maps, key=lambda r: r["Z"].size)           # time the pipelines on the largest map
t0 = time.time()
curve = decay_rate_curve(rec)
base, sigma = drf_background(curve)
detect_drf(curve, rec["freqs"], 2.5, base, sigma)
t_1d = time.time() - t0
t0 = time.time()
detect_cv2d(rec, np.random.default_rng(1))
t_2d = time.time() - t0

out = dict(maps=len(maps), exponential_fits=int(fits), failed=int(failed), t_1d_median_s=float(np.median(per_map)),
           example_map_shape=list(rec["Z"].shape), example_1d_s=round(t_1d, 2), example_2d_s=round(t_2d, 2))
Path(__file__).resolve().parents[1].joinpath("results", "timing.json").write_text(json.dumps(out) + "\n")
print(out)
