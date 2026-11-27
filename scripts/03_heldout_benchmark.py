#!/usr/bin/env python
"""Performance on held-out grids and seeds, recall in excess of chance, and false alarms on defect-free maps (manuscript).

Held-out: 24 grids not used for any selection, both scenarios, at the parameters of results/selection/selected_parameters.json.
Defect-free maps: 20 development grids per scenario. Two independent sets of maps exist (seed offsets 5000 and 80000) because
the analysis behind the paper generated them in two stages; both detectors are run on both. The paper quotes 1D-DRF from the first
set and 2D-CV from the second.
Runtime: about 2 minutes (--quick: 4 maps).
"""
import argparse
import json

import numpy as np
import pandas as pd
from _common import cached, cv2d_name, drf_name, out_dir, selected_parameters

from tls_localization.benchmark import chance_corrected_difference, chance_corrected_recall, load_grids, pooled, recall_by_g, run_set, split_grids
from tls_localization.config import SCENARIOS, SEED_OFFSET

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
p = selected_parameters(args.quick)
drf, cv2d = drf_name(p), cv2d_name(p)
dev, held = split_grids(load_grids())
n_held, n_free = (4, 4) if args.quick else (None, None)
out = out_dir("benchmark", args.quick)
BINS = ["10-20", "20-30", "30-50", "50-100", "100-200", "200-500", "500-1000", "1000-3100"]
detectors = {"1D-DRF": drf, "2D-CV": cv2d}

held_runs = {s: cached(f"held_out_{s}", lambda s=s: run_set(held, s, SEED_OFFSET["held_out"], n_held, (p["drf_k"],), (p["cv2d_window"],), (p["cv2d_floor_khz"],)), args.quick) for s in SCENARIOS}
rows, rg = [], []
for s, res in held_runs.items():
    for label, name in detectors.items():
        q = pooled(res, name)
        rows.append(dict(scenario=s, detector=label, n_maps=len(res), recall=q["recall"], precision=q["precision"], FP_per_map=q["FP_per_map"], F1=q["F1"], detections_per_map=q["detections_per_map"]))
        rec, n_def = recall_by_g(res, name)
        rg += [dict(scenario=s, detector=label, g_bin_khz=b, recall=v, n_defects=int(n)) for b, v, n in zip(BINS, rec, n_def)]
pd.DataFrame(rows).to_csv(out / "performance.csv", index=False)
pd.DataFrame(rg).to_csv(out / "recall_by_g.csv", index=False)

# recall in excess of chance: the same detections shifted at random (generator seed 0, scenario after scenario, detector after detector)
rng_chance, chance = np.random.default_rng(0), []
for s, res in held_runs.items():
    for label, name in detectors.items():
        c = chance_corrected_recall(res, name, rng_chance)
        c.insert(0, "scenario", s)
        c.insert(1, "detector", label)
        chance.append(c)
pd.concat(chance).to_csv(out / "recall_by_g_chance.csv", index=False)
# paired comparison of the two detectors: excess recall of 2D-CV minus that of 1D-DRF on the same maps (generator seed 1)
rng_diff, diffs = np.random.default_rng(1), []
for s, res in held_runs.items():
    d = chance_corrected_difference(res, cv2d, drf, rng_diff)
    d.insert(0, "scenario", s)
    diffs.append(d)
pd.concat(diffs).to_csv(out / "recall_by_g_chance_difference_2dcv_minus_1ddrf.csv", index=False)

rng = np.random.default_rng(2)
diff = {}
for s, res in held_runs.items():
    # F1(2D-CV) - F1(1D-DRF), resampling maps; the generator is consumed scenario after scenario
    d = []
    for _ in range(1000):
        idx = rng.integers(0, len(res), len(res))
        r2 = [res[j] for j in idx]
        d.append(pooled(r2, cv2d)["F1"] - pooled(r2, drf)["F1"])
    diff[s] = (float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95)))
json.dump(diff, open(out / "f1_difference_2dcv_minus_1ddrf.json", "w"))

rows = []
for set_name, offset in (("seed offset 5000", SEED_OFFSET["defect_free_drf"]), ("seed offset 80000", SEED_OFFSET["defect_free_2d"])):
    for s in SCENARIOS:
        res = cached(f"defect_free_{offset}_{s}", lambda s=s, offset=offset: run_set(dev, s, offset, n_free, (1.5, p["drf_k"], 3.0), (p["cv2d_window"],), (p["cv2d_floor_khz"],), defect_free=True), args.quick)
        for label, name in (("1D-DRF k=1.5", "drf_k1.5"), (f"1D-DRF k={p['drf_k']:g}", drf), ("1D-DRF k=3", "drf_k3"), ("2D-CV", cv2d)):
            c = np.array([len(m["detections"][name]) for m in res])
            rows.append(dict(set=set_name, scenario=s, detector=label, mean_detections_per_map=c.mean(), share_of_maps_with_a_detection=float((c > 0).mean()), n_maps=len(c)))
pd.DataFrame(rows).to_csv(out / "defect_free.csv", index=False)

pd.set_option("display.width", 200)
print(pd.DataFrame(rows_ := pd.read_csv(out / "performance.csv")).round(3).to_string(index=False))
print("F1(2D-CV) - F1(1D-DRF), median and 90% interval:", {k: tuple(round(x, 3) for x in v) for k, v in diff.items()})
print(pd.read_csv(out / "defect_free.csv").round(2).to_string(index=False))
print(pd.read_csv(out / "recall_by_g_chance_difference_2dcv_minus_1ddrf.csv").query("g_bin_khz in ['30-50', '50-100', '100-200', '200-500']").round(2).to_string(index=False))
print(pd.read_csv(out / "recall_by_g_chance.csv").query("g_bin_khz in ['30-50', '50-100', '100-200', '200-500']").round(2).to_string(index=False))
