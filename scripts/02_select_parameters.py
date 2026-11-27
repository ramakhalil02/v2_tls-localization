#!/usr/bin/env python
"""Select the detection parameters on the development grids (manuscript).

Rule: for 1D-DRF choose the threshold factor k that maximises the worst-case F1 over the two scenarios (with and without
early-time structure). For 2D-CV the background window has little influence and is fixed; the rate floor is the smallest floor for
which a defect-free development map contains on average fewer than 0.5 detections.
Writes results/selection/{drf_k_sweep, cv2d_floor_sweep, cv2d_window_sweep}.csv and selected_parameters.json.
Runtime: about 2 minutes (--quick: 4 maps per scenario, a few seconds).
"""
import argparse
import json

import pandas as pd
from _common import cached, out_dir

from tls_localization.benchmark import load_grids, pooled, run_set, split_grids
from tls_localization.config import CV2D, DRF, SCENARIOS, SEED_OFFSET

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="4 maps per scenario instead of the full development set")
args = ap.parse_args()
dev, _ = split_grids(load_grids())
n_maps = 4 if args.quick else None
out = out_dir("selection", args.quick)
floors = CV2D.floor_sweep_khz

# maps with defects: k sweep of 1D-DRF and floor sweep of 2D-CV (window 31) on the same maps
with_defects = {s: cached(f"select_defects_{s}", lambda s=s: run_set(dev, s, SEED_OFFSET["development"], n_maps, DRF.k_sweep, (CV2D.window,), floors), args.quick) for s in SCENARIOS}
# defect-free maps: false alarms of the floor sweep
defect_free = {s: cached(f"select_defect_free_{s}", lambda s=s: run_set(dev, s, SEED_OFFSET["defect_free_2d"], n_maps, (), (CV2D.window,), floors, defect_free=True), args.quick) for s in SCENARIOS}

rows = []
for k in DRF.k_sweep:
    r = dict(k=k)
    for s in SCENARIOS:
        p = pooled(with_defects[s], f"drf_k{k:g}")
        r.update({f"{s}_F1": p["F1"], f"{s}_recall": p["recall"], f"{s}_precision": p["precision"], f"{s}_FP": p["FP_per_map"]})
    r["worst_F1"] = min(r[f"{s}_F1"] for s in SCENARIOS)
    rows.append(r)
k_table = pd.DataFrame(rows)
k_table.to_csv(out / "drf_k_sweep.csv", index=False)

rows = []
for fl in floors:
    r = dict(floor_kHz=fl)
    for s in SCENARIOS:
        p = pooled(with_defects[s], f"cv2d_w{CV2D.window}_f{fl:g}")
        r.update({f"{s}_F1": p["F1"], f"{s}_recall": p["recall"], f"{s}_precision": p["precision"], f"{s}_FP": p["FP_per_map"]})
        r[f"{s}_defect_free_detections"] = sum(len(m["detections"][f"cv2d_w{CV2D.window}_f{fl:g}"]) for m in defect_free[s]) / len(defect_free[s])
    r["worst_F1"] = min(r[f"{s}_F1"] for s in SCENARIOS)
    r["defect_free_mean"] = sum(r[f"{s}_defect_free_detections"] for s in SCENARIOS) / len(SCENARIOS)
    rows.append(r)
floor_table = pd.DataFrame(rows)
floor_table.to_csv(out / "cv2d_floor_sweep.csv", index=False)

# background window of 2D-CV (12 development maps, floor of the configuration)
rows = []
for w in CV2D.window_sweep:
    for s in SCENARIOS:
        res = cached(f"select_window_{w}_{s}", lambda w=w, s=s: run_set(dev, s, SEED_OFFSET["development"], 4 if args.quick else 12, (), (w,), (CV2D.floor_khz,)), args.quick)
        p = pooled(res, f"cv2d_w{w}_f{CV2D.floor_khz:g}")
        rows.append(dict(window=w, scenario=s, recall=p["recall"], precision=p["precision"], FP=p["FP_per_map"], F1=p["F1"]))
pd.DataFrame(rows).to_csv(out / "cv2d_window_sweep.csv", index=False)

k_star = float(k_table.loc[k_table.worst_F1.idxmax(), "k"])
floor_star = float(floor_table[floor_table.defect_free_mean < 0.5].floor_kHz.min())
selected = dict(drf_k=k_star, cv2d_window=CV2D.window, cv2d_floor_khz=floor_star,
                rule="k: maximise the worst-case F1 over scenarios; floor: smallest floor with < 0.5 detections per defect-free development map",
                n_maps_per_scenario=len(with_defects["A"]))
json.dump(selected, open(out / "selected_parameters.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(k_table.round(3).to_string(index=False)); print(floor_table.round(3).to_string(index=False)); print(selected)
