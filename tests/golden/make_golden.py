"""Writes tests/golden/benchmark_detections_midpoint.json: detections of the CURRENT code on the eight maps of
benchmark_detections.json (development and held-out grids, both scenarios). benchmark_detections.json itself holds the detections
of the first submission (argmax localisation) and is never regenerated. Run this only after a deliberate change of a detector and say so
in the changelog:    python tests/golden/make_golden.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from tls_localization.benchmark import detect_all, load_grids, simulate, split_grids
from tls_localization.config import SCENARIOS, SEED_OFFSET

old = json.load(open(Path(__file__).with_name("benchmark_detections.json")))
dev, held = split_grids(load_grids())
new = {}
for key in old:
    split, scenario, n = key.rsplit("_", 2)
    n = int(n)
    grids = dev if split == "development" else held
    rec, seed = simulate(list(SCENARIOS).index(scenario), SCENARIOS[scenario], grids.iloc[n], n, SEED_OFFSET[split])
    out = detect_all(rec, seed)
    new[key] = dict(drf=[float(x) for x in out["drf_k2.5"]], cv2d=[float(x) for x in out["cv2d_w31_f2"]], n_defects=int(len(rec["truth"]["f_hz"])))
json.dump(new, open(Path(__file__).with_name("benchmark_detections_midpoint.json"), "w"))
print({k: (len(v["drf"]), len(v["cv2d"])) for k, v in new.items()})
