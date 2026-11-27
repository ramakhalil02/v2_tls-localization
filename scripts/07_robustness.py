"""Robustness of the benchmark to the assumptions of the generator that are not measured: defect density and linewidth.

    python scripts/07_robustness.py --part density       # F1 of both pipelines with the density of defects times 0.5 and 2 (8 held-out grids per cell)
    python scripts/07_robustness.py --part calibration   # bias of the calibrated 2D-CV strength under linewidth, noise and density variants
Seed offset 93000. The parameters of both pipelines and the strength calibration are those selected on the development maps.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tls_localization import generator as G  # noqa: E402
from tls_localization.benchmark import detections_with_strength, load_grids, pooled, run_set, simulate, split_grids  # noqa: E402
from tls_localization.config import CV2D, DRF, SCENARIOS  # noqa: E402
from tls_localization.strength import apply_score_calibration  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "benchmark"
P = argparse.ArgumentParser()
P.add_argument("--part", required=True, choices=["density", "calibration"])
args = P.parse_args()
dev, held = split_grids(load_grids())
OFFSET = 93000
BASE = G._N_CUM.copy()
drf, cv = f"drf_k{DRF.k:g}", f"cv2d_w{CV2D.window}_f{CV2D.floor_khz:g}"


class density:
    """Context manager: multiply the density of defects of the generator."""
    def __init__(self, m):
        self.m = m

    def __enter__(self):
        G._N_CUM = BASE * self.m

    def __exit__(self, *a):
        G._N_CUM = BASE


if args.part == "density":
    rows = []
    for m in (0.5, 2.0):
        for sc in SCENARIOS:
            with density(m):
                res = run_set(held, sc, OFFSET, 8, (DRF.k,), (CV2D.window,), (CV2D.floor_khz,))
            for label, name in (("1D-DRF", drf), ("2D-CV", cv)):
                q = pooled(res, name)
                rows.append(dict(variant=f"defect density x{m:g}", scenario=sc, detector=label, recall=q["recall"], precision=q["precision"], FP_per_map=q["FP_per_map"], F1=q["F1"]))
            print(m, sc, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "variants_density.csv", index=False)
    print(pd.DataFrame(rows).pivot_table(index=["variant", "scenario"], columns="detector", values="F1").round(2).to_string())

if args.part == "calibration":
    cal = json.load(open(OUT / "strength_calibration.json"))
    VARS = [("default", dict(), 1.0), ("narrow lines (1 MHz)", dict(hwhm=1.0), 1.0), ("wide lines (5 MHz)", dict(hwhm=5.0), 1.0), ("half noise", dict(noise_mult=0.5), 1.0),
            ("double noise", dict(noise_mult=2.0), 1.0), ("defect density x0.5", dict(), 0.5), ("defect density x2", dict(), 2.0)]
    rows = []
    for name, kw, m in VARS:
        for sc in SCENARIOS:
            si, sd = list(SCENARIOS).index(sc), SCENARIOS[sc]
            for n, g in held.head(8).iterrows():
                with density(m):
                    rec, seed = simulate(si, sd, g, n, OFFSET, **kw)
                pos, S, I1 = detections_with_strength(rec, seed)
                tr = rec["truth"]
                keep = tr["g_hz"] >= 50e3
                ft, gt = tr["f_hz"][keep], tr["g_hz"][keep]
                for f, s_, i_ in zip(pos, S, I1):
                    if len(ft) and np.min(np.abs(ft - f)) <= 5e6 and s_ > 0:
                        j = int(np.argmin(np.abs(ft - f)))
                        rows.append(dict(variant=name, scenario=sc, S=s_, I_1d=i_, I_true=np.pi ** 2 * gt[j] ** 2, g_hz=gt[j]))
        print(name, flush=True)
    D = pd.DataFrame(rows)
    D["I_cal"] = apply_score_calibration(D.S.values, cal)
    out = []
    for name, d in D.groupby("variant", sort=False):
        d2 = d[(d.g_hz >= 100e3) & (d.g_hz < 500e3)]
        err = np.log10(d.I_cal / d.I_true)
        out.append(dict(variant=name, n=len(d), median_ratio_100_500=float(np.median(d2.I_cal / d2.I_true)), spearman=float(d[["I_cal", "I_true"]].corr(method="spearman").iloc[0, 1]), within_factor_3=float(np.mean(np.abs(err) < np.log10(3)))))
    pd.DataFrame(out).to_csv(OUT / "calibration_variants.csv", index=False)
    print(pd.DataFrame(out).round(2).to_string(index=False))
