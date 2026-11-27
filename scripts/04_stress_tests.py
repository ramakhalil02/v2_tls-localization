#!/usr/bin/env python
"""Tests of the detectors beyond the headline benchmark (manuscript).

--part variants   linewidth and noise variants (8 held-out grids per cell)
      strong     strongly coupled defects, g = 0.3-3 MHz, with the exact dynamics and a non-oscillating control
      strength   accuracy of the Lorentzian strength estimate on the development maps
      early      can short-lived defects produce the early-time structure of the experimental maps?
      all        everything (about 6 minutes; --quick shortens each part)
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from _common import cached, cv2d_name, drf_name, out_dir, selected_parameters
from scipy import stats
from scipy.ndimage import median_filter

from tls_localization import replication as rp
from tls_localization.benchmark import load_grids, pooled, run_set, simulate, split_grids, strength_accuracy, strength_estimator_accuracy, strength_rows, strong_defect_test
from tls_localization.strength import fit_score_calibration
from tls_localization.config import SCENARIOS, SEED_BASE, SEED_OFFSET
from tls_localization.generator import build_freq_axis, make_record, sample_population

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="all", choices=["variants", "strong", "strength", "early", "calibration", "splithalf", "all"])
ap.add_argument("--quick", action="store_true")
ap.add_argument("--data", default=None, help="folder with experimental maps (Untrimmed/ and Trimmed/); only used by --part early")
args = ap.parse_args()
p = selected_parameters(args.quick)
drf, cv2d = drf_name(p), cv2d_name(p)
dev, held = split_grids(load_grids())
out = out_dir("benchmark", args.quick)
want = lambda part: args.part in (part, "all")
pd.set_option("display.width", 200)

if want("variants"):
    VARIANTS = [("narrow lines (1 MHz)", dict(hwhm=1.0)), ("wide lines (5 MHz)", dict(hwhm=5.0)), ("half noise", dict(noise_mult=0.5)), ("double noise", dict(noise_mult=2.0))]
    rows = []
    for name, kw in VARIANTS:
        for s in SCENARIOS:
            res = cached(f"variant_{name}_{s}", lambda s=s, kw=kw: run_set(held, s, SEED_OFFSET["variants"], 3 if args.quick else 8, (p["drf_k"],), (p["cv2d_window"],), (p["cv2d_floor_khz"],), **kw), args.quick)
            for label, det in (("1D-DRF", drf), ("2D-CV", cv2d)):
                q = pooled(res, det)
                rows.append(dict(variant=name, scenario=s, detector=label, recall=q["recall"], precision=q["precision"], FP_per_map=q["FP_per_map"], F1=q["F1"]))
    T = pd.DataFrame(rows)
    T.to_csv(out / "variants.csv", index=False)
    print("F1 for linewidth / noise variants"); print(T.pivot_table(index=["variant", "scenario"], columns="detector", values="F1").round(2).to_string())

if want("strong"):
    S = cached("strong_defects", lambda: strong_defect_test(dev.iloc[7], 3 if args.quick else 12), args.quick)
    S.to_csv(out / "strong_defects.csv", index=False)
    S["g_bin"] = pd.cut(S.g_MHz, [0.3, 0.6, 1.0, 3.1])
    print("fraction of strongly coupled defects detected"); print(S.groupby(["coherent", "g_bin"], observed=True)[["drf", "cv2d"]].mean().round(2).to_string())
    co = S[S.coherent].copy()
    co["ratio"] = co.g_osc_MHz / co.g_MHz
    for lo, hi in ((0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 3.1)):
        r = co[(co.g_MHz >= lo) & (co.g_MHz < hi)].ratio
        print(f"  splitting from the oscillation, g {lo}-{hi} MHz: median ratio {r.median():.2f}, within 25%: {np.mean(np.abs(r - 1) < .25):.0%} (n={len(r)})")

if want("strength"):
    edges = np.array([30, 50, 100, 200, 500, 1000, 3100]) * 1e3
    for s in SCENARIOS:
        res = cached(f"strength_{s}", lambda s=s: run_set(dev, s, SEED_OFFSET["development"], 4 if args.quick else None, (p["drf_k"],), (), (), keep_curve=True), args.quick)
        D = strength_accuracy(res)
        D.to_csv(out / f"strength_accuracy_{s}.csv", index=False)
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            x = D[(D.g >= lo) & (D.g < hi)].ratio.dropna()
            rows.append(dict(g_khz=f"{lo / 1e3:g}-{hi / 1e3:g}", n=len(x), median_I_fit_over_I_true=x.median(), q25=x.quantile(.25), q75=x.quantile(.75), within_factor2=np.mean((x > .5) & (x < 2))))
        pd.DataFrame(rows).to_csv(out / f"strength_accuracy_summary_{s}.csv", index=False)
        print(f"\nscenario {s}: Lorentzian I_fit / I_true"); print(pd.DataFrame(rows).round(2).to_string(index=False))

if want("early"):
    def early_statistics(Z, t_s):
        """Early-time level per channel (median over 0.05-0.5 us), high-passed by a 51-channel running median."""
        m = (t_s >= 0.05e-6) & (t_s <= 0.5e-6)
        e = np.median(Z[m, :], axis=0)
        hp = e - median_filter(e, size=51, mode="reflect")
        s = 1.4826 * np.median(np.abs(hp - np.median(hp)))
        return dict(robust_sd=float(s), std=float(np.std(hp)), neighbour_correlation=float(np.corrcoef(hp[:-1], hp[1:])[0, 1]), skew=float(stats.skew(hp)))
    rows = []
    if args.data:
        from tls_localization.config import MIN_TIME_POINTS
        from tls_localization.io import load_swap_maps_from_root
        real = [early_statistics(r["Z"], r["t_s"]) for r in load_swap_maps_from_root(args.data) if len(r["t_s"]) >= MIN_TIME_POINTS]
        rows.append(dict(setting="experimental maps", **pd.DataFrame(real).median().to_dict()))
    for label, t1_us, sd in (("simulated, defect T1 = 10 us (default), no structure", 10, 0.0), ("simulated, defect T1 = 3 us", 3, 0.0), ("simulated, defect T1 = 1 us", 1, 0.0),
                             ("simulated, defect T1 = 0.3 us", 0.3, 0.0), ("simulated, defect T1 = 10 us + structure (scenario B)", 10, 0.05)):
        acc = []
        for n, g in dev.head(4 if args.quick else 16).iterrows():
            seed = SEED_BASE + SEED_OFFSET["early_time_test"] + n
            fr = build_freq_axis(g.f0_GHz, g.span_MHz, g.n_freq)
            tls = sample_population(fr[-1] - fr[0], fr[0], np.random.default_rng(seed))
            tls["t1_tls"] = tls["t1_tls"] * (t1_us * 1e-6 / np.median(tls["t1_tls"]))
            rec = make_record(g, sd, seed, noisy=True, tls=tls)
            acc.append(early_statistics(rec["Z"], rec["t_s"]))
        rows.append(dict(setting=label, **pd.DataFrame(acc).median().to_dict()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "early_time_structure_vs_defect_t1.csv", index=False)
    print(T.round(3).to_string(index=False))


if want("calibration"):
    n = 4 if args.quick else None
    dev_rows = pd.concat([cached(f"strength_dev_{s}", lambda s=s: strength_rows(dev, s, SEED_OFFSET["development"], n), args.quick) for s in SCENARIOS])
    held_rows = pd.concat([cached(f"strength_held_{s}", lambda s=s: strength_rows(held, s, SEED_OFFSET["held_out"], n), args.quick) for s in SCENARIOS])
    ok = lambda d, c: d[(d[c] > 0) & np.isfinite(d[c])]
    cal_S = fit_score_calibration(ok(dev_rows, "S").S.values, ok(dev_rows, "S").I_true.values)
    cal_1d = fit_score_calibration(ok(dev_rows, "I_1d").I_1d.values, ok(dev_rows, "I_1d").I_true.values)
    json.dump(cal_S, open(out / "strength_calibration.json", "w"), indent=1)
    dev_rows.to_csv(out / "strength_matched_development.csv", index=False)
    held_rows.to_csv(out / "strength_matched_held_out.csv", index=False)
    A = strength_estimator_accuracy(held_rows, {"1D-DRF Lorentzian area, as measured": ("I_1d", None), "1D-DRF Lorentzian area, calibrated": ("I_1d", cal_1d), "2D-CV score, calibrated": ("S", cal_S)})
    A.to_csv(out / "strength_estimator_accuracy.csv", index=False)
    print("accuracy of the strength of detections that match a defect with g >= 50 kHz (held-out maps)"); print(A.round(2).to_string(index=False))
    from tls_localization.strength import apply_score_calibration
    for lo, hi in ((50, 100), (100, 200), (200, 500), (500, 4000)):
        d = ok(held_rows[(held_rows.g_hz >= lo * 1e3) & (held_rows.g_hz < hi * 1e3)], "S")
        print(f"  g {lo}-{hi} kHz (n={len(d)}): calibrated S / true strength, median {np.median(apply_score_calibration(d.S.values, cal_S) / d.I_true.values):.2f}")

if want("splithalf"):
    def simulate_halves():
        out_ = {}
        for s in SCENARIOS:
            for n, g in held.head(3 if args.quick else None).iterrows():
                rec, seed = simulate(list(SCENARIOS).index(s), SCENARIOS[s], g, n, SEED_OFFSET["held_out"])
                out_[(s, n)] = dict(truth=rec["truth"], f0=rec["f0"], span=rec["span"], halves=rp.analyse_halves(rec, seed + 11))
        return out_
    sim = cached("splithalf_sim", simulate_halves, args.quick)
    T = rp.reappearance_table(sim, np.random.default_rng(0), with_truth=True)
    T.to_csv(out / "split_half_simulated.csv", index=False)
    rp.strength_agreement_table({"simulated": sim}).to_csv(out / "split_half_strengths_simulated.csv", index=False)
    print("detections that reappear in the other half (simulated held-out maps)"); print(T.round(2).to_string(index=False)); print(pd.read_csv(out / "split_half_strengths_simulated.csv").round(2).to_string(index=False))
