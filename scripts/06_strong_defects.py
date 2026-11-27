"""Strongly coupled defects, read from the oscillation of the population in the 4 ns rows, and their comparison between untrimmed and trimmed qubits.

    python scripts/06_strong_defects.py --stage sim --which dev    # simulated maps, about 4 minutes; writes results/strong/sim_dev.pkl
    python scripts/06_strong_defects.py --stage sim --which held   # the same for the held-out grids
    python scripts/06_strong_defects.py --stage calibrate          # threshold calibrated on simulation (results/strong/calibration.json)
    python scripts/06_strong_defects.py --stage experiment         # experimental maps ($TLS_DATA_ROOT): counts per GHz, group comparison
    python scripts/06_strong_defects.py --stage sensitivity        # sensitivity and false positives in simulation at the adopted threshold

A detection counts as a strongly coupled defect if the lowest significant oscillation frequency within +-3 channels is between 1 and 5 MHz and
the oscillation is local in frequency (docs/methods.md). The significance threshold rho is calibrated twice: on simulated maps (99.5% quantile
over detections without an oscillating defect), and on the experimental maps (99.5% quantile over sites more than 20 MHz from any detection).
The first value is too lenient for the experimental maps, which contain structure in the fine rows that the simulator lacks, so the experimental
one is adopted; both are reported by the experiment stage. The criterion was revised after a first experimental result had been seen
(docs/methods.md, results/strong/strong_contrast_v1_first_criterion.csv). Seeds: offsets 91000 (development) and 92000 (held out).
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tls_localization.benchmark import detect_all, load_grids, simulate, split_grids  # noqa: E402
from tls_localization.config import CV2D, DRF, SCENARIOS  # noqa: E402
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map  # noqa: E402
from tls_localization.io import load_swap_maps_from_root  # noqa: E402
from tls_localization.oscillation import detection_columns, reference_columns, resolve, strongly_coupled  # noqa: E402
from tls_localization.stats import device_bootstrap_ci, stratified_permutation_p  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "strong"
OUT.mkdir(parents=True, exist_ok=True)
P = argparse.ArgumentParser()
P.add_argument("--stage", required=True, choices=["sim", "calibrate", "experiment", "sensitivity"])
P.add_argument("--quick", action="store_true")
P.add_argument("--which", choices=["dev", "held"], default=None, help="one simulated set only (each takes about 4 minutes)")
args = P.parse_args()
KEYS = (("1D-DRF", f"drf_k{DRF.k:g}"), ("2D-CV", f"cv2d_w{CV2D.window}_f{CV2D.floor_khz:g}"))


def rows_from_record(rec, det, tag):
    t_s, fr, Z, tr = rec["t_s"], rec["freqs"], rec["Z"], rec["truth"]
    rows = []
    for name, key in KEYS:
        for f in det[key]:
            col = int(np.argmin(np.abs(fr - f)))
            st = detection_columns(t_s, Z, col)
            j = int(np.argmin(np.abs(tr["f_hz"] - f))) if len(tr["f_hz"]) else -1
            near = j >= 0 and abs(tr["f_hz"][j] - f) <= 5e6
            rows.append(dict(tag=tag, method=name, stats=st, ref=reference_columns(t_s, Z, col), g_hz=float(tr["g_hz"][j]) if near else np.nan, osc=bool(tr["oscillatory"][j]) if near else False))
    return rows


def sim_set(grids, offset, n_per, n_strong):
    rows = []
    for _, grid in grids.iterrows():
        for si, (sc, amp) in enumerate(SCENARIOS.items()):
            for n in range(n_per):
                rec, seed = simulate(si, amp, grid, n, offset)
                rows += rows_from_record(rec, detect_all(rec, seed), f"standard-{sc}")
    # maps with eight strongly coupled defects each (positives), as in the strong-defect test of the benchmark
    t_s = build_time_axis(grids.iloc[0].n_coarse, grids.iloc[0].t_max_us)
    for k in range(n_strong):
        grid = grids.iloc[k % len(grids)]
        t_s = build_time_axis(grid.n_coarse, grid.t_max_us)
        fr = build_freq_axis(grid.f0_GHz, grid.span_MHz, grid.n_freq)
        rng = np.random.default_rng(offset + 500 + k)
        K = 8
        f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
        tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)), t1_tls=np.full(K, 10e-6))
        sm = simulate_map(fr, t_s, tls, grid.T1_in_us, grid.noise_late_sigma, 0.0, offset + 700 + k, noisy=True, coherent=True)
        rec = dict(Z=sm["Z"], freqs=fr, t_s=t_s, truth=sm["truth"])
        rows += rows_from_record(rec, detect_all(rec, k - 5), "strong")
    return pd.DataFrame(rows)


if args.stage == "sim":
    dev, held = split_grids(load_grids())
    nper, nstr = (1, 3) if args.quick else (3, 12)
    for name, grids, off in (("dev", dev, 91000), ("held", held, 92000)):
        if args.which in (None, name):
            df = sim_set(grids, off, nper, nstr)
            df.to_pickle(OUT / f"sim_{name}.pkl")
            print(name, len(df), "detections", flush=True)

if args.stage == "calibrate":
    S = {k: pd.read_pickle(OUT / f"sim_{k}.pkl") for k in ("dev", "held")}
    neg = lambda d: d[(d.tag != "strong") & ~d.osc]                      # no oscillating defect near the detection (weak, or strong but overdamped)
    rho = lambda d: np.array([s[:, 1].max() for s in d.stats])
    thr = float(np.quantile(rho(neg(S["dev"])), 0.995))
    res = dict(rho_threshold=thr, n_negatives_dev=int(len(neg(S["dev"]))), g_range_MHz=[1.0, 5.0], max_reference_fraction=0.25)
    def rates(d, label):
        r = {}
        n = neg(d)
        fp = np.array([strongly_coupled(s, f, thr) for s, f in zip(n.stats, n.ref)])
        r["n_negatives"] = int(len(n))
        r["false_positive_per_detection"] = float(np.mean(np.isfinite(fp)))
        pos = d[(d.osc) & (d.g_hz >= 0.5e6)]
        for lo, hi, nm in ((0.5, 1.0, "0.5-1"), (1.0, 1.5, "1-1.5"), (1.5, 4.0, "1.5+"), (1.0, 4.0, "1+")):
            p = pos[(pos.g_hz >= lo * 1e6) & (pos.g_hz < hi * 1e6)]
            g = np.array([strongly_coupled(s, f, thr, g_min=0.0) for s, f in zip(p.stats, p.ref)])
            gt = p.g_hz.values / 1e6
            ok = np.isfinite(g)
            r[f"n_pos_{nm}"] = int(len(p))
            r[f"tpr_{nm}"] = float(np.mean(ok)) if len(p) else np.nan
            r[f"median_ratio_{nm}"] = float(np.median(g[ok] / gt[ok])) if ok.any() else np.nan
            r[f"within25_{nm}"] = float(np.mean(np.abs(g[ok] / gt[ok] - 1) < 0.25)) if ok.any() else np.nan
        res[label] = r
    rates(S["dev"], "dev")
    rates(S["held"], "held_out")
    json.dump(res, open(OUT / "calibration.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if args.stage == "experiment":
    cal = json.load(open(OUT / "calibration.json"))
    root = Path(__file__).resolve().parents[1] / "results" / "experiment"
    maps = pd.read_csv(root / "maps.csv")
    Lg = maps[maps.long_map].reset_index(drop=True)
    det = pd.read_csv(root / "detections.csv")
    det = det[det.long_map]
    recs = {r["uuid"]: r for r in load_swap_maps_from_root(os.environ["TLS_DATA_ROOT"])}
    rng0 = np.random.default_rng(0)
    sites, bg = [], []
    for u in Lg.uuid:
        r = recs[u]
        f = np.sort(det[det.uuid == u].f_Hz.values)
        pos = []                                           # union of the two lists: detections within 5 MHz are one defect
        for x in f:
            if not pos or x - pos[-1][-1] > 5e6:
                pos.append([x])
            else:
                pos[-1].append(x)
        centres = np.array([np.mean(p) for p in pos])
        for c in centres:
            col = int(np.argmin(np.abs(r["freqs"] - c)))
            sites.append((u, c, detection_columns(r["t_s"], r["Z"], col), reference_columns(r["t_s"], r["Z"], col)))
        cols = [c for c in range(15, r["Z"].shape[1] - 15) if len(centres) == 0 or np.min(np.abs(r["freqs"][c] - centres)) > 20e6]
        for c in (rng0.choice(cols, min(80, len(cols)), replace=False) if len(cols) else []):   # background sites: no detection within 20 MHz
            bg.append((u, detection_columns(r["t_s"], r["Z"], c), reference_columns(r["t_s"], r["Z"], c)))
    thr_sim = cal["rho_threshold"]
    thr_null = float(np.quantile([b[1][:, 1].max() for b in bg], 0.995))
    print(f"thresholds: simulation-calibrated {thr_sim:.2f} | calibrated on the {len(bg)} background sites of the experimental maps {thr_null:.2f}", flush=True)
    rng = np.random.default_rng(23)
    out, per = [], {}
    for crit, thr in (("simulation threshold", thr_sim), ("null from the experimental maps", thr_null)):
        E = pd.DataFrame([dict(uuid=u, f_Hz=c, g_osc_MHz=strongly_coupled(st, rf, thr), rho=float(st[:, 1].max())) for u, c, st, rf in sites])
        B = pd.DataFrame([dict(uuid=u, hit=np.isfinite(strongly_coupled(st, rf, thr))) for u, st, rf in bg]).groupby("uuid").hit.mean().rename("bg_pass_rate")
        L = Lg.merge(B, on="uuid", how="left")
        L["n_osc"] = [int(E[E.uuid == u].g_osc_MHz.notna().sum()) for u in L.uuid]
        L["r_osc"] = L.n_osc / L.span_GHz
        per[crit] = (E, L)
        for label, sel in (("all maps", L), ("maps with background pass rate <= 5%", L[L.bg_pass_rate <= 0.05])):
            fn = lambda x: x.r_osc.mean()
            a_, b_ = sel[sel.group == "Untrimmed"], sel[sel.group == "Trimmed"]
            lo, hi = device_bootstrap_ci(sel, fn, "T/U", rng, 2000)
            out.append(dict(criterion=crit, rho_threshold=thr, selection=label, maps_untrimmed=len(a_), maps_trimmed=len(b_), untrimmed_per_GHz=fn(a_), trimmed_per_GHz=fn(b_), ratio=fn(b_) / fn(a_), ci_lo=lo, ci_hi=hi,
                            p_strat=stratified_permutation_p(sel, fn, rng, 4000), n_untrimmed=int(a_.n_osc.sum()), n_trimmed=int(b_.n_osc.sum()), qubits_any_untrimmed=int((a_.n_osc > 0).sum()), qubits_any_trimmed=int((b_.n_osc > 0).sum()),
                            bg_pass_untrimmed=float(a_.bg_pass_rate.mean()), bg_pass_trimmed=float(b_.bg_pass_rate.mean())))
    pd.DataFrame(out).to_csv(OUT / "strong_contrast.csv", index=False)
    E, L = per["null from the experimental maps"]
    E.to_csv(OUT / "experiment_detections.csv", index=False)
    L[["uuid", "group", "dev", "span_GHz", "n_osc", "r_osc", "bg_pass_rate"]].to_csv(OUT / "strong_per_map.csv", index=False)
    json.dump(dict(rho_threshold_simulation=thr_sim, rho_threshold_null=thr_null, n_background_sites=len(bg)), open(OUT / "experiment_thresholds.json", "w"))
    print(pd.DataFrame(out).drop(columns=["rho_threshold"]).round(3).T.to_string())

if args.stage == "sensitivity":
    thr = json.load(open(OUT / "experiment_thresholds.json"))["rho_threshold_null"]
    S = {k: pd.read_pickle(OUT / f"sim_{k}.pkl") for k in ("dev", "held")}
    d = pd.concat([S["dev"], S["held"]])
    res = dict(rho_threshold=thr)
    neg = d[(d.tag != "strong") & ~d.osc]
    res["false_positive_per_detection"] = float(np.mean([np.isfinite(strongly_coupled(s, f, thr)) for s, f in zip(neg.stats, neg.ref)]))
    res["n_negatives"] = int(len(neg))
    pos = d[(d.osc) & (d.g_hz >= 0.5e6)]
    for lo, hi in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 4.0), (1.0, 4.0)):
        p_ = pos[(pos.g_hz >= lo * 1e6) & (pos.g_hz < hi * 1e6)]
        g = np.array([strongly_coupled(s, f, thr, g_min=0.0) for s, f in zip(p_.stats, p_.ref)])
        ok = np.isfinite(g)
        res[f"tpr_{lo:g}-{hi:g}"] = dict(n=int(len(p_)), tpr=float(np.mean(ok)) if len(p_) else None, median_ratio=float(np.median(g[ok] / (p_.g_hz.values[ok] / 1e6))) if ok.any() else None)
    json.dump(res, open(OUT / "sensitivity_null_threshold.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
