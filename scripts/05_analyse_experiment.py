#!/usr/bin/env python
"""Analysis of the experimental maps (manuscript). Needs the maps, which are not part of this repository.

--stage detect       per-map detections of both detectors, strengths, loss, background T1 (resumable: results/cache/experiment.pkl)
        contrasts    trimmed versus untrimmed (Welch, device-stratified permutation, device bootstrap), strengths of the 1D-DRF fits
        contrasts2d  the same with the calibrated 2D-CV strength (needs results/benchmark/strength_calibration.json from 04 --part calibration)
        comparison   consensus / exclusive detections, agreement against chance, junction-area check, robustness, tail selection, T1
        sensitivity  count comparison for a range of detector parameters
        splithalf    split-half replication: detections and strengths in two independent halves of every map (resumable)
        all          the four stages in this order
--data DIR           folder with Untrimmed/ and Trimmed/ (default: $TLS_DATA_ROOT)
--areas FILE         optional JSON with per-qubit junction sizes (uuid, jj1_size, jj2_size); without it the area check is skipped
Random generators: seed 11 for the permutation cuts of 2D-CV (in map order), seed 31 for the group tests, seed 3 for the
sensitivity table; each block of the analysis starts its own generator, as in the analysis behind the paper.
Runtime on the 52 maps: detect about 5 min, contrasts 3.5 min, contrasts2d 3 min, comparison 30 s, sensitivity 4 min, splithalf 6 min.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from _common import RESULTS, out_dir

from tls_localization import experiment as ex
from tls_localization import replication as rp
from tls_localization.config import MIN_TIME_POINTS
from tls_localization.io import load_swap_maps_from_root

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="all", choices=["detect", "contrasts", "contrasts2d", "comparison", "sensitivity", "splithalf", "all"])
ap.add_argument("--data", default=os.environ.get("TLS_DATA_ROOT"))
ap.add_argument("--areas", default=None)
ap.add_argument("--time-budget", type=float, default=0, help="stop the detect stage after this many seconds (rerun to continue); 0 = no limit")
args = ap.parse_args()
out = out_dir("experiment")
CACHE = RESULTS / "cache" / "experiment.pkl"
CACHE.parent.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
want = lambda s: args.stage in (s, "all")


def load_records():
    if not args.data:
        raise SystemExit("no data: pass --data or set TLS_DATA_ROOT (see docs/data.md)")
    return load_swap_maps_from_root(args.data)


def load_areas():
    if not args.areas:
        return None
    return {r["uuid"]: round((r["jj1_size"] ** 2 + r["jj2_size"] ** 2) / 1e6, 4) for r in json.load(open(args.areas))}


if want("detect"):
    state = pickle.load(open(CACHE, "rb")) if CACHE.exists() else dict(results={}, rng_state=None)
    rng = np.random.default_rng(11)
    if state["rng_state"] is not None:
        rng.bit_generator.state = state["rng_state"]       # resume with the generator where it stopped
    t0, records = time.time(), load_records()
    for rec in records:
        if rec["uuid"] in state["results"]:
            continue
        state["results"][rec["uuid"]] = ex.analyse_map(rec, rng)
        state["rng_state"] = rng.bit_generator.state
        pickle.dump(state, open(CACHE, "wb"))
        if args.time_budget and time.time() - t0 > args.time_budget:
            print(f"time budget reached: {len(state['results'])} of {len(records)} maps done, rerun to continue")
            raise SystemExit(0)
    print(f"detect: {len(state['results'])} maps")

if want("contrasts") or want("contrasts2d") or want("comparison"):
    results = pickle.load(open(CACHE, "rb"))["results"]
    CAL_FILE = RESULTS / "benchmark" / "strength_calibration.json"
    calibration = json.load(open(CAL_FILE)) if CAL_FILE.exists() else None
    D, DET = ex.build_tables(results, load_areas(), calibration)
    Lg = D[D.long_map].reset_index(drop=True)
    D.to_csv(out / "maps.csv", index=False)
    DET.to_csv(out / "detections.csv", index=False)
    print(f"{len(D)} maps; primary sample {len(Lg)} (>= {MIN_TIME_POINTS} time points): {Lg.group.value_counts().to_dict()}; devices {Lg.dev.nunique()}")

if want("contrasts"):
    C, S, outlier = ex.group_contrasts(Lg, np.random.default_rng(31))
    C.to_csv(out / "contrasts.csv", index=False)
    S.to_csv(out / "group_summary.csv")
    json.dump(outlier, open(out / "loss_outlier.json", "w"))
    print(C.round(3).to_string(index=False))

if want("contrasts2d"):
    if calibration is None:
        raise SystemExit("run scripts/04_stress_tests.py --part calibration first")
    C2, _, _ = ex.group_contrasts(Lg, np.random.default_rng(31), ex.CONTRASTS_2D)
    C2.to_csv(out / "contrasts_2d_strength.csv", index=False)
    print(C2.round(3).to_string(index=False))

if want("comparison"):
    rng = np.random.default_rng(31)
    counts, CLS, PA, pair_stats = ex.classify_detections(results, Lg)
    counts.to_csv(out / "classification.csv", index=False)
    CLS.to_csv(out / "detection_classes.csv", index=False)
    PA.to_csv(out / "matched_pairs.csv", index=False)
    json.dump(pair_stats, open(out / "matched_pairs.json", "w"))
    AG = ex.agreement_vs_chance(results, Lg, rng)
    AG.to_csv(out / "agreement.csv", index=False)
    if Lg.area.notna().any():
        AR, ct, area_counts = ex.area_analysis(Lg, rng)
        AR.to_csv(out / "area.csv", index=False)
        ct.to_csv(out / "area_group_counts.csv")
        json.dump(area_counts, open(out / "area_counts.json", "w"))
    ex.robustness_all_maps(D, rng).to_csv(out / "robust_all_maps.csv", index=False)
    strength = {s: pd.read_csv(RESULTS / "benchmark" / f"strength_accuracy_{s}.csv") for s in "AB" if (RESULTS / "benchmark" / f"strength_accuracy_{s}.csv").exists()}
    if strength:
        ex.tail_selection(strength).to_csv(out / "tail_selection.csv", index=False)
    json.dump(ex.relaxation_summary(DET, Lg), open(out / "relaxation.json", "w"), indent=1)
    print(CLS.groupby(["method", "cls"]).ratio.median().round(2).to_dict()); print(pair_stats); print(AG.round(3).to_string(index=False))

if want("sensitivity"):
    SENS = RESULTS / "cache" / "sensitivity.pkl"
    state = pickle.load(open(SENS, "rb")) if SENS.exists() else None
    rng = np.random.default_rng(3)
    if state is None:
        long_maps = [r for r in load_records() if len(r["t_s"]) >= MIN_TIME_POINTS]
        D = ex.sensitivity_per_map(long_maps, rng)
        state = dict(D=D, rows=[], rng_state=rng.bit_generator.state)
        pickle.dump(state, open(SENS, "wb"))
    rng.bit_generator.state = state["rng_state"]
    t0 = time.time()
    for col in ex.sensitivity_columns(state["D"]):
        if col in {r["setting"] for r in state["rows"]}:
            continue
        state["rows"].append(ex.sensitivity_row(state["D"], col, rng))
        state["rng_state"] = rng.bit_generator.state
        pickle.dump(state, open(SENS, "wb"))
        if args.time_budget and time.time() - t0 > args.time_budget:
            print(f"time budget reached: {len(state['rows'])} of {len(ex.sensitivity_columns(state['D']))} settings done, rerun to continue")
            raise SystemExit(0)
    S = pd.DataFrame(state["rows"])
    S.to_csv(out / "sensitivity.csv", index=False)
    print(S.round(3).to_string(index=False))

if want("splithalf"):
    SH = RESULTS / "cache" / "splithalf_real.pkl"
    state = pickle.load(open(SH, "rb")) if SH.exists() else {}
    t0 = time.time()
    for i, r in enumerate([r for r in load_records() if len(r["t_s"]) >= MIN_TIME_POINTS]):
        if r["uuid"] in state:
            continue
        fr = r["freqs"]
        state[r["uuid"]] = dict(group=r["group"], f0=fr[0], span=fr[-1] - fr[0], halves=rp.analyse_halves(r, 5000 + i))
        pickle.dump(state, open(SH, "wb"))
        if args.time_budget and time.time() - t0 > args.time_budget:
            print(f"time budget reached: {len(state)} maps done, rerun to continue")
            raise SystemExit(0)
    R = rp.reappearance_table(state, np.random.default_rng(0))
    R.to_csv(out / "split_half_experimental.csv", index=False)
    S = rp.strength_agreement_table({"experimental": state})
    S.to_csv(out / "split_half_strengths_experimental.csv", index=False)
    print(R.round(2).to_string(index=False)); print(S.round(2).to_string(index=False))
