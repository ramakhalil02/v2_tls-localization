"""Synthetic benchmark: simulate maps with known defects, run the detectors, score them against the truth.

Scoring: the tuning range is cut into bins of 10 MHz. A bin is positive if it holds a defect with g >= g0
(50 kHz), negative if it holds none above g_lo (20 kHz), and predicted positive if it contains a detection. This gives recall,
precision, F1 and the number of false-alarm bins per map. Recovery of individual defects as a function of g counts a defect as
recovered if a detection lies within max(5 MHz, 2 HWHM).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ACQUISITION, CV2D, DRF, SCENARIOS, SCORING, SEED_BASE, STRONG_DEFECT_SEED
from .detectors import decay_rate_curve, detect_drf, drf_background, localise, permutation_cut, run_centres, run_scores, runs, weighted_persistence
from .generator import build_freq_axis, build_time_axis, make_record, sample_population, simulate_map
from .matching import shifted_list
from .strength import fit_lorentzian

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN = SCORING.bin_mhz * 1e6
G0 = SCORING.g0_khz * 1e3
G_LO = SCORING.g_lo_khz * 1e3
G_BINS = np.array(SCORING.g_bins_khz) * 1e3


# ------------------------------------------------------------------ grids
def load_grids(path=None):
    """Acquisition-grid table: one row per experimental map (time axis, frequency axis, noise, background T1).
    Default: $TLS_GRID_CSV, else data/acquisition_grids.csv in the repository."""
    path = Path(path or os.environ.get("TLS_GRID_CSV", REPO_ROOT / "data" / "acquisition_grids.csv"))
    return pd.read_csv(path)


def split_grids(grids):
    """Development grids (every second grid, at most 20, used to select parameters) and held-out grids (the first 24 of the others,
    used to report)."""
    dev_idx = list(range(0, len(grids), 2))[:ACQUISITION.n_development_maps]
    development = grids.iloc[dev_idx].reset_index(drop=True)
    held_out = grids.iloc[[i for i in range(len(grids)) if i not in dev_idx]].head(ACQUISITION.n_held_out_maps).reset_index(drop=True)
    return development, held_out


# ------------------------------------------------------------------ simulation and detection
def simulate(scenario_index, amp_sd, grid, n, offset, **kw):
    """Map number n on `grid`. seed = SEED_BASE + offset + 1000 * scenario_index + n. Keywords: hwhm (median HWHM in MHz),
    noise_mult, defect_free. Returns (record, seed)."""
    seed = SEED_BASE + offset + 1000 * scenario_index + n
    fr = build_freq_axis(grid.f0_GHz, grid.span_MHz, grid.n_freq)
    tls = None if kw.get("defect_free") else sample_population(fr[-1] - fr[0], fr[0], np.random.default_rng(seed), kw.get("hwhm"))
    rec = make_record(grid, amp_sd, seed, noisy=True, tls=tls, noise_mult=kw.get("noise_mult", 1.0),
                      hwhm_median_mhz=kw.get("hwhm"), defect_free=kw.get("defect_free", False))
    return rec, seed


def detect_all(rec, seed, ks=(DRF.k,), windows=(CV2D.window,), floors_khz=(CV2D.floor_khz,), keep_curve=False, localisation=CV2D.localisation):
    """Run 1D-DRF for every k and 2D-CV for every (window, floor) on one record.
    Returns {name: detection frequencies}; names are drf_k{k}, cv2d_w{window}_f{floor_khz} (with the suffix _{localisation} if the
    localisation rule is not the default of the configuration). The permutation cut of each window uses
    a fresh generator seeded with seed + 5, so it does not depend on which other settings are run."""
    out = {}
    fr = rec["freqs"]
    if ks:
        G = decay_rate_curve(rec)
        base, sigma = drf_background(G)
        for k in ks:
            out[f"drf_k{k:g}"], excess = detect_drf(G, fr, k, base, sigma)
            if keep_curve and k == ks[0]:
                out["drf_curve"] = excess          # excess-rate curve of the first k, used for strength fits
    for w in windows:
        res = weighted_persistence(rec["Z"], rec["t_s"], w)
        cut = permutation_cut(res, np.random.default_rng(seed + 5))
        suffix = "" if localisation == CV2D.localisation else f"_{localisation}"
        for fl in floors_khz:
            out[f"cv2d_w{w}_f{fl:g}{suffix}"] = localise(runs((res.z > cut) & (res.rate >= fl * 1e3)), res.z, fr, localisation)
    return out


def run_set(grids, scenario, offset, n_max=None, ks=(DRF.k,), windows=(CV2D.window,), floors_khz=(CV2D.floor_khz,), keep_curve=False, localisation=CV2D.localisation, **kw):
    """Simulate and analyse one map per grid for one scenario ('A' or 'B'). Returns a list of dicts
    (f0, span, truth, detections)."""
    names = list(SCENARIOS)
    i, sd = names.index(scenario), SCENARIOS[scenario]
    results = []
    for n, g in (grids.head(n_max) if n_max else grids).iterrows():
        rec, seed = simulate(i, sd, g, n, offset, **kw)
        results.append(dict(f0=rec["f0"], span=rec["span"], truth=rec["truth"], detections=detect_all(rec, seed, ks, windows, floors_khz, keep_curve, localisation)))
    return results


# ------------------------------------------------------------------ scoring
def bin_confusion(truth, f0, span, det, g0=G0):
    """[TP, FN, FP, TN] over the 10 MHz bins of one map."""
    nb = int(np.ceil(span / BIN)) + 1
    idx = lambda f: np.clip(((np.asarray(f) - f0) // BIN).astype(int), 0, nb - 1)
    pos, gray, pred = np.zeros(nb, bool), np.zeros(nb, bool), np.zeros(nb, bool)
    pos[idx(truth["f_hz"][truth["g_hz"] >= g0])] = True
    gray[idx(truth["f_hz"][(truth["g_hz"] >= G_LO) & (truth["g_hz"] < g0)])] = True
    if len(det):
        pred[idx(det)] = True
    neg = ~pos & ~(gray & ~pos)
    return np.array([(pos & pred).sum(), (pos & ~pred).sum(), (neg & pred).sum(), (neg & ~pred).sum()])


def pooled(results, name, g0=G0):
    """Recall, precision, F1, false-alarm bins per map and detections per map for detector `name`, pooled over maps."""
    TP, FN, FP, TN = sum(bin_confusion(r["truth"], r["f0"], r["span"], r["detections"][name], g0) for r in results)
    rec, prec = TP / max(TP + FN, 1), TP / max(TP + FP, 1)
    return dict(TP=TP, FN=FN, FP=FP, TN=TN, recall=rec, precision=prec, FPR=FP / max(FP + TN, 1), FP_per_map=FP / len(results),
                F1=2 * prec * rec / max(prec + rec, 1e-9), detections_per_map=np.mean([len(r["detections"][name]) for r in results]))


def _hits_by_g(truth, det):
    """Per bin of g: number of defects recovered by the detections `det` (one detection per defect, strongest defects first) and the
    number of defects, for one map."""
    hit, tot = np.zeros(len(G_BINS) - 1), np.zeros(len(G_BINS) - 1)
    det, used = np.asarray(det), set()
    for j in np.argsort(-truth["g_hz"]):
        b = np.searchsorted(G_BINS, truth["g_hz"][j]) - 1
        if b < 0 or b >= len(hit):
            continue
        tot[b] += 1
        if len(det):
            dd = np.abs(det - truth["f_hz"][j])
            jj = int(np.argmin(dd))
            if dd[jj] <= max(SCORING.match_tol_floor_mhz * 1e6, 2 * truth["hwhm_hz"][j]) and jj not in used:
                used.add(jj)
                hit[b] += 1
    return hit, tot


def recall_by_g(results, name):
    """Fraction of defects recovered in each bin of g (a defect is recovered if a detection lies within max(5 MHz, 2 HWHM))."""
    hit, tot = np.zeros(len(G_BINS) - 1), np.zeros(len(G_BINS) - 1)
    for r in results:
        h, t = _hits_by_g(r["truth"], r["detections"][name])
        hit += h
        tot += t
    return hit / np.maximum(tot, 1), tot


def _hit_arrays(results, name, rng, n_shifts):
    """Per map and bin of g: defects recovered (H), defects (T), and defects recovered by n_shifts randomly shifted copies of the
    detections (N)."""
    real = [_hits_by_g(r["truth"], r["detections"][name]) for r in results]
    H, T = np.array([h for h, _ in real]), np.array([t for _, t in real])
    N = np.array([[_hits_by_g(r["truth"], shifted_list(np.asarray(r["detections"][name], float), r["f0"], r["f0"] + r["span"], rng))[0] for r in results] for _ in range(n_shifts)])
    return H, T, N


def _excess(H, T, N, idx):
    tot = np.maximum(T[idx].sum(0), 1)
    return H[idx].sum(0) / tot, N[:, idx, :].sum(1).mean(0) / tot


def _bin_labels():
    return [f"{a / 1e3:g}-{b / 1e3:g}" for a, b in zip(G_BINS[:-1], G_BINS[1:])]


def chance_corrected_recall(results, name, rng, n_shifts=20, n_boot=1000):
    """Recall per bin of g, the recall of the same detections shifted cyclically by a random offset (positions unrelated to the
    defects, same number of detections), and their difference with a 95% bootstrap interval over maps. A detector that returns many
    detections recovers some defects by coincidence; the excess is what it actually detects."""
    H, T, N = _hit_arrays(results, name, rng, n_shifts)
    rec, chance = _excess(H, T, N, np.arange(len(results)))
    boot = np.array([np.subtract(*_excess(H, T, N, rng.integers(0, len(results), len(results)))) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(g_bin_khz=_bin_labels(), n_defects=T.sum(0).astype(int), recall=rec, chance_recall=chance, excess=rec - chance, ci_lo=lo, ci_hi=hi))


def chance_corrected_difference(results, name_a, name_b, rng, n_shifts=20, n_boot=1000):
    """Excess recall of detector a minus that of detector b per bin of g, with a 95% interval from a bootstrap over maps that
    resamples the same maps for both detectors (a paired comparison)."""
    Ha, T, Na = _hit_arrays(results, name_a, rng, n_shifts)
    Hb, _, Nb = _hit_arrays(results, name_b, rng, n_shifts)
    ex = lambda H, N, idx: np.subtract(*_excess(H, T, N, idx))
    full = np.arange(len(results))
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(results), len(results))
        boot.append(ex(Ha, Na, idx) - ex(Hb, Nb, idx))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(g_bin_khz=_bin_labels(), n_defects=T.sum(0).astype(int), excess_a=ex(Ha, Na, full), excess_b=ex(Hb, Nb, full),
                             difference=ex(Ha, Na, full) - ex(Hb, Nb, full), ci_lo=lo, ci_hi=hi))


def bootstrap_f1_difference(results, name_a, name_b, rng, n_boot=1000):
    """Median and 90% interval of F1(a) - F1(b), resampling maps."""
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(results), len(results))
        r2 = [results[j] for j in idx]
        d.append(pooled(r2, name_a)["F1"] - pooled(r2, name_b)["F1"])
    return float(np.median(d)), float(np.percentile(d, 5)), float(np.percentile(d, 95))


# ------------------------------------------------------------------ strength accuracy and strongly coupled defects
def strength_accuracy(results, g_min=30e3):
    """Per-defect ratio of the fitted I_TLS (Lorentzian on the 1D-DRF excess curve at the true position) to the true pi^2 g^2.
    `results` must come from run_set(..., keep_curve=True)."""
    rows = []
    for r_ in results:
        tr, cur = r_["truth"], r_["detections"]["drf_curve"]
        freqs = build_freq_axis_from(r_)
        for j in np.where(tr["g_hz"] >= g_min)[0]:
            rows.append(dict(g=tr["g_hz"][j], ratio=fit_lorentzian(freqs, cur, tr["f_hz"][j])["I"] / tr["I_true"][j]))
    return pd.DataFrame(rows)


def build_freq_axis_from(result):
    """Frequency axis of a run_set result (stored as f0 and span, with the channel count of the curve)."""
    n = len(result["detections"]["drf_curve"])
    return result["f0"] + np.linspace(0.0, result["span"], n)


def detections_with_strength(rec, seed):
    """2D-CV detections of one record with the two strength estimates of each: the integrated rate S of the run (2D alone) and the
    Lorentzian area of the 1D-DRF excess curve at the detection."""
    fr = rec["freqs"]
    res = weighted_persistence(rec["Z"], rec["t_s"])
    cut = permutation_cut(res, np.random.default_rng(seed + 5))
    reg = runs((res.z > cut) & (res.rate >= CV2D.floor_rate))
    pos, S = run_centres(reg, fr), run_scores(res, reg, fr)
    G = decay_rate_curve(rec)
    base, sigma = drf_background(G)
    _, excess = detect_drf(G, fr, DRF.k, base, sigma)
    sg = sigma.ffill().bfill().to_numpy()
    return pos, S, np.array([fit_lorentzian(fr, excess, f, sg, significance_at="detection")["I"] for f in pos])


def strength_rows(grids, scenario, offset, n_max=None):
    """Simulate one map per grid, detect with 2D-CV and keep, for every detection within 5 MHz of a defect with g >= 50 kHz,
    (S, 1D area, true pi^2 g^2, g). Returns a DataFrame with the scenario and the map number."""
    i, sd = list(SCENARIOS).index(scenario), SCENARIOS[scenario]
    rows = []
    for n, g in (grids.head(n_max) if n_max else grids).iterrows():
        rec, seed = simulate(i, sd, g, n, offset)
        pos, S, I1 = detections_with_strength(rec, seed)
        tr = rec["truth"]
        keep = tr["g_hz"] >= 50e3
        ft, gt = tr["f_hz"][keep], tr["g_hz"][keep]
        for f, s_, i_ in zip(pos, S, I1):
            if len(ft) and np.min(np.abs(ft - f)) <= 5e6:
                j = int(np.argmin(np.abs(ft - f)))
                rows.append(dict(scenario=scenario, map=n, S=s_, I_1d=i_, I_true=np.pi ** 2 * gt[j] ** 2, g_hz=gt[j]))
    return pd.DataFrame(rows)


def strength_estimator_accuracy(held_out, calibrations):
    """Accuracy of strength estimates against the truth on held-out rows. `calibrations` maps a label to (column, calibration or None);
    a calibration is a dict from fit_score_calibration. Returns one row per estimator and scenario."""
    from scipy import stats
    from .strength import apply_score_calibration
    out = []
    for label, (col, cal) in calibrations.items():
        for sc in list(SCENARIOS) + ["both"]:
            d = held_out if sc == "both" else held_out[held_out.scenario == sc]
            d = d[(d[col] > 0) & np.isfinite(d[col])]
            est = d[col].values if cal is None else apply_score_calibration(d[col].values, cal)
            err = np.log10(est / d.I_true.values)
            out.append(dict(estimator=label, scenario=sc, n=len(d), spearman_with_truth=stats.spearmanr(d[col], d.I_true)[0], median_log10_error=np.median(err),
                            spread_log10_IQR=np.subtract(*np.percentile(err, [75, 25])), within_factor_2=np.mean(np.abs(err) < np.log10(2)), within_factor_3=np.mean(np.abs(err) < np.log10(3))))
    return pd.DataFrame(out)


def _oscillation_frequency(t_s, y, fine):
    tf = t_s[fine]
    dtf = np.median(np.diff(tf))
    y = y - np.polyval(np.polyfit(tf * 1e6, y, 3), tf * 1e6)
    F = np.abs(np.fft.rfft(y * np.hanning(len(y)), len(y) * 16))
    q = np.fft.rfftfreq(len(y) * 16, dtf) / 1e6
    m = q > 0.3
    return q[m][np.argmax(F[m])]


def strong_defect_test(grid, n_maps=12):
    """Eight strongly coupled defects (g = 0.3-3 MHz, narrow lines) per map, simulated with exact dynamics (coherent) and as a
    control with the same extra decay but no oscillation. Returns one row per defect: whether each detector found it, and the
    splitting read from the oscillation frequency (coherent maps only)."""
    t_s = build_time_axis(grid.n_coarse, grid.t_max_us)
    fr = build_freq_axis(grid.f0_GHz, grid.span_MHz, grid.n_freq)
    fine = (t_s >= 0.02e-6) & (t_s <= 2.0e-6)
    rows = []
    for n in range(n_maps):
        rng = np.random.default_rng(STRONG_DEFECT_SEED + n)
        K = 8
        f_t = fr[0] + 25e6 + 85e6 * np.arange(K) + rng.uniform(-10e6, 10e6, K)
        tls = dict(f=f_t, g=np.exp(rng.uniform(np.log(0.3e6), np.log(3e6), K)), hwhm=np.exp(rng.uniform(np.log(0.1e6), np.log(0.5e6), K)),
                   t1_tls=np.full(K, 10e-6))
        for coherent in (True, False):
            sm = simulate_map(fr, t_s, tls, grid.T1_in_us, grid.noise_late_sigma, 0.0, 100 + n, noisy=True, coherent=coherent)
            rec = dict(Z=sm["Z"], freqs=fr, t_s=t_s)
            det = detect_all(rec, n - 5)          # seed + 5 = n: the generator of the permutation cut is default_rng(n)
            for j in range(K):
                col = int(np.argmin(np.abs(fr - f_t[j])))
                row = dict(coherent=coherent, g_MHz=tls["g"][j] / 1e6, oscillatory=bool(sm["truth"]["oscillatory"][j]))
                for name, key in (("drf", f"drf_k{DRF.k:g}"), ("cv2d", f"cv2d_w{CV2D.window}_f{CV2D.floor_khz:g}")):
                    row[name] = bool(len(det[key]) and np.min(np.abs(det[key] - f_t[j])) <= 5e6)
                if coherent:
                    row["g_osc_MHz"] = min(_oscillation_frequency(t_s, sm["Z"][fine, cc], fine) for cc in range(col - 3, col + 4))
                rows.append(row)
    return pd.DataFrame(rows)
