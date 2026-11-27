"""Internal replication by splitting every map into two halves (alternating time rows).

The readout noise of the two halves is independent; a real defect, and any structure common to the map (column-to-column scatter,
weak defects, the early-time structure), is shared. A detection that reappears in the other half is therefore not a pixel-noise artefact,
and strengths measured in different halves, also by different methods, do not share the noise or the selection of one fitted curve.
The test cannot tell a real defect from structure common to both halves. Only repeated scans are fully independent.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .config import CV2D, DRF
from .detectors import decay_rate_curve, detect_drf, drf_background, permutation_cut, run_centres, run_scores, runs, weighted_persistence
from .matching import match_one_to_one, shifted_list
from .strength import fit_lorentzian

TOL = 10e6      # matching tolerance (the one of the paper)
PAIRS = [("1D-DRF -> 1D-DRF", "f1", "f1"), ("2D-CV -> 2D-CV", "f2", "f2"), ("1D-DRF -> 2D-CV", "f1", "f2"), ("2D-CV -> 1D-DRF", "f2", "f1")]


def halves(rec):
    """The two halves of a record: even and odd rows of the time axis."""
    return [dict(rec, Z=rec["Z"][p::2], t_s=rec["t_s"][p::2]) for p in (0, 1)]


def analyse_half(h, seed):
    """Both detectors on one half. f1, I1: 1D-DRF detections and Lorentzian areas; f2, S2: 2D-CV detections and integrated rates."""
    fr = h["freqs"]
    G = decay_rate_curve(h)
    base, sigma = drf_background(G)
    f1, excess = detect_drf(G, fr, DRF.k, base, sigma)
    sg = sigma.ffill().bfill().to_numpy()
    I1 = np.array([fit_lorentzian(fr, excess, f, sg, significance_at="fit")["I"] for f in f1])
    res = weighted_persistence(h["Z"], h["t_s"])
    cut = permutation_cut(res, np.random.default_rng(seed))
    reg = runs((res.z > cut) & (res.rate >= CV2D.floor_rate))
    return dict(f1=f1, I1=I1, f2=run_centres(reg, fr), S2=run_scores(res, reg, fr))


def analyse_halves(rec, seed):
    return [analyse_half(h, seed + 100 * k) for k, h in enumerate(halves(rec))]


def _counts(m, ka, kb, rng, n_shifts, truth=None):
    """Both directions (half 1 -> half 2, half 2 -> half 1): detections, those reappearing in the other half, the chance level; with
    `truth` also the split by whether a detection lies within 5 MHz of a defect with g >= 50 kHz."""
    tot = dict(n=0, hit=0, chance=0.0, real_n=0, real_hit=0, false_n=0, false_hit=0)
    for a, b in ((0, 1), (1, 0)):
        A, B = np.asarray(m["halves"][a][ka], float), np.asarray(m["halves"][b][kb], float)
        if len(A) == 0:
            continue
        hit = np.zeros(len(A), bool)
        hit[[i for i, _ in match_one_to_one(A, B, TOL)]] = True
        ch = np.mean([len(match_one_to_one(A, shifted_list(B, m["f0"], m["f0"] + m["span"], rng), TOL)) / len(A) for _ in range(n_shifts)])
        tot["n"] += len(A)
        tot["hit"] += int(hit.sum())
        tot["chance"] += ch * len(A)
        if truth is not None:
            ft = truth["f_hz"][truth["g_hz"] >= 50e3]
            real = np.array([len(ft) > 0 and np.min(np.abs(ft - f)) <= 5e6 for f in A])
            tot["real_n"] += int(real.sum())
            tot["real_hit"] += int((hit & real).sum())
            tot["false_n"] += int((~real).sum())
            tot["false_hit"] += int((hit & ~real).sum())
    return tot


def _pool(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0]}


def reappearance_table(maps, rng, n_shifts=40, n_boot=400, with_truth=False):
    """Fraction of the detections of one half that reappear in the other half (within TOL, one-to-one), the chance level (the other half's
    detections shifted at random), and a 95% bootstrap interval over maps. `maps`: {key: dict(halves, f0, span[, truth])}. With
    `with_truth` the rows are per scenario (key = (scenario, n)) and give the reappearance of real and of other detections."""
    rows = []
    for label, ka, kb in PAIRS:
        groups = {s: [m for k, m in maps.items() if k[0] == s] for s in sorted({k[0] for k in maps})} if with_truth else {"all": list(maps.values())}
        for s, ms in groups.items():
            per = [_counts(m, ka, kb, rng, n_shifts, m.get("truth") if with_truth else None) for m in ms]
            P = _pool(per)
            boot = []
            for _ in range(n_boot):
                Pb = _pool([per[i] for i in rng.integers(0, len(per), len(per))])
                boot.append(Pb["hit"] / max(Pb["n"], 1))
            row = dict(pair=label, group=s, detections=P["n"], reappear=P["hit"] / P["n"], ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), chance=P["chance"] / P["n"])
            if with_truth:
                row.update(real_share=P["real_n"] / P["n"], reappear_if_real=P["real_hit"] / max(P["real_n"], 1), reappear_if_false=P["false_hit"] / max(P["false_n"], 1))
            rows.append(row)
    return pd.DataFrame(rows)


def _strength_pairs(maps, ka, kb, va, vb):
    x, y = [], []
    for m in maps:
        for a, b in ((0, 1), (1, 0)):
            A, B = np.asarray(m["halves"][a][ka], float), np.asarray(m["halves"][b][kb], float)
            for i, j in match_one_to_one(A, B, TOL):
                p, q = m["halves"][a][va][i], m["halves"][b][vb][j]
                if np.isfinite(p) and np.isfinite(q) and p > 0 and q > 0:
                    x.append(p)
                    y.append(q)
    return np.log10(x), np.log10(y)


def strength_agreement_table(sources):
    """Correlation (log scale) of the strengths of detections that reappear in the other half: each estimator against itself in the other
    half (test-retest) and the two estimators in different halves (independent). `sources`: {'simulated': maps, 'experimental': maps}."""
    rows = []
    for label, ka, kb, va, vb in (("1D-DRF area, half against half", "f1", "f1", "I1", "I1"), ("2D-CV rate, half against half", "f2", "f2", "S2", "S2"),
                                  ("1D-DRF area against 2D-CV rate, different halves", "f1", "f2", "I1", "S2")):
        for src, maps in sources.items():
            x, y = _strength_pairs(list(maps.values()), ka, kb, va, vb)
            rows.append(dict(comparison=label, maps=src, pairs=len(x), pearson_r_log=stats.pearsonr(x, y)[0], spearman=stats.spearmanr(x, y)[0], median_ratio=10 ** np.median(y - x)))
    return pd.DataFrame(rows)
