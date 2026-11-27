"""Analysis of the experimental maps: detections, strengths, relaxation times and the comparison of the two qubit groups.

Order of the analysis (scripts/05_analyse_experiment.py):
    analyse_maps      per-map detections of both detectors, Lorentzian strengths, span-integrated loss, background T1
    build_tables      per-map and per-detection tables
    group_contrasts   trimmed versus untrimmed (Welch test, device-stratified permutation test, device bootstrap)
    classify_detections, agreement_vs_chance, area_analysis, robustness_all_maps, tail_selection, relaxation_summary
Statistical procedures consume their random generator in the order in which they are called; keep the order of the script to
reproduce the numbers of the paper.
"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import CV2D, DRF, MIN_TIME_POINTS
from .detectors import decay_rate_curve, detect_cv2d, detect_drf, drf_background, run_scores, runs
from .matching import match_one_to_one, shifted_list
from .stats import device_bootstrap_ci, group_values, stratified_permutation_p
from .strength import apply_score_calibration, fit_lorentzian, span_loss_khz

METHODS = (("1D-DRF", "drf"), ("2D-CV", "cv"))


def device_label(controlled_device):
    """Short device label: the part after '322-' of the controlled-device string (the full string if it does not contain it)."""
    return controlled_device.split("322-")[1] if "322-" in controlled_device else controlled_device


# ------------------------------------------------------------------ per-map detections
def analyse_map(rec, rng, drf=DRF, cv=CV2D):
    """Both detectors on one record. 2D-CV is only run on maps with at least MIN_TIME_POINTS time points. `rng` is used for the
    permutation cut of 2D-CV only."""
    fr = rec["freqs"]
    span = fr[-1] - fr[0]
    long_map = len(rec["t_s"]) >= MIN_TIME_POINTS
    G = decay_rate_curve(rec)
    base, sigma = drf_background(G)
    f_d, excess = detect_drf(G, fr, drf.k, base, sigma)
    sigma_local = sigma.ffill().bfill().to_numpy()
    t1_at = lambda f: float(1e6 / G[int(np.argmin(np.abs(fr - f)))])
    row = dict(group=rec["group"], uuid=rec["uuid"], device=rec.get("device", "?"), n_time=len(rec["t_s"]), n_freq=len(fr), span_GHz=span / 1e9,
               long_map=long_map, L=span_loss_khz(excess, fr), T1_bg=float(np.median(1e6 / G[excess == 0])) if (excess == 0).sum() > 10 else np.nan,
               fmin=fr[0], fmax=fr[-1], f_drf=f_d)
    row["fit_drf"] = [fit_lorentzian(fr, excess, f, sigma_local, significance_at="fit") for f in f_d]
    row["T1_drf"] = [t1_at(f) for f in f_d]
    if long_map:
        f_c, res_cv, cut = detect_cv2d(rec, rng, cv.window, cv.floor_rate, cv.alpha, cv.n_permutations, cv.localisation)
        S_cv = run_scores(res_cv, runs((res_cv.z > cut) & (res_cv.rate >= cv.floor_rate)), fr)       # integrated excess rate of every run
        row.update(f_cv=f_c, S_cv=S_cv, th_cal=cut, mean_rho=np.nan, T1_cv=[t1_at(f) for f in f_c],
                   fit_cv=[fit_lorentzian(fr, excess, f, sigma_local, significance_at="detection") for f in f_c])
    return row


# ------------------------------------------------------------------ tables
def build_tables(results, areas=None, calibration=None):
    """Per-map table D and per-detection table DET from the output of analyse_map.
    areas: optional {uuid: junction area}; without it the area column is NaN.
    calibration: optional score calibration (strength.fit_score_calibration); adds the calibrated 2D-CV strength I_cal of every detection and
    the per-map columns L2d_kHz (span-integrated loss of the 2D-CV runs), Itot_cal_per_GHz and n_cal11, n_cal5e11, n_cal12 (defects above
    1e11, 5e11, 1e12 Hz^2)."""
    D = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, np.ndarray))} for r in results.values()])
    D["dev"] = D.device.map(device_label)
    D["area"] = D.uuid.map(areas) if areas else np.nan
    rows = []
    for u, r in results.items():
        for meth, fk, fitk, t1k, sk in (("1D-DRF", "f_drf", "fit_drf", "T1_drf", None), ("2D-CV", "f_cv", "fit_cv", "T1_cv", "S_cv")):
            if fk not in r:
                continue
            scores = r[sk] if sk else [np.nan] * len(r[fk])
            for f, fit, t1, sc in zip(r[fk], r[fitk], r[t1k], scores):
                rows.append(dict(uuid=u, group=r["group"], method=meth, f_Hz=f, T1_us=t1, S=sc, **fit))
    DET = pd.DataFrame(rows).merge(D[["uuid", "dev", "area", "span_GHz", "long_map"]], on="uuid")
    for cut, nm in ((1e11, "hi11"), (1e12, "hi12")):
        for meth, tag in METHODS:
            D[f"n_{nm}_{tag}"] = D.uuid.map(DET[(DET.method == meth) & DET.sig & (DET.I >= cut)].groupby("uuid").size()).fillna(0)
    for meth, tag in METHODS:
        sel, sel_sig = DET[DET.method == meth], DET[(DET.method == meth) & DET.sig]
        D[f"n_{tag}"] = D.uuid.map(sel.groupby("uuid").size()).fillna(0)
        D[f"n_sig_{tag}"] = D.uuid.map(sel_sig.groupby("uuid").size()).fillna(0)
        D[f"r_{tag}"] = D[f"n_{tag}"] / D.span_GHz
        D[f"I_tot_{tag}"] = D.uuid.map(sel_sig.groupby("uuid").I.sum()).fillna(0)
        D[f"I_med_{tag}"] = D.uuid.map(sel_sig.groupby("uuid").I.median())
    D.loc[~D.long_map, [c for c in D.columns if c.endswith("_cv")]] = np.nan
    if calibration is not None:
        m2 = DET.method == "2D-CV"
        DET["I_cal"] = np.nan
        DET.loc[m2, "I_cal"] = apply_score_calibration(DET.loc[m2, "S"].values, calibration)
        g2 = DET[m2].groupby("uuid")
        D["L2d_kHz"] = D.uuid.map(g2.S.sum()).fillna(0) / (D.span_GHz * 1e9) / 1e3
        D["Itot_cal_per_GHz"] = D.uuid.map(g2.I_cal.sum()).fillna(0) / D.span_GHz
        for cut, nm in ((1e11, "cal11"), (5e11, "cal5e11"), (1e12, "cal12")):
            D[f"n_{nm}"] = D.uuid.map(DET[m2 & (DET.I_cal >= cut)].groupby("uuid").size()).fillna(0)
        D.loc[~D.long_map, ["L2d_kHz", "Itot_cal_per_GHz", "n_cal11", "n_cal5e11", "n_cal12"]] = np.nan
    return D, DET


# ------------------------------------------------------------------ group comparison
def _pooled(col):
    return lambda d: d[col].sum() / d.span_GHz.sum()


# (label, key, statistic, kind of ratio, column used by the Welch test)
CONTRASTS = [
    ("1D-DRF detections per qubit", "n_drf", lambda d: d.n_drf.mean(), "T/U", "n_drf"),
    ("2D-CV detections per qubit", "n_cv", lambda d: d.n_cv.mean(), "T/U", "n_cv"),
    ("1D-DRF detections per GHz", "r_drf", lambda d: d.r_drf.mean(), "T/U", "r_drf"),
    ("2D-CV detections per GHz", "r_cv", lambda d: d.r_cv.mean(), "T/U", "r_cv"),
    ("Span-integrated loss L, mean (kHz)", "L_mean", lambda d: d.L.mean(), "U/T", "L"),
    ("Span-integrated loss L, median (kHz)", "L_med", lambda d: d.L.median(), "U/T", "L"),
    ("1D-DRF strong tail I >= 1e11 Hz^2, per GHz", "hi11_drf", _pooled("n_hi11_drf"), "U/T", "n_hi11_drf"),
    ("1D-DRF strong tail I >= 1e12 Hz^2, per GHz", "hi12_drf", _pooled("n_hi12_drf"), "U/T", "n_hi12_drf"),
    ("2D-CV strong tail I >= 1e11 Hz^2, per GHz", "hi11_cv", _pooled("n_hi11_cv"), "U/T", "n_hi11_cv"),
    ("2D-CV strong tail I >= 1e12 Hz^2, per GHz", "hi12_cv", _pooled("n_hi12_cv"), "U/T", "n_hi12_cv"),
    ("Background T1, median (us)", "T1", lambda d: d.T1_bg.median(), "T/U", "T1_bg"),
]


# the same comparison with the calibrated 2D-CV strength (needs build_tables(..., calibration=...))
CONTRASTS_2D = [
    ("2D-CV span-integrated loss, mean (kHz)", "L2d_mean", lambda d: d.L2d_kHz.mean(), "U/T", "L2d_kHz"),
    ("2D-CV span-integrated loss, median (kHz)", "L2d_med", lambda d: d.L2d_kHz.median(), "U/T", "L2d_kHz"),
    ("2D-CV total calibrated strength per GHz (Hz^2)", "Itot_cal", lambda d: (d.Itot_cal_per_GHz * d.span_GHz).sum() / d.span_GHz.sum(), "U/T", "Itot_cal_per_GHz"),
    ("2D-CV defects with I >= 1e11 Hz^2 per GHz", "cal11", _pooled("n_cal11"), "U/T", "n_cal11"),
    ("2D-CV defects with I >= 5e11 Hz^2 per GHz", "cal5e11", _pooled("n_cal5e11"), "U/T", "n_cal5e11"),
    ("2D-CV defects with I >= 1e12 Hz^2 per GHz", "cal12", _pooled("n_cal12"), "U/T", "n_cal12"),
]


def group_contrasts(Lg, rng, contrasts=None):
    """Trimmed versus untrimmed on the primary sample Lg. Returns (contrast table, group summary, outlier statement); the last two are
    None when a list other than CONTRASTS is given."""
    standard = contrasts is None
    contrasts = CONTRASTS if standard else contrasts
    rows = []
    for name, key, fn, kind, col in contrasts:
        u, t = group_values(Lg, fn)
        lo, hi = device_bootstrap_ci(Lg, fn, kind, rng)
        a, b = Lg[Lg.group == "Untrimmed"][col], Lg[Lg.group == "Trimmed"][col]
        rows.append(dict(quantity=name, key=key, n=len(Lg), untrimmed=u, trimmed=t, kind=kind, ratio=(t / u if kind == "T/U" else u / t), ci_lo=lo, ci_hi=hi,
                         p_strat=stratified_permutation_p(Lg, fn, rng), p_welch=sps.ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue))
    if not standard:
        return pd.DataFrame(rows), None, None
    summary = Lg.groupby("group")[["n_drf", "n_cv", "r_drf", "r_cv", "L", "n_sig_drf", "n_sig_cv"]].agg(["mean", "std", "median"]).T
    mx = Lg.loc[Lg.L.idxmax()]
    ux, tx = group_values(Lg.drop(Lg.L.idxmax()), lambda d: d.L.mean())
    outlier = dict(L_max=float(mx.L), L_max_group=mx.group, mean_U_without=float(ux), mean_T_without=float(tx), ratio_without=float(ux / tx))
    return pd.DataFrame(rows), summary, outlier


# ------------------------------------------------------------------ the two detectors against each other
def classify_detections(results, Lg, tolerances_mhz=(5, 10, 25)):
    """Consensus / exclusive counts per qubit and tolerance; per-detection classes at 10 MHz with the depression ratio
    T1(detection)/T1(background); strengths of matched pairs. Returns (counts per group, classes, pairs, pair statistics)."""
    long_ids = set(Lg.uuid)
    t1_bg = dict(zip(Lg.uuid, Lg.T1_bg))
    rows_c, pairs_all, cls_rows = [], [], []
    for u, r in results.items():
        if u not in long_ids:
            continue
        fd, fc = np.asarray(r["f_drf"]), np.asarray(r["f_cv"])
        for tol in tolerances_mhz:
            pr = match_one_to_one(fd, fc, tol * 1e6)
            rows_c.append(dict(uuid=u, group=r["group"], tol_MHz=tol, consensus=len(pr), drf_only=len(fd) - len(pr), cv_only=len(fc) - len(pr)))
            if tol == 10:
                for i, j in pr:
                    pairs_all.append(dict(uuid=u, group=r["group"], I_drf=r["fit_drf"][i]["I"], I_cv=r["fit_cv"][j]["I"], sig_drf=r["fit_drf"][i]["sig"],
                                          sig_cv=r["fit_cv"][j]["sig"], df_MHz=abs(fd[i] - fc[j]) / 1e6))
    for u, r in results.items():
        if u not in long_ids:
            continue
        fd, fc = np.asarray(r["f_drf"]), np.asarray(r["f_cv"])
        pr = match_one_to_one(fd, fc, 10e6)
        md_, mc_ = {i for i, _ in pr}, {j for _, j in pr}
        for i in range(len(fd)):
            cls_rows.append(dict(uuid=u, group=r["group"], method="1D-DRF", cls="consensus" if i in md_ else "1D-DRF-exclusive", T1_us=r["T1_drf"][i], ratio=r["T1_drf"][i] / t1_bg[u]))
        for j in range(len(fc)):
            cls_rows.append(dict(uuid=u, group=r["group"], method="2D-CV", cls="consensus" if j in mc_ else "2D-CV-exclusive", T1_us=r["T1_cv"][j], ratio=r["T1_cv"][j] / t1_bg[u]))
    counts = pd.DataFrame(rows_c).groupby(["tol_MHz", "group"])[["consensus", "drf_only", "cv_only"]].mean().reset_index()
    PA = pd.DataFrame(pairs_all)
    both = PA[PA.sig_drf & PA.sig_cv & (PA.I_drf > 0) & (PA.I_cv > 0)]
    pair_stats = dict(n_pairs=int(len(PA)), n_both_sig=int(len(both)), pearson_log=float(sps.pearsonr(np.log10(both.I_drf), np.log10(both.I_cv))[0]),
                      slope=float(sps.linregress(np.log10(both.I_drf), np.log10(both.I_cv)).slope), median_ratio=float(np.median(both.I_cv / both.I_drf)))
    return counts, pd.DataFrame(cls_rows), PA, pair_stats


def agreement_vs_chance(results, Lg, rng, tolerances_mhz=(5, 10, 25), n_shifts=150):
    """Fraction of 1D-DRF detections matched by 2D-CV within the tolerance, against 2D-CV lists shifted at random."""
    long_ids = set(Lg.uuid)
    rows = []
    for tol in tolerances_mhz:
        obs, nl, pv = [], [], []
        for u, r in results.items():
            if u not in long_ids:
                continue
            fd, fc = np.asarray(r["f_drf"]), np.asarray(r["f_cv"])
            if len(fc) == 0 or len(fd) == 0:
                continue
            o = len(match_one_to_one(fd, fc, tol * 1e6)) / len(fd)
            null = [len(match_one_to_one(fd, shifted_list(fc, r["fmin"], r["fmax"], rng), tol * 1e6)) / len(fd) for _ in range(n_shifts)]
            obs.append(o)
            nl.append(np.mean(null))
            pv.append((np.sum(np.array(null) >= o) + 1) / (n_shifts + 1))
        rows.append(dict(tol_MHz=tol, recall_obs=np.mean(obs), recall_null=np.mean(nl), frac_maps_p05=np.mean(np.array(pv) < 0.05), n_maps=len(obs)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ junction area (only a confound check)
def area_analysis(Lg, rng, n_boot=1500):
    """Spearman correlation of the per-qubit fitted strength with the junction area, and how many areas contain both groups."""
    rows = []
    for col, nm in (("I_tot_drf", "total fitted strength per map (1D-DRF)"), ("I_med_drf", "median fitted strength per map (1D-DRF)"),
                    ("I_med_cv", "median fitted strength per map (2D-CV)")):
        x, y = Lg.area.values, Lg[col].values
        ok = np.isfinite(y)
        rho, p = sps.spearmanr(x[ok], y[ok])
        bs = [sps.spearmanr(x[ok][i], y[ok][i])[0] for i in (rng.integers(0, ok.sum(), ok.sum()) for _ in range(n_boot))]
        rows.append(dict(quantity=nm, rho=rho, ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5), p=p, n=int(ok.sum())))
    AR = pd.DataFrame(rows)
    AR["min_detectable_rho"] = np.tanh((1.96 + 0.84) / np.sqrt(len(Lg) - 3))
    ct = pd.crosstab(Lg.area, Lg.group)
    both = ct[(ct.Trimmed > 0) & (ct.Untrimmed > 0)]
    return AR, ct, dict(n_areas=int(len(ct)), n_areas_both=int(len(both)), n_qubits_in_areas_both=int(both.sum().sum()), n_qubits=int(len(Lg)))


def robustness_all_maps(D, rng, n=1500):
    """1D-DRF results on all maps, including the two short ones excluded from the primary sample."""
    rows = []
    for name, key, fn, kind in (("1D-DRF detections per GHz (52 maps)", "r52", lambda d: d.r_drf.mean(), "T/U"),
                                ("Loss L, median (52 maps)", "L52m", lambda d: d.L.median(), "U/T"),
                                ("Loss L, mean (52 maps)", "L52", lambda d: d.L.mean(), "U/T")):
        u, t = group_values(D, fn)
        rows.append(dict(quantity=name, key=key, n=len(D), untrimmed=u, trimmed=t, ratio=(t / u if kind == "T/U" else u / t), p_strat=stratified_permutation_p(D, fn, rng, n)))
    return pd.DataFrame(rows)


def tail_selection(strength_tables):
    """What a cut on the fitted strength selects in simulation. strength_tables: {scenario: DataFrame(g, ratio)} from
    benchmark.strength_accuracy (ratio = I_fit / I_true)."""
    rows = []
    for scn, est in strength_tables.items():
        est = est.copy()
        est["I_true"] = np.pi ** 2 * est.g ** 2
        est["I_fit"] = est.ratio * est.I_true
        for cut in (1e11, 1e12):
            sel = est[est.I_fit >= cut]
            rows.append(dict(scenario=scn, I_cut=cut, n_selected=len(sel), median_true_g_kHz=sel.g.median() / 1e3, frac_true_g_below_100kHz=(sel.g < 100e3).mean(),
                             frac_true_g_below_200kHz=(sel.g < 200e3).mean(), share_of_defects_g_ge_500kHz_selected=(est[est.g >= 500e3].I_fit >= cut).mean(),
                             share_of_defects_g_ge_200kHz_selected=(est[est.g >= 200e3].I_fit >= cut).mean()))
    return pd.DataFrame(rows)


def relaxation_summary(DET, Lg):
    """Median over qubits of the median T1 at the detections of each method and group, and the median background T1."""
    out = {}
    for meth in ("1D-DRF", "2D-CV"):
        for g in ("Untrimmed", "Trimmed"):
            out[f"{meth}|{g}"] = float(DET[(DET.method == meth) & (DET.group == g) & DET.long_map].groupby("uuid").T1_us.median().median())
    for g in ("Untrimmed", "Trimmed"):
        out[f"background|{g}"] = float(Lg[Lg.group == g].T1_bg.median())
    return out


# ------------------------------------------------------------------ sensitivity of the count comparison to the parameters
EXTRA_DRF = (("1D-DRF window = 25, k = 2.5", dict(window=25)), ("1D-DRF window = 100, k = 2.5", dict(window=100)),
             ("1D-DRF quantile = 0.10, k = 2.5", dict(quantile=0.10)), ("1D-DRF quantile = 0.25, k = 2.5", dict(quantile=0.25)))


def sensitivity_per_map(records, rng, drf_ks=(2.0, 2.5, 3.0, 4.0), windows=(21, 31, 51, 101), floors_khz=(1.0, 2.0, 3.0), extra_drf=EXTRA_DRF):
    """Detection density per GHz of every qubit for a range of parameters of both detectors. `records` are the maps with at least
    MIN_TIME_POINTS time points. The generator is used by the permutation cut of 2D-CV, map after map and window after window.
    Column order matters for the tests that follow (they use the generator column after column): 1D-DRF thresholds, 2D-CV
    windows and floors, then the extra 1D-DRF variants."""
    from .detectors import peak_positions, permutation_cut, runs, weighted_persistence
    rows = []
    for r in records:
        fr = r["freqs"]
        span = (fr[-1] - fr[0]) / 1e9
        row = dict(uuid=r["uuid"], group=r["group"], device=r.get("device", "?"), span=span)
        G = decay_rate_curve(r)
        base, sigma = drf_background(G)
        for k in drf_ks:
            row[f"1D-DRF k = {k:g}"] = len(detect_drf(G, fr, k, base, sigma)[0]) / span
        for w in windows:
            res = weighted_persistence(r["Z"], r["t_s"], w)
            cut = permutation_cut(res, rng)
            for fl in (floors_khz if w == CV2D.window else (CV2D.floor_khz,)):
                row[f"2D-CV, window = {w}, floor = {fl:g} kHz"] = len(runs((res.z > cut) & (res.rate >= fl * 1e3))) / span
        for name, kw in extra_drf:
            b2, s2 = drf_background(G, kw.get("window", DRF.rolling_window), kw.get("quantile", DRF.baseline_quantile))
            row[name] = len(detect_drf(G, fr, DRF.k, b2, s2)[0]) / span
        rows.append(row)
    D = pd.DataFrame(rows)
    D["dev"] = D.device.map(device_label)
    return D


def sensitivity_columns(D):
    return [c for c in D.columns if c.startswith(("1D-DRF", "2D-CV"))]


def sensitivity_row(D, col, rng, n=1500):
    """Trimmed/untrimmed comparison of one setting: group means, ratio, device-stratified permutation p-value."""
    u, t = D[D.group == "Untrimmed"][col].mean(), D[D.group == "Trimmed"][col].mean()
    return dict(setting=col, untrimmed=u, trimmed=t, ratio=t / u, p_strat=stratified_permutation_p(D, lambda d: d[col].mean(), rng, n))
