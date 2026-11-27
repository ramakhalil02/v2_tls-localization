"""How much of the recall of each detector at a given coupling strength is chance?  Same held-out maps as Table I; the detections of
each map are shifted cyclically by a random offset (positions then unrelated to the defects) and the recall is recomputed."""
import sys, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from tls_localization.benchmark import load_grids, recall_by_g, run_set, split_grids
from tls_localization.config import SCENARIOS, SEED_OFFSET
from tls_localization.matching import shifted_list
OUT = ROOT / "results" / "explore"; OUT.mkdir(parents=True, exist_ok=True); _, held = split_grids(load_grids()); rng = np.random.default_rng(0)
BN = ["10-20", "20-30", "30-50", "50-100", "100-200", "200-500", "500-1000", "1000-3100"]; rows = []
for s in SCENARIOS:
    f = OUT / f"held_out_{s}.pkl"
    if not f.exists(): pickle.dump(run_set(held, s, SEED_OFFSET["held_out"], None, (2.5,), (31,), (2.0,)), open(f, "wb"))
    res = pickle.load(open(f, "rb"))
    for label, key in (("1D-DRF", "drf_k2.5"), ("2D-CV", "cv2d_w31_f2")):
        real, _ = recall_by_g(res, key); null = np.zeros(len(real)); n_sh = 20
        for _ in range(n_sh):
            sh = [dict(r, detections={key: shifted_list(np.asarray(r["detections"][key]), r["f0"], r["f0"] + r["span"], rng)}) for r in res]
            null += recall_by_g(sh, key)[0] / n_sh
        for b in ("30-50", "50-100", "100-200", "200-500"):
            i = BN.index(b); rows.append(dict(scenario=s, detector=label, g_bin_khz=b, recall=real[i], recall_of_random_positions=null[i], excess=real[i] - null[i]))
T = pd.DataFrame(rows); T.to_csv(OUT / "chance_recall.csv", index=False); pd.set_option("display.width", 200)
print(T.pivot_table(index=["scenario", "g_bin_khz"], columns="detector", values=["recall", "recall_of_random_positions", "excess"]).round(2).reindex(["30-50", "50-100", "100-200", "200-500"], level=1).to_string())
print("\ndetections per map:", {(s, k): round(float(np.mean([len(r['detections'][k]) for r in pickle.load(open(OUT / f'held_out_{s}.pkl', 'rb'))])), 1) for s in SCENARIOS for k in ('drf_k2.5', 'cv2d_w31_f2')})
