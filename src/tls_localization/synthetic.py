"""Write a synthetic dataset in the JSON format of the experimental maps (docs/data.md).

Anyone can run the whole analysis (scripts/05_analyse_experiment.py) on it without access to the confidential data. The two groups
are drawn from the same distribution, so no treatment effect is to be expected in the comparison.

    python -m tls_localization.synthetic --outdir data/example --n-per-group 6
"""
import argparse
import json
from pathlib import Path

from .benchmark import load_grids, simulate
from .config import SCENARIOS

EXAMPLE_SEED_OFFSET = 123_000
GROUPS = ("Untrimmed", "Trimmed")


def write_example_dataset(outdir, n_per_group=6, n_devices=3, grids=None):
    """Simulate n_per_group maps per group (scenario B: with early-time structure) on the acquisition grids of the table and write
    them as <outdir>/<group>/<uuid>.json. Every device carries qubits of both groups. Returns the list of files."""
    grids = load_grids() if grids is None else grids
    outdir, files = Path(outdir), []
    for gi, group in enumerate(GROUPS):
        (outdir / group).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_group):
            n = gi * n_per_group + i
            rec, _ = simulate(1, SCENARIOS["B"], grids.iloc[(3 * n + gi) % len(grids)], n, EXAMPLE_SEED_OFFSET)
            doc = dict(pulse_duration=rec["t_s"].tolist(), frequencies=rec["freqs"].tolist(),
                       data={str(k): rec["Z"][:, k].tolist() for k in range(rec["Z"].shape[1])},
                       controlled_device=f"SYNTHETIC-DEVICE-{i % n_devices + 1}", measured_transmon=f"Transmon-{n + 1}")
            path = outdir / group / f"synthetic-{group.lower()}-{i + 1:02d}.json"
            json.dump(doc, open(path, "w"))
            files.append(path)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", default="data/example")
    ap.add_argument("--n-per-group", type=int, default=6)
    ap.add_argument("--n-devices", type=int, default=3)
    a = ap.parse_args()
    print(f"wrote {len(write_example_dataset(a.outdir, a.n_per_group, a.n_devices))} maps to {a.outdir}")
