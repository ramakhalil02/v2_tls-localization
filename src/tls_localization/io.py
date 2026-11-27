"""Loading experimental SWAP maps.

One JSON file per qubit (schema in docs/data.md). A record is a plain dict with the keys
    group, file, uuid, device, transmon, t_s, t_us, freqs, Z
where Z has shape (time, frequency) and the frequencies are in ascending order.
"""
import json
from pathlib import Path

import numpy as np


def load_swap_maps(data_dirs):
    """Load all maps from {group label: directory}. Files are read in sorted order within each group."""
    records = []
    for group, folder in data_dirs.items():
        for fp in sorted(Path(folder).glob("*.json")):
            with open(fp) as f:
                d = json.load(f)
            t_s = np.array(d["pulse_duration"], dtype=float)
            freqs = np.array(d["frequencies"], dtype=float)
            keys = sorted(d["data"], key=int)
            Z = np.array([d["data"][k] for k in keys], dtype=float).T
            if freqs[0] > freqs[-1]:
                freqs, Z = freqs[::-1], Z[:, ::-1]
            records.append(dict(group=group, file=fp.name, uuid=fp.stem, device=d.get("controlled_device", "?"),
                                transmon=d.get("measured_transmon", "?"), t_s=t_s, t_us=t_s * 1e6, freqs=freqs, Z=Z))
    return records


def load_swap_maps_from_root(root, groups=("Untrimmed", "Trimmed")):
    """Convenience wrapper for a root folder with one sub-folder per group."""
    return load_swap_maps({g: Path(root) / g for g in groups})


def load_metadata(path):
    """Optional per-qubit metadata (device, junction sizes), a JSON list with the map uuid in 'uuid'. Not needed for detection."""
    with open(path) as f:
        return {r["uuid"]: r for r in json.load(f)}
