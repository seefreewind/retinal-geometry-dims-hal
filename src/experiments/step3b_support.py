"""Additive Step 3b work: original manifest and every original file stay frozen."""
from src.experiments.common import ROOT, OUT, write_csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

NAMES = ["retinal_shape", "retinal_tilt_deg", "pupil_mm", "lag_D", "down_gaze_deg", "vertex_mm", "frame_slip_mm"]
LENSES = ["DIMS", "HAL"]
METRICS = ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protect_originals():
    manifest = ROOT/"outputs/step3_manifest.json"
    old = json.loads(manifest.read_text())
    records = {r["path"]: r["sha256"] for r in old["files"]}
    records["outputs/step3_manifest.json"] = sha256(manifest)
    target = OUT/"step3b_protected_inputs.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous != records:
            raise RuntimeError("Protected baseline differs from the initial Step 3b snapshot")
    verify_originals(records)
    if not target.exists(): target.write_text(json.dumps(records, indent=2))
    return records


def verify_originals(records=None):
    if records is None:
        records = json.loads((OUT/"step3b_protected_inputs.json").read_text())
    bad = [name for name, expected in records.items() if sha256(ROOT/name) != expected]
    if bad: raise RuntimeError(f"Original Step 3 files changed: {bad}")
    return len(records)


def load_inputs():
    protect_originals()
    metadata = json.loads((OUT/"step3_sobol_execution.json").read_text())
    raw = pd.read_csv(OUT/"step3_sobol_evaluations.csv", float_precision="round_trip").sort_values("sample_id")
    from src.experiments.sobol import saltelli_design
    reconstructed = saltelli_design([metadata["bounds"][n] for n in NAMES], metadata["base_n"]).reshape(-1, len(NAMES))
    if not np.array_equal(raw[NAMES].to_numpy(), reconstructed):
        raise ArithmeticError("Stored and reconstructed Saltelli matrices are not bitwise identical")
    return metadata, raw


def build_system_inputs(x, grid=129):
    from src.experiments.common import batch_config
    from src.eye_model import ParametricEye
    from src.eye_model.cohort_generator import EllipsoidRetina
    shape, tilt, pupil, lag, gaze, vertex, slip = x
    config = batch_config(grid)
    config["common"]["vertex_distance_mm"] = float(vertex)
    config["common"]["offset_y_mm"] = -float(slip)
    ax = 12.628/np.sqrt(1.192)
    eye = ParametricEye(retina=EllipsoidRetina(ax, ax, ax*shape, tilt))
    return eye, config, float(pupil), float(lag), float(gaze)


def rank_indices(values, names=NAMES, bootstrap=2000):
    from src.experiments.sobol import sobol_indices
    first, total, ci = sobol_indices(values, bootstrap=bootstrap)
    rows = []
    if first.ndim == 1:
        first, total, ci = first[:, None], total[:, None], ci[..., None]
    for j in range(first.shape[1]):
        ranks = np.argsort(np.argsort(-total[:, j]))+1
        for i, variable in enumerate(names):
            rows.append(dict(output_index=j, variable=variable, S1=float(first[i, j]), ST=float(total[i, j]),
                             S1_lo=float(ci[0, 0, i, j]), S1_hi=float(ci[1, 0, i, j]),
                             ST_lo=float(ci[0, 1, i, j]), ST_hi=float(ci[1, 1, i, j]), rank_ST=int(ranks[i]),
                             sum_S1=float(first[:, j].sum()), ST_below_S1=bool(total[i, j] < first[i, j])))
    return rows
