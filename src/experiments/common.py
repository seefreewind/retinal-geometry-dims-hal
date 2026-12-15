"""Shared execution policy: fixed seeds, independent eyes, CPU-limited pools."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import copy
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).parents[2]
OUT = ROOT/"outputs"
_signature_files = [ROOT/"configs/cohort.yaml", ROOT/"configs/lenses.yaml", ROOT/"configs/lenses_literal_table.yaml"]
_signature_files += sorted((ROOT/"src/eye_model").glob("*.py"))+sorted((ROOT/"src/lens_model").glob("*.py"))+sorted((ROOT/"src/metrics").glob("*.py"))
_signature_files += [Path(__file__), ROOT/"scripts/step3_virtual_cohort.py", ROOT/"scripts/step3_sobol_gsa.py"]
ENGINE_SIGNATURE = hashlib.sha256(b"".join(p.read_bytes() for p in _signature_files)).hexdigest()[:20]
CHECKPOINTS = ROOT/".cache"/"step3_checkpoints"/ENGINE_SIGNATURE
METRICS = ["D_mean_total", "D_mean_carrier", "D_mean_lenslet", "F_myopic", "F_moderate", "F_excessive",
           "IQR_D_lenslet", "MTF_6_cpd", "MTF_band", "delta_F_myopic", "delta_D_mean",
           "delta_MTF_band", "delta_MTF_rel", "flip_to_myopic", "flip_to_hyperopic", "f_lenslet"]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: raise ValueError(f"No data for {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def batch_config(grid, literal=False):
    from src.lens_model import load_lenses
    c = load_lenses(ROOT/("configs/lenses_literal_table.yaml" if literal else "configs/lenses.yaml"))
    c["common"]["calibration_grid_size"] = grid
    return c


def run_lenses(eye, config, radius, field_deg, settings=None, grid=129, pupil=4.):
    from src.lens_model import SpectacleLens
    from src.eye_model.finite_bundle import EyeLensSystem
    from src.metrics.optical_metrics import evaluate_system, add_sv_attenuation
    results = {}
    for name in ["SV", "DIMS", "HAL"]:
        lens = SpectacleLens(name, config, radius)
        system = EyeLensSystem(eye, lens, **(settings or {}))
        result = evaluate_system(system, field_deg, grid_size=grid, pupil_diameter_mm=pupil,
                                 fft_padding=2, compute_hessian=False)
        add_sv_attenuation(result, results.get("SV", result))
        results[name] = result
    return results


def gate_grid():
    gate = json.loads((OUT/"step3_gate3a.json").read_text())
    if not gate["grid_passed"]: raise RuntimeError("Gate 3a grid did not pass")
    return int(gate.get("production_grid", gate["selected_grid"]))
