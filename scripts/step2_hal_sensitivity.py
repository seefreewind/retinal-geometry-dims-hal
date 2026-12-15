"""Historical Step-2 surrogate sensitivity, explicitly separate from BOE HAL."""

import copy
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eye_model import ParametricEye
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens, load_lenses
from src.metrics.optical_metrics import evaluate_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-surrogate", action="store_true", required=True)
    parser.parse_args()
    eye = ParametricEye()
    config = load_lenses(ROOT/"configs/archive/lenses_step2_surrogate.yaml")
    radius = calibrate_carrier(eye, config)
    rows = []
    for gamma in [.4, .65, .7, .8]:
        modified = copy.deepcopy(config)
        modified["HAL"]["edge_aspheric_fraction"] = gamma
        for ring in modified["HAL"]["rings"]:
            ring["Q"] = gamma*ring["R_mm"]**2/(modified["HAL"]["diameter_mm"]/2)**2-1
        for field in [20., 25.]:
            result = evaluate_system(EyeLensSystem(eye, SpectacleLens("HAL", modified, radius)),
                                     field, grid_size=193, fft_padding=2)
            row = dict(edge_aspheric_fraction=gamma, field_deg=field, grid_size=193,
                       **{k: result.metrics[k] for k in ["D_mean_total", "IQR_D_total", "IQR_D_lenslet", "MTF_6_cpd"]})
            rows.append(row)
            print(row, flush=True)
    output = ROOT/"outputs"
    output.mkdir(exist_ok=True)
    with (output/"step2_hal_asphericity_sensitivity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
