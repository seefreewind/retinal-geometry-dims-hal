"""Run from any directory with project Python; write reproducible CSV + PNG."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.constants import WAVELENGTH_NM
from src.eye_model import ParametricEye, Retina
from src.metrics.refraction import power_vector, relative_peripheral_refraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eye-config", type=Path, default=ROOT/"configs/eye.yaml")
    parser.add_argument("--simulation-config", type=Path, default=ROOT/"configs/simulation.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.eye_config.read_text())
    sim = yaml.safe_load(args.simulation_config.read_text())
    if sim["wavelength_nm"] != WAVELENGTH_NM:
        raise ValueError("Step 1 refractive index is defined only at 555 nm")
    fields = np.arange(sim["field_start_deg"], sim["field_stop_deg"]+1e-8, sim["field_step_deg"])
    out = ROOT/"outputs"
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    rows = []
    print("Shape       Field      M(D)    deltaM(D)  deltaJ0(D) deltaJ45(D)")
    for name, params in config["retinas"].items():
        eye = ParametricEye(**config["eye"], retina=Retina(**params))
        baseline = power_vector(eye.refraction_matrix(0))[0]
        if abs(baseline-config["eye"]["target_refraction_d"]) >= 0.05:
            raise AssertionError("Axial refraction exceeds 0.05 D tolerance")
        curve = []
        for angle in fields:
            delta = relative_peripheral_refraction(eye, angle, sim["azimuth_deg"], pupil_step_mm=sim["pupil_step_mm"])
            rows.append([name, float(angle), baseline+delta[0], *delta])
            curve.append(delta[0])
            print(f"{name:10s} {angle:5.0f} {baseline+delta[0]:10.4f} {delta[0]:10.4f} {delta[1]:11.4f} {delta[2]:12.4f}")
        x = np.linspace(-8, 8, 400)
        axes[0].plot(x, eye.retina.z(x, 0, eye.al_mm)-eye.al_mm, label=name)
        axes[1].plot(fields, curve, "o-", label=name)
    axes[0].set(xlabel="Retinal horizontal x (mm)", ylabel="z - AL (mm; posterior positive)", title="Retinal meridional profiles (y=0)")
    axes[0].set_aspect("equal", adjustable="box")
    axes[1].set(xlabel="Field eccentricity (deg)", ylabel="Relative peripheral refraction delta M (D)", title="Bare schematic eye, 555 nm, differential pupil")
    axes[1].axhline(0, color="gray", lw=0.8)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    with (out/"step1_rpr_validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shape", "field_deg", "M_D", "delta_M_D", "delta_J0_D", "delta_J45_D"])
        writer.writerows(rows)
    fig.savefig(out/"step1_rpr_validation.png", dpi=180)
    plt.close(fig)
    print(f"AL = {eye.al_mm:.6f} mm; saved outputs/step1_rpr_validation.[png,csv]")


if __name__ == "__main__":
    main()
