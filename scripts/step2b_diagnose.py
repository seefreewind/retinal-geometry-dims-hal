"""Reproduce old baseline; audit physical focus, OSA Zernikes, LSA and Table 1."""

import copy
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eye_model import ParametricEye
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier, calibrate_carrier_paraxial
from src.lens_model import SpectacleLens, load_lenses
from src.metrics.optical_metrics import evaluate_system
from src.metrics.wavefront import axial_lsa, fit_zernikes, through_focus


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    output = ROOT/"outputs"
    output.mkdir(exist_ok=True)
    eye = ParametricEye()
    old = load_lenses(ROOT/"configs/archive/lenses_step2_surrogate.yaml")
    current = load_lenses()
    r_old = calibrate_carrier_paraxial(eye, old)
    r_parax = calibrate_carrier_paraxial(eye, current)
    r_best = calibrate_carrier(eye, current)
    rows, coefficients, focus_rows = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for label, config, radius in [("old_Step2_paraxial", old, r_old),
                                   ("BOE_carrier_paraxial", current, r_parax),
                                   ("BOE_carrier_best_MTF", current, r_best)]:
        system = EyeLensSystem(eye, SpectacleLens("SV", config, radius))
        result = evaluate_system(system)
        fit = fit_zernikes(result)
        coeff = fit["clinical_coefficients_um"]
        lsa = axial_lsa(system)
        zernike_m = -4*np.sqrt(3)*coeff[2, 0]/lsa["entrance_pupil_radius_mm"]**2
        d, scores, mtf6 = through_focus(result, np.linspace(-.8, .4, 61))
        best_trial = d[np.argmax(scores)]
        # Corneal-plane paraxial correction after the actual finite-focus carrier.
        back_power = 1000*(1-system.lens.n)/radius
        front_power = 1000*(system.lens.n-1)/system.lens.front_radius_mm
        vertex_power = back_power+front_power/(1-config["common"]["center_thickness_mm"]*front_power/(1000*system.lens.n))
        at_cornea = vertex_power/(1-config["common"]["vertex_distance_mm"]*vertex_power/1000)
        paraxial_residual = eye.target_refraction_d-at_cornea
        row = dict(stage=label, back_radius_mm=radius, C20_um=float(coeff[2, 0]), C40_um=float(coeff[4, 0]),
                   C60_um=float(coeff[6, 0]), zernike_defocus_D=float(zernike_m),
                   ray_slope_mean_D=result.metrics["D_mean_total"], hessian_mean_D=result.metrics["D_hessian_mean_total"],
                   F_myopic=result.metrics["F_myopic"], MTF_6_cpd=result.metrics["MTF_6_cpd"],
                   best_additional_trial_D=float(best_trial), paraxial_residual_D=float(paraxial_residual),
                   carrier_back_vertex_power_D=float(vertex_power), corneal_equivalent_carrier_D=float(at_cornea),
                   effective_best_focus_residual_D=float(best_trial), **lsa)
        rows.append(row)
        print(row, flush=True)
        for (n, m), value in coeff.items():
            coefficients.append(dict(stage=label, n=n, m=m, clinical_C_um=float(value),
                                     propagation_OPD_C_um=float(fit["phase_coefficients_um"][n, m])))
        for trial, score, value in zip(d, scores, mtf6):
            focus_rows.append(dict(stage=label, trial_D=float(trial), mean_MTF_6_15=float(score), MTF_6_cpd=float(value)))
        axes[0].plot(d, scores, label=label)
        rho = np.linalg.norm(result.stop_xy_mm, axis=2)[result.accepted]
        order = np.argsort(rho)
        axes[1].plot(rho[order][::25], result.defocus_d[result.accepted][order][::25], label=label)
    axes[0].set(xlabel="Additional entrance trial lens (D)", ylabel="Mean MTF 6-15 cpd", title="Through-focus: physical SV reference")
    axes[1].set(xlabel="Physical pupil radius (mm)", ylabel="Ray-slope longitudinal power (D)", title="Axial ray-slope defocus, not local Hessian")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=.25)
    fig.savefig(output/"step2b_focus_diagnostics.png", dpi=180)
    plt.close(fig)
    write_csv(output/"step2b_focus_diagnostics.csv", rows)
    write_csv(output/"step2b_zernike_coefficients.csv", coefficients)
    write_csv(output/"step2b_through_focus.csv", focus_rows)
    geometry = [SpectacleLens(name, current, r_best).geometry_report() for name in ["DIMS", "HAL"]]
    literal = load_lenses(ROOT/"configs/lenses_literal_table.yaml")
    literal_lens = SpectacleLens("HAL", literal, r_best)
    raw = literal_lens.geometry_report()
    raw["lens"] = "HAL_literal_Table1"
    geometry.append(raw)
    write_csv(output/"step2b_geometry.csv", geometry)
    write_csv(output/"step2b_hal_ring_layout.csv", SpectacleLens("HAL", current, r_best).ring_layout)
    for row in geometry:
        print("Geometry", row)


if __name__ == "__main__":
    main()
