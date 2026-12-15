"""Gate 2b: finite-focus calibrated SV/DIMS and BOE Table-1 HAL surfaces."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import yaml

from src.eye_model import ParametricEye, Retina
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens, load_lenses
from src.metrics.optical_metrics import evaluate_system, add_sv_attenuation


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/lenses.yaml")
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--skip-convergence", action="store_true")
    args = parser.parse_args()
    config = load_lenses(args.config)
    eye = ParametricEye(target_refraction_d=config["common"]["prescription_d"], retina=Retina())
    radius = calibrate_carrier(eye, config)
    lenses = {name: SpectacleLens(name, config, radius) for name in ["SV", "DIMS", "HAL"]}
    geometries = [lenses[n].geometry_report() for n in ["DIMS", "HAL"]]
    if any(g["overlapping_pairs"] for g in geometries):
        raise ValueError("Source-literal geometry overlaps: strict Gate 2b cannot pass. Run step2b_diagnose.py for the source audit; the default config explicitly regularizes rings 2/3/4.")
    output = ROOT/"outputs"
    output.mkdir(exist_ok=True)
    print(f"AL={eye.al_mm:.6f} mm; calibrated carrier rear radius={radius:.9f} mm")
    print("Scenario   Field Lens      f_lens  Dtotal(D) Dcarrier(D) Dlenslet(D) Fmyopic IQRlens(D) MTF6")
    rows, results = [], {}
    conditions = [("distance", float(a), {}) for a in range(0, 36, 5)]
    conditions.append(("reading", 0., dict(gaze_y_deg=-15., accomm_lag_D=1.,
                                          near_distance_mm=config["common"]["reading_distance_mm"])))
    for scenario, angle, settings in conditions:
        for name, lens in lenses.items():
            system = EyeLensSystem(eye, lens, **settings)
            result = evaluate_system(system, angle, grid_size=args.grid_size)
            if result.metrics["max_smooth_phase_step_waves"] > .5:
                raise ArithmeticError(f"{scenario}/{angle}/{name}: phase undersampled; increase --grid-size")
            if 1-result.metrics["n_defocus_rays"]/result.metrics["n_rays"] > .005:
                raise ArithmeticError("Too many seam-crossing differential rays")
            results[scenario, angle, name] = result
            add_sv_attenuation(result, results[scenario, angle, "SV"])
            row = dict(scenario=scenario, gaze_x_deg=settings.get("gaze_x_deg", 0.),
                       gaze_y_deg=settings.get("gaze_y_deg", 0.),
                       near_distance_mm=settings.get("near_distance_mm", float("inf")),
                       accomm_lag_D=settings.get("accomm_lag_D", 0.),
                       rear_radius_mm=radius, **result.metrics)
            rows.append(row)
            m = result.metrics
            print(f"{scenario:9s} {angle:5.0f} {name:5s} {m['f_lenslet']:7.4f} {m['D_mean_total']:10.4f} {m['D_mean_carrier']:11.4f} {m['D_mean_lenslet']:11.4f} {m['F_myopic']:7.4f} {m['IQR_D_lenslet']:10.4f} {m['MTF_6_cpd']:8.4f}", flush=True)
    write_csv(output/"step2_lens_validation.csv", rows)
    (output/"step2_lenses_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    # Three composite panels: dual layout maps, dual-metric field curves, MTFs.
    fig = plt.figure(figsize=(19, 6.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.1])
    layout_gs = gs[0].subgridspec(1, 2)
    for k, name in enumerate(["DIMS", "HAL"]):
        ax = fig.add_subplot(layout_gs[k])
        extent = 17 if name == "DIMS" else 30
        coords = np.linspace(-extent, extent, 701)
        xx, yy = np.meshgrid(coords, coords)
        _, _, _, ids, power = lenses[name].surface(np.column_stack([xx.ravel(), yy.ravel()]))
        image = np.ma.masked_where(ids.reshape(xx.shape) < 0, power.reshape(xx.shape))
        im = ax.imshow(image, extent=[-extent, extent, -extent, extent], origin="lower", cmap="turbo", norm=Normalize(0., 6.))
        ax.add_patch(plt.Circle((0, 0), lenses[name].spec["clear_radius_mm"], fill=False, ls="--", color="black", lw=.7))
        ax.set(title=f"{name}: front cap add", xlabel="x (mm)", ylabel="y (mm)" if k == 0 else "", aspect="equal")
        ax.set_xticks([-15, 0, 15])
        ax.set_yticks([-15, 0, 15])
        if k == 1:
            fig.colorbar(im, ax=ax, label="Local ray-slope add (D)", shrink=.55, fraction=.06)
    ax = fig.add_subplot(gs[1])
    twin = ax.twinx()
    colors = {"SV": "#333333", "DIMS": "#0072B2", "HAL": "#D55E00"}
    fields = np.arange(0, 36, 5)
    for name in lenses:
        ms = [results["distance", float(a), name].metrics for a in fields]
        ax.plot(fields, [m["F_myopic"] for m in ms], "o-", color=colors[name], label=f"{name}: F myopic")
        twin.plot(fields, [m["D_mean_total"] for m in ms], "--", color=colors[name], label=f"{name}: mean D")
    ax.set(xlabel="Field eccentricity (deg)", ylabel="Energy fraction D < -0.50 D", ylim=(0, 1.05), title="Defocus dose: solid F, dashed mean D")
    twin.set_ylabel("Mean ray-slope defocus (D)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=.25)
    ax = fig.add_subplot(gs[2])
    for angle, style in [(15., "-"), (25., "--")]:
        for name in lenses:
            res = results["distance", angle, name]
            ax.plot(res.frequencies_cpd, res.mtf, style, color=colors[name], label=f"{name} {angle:.0f} deg")
    ax.set(xlim=(0, 30), ylim=(0, 1), xlabel="Spatial frequency (cycles/degree)", ylabel="Radially averaged MTF", title="Finite pupil: solid 15 deg, dashed 25 deg")
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)
    fig.suptitle("Gate 2b: best-MTF carrier, BOE HAL surfaces, 4 mm pupil, 555 nm", fontsize=14)
    fig.savefig(output/"step2_lens_validation.png", dpi=180)
    plt.close(fig)
    # Save phase, pupil, defocus and OPL so PSF/MTF can be reconstructed exactly.
    arrays = {}
    for scenario, angle, name in [(s, a, n) for s, a in [("distance", 15.), ("distance", 25.), ("reading", 0.)] for n in lenses]:
        z = results[scenario, angle, name]
        prefix = f"{scenario}_{angle:g}_{name}"
        for key, value in {"opd_mm": z.opd_mm, "pupil": z.pupil, "defocus_D": z.defocus_d,
                           "lenslet_id": z.lenslet_ids, "mtf": z.mtf, "reference_opl_mm": z.reference_opl_mm,
                           "image_defocus_D": z.image_defocus_d, "sampling_mm": z.sampling_mm,
                           "hessian_defocus_D": z.hessian_defocus_d,
                           "hessian_image_defocus_D": z.hessian_image_defocus_d,
                           "physical_stop_xy_mm": z.stop_xy_mm}.items():
            arrays[f"{prefix}_{key}"] = value
    arrays["frequencies_cpd"] = next(iter(results.values())).frequencies_cpd
    arrays["wavelength_mm"] = config["common"]["wavelength_nm"]*1e-6
    arrays["fft_padding"] = config["common"]["fft_padding"]
    arrays["primary_defocus_definition"] = "ray-slope secant about carrier/lenslet-vertex ray"
    np.savez_compressed(output/"step2_wavefronts.npz", **arrays)
    write_csv(output/"step2b_geometry_used.csv", geometries)
    write_csv(output/"step2b_hal_layout_used.csv", lenses["HAL"].ring_layout)
    gate = []
    sv0, sv15 = results["distance", 0., "SV"].metrics, results["distance", 15., "SV"].metrics
    gate.extend([dict(check="SV0_mean_defocus", passed=abs(sv0["D_mean_total"]) < .25),
                 dict(check="SV0_myopic_fraction", passed=sv0["F_myopic"] < .2),
                 dict(check="SV0_MTF6_and_above_15deg", passed=sv0["MTF_6_cpd"] > .7 and sv0["MTF_6_cpd"] > sv15["MTF_6_cpd"])])
    for scenario, angle in [("distance", 25.), ("reading", 0.)]:
        hal, dims = [results[scenario, angle, n].metrics for n in ["HAL", "DIMS"]]
        gate.append(dict(check=f"{scenario}_HAL_fraction_and_carrier_contrast", passed=.25 <= hal["f_lenslet"] <= .5 and hal["MTF_6_cpd"] > .03))
        gate.append(dict(check=f"{scenario}_HAL_conditional_IQR", passed=hal["IQR_D_lenslet"] > dims["IQR_D_lenslet"]))
    for g in geometries:
        limits = (.4, .45) if g["lens"] == "DIMS" else (.35, .42)
        gate.append(dict(check=f"{g['lens']}_nonoverlap_and_fill", passed=g["overlapping_pairs"] == 0 and limits[0] <= g["measured_union_fill"] <= limits[1]))
    write_csv(output/"step2b_gate.csv", gate)
    if not all(item["passed"] for item in gate):
        raise AssertionError(f"Gate 2b failed: {[item for item in gate if not item['passed']]}")
    if not args.skip_convergence:
        convergence = []
        # Include a high-field case to test phase sampling beyond displayed MTFs.
        checks = [("distance", 25., {}), ("distance", 35., {}), conditions[-1]]
        for scenario, angle, settings in checks:
            for name, lens in lenses.items():
                baseline = results[scenario, angle, name]
                fine = evaluate_system(EyeLensSystem(eye, lens, **settings), angle, grid_size=385)
                c = dict(scenario=scenario, field_deg=angle, lens=name, coarse_grid=baseline.metrics["grid_size"], fine_grid=385)
                for key in ["D_mean_total", "F_myopic", "IQR_D_total", "MTF_6_cpd"]:
                    c[f"abs_change_{key}"] = abs(fine.metrics[key]-baseline.metrics[key])
                convergence.append(c)
                print("Convergence", c, flush=True)
                if c["abs_change_D_mean_total"] > .1 or c["abs_change_F_myopic"] > .02 or c["abs_change_MTF_6_cpd"] > .02:
                    raise ArithmeticError("Sampling convergence tolerance not met")
        write_csv(output/"step2_sampling_convergence.csv", convergence)
    print("Saved outputs/step2_lens_validation.[png,csv], step2_wavefronts.npz and convergence CSV")


if __name__ == "__main__":
    main()
