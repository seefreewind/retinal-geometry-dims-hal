"""Out-of-nominal grid audit: anatomical tails and wide-pupil GSA corners."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.eye_model import ParametricEye
from src.eye_model.cohort_generator import generate_cohort, eye_from_row, EllipsoidRetina
from src.eye_model.finite_bundle import calibrate_carrier


def main():
    cohort = generate_cohort()
    indices = set()
    for key in ["shape_ratio", "sr_d", "theta_nt_deg"]:
        indices.update([int(np.argmin([r[key] for r in cohort])), int(np.argmax([r[key] for r in cohort]))])
    cases = []
    for i in sorted(indices):
        row = cohort[i]
        e, c = eye_from_row(row), batch_config(193)
        c["common"]["prescription_d"] = row["sr_d"]
        r = calibrate_carrier(e, c)
        cases.append((f"cohort_tail_{i}", e, c, r, 25., {}, 4.))
    nominal = batch_config(193)
    r = calibrate_carrier(ParametricEye(), nominal)
    bounds = np.quantile([x["shape_ratio"] for x in cohort], [.025, .975])
    ax = 12.628/np.sqrt(1.192)
    for shape in bounds:
        for tilt in [-5., 5.]:
            c = copy.deepcopy(nominal)
            c["common"]["vertex_distance_mm"] = 16.
            c["common"]["offset_y_mm"] = -4.
            eye = ParametricEye(retina=EllipsoidRetina(ax, ax, ax*shape, tilt))
            for scenario, field, settings in [("far", 20., dict(gaze_y_deg=-20.)),
                                               ("near", 0., dict(gaze_y_deg=-20., near_distance_mm=400., accomm_lag_D=1.5))]:
                cases.append((f"gsa_{shape:.4f}_{tilt}_{scenario}", eye, c, r, field, settings, 5.5))
    data = []
    for label, e, c, r, field, settings, pupil in cases:
        reference = run_lenses(e, c, r, field, settings, 257, pupil)
        for grid in [97, 129]:
            coarse = run_lenses(e, c, r, field, settings, grid, pupil)
            for name in reference:
                a, b = coarse[name].metrics, reference[name].metrics
                row = dict(case=label, lens=name, grid=grid,
                           error_D=abs(a["D_mean_total"]-b["D_mean_total"]),
                           error_MTF_band=abs(a["MTF_band"]-b["MTF_band"]))
                data.append(row)
        print("Resolution audit", label, flush=True)
    write_csv(OUT/"step3_extended_resolution_audit.csv", data)
    gate = json.loads((OUT/"step3_gate3a.json").read_text())
    qualifying = [g for g in [97, 129] if all(r["error_D"] < .03 and r["error_MTF_band"] < .01 for r in data if r["grid"] == g)]
    gate["extended_qualifying_grids"] = qualifying
    gate["production_grid"] = min(qualifying) if qualifying else 257
    (OUT/"step3_gate3a.json").write_text(json.dumps(gate, indent=2))
    print("EXTENDED GRID", gate["production_grid"], flush=True)


if __name__ == "__main__": main()
