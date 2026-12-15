"""New-regime 129-vs-257 bound check, with the original engine unchanged."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import *


def main():
    meta, _ = load_inputs()
    rows = []
    for shape in meta["bounds"]["retinal_shape"]:
        for tilt in [-5., 5.]:
            x = np.array([shape, tilt, 5.5, 1.5, 20., 16., 4.])
            eye, config, pupil, lag, gaze = build_system_inputs(x)
            settings = dict(gaze_y_deg=-gaze, near_distance_mm=400., accomm_lag_D=lag)
            for side in [-20., 20.]:
                results = {grid: run_lenses(eye, config, meta["fixed_rear_radius_mm"], side, settings, grid, pupil)
                           for grid in [129, 257]}
                for lens in ["SV", "DIMS", "HAL"]:
                    a, b = results[129][lens].metrics, results[257][lens].metrics
                    rows.append(dict(shape=shape, tilt_deg=tilt, field_deg=side, lens=lens,
                                     abs_error_D=abs(a["D_mean_total"]-b["D_mean_total"]),
                                     abs_error_MTF_band=abs(a["MTF_band"]-b["MTF_band"]),
                                     accepted_rays_129=a["n_rays"]))
    write_csv(OUT/"step3b_regime_resolution.csv", rows)
    summary = dict(grid=129, reference_grid=257, cases=len(rows),
                   max_abs_error_D=max(r["abs_error_D"] for r in rows),
                   max_abs_error_MTF_band=max(r["abs_error_MTF_band"] for r in rows))
    summary["D_tolerance_passed"] = summary["max_abs_error_D"] < .03
    summary["MTF_tolerance_passed"] = summary["max_abs_error_MTF_band"] < .01
    (OUT/"step3b_regime_resolution.json").write_text(json.dumps(summary, indent=2))
    verify_originals()
    print(summary)


if __name__ == "__main__": main()
