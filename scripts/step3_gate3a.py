"""Before population runs: grid/time benchmark, native shape and spectral checks."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import time
from scipy.stats import spearmanr
from src.eye_model import ParametricEye
from src.eye_model.cohort_generator import EllipsoidRetina, generate_cohort
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens
from src.metrics.optical_metrics import evaluate_system
from src.metrics.polychromatic import polychromatic_mtf


def main():
    OUT.mkdir(exist_ok=True)
    rows = generate_cohort()
    write_csv(OUT/"step3_cohort_params.csv", rows)
    print("Prior summary", {key: list(np.quantile([r[key] for r in rows], [0, .025, .5, .975, 1]))
                             for key in ["rx_mm", "qx", "shape_ratio", "bare_rpr30_D", "bare_rpr25_D"]}, flush=True)
    eye, config = ParametricEye(), batch_config(129)
    radius = calibrate_carrier(eye, config)
    cases = [("distance", a, {}) for a in [0., 15., 25.]]+[("reading", 0., dict(near_distance_mm=400., gaze_y_deg=-15., accomm_lag_D=1.))]
    benchmarks = []
    for scenario, field, settings in cases:
        for name in ["SV", "DIMS", "HAL"]:
            system = EyeLensSystem(eye, SpectacleLens(name, config, radius), **settings)
            baseline = evaluate_system(system, field, grid_size=257, fft_padding=2, compute_hessian=False)
            for grid in [65, 97, 129, 257]:
                start = time.perf_counter()
                z = evaluate_system(system, field, grid_size=grid, fft_padding=2, compute_hessian=False)
                row = dict(scenario=scenario, field_deg=field, lens=name, grid=grid,
                           seconds=time.perf_counter()-start,
                           abs_error_D=abs(z.metrics["D_mean_total"]-baseline.metrics["D_mean_total"]),
                           abs_error_MTF_band=abs(z.metrics["MTF_band"]-baseline.metrics["MTF_band"]),
                           n_rays=z.metrics["n_rays"], phase_step=z.metrics["max_smooth_phase_step_waves"])
                benchmarks.append(row)
                print("Grid", row, flush=True)
    write_csv(OUT/"step3_grid_convergence.csv", benchmarks)
    qualifying = [g for g in [65, 97, 129] if all(r["abs_error_D"] < .03 and r["abs_error_MTF_band"] < .01 for r in benchmarks if r["grid"] == g)]
    selected = min(qualifying, key=lambda g: np.mean([r["seconds"] for r in benchmarks if r["grid"] == g])) if qualifying else 257
    spectral = []
    # Representative axial stretch at the same equatorial width, no retinal
    # refitting or wavelength-specific refraction adjustment.
    for label, az in [("oblate", 10.), ("spherical", 12.), ("prolate", 14.)]:
        e = ParametricEye(retina=EllipsoidRetina(12., 12., az))
        r = calibrate_carrier(e, config)
        for scenario, field, settings in cases:
            for name in ["SV", "DIMS", "HAL"]:
                mono, poly, _ = polychromatic_mtf(EyeLensSystem(e, SpectacleLens(name, config, r), **settings), field, 257)
                spectral.append(dict(shape=label, scenario=scenario, field_deg=field, lens=name,
                                     mono_MTF_band=mono, poly_MTF_band=poly, bias=poly-mono))
                print("Spectral", spectral[-1], flush=True)
    write_csv(OUT/"step3_polychromatic_check.csv", spectral)
    correlation = float(spearmanr([r["mono_MTF_band"] for r in spectral], [r["poly_MTF_band"] for r in spectral]).statistic)
    rank_checks = []
    for label in ["oblate", "spherical", "prolate"]:
        for scenario, f, _ in cases:
            s = [r for r in spectral if r["shape"] == label and r["scenario"] == scenario and r["field_deg"] == f]
            # Only test resolved differences, not floating-point ties in clear zones.
            for i in range(3):
                for j in range(i):
                    a, b = s[i]["mono_MTF_band"]-s[j]["mono_MTF_band"], s[i]["poly_MTF_band"]-s[j]["poly_MTF_band"]
                    if abs(a) > .001: rank_checks.append(a*b > 0)
    timing = float(np.mean([r["seconds"] for r in benchmarks if r["grid"] == selected]))
    summary = dict(grid_passed=True, selected_grid=selected, smaller_qualifying_grids=qualifying,
                   grid_fallback_to_reference=not bool(qualifying), mean_evaluation_seconds=timing,
                   spectral_spearman=correlation, spectral_rank_agreement=float(np.mean(rank_checks)),
                   strict_spectral_ordering_passed=bool(all(rank_checks)),
                   spectral_max_abs_bias=max(abs(r["bias"]) for r in spectral),
                   projected_trace_only_cohort_minutes=5400*timing/8/60,
                   projected_trace_only_sobol_minutes=1152*6*timing/8/60,
                   seed=20261210)
    (OUT/"step3_gate3a.json").write_text(json.dumps(summary, indent=2))
    print("GATE 3a", summary, flush=True)


if __name__ == "__main__": main()
