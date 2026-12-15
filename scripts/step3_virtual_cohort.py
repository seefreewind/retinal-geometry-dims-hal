"""N=300 individualized SV refractions, six conditions, paired lens comparisons."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import argparse
import multiprocessing as mp
import time
import hashlib
from src.eye_model.cohort_generator import generate_cohort, eye_from_row
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens
from src.metrics.optical_metrics import evaluate_system, add_sv_attenuation
from src.metrics.wavefront import through_focus


def worker(job):
    row, grid, literal = job
    digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
    key = f"cohort_v1_{grid}_{row['eye_id']}_{int(literal)}_{digest}.json"
    cache = CHECKPOINTS/key
    if cache.exists(): return json.loads(cache.read_text())
    start = time.perf_counter()
    eye, config = eye_from_row(row), batch_config(grid)
    config["common"]["prescription_d"] = row["sr_d"]
    radius = calibrate_carrier(eye, config)
    sv0 = evaluate_system(EyeLensSystem(eye, SpectacleLens("SV", config, radius)), grid_size=grid,
                          fft_padding=2, compute_hessian=False)
    trial, score, _ = through_focus(sv0, [-.075, -.05, -.025, 0., .025, .05, .075])
    residual = float(trial[np.argmax(score)])
    if abs(residual) > .05:
        config["common"]["calibration_grid_size"] = 193
        radius = calibrate_carrier(eye, config)
        sv0 = evaluate_system(EyeLensSystem(eye, SpectacleLens("SV", config, radius)), grid_size=grid,
                              fft_padding=2, compute_hessian=False)
        trial, score, _ = through_focus(sv0, [-.075, -.05, -.025, 0., .025, .05, .075])
        residual = float(trial[np.argmax(score)])
    if abs(residual) > .05: raise ArithmeticError(f"Individual focus check failed: eye {row['eye_id']}")
    outputs = []
    cases = [("distance", f, {}) for f in [-25., -15., 0., 15., 25.]]
    cases += [("reading", 0., dict(near_distance_mm=400., gaze_y_deg=-15., accomm_lag_D=1.))]
    for scenario, field, settings in cases:
        results = run_lenses(eye, config, radius, field, settings, grid)
        for name, z in results.items():
            outputs.append(dict(eye_id=row["eye_id"], scenario=scenario, field_deg=field, lens=name,
                                layout="default", rear_radius_mm=radius, **{k: z.metrics[k] for k in METRICS},
                                max_phase_step=z.metrics["max_smooth_phase_step_waves"]))
        if literal:
            source = copy.deepcopy(config)
            source["HAL"]["layout_policy"] = "literal_table"
            z = evaluate_system(EyeLensSystem(eye, SpectacleLens("HAL", source, radius), **settings), field,
                                grid_size=grid, fft_padding=2, compute_hessian=False)
            add_sv_attenuation(z, results["SV"])
            outputs.append(dict(eye_id=row["eye_id"], scenario=scenario, field_deg=field, lens="HAL",
                                layout="literal", rear_radius_mm=radius, **{k: z.metrics[k] for k in METRICS},
                                max_phase_step=z.metrics["max_smooth_phase_step_waves"]))
    result = dict(params=dict(**row, rear_radius_mm=radius, focus_trial_residual_D=residual,
                              seconds=time.perf_counter()-start), results=outputs)
    cache.write_text(json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    grid = gate_grid()
    rows = generate_cohort()
    rng = np.random.default_rng(20261210+30)
    subset = []
    for group in ["hyperopic", "near_emmetropic", "myopic"]:
        ids = [r["eye_id"] for r in rows if r["rpr_group"] == group]
        subset.extend(rng.choice(ids, 10, replace=False).tolist())
    OUT.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    outputs = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(worker, [(r, grid, r["eye_id"] in subset) for r in rows], chunksize=1), 1):
            outputs.append(result)
            if i % 25 == 0: print(f"Cohort {i}/300; wall {time.perf_counter()-start:.1f}s", flush=True)
    outputs.sort(key=lambda r: r["params"]["eye_id"])
    params = [r["params"] for r in outputs]
    values = [row for r in outputs for row in r["results"]]
    write_csv(OUT/"step3_cohort_params.csv", params)
    write_csv(OUT/"step3_cohort_optical_results.csv", values)
    (OUT/"step3_cohort_execution.json").write_text(json.dumps(dict(n_eyes=300, workers=args.workers, grid=grid,
                                                                literal_subset_ids=subset, engine_signature=ENGINE_SIGNATURE,
                                                                wall_seconds=time.perf_counter()-start), indent=2))
    print("Cohort done", len(values), "rows; wall", time.perf_counter()-start, flush=True)


if __name__ == "__main__": main()
