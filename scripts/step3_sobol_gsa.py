"""Seven independent inputs; final Nbase=512, 4608 direct optical evaluations."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import argparse
import multiprocessing as mp
import time
import hashlib
from src.eye_model import ParametricEye
from src.eye_model.cohort_generator import EllipsoidRetina, generate_cohort
from src.eye_model.finite_bundle import calibrate_carrier
from src.experiments.sobol import saltelli_design, sobol_indices


NAMES = ["retinal_shape", "retinal_tilt_deg", "pupil_mm", "lag_D", "down_gaze_deg", "vertex_mm", "frame_slip_mm"]
OUTPUTS = [(scenario, lens, metric) for scenario in ["peripheral20", "reading"] for lens in ["DIMS", "HAL"]
           for metric in ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band"]]


def worker(job):
    index, x, grid, radius = job
    digest = hashlib.sha256(np.asarray(x).tobytes()).hexdigest()[:12]
    cache = CHECKPOINTS/f"sobol_v2_{grid}_{digest}.json"
    if cache.exists(): return index, json.loads(cache.read_text())
    shape, tilt, pupil, lag, gaze, vertex, slip = x
    config = batch_config(grid)
    config["common"]["vertex_distance_mm"] = float(vertex)
    config["common"]["offset_y_mm"] = -float(slip)
    ax = 12.628/np.sqrt(1.192)  # SR=-3 conditional-mean equatorial width.
    eye = ParametricEye(retina=EllipsoidRetina(ax, ax, ax*shape, tilt))
    data = {}
    # Lag affects only near reading (no fictitious far accommodation).
    for scenario, field, settings in [("peripheral20", 20., dict(gaze_y_deg=-gaze)),
                                       ("reading", 0., dict(gaze_y_deg=-gaze, near_distance_mm=400., accomm_lag_D=lag))]:
        results = run_lenses(eye, config, radius, field, settings, grid, pupil)
        for lens in ["DIMS", "HAL"]:
            for metric in ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band"]:
                data[f"{scenario}|{lens}|{metric}"] = results[lens].metrics[metric]
    cache.write_text(json.dumps(data))
    return index, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-n", type=int, default=512)
    args = parser.parse_args()
    previous = OUT/"step3_sobol_execution.json"
    if previous.exists():
        old_n = json.loads(previous.read_text())["base_n"]
        if old_n != args.base_n:
            for suffix in ["indices.csv", "evaluations.csv", "shape_rankings.csv", "execution.json"]:
                source = OUT/f"step3_sobol_{suffix}"
                target = OUT/f"step3_sobol_pilot{old_n}_{suffix}"
                if source.exists() and not target.exists(): target.write_bytes(source.read_bytes())
    grid = gate_grid()
    prior = generate_cohort()
    shape_bounds = np.quantile([r["shape_ratio"] for r in prior], [.025, .975])
    bounds = [list(shape_bounds), [-5., 5.], [3., 5.5], [0., 1.5], [0., 20.], [10., 16.], [0., 4.]]
    design = saltelli_design(bounds, args.base_n)
    config = batch_config(grid)
    radius = calibrate_carrier(ParametricEye(), config)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    # Reuse exactly identical physical inputs from the smaller nested QMC run.
    for old in CHECKPOINTS.glob(f"sobol_v1_{grid}_*.json"):
        digest = old.stem.split("_")[-1]
        destination = CHECKPOINTS/f"sobol_v2_{grid}_{digest}.json"
        if not destination.exists(): destination.write_bytes(old.read_bytes())
    jobs = [(i, x, grid, radius) for i, x in enumerate(design.reshape(-1, 7))]
    start = time.perf_counter()
    values = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for j, (index, data) in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            values[index] = data
            if j % 100 == 0: print(f"Sobol {j}/{len(jobs)}; wall {time.perf_counter()-start:.1f}s", flush=True)
    raw = []
    for i, x, _, _ in jobs:
        raw.append(dict(sample_id=i, block=i//args.base_n, row=i % args.base_n, **dict(zip(NAMES, x)), **values[i]))
    write_csv(OUT/"step3_sobol_evaluations.csv", raw)
    names = ["|".join(o) for o in OUTPUTS]
    y = np.array([[values[i][key] for key in names] for i in range(len(jobs))]).reshape(9, args.base_n, len(names))
    s1, st, ci = sobol_indices(y)
    rows = []
    for m, (scenario, lens, metric) in enumerate(OUTPUTS):
        rank = np.argsort(np.argsort(-st[:, m]))+1
        for v, name in enumerate(NAMES):
            rows.append(dict(scenario=scenario, lens=lens, metric=metric, variable=name,
                             S1=float(s1[v, m]), ST=float(st[v, m]),
                             S1_lo=float(ci[0, 0, v, m]), S1_hi=float(ci[1, 0, v, m]),
                             ST_lo=float(ci[0, 1, v, m]), ST_hi=float(ci[1, 1, v, m]), rank_ST=int(rank[v]),
                             sum_S1=float(s1[:, m].sum()), ST_below_S1=bool(st[v, m] < s1[v, m])))
    write_csv(OUT/"step3_sobol_indices.csv", rows)
    write_csv(OUT/"step3_sobol_shape_rankings.csv", [r for r in rows if r["variable"] == "retinal_shape"])
    (OUT/"step3_sobol_execution.json").write_text(json.dumps(dict(base_n=args.base_n, k=7, evaluations=len(jobs), workers=args.workers,
                                                               bounds=dict(zip(NAMES, bounds)), grid=grid, fixed_rear_radius_mm=radius,
                                                               wall_seconds=time.perf_counter()-start, surrogate_used=False,
                                                               engine_signature=ENGINE_SIGNATURE, indices_clipped=False), indent=2))
    print("Sobol finished", time.perf_counter()-start, flush=True)


if __name__ == "__main__": main()
