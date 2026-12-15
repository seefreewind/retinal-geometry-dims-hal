"""Frozen Saltelli nodes: append far -20 and near +/-20, never overwrite Step 3."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import *
import argparse
import multiprocessing as mp
import time

REGIMES = ["far_plus20", "far_bilateral20", "near_foveal0", "near_plus20", "near_bilateral20"]


def trace_extra(x, radius, grid=129):
    eye, config, pupil, lag, gaze = build_system_inputs(x, grid)
    data = {}
    for scenario, field, settings in [
        ("far_minus20", -20., dict(gaze_y_deg=-gaze)),
        ("near_plus20", 20., dict(gaze_y_deg=-gaze, near_distance_mm=400., accomm_lag_D=lag)),
        ("near_minus20", -20., dict(gaze_y_deg=-gaze, near_distance_mm=400., accomm_lag_D=lag))
    ]:
        results = run_lenses(eye, config, radius, field, settings, grid, pupil)
        for lens in LENSES:
            for metric in METRICS:
                data[f"{scenario}|{lens}|{metric}"] = results[lens].metrics[metric]
    return data


def worker(job):
    index, x, radius, cache_dir = job
    digest = hashlib.sha256(np.asarray(x).tobytes()+np.float64(radius).tobytes()).hexdigest()[:20]
    cache = Path(cache_dir)/f"{digest}.json"
    if cache.exists(): return index, json.loads(cache.read_text())
    values = trace_extra(x, radius)
    cache.write_text(json.dumps(values))
    return index, values


def combine_regimes(old, extra):
    """Average per-output values at matched nodes BEFORE Sobol decomposition."""
    data = {}
    for lens in LENSES:
        for metric in METRICS:
            suffix = f"{lens}|{metric}"
            plus = old[f"peripheral20|{suffix}"]
            minus = extra[f"far_minus20|{suffix}"]
            nearp, nearm = extra[f"near_plus20|{suffix}"], extra[f"near_minus20|{suffix}"]
            data[f"far_plus20|{suffix}"] = plus
            data[f"far_bilateral20|{suffix}"] = .5*(plus+minus)
            data[f"near_foveal0|{suffix}"] = old[f"reading|{suffix}"]
            data[f"near_plus20|{suffix}"] = nearp
            data[f"near_bilateral20|{suffix}"] = .5*(nearp+nearm)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    meta, raw = load_inputs()
    radius = meta["fixed_rear_radius_mm"]
    # Supplement caches are keyed by original inputs, core file fingerprints,
    # and this script; no preexisting Step 3 cache or output is modified.
    digest = hashlib.sha256((OUT/"step3_manifest.json").read_bytes()+Path(__file__).read_bytes()
                            +(ROOT/"src/experiments/step3b_support.py").read_bytes()).hexdigest()[:20]
    cache_dir = (ROOT/".cache")/f"step3b_{digest}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Time a real full new-node evaluation before starting the large pool.
    start = time.perf_counter()
    trial = trace_extra(raw.iloc[0][NAMES].to_numpy(dtype=float), radius)
    cold_seconds = time.perf_counter()-start
    warm = []
    for i in [1, 2, 3]:
        start = time.perf_counter()
        trace_extra(raw.iloc[i][NAMES].to_numpy(dtype=float), radius)
        warm.append(time.perf_counter()-start)
    seconds = float(np.mean(warm))
    print(f"Benchmark: cold {cold_seconds:.3f}s; warm {seconds:.3f}s/node (3 regimes x 3 lenses); ideal {args.workers}-process estimate {seconds*len(raw)/args.workers/60:.2f} min", flush=True)
    t0 = time.perf_counter()
    data = {}
    jobs = [(int(row.sample_id), row[NAMES].to_numpy(dtype=float), radius, str(cache_dir)) for _, row in raw.iterrows()]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (index, values) in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            data[index] = values
            if n % 200 == 0: print(f"Step3b Sobol {n}/{len(raw)}; wall {time.perf_counter()-t0:.1f}s", flush=True)
    new_rows, combined = [], []
    for _, row in raw.iterrows():
        index = int(row.sample_id)
        new_rows.append(dict(sample_id=index, **data[index]))
        combined.append(dict(sample_id=index, **combine_regimes(row, data[index])))
    write_csv(OUT/"step3b_sobol_new_evaluations.csv", new_rows)
    write_csv(OUT/"step3b_sobol_regime_outputs.csv", combined)
    outputs = [(r, lens, metric) for r in REGIMES for lens in LENSES for metric in METRICS]
    columns = ["|".join(key) for key in outputs]
    y = np.array([[row[key] for key in columns] for row in combined]).reshape(9, meta["base_n"], len(outputs))
    rows = []
    for record in rank_indices(y):
        regime, lens, metric = outputs[record.pop("output_index")]
        rows.append(dict(regime=regime, lens=lens, metric=metric, **record))
    write_csv(OUT/"step3b_sobol_indices.csv", rows)
    write_csv(OUT/"step3b_sobol_rankings.csv", sorted(rows, key=lambda r: (r["regime"], r["lens"], r["metric"], r["rank_ST"])))
    (OUT/"step3b_sobol_execution.json").write_text(json.dumps(dict(base_n=meta["base_n"], k=7, physical_nodes=len(raw),
        grid=129, workers=args.workers, benchmark_seconds_per_node=seconds, cold_start_seconds=cold_seconds,
        wall_seconds=time.perf_counter()-t0,
        source_matrix_sha256=hashlib.sha256(raw[NAMES].to_numpy().tobytes()).hexdigest(),
        reused_source_csv_sha256=sha256(OUT/"step3_sobol_evaluations.csv"),
        new_trace_regimes=["far_minus20", "near_plus20", "near_minus20"],
        note="Gaze remains an independent 0-20 deg input; 15 deg is the nominal reading label, not a fixed GSA input."), indent=2))
    verify_originals()
    print("Step3b Sobol complete; original Step3 files unchanged", flush=True)


if __name__ == "__main__": main()
