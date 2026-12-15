"""OPTIONAL diagnostic replay; intentionally NOT executed in CSV-only analysis.

Requires explicit permission flag. Uses only saved eye geometry/prescriptions,
never regenerates the cohort, refits SV, or overwrites Step 3 outputs.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import protect_originals, verify_originals
import argparse
import multiprocessing as mp
import pandas as pd


def worker(row):
    from src.eye_model.cohort_generator import eye_from_row
    from src.eye_model.finite_bundle import EyeLensSystem
    from src.lens_model import SpectacleLens
    from src.metrics.optical_metrics import evaluate_system
    eye, config = eye_from_row(row), batch_config(129)
    config["common"]["prescription_d"] = row["sr_d"]
    records = []
    for field in [-25., -15., 15., 25.]:
        for lens in ["DIMS", "HAL"]:
            system = EyeLensSystem(eye, SpectacleLens(lens, config, row["rear_radius_mm"]))
            z = evaluate_system(system, field, grid_size=129, fft_padding=2, compute_hessian=False)
            selected = z.accepted & (z.lenslet_ids >= 0) & np.isfinite(z.defocus_d)
            w, d = abs(z.pupil[selected])**2, z.defocus_d[selected]
            def fraction(condition): return float(w[condition].sum()/w.sum()) if w.sum() else np.nan
            records.append(dict(eye_id=row["eye_id"], field_deg=field, lens=lens,
                                boundary_band_fraction=fraction((d >= -1.5)&(d <= .5)),
                                saturated_below_minus2=fraction(d < -2), below_minus0_5=fraction(d < -.5),
                                D_mean_total_replayed=z.metrics["D_mean_total"], n_lenslet_rays=len(d)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-fixed-prescription-diagnostic-replay", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    protect_originals()
    params = pd.read_csv(OUT/"step3_cohort_params.csv").to_dict("records")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        records = [r for group in pool.map(worker, params) for r in group]
    reference = pd.read_csv(OUT/"step3_cohort_optical_results.csv")
    reference = reference[(reference.layout == "default") & (reference.scenario == "distance") & reference.lens.isin(["DIMS","HAL"]) & (reference.field_deg != 0)]
    result = pd.DataFrame(records).merge(reference[["eye_id","field_deg","lens","D_mean_total"]], on=["eye_id","field_deg","lens"], validate="one_to_one")
    error = abs(result.D_mean_total_replayed-result.D_mean_total).max()
    if error > 1e-8: raise ArithmeticError(f"Replay disagrees with frozen data: {error}")
    write_csv(OUT/"step3b_cohort_ray_thresholds_authorized_replay.csv", result.to_dict("records"))
    (OUT/"step3b_threshold_replay_execution.json").write_text(json.dumps(dict(eye_count=300, prescriptions_refitted=False,
        main_cohort_regenerated=False, diagnostic_ray_replay=True, maximum_original_D_disagreement=float(error)), indent=2))
    verify_originals()


if __name__ == "__main__": main()
