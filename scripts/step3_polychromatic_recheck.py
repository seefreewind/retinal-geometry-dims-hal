"""Recheck shared-wavelength chief aiming without rerunning other Gate data."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import multiprocessing as mp
from scipy.stats import spearmanr
from src.eye_model import ParametricEye
from src.eye_model.cohort_generator import EllipsoidRetina
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens
from src.metrics.polychromatic import polychromatic_mtf


def worker(job):
    label, az, scenario, field, settings, name, radius = job
    c = batch_config(129)
    eye = ParametricEye(retina=EllipsoidRetina(12., 12., az))
    mono, poly, _ = polychromatic_mtf(EyeLensSystem(eye, SpectacleLens(name, c, radius), **settings), field, 257)
    return dict(shape=label, scenario=scenario, field_deg=field, lens=name, mono_MTF_band=mono, poly_MTF_band=poly, bias=poly-mono)


def main():
    radius = calibrate_carrier(ParametricEye(), batch_config(129))
    cases = [("distance", a, {}) for a in [0., 15., 25.]]+[("reading", 0., dict(near_distance_mm=400., gaze_y_deg=-15., accomm_lag_D=1.))]
    jobs = [(label, az, scenario, f, setting, n, radius) for label, az in [("oblate", 10.), ("spherical", 12.), ("prolate", 14.)]
            for scenario, f, setting in cases for n in ["SV", "DIMS", "HAL"]]
    with mp.get_context("spawn").Pool(2) as pool: rows = pool.map(worker, jobs)
    write_csv(OUT/"step3_polychromatic_check.csv", rows)
    gate = json.loads((OUT/"step3_gate3a.json").read_text())
    gate["spectral_spearman"] = float(spearmanr([r["mono_MTF_band"] for r in rows], [r["poly_MTF_band"] for r in rows]).statistic)
    gate["spectral_max_abs_bias"] = max(abs(r["bias"]) for r in rows)
    comparisons = []
    for label, az in [("oblate", 10.), ("spherical", 12.), ("prolate", 14.)]:
        for scenario, f, _ in cases:
            s = [r for r in rows if r["shape"] == label and r["scenario"] == scenario and r["field_deg"] == f]
            for i in range(3):
                for j in range(i):
                    a, b = s[i]["mono_MTF_band"]-s[j]["mono_MTF_band"], s[i]["poly_MTF_band"]-s[j]["poly_MTF_band"]
                    if abs(a) > .001: comparisons.append(a*b > 0)
    gate["spectral_rank_agreement"] = float(np.mean(comparisons))
    gate["strict_spectral_ordering_passed"] = bool(all(comparisons))
    (OUT/"step3_gate3a.json").write_text(json.dumps(gate, indent=2))
    print(gate, flush=True)


if __name__ == "__main__": main()
