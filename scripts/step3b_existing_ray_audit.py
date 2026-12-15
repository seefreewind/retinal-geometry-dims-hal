"""Read-only exact ray thresholds for the SAVED Step-2b reference eye (n=1).

This is not the 300-eye cohort and must never be labeled as population evidence.
No ray tracing, eye generation or prescription fitting occurs in this script.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import protect_originals, verify_originals, sha256


def main():
    protect_originals()
    source = OUT/"step2_wavefronts.npz"
    before = sha256(source)
    rows = []
    with np.load(source, allow_pickle=False) as data:
        definition = str(data["primary_defocus_definition"].item())
        if "ray-slope" not in definition: raise ValueError("Saved data are not Gate-2b ray-slope defocus")
        for scenario, angle in [("distance", 15), ("distance", 25), ("reading", 0)]:
            for lens in ["DIMS", "HAL"]:
                prefix = f"{scenario}_{angle}_{lens}"
                d = data[prefix+"_defocus_D"]
                ids = data[prefix+"_lenslet_id"]
                energy = abs(data[prefix+"_pupil"])**2
                mask = (ids >= 0) & (energy > 0) & np.isfinite(d)
                w, values = energy[mask], d[mask]
                def fraction(condition): return float(w[condition].sum()/w.sum())
                rows.append(dict(evidence_level="saved_reference_eye_only_not_cohort", n_eyes=1,
                                 scenario=scenario, field_deg=angle, lens=lens, grid=d.shape[0], n_lenslet_rays=len(values),
                                 lenslet_energy_mean_D=float(np.average(values, weights=w)),
                                 boundary_band_minus1_5_to_plus0_5=fraction((values >= -1.5) & (values <= .5)),
                                 saturated_below_minus2=fraction(values < -2), below_minus0_5=fraction(values < -.5),
                                 total_accepted_energy_lenslet_fraction=float(w.sum()/energy.sum())))
    write_csv(OUT/"step3b_existing_reference_ray_thresholds.csv", rows)
    if sha256(source) != before: raise RuntimeError("Original NPZ was modified")
    (OUT/"step3b_existing_ray_audit.json").write_text(json.dumps(dict(source=str(source.relative_to(ROOT)), sha256=before,
        n_eyes=1, primary_defocus_definition=definition, retraced=False,
        warning="Reference-eye thresholds cannot be used as 300-eye ray distributions"), indent=2))
    verify_originals()
    for row in rows: print(row)


if __name__ == "__main__": main()
