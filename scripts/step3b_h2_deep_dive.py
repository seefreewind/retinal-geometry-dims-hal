"""H2 supplemental statistics using existing CSV only: no optical retracing."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
from src.experiments.step3b_support import protect_originals, verify_originals
from src.experiments.step3b_statistics import standardized_ols, rpr_group
from src.experiments.cohort_statistics import holm
import pandas as pd
from scipy import stats

OUTCOMES = ["F_myopic", "delta_F_myopic", "D_mean_total", "delta_D_mean", "F_moderate", "F_excessive", "MTF_band", "delta_MTF_rel", "flip_to_myopic"]


def load_cohort_csv():
    protect_originals()
    params = pd.read_csv(OUT/"step3_cohort_params.csv", float_precision="round_trip")
    raw = pd.read_csv(OUT/"step3_cohort_optical_results.csv", float_precision="round_trip")
    raw = raw[raw.layout == "default"].copy()
    if len(params) != 300 or len(raw) != 5400: raise ArithmeticError("Unexpected original cohort size")
    params["baseline_unilateral"] = params.bare_rpr_plus25_D
    params["baseline_bilateral"] = .5*(params.bare_rpr_minus25_D+params.bare_rpr_plus25_D)
    np.testing.assert_allclose(params.baseline_bilateral, params.bare_rpr25_bilateral_D, atol=1e-14)
    params["tilt_abs"] = abs(params.theta_nt_deg)
    params["group_unilateral"] = rpr_group(params.baseline_unilateral)
    params["group_bilateral"] = rpr_group(params.baseline_bilateral)
    rows = []
    for scope, select in [("peripheral4", (raw.scenario == "distance") & (raw.field_deg != 0)),
                          ("plus25", (raw.scenario == "distance") & (raw.field_deg == 25))]:
        selected = raw[select]
        agg = selected.groupby(["eye_id", "lens"])[OUTCOMES+["f_lenslet", "D_mean_lenslet"]].mean().reset_index()
        agg["scope"] = scope
        rows.append(agg.merge(params, on="eye_id", validate="many_to_one"))
    return params, pd.concat(rows, ignore_index=True)


def main():
    params, cohort = load_cohort_csv()
    all_rows, summaries, contrasts, regressions, mechanisms = [], [], [], [], []
    rng = np.random.default_rng(20261210+300)
    definitions = [("aligned_unilateral", "plus25", "group_unilateral"),
                   ("bilateral_baseline", "peripheral4", "group_bilateral")]
    for label, scope, grouping in definitions:
        for lens in ["DIMS", "HAL"]:
            d = cohort[(cohort.scope == scope) & (cohort.lens == lens)]
            for outcome in OUTCOMES:
                groups = {}
                for group in ["hyperopic", "near_emmetropic", "myopic"]:
                    values = d[d[grouping] == group][outcome].to_numpy()
                    groups[group] = values
                    if len(values):
                        boot = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
                        mean, sd, lo, hi = values.mean(), values.std(ddof=1), *np.quantile(boot, [.025, .975])
                    else: mean, sd, lo, hi = [np.nan]*4
                    row = dict(record_type="group_summary", definition=label, scope=scope, lens=lens, outcome=outcome,
                               group=group, n=len(values), mean=float(mean), sd=float(sd), mean_lo=float(lo), mean_hi=float(hi),
                               status="estimated" if len(values) else "empty_group_not_estimable")
                    summaries.append(row)
                h, m = groups["hyperopic"], groups["myopic"]
                valid = [v for v in groups.values() if len(v)]
                kw = stats.kruskal(*valid) if len(valid) > 1 and np.ptp(np.concatenate(valid)) else None
                if len(h) and len(m):
                    u = stats.mannwhitneyu(h, m, alternative="two-sided")
                    difference = h[rng.integers(0, len(h), (2000, len(h)))].mean(axis=1)-m[rng.integers(0, len(m), (2000, len(m)))].mean(axis=1)
                    lo, hi = np.quantile(difference, [.025, .975])
                    effect, cliff, p = h.mean()-m.mean(), 2*u.statistic/(len(h)*len(m))-1, u.pvalue
                else: effect, cliff, p, lo, hi = [np.nan]*5
                contrasts.append(dict(record_type="group_contrast", definition=label, scope=scope, lens=lens, outcome=outcome,
                                      n_hyperopic=len(h), n_myopic=len(m), n_observed_groups=len(valid),
                                      hyper_minus_myopic=float(effect), difference_lo=float(lo), difference_hi=float(hi),
                                      cliffs_delta=float(cliff), mann_whitney_p=float(p),
                                      kruskal_p=float(kw.pvalue) if kw else np.nan,
                                      status="estimated" if len(h) and len(m) else "empty_myopic_group_not_estimable"))
    for model, scope, base, severity, tilt in [
        ("primary_SR", "peripheral4", "baseline_bilateral", "sr_d", "tilt_abs"),
        ("AL_sensitivity", "peripheral4", "baseline_bilateral", "al_mm", "tilt_abs"),
        ("same_side_SR_signed_tilt", "plus25", "baseline_unilateral", "sr_d", "theta_nt_deg"),
        ("coverage_adjusted_SR", "peripheral4", "baseline_bilateral", "sr_d", "tilt_abs")]:
        for lens in ["DIMS", "HAL"]:
            d = cohort[(cohort.scope == scope) & (cohort.lens == lens)].sort_values("eye_id")
            columns = [base, severity, tilt]+(["f_lenslet"] if model == "coverage_adjusted_SR" else [])
            names = ["Baseline_RPR", "SR" if severity == "sr_d" else "AL", "Tilt_abs" if tilt == "tilt_abs" else "Tilt_signed"]+(["Lenslet_coverage"] if model == "coverage_adjusted_SR" else [])
            for outcome in OUTCOMES:
                coefficients, fit = standardized_ols(d[outcome].to_numpy(), d[columns].to_numpy(), names)
                for coefficient in coefficients:
                    regressions.append(dict(record_type="regression", model=model, scope=scope, lens=lens,
                                            outcome=outcome, **fit, **coefficient))
    # Within-family Holm correction: primary and each sensitivity model separately.
    for model in {r["model"] for r in regressions}:
        selection = [r for r in regressions if r["model"] == model and r["predictor"] == "Baseline_RPR"]
        for key in ["HC3_p", "partial_p", "partial_spearman_p"]:
            for row, value in zip(selection, holm([r[key] for r in selection])): row[key+"_holm"] = float(value)
    # Mechanism diagnostics identifiable from CSV are explicitly eye-level, not
    # disguised as unrecorded per-ray CDF statistics.
    for scope in ["peripheral4", "plus25"]:
        for lens in ["DIMS", "HAL"]:
            d = cohort[(cohort.scope == scope) & (cohort.lens == lens)].sort_values("eye_id")
            delta = d.delta_F_myopic.to_numpy()
            for baseline in ["baseline_unilateral", "baseline_bilateral"]:
                correlation = stats.spearmanr(d[baseline], delta)
                coverage = stats.spearmanr(d.f_lenslet, delta)
                # This ratio is an algebraic coverage-normalized net increment,
                # not a conditional fraction of rays below the threshold.
                efficiency = delta/d.f_lenslet.to_numpy()
                row = dict(record_type="mechanism_aggregate", scope=scope, lens=lens, baseline=baseline, n=len(d),
                           delta_F_mean=float(delta.mean()), delta_F_sd=float(delta.std(ddof=1)),
                           coverage_mean=float(d.f_lenslet.mean()), coverage_sd=float(d.f_lenslet.std(ddof=1)),
                           coverage_delta_F_spearman=float(coverage.statistic),
                           delta_F_RPR_spearman=float(correlation.statistic), spearman_p=float(correlation.pvalue),
                           coverage_normalized_increment_mean=float(efficiency.mean()),
                           coverage_normalized_increment_sd=float(efficiency.std(ddof=1)),
                           mean_lenslet_defocus=float(d.D_mean_lenslet.mean()),
                           fraction_of_eyes_with_lenslet_MEAN_below_minus2=float(np.mean(d.D_mean_lenslet < -2)),
                           total_energy_below_minus4_mean=float(d.F_excessive.mean()),
                           ray_boundary_band_fraction=np.nan, ray_below_minus2_fraction=np.nan,
                           ray_statistic_status="not_identifiable_from_saved_summaries_no_cohort_retrace")
                mechanisms.append(row)
        pair = cohort[(cohort.scope == scope) & cohort.lens.isin(["DIMS", "HAL"])].pivot(index="eye_id", columns="lens", values="delta_F_myopic")
        for base in ["baseline_unilateral", "baseline_bilateral"]:
            b = params.set_index("eye_id").loc[pair.index, base].to_numpy()
            x, y = pair.DIMS.to_numpy(), pair.HAL.to_numpy()
            boot = []
            for _ in range(2000):
                ids = rng.integers(0, len(b), len(b))
                boot.append(stats.spearmanr(b[ids], y[ids]).statistic-stats.spearmanr(b[ids], x[ids]).statistic)
            lo, hi = np.quantile(boot, [.025, .975])
            mechanisms.append(dict(record_type="paired_correlation_difference", scope=scope, baseline=base,
                                   rho_HAL_minus_DIMS=float(stats.spearmanr(b,y).statistic-stats.spearmanr(b,x).statistic),
                                   difference_lo=float(lo), difference_hi=float(hi), n=300))
    for key in ["mann_whitney_p", "kruskal_p"]:
        for row, p in zip(contrasts, holm([r[key] for r in contrasts])): row[key+"_holm"] = float(p)
    write_csv(OUT/"step3b_h2_groups.csv", summaries)
    write_csv(OUT/"step3b_h2_contrasts.csv", contrasts)
    write_csv(OUT/"step3b_h2_regressions.csv", regressions)
    write_csv(OUT/"step3b_h2_mechanism_identifiable.csv", mechanisms)
    write_csv(OUT/"step3b_h2_eye_aggregates.csv", cohort.to_dict("records"))
    reference_rows = []
    reference_file = OUT/"step3b_existing_reference_ray_thresholds.csv"
    if reference_file.exists():
        reference_rows = [dict(record_type="saved_reference_eye_ray_audit", **r)
                          for r in pd.read_csv(reference_file).to_dict("records")]
    write_csv(OUT/"step3b_h2_deep_dive.csv", summaries+contrasts+regressions+mechanisms+reference_rows)
    metadata = dict(n_eyes=300, original_main_rows=5400, cohort_retraced=False, engine_modified=False,
                    group_counts_unilateral=params.group_unilateral.value_counts().to_dict(),
                    group_counts_bilateral=params.group_bilateral.value_counts().to_dict(),
                    SR_AL_pearson=float(stats.pearsonr(params.sr_d, params.al_mm).statistic),
                    SR_AL_spearman=float(stats.spearmanr(params.sr_d, params.al_mm).statistic),
                    reason_SR_AL_not_jointly_entered="AL was deterministically tuned from SR; separate sensitivity model avoids near-collinearity",
                    exact_new_cohort_ray_threshold_statistics_available=False,
                    existing_reference_eye_ray_thresholds_available=bool(reference_rows))
    (OUT/"step3b_h2_execution.json").write_text(json.dumps(metadata, indent=2))
    verify_originals()
    print("H2 CSV-only analysis complete", metadata, flush=True)


if __name__ == "__main__": main()
