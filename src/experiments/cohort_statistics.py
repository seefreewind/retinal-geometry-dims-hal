"""Paired population variability, independent RPR strata, and transparent tests.

Bootstrap units are eyes; lens pairing is never broken. Levene is secondary
because its usual independent-group assumption is not satisfied by paired eyes.
Pitman-Morgan is labeled normal-theory; normality diagnostics are reported.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.experiments.common import OUT, METRICS, write_csv


def holm(values):
    p = np.asarray(values)
    finite = np.flatnonzero(np.isfinite(p))
    result = np.full(len(p), np.nan)
    order = finite[np.argsort(p[finite])]
    result[order] = np.minimum(1., np.maximum.accumulate(p[order]*(len(order)-np.arange(len(order)))))
    return result


def summarize(x):
    x = np.asarray(x)
    mean, sd = np.mean(x), np.std(x, ddof=1)
    return dict(n=len(x), mean=float(mean), sd=float(sd), iqr=float(stats.iqr(x)),
                cv=float(sd/abs(mean)) if abs(mean) > 1e-6 else float("nan"))


def bootstrap_summary(x, indices):
    sample = x[indices]
    means, sds = sample.mean(axis=1), sample.std(axis=1, ddof=1)
    iqrs = np.quantile(sample, .75, axis=1)-np.quantile(sample, .25, axis=1)
    return np.column_stack([means, sds, iqrs, sds/np.maximum(abs(means), 1e-12)])


def aggregate_conditions(raw, params):
    rows = []
    for eye, group in raw.groupby("eye_id"):
        for lens, data in group.groupby("lens"):
            for label, selection in [("peripheral", (data.scenario == "distance") & (data.field_deg != 0)),
                                      ("plus25", (data.scenario == "distance") & (data.field_deg == 25)),
                                      ("reading", data.scenario == "reading")]:
                d = data[selection]
                row = dict(eye_id=int(eye), lens=lens, aggregate=label)
                row.update({k: float(d[k].mean()) for k in METRICS})
                row["mean_sign_flip_to_myopic"] = float(np.mean((d.D_mean_total < 0) & ((d.D_mean_total-d.delta_D_mean) >= 0)))
                rows.append(row)
    return pd.DataFrame(rows).merge(params, on="eye_id", validate="many_to_one")


def analyze():
    params = pd.read_csv(OUT/"step3_cohort_params.csv")
    raw = pd.read_csv(OUT/"step3_cohort_optical_results.csv")
    default = raw[raw.layout == "default"]
    # Save both carrier and bare-eye group labels, never silently interchange.
    carrier = default[(default.lens == "SV") & (default.scenario == "distance")]
    byfield = carrier.pivot(index="eye_id", columns="field_deg", values="D_mean_total")
    params["sv_rpr25_D"] = params.eye_id.map(byfield[25.]-byfield[0.])
    params["sv_rpr_group"] = np.select([params.sv_rpr25_D > .5, params.sv_rpr25_D < -.5], ["hyperopic", "myopic"], default="near_emmetropic")
    params["shape_tertile"] = pd.qcut(params.shape_ratio, 3, labels=["oblate_tertile", "middle_tertile", "prolate_tertile"]).astype(str)
    write_csv(OUT/"step3_cohort_params.csv", params.to_dict("records"))
    agg = aggregate_conditions(default, params)
    write_csv(OUT/"step3_eye_aggregates.csv", agg.to_dict("records"))
    rng = np.random.default_rng(20261210+100)
    h1summ, h1tests, tertiles = [], [], []
    h1metrics = ["D_mean_total", "F_myopic", "delta_F_myopic", "delta_D_mean", "MTF_band", "delta_MTF_rel", "F_moderate", "F_excessive"]
    for scenario in ["peripheral", "reading"]:
        data = agg[agg["aggregate"] == scenario]
        for metric in h1metrics:
            pair = data.pivot(index="eye_id", columns="lens", values=metric)
            x, y = pair.DIMS.to_numpy(), pair.HAL.to_numpy()
            ids = rng.integers(0, len(x), (2000, len(x)))
            bx, by = bootstrap_summary(x, ids), bootstrap_summary(y, ids)
            for name, values, boot in [("DIMS", x, bx), ("HAL", y, by)]:
                summary = dict(aggregate=scenario, metric=metric, lens=name, **summarize(values))
                for j, stat in enumerate(["mean", "sd", "iqr", "cv"]):
                    summary[f"{stat}_lo"], summary[f"{stat}_hi"] = np.quantile(boot[:, j], [.025, .975])
                h1summ.append(summary)
            ratio = np.divide(by[:, 1], bx[:, 1], out=np.full(len(ids), np.nan), where=bx[:, 1] > 1e-12)
            identified = x.std() > 1e-12 and y.std() > 1e-12
            corr = stats.pearsonr(x+y, x-y) if identified and np.std(x-y) > 1e-12 else None
            p = float(corr.pvalue) if corr else np.nan
            # Remove mean SR trend as a sensitivity analysis, not as a new cohort.
            sr = params.set_index("eye_id").loc[pair.index, "sr_d"].to_numpy()
            design = np.column_stack([np.ones(len(sr)), sr, sr**2])
            rx, ry = x-design@np.linalg.lstsq(design, x, rcond=None)[0], y-design@np.linalg.lstsq(design, y, rcond=None)[0]
            h1tests.append(dict(family="H1", aggregate=scenario, metric=metric, n=len(x),
                                primary_uncertainty="paired_eye_bootstrap", levene_secondary_only=True,
                                sd_ratio_HAL_over_DIMS=float(y.std(ddof=1)/x.std(ddof=1)) if x.std() > 1e-12 else np.nan,
                                sd_ratio_lo=float(np.nanquantile(ratio, .025)) if np.any(np.isfinite(ratio)) else np.nan,
                                sd_ratio_hi=float(np.nanquantile(ratio, .975)) if np.any(np.isfinite(ratio)) else np.nan,
                                levene_p=float(stats.levene(x, y, center="median").pvalue) if identified else np.nan,
                                pitman_morgan_p=p, sum_difference_correlation=float(corr.statistic) if corr else np.nan,
                                normality_DIMS_p=float(stats.shapiro(x).pvalue) if x.std() > 1e-12 else np.nan,
                                normality_HAL_p=float(stats.shapiro(y).pvalue) if y.std() > 1e-12 else np.nan,
                                SR_adjusted_SD_ratio=float(ry.std(ddof=1)/rx.std(ddof=1)) if rx.std() > 1e-12 else np.nan))
            for group in ["oblate_tertile", "middle_tertile", "prolate_tertile"]:
                for lens in ["DIMS", "HAL"]:
                    values = data[(data.shape_tertile == group) & (data.lens == lens)][metric].to_numpy()
                    tertiles.append(dict(aggregate=scenario, metric=metric, tertile=group, lens=lens, **summarize(values)))
    corrected = holm([t["pitman_morgan_p"] for t in h1tests])
    for t, p in zip(h1tests, corrected): t["pitman_morgan_holm_p"] = p
    write_csv(OUT/"step3_h1_summary.csv", h1summ)
    write_csv(OUT/"step3_h1_variance_tests.csv", h1tests)
    write_csv(OUT/"step3_shape_tertile_summary.csv", tertiles)
    h2summary, h2tests = [], []
    h2metrics = ["F_myopic", "delta_F_myopic", "D_mean_total", "delta_D_mean", "F_moderate", "F_excessive", "delta_MTF_rel", "flip_to_myopic", "mean_sign_flip_to_myopic"]
    for grouping in ["rpr_group", "sv_rpr_group"]:
        for scenario in ["peripheral", "plus25", "reading"]:
            for lens in ["DIMS", "HAL"]:
                d = agg[(agg["aggregate"] == scenario) & (agg.lens == lens)]
                for metric in h2metrics:
                    groups = {g: d[d[grouping] == g][metric].to_numpy() for g in ["hyperopic", "near_emmetropic", "myopic"]}
                    for name, x in groups.items():
                        if not len(x): continue
                        ids = rng.integers(0, len(x), (2000, len(x)))
                        boot = x[ids].mean(axis=1)
                        h2summary.append(dict(grouping=grouping, aggregate=scenario, lens=lens, metric=metric, group=name,
                                              **summarize(x), mean_lo=float(np.quantile(boot, .025)), mean_hi=float(np.quantile(boot, .975))))
                    valid = [x for x in groups.values() if len(x)]
                    kw = stats.kruskal(*valid) if len(valid) > 1 and np.ptp(np.concatenate(valid)) > 0 else None
                    h, m = groups["hyperopic"], groups["myopic"]
                    if len(h) and len(m):
                        mw = stats.mannwhitneyu(h, m, alternative="two-sided")
                        boot = h[rng.integers(0, len(h), (2000, len(h)))].mean(axis=1)-m[rng.integers(0, len(m), (2000, len(m)))].mean(axis=1)
                        difference, cliff = float(h.mean()-m.mean()), float(2*mw.statistic/(len(h)*len(m))-1)
                        lo, hi = np.quantile(boot, [.025, .975])
                    else: mw, difference, cliff, lo, hi = None, np.nan, np.nan, np.nan, np.nan
                    covariate = d.bare_rpr25_D if grouping == "rpr_group" else d.sv_rpr25_D
                    spearman = stats.spearmanr(covariate, d[metric]) if np.ptp(d[metric]) > 0 else None
                    h2tests.append(dict(family="H2", grouping=grouping, aggregate=scenario, lens=lens, metric=metric,
                                        n_hyperopic=len(h), n_myopic=len(m), hyper_minus_myopic=difference,
                                        difference_lo=float(lo), difference_hi=float(hi), cliffs_delta=cliff,
                                        kruskal_p=float(kw.pvalue) if kw else np.nan,
                                        mann_whitney_p=float(mw.pvalue) if mw else np.nan,
                                        spearman_rho=float(spearman.statistic) if spearman else np.nan,
                                        spearman_p=float(spearman.pvalue) if spearman else np.nan))
    for key in ["mann_whitney_p", "kruskal_p", "spearman_p"]:
        for t, p in zip(h2tests, holm([t[key] for t in h2tests])): t[key.replace("_p", "_holm_p")] = p
    write_csv(OUT/"step3_h2_group_summary.csv", h2summary)
    write_csv(OUT/"step3_h2_tests.csv", h2tests)
    write_csv(OUT/"step3_hypothesis_tests.csv", h1tests+h2tests)
    # Independent source-layout sensitivity; same 30 eyes and same prescriptions.
    literal = raw[raw.layout == "literal"]
    subset = literal.eye_id.unique()
    default_subset = default[default.eye_id.isin(subset)]
    replacement = pd.concat([default_subset[default_subset.lens != "HAL"], literal], ignore_index=True)
    default_agg, literal_agg = aggregate_conditions(default_subset, params), aggregate_conditions(replacement, params)
    layout = []
    for scenario in ["peripheral", "reading"]:
        for metric in h1metrics:
            a = default_agg[default_agg["aggregate"] == scenario].pivot(index="eye_id", columns="lens", values=metric)
            b = literal_agg[literal_agg["aggregate"] == scenario].pivot(index="eye_id", columns="lens", values=metric)
            ratios = [d.HAL.std()/d.DIMS.std() for d in [a, b]]
            contrast = []
            for source in [default_agg, literal_agg]:
                s = source[(source["aggregate"] == scenario) & (source.lens == "HAL")]
                contrast.append(s[s.rpr_group == "hyperopic"][metric].mean()-s[s.rpr_group == "myopic"][metric].mean())
            layout.append(dict(aggregate=scenario, metric=metric, n=30, default_SD_ratio=ratios[0], literal_SD_ratio=ratios[1],
                               H1_direction_same=bool((ratios[0]-1)*(ratios[1]-1) >= 0),
                               default_H2_difference=contrast[0], literal_H2_difference=contrast[1],
                               H2_direction_same=bool(contrast[0]*contrast[1] >= 0),
                               mean_abs_paired_HAL_change=float(np.mean(abs(a.HAL-b.HAL)))))
    write_csv(OUT/"step3_layout_sensitivity.csv", layout)
    return agg, pd.DataFrame(h1summ), pd.DataFrame(h2summary)
