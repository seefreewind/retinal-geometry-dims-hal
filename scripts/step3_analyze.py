"""Population tests, publication figures, source-data exports and MC diagnostics."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import *
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from src.experiments.cohort_statistics import analyze, summarize
from src.experiments.sobol import sobol_indices

COLORS = {"SV": "#555555", "DIMS": "#397CA5", "HAL": "#CF7845"}

# Figure contract: quantified optical variability and baseline-vs-increment
# comparisons, NOT a clinical efficacy claim. Quantitative grids; paired-eye
# source data, explicit n, 2000 eye/block bootstrap intervals, editable PDF/SVG.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.linewidth": .7})


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT/f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel_label(ax, label):
    ax.text(-.14, 1.06, label, transform=ax.transAxes, fontweight="bold", fontsize=11)


def violin(ax, data, metric, ylabel):
    for i, name in enumerate(["SV", "DIMS", "HAL"]):
        y = data[data.lens == name][metric].to_numpy()
        if np.ptp(y) > 1e-12:
            body = ax.violinplot(y, positions=[i], widths=.75, showmedians=True, showextrema=False)
            for v in body["bodies"]:
                v.set_facecolor(COLORS[name]); v.set_alpha(.65)
            body["cmedians"].set_color("black")
        else: ax.plot([i-.2, i+.2], [y[0]]*2, color=COLORS[name])
    ax.set(xticks=[0, 1, 2], xticklabels=["SV", "DIMS", "HAL"], ylabel=ylabel)


def cohort_figure(agg):
    params = pd.read_csv(OUT/"step3_cohort_params.csv")
    d = agg[agg["aggregate"] == "peripheral"]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.0), layout="constrained")
    scatter = axes[0, 0].scatter(params.shape_ratio, params.bare_rpr25_D, c=params.sr_d, cmap="viridis", s=9, alpha=.7, rasterized=True)
    fig.colorbar(scatter, ax=axes[0, 0], label="Paraxial SR (D)", fraction=.045, pad=.02)
    axes[0, 0].set(xlabel="Axial/equatorial semiaxis ratio", ylabel="Bare-eye +25 deg RPR (D)", title="Anatomical shape and baseline RPR")
    axes[0, 0].axvline(1, color="gray", ls=":", lw=.7)
    counts = params.rpr_group.value_counts()
    for group, color in [("hyperopic", "#D7B67A"), ("near_emmetropic", "#8F9FAB"), ("myopic", "#729CA1")]:
        axes[0, 1].hist(params[params.rpr_group == group].bare_rpr25_D, bins=np.linspace(-2.1, 2.6, 25),
                        color=color, alpha=.8, label=f"{group.replace('_', ' ')}: n={counts.get(group, 0)}")
    axes[0, 1].set(xlabel="Bare-eye +25 deg RPR (D)", ylabel="Eyes", title="Baseline strata (N=300)")
    axes[0, 1].legend(fontsize=7)
    violin(axes[1, 0], d, "D_mean_total", "Mean peripheral defocus (D)")
    violin(axes[1, 1], d, "F_myopic", "Myopic-energy fraction")
    violin(axes[2, 0], d, "MTF_band", "Mean MTF, 3-12 cpd")
    for name in ["DIMS", "HAL"]:
        q = d[d.lens == name]
        axes[2, 1].scatter(q.bare_rpr25_D, q.delta_F_myopic, s=7, alpha=.4, color=COLORS[name], label=name, rasterized=True)
        slope, intercept = np.polyfit(q.bare_rpr25_D, q.delta_F_myopic, 1)
        x = np.array([q.bare_rpr25_D.min(), q.bare_rpr25_D.max()])
        axes[2, 1].plot(x, slope*x+intercept, color=COLORS[name], lw=1.1)
    axes[2, 1].set(xlabel="Bare-eye +25 deg RPR (D)", ylabel="Net myopic-energy increment")
    axes[2, 1].legend()
    for ax, label in zip(axes.ravel(), "abcdef"): panel_label(ax, label)
    fig.suptitle("Paired optical outcomes across 300 synthetic eyes", fontsize=11)
    save(fig, "step3_cohort_distributions")


def h2_figure(summary):
    d = summary[(summary.grouping == "rpr_group") & (summary["aggregate"] == "peripheral")]
    params = pd.read_csv(OUT/"step3_cohort_params.csv")
    counts = params.rpr_group.value_counts()
    groups = ["hyperopic", "near_emmetropic", "myopic"]
    metrics = [("F_myopic", "Absolute myopic fraction"), ("delta_F_myopic", "Net myopic fraction increment"),
               ("F_moderate", "Moderate window [-4, -0.5) D"), ("F_excessive", "Excessive window < -4 D"),
               ("delta_MTF_rel", "Relative band contrast loss"), ("flip_to_myopic", "Matched-ray sign-flip fraction")]
    fig, axes = plt.subplots(2, 3, figsize=(9.1, 5.1), layout="constrained")
    for ax, (metric, title), label in zip(axes.ravel(), metrics, "abcdef"):
        for j, name in enumerate(["DIMS", "HAL"]):
            rows = d[(d.metric == metric) & (d.lens == name)].set_index("group").loc[groups]
            mean = rows["mean"].to_numpy()
            error = np.array([mean-rows.mean_lo, rows.mean_hi-mean])
            ax.bar(np.arange(3)+(j-.5)*.34, mean, width=.32, color=COLORS[name], alpha=.85, label=name)
            ax.errorbar(np.arange(3)+(j-.5)*.34, mean, yerr=np.maximum(error, 0), fmt="none", ecolor="black", capsize=2, lw=.7)
        ax.set(xticks=range(3), xticklabels=[f"Hyperopic\nn={counts['hyperopic']}", f"Near-zero\nn={counts['near_emmetropic']}", f"Myopic\nn={counts['myopic']}"], title=title)
        ax.axhline(0, color="gray", lw=.5)
        panel_label(ax, label)
    fig.legend(handles=[Patch(facecolor=COLORS[n], label=n) for n in ["DIMS", "HAL"]],
               loc="outside lower center", ncol=2, fontsize=8)
    fig.suptitle("Baseline RPR: absolute dose versus net lens increment\nEqual-weight ±15/±25 deg averages; mean and 95% eye-bootstrap CI", fontsize=10)
    save(fig, "step3_rpr_stratification")


def sobol_figure():
    data = pd.read_csv(OUT/"step3_sobol_indices.csv")
    variables = ["retinal_shape", "retinal_tilt_deg", "pupil_mm", "lag_D", "down_gaze_deg", "vertex_mm", "frame_slip_mm"]
    labels = ["Shape", "NT tilt", "Pupil", "Lag", "Gaze", "Vertex", "Frame slip"]
    metrics = ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band"]
    titles = ["Mean defocus", "Myopic fraction", "Net myopic increment", "MTF band"]
    rows = [(s, n) for s in ["peripheral20", "reading"] for n in ["DIMS", "HAL"]]
    fig, axes = plt.subplots(4, 4, figsize=(9.0, 10.0), layout="constrained")
    for i, (scenario, lens) in enumerate(rows):
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            d = data[(data.scenario == scenario) & (data.lens == lens) & (data.metric == metric)].set_index("variable").loc[variables]
            y = np.arange(7)
            for offset, stat, alpha in [(-.17, "S1", .4), (.17, "ST", .95)]:
                values = d[stat].to_numpy()
                error = np.array([values-d[stat+"_lo"], d[stat+"_hi"]-values])
                ax.barh(y+offset, values, height=.30, color=COLORS[lens], alpha=alpha)
                # Some percentile CIs need not contain a noisy point estimate.
                ax.hlines(y+offset, d[stat+"_lo"], d[stat+"_hi"], color="black", lw=.6)
            ax.axvline(0, color="gray", lw=.5)
            ax.set(yticks=y, yticklabels=labels if j == 0 else [], xlabel="Variance index", title=titles[j] if i == 0 else "")
            low = min(-.06, float(data[["S1_lo", "ST_lo"]].min().min())-.02)
            high = max(1.02, float(data[["S1_hi", "ST_hi"]].max().max())+.02)
            ax.set_xlim(low, high)
            ax.invert_yaxis()
            if j == 0: ax.set_ylabel(f"{lens}: {'20 deg' if scenario == 'peripheral20' else 'reading'}", fontweight="bold")
            ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(facecolor="#777777", alpha=.4, label="First-order S1"), Patch(facecolor="#777777", alpha=.95, label="Total ST")],
               loc="outside lower center", ncol=2, fontsize=8)
    fig.suptitle("Direct Saltelli optical simulations: raw indices and 95% block-bootstrap CIs", fontsize=10)
    save(fig, "step3_sobol_sensitivity")


def main():
    agg, h1, h2 = analyze()
    cohort_figure(agg)
    h2_figure(h2)
    sobol_figure()
    # Sampling stability and theoretical bounds are diagnosed, never enforced
    # by clipping raw estimates into a physically attractive result.
    raw = pd.read_csv(OUT/"step3_sobol_evaluations.csv")
    columns = [c for c in raw if "|" in c]
    n = int(raw.row.max()+1)
    values = raw[columns].to_numpy().reshape(9, n, len(columns))
    first, total, _ = sobol_indices(values, bootstrap=10)
    half_first, half_total, _ = sobol_indices(values[:, :n//2], bootstrap=10)
    checks = []
    for m, key in enumerate(columns):
        checks.append(dict(output=key, base_n=n, sum_S1=first[:, m].sum(),
                           count_ST_below_S1=int(np.sum(total[:, m] < first[:, m])),
                           max_abs_S1_change_half_to_full=float(np.max(abs(first[:, m]-half_first[:, m]))),
                           max_abs_ST_change_half_to_full=float(np.max(abs(total[:, m]-half_total[:, m])))))
    write_csv(OUT/"step3_sobol_convergence.csv", checks)
    # Spectral rank changes smaller than the specified 0.01 band error budget
    # are explicitly labeled unresolved, while strict ordering remains reported.
    spectral = pd.read_csv(OUT/"step3_polychromatic_check.csv")
    resolved = []
    for _, group in spectral.groupby(["shape", "scenario", "field_deg"]):
        for i in range(len(group)):
            for j in range(i):
                a, b = group.iloc[i], group.iloc[j]
                delta = a.mono_MTF_band-b.mono_MTF_band
                if abs(delta) > .01: resolved.append(delta*(a.poly_MTF_band-b.poly_MTF_band) > 0)
    gate = json.loads((OUT/"step3_gate3a.json").read_text())
    gate["resolved_rank_agreement_at_0.01"] = float(np.mean(resolved))
    gate["resolved_rank_comparisons"] = len(resolved)
    shape_trends = []
    for (scenario, field, lens), group in spectral.groupby(["scenario", "field_deg", "lens"]):
        mono, poly = group.mono_MTF_band.to_numpy(), group.poly_MTF_band.to_numpy()
        resolved_shape = []
        for i in range(3):
            for j in range(i):
                if abs(mono[i]-mono[j]) > .01:
                    resolved_shape.append((mono[i]-mono[j])*(poly[i]-poly[j]) > 0)
        shape_trends.append(dict(scenario=scenario, field_deg=field, lens=lens, n_shapes=3,
                                 mono_range=float(np.ptp(mono)), poly_range=float(np.ptp(poly)),
                                 spearman_rho=float(stats.spearmanr(mono, poly).statistic) if np.ptp(mono) > .001 else np.nan,
                                 resolved_comparisons=len(resolved_shape),
                                 resolved_direction_agreement=float(np.mean(resolved_shape)) if resolved_shape else np.nan))
    write_csv(OUT/"step3_polychromatic_shape_trends.csv", shape_trends)
    (OUT/"step3_gate3a.json").write_text(json.dumps(gate, indent=2))
    print("H1", h1[(h1["aggregate"] == "peripheral") & h1.metric.isin(["F_myopic", "delta_F_myopic", "MTF_band", "delta_MTF_rel"])].to_string(index=False))


if __name__ == "__main__": main()
