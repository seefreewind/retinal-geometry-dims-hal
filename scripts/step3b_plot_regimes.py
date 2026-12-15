"""Three-column quantitative figure: bilateral and reading estimands are distinct."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.common import OUT, write_csv
from src.experiments.step3b_support import verify_originals, NAMES, METRICS
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Figure contract: show how the estimand changes variance attribution, not an
# a priori assertion that shape must dominate every outcome. Common ST scale,
# no stacking/normalization of interacting total indices, source data and CIs
# remain in the companion CSV. Python-only editable vector exports.
plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
                     "font.size":8, "axes.titlesize":9, "svg.fonttype":"none", "pdf.fonttype":42})


def main():
    data = pd.read_csv(OUT/"step3b_sobol_indices.csv")
    fig = plt.figure(figsize=(11.2, 5.4), layout="constrained")
    outer = fig.add_gridspec(2, 4, width_ratios=[1, 1, 2.10, .10])
    maximum = max(1., data.ST.max())
    image = None
    axis_labels = ["Shape", "NT tilt", "Pupil", "Lag", "Down gaze", "Vertex", "Frame slip"]
    for i, lens in enumerate(["DIMS", "HAL"]):
        for j, (regimes, titles) in enumerate([
            (["far_plus20"], ["Far: unilateral +20°"]),
            (["far_bilateral20"], ["Far: mean −20°/+20°"]),
            (["near_foveal0", "near_bilateral20"], ["Reading: foveal 0°", "Reading: peripheral mean ±20°"])
        ]):
            inner = outer[i, j].subgridspec(1, len(regimes), wspace=.08)
            for k, (regime, title) in enumerate(zip(regimes, titles)):
                ax = fig.add_subplot(inner[k])
                d = data[(data.regime == regime) & (data.lens == lens)]
                values = d.pivot(index="variable", columns="metric", values="ST").loc[NAMES, METRICS].to_numpy()
                image = ax.imshow(values, vmin=0, vmax=maximum, cmap="cividis", aspect="auto")
                for r in range(7):
                    for c in range(4):
                        v = values[r,c]
                        text = "<0.1" if 0 < v < .001 else f"{100*v:.0f}"
                        ax.text(c,r,text,ha="center",va="center",fontsize=7,color="black" if v > .48*maximum else "white")
                ax.set(xticks=range(4), xticklabels=["Mean D", "F", "ΔF", "MTF band"], yticks=range(7),
                       yticklabels=axis_labels if j == 0 else [])
                ax.tick_params(axis="x", rotation=45, labelsize=7)
                ax.tick_params(length=0)
                ax.add_patch(Rectangle((-.5,-.5),4,2,fill=False,edgecolor="white",lw=1.))
                if i == 0: ax.set_title(title, pad=10)
                if j == 0:
                    ax.set_ylabel(lens, fontweight="bold", fontsize=10)
                    if i == 0: ax.text(-.50,1.10,"a",transform=ax.transAxes,fontweight="bold",fontsize=11)
                if i == 0 and k == 0 and j > 0:
                    ax.text(-.08,1.10,"b" if j == 1 else "c",transform=ax.transAxes,fontweight="bold",fontsize=11)
    color_axis = fig.add_subplot(outer[:, 3])
    fig.colorbar(image, cax=color_axis, label="Raw total Sobol ST (cell numbers: %)")
    fig.suptitle("Same Saltelli nodes, Nbase=512: local versus bilateral peripheral optical signals", fontsize=11)
    fig.supxlabel("Reading nominal down-gaze: 15°; GSA gaze remains sampled over 0–20°. 95% CIs: companion table.", fontsize=8)
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"step3b_sobol_regimes.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # Human-readable ST/rank tables, all four outputs and all five regimes.
    rows = []
    for metric in METRICS:
        for lens in ["DIMS","HAL"]:
            for variable in NAMES:
                row = dict(metric=metric,lens=lens,variable=variable)
                for regime in ["far_plus20","far_bilateral20","near_foveal0","near_plus20","near_bilateral20"]:
                    r = data[(data.metric == metric)&(data.lens == lens)&(data.variable == variable)&(data.regime == regime)].iloc[0]
                    row[regime+"_ST_percent"] = 100*r.ST
                    row[regime+"_rank"] = int(r.rank_ST)
                    row[regime+"_ST_lo_percent"],row[regime+"_ST_hi_percent"] = 100*r.ST_lo,100*r.ST_hi
                rows.append(row)
    write_csv(OUT/"step3b_sobol_core_comparison.csv", rows)
    verify_originals()
    print("Supplemental figure and full ST/rank comparison exported")


if __name__ == "__main__": main()
