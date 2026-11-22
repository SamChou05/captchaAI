"""Draw the local wording crossover and the out-of-sample label-budget curve."""

import json

import matplotlib.pyplot as plt
import numpy as np

from fetch import ROOT

curve = json.loads((ROOT / "cutoff.json").read_text())["a few"]["curve"]
b = json.loads((ROOT / "budgets.json").read_text())["pooled"]["all"]
blue = "#19618a"
orange = "#b95423"
fig, (ax, ay) = plt.subplots(1, 2, figsize=(9.3, 3.35), layout="constrained")
bins = list(range(2, 32, 3))
for term, color, marker in [("a few", blue, "o"), ("many", orange, "s")]:
    ax.plot(
        np.array(bins) + 1,
        [curve[str(j)][term] for j in bins],
        marker=marker,
        color=color,
        label=f"“{term}”",
        ms=4,
    )
ax.legend(frameon=False, ncols=2, loc="upper center")
ax.axvline(16.5, ls="--", lw=1, color="#888888")
ax.set(
    xlabel="Number of objects (three-count bins)",
    ylabel="Mean human rating",
    ylim=(0, 100),
    xticks=[3, 9, 15, 21, 27],
)
ax.set_title(
    "Which phrase fits the photograph?", loc="left", weight="bold", fontsize=12, pad=10
)
budgets = [1, 8, 32, 128]
effects = [
    b["delta_rmse"][f"teacher_plus_human_{n} minus teacher_plus_auto_{n}"]
    for n in budgets
]
means = -np.array([t["point"] for t in effects])
high, low = -np.array([t["ci95"] for t in effects]).T
ay.errorbar(
    range(4),
    means,
    [means - low, high - means],
    marker="o",
    ms=5,
    color=blue,
    capsize=4,
    linestyle="none",
)
ay.axhline(0, ls="--", lw=1, color="#888888")
ay.set(
    xticks=range(4),
    xticklabels=budgets,
    ylim=(-0.2, 2.4),
    xlabel="Additional ratings per phrase",
    ylabel="RMSE gain over Qwen labels",
)
ay.set_title(
    "How much do human ratings help?", loc="left", weight="bold", fontsize=12, pad=10
)
for axis in (ax, ay):
    axis.spines[["right", "top"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#888888")
    axis.grid(axis="y", alpha=0.13)
fig.savefig(ROOT / "transfer.png", dpi=165, bbox_inches="tight", pad_inches=0.12)
