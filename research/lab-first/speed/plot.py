"""Display measured jump naturalness and utility of each learned timing policy."""

import json

import matplotlib.pyplot as plt
import numpy as np

from people import ROOT

d = np.load(ROOT / "jump_ratings.npz")
m = d["intact"].mean(0) * 100
labels = [f"{v:g}" for v in d["grid"]]
fig, (ax, bx) = plt.subplots(
    1,
    2,
    figsize=(10.3, 3.9),
    gridspec_kw={"width_ratios": [1.0, 1.04]},
    layout="constrained",
)
im = ax.imshow(m, origin="lower", cmap="YlGnBu", vmin=20, vmax=70)
p = np.arange(0, 9, 2)
ax.set_xticks(p, labels[::2])
ax.set_yticks(p, labels[::2])
ax.set(xlabel="Descent speed (×)", ylabel="Ascent speed (×)")
ax.plot([-0.5, 8.5], [-0.5, 8.5], linewidth=0.7, color="#aaa", ls="--")
ax.scatter([4], [5], s=80, marker="*", color="#edaf25")
fig.colorbar(im, ax=ax, label="Mean rating / 100", shrink=0.85)
ax.set_title("Which jump looks natural?", loc="left", fontsize=12, weight="bold")
r = json.loads((ROOT / "jumps.json").read_text())["intact_swaps"]
methods = [
    "human_1",
    "human_8",
    "human_32",
    "binary_32",
    "faster_ascent",
    "direct_panel",
]
titles = [
    "1 real score",
    "8 real scores",
    "32 real scores",
    "32 scores as bits",
    "Faster ascent¹",
    "Same-pair panel²",
]
for j, k in enumerate(methods):
    v = r["differences"][f"{k} minus physics"]
    a = v["gain"] * 100
    lo, hi = np.array(v["ci95"]) * 100
    bx.errorbar(
        a,
        j,
        xerr=[[a - lo], [hi - a]],
        color="#116988" if j < 4 else "#ac5a27",
        capsize=4,
        marker="o",
        ms=5,
    )
bx.axvline(0, color="#777", lw=1)
bx.set_yticks(range(len(titles)), titles)
bx.invert_yaxis()
bx.set(xlabel="Gain over symmetric choice (points / 100)", xlim=(-0.3, 4.2))
bx.spines[["right", "top", "left"]].set_visible(False)
bx.grid(axis="x", alpha=0.16)
bx.set_title("Selecting between swapped rates", loc="left", fontsize=12, weight="bold")
fig.savefig(ROOT / "naturalness.png", dpi=155, bbox_inches="tight", pad_inches=0.14)
