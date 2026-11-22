"""Render three local scientific illustrations from the original explorer frames."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fetch import events, images, manifest, path
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from project import data, devices, layout, project

TITLES = {
    "wooden spoon": "A thumb mark corrects the drift",
    "Lego piece": "The trackers disagree",
    "kettle": "The tracker was already close",
}
BLUE = "#286cef"
ORANGE = "#fe8a27"
PINK = "#fe50a1"
GREEN = "#00dbba"


def draw(directory):
    d = data()
    src = {r["object"]: r["id"] for r in events()}
    taps = devices()
    noisy, _ = project(d, taps, "box4")
    start, size, frac = layout(d, "box4")
    directory.mkdir(parents=True, exist_ok=True)
    for name, title in TITLES.items():
        i = np.where(d["id"] == src[name])[0][0]
        m = manifest(src[name])
        frame_paths = images(m)
        with Image.open(path(frame_paths[0])) as img:
            before = np.asarray(img.convert("RGB"))
        with Image.open(path(frame_paths[-1])) as img:
            after = np.asarray(img.convert("RGB"))
        h, w = before.shape[:2]
        diag = np.hypot(w, h)
        fig, ax = plt.subplots(1, 3, figsize=(12.6, 5.6))
        fig.subplots_adjust(
            left=0.025, right=0.975, wspace=0.045, bottom=0.22, top=0.80
        )
        fig.patch.set_facecolor("#f8f8f4")
        fig.text(
            0.025, 0.94, name.capitalize() + "  /  " + title, fontsize=19, weight="bold"
        )
        fig.text(
            0.025,
            0.87,
            "Recorded task   “" + m["action"] + "”",
            fontsize=12,
            color="#424950",
        )
        labels = [
            "At contact",
            "Half a second earlier",
            f"Object crop · {1 / frac[i]:.1f}×",
        ]
        for a, p, t in zip(ax, (after, before, before), labels, strict=True):
            a.imshow(p, extent=[0, w, h, 0])
            a.set_title(t, fontsize=12, loc="left", weight="bold", pad=8)
            a.set_axis_off()
        point = d["identity"][i, 0] * diag
        ax[0].scatter(*point, s=120, facecolor="none", edgecolor="black", linewidth=4)
        ax[0].scatter(*point, s=120, facecolor="none", edgecolor=ORANGE, linewidth=2.3)
        left = start[i] * diag
        wh = size[i] * diag
        ax[1].add_patch(
            Rectangle(left, *wh, facecolor="none", edgecolor="white", linewidth=2.1)
        )
        ax[1].scatter(
            *(d["y"][i, 0] * diag),
            s=70,
            edgecolor=ORANGE,
            facecolor="none",
            linewidth=2,
        )
        axis = ax[2]
        axis.set_xlim(left[0], left[0] + wh[0])
        axis.set_ylim(left[1] + wh[1], left[1])
        crowd = noisy[i].reshape(-1, 2) * diag
        axis.scatter(*crowd[::5].T, s=6, c=GREEN, alpha=0.26, linewidth=0)
        positions = [(d["baseline"][i], "X", PINK), (d["ideal"][i], "D", GREEN)]
        for p, marker, color in positions:
            axis.scatter(
                *(p * diag),
                marker=marker,
                s=100,
                c=color,
                edgecolor="black",
                linewidth=0.9,
            )
        for c, lw in [("black", 3.5), ("white", 2.0)]:
            axis.scatter(
                *(d["y"][i, 1] * diag),
                s=170,
                edgecolor=c,
                facecolor="none",
                linewidth=lw,
            )
        hits = (np.linalg.norm(crowd / diag - d["y"][i, 1], axis=-1) <= 0.01).mean()
        val = [
            100 * np.linalg.norm(d[k][i] - d["y"][i, 1]) for k in ["baseline", "ideal"]
        ]
        fig.text(
            0.025,
            0.165,
            f"Error in opposing point, % of frame diagonal    RoMa {val[0]:.2f}    ·    Ideal correction {val[1]:.2f}    ·    Projected phone hits within 1%   {hits:.1%}",
            fontsize=11,
        )
        marks = [
            ("o", ORANGE, "Archived thumb"),
            ("o", "#282c31", "Archived opposing point"),
            ("X", PINK, "RoMa estimate"),
            ("D", GREEN, "Ideal thumb correction"),
            (".", GREEN, "Projected phone corrections"),
        ]
        handles = [
            Line2D(
                [0],
                [0],
                marker=s,
                linestyle="",
                markerfacecolor="none" if s == "o" else c,
                markeredgecolor=c,
                markeredgewidth=1.6,
                label=t,
            )
            for s, c, t in marks
        ]
        fig.legend(
            handles=handles,
            ncol=5,
            loc="lower left",
            bbox_to_anchor=(0.016, 0.069),
            frameon=False,
            handletextpad=0.2,
            columnspacing=1.1,
            fontsize=9,
        )
        fig.text(
            0.025,
            0.032,
            "EgoContact public explorer · "
            + src[name]
            + " · Phone offsets from Larsen et al. (2019) · Local research figure",
            fontsize=8,
            color="#4c545c",
        )
        fig.savefig(directory / (name.lower().replace(" ", "-") + ".png"), dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("destination", type=Path)
    draw(par.parse_args().destination)
