"""Plot the prespecified new collection pairs and archived tolerance test."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


RESULTS = Path(__file__).resolve().parents[1] / "results/qwen-flight-multi-collection"
WHOLE = "#27547b"
RELAY = "#b15321"


def plot(report, output):
    fig, (fresh, archived) = plt.subplots(1, 2, figsize=(10.6, 5.4),
                                         gridspec_kw={"width_ratios": [1.13, 1]})
    fig.subplots_adjust(left=.14, right=.96, top=.76, bottom=.23, wspace=.42)
    fig.suptitle("Can a student finish flights after training on two-action fragments?",
                 x=.04, ha="left", y=.97, weight="bold", fontsize=15)
    for ax in (fresh, archived):
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.7, color="#dedede")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a1a1a1")
        ax.tick_params(axis="both", length=0, pad=5, labelsize=9)

    labels, positions = [], []
    for group_index, (group, results) in enumerate(report["perNewCorpus"].items()):
        for seed_index, (seed, pair) in enumerate(results["matchedSeeds"].items()):
            y = 8.8 - group_index * 3.4 - seed_index
            whole, relay = [pair[key] / pair["cases"] for key in ("wholeExact", "relayExact")]
            fresh.plot([whole, relay], [y, y], color="#a1a1a1", lw=2)
            fresh.plot(whole, y, "o", ms=8, mfc="white", mec=WHOLE, mew=1.8)
            fresh.plot(relay, y, "s", ms=5.5, color=RELAY)
            labels.append(f"{group.upper()}   ·   Seed {seed}")
            positions.append(y)
    fresh.set_yticks(positions, labels)
    fresh.set_xlim(left=0)
    fresh.xaxis.set_major_locator(MaxNLocator(nbins=6))
    fresh.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fresh.set_title("Three new collections", loc="left", weight="bold", fontsize=12, pad=12)
    fresh.set_xlabel("Exact completions on 375 trips", labelpad=9)
    fresh.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=WHOLE, mew=1.8, label="Whole session"),
        Line2D([], [], marker="s", ls="", color=RELAY, label="Joined fragments"),
    ], loc="upper left", bbox_to_anchor=(-.03, -.24), ncol=2, frameon=False,
       fontsize=9, handlelength=1.2, columnspacing=1.5)

    archived.axvline(0, linewidth=1, color="#707070")
    archived.axvline(-10, linewidth=1.3, ls="--", color="#8c4e60")
    for y, (seed, pair) in zip((2, 1, 0), report["archived1325Pairs"].items()):
        effect = 100 * pair["relayMinusWhole"]
        lo, hi = [100 * x for x in pair["simultaneousTwoSided95"]]
        archived.errorbar(effect, y, xerr=[[effect-lo], [hi-effect]], fmt="o",
                          color=WHOLE, linewidth=2, capsize=4)
        archived.annotate(f"{effect:+.1f}", (effect, y), xytext=(0, 10),
                          textcoords="offset points", ha="center", fontsize=9)
    archived.set_yticks((2, 1, 0), [f"Seed {s}" for s in report["archived1325Pairs"]])
    archived.set_ylim(-.55, 2.65)
    archived.set_title("Original collection, retested", loc="left", weight="bold", fontsize=12, pad=12)
    archived.set_xlabel("Fragment minus whole success (percentage points)", labelpad=9, fontsize=9)
    archived.legend(handles=[Line2D([], [], ls="--", color="#8c4e60", label="10-point loss tolerance")],
                    loc="upper left", bbox_to_anchor=(-.03, -.24), frameon=False, fontsize=9)
    fig.text(.04, .855,
             "Each row compares a matched training seed. Archived fits share 1,325 new trips and simultaneous 95% intervals.",
             fontsize=10, color="#474747")
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=RESULTS / "summary.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "training-comparison.png")
    args = parser.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.output)
