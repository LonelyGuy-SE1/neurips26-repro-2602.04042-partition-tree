# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Fold-level log-loss figure: Partition Tree vs CART, ours vs the paper.

Reads results/verdict.json, writes results/figure_fold_logloss.svg (committed)
and a PNG preview (git-ignored).
Neobrutalist flat palette, no gradients, no theme variables.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BG = "#FCFBF7"
INK = "#17160F"
AMBER = "#B45309"
MUTED = "#6B6757"
GRID = "#D9D4C5"
CART_FILL = "#E9E4D6"

ROOT = Path(__file__).resolve().parent.parent
V = json.loads((ROOT / "results" / "verdict.json").read_text())

groups = [
    ("Digits\n1797 rows (paper's)", V["our_numbers"]["digits_paper_dataset_1797"],
     V["paper_numbers"]["digits"]),
    ("Digits\noptdigits 5620", V["our_numbers"]["digits_optdigits_5620"],
     V["paper_numbers"]["digits"]),
    ("Letter\n20000", V["our_numbers"]["letter"], V["paper_numbers"]["letter"]),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
})

fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=200)
width = 0.33
xs = range(len(groups))

for i, (label, ours, paper) in enumerate(groups):
    pt = ours["partition_tree_paper_era"]
    cart = ours["cart_logloss_tuned"]
    x_pt, x_cart = i - width / 2 - 0.01, i + width / 2 + 0.01

    ax.bar(x_pt, pt["mean"], width, color=INK, edgecolor=INK, linewidth=1.4,
           yerr=pt["std"], capsize=5, error_kw={"ecolor": INK, "elinewidth": 1.6}, zorder=3)
    ax.bar(x_cart, cart["mean"], width, color=CART_FILL, edgecolor=INK, linewidth=1.4,
           yerr=cart["std"], capsize=5, error_kw={"ecolor": INK, "elinewidth": 1.6}, zorder=3)

    ax.text(x_pt, pt["mean"] + pt["std"] + 0.035, f"{pt['mean']:.3f}", ha="center",
            va="bottom", fontsize=9.5, color=INK, fontweight="bold", zorder=4)
    ax.text(x_cart + 0.19, cart["mean"], f"{cart['mean']:.3f}", ha="left",
            va="center", fontsize=9.5, color=INK, zorder=4)

    # paper reference markers: hollow diamond + +/- std whisker
    for x, key in ((x_pt, "partition_tree"), (x_cart, "cart_logloss_tuned")):
        pm = paper[key]
        ax.plot([x, x], [pm["mean"] - pm["std"], pm["mean"] + pm["std"]],
                color=AMBER, linewidth=1.3, zorder=5, solid_capstyle="butt")
        ax.plot(x, pm["mean"], marker="D", markersize=7.5, markerfacecolor=BG,
                markeredgecolor=AMBER, markeredgewidth=1.8, zorder=6)

ax.set_xticks(list(xs))
ax.set_xticklabels([g[0] for g in groups], fontsize=10.5, color=INK)
ax.set_ylabel("log-loss (mean ± std over 5 folds)", fontsize=11)
ax.set_ylim(0, 1.85)
ax.set_xlim(-0.62, len(groups) - 0.38)
ax.yaxis.grid(True, color=GRID, linewidth=0.8, linestyle=(0, (2, 3)), zorder=0)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
for spine in ("left", "bottom"):
    ax.spines[spine].set_linewidth(1.8)

ax.set_title("Partition Tree vs CART — log-loss on the paper's two datasets",
             loc="left", fontsize=14, fontweight="bold", pad=26)
ax.text(0, 1.035, "Bars: our 5-fold CV. Diamonds: the paper's Table 1. "
        "On the paper's stated 1797-row Digits we sit at 0.602, not 0.45.",
        transform=ax.transAxes, fontsize=9.5, color=MUTED)

handles = [
    Patch(facecolor=INK, edgecolor=INK, label="Partition Tree (ours)"),
    Patch(facecolor=CART_FILL, edgecolor=INK, label="CART log_loss (ours)"),
    Line2D([0], [0], marker="D", color=AMBER, linestyle="none", markerfacecolor=BG,
           markeredgewidth=1.8, markersize=7, label="paper Table 1 (± std)"),
]
ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=9,
          facecolor="#FFFFFF", edgecolor=INK, framealpha=1)

fig.tight_layout()
# SVG is committed (text, so the Space's git push accepts it); PNG is a local preview.
out_svg = ROOT / "results" / "figure_fold_logloss.svg"
out_png = ROOT / "results" / "figure_fold_logloss.png"
fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.18, format="svg")
fig.savefig(out_png, bbox_inches="tight", pad_inches=0.18, format="png", dpi=200)
print(out_svg)
