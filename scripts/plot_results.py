"""Plot results/cross_validation.csv as results/predicted_vs_measured.png.

    python scripts/plot_results.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def deviation(predicted, measured):
    return np.sqrt(np.mean((np.array(predicted) - measured) ** 2))


def main():
    with open(RESULTS / "cross_validation.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    measured = np.array([float(row["log10_measured"]) for row in rows])

    # show a typical repeat: the one whose deviation is closest to the average
    repeats = [name for name in rows[0] if name.startswith("log10_network_")]
    scores = [deviation([float(row[name]) for row in rows], measured) for name in repeats]
    typical = repeats[int(np.argmin(np.abs(np.array(scores) - np.mean(scores))))]
    panels = (("Network, unseen nuclides", typical, "#257de0"),
              ("ELDM", "log10_eldm", "#f47230"))

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.7), sharex=True, sharey=True)
    for axis, (title, column, colour) in zip(axes, panels):
        predicted = np.array([float(row[column]) for row in rows])
        axis.plot([-6.5, 4.8], [-6.5, 4.8], color=MUTED, linewidth=1, zorder=1)
        axis.scatter(measured, predicted, s=36, color=colour, edgecolor="white",
                     linewidth=0.8, zorder=2)
        axis.set_title(f"{title}: σ = {deviation(predicted, measured):.2f}", color=INK, fontsize=12, loc="left")
        axis.set_xlabel("Measured log₁₀ half-life (s)", color=MUTED)
        axis.set(xlim=(-6.5, 4.8), ylim=(-6.5, 4.8), aspect="equal")
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Predicted log₁₀ half-life (s)", color=MUTED)
    axes[0].annotate("perfect prediction", (-4.6, -4.6), (-3.3, -5.6), color=MUTED, fontsize=9,
                     arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    figure.tight_layout()
    figure.savefig(RESULTS / "predicted_vs_measured.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
