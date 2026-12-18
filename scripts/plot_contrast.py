"""Plot completed A-E comparisons and aligned waveforms without fitting any models."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ARMS = ("learned", "B", "C", "D", "E")
INK, MUTED, GREEN, ORANGE, GRID = "#162e43", "#496079", "#007c77", "#bb5929", "#dbe4ea"


def _overview(root: Path, output: Path) -> None:
    rows = json.loads((root / "summary.json").read_text())
    base = {(r["seed"], r["arm"]): r for r in rows if r["condition"] == "base"}
    seeds = sorted({seed for seed, _ in base})
    if not seeds or any((s, name) not in base for s in seeds for name in ARMS):
        raise ValueError("Expected completed A-E base evaluations")
    mass = np.empty((len(seeds), 5))
    shuffled = np.empty_like(mass)
    excess = np.empty_like(mass)
    hits = np.empty_like(mass)
    control = np.empty_like(mass)
    for i, seed in enumerate(seeds):
        audit = json.loads((root / "base" / f"seed-{seed}" / "diagnostics.json").read_text())
        for j, arm in enumerate(ARMS):
            row = base[seed, arm]
            mass[i, j] = audit[f"{arm}_end"]["mass_near_event"]
            shuffled[i, j] = audit[f"{arm}_end"]["mass_shuffled"]
            excess[i, j] = row["fg_excess"]
            hits[i, j] = row["calibrated_hits"]
            control[i, j] = base[seed, row["control"]]["calibrated_hits"]
    n = sum(base[s, "learned"]["calibrated_planted"] for s in seeds)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.subplots_adjust(left=0.057, right=0.98, top=0.65, bottom=0.23, wspace=0.30)
    fig.text(
        0.033, 0.91, "How the training objective affects waveform recovery", weight="bold", size=18
    )
    label = ", ".join(map(str, seeds))
    fig.text(
        0.033,
        0.84,
        f"Synthetic EEG    /    seeds {label}    /    {n} held-out events per method",
        color=MUTED,
    )
    x = np.arange(5)
    panels = [
        ("Training alignment", "Weight within 48 ms of the planted center"),
        ("Waveform similarity", "Gain over the matched target-free fit"),
        ("Test detections", "Correct events at the calibrated cutoff"),
    ]
    for ax, (title, detail) in zip(axes, panels, strict=True):
        ax.text(0, 1.17, title, transform=ax.transAxes, size=12, weight="bold")
        ax.text(0, 1.055, detail, transform=ax.transAxes, size=9, color=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.tick_params(length=0, pad=6)
        ax.set_xticks(x, list("ABCDE"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlim(-0.55, 4.55)
    for ax, y, z, labels in (
        (axes[0], mass.mean(0), shuffled.mean(0), ("Actual", "Shuffled")),
        (axes[2], hits.sum(0), control.sum(0), ("Trained with targets", "Control")),
    ):
        ax.bar(x - 0.18, y, width=0.35, color=GREEN, label=labels[0])
        ax.bar(x + 0.18, z, width=0.35, color="#9fadc0", label=labels[1])
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0, -0.135),
            ncol=2,
            frameon=False,
            fontsize=9,
            handlelength=1.25,
            columnspacing=1.2,
        )
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].bar(x, excess.mean(0), width=0.59, color=GREEN, label="Mean")
    for i, row in enumerate(excess):
        axes[1].scatter(
            x + (i - (len(excess) - 1) / 2) * 0.095,
            row,
            s=34,
            zorder=4,
            edgecolors="white",
            color=ORANGE,
            label="Individual seeds" if i == 0 else None,
        )
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.135),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=1.25,
    )
    axes[2].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[2].set_ylim(0, max(1, float(max(hits.sum(0).max(), control.sum(0).max())) * 1.23))
    for bars in axes[2].containers:
        axes[2].bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    fig.savefig(output / "objectives.png", dpi=160)
    plt.close(fig)


def _waveforms(root: Path, output: Path, arm: str) -> None:
    cells = sorted((root / "base").glob("seed-*"))
    fig, axes = plt.subplots(
        len(cells),
        4,
        figsize=(13, 2.5 * len(cells) + 1.4),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(
        top=0.78 if len(cells) == 1 else 0.84,
        left=0.075,
        right=0.987,
        bottom=0.125,
        hspace=0.35,
        wspace=0.12,
    )
    fig.text(
        0.046,
        0.94,
        f"Aligned foreground waveforms    /    experiment {arm}",
        weight="bold",
        size=17,
    )
    for i, cell in enumerate(cells):
        report = json.loads((cell / "report.json").read_text())
        with np.load(cell / "dictionaries.npz", allow_pickle=False) as arrays:
            truth = arrays["targets"]
            t = np.arange(truth.shape[1]) - (truth.shape[1] - 1) // 2
            for j, ax in enumerate(axes[i]):
                ax.axhline(0, color=GRID, lw=0.8)
                ax.plot(t * 4, truth[j], color=INK, lw=2.3, label="Planted")
                for name, color, style, label in (
                    ("learned", "#8392a1", ":", "Baseline A"),
                    (f"{arm}_null", ORANGE, "--", f"{arm} control"),
                    (arm, GREEN, "-", f"Experiment {arm}"),
                ):
                    match = report["arms"][name]["foreground"]["matches"][j]
                    curve = arrays[name][match["atom"]] * match["polarity"]
                    aligned = np.interp(t, t + match["lag"], curve, left=0, right=0)
                    ax.plot(t * 4, aligned, color=color, ls=style, lw=1.7, label=label)
                record = report["arms"][arm]["foreground"]["matches"][j]
                title = record["name"].replace("_", " ").capitalize()
                ax.set_title(f"{title}    Δ {record['excess']:+.3f}", size=10.5)
                if j == 0:
                    ax.set_ylabel(f"Seed {report['seed']}", weight="bold")
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["bottom", "left"]].set_color(GRID)
                ax.tick_params(length=0, labelsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper right", ncol=4, frameon=False, bbox_to_anchor=(0.985, 0.99)
    )
    fig.text(
        0.046,
        0.035,
        "Time in ms relative to center. Unit-norm templates. Δ is similarity minus the matched control. Missing overlap is zero-filled.",
        color=MUTED,
        size=10,
    )
    fig.savefig(output / f"waveforms-{arm}.png", dpi=160)
    plt.close(fig)


def main() -> None:
    """Write a comparison and one set of aligned shapes into a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=ARMS[1:], default="E")
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    args.output.mkdir(parents=True, exist_ok=False)
    _overview(args.root, args.output)
    _waveforms(args.root, args.output, args.arm)


if __name__ == "__main__":
    main()
