"""Summarize paired changes and optionally plot the saved dictionaries without refitting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def _format(values: list[float]) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{mean(values):.3f} ± {stdev(values):.3f}"


def overview(rows: list[dict[str, object]]) -> str:
    """Compare identical seeds and keep misses separate from matched shape quality."""
    by_condition: dict[str, dict[int, dict[str, dict[str, object]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in rows:
        by_condition[str(row["condition"])][int(str(row["seed"]))][str(row["arm"])] = row
    lines = [
        "# Synthetic recovery",
        "",
        "Means and sample standard deviations over matched seeds. A single seed has no spread estimate.",
        "The similarity and recovery columns refer to the foreground bank. Differences are paired by seed.",
        "Event metrics in the first table use the calibrated detector. The mismatch oracle is cropped.",
        "",
        "| Condition | Seeds | Learned similarity | Minus frozen | Minus null | Recovered fraction | Oracle recall | Learned recall | Learned F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, seeds in by_condition.items():
        values: dict[str, list[float]] = defaultdict(list)
        for arms in seeds.values():
            model = arms["learned"]
            oracle = arms["oracle_crop" if condition == "long_mismatch" else "oracle"]

            def number(value: object) -> float:
                if not isinstance(value, (int, float)):
                    raise ValueError("Expected a numeric metric for nonempty synthetic truth")
                return float(value)

            similarity = number(model["fg_similarity"])
            values["learned"].append(similarity)
            for control in ("frozen", "null"):
                values[control].append(similarity - number(arms[control]["fg_similarity"]))
            values["oracle"].append(number(oracle["calibrated_recall"]))
            for name in ("recovered_fraction", "calibrated_recall", "calibrated_f1"):
                values[name].append(number(model[name]))
        fields = (
            "learned",
            "frozen",
            "null",
            "recovered_fraction",
            "oracle",
            "calibrated_recall",
            "calibrated_f1",
        )
        lines.append(
            "| "
            + " | ".join([condition, str(len(seeds)), *[_format(values[k]) for k in fields]])
            + " |"
        )

    def table(title: str, caption: str, fields: dict[str, str]) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                caption,
                "",
                "| Condition | Arm | " + " | ".join(fields.values()) + " |",
                "|---|---|" + "---:|" * len(fields),
            ]
        )
        for condition, cells in by_condition.items():
            for name in next(iter(cells.values())):
                columns = []
                for metric in fields:
                    observations = [cell[name].get(metric) for cell in cells.values()]
                    columns.append(
                        _format([float(v) for v in observations if isinstance(v, (int, float))])
                    )
                lines.append("| " + " | ".join([condition, name, *columns]) + " |")

    if any(row["arm"] == "B" for row in rows):
        table(
            "Matched objective comparisons",
            "A is listed as learned. Each B-E row uses its own target-free control. "
            "Excess is foreground similarity minus that control. The placement probe "
            "varies channel polarity and central timing, including both annotation edges.",
            {
                "fg_similarity": "Similarity",
                "fg_excess": "Excess",
                "recovered_fraction": "Recovered fraction",
                "signed_placement_recall": "Signed placement recall",
            },
        )
    table(
        "Calibrated event selection",
        "Each dictionary has its own cutoffs. FP/min counts every extra on the test stream. "
        "Nuisance FP/min uses only target-free segments. Precision omits seeds with no detections.",
        {
            "calibrated_proposed": "Detections",
            "calibrated_hits": "Hits",
            "calibrated_precision": "Precision",
            "calibrated_recall": "Recall",
            "calibrated_f1": "F1",
            "calibrated_fp_per_minute": "FP/min",
            "calibrated_nuisance_fp_per_minute": "Nuisance FP/min",
        },
    )
    table(
        "Ranking at a fixed review budget",
        "Keep up to one or three candidates per five-second bag before thresholding. "
        "Sum uses the configured number of strongest channel margins.",
        {
            "proposed": "All proposals",
            "precision": "All precision",
            "top1_recall": "Anchor R@1",
            "sum_top1_recall": "Sum R@1",
            "top3_recall": "Anchor R@3",
            "sum_top3_recall": "Sum R@3",
            "top3_precision": "Anchor P@3",
            "sum_top3_precision": "Sum P@3",
        },
    )
    if "base" in by_condition:
        table(
            "Focal support probes",
            "Base models and thresholds stay fixed. The same test backgrounds are used for each support.",
            {
                "support1_precision": "One channel P",
                "support1_recall": "One channel R",
                "support2_precision": "Two channels P",
                "support2_recall": "Two channels R",
            },
        )
    return "\n".join(lines) + "\n"


def plot_cell(cell: Path, output: Path) -> None:
    """Overlay sign- and lag-corrected foreground matches against each planted family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if output.exists():
        raise FileExistsError(output)
    report = json.loads((cell / "report.json").read_text())
    with np.load(cell / "dictionaries.npz", allow_pickle=False) as arrays:
        truth = arrays["targets"]
        samples = np.arange(len(truth[0])) - (len(truth[0]) - 1) // 2
        fig, axes = plt.subplots(
            2, 2, figsize=(10, 6), sharex=True, sharey=True, layout="constrained"
        )
        for i, ax in enumerate(axes.flat):
            ax.plot(4 * samples, truth[i], color="0.15", linewidth=2.5, label="Planted")
            for arm, color, style in (
                ("null", "#9b728e", ":"),
                ("frozen", "#b46a11", "--"),
                ("learned", "#007878", "-"),
            ):
                match = report["arms"][arm]["foreground"]["matches"][i]
                atom = arrays[arm][match["atom"]]
                positions = np.arange(len(atom)) - (len(atom) - 1) // 2 + match["lag"]
                aligned = np.interp(samples, positions, atom, left=0, right=0) * match["polarity"]
                ax.plot(
                    4 * samples, aligned, style, color=color, linewidth=1.7, label=arm.capitalize()
                )
            record = report["arms"]["learned"]["foreground"]["matches"][i]
            ax.set_title(
                f"{record['name'].replace('_', ' ')}    r = {record['similarity']:.3f}    gap = {record['excess']:+.3f}",
                fontsize=11,
            )
            ax.axhline(0, color="0.8", linewidth=0.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(fontsize=8, ncol=2, frameon=False)
        fig.supxlabel("Time relative to template center (ms)")
        fig.supylabel("Unit-norm amplitude")
        fig.suptitle(
            f"Foreground waveform recovery   /   {report['condition']}   /   seed {report['seed']}"
        )
        fig.savefig(output, dpi=170)
        plt.close(fig)


def main() -> None:
    """Plot an explicitly named completed cell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_cell(args.cell, args.output)


if __name__ == "__main__":
    main()
