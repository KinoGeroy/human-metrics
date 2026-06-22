from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "artifacts" / "experiments" / "holdout_low_fpr_metrics.csv"
OUTPUT_PATH = ROOT / "artifacts" / "figures" / "low_fpr_holdout_thesis_replacement.png"


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return centre - half_width, centre + half_width


def add_confusion_matrix(
    ax: plt.Axes,
    matrix: np.ndarray,
    title: str,
    fpr: float,
    recall: float,
) -> None:
    colors = np.array(
        [
            ["#dff2ee", "#fde7e7"],
            ["#f2f5f7", "#dff2ee"],
        ]
    )
    for row in range(2):
        for col in range(2):
            ax.add_patch(
                plt.Rectangle(
                    (col - 0.5, row - 0.5),
                    1,
                    1,
                    facecolor=colors[row, col],
                    edgecolor="white",
                    linewidth=2,
                )
            )
            text_color = "#cc4c4c" if (row, col) == (0, 1) else "#207f75"
            if (row, col) == (1, 0):
                text_color = "#526d82"
            ax.text(
                col,
                row,
                str(int(matrix[row, col])),
                ha="center",
                va="center",
                fontsize=22,
                fontweight="bold",
                color=text_color,
            )

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1], ["человек", "бот"])
    ax.set_yticks([0, 1], ["человек", "бот"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, labelsize=11, pad=6)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=42, color="#17324d")
    ax.text(
        0.5,
        1.12,
        "Предсказанный класс",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color="#526d82",
    )
    ax.set_ylabel("Истинный класс", fontsize=10, color="#526d82", labelpad=10)
    ax.text(
        0.5,
        -0.20,
        f"FPR = {fpr * 100:.2f}%   ·   Recall = {recall * 100:.2f}%",
        transform=ax.transAxes,
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#17324d",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)


def main() -> None:
    metrics = pd.read_csv(METRICS_PATH).set_index("split")
    order = ["validation", "test"]
    labels = ["Проверочная выборка", "Тестовая выборка"]
    colors = ["#2a9d8f", "#d95d5d"]

    fpr_values = np.array([metrics.loc[split, "fpr"] for split in order])
    intervals = [
        wilson_interval(
            int(metrics.loc[split, "fp"]),
            int(metrics.loc[split, "tn"] + metrics.loc[split, "fp"]),
        )
        for split in order
    ]
    lower_errors = fpr_values - np.array([interval[0] for interval in intervals])
    upper_errors = np.array([interval[1] for interval in intervals]) - fpr_values

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig = plt.figure(figsize=(13.6, 6.2), constrained_layout=False)
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.35, 1, 1],
        left=0.055,
        right=0.98,
        top=0.79,
        bottom=0.22,
        wspace=0.38,
    )

    ax_fpr = fig.add_subplot(grid[0, 0])
    positions = np.arange(2)
    ax_fpr.bar(
        positions,
        fpr_values * 100,
        color=colors,
        width=0.56,
        zorder=3,
    )
    ax_fpr.errorbar(
        positions,
        fpr_values * 100,
        yerr=np.vstack([lower_errors, upper_errors]) * 100,
        fmt="none",
        ecolor="#17324d",
        elinewidth=1.6,
        capsize=6,
        capthick=1.6,
        zorder=4,
    )
    ax_fpr.axhline(
        5,
        color="#e3a82b",
        linestyle=(0, (5, 3)),
        linewidth=2,
        label="Целевой предел FPR = 5%",
        zorder=2,
    )
    for index, value in enumerate(fpr_values):
        false_positives = int(metrics.loc[order[index], "fp"])
        negatives = int(metrics.loc[order[index], "tn"] + metrics.loc[order[index], "fp"])
        ax_fpr.text(
            index,
            value * 100 + 0.65,
            f"{value * 100:.2f}%\n({false_positives} из {negatives})",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#17324d",
        )
    ax_fpr.set_xticks(positions, labels)
    ax_fpr.set_ylabel("Доля ложноположительных решений, %")
    ax_fpr.set_title("Сравнение FPR\nпри фиксированном пороге", fontweight="bold", color="#17324d")
    ax_fpr.set_ylim(0, max(30, upper_errors[1] * 100 + 4))
    ax_fpr.grid(axis="y", color="#dce5eb", linewidth=0.8, zorder=0)
    ax_fpr.legend(loc="upper left", frameon=False, fontsize=10)
    ax_fpr.tick_params(axis="x", labelsize=10)
    ax_fpr.spines[["top", "right"]].set_visible(False)
    ax_fpr.spines[["left", "bottom"]].set_color("#93a7b5")
    ax_fpr.text(
        0.5,
        -0.25,
        "Вертикальные отрезки — 95%-ный интервал Уилсона",
        transform=ax_fpr.transAxes,
        ha="center",
        fontsize=9.5,
        color="#526d82",
    )

    for column, split, title in zip([1, 2], order, labels):
        ax_matrix = fig.add_subplot(grid[0, column])
        matrix = np.array(
            [
                [metrics.loc[split, "tn"], metrics.loc[split, "fp"]],
                [metrics.loc[split, "fn"], metrics.loc[split, "tp"]],
            ]
        )
        add_confusion_matrix(
            ax_matrix,
            matrix,
            title,
            float(metrics.loc[split, "fpr"]),
            float(metrics.loc[split, "recall"]),
        )

    threshold = float(metrics.loc["validation", "threshold"])
    fig.suptitle(
        "Оценка режима классификации с ограничением ложноположительных решений",
        fontsize=19,
        fontweight="bold",
        color="#17324d",
        y=0.95,
    )
    fig.text(
        0.5,
        0.075,
        (
            f"Порог {threshold:.4f} выбран только по out-of-fold прогнозам обучающей выборки. "
            "На малом test каждое ложноположительное решение изменяет FPR на 5,56 п. п."
        ),
        ha="center",
        fontsize=10.5,
        color="#3b556b",
        bbox={"boxstyle": "round,pad=0.65", "facecolor": "#eef4f7", "edgecolor": "none"},
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
