from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments-dir", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--features-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_comparison = pd.read_csv(args.experiments_dir / "model_comparison.csv")
    ablation = pd.read_csv(args.experiments_dir / "ablation_results.csv")
    oof = pd.read_csv(args.experiments_dir / "oof_predictions.csv")
    holdout = pd.read_csv(args.experiments_dir / "holdout_predictions.csv")
    holdout_metrics = pd.read_csv(args.experiments_dir / "holdout_metrics.csv")
    low_fpr_predictions = pd.read_csv(args.experiments_dir / "holdout_low_fpr_predictions.csv")
    modality_comparison = pd.read_csv(args.experiments_dir / "modality_comparison.csv")
    session_metrics = pd.read_csv(args.experiments_dir / "session_metrics.csv")
    session_predictions = pd.read_csv(args.experiments_dir / "session_predictions.csv")
    bootstrap_ci = pd.read_csv(args.experiments_dir / "bootstrap_confidence_intervals.csv")
    feature_importance_path = args.experiments_dir / "feature_importance.csv"
    features = pd.read_csv(args.features_dir / "features.csv")
    y = oof["label"].to_numpy()
    model_names = [col for col in oof.columns if col not in {"session", "origin_group_id", "label"}]

    plt.figure(figsize=(7, 5))
    for name in model_names:
        fpr, tpr, _ = roc_curve(y, oof[name].to_numpy())
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves, grouped CV inside train")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.output_dir / "roc_curves_cv.png", dpi=180)
    plt.close()

    sorted_modalities = modality_comparison.sort_values("roc_auc", ascending=True)
    plt.figure(figsize=(7, 4))
    plt.barh(sorted_modalities["scenario"], sorted_modalities["roc_auc"], color="#3b6f68")
    plt.xlabel("ROC AUC")
    plt.title("Behavioral, structural and fused modalities")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(args.output_dir / "modality_comparison_cv.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, split in zip(axes, ["validation", "test"]):
        group = low_fpr_predictions[low_fpr_predictions["split"] == split]
        fpr, tpr, _ = roc_curve(group["label"], group["score"])
        fnr = 1.0 - tpr
        # A perfectly ranked small test set produces curves exactly on the
        # upper, lower and left plot borders. Slightly expanded limits and
        # foreground rendering keep those valid curves visible.
        ax.plot(fpr, tpr, label="ROC: TPR", linewidth=1.8, zorder=4)
        ax.plot(fpr, fnr, label="DET: FNR", linewidth=1.8, zorder=4)
        ax.axvline(0.05, color="black", linestyle="--", linewidth=1, label="FPR=0.05")

        matrix = confusion_matrix(group["label"], group["prediction"], labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        operating_fpr = fp / (fp + tn)
        operating_tpr = tp / (tp + fn)
        ax.scatter(
            operating_fpr,
            operating_tpr,
            s=48,
            marker="o",
            facecolor="white",
            edgecolor="#1f77b4",
            linewidth=1.8,
            zorder=6,
            label="Selected threshold",
        )
        ax.annotate(
            f"threshold point\nFPR={operating_fpr:.3f}, TPR={operating_tpr:.3f}",
            xy=(operating_fpr, operating_tpr),
            xytext=(8, -30 if operating_tpr > 0.9 else 12),
            textcoords="offset points",
            fontsize=7,
            color="#1f4e79",
            arrowprops={"arrowstyle": "-", "color": "#1f4e79", "linewidth": 0.8},
        )

        ax.set_xlim(-0.006, 0.15)
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks(np.arange(0, 0.151, 0.02))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(split)
        ax.set_xlabel("False Positive Rate")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Rate")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Low-FPR operating region on holdout datasets")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.output_dir / "roc_det_low_fpr_holdout.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, split in zip(axes, ["validation", "test"]):
        group = low_fpr_predictions[low_fpr_predictions["split"] == split]
        matrix = confusion_matrix(group["label"], group["prediction"], labels=[0, 1])
        image = ax.imshow(matrix, cmap="Greens")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha="center", va="center")
        ax.set_title(split)
        ax.set_xticks([0, 1], ["human", "bot"])
        ax.set_yticks([0, 1], ["human", "bot"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.colorbar(image, ax=axes, shrink=0.75)
    fig.suptitle("Low-FPR window-level confusion matrices")
    fig.subplots_adjust(left=0.08, right=0.9, bottom=0.15, top=0.82, wspace=0.35)
    fig.savefig(args.output_dir / "low_fpr_confusion_matrices.png", dpi=180)
    plt.close(fig)

    plt.figure(figsize=(7, 5))
    for name in model_names:
        precision, recall, _ = precision_recall_curve(y, oof[name].to_numpy())
        plt.plot(recall, precision, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("PR curves, grouped CV inside train")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.output_dir / "pr_curves_cv.png", dpi=180)
    plt.close()

    sorted_models = model_comparison.sort_values("roc_auc", ascending=True)
    plt.figure(figsize=(7, 4))
    plt.barh(sorted_models["model"], sorted_models["roc_auc"])
    plt.xlabel("ROC AUC")
    plt.title("Model comparison, grouped CV")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(args.output_dir / "model_comparison_cv.png", dpi=180)
    plt.close()

    sorted_ablation = ablation.sort_values("roc_auc", ascending=True)
    plt.figure(figsize=(7, 4.8))
    plt.barh(sorted_ablation["scenario"], sorted_ablation["roc_auc"])
    plt.xlabel("ROC AUC")
    plt.title("Feature ablation, grouped CV")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(args.output_dir / "ablation_cv.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    for split, group in holdout.groupby("split", sort=False):
        observed, predicted = calibration_curve(
            group["label"].to_numpy(),
            group["score"].to_numpy(),
            n_bins=8,
            strategy="quantile",
        )
        plt.plot(predicted, observed, marker="o", label=split)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed bot share")
    plt.title("Probability calibration on holdout datasets")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "calibration_holdout.png", dpi=180)
    plt.close()

    if feature_importance_path.exists():
        importance = pd.read_csv(feature_importance_path).head(15).sort_values("importance")
        plt.figure(figsize=(7, 5.5))
        plt.barh(importance["feature"], importance["importance"], color="#287271")
        plt.xlabel("XGBoost feature importance")
        plt.title("Most influential features")
        plt.tight_layout()
        plt.savefig(args.output_dir / "feature_importance.png", dpi=180)
        plt.close()

        top_features = importance.sort_values("importance", ascending=False)["feature"].head(4).tolist()
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
        for ax, feature in zip(axes.flat, top_features):
            human = features.loc[features["label"] == 0, feature].replace([np.inf, -np.inf], np.nan).dropna()
            bot = features.loc[features["label"] == 1, feature].replace([np.inf, -np.inf], np.nan).dropna()
            combined = pd.concat([human, bot])
            low, high = combined.quantile([0.01, 0.99])
            bins = np.linspace(low, high, 30) if high > low else 10
            ax.hist(human.clip(low, high), bins=bins, density=True, alpha=0.55, label="human")
            ax.hist(bot.clip(low, high), bins=bins, density=True, alpha=0.55, label="bot")
            ax.set_title(feature)
            ax.set_ylabel("Density")
        axes.flat[0].legend()
        fig.suptitle("Distributions of influential features")
        fig.tight_layout()
        fig.savefig(args.output_dir / "feature_distributions.png", dpi=180)
        plt.close(fig)

    comparison = holdout_metrics[["split", "f1", "fpr", "roc_auc"]].copy()
    comparison["level"] = "window"
    session_comparison = session_metrics[["split", "f1", "fpr", "roc_auc"]].copy()
    session_comparison["level"] = "session"
    comparison = pd.concat([comparison, session_comparison], ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, metric, title in zip(axes, ["roc_auc", "f1", "fpr"], ["ROC AUC", "F1", "FPR"]):
        pivot = comparison.pivot(index="split", columns="level", values=metric)
        pivot.plot(kind="bar", ax=ax, rot=0)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_xlabel("")
        if ax is not axes[0] and ax.get_legend() is not None:
            ax.get_legend().remove()
    axes[0].legend(title="Decision level")
    fig.suptitle("Window and session-level holdout metrics")
    fig.tight_layout()
    fig.savefig(args.output_dir / "session_metrics.png", dpi=180)
    plt.close(fig)

    test_ci = bootstrap_ci[
        (bootstrap_ci["split"] == "test")
        & (bootstrap_ci["metric"].isin(["roc_auc", "f1", "fpr"]))
    ].copy()
    test_ci["label"] = test_ci["level"] + " " + test_ci["metric"].str.upper()
    y_pos = np.arange(len(test_ci))
    errors = np.vstack([
        test_ci["estimate"] - test_ci["ci_lower"],
        test_ci["ci_upper"] - test_ci["estimate"],
    ])
    plt.figure(figsize=(7, 4.5))
    plt.errorbar(test_ci["estimate"], y_pos, xerr=errors, fmt="o", capsize=4)
    plt.yticks(y_pos, test_ci["label"])
    plt.xlim(0, 1)
    plt.xlabel("Estimate and 95% grouped-bootstrap CI")
    plt.title("Uncertainty of test metrics")
    plt.tight_layout()
    plt.savefig(args.output_dir / "bootstrap_ci_test.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, split in zip(axes, ["validation", "test"]):
        group = session_predictions[session_predictions["split"] == split]
        matrix = confusion_matrix(group["label"], group["prediction"], labels=[0, 1])
        image = ax.imshow(matrix, cmap="Blues")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha="center", va="center")
        ax.set_title(split)
        ax.set_xticks([0, 1], ["human", "bot"])
        ax.set_yticks([0, 1], ["human", "bot"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.colorbar(image, ax=axes, shrink=0.75)
    fig.suptitle("Session-level confusion matrices")
    fig.subplots_adjust(left=0.08, right=0.9, bottom=0.15, top=0.82, wspace=0.35)
    fig.savefig(args.output_dir / "session_confusion_matrices.png", dpi=180)
    plt.close(fig)

    spectral_feature = "v_rel_power_8_12hz"
    spectral_data = [
        features.loc[features["label"] == 0, spectral_feature].clip(
            upper=features[spectral_feature].quantile(0.99)
        ),
        features.loc[features["label"] == 1, spectral_feature].clip(
            upper=features[spectral_feature].quantile(0.99)
        ),
    ]
    plt.figure(figsize=(6.5, 4.5))
    plt.boxplot(spectral_data, tick_labels=["human", "bot"], showfliers=False)
    plt.ylabel("Relative power in 8-12 Hz band")
    plt.title("Current spectral feature distribution")
    plt.tight_layout()
    plt.savefig(args.output_dir / "spectral_feature_current.png", dpi=180)
    plt.close()

    print(f"Figures saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
