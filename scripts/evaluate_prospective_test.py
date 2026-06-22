from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train_models import (
    aggregate_session_predictions,
    build_models,
    choose_thresholds,
    evaluate_holdouts,
    grouped_cv_predictions,
    metric_row,
    modality_feature_sets,
    predict_scores,
)


def main() -> int:
    train_dir = Path("artifacts/features")
    test_dir = Path("artifacts/features_prospective")
    output = Path("artifacts/experiments_prospective")
    output.mkdir(parents=True, exist_ok=True)

    schema = json.loads((train_dir / "feature_schema.json").read_text(encoding="utf-8"))
    catalog = pd.read_csv(train_dir / "feature_catalog.csv")
    train = pd.read_csv(train_dir / "train_features.csv")
    test = pd.read_csv(test_dir / "test_features.csv")
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    groups = train["origin_group_id"].astype(str).to_numpy()
    feature_sets = modality_feature_sets(schema, catalog)

    rows = []
    prediction_frames = []
    for scenario in ["behavioral_only", "fused"]:
        features = feature_sets[scenario]
        for model_name in ["Random Forest", "HistGradientBoosting", "XGBoost"]:
            model = build_models(42)[model_name]
            oof, _ = grouped_cv_predictions(
                build_models(42)[model_name],
                train[features].to_numpy(dtype=float),
                y_train,
                groups,
                42,
            )
            model.fit(train[features].to_numpy(dtype=float), y_train)
            score = predict_scores(model, test[features].to_numpy(dtype=float))
            thresholds = choose_thresholds(y_train, oof)
            for criterion in ["max_f1", "fpr_le_0_05"]:
                selected = thresholds[thresholds["criterion"] == criterion]
                if selected.empty:
                    continue
                threshold = float(selected.iloc[0]["threshold"])
                row = metric_row(y_test, score, threshold)
                row.update({
                    "scenario": scenario,
                    "model": model_name,
                    "criterion": criterion,
                    "threshold": threshold,
                    "windows": len(test),
                    "sessions": test["session"].nunique(),
                })
                rows.append(row)
            prediction_frames.append(pd.DataFrame({
                "session": test["session"].astype(str),
                "origin_group_id": test["origin_group_id"].astype(str),
                "label": y_test,
                "score": score,
                "split": "prospective_test",
                "model": f"{scenario}:{model_name}",
            }))

    metrics = pd.DataFrame(rows).sort_values(["scenario", "roc_auc"], ascending=[True, False])
    metrics.to_csv(output / "prospective_window_metrics.csv", index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    session_rows = []
    for model, part in predictions.groupby("model"):
        for aggregation in ["mean", "median", "q75"]:
            sessions = aggregate_session_predictions(part.assign(model=model), aggregation)
            score = sessions["score"].to_numpy(dtype=float)
            y = sessions["label"].to_numpy(dtype=int)
            row = metric_row(y, score, 0.5)
            row.update({
                "model": model,
                "aggregation": aggregation,
                "sessions": len(sessions),
                "human_sessions": int((y == 0).sum()),
                "bot_sessions": int((y == 1).sum()),
            })
            session_rows.append(row)
    session_metrics = pd.DataFrame(session_rows).sort_values("roc_auc", ascending=False)
    session_metrics.to_csv(output / "prospective_session_metrics.csv", index=False)
    predictions.to_csv(output / "prospective_predictions.csv", index=False)
    print(metrics[["scenario", "model", "criterion", "roc_auc", "pr_auc", "f1", "fpr", "recall"]].to_string(index=False))
    print("\nSession:")
    print(session_metrics[["model", "aggregation", "roc_auc", "pr_auc", "f1", "fpr", "recall"]].head(12).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
