from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from train_models import choose_thresholds, metric_row, predict_scores


def family(session: str) -> str:
    if "bot-pattern-" not in session:
        return "human"
    return session.split("bot-pattern-", 1)[1].split("__", 1)[0]


def assign_splits(features: pd.DataFrame) -> pd.DataFrame:
    session_table = features[["session", "label"]].drop_duplicates().copy()
    assignments = {}
    humans = sorted(session_table.loc[session_table["label"] == 0, "session"].astype(str))
    for index, session in enumerate(humans):
        assignments[session] = "train" if index < 10 else ("validation" if index < 13 else "test")
    bots = session_table.loc[session_table["label"] == 1, "session"].astype(str)
    for bot_family in sorted({family(session) for session in bots}):
        sessions = sorted(session for session in bots if family(session) == bot_family)
        for index, session in enumerate(sessions):
            assignments[session] = "train" if index < 2 else ("validation" if index == 2 else "test")
    out = features.copy()
    out["controlled_split"] = out["session"].astype(str).map(assignments)
    return out


def balanced_session_weights(frame: pd.DataFrame) -> np.ndarray:
    session_counts = frame["session"].astype(str).value_counts()
    weights = (
        frame["session"]
        .astype(str)
        .map(lambda value: 1.0 / session_counts[value])
        .to_numpy(dtype=float)
        .copy()
    )
    y = frame["label"].to_numpy(dtype=int)
    for label in [0, 1]:
        mask = y == label
        weights[mask] *= len(y) / (2.0 * weights[mask].sum())
    return weights / weights.mean()


def models() -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=600, min_samples_leaf=2, max_features=0.7,
            class_weight="balanced_subsample", random_state=42, n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.035, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=0.3, random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=450, max_depth=3, learning_rate=0.035,
            min_child_weight=3, subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.2, reg_lambda=4.0, eval_metric="logloss",
            random_state=42, n_jobs=1, verbosity=0,
        ),
    }


def session_scores(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    values = frame[["session", "label"]].copy()
    values["score"] = scores
    return (
        values.groupby("session", as_index=False)
        .agg(label=("label", "first"), score=("score", "median"), windows=("score", "size"))
    )


def main() -> int:
    features_dir = Path("artifacts/features_prospective")
    output = Path("artifacts/experiments_controlled")
    output.mkdir(parents=True, exist_ok=True)
    schema = json.loads((features_dir / "feature_schema.json").read_text(encoding="utf-8"))
    catalog = pd.read_csv(features_dir / "feature_catalog.csv")
    group_map = catalog.set_index("id")["group"].to_dict()
    feature_sets = {
        "behavioral_only": [feature for feature in schema if group_map.get(feature) not in {"input", "structural_context"}],
        "fused": schema,
    }
    data = assign_splits(pd.read_csv(features_dir / "test_features.csv"))
    data.to_csv(output / "controlled_feature_splits.csv", index=False)
    split_summary = (
        data[["controlled_split", "session", "label"]]
        .drop_duplicates()
        .groupby(["controlled_split", "label"])
        .size()
        .rename("sessions")
        .reset_index()
    )
    split_summary.to_csv(output / "controlled_split_summary.csv", index=False)

    rows = []
    predictions = []
    best = None
    for scenario, features in feature_sets.items():
        train = data[data["controlled_split"] == "train"].copy()
        validation = data[data["controlled_split"] == "validation"].copy()
        test = data[data["controlled_split"] == "test"].copy()
        x_train = train[features].to_numpy(dtype=float)
        y_train = train["label"].to_numpy(dtype=int)
        train_groups = train["session"].astype(str).to_numpy()
        weights = balanced_session_weights(train)
        for model_name, model in models().items():
            splitter = StratifiedGroupKFold(4, shuffle=True, random_state=42)
            oof = np.zeros(len(train), dtype=float)
            for train_idx, valid_idx in splitter.split(x_train, y_train, train_groups):
                fold_model = models()[model_name]
                fold_model.fit(x_train[train_idx], y_train[train_idx], sample_weight=weights[train_idx])
                oof[valid_idx] = predict_scores(fold_model, x_train[valid_idx])
            cv_auc = roc_auc_score(y_train, oof)
            model.fit(x_train, y_train, sample_weight=weights)
            validation_scores = predict_scores(model, validation[features].to_numpy(dtype=float))
            validation_sessions = session_scores(validation, validation_scores)
            validation_thresholds = choose_thresholds(
                validation_sessions["label"].to_numpy(dtype=int),
                validation_sessions["score"].to_numpy(dtype=float),
            )
            selected = validation_thresholds[validation_thresholds["criterion"] == "fpr_le_0_05"]
            if selected.empty:
                selected = validation_thresholds[validation_thresholds["criterion"] == "min_fpr_available"]
            threshold = float(selected.iloc[0]["threshold"])
            test_scores = predict_scores(model, test[features].to_numpy(dtype=float))
            test_sessions = session_scores(test, test_scores)
            window_metrics = metric_row(test["label"].to_numpy(dtype=int), test_scores, threshold)
            session_metrics = metric_row(
                test_sessions["label"].to_numpy(dtype=int),
                test_sessions["score"].to_numpy(dtype=float),
                threshold,
            )
            row = {
                "scenario": scenario,
                "model": model_name,
                "cv_roc_auc": cv_auc,
                "threshold_selected_on_validation": threshold,
                **{f"window_{key}": value for key, value in window_metrics.items()},
                **{f"session_{key}": value for key, value in session_metrics.items()},
            }
            rows.append(row)
            predictions.append(
                test_sessions.assign(scenario=scenario, model=model_name, prediction=lambda value: (value["score"] >= threshold).astype(int))
            )
            rank = (session_metrics["roc_auc"], -session_metrics["fpr"], session_metrics["f1"])
            if best is None or rank > best[0]:
                best = (rank, model, features, scenario, model_name, threshold)

    results = pd.DataFrame(rows).sort_values(
        ["session_roc_auc", "session_fpr", "session_f1"],
        ascending=[False, True, False],
    )
    results.to_csv(output / "controlled_results.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "controlled_session_predictions.csv", index=False)
    _, best_model, best_features, scenario, model_name, threshold = best
    joblib.dump(
        {"model": best_model, "features": best_features, "scenario": scenario, "model_name": model_name, "threshold": threshold},
        output / "controlled_antibot.pkl",
    )
    print(split_summary.to_string(index=False))
    print(results[[
        "scenario", "model", "cv_roc_auc", "session_roc_auc", "session_pr_auc",
        "session_f1", "session_fpr", "session_recall", "window_roc_auc",
    ]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
