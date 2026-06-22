from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


SESSION_AGGREGATORS = {
    "mean": lambda values: float(np.mean(values)),
    "median": lambda values: float(np.median(values)),
    "q75": lambda values: float(np.quantile(values, 0.75)),
    "q90": lambda values: float(np.quantile(values, 0.90)),
    "maximum": lambda values: float(np.max(values)),
}

BOOTSTRAP_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "fpr",
    "fnr",
    "roc_auc",
    "pr_auc",
]


def load_feature_schema(path: Path) -> list[str]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_catalog(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def build_models(seed: int) -> dict[str, object]:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            l2_regularization=0.05,
            random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.0,
            reg_lambda=2.0,
            gamma=0.0,
            min_child_weight=1.0,
            scale_pos_weight=1.0,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
    }


def predict_scores(model: object, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    decision = model.decision_function(x)
    return 1.0 / (1.0 + np.exp(-decision))


def metric_row(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "roc_auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": average_precision_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan,
        "brier_score": brier_score_loss(y_true, score),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def grouped_cv_predictions(
    model: object,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    n_splits: int = 5,
) -> tuple[np.ndarray, pd.DataFrame]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(x, y, groups), start=1):
        model.fit(x[train_idx], y[train_idx])
        score = predict_scores(model, x[valid_idx])
        oof[valid_idx] = score
        row = metric_row(y[valid_idx], score)
        row["fold"] = fold
        row["n_valid"] = len(valid_idx)
        row["groups_valid"] = len(set(groups[valid_idx]))
        rows.append(row)
    return oof, pd.DataFrame(rows)


def choose_thresholds(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    candidates = np.unique(np.quantile(score, np.linspace(0, 1, 501)))
    rows = []
    for threshold in candidates:
        m = metric_row(y, score, float(threshold))
        rows.append({"threshold": float(threshold), **m, "youden": m["recall"] + m["specificity"] - 1})
    df = pd.DataFrame(rows)
    best_f1 = df.sort_values(["f1", "recall"], ascending=False).head(1).assign(criterion="max_f1")
    best_youden = df.sort_values(["youden", "recall"], ascending=False).head(1).assign(criterion="max_youden")
    constrained = df[df["fpr"] <= 0.05]
    if len(constrained):
        best_fpr = constrained.sort_values(["recall", "f1"], ascending=False).head(1).assign(criterion="fpr_le_0_05")
    else:
        best_fpr = df.sort_values(["fpr", "recall"], ascending=[True, False]).head(1).assign(criterion="min_fpr_available")
    return pd.concat([best_f1, best_youden, best_fpr], ignore_index=True)


def run_ablation(
    features: pd.DataFrame,
    schema: list[str],
    catalog: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    group_map = catalog.groupby("group")["id"].apply(list).to_dict()
    scenarios = {
        "all_features": schema,
        "without_tremor_8_12hz": [
            col for col in schema
            if col not in {"v_power_8_12hz", "v_rel_power_8_12hz", "v_tremor_available"}
        ],
    }
    for group, cols in group_map.items():
        scenarios[f"only_{group}"] = [col for col in cols if col in schema]
    rows = []
    for scenario, cols in scenarios.items():
        if not cols:
            continue
        model = build_models(seed)["HistGradientBoosting"]
        x = features[cols].to_numpy(dtype=float)
        oof, _ = grouped_cv_predictions(model, x, y, groups, seed)
        row = metric_row(y, oof)
        row["scenario"] = scenario
        row["feature_count"] = len(cols)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False)


def modality_feature_sets(schema: list[str], catalog: pd.DataFrame) -> dict[str, list[str]]:
    groups = catalog.set_index("id")["group"].to_dict()
    structural_groups = {"input", "structural_context"}
    baseline_groups = {"kinematic", "geometry", "timing"}
    structural = [feature for feature in schema if groups.get(feature) in structural_groups]
    behavioral = [feature for feature in schema if groups.get(feature) not in structural_groups]
    baseline = [feature for feature in schema if groups.get(feature) in baseline_groups]
    return {
        "classical_baseline": baseline,
        "behavioral_only": behavioral,
        "structural_only": structural,
        "fused": schema,
    }


def compare_modalities(
    train: pd.DataFrame,
    schema: list[str],
    catalog: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    scores = {}
    for name, features in modality_feature_sets(schema, catalog).items():
        if name == "classical_baseline":
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
            )
        else:
            model = build_models(seed)["XGBoost"]
        oof, _ = grouped_cv_predictions(
            model,
            train[features].to_numpy(dtype=float),
            y,
            groups,
            seed,
        )
        scores[name] = oof
        row = metric_row(y, oof)
        row.update({"scenario": name, "feature_count": len(features)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False), scores


def paired_group_bootstrap_auc(
    y: np.ndarray,
    baseline_score: np.ndarray,
    proposed_score: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float | int | str]:
    point_difference = float(roc_auc_score(y, proposed_score) - roc_auc_score(y, baseline_score))
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    indices_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups}
    differences = []
    for _ in range(n_bootstrap):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_indices = np.concatenate([indices_by_group[group] for group in sampled_groups])
        sampled_y = y[sampled_indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        differences.append(
            roc_auc_score(sampled_y, proposed_score[sampled_indices])
            - roc_auc_score(sampled_y, baseline_score[sampled_indices])
        )
    values = np.asarray(differences, dtype=float)
    return {
        "comparison": "fused_xgboost_minus_classical_logistic",
        "auc_difference": point_difference,
        "ci_lower": float(np.quantile(values, 0.025)) if len(values) else np.nan,
        "ci_upper": float(np.quantile(values, 0.975)) if len(values) else np.nan,
        "two_sided_p_value": float(2 * min(np.mean(values <= 0), np.mean(values >= 0))) if len(values) else np.nan,
        "bootstrap_samples": int(len(values)),
        "resampling_unit": "origin_group",
    }


def export_model_parameters(models: dict[str, object], path: Path) -> None:
    rows = []
    serializable = {}
    for model_name, model in models.items():
        params = model.get_params(deep=True)
        clean = {
            key: value
            for key, value in params.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }
        serializable[model_name] = clean
        rows.extend(
            {"model": model_name, "parameter": key, "value": value}
            for key, value in sorted(clean.items())
        )
    path.with_suffix(".json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(path.with_suffix(".csv"), index=False)


def dataset_has_two_classes(path: Path) -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path, usecols=["label"])
    return df["label"].nunique() == 2


def evaluate_holdouts(
    model: object,
    schema: list[str],
    features_dir: Path,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    prediction_rows = []
    for split in ["validation", "test"]:
        path = features_dir / f"{split}_features.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        x_holdout = df[schema].to_numpy(dtype=float)
        y_holdout = df["label"].to_numpy(dtype=int)
        score = predict_scores(model, x_holdout)
        row = metric_row(y_holdout, score, threshold)
        row["split"] = split
        row["threshold"] = threshold
        row["n_windows"] = len(df)
        row["sessions"] = df["session"].nunique()
        row["origin_groups"] = df["origin_group_id"].nunique()
        metric_rows.append(row)

        predictions = pd.DataFrame({
            "split": split,
            "session": df["session"].astype(str),
            "origin_group_id": df["origin_group_id"].astype(str),
            "label": y_holdout,
            "score": score,
            "prediction": (score >= threshold).astype(int),
        })
        prediction_rows.append(predictions)
    return pd.DataFrame(metric_rows), pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()


def aggregate_session_predictions(predictions: pd.DataFrame, aggregation: str) -> pd.DataFrame:
    if aggregation not in SESSION_AGGREGATORS:
        raise ValueError(f"Unknown session aggregation: {aggregation}")
    if predictions.empty:
        return pd.DataFrame()
    inconsistent = predictions.groupby(["split", "session"])["label"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("A session contains more than one class label.")
    aggregate = SESSION_AGGREGATORS[aggregation]
    rows = []
    group_columns = ["split", "session", "origin_group_id", "model"]
    for keys, group in predictions.groupby(group_columns, sort=False, dropna=False):
        split, session, origin_group_id, model = keys
        rows.append({
            "split": split,
            "session": session,
            "origin_group_id": origin_group_id,
            "model": model,
            "label": int(group["label"].iloc[0]),
            "score": aggregate(group["score"].to_numpy(dtype=float)),
            "windows": int(len(group)),
            "aggregation": aggregation,
        })
    return pd.DataFrame(rows)


def select_session_strategy(
    holdout_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, str, float]:
    validation = holdout_predictions[holdout_predictions["split"] == "validation"].copy()
    if validation.empty or validation["label"].nunique() != 2:
        raise ValueError("Validation predictions with both classes are required for session strategy selection.")
    candidates = []
    for aggregation in SESSION_AGGREGATORS:
        session_df = aggregate_session_predictions(validation, aggregation)
        thresholds = choose_thresholds(
            session_df["label"].to_numpy(dtype=int),
            session_df["score"].to_numpy(dtype=float),
        )
        thresholds["aggregation"] = aggregation
        candidates.append(thresholds)
    candidate_df = pd.concat(candidates, ignore_index=True)
    best = (
        candidate_df[candidate_df["criterion"] == "max_f1"]
        .sort_values(["f1", "fpr", "recall"], ascending=[False, True, False])
        .iloc[0]
    )
    return candidate_df, str(best["aggregation"]), float(best["threshold"])


def evaluate_session_holdouts(
    holdout_predictions: pd.DataFrame,
    aggregation: str,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    session_predictions = aggregate_session_predictions(holdout_predictions, aggregation)
    session_predictions["prediction"] = (session_predictions["score"] >= threshold).astype(int)
    rows = []
    for split, group in session_predictions.groupby("split", sort=False):
        row = metric_row(
            group["label"].to_numpy(dtype=int),
            group["score"].to_numpy(dtype=float),
            threshold,
        )
        row.update({
            "split": split,
            "threshold": threshold,
            "aggregation": aggregation,
            "sessions": int(len(group)),
            "origin_groups": int(group["origin_group_id"].nunique()),
            "model": str(group["model"].iloc[0]),
        })
        rows.append(row)
    return pd.DataFrame(rows), session_predictions


def grouped_bootstrap_intervals(
    predictions: pd.DataFrame,
    threshold: float,
    level: str,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    estimates = metric_row(
        predictions["label"].to_numpy(dtype=int),
        predictions["score"].to_numpy(dtype=float),
        threshold,
    )
    sessions = predictions["session"].astype(str).unique()
    by_session = {
        session: predictions[predictions["session"].astype(str) == session]
        for session in sessions
    }
    samples = {metric: [] for metric in BOOTSTRAP_METRICS}
    for _ in range(n_bootstrap):
        sampled_sessions = rng.choice(sessions, size=len(sessions), replace=True)
        sampled = pd.concat(
            [by_session[session].assign(_bootstrap_session=index) for index, session in enumerate(sampled_sessions)],
            ignore_index=True,
        )
        if sampled["label"].nunique() < 2:
            continue
        metrics = metric_row(
            sampled["label"].to_numpy(dtype=int),
            sampled["score"].to_numpy(dtype=float),
            threshold,
        )
        for metric in BOOTSTRAP_METRICS:
            if np.isfinite(metrics[metric]):
                samples[metric].append(float(metrics[metric]))
    rows = []
    for metric in BOOTSTRAP_METRICS:
        values = np.asarray(samples[metric], dtype=float)
        rows.append({
            "split": str(predictions["split"].iloc[0]),
            "level": level,
            "metric": metric,
            "estimate": float(estimates[metric]),
            "ci_lower": float(np.quantile(values, 0.025)) if len(values) else np.nan,
            "ci_upper": float(np.quantile(values, 0.975)) if len(values) else np.nan,
            "bootstrap_samples": int(len(values)),
            "resampling_unit": "session",
            "threshold": threshold,
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", type=Path, default=Path("artifacts/features"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/experiments"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    schema = load_feature_schema(args.features_dir / "feature_schema.json")
    catalog = load_catalog(args.features_dir / "feature_catalog.csv")
    train = pd.read_csv(args.features_dir / "train_features.csv")

    x = train[schema].to_numpy(dtype=float)
    y = train["label"].to_numpy(dtype=int)
    groups = train["origin_group_id"].astype(str).to_numpy()

    if len(np.unique(y)) != 2:
        raise ValueError("Train features must contain both classes.")

    model_rows = []
    cv_rows = []
    thresholds = []
    oof_scores = {}
    for name, model in build_models(args.seed).items():
        oof, fold_df = grouped_cv_predictions(model, x, y, groups, args.seed)
        oof_scores[name] = oof
        row = metric_row(y, oof)
        row["model"] = name
        row["n_train_windows"] = len(train)
        row["origin_groups"] = len(set(groups))
        model_rows.append(row)
        fold_df["model"] = name
        cv_rows.append(fold_df)
        threshold_df = choose_thresholds(y, oof)
        threshold_df["model"] = name
        thresholds.append(threshold_df)

    model_comparison = pd.DataFrame(model_rows).sort_values("roc_auc", ascending=False)
    cv_results = pd.concat(cv_rows, ignore_index=True)
    threshold_results = pd.concat(thresholds, ignore_index=True)
    ablation = run_ablation(train, schema, catalog, y, groups, args.seed)
    modality_comparison, modality_scores = compare_modalities(train, schema, catalog, y, groups, args.seed)
    baseline_significance = paired_group_bootstrap_auc(
        y,
        modality_scores["classical_baseline"],
        modality_scores["fused"],
        groups,
        args.bootstrap_samples,
        args.seed + 100,
    )
    oof_predictions = pd.DataFrame({
        "session": train["session"].astype(str),
        "origin_group_id": train["origin_group_id"].astype(str),
        "label": y,
    })
    for name, score in oof_scores.items():
        oof_predictions[name] = score

    model_comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    cv_results.to_csv(args.output_dir / "cv_results.csv", index=False)
    threshold_results.to_csv(args.output_dir / "threshold_selection_cv.csv", index=False)
    ablation.to_csv(args.output_dir / "ablation_results.csv", index=False)
    modality_comparison.to_csv(args.output_dir / "modality_comparison.csv", index=False)
    pd.DataFrame([baseline_significance]).to_csv(args.output_dir / "baseline_significance.csv", index=False)
    oof_predictions.to_csv(args.output_dir / "oof_predictions.csv", index=False)

    best_model_name = str(model_comparison.iloc[0]["model"])
    best_threshold = float(
        threshold_results[
            (threshold_results["model"] == best_model_name) & (threshold_results["criterion"] == "max_f1")
        ].iloc[0]["threshold"]
    )
    low_fpr_row = threshold_results[
        (threshold_results["model"] == best_model_name)
        & (threshold_results["criterion"].isin(["fpr_le_0_05", "min_fpr_available"]))
    ].iloc[0]
    low_fpr_threshold = float(low_fpr_row["threshold"])
    final_model = build_models(args.seed)[best_model_name]
    final_model.fit(x, y)
    export_model_parameters(build_models(args.seed), args.output_dir / "model_parameters")
    joblib.dump({"model": final_model, "features": schema, "model_name": best_model_name}, args.output_dir / "antibot_experimental.pkl")
    if hasattr(final_model, "feature_importances_"):
        feature_importance = pd.DataFrame({
            "feature": schema,
            "importance": final_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        feature_importance.to_csv(args.output_dir / "feature_importance.csv", index=False)

    holdout_metrics, holdout_predictions = evaluate_holdouts(final_model, schema, args.features_dir, best_threshold)
    holdout_metrics["model"] = best_model_name
    holdout_predictions["model"] = best_model_name
    holdout_metrics.to_csv(args.output_dir / "holdout_metrics.csv", index=False)
    holdout_predictions.to_csv(args.output_dir / "holdout_predictions.csv", index=False)

    low_fpr_metrics, low_fpr_predictions = evaluate_holdouts(
        final_model,
        schema,
        args.features_dir,
        low_fpr_threshold,
    )
    low_fpr_metrics["model"] = best_model_name
    low_fpr_metrics["criterion"] = "threshold_selected_on_train_cv_fpr_le_0_05"
    low_fpr_predictions["model"] = best_model_name
    low_fpr_metrics.to_csv(args.output_dir / "holdout_low_fpr_metrics.csv", index=False)
    low_fpr_predictions.to_csv(args.output_dir / "holdout_low_fpr_predictions.csv", index=False)

    session_candidates, session_aggregation, session_threshold = select_session_strategy(holdout_predictions)
    session_metrics, session_predictions = evaluate_session_holdouts(
        holdout_predictions,
        session_aggregation,
        session_threshold,
    )
    session_candidates.to_csv(args.output_dir / "session_aggregation_validation.csv", index=False)
    session_metrics.to_csv(args.output_dir / "session_metrics.csv", index=False)
    session_predictions.to_csv(args.output_dir / "session_predictions.csv", index=False)

    bootstrap_frames = []
    for split in ["validation", "test"]:
        window_split = holdout_predictions[holdout_predictions["split"] == split]
        session_split = session_predictions[session_predictions["split"] == split]
        bootstrap_frames.append(grouped_bootstrap_intervals(
            window_split,
            best_threshold,
            "window",
            args.bootstrap_samples,
            args.seed + (0 if split == "validation" else 1),
        ))
        bootstrap_frames.append(grouped_bootstrap_intervals(
            session_split,
            session_threshold,
            "session",
            args.bootstrap_samples,
            args.seed + (10 if split == "validation" else 11),
        ))
    bootstrap_ci = pd.concat(bootstrap_frames, ignore_index=True)
    bootstrap_ci.to_csv(args.output_dir / "bootstrap_confidence_intervals.csv", index=False)

    blockers = []
    if not dataset_has_two_classes(args.features_dir / "validation_features.csv"):
        blockers.append("validation_features.csv does not contain both classes; threshold/model choices are CV-only.")
    if not dataset_has_two_classes(args.features_dir / "test_features.csv"):
        blockers.append("test_features.csv does not contain both classes; final test metrics are blocked.")

    summary = {
        "best_model_cv": best_model_name,
        "best_model_cv_roc_auc": float(model_comparison.iloc[0]["roc_auc"]),
        "best_threshold_cv_max_f1": best_threshold,
        "operational_threshold_cv_fpr_le_0_05": low_fpr_threshold,
        "operational_threshold_cv_fpr": float(low_fpr_row["fpr"]),
        "operational_threshold_cv_recall": float(low_fpr_row["recall"]),
        "train_windows": int(len(train)),
        "origin_groups": int(len(set(groups))),
        "session_aggregation_selected_on_validation": session_aggregation,
        "session_threshold_selected_on_validation": session_threshold,
        "bootstrap_samples": args.bootstrap_samples,
        "baseline_auc_difference": float(baseline_significance["auc_difference"]),
        "baseline_auc_difference_ci": [
            float(baseline_significance["ci_lower"]),
            float(baseline_significance["ci_upper"]),
        ],
        "blockers": blockers,
    }
    (args.output_dir / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
