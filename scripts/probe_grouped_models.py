from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier


def group_balanced_weights(groups: np.ndarray, y: np.ndarray) -> np.ndarray:
    group_counts = pd.Series(groups).value_counts()
    weights = np.array([1.0 / group_counts[group] for group in groups], dtype=float)
    for label in np.unique(y):
        mask = y == label
        weights[mask] *= len(y) / (2.0 * weights[mask].sum())
    return weights / np.mean(weights)


def evaluate(model: object, x: np.ndarray, y: np.ndarray, groups: np.ndarray, weighted: bool) -> dict[str, float]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    weights = group_balanced_weights(groups, y)
    fold_auc = []
    for train_idx, valid_idx in splitter.split(x, y, groups):
        fit_kwargs = {"sample_weight": weights[train_idx]} if weighted else {}
        model.fit(x[train_idx], y[train_idx], **fit_kwargs)
        score = model.predict_proba(x[valid_idx])[:, 1]
        oof[valid_idx] = score
        fold_auc.append(roc_auc_score(y[valid_idx], score))
    return {
        "roc_auc": float(roc_auc_score(y, oof)),
        "pr_auc": float(average_precision_score(y, oof)),
        "mean_fold_auc": float(np.mean(fold_auc)),
        "min_fold_auc": float(np.min(fold_auc)),
    }


def main() -> int:
    features_dir = Path("artifacts/features")
    output = Path("artifacts/experiments/grouped_model_probe.csv")
    train = pd.read_csv(features_dir / "train_features.csv")
    schema = json.loads((features_dir / "feature_schema.json").read_text(encoding="utf-8"))
    x = train[schema].to_numpy(dtype=float)
    y = train["label"].to_numpy(dtype=int)
    groups = train["origin_group_id"].astype(str).to_numpy()

    candidates: list[tuple[str, object]] = []
    for leaf in [1, 3]:
        for max_features in ["sqrt", 0.8]:
            candidates.append((
                f"ExtraTrees_leaf{leaf}_features{max_features}",
                ExtraTreesClassifier(
                    n_estimators=300,
                    min_samples_leaf=leaf,
                    max_features=max_features,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ),
            ))
    for leaf in [1, 3]:
        for max_features in ["sqrt", 0.8]:
            candidates.append((
                f"RandomForest_leaf{leaf}_features{max_features}",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=leaf,
                    max_features=max_features,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=1,
                ),
            ))
    for depth in [2, 4]:
        for learning_rate, estimators in [(0.04, 350), (0.07, 220)]:
            candidates.append((
                f"XGBoost_depth{depth}_lr{learning_rate}",
                XGBClassifier(
                    n_estimators=estimators,
                    max_depth=depth,
                    learning_rate=learning_rate,
                    min_child_weight=3,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=3.0,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                    verbosity=0,
                ),
            ))

    rows = []
    for name, model in candidates:
        for weighted in [False, True]:
            row = evaluate(model, x, y, groups, weighted)
            row.update({"model": name, "group_balanced_weights": weighted})
            rows.append(row)
            print(name, weighted, f"{row['roc_auc']:.4f}")
            pd.DataFrame(rows).sort_values("roc_auc", ascending=False).to_csv(output, index=False)
    results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    results.to_csv(output, index=False)
    print(results.head(12).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
