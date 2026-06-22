from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier


def weights_for(groups: np.ndarray, y: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    weights = np.ones(len(y), dtype=float)
    if "group" in mode:
        counts = pd.Series(groups).value_counts()
        weights *= np.array([1.0 / counts[group] for group in groups])
    if "class" in mode:
        for label in np.unique(y):
            mask = y == label
            weights[mask] *= len(y) / (2.0 * weights[mask].sum())
    return weights / np.mean(weights)


def evaluate(model, x, y, groups, weight_mode):
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    weights = weights_for(groups, y, weight_mode)
    oof = np.zeros(len(y), dtype=float)
    fold_auc = []
    for train_idx, valid_idx in splitter.split(x, y, groups):
        kwargs = {"sample_weight": weights[train_idx]} if weights is not None else {}
        model.fit(x[train_idx], y[train_idx], **kwargs)
        score = model.predict_proba(x[valid_idx])[:, 1]
        oof[valid_idx] = score
        fold_auc.append(roc_auc_score(y[valid_idx], score))
    return {
        "roc_auc": roc_auc_score(y, oof),
        "pr_auc": average_precision_score(y, oof),
        "mean_fold_auc": np.mean(fold_auc),
        "min_fold_auc": np.min(fold_auc),
    }


def main() -> int:
    root = Path("artifacts/features_expanded")
    train = pd.read_csv(root / "train_features.csv")
    schema = json.loads((root / "feature_schema.json").read_text(encoding="utf-8"))
    catalog = pd.read_csv(root / "feature_catalog.csv").set_index("id")
    group_by_feature = catalog["group"].to_dict()
    feature_sets = {
        "all": schema,
        "behavioral": [f for f in schema if group_by_feature.get(f) not in {"input", "structural_context"}],
        "no_spectral": [f for f in schema if group_by_feature.get(f) != "spectral"],
    }
    y = train["label"].to_numpy(dtype=int)
    groups = train["origin_group_id"].astype(str).to_numpy()
    models = {
        "HistGB_31_20": HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=0.1, random_state=42,
        ),
        "HistGB_15_30": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.035, max_leaf_nodes=15, min_samples_leaf=30,
            l2_regularization=0.3, random_state=42,
        ),
        "HistGB_63_15": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=15,
            l2_regularization=0.2, random_state=42,
        ),
        "RF_800": RandomForestClassifier(
            n_estimators=800, min_samples_leaf=3, max_features=0.6,
            class_weight="balanced_subsample", random_state=42, n_jobs=1,
        ),
        "XGB_regularized": XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.3, reg_lambda=5.0,
            eval_metric="logloss", random_state=42, n_jobs=1, verbosity=0,
        ),
    }
    rows = []
    output = Path("artifacts/experiments_expanded/model_probe.csv")
    for feature_name, features in feature_sets.items():
        x = train[features].to_numpy(dtype=float)
        for model_name, model in models.items():
            for weight_mode in ["none", "group_class"]:
                result = evaluate(model, x, y, groups, weight_mode)
                result.update({
                    "model": model_name,
                    "features": feature_name,
                    "feature_count": len(features),
                    "weight_mode": weight_mode,
                })
                rows.append(result)
                pd.DataFrame(rows).sort_values("roc_auc", ascending=False).to_csv(output, index=False)
                print(model_name, feature_name, weight_mode, f"{result['roc_auc']:.4f}", flush=True)
    print(pd.DataFrame(rows).sort_values("roc_auc", ascending=False).head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
