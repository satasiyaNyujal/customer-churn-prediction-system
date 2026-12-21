"""Train, benchmark, and persist customer churn prediction models."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure project root is importable when run as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_DISPLAY_NAMES,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RAW_FEATURE_COLUMNS,
    load_clean_data,
    prepare_model_input,
)


def _prettify_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names into readable business labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        prefix = f"{col}_"
        if clean.startswith(prefix):
            val = clean[len(prefix) :]
            label = FEATURE_DISPLAY_NAMES.get(col, col)
            return f"{label}: {val}"
    return FEATURE_DISPLAY_NAMES.get(clean, clean)


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ]
        ),
        "Logistic Regression (Balanced)": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor()),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.85,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points).astype(int)
    idx = np.unique(idx)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def _extract_feature_importance(pipeline: Pipeline) -> dict[str, Any]:
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    raw_names = list(pre.get_feature_names_out())
    pretty_names = [_prettify_feature_name(n) for n in raw_names]

    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        items = [
            {
                "raw_feature": r,
                "feature": p,
                "value": round(float(c), 4),
                "abs_value": round(float(abs(c)), 4),
                "direction": "Increases Churn" if c >= 0 else "Reduces Churn",
            }
            for r, p, c in zip(raw_names, pretty_names, coefs)
        ]
        items.sort(key=lambda d: d["abs_value"], reverse=True)
        return {"type": "signed_coef", "items": items}

    if hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
        items = [
            {
                "raw_feature": r,
                "feature": p,
                "value": round(float(v), 4),
                "abs_value": round(float(v), 4),
                "direction": "Importance",
            }
            for r, p, v in zip(raw_names, pretty_names, imps)
        ]
        items.sort(key=lambda d: d["abs_value"], reverse=True)
        return {"type": "importance", "items": items}

    return {"type": "none", "items": []}


def _compute_baseline_profile(X_raw_train: pd.DataFrame) -> dict[str, Any]:
    """Compute training median/mode profile for perturbation-based local explanations."""
    baseline: dict[str, Any] = {}
    for col in RAW_FEATURE_COLUMNS:
        if col in ("tenure", "MonthlyCharges", "TotalCharges"):
            baseline[col] = round(float(X_raw_train[col].median()), 2)
        elif col == "SeniorCitizen":
            baseline[col] = int(X_raw_train[col].mode().iloc[0])
        else:
            baseline[col] = str(X_raw_train[col].mode().iloc[0])
    return baseline


def train_and_save(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Train all candidate models, evaluate them, and save the best pipeline + metrics."""
    df, imputed_count = load_clean_data(data_path)
    X = prepare_model_input(df)
    y = df["ChurnBinary"].to_numpy()

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index.to_numpy(), test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = _build_models()

    model_results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.50).astype(int)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
        fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
        rec_ds, prec_ds = _downsample_curve(rec_curve[::-1], prec_curve[::-1])

        cm = confusion_matrix(y_test, y_pred).tolist()

        model_results[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_proba)), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "confusion_matrix": cm,
            "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds},
            "pr_curve": {"recall": rec_ds, "precision": prec_ds},
            "is_linear": bool(hasattr(pipe.named_steps["classifier"], "coef_")),
        }

    # Select best model by holdout ROC-AUC (tie-break by CV ROC-AUC)
    best_model_name = max(
        model_results.keys(),
        key=lambda n: (model_results[n]["roc_auc"], model_results[n]["cv_roc_auc_mean"]),
    )
    best_pipe = fitted_pipelines[best_model_name]
    best_proba = best_pipe.predict_proba(X_test)[:, 1]

    # Threshold optimization sweep on holdout set
    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    threshold_rows = []
    for th in thresholds:
        preds = (best_proba >= th).astype(int)
        threshold_rows.append(
            {
                "threshold": float(th),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "flagged_rate": round(float(preds.mean()), 4),
            }
        )
    optimal_f1_row = max(threshold_rows, key=lambda r: r["f1"])

    feature_importance = _extract_feature_importance(best_pipe)
    baseline_profile = _compute_baseline_profile(df.loc[idx_train, RAW_FEATURE_COLUMNS])

    # Identify representative example customer IDs (high, medium, low risk) from test set
    test_scored = pd.DataFrame({"idx": idx_test, "prob": best_proba, "actual": y_test})
    high_row = test_scored.sort_values("prob", ascending=False).iloc[5]
    med_row = test_scored.iloc[(test_scored["prob"] - 0.50).abs().argsort().iloc[0]]
    low_row = test_scored.sort_values("prob", ascending=True).iloc[10]

    example_customers = {
        "High Risk": {
            "customerID": str(df.loc[int(high_row["idx"]), "customerID"]),
            "expected_prob": round(float(high_row["prob"]), 4),
            "actual_churn": str(df.loc[int(high_row["idx"]), "Churn"]),
            "features": {c: (float(df.loc[int(high_row["idx"]), c]) if c in ("tenure", "MonthlyCharges", "TotalCharges") else (int(df.loc[int(high_row["idx"]), c]) if c == "SeniorCitizen" else str(df.loc[int(high_row["idx"]), c]))) for c in RAW_FEATURE_COLUMNS},
        },
        "Medium Risk": {
            "customerID": str(df.loc[int(med_row["idx"]), "customerID"]),
            "expected_prob": round(float(med_row["prob"]), 4),
            "actual_churn": str(df.loc[int(med_row["idx"]), "Churn"]),
            "features": {c: (float(df.loc[int(med_row["idx"]), c]) if c in ("tenure", "MonthlyCharges", "TotalCharges") else (int(df.loc[int(med_row["idx"]), c]) if c == "SeniorCitizen" else str(df.loc[int(med_row["idx"]), c]))) for c in RAW_FEATURE_COLUMNS},
        },
        "Low Risk": {
            "customerID": str(df.loc[int(low_row["idx"]), "customerID"]),
            "expected_prob": round(float(low_row["prob"]), 4),
            "actual_churn": str(df.loc[int(low_row["idx"]), "Churn"]),
            "features": {c: (float(df.loc[int(low_row["idx"]), c]) if c in ("tenure", "MonthlyCharges", "TotalCharges") else (int(df.loc[int(low_row["idx"]), c]) if c == "SeniorCitizen" else str(df.loc[int(low_row["idx"]), c]))) for c in RAW_FEATURE_COLUMNS},
        },
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH)

    payload: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "churn_count": int(y.sum()),
        "retained_count": int((1 - y).sum()),
        "imputed_total_charges": imputed_count,
        "best_model": best_model_name,
        "optimal_f1_threshold": optimal_f1_row["threshold"],
        "optimal_f1_score": optimal_f1_row["f1"],
        "models": model_results,
        "threshold_sweep": threshold_rows,
        "feature_importance": feature_importance,
        "baseline_profile": baseline_profile,
        "example_customers": example_customers,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    summary = train_and_save()
    print(f"Training complete! Best model: {summary['best_model']}")
    for name, res in summary["models"].items():
        print(
            f"  {name:32s} | ROC-AUC: {res['roc_auc']:.4f} (CV {res['cv_roc_auc_mean']:.4f}±{res['cv_roc_auc_std']:.4f}) "
            f"| F1: {res['f1']:.4f} | Acc: {res['accuracy']:.4f} | Recall: {res['recall']:.4f}"
        )
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")
