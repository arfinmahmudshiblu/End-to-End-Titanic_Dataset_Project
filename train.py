"""Training script for the End-to-End Titanic Survival Prediction project."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from model import TARGET_COLUMN, build_pipeline, load_dataset

CANDIDATE_MODELS = [
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Titanic survival prediction model.")
    parser.add_argument(
        "--data",
        type=str,
        default="Titanic-Dataset.csv",
        help="Path to the Titanic CSV dataset.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="artifacts",
        help="Directory where the trained model and metadata will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to hold out for evaluation.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        choices=["auto", *CANDIDATE_MODELS],
        help="Model to train. 'auto' compares all candidates via cross-validation.",
    )
    return parser.parse_args()


def train(
    data_path: str = "Titanic-Dataset.csv",
    model_dir: str = "artifacts",
    test_size: float = 0.2,
    random_state: int = 42,
    selected_model: str = "auto",
) -> dict:
    """Train candidate models, select the best one, and save artifacts."""
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    models_to_evaluate = CANDIDATE_MODELS if selected_model == "auto" else [selected_model]

    cv_results: dict[str, dict[str, float]] = {}
    best_name = None
    best_roc_auc = -1.0

    print("\n--- Cross-Validation Results (5-Fold Stratified) ---")
    for name in models_to_evaluate:
        pipeline = build_pipeline(model_name=name, random_state=random_state)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=["accuracy", "f1", "roc_auc"],
            n_jobs=-1,
        )
        mean_acc = float(np.mean(scores["test_accuracy"]))
        mean_f1 = float(np.mean(scores["test_f1"]))
        mean_auc = float(np.mean(scores["test_roc_auc"]))
        cv_results[name] = {
            "cv_accuracy": round(mean_acc, 4),
            "cv_f1": round(mean_f1, 4),
            "cv_roc_auc": round(mean_auc, 4),
        }
        print(f"{name:22s} | Accuracy: {mean_acc:.4f} | F1: {mean_f1:.4f} | ROC-AUC: {mean_auc:.4f}")

        if mean_auc > best_roc_auc:
            best_roc_auc = mean_auc
            best_name = name

    assert best_name is not None
    print(f"\nSelected best model: {best_name} (CV ROC-AUC: {best_roc_auc:.4f})")

    best_pipeline = build_pipeline(model_name=best_name, random_state=random_state)
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }

    print(
        f"Hold-out Test Metrics  | Accuracy: {test_metrics['accuracy']:.4f} | "
        f"F1: {test_metrics['f1']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f}"
    )

    model_path = output_dir / "model.joblib"
    joblib.dump(best_pipeline, model_path)

    test_data_path = output_dir / "test_data.csv"
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    test_df.to_csv(test_data_path, index=False)

    metadata = {
        "model_name": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": data_path,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_size": test_size,
        "random_state": random_state,
        "feature_columns": list(X.columns),
        "cv_results": cv_results,
        "test_metrics": test_metrics,
    }

    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved model artifact to: {model_path}")
    print(f"Saved metadata to:       {metadata_path}")
    print(f"Saved test split to:     {test_data_path}")
    return metadata


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data,
        model_dir=args.model_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        selected_model=args.model,
    )
