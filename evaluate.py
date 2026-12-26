"""Evaluation script for the trained Titanic Survival Prediction model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from model import TARGET_COLUMN, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Titanic survival model.")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="artifacts",
        help="Directory containing model.joblib and test_data.csv.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="Titanic-Dataset.csv",
        help="Fallback CSV dataset path if test_data.csv does not exist.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving confusion matrix and ROC curve plots.",
    )
    return parser.parse_args()


def _load_test_split(model_dir: Path, fallback_data_path: str) -> tuple[pd.DataFrame, pd.Series]:
    test_data_path = model_dir / "test_data.csv"
    if test_data_path.exists():
        df = pd.read_csv(test_data_path)
        y_test = df[TARGET_COLUMN].astype(int)
        X_test = df.drop(columns=[TARGET_COLUMN])
        return X_test, y_test

    metadata_path = model_dir / "metadata.json"
    test_size = 0.2
    random_state = 42
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        test_size = metadata.get("test_size", test_size)
        random_state = metadata.get("random_state", random_state)

    X, y = load_dataset(fallback_data_path)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_test, y_test


def _save_confusion_matrix(cm, output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Did Not Survive", "Survived"],
        yticklabels=["Did Not Survive", "Survived"],
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Titanic Survival - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _save_roc_curve(y_true, y_proba, auc_score: float, output_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random baseline")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Titanic Survival - ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate(model_dir: str = "artifacts", data_path: str = "Titanic-Dataset.csv", save_plots: bool = True) -> dict:
    """Evaluate the saved model and store evaluation metrics and plots."""
    artifacts_dir = Path(model_dir)
    model_path = artifacts_dir / "model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run 'python train.py' first.")

    pipeline = joblib.load(model_path)
    X_test, y_test = _load_test_split(artifacts_dir, data_path)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": cm.tolist(),
        "test_samples": int(len(y_test)),
    }

    print("\n--- Model Evaluation Metrics ---")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"{key.capitalize():12s}: {metrics[key]:.4f}")

    print("\n--- Confusion Matrix ---")
    print(cm)

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    metrics_path = artifacts_dir / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to: {metrics_path}")

    if save_plots:
        cm_path = artifacts_dir / "confusion_matrix.png"
        roc_path = artifacts_dir / "roc_curve.png"
        _save_confusion_matrix(cm, cm_path)
        _save_roc_curve(y_test, y_proba, metrics["roc_auc"], roc_path)
        print(f"Saved confusion matrix plot: {cm_path}")
        print(f"Saved ROC curve plot:        {roc_path}")

    return metrics


if __name__ == "__main__":
    args = parse_args()
    evaluate(model_dir=args.model_dir, data_path=args.data, save_plots=not args.no_plots)
