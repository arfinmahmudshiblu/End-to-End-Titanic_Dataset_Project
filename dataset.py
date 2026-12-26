"""Dataset loading, validation, splitting, and configuration helpers for Titanic project."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

DEFAULT_CONFIG_PATH = "config.yaml"
DEFAULT_DATA_PATH = "Titanic-Dataset.csv"
DEFAULT_TARGET_COLUMN = "Survived"
REQUIRED_INPUT_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML config format in {path}; expected a mapping.")
    return config


def load_raw_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw Titanic CSV dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path)


def validate_dataset(
    df: pd.DataFrame,
    target_column: str = DEFAULT_TARGET_COLUMN,
    require_target: bool = True,
) -> None:
    """Validate that the dataset contains required columns and is non-empty."""
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_required = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required feature columns: {missing_required}")

    if require_target and target_column not in df.columns:
        raise ValueError(f"Missing target column: '{target_column}'")


def get_features_and_target(
    df: pd.DataFrame,
    target_column: str = DEFAULT_TARGET_COLUMN,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a validated DataFrame into feature matrix (X) and target vector (y)."""
    validate_dataset(df, target_column=target_column, require_target=True)

    clean_df = df.dropna(subset=[target_column]).copy()
    y = clean_df[target_column].astype(int)

    if feature_columns is None:
        selected_cols = [col for col in clean_df.columns if col not in {target_column, "PassengerId"}]
    else:
        selected_cols = [col for col in feature_columns if col in clean_df.columns]

    X = clean_df[selected_cols].copy()
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def load_and_split_from_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """Load config, read CSV, validate, and return stratified train/test splits."""
    config = load_config(config_path)
    data_cfg = config.get("data", {})

    csv_path = data_cfg.get("csv_path", DEFAULT_DATA_PATH)
    target_column = data_cfg.get("target_column", DEFAULT_TARGET_COLUMN)
    feature_columns = data_cfg.get("raw_feature_columns")
    test_size = float(data_cfg.get("test_size", 0.2))
    random_state = int(data_cfg.get("random_state", 42))

    df = load_raw_data(csv_path)
    X, y = get_features_and_target(df, target_column=target_column, feature_columns=feature_columns)
    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, config


def summarize_dataset(df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN) -> dict[str, Any]:
    """Return a concise summary of dataset shape, missing values, and target balance."""
    summary: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0},
    }
    if target_column in df.columns:
        counts = df[target_column].value_counts(dropna=False).to_dict()
        summary["target_distribution"] = {str(k): int(v) for k, v in counts.items()}
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect and validate the Titanic dataset.")
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    X_train, X_test, y_train, y_test, cfg = load_and_split_from_config(args.config)
    raw_df = load_raw_data(cfg.get("data", {}).get("csv_path", DEFAULT_DATA_PATH))
    target_col = cfg.get("data", {}).get("target_column", DEFAULT_TARGET_COLUMN)
    info = summarize_dataset(raw_df, target_column=target_col)

    print("\n--- Titanic Dataset Summary ---")
    print(f"Rows: {info['rows']} | Columns: {info['columns']}")
    print(f"Missing values: {info['missing_values']}")
    print(f"Target distribution: {info.get('target_distribution', {})}")
    print(f"Train split: {len(X_train)} rows | Test split: {len(X_test)} rows")
    print(f"Selected features ({len(X_train.columns)}): {list(X_train.columns)}")
