"""Feature engineering, preprocessing pipeline, and model factory for Titanic dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_COLUMN = "Survived"

RAW_FEATURE_COLUMNS = [
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]

NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "HasCabin",
]

CATEGORICAL_FEATURES = [
    "Sex",
    "Embarked",
    "Title",
]

COMMON_TITLES = {"Mr", "Miss", "Mrs", "Master"}


def _extract_title(name_series: pd.Series) -> pd.Series:
    """Extract and normalize passenger titles from the Name column."""
    titles = (
        name_series.fillna("")
        .astype(str)
        .str.extract(r",\s*([^\.]+)\.", expand=False)
        .fillna("Unknown")
        .str.strip()
    )
    titles = titles.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    return titles.apply(lambda t: t if t in COMMON_TITLES else ("Unknown" if t == "Unknown" else "Rare"))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create engineered features for both training and inference.

    This function is safe to use inside a scikit-learn FunctionTransformer
    and handles missing optional columns (such as Name or Cabin).
    """
    data = df.copy()

    for col in ("Pclass", "Age", "SibSp", "Parch", "Fare"):
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        else:
            data[col] = float("nan")

    sibsp = data["SibSp"].fillna(0)
    parch = data["Parch"].fillna(0)
    data["FamilySize"] = sibsp + parch + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

    if "Cabin" in data.columns:
        data["HasCabin"] = data["Cabin"].notna() & (data["Cabin"].astype(str).str.strip() != "")
        data["HasCabin"] = data["HasCabin"].astype(int)
    else:
        data["HasCabin"] = 0

    if "Name" in data.columns:
        data["Title"] = _extract_title(data["Name"])
    else:
        data["Title"] = "Unknown"

    if "Sex" not in data.columns:
        data["Sex"] = "unknown"
    if "Embarked" not in data.columns:
        data["Embarked"] = "S"

    return data


def build_preprocessor() -> ColumnTransformer:
    """Build the column-wise preprocessing pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_classifier(model_name: str = "random_forest", random_state: int = 42):
    """Instantiate a classifier by name."""
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=random_state,
        ),
    }

    if model_name not in models:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(models.keys())}")
    return models[model_name]


def build_pipeline(model_name: str = "random_forest", random_state: int = 42) -> Pipeline:
    """Build the full end-to-end feature engineering, preprocessing, and model pipeline."""
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_features, validate=False)),
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_name=model_name, random_state=random_state)),
        ]
    )


def load_dataset(csv_path: str = "Titanic-Dataset.csv") -> tuple[pd.DataFrame, pd.Series]:
    """Load the Titanic CSV dataset and split into features (X) and target (y)."""
    df = pd.read_csv(csv_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in {csv_path}")

    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    y = df[TARGET_COLUMN].astype(int)
    feature_cols = [col for col in RAW_FEATURE_COLUMNS if col in df.columns]
    X = df[feature_cols].copy()
    return X, y
