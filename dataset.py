"""Data loading and feature engineering for the Titanic project."""
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Title", "FamilySize", "IsAlone"]
NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_features(df):
    df = df.copy()
    df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False).fillna("Unknown")
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    rare = ["Dr", "Rev", "Col", "Major", "Capt", "Sir", "Lady", "Countess", "Don", "Jonkheer"]
    df["Title"] = df["Title"].replace(rare, "Rare")
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Fare"] = np.log1p(df["Fare"].clip(lower=0))
    return df


def load_data(config):
    df = add_features(pd.read_csv(config["data_path"]))
    return df[FEATURES], df[config["target"]]


def split_data(config):
    X, y = load_data(config)
    return train_test_split(X, y, test_size=config["test_size"], random_state=config["random_state"], stratify=y)
