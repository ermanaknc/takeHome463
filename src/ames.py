"""Data loading and fixed split for the Ames Housing regression task (Question 3)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
AMES_DIR = PROJECT_DIR / "data" / "raw" / "ames"
AMES_PATH = AMES_DIR / "AmesHousing.txt"
AMES_SPLITS_PATH = PROJECT_DIR / "outputs" / "splits_ames.json"

SEED = 42
TARGET = "SalePrice"
IDENTIFIERS = ["Order", "PID"]
# Recommended by the data documentation: removes 5 unusual sales (3 partial sales, 2 very large houses).
MAX_LIVING_AREA = 4000


def read_ames_raw():
    """Read the raw file.

    In this file the text 'NA' means 'feature not present' (e.g. Alley = NA: no alley access) and
    'None' is a valid category (e.g. Mas Vnr Type = None). By default pandas would turn both into
    missing values, so only empty cells are treated as missing here.
    """
    return pd.read_csv(AMES_PATH, sep="\t", keep_default_na=False, na_values=[""])


def load_ames():
    """Return the features X and the target y (sale price in US dollars) after the documented cleaning."""
    df = read_ames_raw()
    df = df[df["Gr Liv Area"] <= MAX_LIVING_AREA].reset_index(drop=True)
    X = df.drop(columns=IDENTIFIERS + [TARGET])
    X["MS SubClass"] = X["MS SubClass"].astype(str)  # dwelling-type code, not a quantity
    y = df[TARGET].astype(float)
    return X, y


def ames_feature_types(X):
    """Numeric and categorical feature names. 'MS SubClass' is a numeric code for a dwelling type, so it is categorical."""
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or c == "MS SubClass"]
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical


def make_ames_preprocessor(X, scale=True):
    """Leakage-safe preprocessing for the Ames features (fitted on training data only).

    - numeric features: median imputation plus a 0/1 indicator for every column that had missing values
      in the training data (e.g. Garage Yr Blt is empty when there is no garage), then standardisation
      (scale=True, for linear models) or no scaling (scale=False, for tree models)
    - categorical features: empty cells -> 'Missing', then one-hot encoding; categories not seen in training
      are encoded as all zeros
    """
    numeric, categorical = ames_feature_types(X)
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline(categorical_steps), categorical),
    ])


def load_ames_splits():
    """Row indices of the fixed train / validation / test split (created in notebook 08)."""
    with open(AMES_SPLITS_PATH) as f:
        s = json.load(f)
    return np.array(s["train"]), np.array(s["validation"]), np.array(s["test"])
