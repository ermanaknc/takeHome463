"""Shared data loading and leakage-safe preprocessing for the Bank Marketing dataset.

Every notebook (Q1, Q2, Q4, Q5) imports from this file, so all questions use
the same data, the same split and the same preprocessing.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, KBinsDiscretizer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "raw" / "bank-full.csv"
SPLITS_PATH = PROJECT_DIR / "outputs" / "splits.json"

SEED = 42
TARGET = "y"

# 'duration' is removed: it is only known after the call (target leakage, see Q1(a)).
DROPPED = ["duration"]
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]
FLAGS = ["previously_contacted"]  # created by add_contact_flag()


def load_data():
    """Return the features X (DataFrame) and the target y (Series, 1 = yes, 0 = no)."""
    df = pd.read_csv(DATA_PATH, sep=";")
    X = df.drop(columns=[TARGET])
    y = (df[TARGET] == "yes").astype(int).rename(TARGET)
    return X, y


def load_splits():
    """Return the row indices of the fixed train / validation / test split from Q1(b)."""
    with open(SPLITS_PATH) as f:
        s = json.load(f)
    return np.array(s["train"]), np.array(s["validation"]), np.array(s["test"])


def add_contact_flag(X):
    """Handle the sentinel value pdays = -1 ('not previously contacted').

    1. Add a 0/1 column 'previously_contacted' (1 only if pdays is recorded and not -1;
       a missing pdays value, which does not occur in the data but is simulated in Q5(b),
       is not treated as evidence of a previous contact).
    2. Replace pdays = -1 with NaN, so that the imputer fills it with the
       training median of the real pdays values.
    This step does not learn anything from the data, so it cannot cause leakage.
    """
    X = X.copy()
    X["previously_contacted"] = (X["pdays"].notna() & (X["pdays"] != -1)).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != -1, np.nan)
    return X


def make_preprocessor(scale=True, include_duration=False):
    """Build the preprocessing pipeline.

    scale=True  -> for Logistic Regression and k-NN (distance / coefficient based models)
    scale=False -> for tree-based models (scaling does not change their splits)

    include_duration=True keeps the leaking 'duration' column. It is used ONLY in the
    INVALID procedure of the leakage demonstration in Q1(d), never for real models.

    All learned values (medians, means, standard deviations, category lists)
    are learned in fit(), which must be called on training data only.
    """
    numeric_cols = NUMERIC + (["duration"] if include_duration else [])
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        # Missing categorical values are coded as 'unknown', like in the original data.
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        # Categories not seen in training are encoded as all zeros instead of raising an error.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    columns = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", Pipeline(categorical_steps), CATEGORICAL),
            ("flag", "passthrough", FLAGS),
        ],
        remainder="drop",  # drops 'duration' (unless include_duration=True)
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("contact_flag", FunctionTransformer(add_contact_flag)),
        ("columns", columns),
    ])


def shift_codes(X):
    """Shift ordinal codes by +1, so that 0 is reserved for categories not seen in training."""
    return X + 1


def make_nb_preprocessor(n_bins=5):
    """Build the preprocessing pipeline for Categorical Naive Bayes.

    CategoricalNB needs every feature as a non-negative integer category:
    - numeric features: median imputation, then n_bins quantile bins (bin edges learned on training data);
      features with many identical values (e.g. pdays, previous) can end up with fewer bins
    - categorical features: missing values -> 'unknown', then integer codes;
      code 0 is used for categories not seen in training (handled by the smoothing of CategoricalNB)
    - previously_contacted: kept as 0/1
    """
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("bins", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")),
    ]
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ("shift", FunctionTransformer(shift_codes)),
    ]
    columns = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC),
            ("cat", Pipeline(categorical_steps), CATEGORICAL),
            ("flag", "passthrough", FLAGS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("contact_flag", FunctionTransformer(add_contact_flag)),
        ("columns", columns),
    ])


def feature_names(preprocessor):
    """Names of the output columns of a fitted preprocessor."""
    return list(preprocessor.named_steps["columns"].get_feature_names_out())
