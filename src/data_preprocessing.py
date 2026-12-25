
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data"

TRAIN_FILE = RAW_DIR / "UNSW_NB15_testing-set.csv"
TEST_FILE = RAW_DIR / "UNSW_NB15_training-set.csv"

BINARY_TARGET = "label"
MULTICLASS_TARGET = "attack_cat"

EXCLUDED_FEATURES = ["id", "label", "attack_cat"]


# ============================================================
# DATA LOADING
# ============================================================

def load_datasets():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")

    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)

    return train_df, test_df


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_datasets(train_df, test_df):

    print("\n" + "=" * 65)
    print("                 DATASET VALIDATION")
    print("=" * 65)

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Training and testing columns do not match.")

    required_columns = {
        "id", "label", "attack_cat"
    }

    if not required_columns.issubset(train_df.columns):
        raise ValueError("Required target or ID columns are missing.")

    if not set(train_df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected binary target values in training data.")

    if not set(test_df["label"].unique()).issubset({0, 1}):
        raise ValueError("Unexpected binary target values in testing data.")

    # Verify consistency between binary and multiclass labels.
    train_normal = train_df["attack_cat"].astype(str).str.strip().eq("Normal")
    test_normal = test_df["attack_cat"].astype(str).str.strip().eq("Normal")

    train_mismatch = (train_df["label"].eq(0) != train_normal).sum()
    test_mismatch = (test_df["label"].eq(0) != test_normal).sum()

    print("\nBinary / multiclass label consistency:")
    print("Training mismatches:", train_mismatch)
    print("Testing mismatches:", test_mismatch)

    if train_mismatch > 0 or test_mismatch > 0:
        raise ValueError("Inconsistent attack labels detected.")

    # Check infinite numeric values.
    train_numeric = train_df.select_dtypes(include=np.number)
    test_numeric = test_df.select_dtypes(include=np.number)

    train_inf = np.isinf(train_numeric).sum().sum()
    test_inf = np.isinf(test_numeric).sum().sum()

    print("\nInfinite values:")
    print("Training:", train_inf)
    print("Testing:", test_inf)

    print("\nDuplicate rows:")
    print("Training:", train_df.duplicated().sum())
    print("Testing:", test_df.duplicated().sum())

    print("\nDataset shapes:")
    print("Training:", train_df.shape)
    print("Testing:", test_df.shape)

    print("\nValidation completed.")


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(train_df, test_df, target):

    if target not in [BINARY_TARGET, MULTICLASS_TARGET]:
        raise ValueError(f"Unsupported target: {target}")

    # Exclude identifiers and both target columns.
    feature_columns = [
        col for col in train_df.columns
        if col not in EXCLUDED_FEATURES
    ]

    X_train = train_df[feature_columns].copy()
    X_test = test_df[feature_columns].copy()

    y_train = train_df[target].copy()
    y_test = test_df[target].copy()

    if target == MULTICLASS_TARGET:
        y_train = y_train.astype(str).str.strip()
        y_test = y_test.astype(str).str.strip()

    # Replace infinite values with missing values.
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    return X_train, X_test, y_train, y_test


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(X_train):

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    print("\nFeature configuration:")
    print("Numeric features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))
    print("Total input features:", len(numeric_features) + len(categorical_features))

    print("\nCategorical columns:", categorical_features)

    return preprocessor


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("               NETGUARD AI")
    print("          PREPROCESSING PIPELINE")
    print("=" * 65)

    train_df, test_df = load_datasets()

    validate_datasets(train_df, test_df)

    print("\nPreparing binary classification data...")

    X_train_bin, X_test_bin, y_train_bin, y_test_bin = (
        prepare_features(train_df, test_df, BINARY_TARGET)
    )

    print("Binary training shape:", X_train_bin.shape)
    print("Binary testing shape:", X_test_bin.shape)

    print("\nPreparing multiclass classification data...")

    X_train_multi, X_test_multi, y_train_multi, y_test_multi = (
        prepare_features(train_df, test_df, MULTICLASS_TARGET)
    )

    print("Multiclass training shape:", X_train_multi.shape)
    print("Multiclass testing shape:", X_test_multi.shape)

    print("\nMulticlass training distribution:")
    print(y_train_multi.value_counts())

    print("\nMulticlass testing distribution:")
    print(y_test_multi.value_counts())

    print("\nBuilding preprocessing configuration...")

    preprocessor = build_preprocessor(X_train_bin)

    print("\n" + "=" * 65)
    print("       PREPROCESSING CONFIGURATION READY")
    print("=" * 65)

    print("Original datasets preserved.")
    print("No test data used for fitting.")
    print("Target columns excluded from input features.")
    print("Preprocessor ready for model training.")


if __name__ == "__main__":
    main()
