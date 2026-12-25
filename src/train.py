
from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    average_precision_score
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT_DIR / "data" / "UNSW_NB15_testing-set.csv"
MODEL_DIR = ROOT_DIR / "models"

RANDOM_STATE = 42
TARGET = "label"

EXCLUDED_COLUMNS = ["id", "label", "attack_cat"]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading training dataset...")

    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=EXCLUDED_COLUMNS)
    y = df[TARGET]

    if set(y.unique()) != {0, 1}:
        raise ValueError("Unexpected binary target classes.")

    print("Dataset shape:", df.shape)
    print("Feature count:", X.shape[1])

    print("\nClass distribution:")
    print(y.value_counts())

    return X, y


# ============================================================
# BUILD PREPROCESSING PIPELINE
# ============================================================

def build_pipeline(X):

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )

    classifier = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        max_iter=500,
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print("\nNumeric features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    return pipeline


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model():

    X, y = load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("\nTraining split:", X_train.shape)
    print("Validation split:", X_val.shape)

    pipeline = build_pipeline(X_train)

    print("\n" + "=" * 60)
    print("TRAINING LOGISTIC REGRESSION")
    print("=" * 60)

    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = time.perf_counter() - start_time

    print(f"\nTraining completed in {elapsed:.2f} seconds.")

    return pipeline, X_val, y_val


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(pipeline, X_val, y_val):

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS - LOGISTIC REGRESSION")
    print("=" * 60)

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    print("\nAccuracy:")
    print(f"{accuracy_score(y_val, predictions):.4f}")

    print("\nROC-AUC:")
    print(f"{roc_auc_score(y_val, probabilities):.4f}")

    print("\nPR-AUC (Average Precision):")
    print(f"{average_precision_score(y_val, probabilities):.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_val,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            digits=4,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print("Rows = Actual | Columns = Predicted")

    print(
        confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        )
    )


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(pipeline):

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "logistic_regression_binary.joblib"

    joblib.dump(pipeline, model_path)

    print("\nBaseline model saved:")
    print(model_path)


# ============================================================
# MAIN
# ============================================================

def main():

    pipeline, X_val, y_val = train_model()

    evaluate_model(pipeline, X_val, y_val)

    save_model(pipeline)

    print("\n" + "=" * 60)
    print("BASELINE EXPERIMENT COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
