
from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT_DIR / "data" / "UNSW_NB15_testing-set.csv"
MODEL_DIR = ROOT_DIR / "models"

RANDOM_STATE = 42


def load_data():

    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=["id", "label", "attack_cat"])
    y = df["label"]

    return X, y


def build_pipeline(X):

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


def main():

    print("\nLoading dataset...")

    X, y = load_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))

    pipeline = build_pipeline(X_train)

    print("\nTraining Random Forest...")

    start = time.perf_counter()

    pipeline.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    print(f"\nTraining time: {elapsed:.2f} seconds")

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    print("\n" + "=" * 60)
    print("RANDOM FOREST VALIDATION RESULTS")
    print("=" * 60)

    print(f"\nAccuracy: {accuracy_score(y_val, predictions):.4f}")

    print(f"ROC-AUC: {roc_auc_score(y_val, probabilities):.4f}")

    print(
        f"PR-AUC: {average_precision_score(y_val, probabilities):.4f}"
    )

    print("\nClassification Report:")

    print(classification_report(
        y_val,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        digits=4,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions, labels=[0, 1]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "random_forest_binary.joblib"

    joblib.dump(pipeline, model_path)

    print("\nModel saved:", model_path)

    print("\nRandom Forest experiment completed.")


if __name__ == "__main__":
    main()
