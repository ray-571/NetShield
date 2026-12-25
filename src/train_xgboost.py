
import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT_DIR / "data" / "UNSW_NB15_testing-set.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("\nLoading dataset...")

    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=["id", "label", "attack_cat"])
    y = df["label"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    print(f"Training records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")

    numeric_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    print("\nTraining XGBoost...")

    start_time = time.time()

    pipeline.fit(X_train, y_train)

    training_time = time.time() - start_time

    print(f"\nTraining time: {training_time:.2f} seconds")

    print("\nEvaluating model...")

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    print("\n" + "=" * 60)
    print("XGBOOST VALIDATION RESULTS")
    print("=" * 60)

    print(f"\nAccuracy: {accuracy_score(y_val, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_val, y_prob):.4f}")
    print(
        f"PR-AUC: "
        f"{average_precision_score(y_val, y_prob):.4f}"
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            digits=4
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    model_path = MODEL_DIR / "xgboost_binary.joblib"

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved: {model_path}")
    print("\nXGBoost experiment completed.")


if __name__ == "__main__":
    main()
