
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_FILE = ROOT_DIR / "data" / "UNSW_NB15_testing-set.csv"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def build_pipeline(numeric_features, categorical_features, num_classes):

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
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])


def main():

    print("\nLoading dataset...")

    df = pd.read_csv(TRAIN_FILE, low_memory=False)

    X = df.drop(columns=["id", "label", "attack_cat"])
    y = df["attack_cat"].astype(str).str.strip()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        stratify=y_encoded,
        random_state=42
    )

    numeric_features = [
        col for col in X_train.columns
        if pd.api.types.is_numeric_dtype(X_train[col].dtype)
    ]

    categorical_features = [
        col for col in X_train.columns
        if col not in numeric_features
    ]

    num_classes = len(label_encoder.classes_)

    # Calculate balanced sample weights once
    balanced_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    sqrt_weights = np.sqrt(balanced_weights)
    sqrt_weights = sqrt_weights / np.mean(sqrt_weights)

    strategies = {
        "No Weights": None,
        "Balanced Weights": balanced_weights,
        "Square Root Weights": sqrt_weights
    }

    results = []
    best_macro_f1 = -1
    best_pipeline = None
    best_strategy = None

    for strategy_name, weights in strategies.items():

        print("\n" + "=" * 65)
        print(f"EXPERIMENT: {strategy_name}")
        print("=" * 65)

        pipeline = build_pipeline(
            numeric_features,
            categorical_features,
            num_classes
        )

        start_time = time.time()

        if weights is None:
            pipeline.fit(X_train, y_train)
        else:
            pipeline.fit(
                X_train,
                y_train,
                classifier__sample_weight=weights
            )

        training_time = time.time() - start_time

        y_pred = pipeline.predict(X_val)

        accuracy = accuracy_score(y_val, y_pred)
        balanced_accuracy = balanced_accuracy_score(y_val, y_pred)
        macro_f1 = f1_score(
            y_val,
            y_pred,
            average="macro"
        )
        weighted_f1 = f1_score(
            y_val,
            y_pred,
            average="weighted"
        )

        print(f"\nTraining time: {training_time:.2f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")

        print("\nClassification Report:")

        print(
            classification_report(
                y_val,
                y_pred,
                labels=list(range(num_classes)),
                target_names=label_encoder.classes_,
                digits=4,
                zero_division=0
            )
        )

        results.append({
            "Strategy": strategy_name,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1,
            "Training Time": training_time
        })

        # Select using macro F1, not accuracy alone
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_pipeline = pipeline
            best_strategy = strategy_name

    print("\n" + "=" * 65)
    print("WEIGHTING STRATEGY COMPARISON")
    print("=" * 65)

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    print(f"\nBest strategy by Macro F1: {best_strategy}")
    print(f"Best Macro F1: {best_macro_f1:.4f}")

    model_path = MODEL_DIR / "xgboost_multiclass_best.joblib"
    encoder_path = MODEL_DIR / "multiclass_label_encoder.joblib"

    joblib.dump(best_pipeline, model_path)
    joblib.dump(label_encoder, encoder_path)

    print(f"\nBest model saved: {model_path}")
    print(f"Label encoder saved: {encoder_path}")

    print("\nWeighting comparison completed.")


if __name__ == "__main__":
    main()
