
import time
import joblib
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

    # Input features
    X = df.drop(columns=["id", "label", "attack_cat"])

    # Multiclass target
    y = df["attack_cat"].astype(str).str.strip()

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nAttack Categories:")
    for index, category in enumerate(label_encoder.classes_):
        print(f"{index}: {category}")

    print("\nDataset distribution:")
    print(y.value_counts())

    # Same stratified split as binary experiments
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        stratify=y_encoded,
        random_state=42
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Validation records: {len(X_val)}")

    # Identify feature types without deprecated object selection
    numeric_features = [
        col for col in X_train.columns
        if pd.api.types.is_numeric_dtype(X_train[col].dtype)
    ]

    categorical_features = [
        col for col in X_train.columns
        if col not in numeric_features
    ]

    print(f"\nNumeric features: {len(numeric_features)}")
    print(f"Categorical features: {len(categorical_features)}")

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
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Balance minority attack categories during training
    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    print("\nTraining XGBoost Multiclass Classifier...")

    start_time = time.time()

    pipeline.fit(
        X_train,
        y_train,
        classifier__sample_weight=sample_weights
    )

    training_time = time.time() - start_time

    print(f"\nTraining time: {training_time:.2f} seconds")

    # Validation
    print("\nEvaluating model...")

    y_pred = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    weighted_f1 = f1_score(y_val, y_pred, average="weighted")

    class_names = label_encoder.classes_
    class_labels = list(range(len(class_names)))

    print("\n" + "=" * 65)
    print("XGBOOST MULTICLASS VALIDATION RESULTS")
    print("=" * 65)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_val,
            y_pred,
            labels=class_labels,
            target_names=class_names,
            digits=4,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_val,
            y_pred,
            labels=class_labels
        )
    )

    # Save complete model pipeline and label encoder
    model_path = MODEL_DIR / "xgboost_multiclass.joblib"
    encoder_path = MODEL_DIR / "multiclass_label_encoder.joblib"

    joblib.dump(pipeline, model_path)
    joblib.dump(label_encoder, encoder_path)

    print(f"\nModel saved: {model_path}")
    print(f"Label encoder saved: {encoder_path}")

    print("\nMulticlass experiment completed.")


if __name__ == "__main__":
    main()
