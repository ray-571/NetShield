
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
)


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "random_forest_binary.joblib"

# The dataset filenames are mapped according to their actual split sizes.
TEST_FILE = ROOT_DIR / "data" / "UNSW_NB15_training-set.csv"

REPORT_DIR = ROOT_DIR / "reports"

PREDICTIONS_FILE = REPORT_DIR / "final_test_predictions.csv"
METRICS_FILE = REPORT_DIR / "final_test_metrics.json"


def main():
    print("\n" + "=" * 65)
    print("NETGUARD AI - RANDOM FOREST FINAL TEST EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Test dataset not found: {TEST_FILE}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading Random Forest model...")
    model = joblib.load(MODEL_PATH)

    print("Loading official test dataset...")
    data = pd.read_csv(TEST_FILE)

    if "label" not in data.columns:
        raise ValueError("Test dataset must contain the 'label' column.")

    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model does not contain training feature names.")

    # Separate ground-truth labels from model inputs.
    y_true = data["label"].astype(int)

    if not set(y_true.unique()).issubset({0, 1}):
        raise ValueError("Expected binary labels: 0 and 1.")

    X = data.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    # Match exactly the features and order used during training.
    expected_features = list(model.feature_names_in_)
    X = X.reindex(columns=expected_features)

    X = X.replace([np.inf, -np.inf], np.nan)

    print(f"\nTest records: {len(X):,}")
    print("Generating predictions...")

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)
    normal_index = classes.index(0)
    attack_index = classes.index(1)

    normal_prob = probabilities[:, normal_index]
    attack_prob = probabilities[:, attack_index]

    # Default classification threshold.
    y_pred = (attack_prob >= 0.5).astype(int)

    confidence = np.where(
        y_pred == 1,
        attack_prob,
        normal_prob
    )

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    roc_auc = roc_auc_score(y_true, attack_prob)

    precision_curve, recall_curve, _ = precision_recall_curve(
        y_true,
        attack_prob
    )

    pr_auc = auc(recall_curve, precision_curve)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    normal_recall = tn / (tn + fp) if (tn + fp) else 0
    attack_recall = tp / (tp + fn) if (tp + fn) else 0

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("RANDOM FOREST TEST RESULTS")
    print("=" * 65)

    print(f"\nAccuracy:          {accuracy:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC:            {pr_auc:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Normal Recall:     {normal_recall:.4f}")
    print(f"Attack Recall:     {attack_recall:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0
        )
    )

    # --------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------

    output = data.copy()

    # Remove any previous prediction columns.
    prediction_columns = [
        "predicted_label",
        "predicted_class",
        "normal_probability",
        "attack_probability",
        "confidence"
    ]

    output = output.drop(
        columns=prediction_columns,
        errors="ignore"
    )

    output["predicted_label"] = y_pred
    output["predicted_class"] = np.where(
        y_pred == 1,
        "Attack",
        "Normal"
    )
    output["normal_probability"] = normal_prob
    output["attack_probability"] = attack_prob
    output["confidence"] = confidence

    output.to_csv(PREDICTIONS_FILE, index=False)

    # --------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------

    metrics = {
        "model": "Random Forest",
        "dataset": "UNSW-NB15 official test partition",
        "test_records": int(len(data)),
        "threshold": 0.5,
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1),
        "normal_recall": float(normal_recall),
        "attack_recall": float(attack_recall),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "classification_report": report
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved evaluation files:")
    print(f"Predictions: {PREDICTIONS_FILE}")
    print(f"Metrics:     {METRICS_FILE}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
