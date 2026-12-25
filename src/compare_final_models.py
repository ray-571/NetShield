
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT_DIR = Path(__file__).resolve().parent.parent

TEST_FILE = ROOT_DIR / "data" / "UNSW_NB15_training-set.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression_binary.joblib",
    "Random Forest": "random_forest_binary.joblib",
    "XGBoost": "xgboost_binary.joblib"
}


def main():

    print("\nLoading untouched test dataset...")

    df = pd.read_csv(TEST_FILE, low_memory=False)

    X_test = df.drop(
        columns=["id", "label", "attack_cat"]
    )

    y_test = df["label"].astype(int)

    print(f"Test records: {len(X_test)}")

    results = []

    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            print(f"\nSkipping {model_name}: model file not found.")
            continue

        print("\n" + "=" * 65)
        print(f"EVALUATING: {model_name}")
        print("=" * 65)

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)

        probabilities = model.predict_proba(X_test)

        classes = list(model.named_steps["classifier"].classes_)
        attack_index = classes.index(1)

        y_prob = probabilities[:, attack_index]

        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        tn, fp, fn, tp = cm.ravel()

        normal_recall = tn / (tn + fp)
        attack_recall = tp / (tp + fn)

        print(f"\nAccuracy:          {accuracy:.4f}")
        print(f"ROC-AUC:           {roc_auc:.4f}")
        print(f"PR-AUC:            {pr_auc:.4f}")
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        print(f"Macro F1:          {macro_f1:.4f}")
        print(f"Normal Recall:     {normal_recall:.4f}")
        print(f"Attack Recall:     {attack_recall:.4f}")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["Normal", "Attack"],
                digits=4
            )
        )

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "Balanced Accuracy": balanced_acc,
            "Macro F1": macro_f1,
            "Normal Recall": normal_recall,
            "Attack Recall": attack_recall,
            "False Positives": int(fp),
            "False Negatives": int(fn)
        })

    if not results:
        raise RuntimeError("No trained models were available.")

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="Macro F1",
        ascending=False
    )

    print("\n" + "=" * 90)
    print("FINAL TEST SET MODEL COMPARISON")
    print("=" * 90)

    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "model_comparison_test.csv"
    comparison.to_csv(output_path, index=False)

    print(f"\nComparison saved: {output_path}")
    print("\nModel comparison completed.")


if __name__ == "__main__":
    main()
