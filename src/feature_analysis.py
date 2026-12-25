
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "random_forest_binary.joblib"

# Actual training partition: 175,341 records
TRAIN_FILE = ROOT_DIR / "data" / "UNSW_NB15_testing-set.csv"

# Actual test partition: 82,332 records
TEST_FILE = ROOT_DIR / "data" / "UNSW_NB15_training-set.csv"

REPORT_DIR = ROOT_DIR / "reports"

IMPORTANCE_FILE = REPORT_DIR / "feature_importance.csv"
COMPARISON_FILE = REPORT_DIR / "feature_subset_comparison.csv"
RECOMMENDATION_FILE = REPORT_DIR / "recommended_feature_subset.json"

THRESHOLD = 0.5

SUBSET_SIZES = [10, 15, 20, 25, 30, 35, 42]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Model does not contain feature_names_in_."
        )

    if not hasattr(model, "classes_"):
        raise ValueError("Model does not contain class information.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba().")

    if 0 not in model.classes_ or 1 not in model.classes_:
        raise ValueError("Expected binary classes 0 and 1.")

    return model


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

def get_classifier(model):

    if hasattr(model, "feature_importances_"):
        return model

    if not hasattr(model, "steps"):
        raise ValueError(
            "Could not locate Random Forest inside the model."
        )

    for _, estimator in reversed(model.steps):
        if hasattr(estimator, "feature_importances_"):
            return estimator

    raise ValueError(
        "Random Forest feature_importances_ not found."
    )


def get_transformed_feature_names(model):

    if not hasattr(model, "steps"):
        return None

    try:
        transformer = model[:-1]
        return list(transformer.get_feature_names_out())
    except Exception:
        return None


def calculate_feature_importance(model, expected_features):

    classifier = get_classifier(model)

    transformed_importance = classifier.feature_importances_

    transformed_names = get_transformed_feature_names(model)

    importance_map = {
        feature: 0.0
        for feature in expected_features
    }

    # Direct feature-to-importance mapping.
    if transformed_names is None:

        if len(transformed_importance) != len(expected_features):
            raise ValueError(
                "Cannot map model importance to original features."
            )

        for feature, importance in zip(
            expected_features,
            transformed_importance
        ):
            importance_map[feature] = float(importance)

    else:

        if len(transformed_names) != len(transformed_importance):
            raise ValueError(
                "Transformed feature names do not match model importance."
            )

        # Map one-hot encoded columns back to original features.
        for transformed_name, importance in zip(
            transformed_names,
            transformed_importance
        ):

            name = transformed_name.split("__", 1)[-1]

            matching_features = [
                feature
                for feature in expected_features
                if (
                    name == feature
                    or name.startswith(feature + "_")
                )
            ]

            if matching_features:
                original_feature = max(
                    matching_features,
                    key=len
                )

                importance_map[original_feature] += float(importance)

    importance_df = pd.DataFrame({
        "feature": list(importance_map.keys()),
        "importance": list(importance_map.values())
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["rank"] = np.arange(
        1,
        len(importance_df) + 1
    )

    return importance_df


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_datasets(expected_features):

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    train_data = pd.read_csv(TRAIN_FILE)
    test_data = pd.read_csv(TEST_FILE)

    if "label" not in train_data.columns:
        raise ValueError("Training dataset must contain label.")

    if "label" not in test_data.columns:
        raise ValueError("Test dataset must contain label.")

    y_train = train_data["label"].astype(int)
    y_test = test_data["label"].astype(int)

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Invalid training labels.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Invalid test labels.")

    X_train = train_data.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    X_test = test_data.drop(
        columns=["id", "label", "attack_cat"],
        errors="ignore"
    )

    X_train = X_train.reindex(columns=expected_features)
    X_test = X_test.reindex(columns=expected_features)

    X_train = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return X_train, y_train, X_test, y_test


# --------------------------------------------------
# TRAINING-DATA BASELINE VALUES
# --------------------------------------------------

def calculate_baseline_values(X_train):

    baseline = {}

    for column in X_train.columns:

        series = X_train[column].dropna()

        if series.empty:
            raise ValueError(
                f"Training feature has no usable values: {column}"
            )

        if pd.api.types.is_numeric_dtype(X_train[column]):

            baseline[column] = float(series.median())

        else:

            modes = series.mode()

            if modes.empty:
                raise ValueError(
                    f"Could not calculate mode for {column}"
                )

            baseline[column] = modes.iloc[0]

    return baseline


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_subset(
    model,
    X_test,
    y_test,
    selected_features,
    baseline_values
):

    # Replace omitted feature values with training-set
    # medians/modes. This simulates unavailable columns
    # without changing or retraining the model.

    X_subset = X_test.copy()

    omitted_features = [
        feature
        for feature in X_subset.columns
        if feature not in selected_features
    ]

    for feature in omitted_features:
        X_subset[feature] = baseline_values[feature]

    X_subset = X_subset.reindex(
        columns=list(X_test.columns)
    )

    probabilities = model.predict_proba(X_subset)

    classes = list(model.classes_)

    normal_index = classes.index(0)
    attack_index = classes.index(1)

    normal_prob = probabilities[:, normal_index]
    attack_prob = probabilities[:, attack_index]

    predictions = (
        attack_prob >= THRESHOLD
    ).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    normal_recall = (
        tn / (tn + fp)
        if (tn + fp)
        else 0
    )

    attack_recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0
    )

    roc_auc = roc_auc_score(
        y_test,
        attack_prob
    )

    return {
        "feature_count": len(selected_features),
        "features": selected_features,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "normal_recall": normal_recall,
        "attack_recall": attack_recall,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    warnings.filterwarnings(
        "ignore",
        category=UserWarning
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)
    print("NETSHIELD - FEATURE REDUCTION ANALYSIS")
    print("=" * 65)

    print("\nLoading Random Forest...")
    model = load_model()

    expected_features = list(model.feature_names_in_)

    print(f"Original feature count: {len(expected_features)}")

    print("\nLoading datasets...")

    X_train, y_train, X_test, y_test = load_datasets(
        expected_features
    )

    print(f"Training records: {len(X_train):,}")
    print(f"Test records: {len(X_test):,}")

    print("\nCalculating feature importance...")

    importance_df = calculate_feature_importance(
        model,
        expected_features
    )

    importance_df.to_csv(
        IMPORTANCE_FILE,
        index=False
    )

    ranked_features = importance_df["feature"].tolist()

    print("\nTop 15 features:")

    print(
        importance_df[
            ["rank", "feature", "importance"]
        ].head(15).to_string(index=False)
    )

    baseline_values = calculate_baseline_values(X_train)

    # Full model baseline.
    subset_sizes = sorted(
        set(
            min(size, len(ranked_features))
            for size in SUBSET_SIZES
        )
    )

    results = []

    print("\n" + "=" * 65)
    print("EVALUATING FEATURE SUBSETS")
    print("=" * 65)

    for size in subset_sizes:

        selected_features = ranked_features[:size]

        print(f"\nEvaluating top {size} features...")

        result = evaluate_subset(
            model,
            X_test,
            y_test,
            selected_features,
            baseline_values
        )

        results.append(result)

        print(
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Balanced Accuracy: {result['balanced_accuracy']:.4f} | "
            f"Macro F1: {result['macro_f1']:.4f} | "
            f"Attack Recall: {result['attack_recall']:.4f}"
        )

    # --------------------------------------------------
    # SAVE COMPARISON
    # --------------------------------------------------

    comparison_df = pd.DataFrame([
        {
            key: value
            for key, value in result.items()
            if key != "features"
        }
        for result in results
    ])

    comparison_df.to_csv(
        COMPARISON_FILE,
        index=False
    )

    # --------------------------------------------------
    # SELECT RECOMMENDED SUBSET
    # --------------------------------------------------

    full_result = next(
        result
        for result in results
        if result["feature_count"] == len(expected_features)
    )

    # Require no more than a 2 percentage-point drop
    # in balanced accuracy and macro F1, and no more
    # than a 3 percentage-point drop in attack recall.

    eligible_results = [
        result
        for result in results
        if (
            result["balanced_accuracy"]
            >= full_result["balanced_accuracy"] - 0.02
            and
            result["macro_f1"]
            >= full_result["macro_f1"] - 0.02
            and
            result["attack_recall"]
            >= full_result["attack_recall"] - 0.03
        )
    ]

    recommended = min(
        eligible_results,
        key=lambda result: result["feature_count"]
    )

    recommendation = {
        "model": "Random Forest",
        "original_feature_count": len(expected_features),
        "recommended_feature_count": recommended["feature_count"],
        "recommended_features": recommended["features"],
        "threshold": THRESHOLD,
        "selection_criteria": {
            "maximum_balanced_accuracy_drop": 0.02,
            "maximum_macro_f1_drop": 0.02,
            "maximum_attack_recall_drop": 0.03
        },
        "recommended_metrics": {
            key: recommended[key]
            for key in [
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "roc_auc",
                "normal_recall",
                "attack_recall"
            ]
        },
        "evaluation_note": (
            "Exploratory feature ablation on the existing "
            "UNSW-NB15 test partition. This partition was "
            "previously used for model comparison and is "
            "not an independent validation set. Omitted "
            "features were replaced with training-set "
            "medians or modes."
        )
    }

    with open(
        RECOMMENDATION_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            recommendation,
            file,
            indent=4
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FEATURE SUBSET COMPARISON")
    print("=" * 65)

    display_columns = [
        "feature_count",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "normal_recall",
        "attack_recall"
    ]

    print(
        comparison_df[
            display_columns
        ].to_string(
            index=False,
            formatters={
                column: "{:.4f}".format
                for column in display_columns
                if column != "feature_count"
            }
        )
    )

    print("\n" + "=" * 65)
    print("RECOMMENDED FEATURE SUBSET")
    print("=" * 65)

    print(
        f"\nRecommended features: "
        f"{recommended['feature_count']}"
    )

    for index, feature in enumerate(
        recommended["features"],
        start=1
    ):
        print(f"{index:2}. {feature}")

    print("\nRecommended subset metrics:")

    print(
        f"Balanced Accuracy: "
        f"{recommended['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{recommended['macro_f1']:.4f}"
    )

    print(
        f"Attack Recall: "
        f"{recommended['attack_recall']:.4f}"
    )

    print("\nReports saved:")
    print(f"Feature importance: {IMPORTANCE_FILE}")
    print(f"Subset comparison:  {COMPARISON_FILE}")
    print(f"Recommendation:     {RECOMMENDATION_FILE}")

    print("\nFeature analysis completed.")


if __name__ == "__main__":
    main()
