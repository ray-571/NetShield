
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND MODEL CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "random_forest_binary.joblib"

DEFAULT_OUTPUT_PATH = ROOT_DIR / "reports" / "predictions.csv"

PREDICTION_COLUMNS = [
    "predicted_label",
    "predicted_class",
    "normal_probability",
    "attack_probability",
    "confidence",
]


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained Random Forest model not found: {MODEL_PATH}"
    )

pipeline = joblib.load(MODEL_PATH)

if not hasattr(pipeline, "feature_names_in_"):
    raise ValueError(
        "Model does not contain expected feature names. "
        "Please verify the saved model."
    )

expected_features = list(pipeline.feature_names_in_)

model_classes = list(pipeline.classes_)

if 0 not in model_classes or 1 not in model_classes:
    raise ValueError(
        "The loaded model must support binary classes 0 and 1."
    )

normal_index = model_classes.index(0)
attack_index = model_classes.index(1)

print("NetGuard AI Random Forest model loaded successfully.")


# --------------------------------------------------
# INPUT VALIDATION AND PREPROCESSING
# --------------------------------------------------

def prepare_prediction_input(data):
    """
    Prepare incoming network traffic records
    using the exact feature structure expected by the model.
    """

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    elif isinstance(data, list):
        data = pd.DataFrame(data)

    elif not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a dictionary, list of dictionaries, "
            "or pandas DataFrame."
        )

    if data.empty:
        raise ValueError("No network traffic records provided.")

    X = data.copy()

    # Remove identifiers and target columns if present.
    columns_to_drop = [
        "id",
        "label",
        "attack_cat",
    ]

    X = X.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Keep only the features used during model training.
    # Missing features are filled with NaN and handled by
    # the trained preprocessing pipeline.
    X = X.reindex(columns=expected_features)

    # Replace infinite numeric values with missing values.
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return X


# --------------------------------------------------
# PREDICT NETWORK TRAFFIC
# --------------------------------------------------

def predict_traffic(data, threshold=0.5):
    """
    Detect normal and malicious network traffic.

    Parameters
    ----------
    data : DataFrame, dict, or list
        Network traffic records.

    threshold : float
        Probability threshold for classifying traffic as Attack.

    Returns
    -------
    DataFrame
        Predictions with probabilities and confidence scores.
    """

    if not isinstance(threshold, (int, float)):
        raise TypeError("Threshold must be a numeric value.")

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1.")

    X = prepare_prediction_input(data)

    probabilities = pipeline.predict_proba(X)

    normal_probabilities = probabilities[:, normal_index]
    attack_probabilities = probabilities[:, attack_index]

    predicted_labels = (
        attack_probabilities >= threshold
    ).astype(int)

    confidence = np.where(
        predicted_labels == 1,
        attack_probabilities,
        normal_probabilities
    )

    results = pd.DataFrame({
        "predicted_label": predicted_labels,
        "predicted_class": np.where(
            predicted_labels == 1,
            "Attack",
            "Normal"
        ),
        "normal_probability": normal_probabilities,
        "attack_probability": attack_probabilities,
        "confidence": confidence,
    })

    return results


# --------------------------------------------------
# CSV PREDICTION
# --------------------------------------------------

def predict_csv(
    input_path,
    output_path=None,
    threshold=0.5
):
    """
    Load network traffic from a CSV file,
    generate predictions, and export the results.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV file not found: {input_path}"
        )

    if input_path.suffix.lower() != ".csv":
        raise ValueError("Input file must be a CSV.")

    original_data = pd.read_csv(input_path)

    if original_data.empty:
        raise ValueError("The uploaded CSV contains no records.")

    predictions = predict_traffic(
        original_data,
        threshold=threshold
    )

    # Avoid duplicate prediction columns if the input
    # CSV already contains previous prediction results.
    output_data = original_data.drop(
        columns=PREDICTION_COLUMNS,
        errors="ignore"
    ).copy()

    output_data = pd.concat(
        [
            output_data.reset_index(drop=True),
            predictions.reset_index(drop=True)
        ],
        axis=1
    )

    if output_path is None:
        output_path = DEFAULT_OUTPUT_PATH

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_data.to_csv(
        output_path,
        index=False
    )

    print("\nPrediction completed successfully.")
    print(f"Total records: {len(output_data)}")
    print(
        f"Normal traffic: "
        f"{(output_data['predicted_label'] == 0).sum()}"
    )
    print(
        f"Attack traffic: "
        f"{(output_data['predicted_label'] == 1).sum()}"
    )
    print(f"Output saved to: {output_path}")

    return output_data
