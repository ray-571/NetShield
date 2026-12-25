
from pathlib import Path

import pandas as pd

from predict import predict_traffic


ROOT_DIR = Path(__file__).resolve().parent.parent

# Official test partition (82,332 records).
TEST_FILE = ROOT_DIR / "data" / "UNSW_NB15_training-set.csv"


def main():
    print("\n" + "=" * 60)
    print("NETGUARD AI - RANDOM FOREST PREDICTION TEST")
    print("=" * 60)

    if not TEST_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {TEST_FILE}")

    # Load a small sample for a prediction functionality test.
    data = pd.read_csv(TEST_FILE, nrows=10)

    actual_labels = data["label"].astype(int).values

    predictions = predict_traffic(data)

    results = pd.DataFrame({
        "actual_class": [
            "Attack" if label == 1 else "Normal"
            for label in actual_labels
        ],
        "predicted_class": predictions["predicted_class"],
        "normal_probability": predictions["normal_probability"],
        "attack_probability": predictions["attack_probability"],
        "confidence": predictions["confidence"],
    })

    print("\nPrediction Results:\n")
    print(results.to_string(index=False))

    print("\n" + "=" * 60)
    print("PREDICTION TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
