
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

VALIDATION_PATH = BASE_DIR / "data" / "processed" / "validation.csv"
TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "baseline_models.joblib"
RESULTS_DIR = BASE_DIR / "results" / "reports"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD BASELINE MODEL
# --------------------------------------------------

print("=" * 65)
print("BASELINE MODEL VALIDATION AND TEST EVALUATION")
print("=" * 65)

print("\nLoading baseline model...")

models = joblib.load(MODEL_PATH)
baseline_model = models["category"]

print("Baseline model loaded successfully!")


# --------------------------------------------------
# 3. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_dataset(df, dataset_name):

    X = df["text"].astype(str)
    y = df["category"]

    print("\n" + "=" * 65)
    print(f"BASELINE {dataset_name.upper()} RESULTS")
    print("=" * 65)

    print(f"Samples: {len(df)}")

    # Generate predictions
    predictions = []

    start_time = time.perf_counter()

    for ticket in X:
        prediction = baseline_model.predict([ticket])[0]
        predictions.append(prediction)

    total_time = time.perf_counter() - start_time

    inference_time_per_ticket = (
        total_time / len(X)
    ) * 1000

    # Calculate metrics
    accuracy = accuracy_score(y, predictions)

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro"
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    if dataset_name == "test":
        print(f"Total inference time: {total_time:.4f} seconds")
        print(
            f"Inference time per ticket: "
            f"{inference_time_per_ticket:.4f} ms"
        )

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            zero_division=0
        )
    )

    # Save predictions
    prediction_df = pd.DataFrame({
        "text": X,
        "actual_category": y,
        "predicted_category": predictions
    })

    prediction_file = (
        RESULTS_DIR /
        f"baseline_{dataset_name}_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_file,
        index=False
    )

    # Save metrics
    results = {
        "model": "TF-IDF + Logistic Regression",
        "dataset": dataset_name,
        "samples": len(df),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1)
    }

    if dataset_name == "test":
        results["total_inference_time_seconds"] = float(total_time)
        results["inference_time_per_ticket_ms"] = float(
            inference_time_per_ticket
        )

    results_file = (
        RESULTS_DIR /
        f"baseline_{dataset_name}_results.json"
    )

    with open(results_file, "w") as file:
        json.dump(results, file, indent=4)

    print(f"Predictions saved: {prediction_file.name}")
    print(f"Results saved: {results_file.name}")

    return results


# --------------------------------------------------
# 4. LOAD VALIDATION AND TEST DATASETS
# --------------------------------------------------

validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print(f"\nValidation samples: {len(validation_df)}")
print(f"Test samples: {len(test_df)}")


# --------------------------------------------------
# 5. EVALUATE BOTH DATASETS
# --------------------------------------------------

validation_results = evaluate_dataset(
    validation_df,
    "validation"
)

test_results = evaluate_dataset(
    test_df,
    "test"
)


# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("BASELINE EVALUATION SUMMARY")
print("=" * 65)

print(
    f"Validation Accuracy: "
    f"{validation_results['accuracy']:.4f}"
)

print(
    f"Validation Macro F1: "
    f"{validation_results['macro_f1']:.4f}"
)

print(
    f"Test Accuracy: "
    f"{test_results['accuracy']:.4f}"
)

print(
    f"Test Macro F1: "
    f"{test_results['macro_f1']:.4f}"
)

print("\nBaseline validation and test evaluation completed!")
print("=" * 65)
