
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
MODEL_PATH = BASE_DIR / "models" / "baseline_models.joblib"
RESULTS_DIR = BASE_DIR / "results" / "reports"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("=" * 65)
print("BASELINE MODEL TEST EVALUATION")
print("=" * 65)

test_df = pd.read_csv(TEST_PATH)

X_test = test_df["text"].astype(str)
y_test = test_df["category"]

print(f"\nTest samples: {len(test_df)}")


# --------------------------------------------------
# 3. LOAD BASELINE MODEL
# --------------------------------------------------

print("\nLoading baseline model...")

models = joblib.load(MODEL_PATH)
baseline_model = models["category"]

print("Baseline model loaded successfully!")


# --------------------------------------------------
# 4. PREDICTIONS AND INFERENCE TIME
# --------------------------------------------------

print("\nGenerating predictions...")

predictions = []

start_time = time.perf_counter()

for ticket in X_test:
    prediction = baseline_model.predict([ticket])[0]
    predictions.append(prediction)

total_inference_time = time.perf_counter() - start_time

inference_time_per_ticket = (
    total_inference_time / len(X_test)
) * 1000


# --------------------------------------------------
# 5. EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n" + "=" * 65)
print("BASELINE TEST RESULTS")
print("=" * 65)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Total inference time: {total_inference_time:.4f} seconds")
print(f"Inference time per ticket: {inference_time_per_ticket:.4f} ms")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# --------------------------------------------------
# 6. SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame({
    "text": X_test,
    "actual_category": y_test,
    "predicted_category": predictions
})

prediction_df.to_csv(
    RESULTS_DIR / "baseline_test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results = {
    "model": "TF-IDF + Logistic Regression",
    "test_samples": len(test_df),
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "total_inference_time_seconds": float(total_inference_time),
    "inference_time_per_ticket_ms": float(inference_time_per_ticket)
}

with open(
    RESULTS_DIR / "baseline_test_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nResults saved successfully!")
print("=" * 65)
print("BASELINE EVALUATION COMPLETED")
print("=" * 65)
