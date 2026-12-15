
import json
import time
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_DIR = "models/distilbert_category"
TEST_PATH = "data/processed/test.csv"
RESULTS_DIR = Path("results/reports")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("DISTILBERT TEST EVALUATION")
print("=" * 65)

# ==========================================================
# LOAD TEST DATA
# ==========================================================

test_df = pd.read_csv(TEST_PATH)

with open(
    "data/processed/category_label_mapping.json",
    "r",
    encoding="utf-8"
) as f:
    mapping = json.load(f)

label2id = mapping["label2id"]

print("\nTest samples:", len(test_df))

# ==========================================================
# LOAD MODEL AND TOKENIZER
# ==========================================================

print("\nLoading fine-tuned model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Model loaded successfully!")
print("Device:", device)

# ==========================================================
# TOKENIZE TEST TICKETS
# ==========================================================

encodings = tokenizer(
    test_df["text"].tolist(),
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

input_ids = encodings["input_ids"].to(device)
attention_mask = encodings["attention_mask"].to(device)

true_labels = test_df["category"].map(label2id).to_numpy()

# ==========================================================
# PREDICTION AND INFERENCE TIME
# ==========================================================

predictions = []

if device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

with torch.inference_mode():

    for i in range(len(test_df)):

        outputs = model(
            input_ids=input_ids[i:i+1],
            attention_mask=attention_mask[i:i+1]
        )

        prediction = torch.argmax(
            outputs.logits,
            dim=1
        ).item()

        predictions.append(prediction)

if device.type == "cuda":
    torch.cuda.synchronize()

total_inference_time = time.perf_counter() - start_time

inference_per_ticket = (
    total_inference_time / len(test_df)
)

# ==========================================================
# EVALUATION METRICS
# ==========================================================

accuracy = accuracy_score(
    true_labels,
    predictions
)

macro_f1 = f1_score(
    true_labels,
    predictions,
    average="macro"
)

print("\n" + "=" * 65)
print("DISTILBERT TEST RESULTS")
print("=" * 65)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print(f"Total inference time: {total_inference_time:.4f} seconds")

print(
    f"Inference time per ticket: "
    f"{inference_per_ticket * 1000:.4f} ms"
)

print("\nClassification Report:")

print(
    classification_report(
        true_labels,
        predictions,
        target_names=[
            mapping["id2label"][str(i)]
            for i in range(len(label2id))
        ],
        zero_division=0
    )
)

# ==========================================================
# SAVE PREDICTIONS
# ==========================================================

test_df["predicted_category"] = [
    mapping["id2label"][str(p)]
    for p in predictions
]

test_df["correct_prediction"] = (
    test_df["category"] ==
    test_df["predicted_category"]
)

test_df.to_csv(
    RESULTS_DIR / "distilbert_test_predictions.csv",
    index=False
)

# ==========================================================
# SAVE METRICS
# ==========================================================

results = {
    "model": "DistilBERT",
    "test_accuracy": float(accuracy),
    "test_macro_f1": float(macro_f1),
    "total_inference_time_seconds": float(
        total_inference_time
    ),
    "inference_time_per_ticket_ms": float(
        inference_per_ticket * 1000
    )
}

with open(
    RESULTS_DIR / "distilbert_test_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nResults saved successfully!")

print("=" * 65)
print("TEST EVALUATION COMPLETED")
print("=" * 65)
