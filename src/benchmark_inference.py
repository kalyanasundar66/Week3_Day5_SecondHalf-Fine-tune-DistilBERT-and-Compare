
import time
import joblib
import pandas as pd
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_PATH = BASE_DIR / "data" / "processed" / "test.csv"
BASELINE_PATH = BASE_DIR / "models" / "baseline_models.joblib"
DISTILBERT_PATH = BASE_DIR / "models" / "distilbert_category"

REPEATS = 5

device = torch.device("cpu")


# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("=" * 65)
print("FAIR INFERENCE SPEED COMPARISON")
print("=" * 65)

test_df = pd.read_csv(TEST_PATH)
tickets = test_df["text"].astype(str).tolist()

print(f"\nTest tickets: {len(tickets)}")
print(f"Benchmark repetitions: {REPEATS}")
print(f"Device: {device}")


# --------------------------------------------------
# 3. LOAD BASELINE MODEL
# --------------------------------------------------

print("\nLoading baseline model...")

baseline_models = joblib.load(BASELINE_PATH)
baseline_model = baseline_models["category"]

print("Baseline loaded successfully!")


# --------------------------------------------------
# 4. LOAD DISTILBERT
# --------------------------------------------------

print("\nLoading DistilBERT tokenizer and model...")

tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_PATH)

distilbert_model = AutoModelForSequenceClassification.from_pretrained(
    DISTILBERT_PATH
)

distilbert_model.to(device)
distilbert_model.eval()

print("DistilBERT loaded successfully!")


# --------------------------------------------------
# 5. BASELINE BENCHMARK
# --------------------------------------------------

print("\nBenchmarking baseline model...")

baseline_times = []

# Warm-up
baseline_model.predict([tickets[0]])

for repeat in range(REPEATS):
    start = time.perf_counter()

    for ticket in tickets:
        baseline_model.predict([ticket])

    elapsed = time.perf_counter() - start
    baseline_times.append(elapsed)

baseline_avg_seconds = sum(baseline_times) / REPEATS

baseline_ms_per_ticket = (
    baseline_avg_seconds / len(tickets)
) * 1000


# --------------------------------------------------
# 6. DISTILBERT BENCHMARK
# --------------------------------------------------

print("Benchmarking DistilBERT...")

distilbert_times = []

def predict_distilbert(ticket):
    inputs = tokenizer(
        ticket,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = distilbert_model(**inputs)

    return outputs.logits.argmax(dim=-1).item()


# Warm-up
predict_distilbert(tickets[0])

for repeat in range(REPEATS):
    start = time.perf_counter()

    for ticket in tickets:
        predict_distilbert(ticket)

    elapsed = time.perf_counter() - start
    distilbert_times.append(elapsed)

distilbert_avg_seconds = sum(distilbert_times) / REPEATS

distilbert_ms_per_ticket = (
    distilbert_avg_seconds / len(tickets)
) * 1000


# --------------------------------------------------
# 7. DISPLAY COMPARISON
# --------------------------------------------------

print("\n" + "=" * 65)
print("FAIR INFERENCE BENCHMARK RESULTS")
print("=" * 65)

print(f"\nBaseline average total time: {baseline_avg_seconds:.4f} seconds")
print(f"Baseline time per ticket: {baseline_ms_per_ticket:.4f} ms")

print(f"\nDistilBERT average total time: {distilbert_avg_seconds:.4f} seconds")
print(f"DistilBERT time per ticket: {distilbert_ms_per_ticket:.4f} ms")

print("\n" + "-" * 65)
print("FINAL SPEED COMPARISON")
print("-" * 65)

if baseline_ms_per_ticket > 0:
    speed_ratio = distilbert_ms_per_ticket / baseline_ms_per_ticket

    print(
        f"DistilBERT takes approximately {speed_ratio:.2f} times "
        "longer per ticket."
    )

print("\nBoth measurements include preprocessing and prediction.")
print("Model loading time is excluded.")
print("=" * 65)
print("BENCHMARK COMPLETED")
print("=" * 65)
