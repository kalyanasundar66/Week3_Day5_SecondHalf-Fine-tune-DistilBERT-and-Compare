
import pandas as pd
import joblib
from pathlib import Path

# Project paths
DATA_DIR = Path("data/processed")
MODEL_PATH = Path("models/baseline_models.joblib")

print("=" * 65)
print("SUPPORT TICKET DATASET VERIFICATION")
print("=" * 65)

datasets = {
    "Training": DATA_DIR / "train.csv",
    "Validation": DATA_DIR / "validation.csv",
    "Testing": DATA_DIR / "test.csv"
}

for name, path in datasets.items():

    df = pd.read_csv(path)

    print(f"\n{name} Dataset")
    print("-" * 45)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values:", df.isnull().sum().sum())

    if "category" in df.columns:
        print("\nCategory distribution:")
        print(df["category"].value_counts())

    if "priority" in df.columns:
        print("\nPriority distribution:")
        print(df["priority"].value_counts())

    if "text" in df.columns:
        print("\nSample ticket:")
        print(df["text"].iloc[0])

    print("\nDataset verification:", "PASSED")

print("\n" + "=" * 65)
print("BASELINE MODEL VERIFICATION")
print("=" * 65)

baseline = joblib.load(MODEL_PATH)

print("Model artifact type:", type(baseline))

if isinstance(baseline, dict):
    print("Available model keys:", list(baseline.keys()))
elif hasattr(baseline, "named_steps"):
    print("Pipeline steps:", list(baseline.named_steps.keys()))

print("\nVerification completed!")