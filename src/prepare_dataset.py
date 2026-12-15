
import json
import pandas as pd

from pathlib import Path
from datasets import Dataset
from transformers import AutoTokenizer

# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_NAME = "distilbert-base-uncased"

DATA_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/processed")

MAX_LENGTH = 128

print("=" * 65)
print("DISTILBERT DATASET PREPARATION")
print("=" * 65)

# ==========================================================
# 1. LOAD DATASETS
# ==========================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

print("\nDatasets loaded successfully!")

print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Testing:", test_df.shape)

# ==========================================================
# 2. CREATE CATEGORY LABEL MAPPING
# ==========================================================

categories = sorted(train_df["category"].unique())

label2id = {
    label: index
    for index, label in enumerate(categories)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

print("\nCategory Label Mapping")
print("-" * 40)

for label, index in label2id.items():
    print(f"{label}: {index}")

# Verify validation and test labels
for name, df in [("Validation", val_df), ("Testing", test_df)]:
    unknown = set(df["category"].unique()) - set(categories)

    if unknown:
        raise ValueError(f"Unknown categories in {name}: {unknown}")

# ==========================================================
# 3. ENCODE CATEGORY LABELS
# ==========================================================

for df in [train_df, val_df, test_df]:
    df["labels"] = df["category"].map(label2id)

# ==========================================================
# 4. LOAD DISTILBERT TOKENIZER
# ==========================================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer loaded successfully!")

# ==========================================================
# 5. TOKENIZATION FUNCTION
# ==========================================================

def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

# ==========================================================
# 6. CONVERT PANDAS TO HUGGING FACE DATASETS
# ==========================================================

print("\nConverting datasets...")

train_dataset = Dataset.from_pandas(
    train_df[["text", "labels"]],
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    val_df[["text", "labels"]],
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    test_df[["text", "labels"]],
    preserve_index=False
)

# ==========================================================
# 7. APPLY TOKENIZATION
# ==========================================================

print("\nTokenizing training dataset...")

train_dataset = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing validation dataset...")

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing testing dataset...")

test_dataset = test_dataset.map(
    tokenize_function,
    batched=True
)

# ==========================================================
# 8. SET PYTORCH FORMAT
# ==========================================================

columns = [
    "input_ids",
    "attention_mask",
    "labels"
]

train_dataset.set_format(
    type="torch",
    columns=columns
)

val_dataset.set_format(
    type="torch",
    columns=columns
)

test_dataset.set_format(
    type="torch",
    columns=columns
)

# ==========================================================
# 9. SAVE LABEL MAPPING
# ==========================================================

mapping_path = OUTPUT_DIR / "category_label_mapping.json"

with open(mapping_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "label2id": label2id,
            "id2label": {
                str(key): value
                for key, value in id2label.items()
            }
        },
        file,
        indent=4
    )

# ==========================================================
# 10. DISPLAY RESULTS
# ==========================================================

print("\n" + "=" * 65)
print("DATASET PREPARATION COMPLETED")
print("=" * 65)

print("\nDataset Sizes")
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

print("\nModel Configuration")
print("Model:", MODEL_NAME)
print("Maximum Length:", MAX_LENGTH)
print("Number of Categories:", len(categories))

print("\nTokenized Sample")
print("Input IDs Shape:", train_dataset[0]["input_ids"].shape)
print("Attention Mask Shape:", train_dataset[0]["attention_mask"].shape)
print("Label:", train_dataset[0]["labels"].item())

print("\nSaved label mapping:", mapping_path)

print("\nAll datasets are ready for DistilBERT Trainer API!")
