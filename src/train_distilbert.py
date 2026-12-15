
import json
import time
import numpy as np
import torch

from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

MODEL_NAME = "distilbert-base-uncased"

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models/distilbert_category")
RESULTS_DIR = Path("results/reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 2e-5

print("=" * 65)
print("DISTILBERT FINE-TUNING")
print("=" * 65)

print("\nDevice:", "CUDA" if torch.cuda.is_available() else "CPU")

# ==========================================================
# 2. LOAD TOKENIZED DATASETS
# ==========================================================

print("\nLoading tokenized datasets...")

train_dataset = Dataset.from_pandas(
    __import__("pandas").read_csv(DATA_DIR / "train.csv")[
        ["text", "category"]
    ],
    preserve_index=False
)

val_dataset = Dataset.from_pandas(
    __import__("pandas").read_csv(DATA_DIR / "validation.csv")[
        ["text", "category"]
    ],
    preserve_index=False
)

test_dataset = Dataset.from_pandas(
    __import__("pandas").read_csv(DATA_DIR / "test.csv")[
        ["text", "category"]
    ],
    preserve_index=False
)

with open(
    DATA_DIR / "category_label_mapping.json",
    "r",
    encoding="utf-8"
) as file:
    mapping = json.load(file)

label2id = mapping["label2id"]
id2label = {
    int(key): value
    for key, value in mapping["id2label"].items()
}


# ==========================================================
# ENCODE CATEGORY LABELS
# ==========================================================

def encode_labels(example):
    return {
        "labels": label2id[example["category"]]
    }

print("\nEncoding category labels...")

train_dataset = train_dataset.map(encode_labels)

val_dataset = val_dataset.map(encode_labels)

test_dataset = test_dataset.map(encode_labels)

print("Category labels encoded successfully!")

print("Training columns:", train_dataset.column_names)
print("Validation columns:", val_dataset.column_names)
print("Testing columns:", test_dataset.column_names)

# ==========================================================
# 3. LOAD TOKENIZER
# ==========================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

print("\nTokenizing datasets...")

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

# Keep only model inputs
columns = ["input_ids", "attention_mask", "labels"]

train_dataset.set_format("torch", columns=columns)
val_dataset.set_format("torch", columns=columns)
test_dataset.set_format("torch", columns=columns)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))

# ==========================================================
# 4. LOAD PRETRAINED DISTILBERT CLASSIFIER
# ==========================================================

print("\nLoading pretrained DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

print("DistilBERT model loaded successfully!")

# ==========================================================
# 5. EVALUATION METRICS
# ==========================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)

    macro_f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "f1": macro_f1
    }

# ==========================================================
# 6. TRAINING ARGUMENTS
# ==========================================================

training_args = TrainingArguments(
    output_dir="models/checkpoints",

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    learning_rate=LEARNING_RATE,
    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    save_total_limit=1,

    report_to="none",

    seed=42,

    dataloader_num_workers=0
)

# ==========================================================
# 7. INITIALIZE TRAINER
# ==========================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)

# ==========================================================
# 8. TRAIN MODEL
# ==========================================================

print("\n" + "=" * 65)
print("STARTING DISTILBERT TRAINING")
print("=" * 65)

start_time = time.perf_counter()

train_result = trainer.train()

end_time = time.perf_counter()

training_time = end_time - start_time

print("\nTraining completed successfully!")

print(f"Training time: {training_time:.2f} seconds")
print(f"Training time: {training_time / 60:.2f} minutes")

# ==========================================================
# 9. VALIDATION EVALUATION
# ==========================================================

print("\nEvaluating on validation dataset...")

validation_metrics = trainer.evaluate(
    eval_dataset=val_dataset
)

print("\nVALIDATION RESULTS")

for key, value in validation_metrics.items():
    if isinstance(value, (int, float)):
        print(f"{key}: {value:.4f}")

# ==========================================================
# 10. SAVE MODEL AND TOKENIZER
# ==========================================================

print("\nSaving fine-tuned model...")

trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))

# ==========================================================
# 11. SAVE TRAINING RESULTS
# ==========================================================

results = {
    "model": MODEL_NAME,
    "task": "category_classification",
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "training_time_seconds": training_time,
    "validation_accuracy": validation_metrics.get(
        "eval_accuracy"
    ),
    "validation_macro_f1": validation_metrics.get(
        "eval_f1"
    )
}

results_path = RESULTS_DIR / "distilbert_training_results.json"

with open(results_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 65)
print("DISTILBERT TRAINING COMPLETED")
print("=" * 65)

print("Saved model:", MODEL_DIR)
print("Saved tokenizer:", MODEL_DIR)
print("Saved results:", results_path)

print("\nNext: Evaluate on the held-out test dataset.")
