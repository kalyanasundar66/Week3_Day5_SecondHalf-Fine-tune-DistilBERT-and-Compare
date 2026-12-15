# Fine-tune DistilBERT and Compare

## Week 3 – Day 5 – Second Half – Task 1

A Support Ticket Classification project comparing a traditional Machine Learning model (TF-IDF + Logistic Regression) with a fine-tuned DistilBERT transformer model.

The objective is to evaluate both models using the same training, validation, and test datasets and compare their classification performance, training time, and inference speed.

---

## 1. Project Objectives

- Fine-tune DistilBERT for support ticket category classification.
- Use the Hugging Face Trainer API for model training.
- Evaluate both models using the same validation and test datasets.
- Compare Accuracy, Macro F1, Training Time, and Inference Time.
- Analyse the advantages of DistilBERT and the baseline model.
- Select the most suitable model for deployment.

## 2. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Joblib
- VS Code

## 3. Dataset Information

The project uses a support ticket dataset containing 600 records.

| Dataset | Samples |
|---|---:|
| Training | 420 |
| Validation | 90 |
| Testing | 90 |
| Total | 600 |

### Classification Categories

1. Account Access
2. Billing
3. Product
4. Shipping
5. Technical Support

Each dataset split contains balanced category samples.

| Category | Training | Validation | Testing |
|---|---:|---:|---:|
| Account Access | 84 | 18 | 18 |
| Billing | 84 | 18 | 18 |
| Product | 84 | 18 | 18 |
| Shipping | 84 | 18 | 18 |
| Technical Support | 84 | 18 | 18 |

## 4. Project Structure

```text
Fine-tune DistilBERT and Compare/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       └── category_label_mapping.json
│
├── models/
│   ├── baseline_models.joblib
│   ├── distilbert_category/
│   └── checkpoints/
│
├── results/
│   ├── plots/
│   └── reports/
│       ├── baseline_test_predictions.csv
│       ├── baseline_test_results.json
│       ├── distilbert_test_predictions.csv
│       ├── distilbert_test_results.json
│       ├── distilbert_training_results.json
│       └── model_comparison.md
│
├── src/
│   ├── check_dataset.py
│   ├── prepare_dataset.py
│   ├── train_distilbert.py
│   ├── evaluate_distilbert.py
│   ├── evaluate_baseline.py
│   └── benchmark_inference.py
│
├── notebooks/
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Baseline Model

The baseline model uses:

- TF-IDF Vectorizer
- Maximum Features: 10,000
- N-gram Range: (1, 2)
- Stop Words: English
- Logistic Regression
- C = 0.1
- Maximum Iterations: 2,000
- Random State: 42

The trained baseline model is stored in:

`models/baseline_models.joblib`

## 6. DistilBERT Fine-Tuning

Pretrained Model: `distilbert-base-uncased`

### Training Configuration

| Parameter | Value |
|---|---|
| Model | DistilBERT |
| Number of Classes | 5 |
| Epochs | 3 |
| Batch Size | 8 |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Maximum Token Length | 128 |
| Random Seed | 42 |
| Device | CPU |

### Training Results

| Epoch | Training Loss | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|---:|
| 1 | 1.4230 | 96.67% | 96.64% |
| 2 | 0.5698 | 100% | 100% |
| 3 | 0.2366 | 100% | 100% |

Total Training Time: Approximately 480.75 seconds (8 minutes).

The fine-tuned model and tokenizer are saved in:

`models/distilbert_category/`

## 7. Test Evaluation Results

Both models were evaluated using the same 90-ticket test dataset.

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Test Samples | 90 | 90 |
| Accuracy | 100% | 100% |
| Macro F1 | 100% | 100% |

Both models correctly classified all 90 test tickets across the five categories.

## 8. Inference Speed Benchmark

A fair inference benchmark was conducted using:

- 90 test tickets.
- 5 benchmark repetitions.
- CPU execution.
- Preprocessing and prediction included.
- Model loading time excluded.

### Benchmark Results

| Model | Average Total Time | Time per Ticket |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.1489 seconds | 1.6543 ms |
| DistilBERT | 10.4696 seconds | 116.3288 ms |

DistilBERT takes approximately 70.32 times longer per ticket than the baseline model in this CPU benchmark.

## 9. Where DistilBERT Wins

- Successfully fine-tuned a pretrained transformer model.
- Achieved 100% test accuracy and macro F1.
- Provides a foundation for experimenting with more complex language classification tasks.
- Demonstrates practical experience with Hugging Face Trainer API and transformer fine-tuning.

## 10. Where the Baseline Model Is Good Enough

- Achieved the same test accuracy and macro F1 as DistilBERT.
- Requires significantly less inference time.
- Has lower computational requirements.
- Is suitable for lightweight CPU-based deployment.
- Avoids the additional training cost of fine-tuning a transformer.

## 11. Deployment Model Selection and 5-Line Justification

**Selected Model: TF-IDF + Logistic Regression**

1. Both TF-IDF + Logistic Regression and DistilBERT achieved 100% accuracy and 100% macro F1 on the 90-ticket test dataset.
2. TF-IDF + Logistic Regression achieved an inference time of 1.65 ms per ticket, compared with 116.33 ms for DistilBERT.
3. DistilBERT required approximately 8 minutes of CPU training but did not provide an accuracy improvement over the baseline.
4. The baseline model is lightweight, faster, and more cost-effective for deployment in a CPU-based environment.
5. Therefore, TF-IDF + Logistic Regression is selected for deployment, while DistilBERT can be considered for future experiments with larger or more complex datasets.

## 12. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project

```bash
cd "Fine-tune DistilBERT and Compare"
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run Dataset Verification

```bash
python src/check_dataset.py
```

### Step 7: Prepare the Dataset

```bash
python src/prepare_dataset.py
```

### Step 8: Fine-Tune DistilBERT

```bash
python src/train_distilbert.py
```

### Step 9: Evaluate DistilBERT

```bash
python src/evaluate_distilbert.py
```

### Step 10: Evaluate the Baseline

```bash
python src/evaluate_baseline.py
```

### Step 11: Benchmark Inference Speed

```bash
python src/benchmark_inference.py
```

## 13. Limitations

- The dataset contains 600 support tickets, with 90 tickets in the test set.
- Both models achieved perfect test performance, but further evaluation on larger and more diverse real-world datasets is needed.
- Training was performed using CPU rather than GPU.
- Baseline training time was not recorded in this experiment.

## 14. Conclusion

This project successfully fine-tuned DistilBERT using the Hugging Face Trainer API and compared it with a TF-IDF + Logistic Regression baseline.

Both models achieved 100% accuracy and macro F1 on the test dataset. However, the baseline model demonstrated significantly faster inference performance.

Based on the measured accuracy, inference speed, and computational requirements, TF-IDF + Logistic Regression is selected as the preferred deployment model for this dataset.

---

**Project:** Week 3 – Day 5 – Second Half – Task 1  
**Topic:** Fine-tune DistilBERT and Compare  
**Environment:** Python, PyTorch, Hugging Face Transformers, Scikit-learn  
**Execution Device:** CPU