
# Week 3 Day 5 Second Half – Task 1
# Fine-tune DistilBERT and Compare

## 1. Model Comparison

| Model | Accuracy | Macro F1 | Training Time | Inference Time per Ticket |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 100% | 100% | Not recorded | 1.6543 ms |
| DistilBERT | 100% | 100% | 480.75 seconds | 116.3288 ms |

Note: Baseline training time was not recorded during this experiment.

## 2. Where DistilBERT Wins

- Successfully fine-tuned a pretrained transformer model.
- Achieved perfect test accuracy and macro F1 on this dataset.
- Provides a foundation for experimenting with more complex language tasks.

## 3. Where the Baseline Is Good Enough

- Achieved the same test accuracy and macro F1 as DistilBERT.
- Requires significantly less inference time.
- Has lower computational requirements.
- Is suitable for a lightweight CPU deployment.

## 4. Inference Benchmark

- Test samples: 90
- Benchmark repetitions: 5
- Device: CPU
- Baseline: 1.6543 ms per ticket
- DistilBERT: 116.3288 ms per ticket
- DistilBERT is approximately 70.32 times slower.

Both measurements include preprocessing and prediction. Model loading time is excluded.

## 5. Deployment Decision

TF-IDF + Logistic Regression is selected for deployment because it provides the same measured test performance with substantially lower inference latency and computational cost.

## 6. Five-Line Justification

1. Both models achieved 100% accuracy and 100% macro F1 on the 90-ticket test dataset.
2. TF-IDF + Logistic Regression has a much lower inference time of 1.65 ms per ticket, compared with 116.33 ms for DistilBERT.
3. DistilBERT required approximately 8 minutes of CPU training and did not provide an accuracy improvement on this dataset.
4. The baseline model is more lightweight, faster, and more cost-effective for deployment in a CPU-based environment.
5. Therefore, TF-IDF + Logistic Regression is selected for deployment, while DistilBERT can be considered for future experiments with larger or more complex datasets.

## 7. Limitation

The test dataset contains 90 tickets. These results should not be assumed to represent performance on all real-world support tickets. Further evaluation on a larger, diverse dataset is recommended.
