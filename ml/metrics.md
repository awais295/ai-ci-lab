# AI Model Performance Comparison

## Model Evaluation Results

| Feature set         | Model               | Precision | Recall | False alarm rate |
| ------------------- | ------------------- | --------: | -----: | ---------------: |
| Original 3 features | Logistic Regression |     0.562 |  0.491 |            0.221 |
| Original 3 features | Random Forest       |     0.582 |  0.582 |            0.242 |
| Enhanced 5 features | Logistic Regression |     0.562 |  0.491 |            0.221 |
| Enhanced 5 features | Random Forest       |     0.564 |  0.564 |            0.253 |

## Selected Model

Original 3-feature Random Forest.

### Reason for Selection

- Highest precision: 0.582
- Highest recall: 0.582
- False alarm rate: 0.242
- It performed better than the enhanced 5-feature Random Forest on this dataset.
