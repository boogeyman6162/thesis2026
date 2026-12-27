# Results to report (Google Colab run, reproduced exactly with scikit-learn 1.6.1 + xgboost 3.5.0)
Date order, AI4I 2020 "Machine failure" label, average of 5 repeats of 5-fold, 333 failures.

| Limit | Features | Recall | Accuracy | False alarm | Precision | Caught | Wrong alarms |
|---|---|---|---|---|---|---|---|
| 1% | 4 | 84.38 | 98.54 | 0.96 | 75.39 | 281.0 | 91.8 |
| 1% | 5 | 83.96 | 98.57 | 0.92 | 76.07 | 279.6 | 88.0 |
| 1% | 6 | 84.50 | 98.60 | 0.91 | 76.39 | 281.4 | 87.2 |
| 0.5% | 4 | 79.16 | 98.80 | 0.51 | 84.36 | 263.6 | 49.0 |
| 0.5% | 5 | 81.44 | 98.91 | 0.48 | 85.66 | 271.2 | 45.4 |
| 0.5% | 6 | 81.92 | 98.93 | 0.48 | 85.73 | 272.8 | 45.4 |

scikit-learn 1.10.0 puts different machines in each fold for the same seed: 1% recall was 83.72 / 84.02 / 84.38.
At 1% the order of 4 and 5 features changes with the version, so 4, 5 and 6 are practically equal there.
