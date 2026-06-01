# Model Card: Home Credit Application Fraud/Risk Screening

## Intended Use

Screen loan applications for elevated fraud/risk review using anomaly detection and supervised high-risk event prediction.

## Dataset

- Source: Home Credit Default Risk Kaggle CSVs.
- Label: `TARGET=1` indicates payment difficulty/default risk. This is used as a high-risk proxy, not a confirmed fraud label.
- Run mode: sampled_20000_rows
- Rows used: 20,000
- Holdout rows: 4,000
- Event rate: 8.23%

## Architecture

- Stage 1: Isolation Forest fit on `TARGET=0` applications to learn normal behavior.
- Stage 2: HistGradientBoosting classifier trained on engineered application, bureau, previous-application, and anomaly-score features.
- Decisioning: APPROVE, REVIEW, DECLINE based on the tuned F2 threshold.

## Metrics

| Metric | Value |
| --- | ---: |
| ROC-AUC | 0.7142 |
| Average precision | 0.2103 |
| Brier score | 0.1704 |
| F2 threshold | 0.4879 |

Confusion matrix at threshold 0.4879:

```text
[[TN=2762, FP=909],
 [FN=136, TP=193]]
```

## Top Permutation Importances

- `external_score_mean`: 0.102672
- `DAYS_BIRTH`: 0.005771
- `EXT_SOURCE_3`: 0.005219
- `goods_to_credit_ratio`: 0.004172
- `CODE_GENDER`: 0.003624
- `bureau_recent_credit_days_mean`: 0.003577
- `prev_decision_days_mean`: 0.003007
- `NAME_EDUCATION_TYPE`: 0.002614
- `EXT_SOURCE_2`: 0.002091
- `AMT_ANNUITY`: 0.002026

## Governance Notes

- `TARGET` is removed before training.
- `SK_ID_CURR` is only a join key.
- Raw Kaggle CSVs and trained binaries are not committed.
- A real production fraud model would require confirmed fraud labels, fairness review, adverse-action policy, monitoring, and human review workflows.
