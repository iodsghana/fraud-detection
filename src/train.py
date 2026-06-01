"""
Train a two-stage Home Credit application fraud/risk screening model.

Stage 1 learns normal application behavior with Isolation Forest.
Stage 2 predicts the high-risk `TARGET` event with a supervised classifier.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "monitoring"
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
from data_validation import write_validation_report
from features import RAW_DATA_DIR, load_modeling_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "training.log")],
)
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TEST_SIZE = 0.20


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def best_threshold(y_true, y_prob) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f2 = (5 * precision * recall) / (4 * precision + recall + 1e-8)
    index = int(np.nanargmax(f2[:-1]))
    return float(thresholds[index]), float(f2[index])


def evaluate(model, X_test, y_test, threshold: float) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "avg_precision": round(average_precision_score(y_test, y_prob), 4),
        "brier_score": round(brier_score_loss(y_test, y_prob), 4),
        "threshold": round(threshold, 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }


def plot_evaluation(model, X_test, y_test, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[0])
    PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=axes[1])
    axes[0].set_title("ROC Curve")
    axes[1].set_title("Precision-Recall Curve")
    fig.suptitle(f"Application Fraud/Risk Evaluation - {model_name}")
    fig.tight_layout()
    fig.savefig(LOG_DIR / f"evaluation_curves_{model_name}.png", dpi=150)
    plt.close(fig)


def compute_importance(model, X_test, y_test) -> list[dict]:
    sample_size = min(5000, len(X_test))
    X_sample = X_test.sample(sample_size, random_state=RANDOM_STATE)
    y_sample = y_test.loc[X_sample.index]
    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rows = sorted(
        zip(X_sample.columns, result.importances_mean, result.importances_std),
        key=lambda item: item[1],
        reverse=True,
    )[:20]
    importance = [
        {"feature": feature, "importance_mean": round(float(mean), 6), "importance_std": round(float(std), 6)}
        for feature, mean, std in rows
    ]
    with open(LOG_DIR / "feature_importance.json", "w", encoding="utf-8") as file:
        json.dump(importance, file, indent=2)
    return importance


def write_model_card(metadata: dict, importance: list[dict]) -> Path:
    metrics = metadata["test_metrics"]
    matrix = metrics["confusion_matrix"]
    top_features = "\n".join(f"- `{row['feature']}`: {row['importance_mean']}" for row in importance[:10])
    content = f"""# Model Card: Home Credit Application Fraud/Risk Screening

## Intended Use

Screen loan applications for elevated fraud/risk review using anomaly detection and supervised high-risk event prediction.

## Dataset

- Source: Home Credit Default Risk Kaggle CSVs.
- Label: `TARGET=1` indicates payment difficulty/default risk. This is used as a high-risk proxy, not a confirmed fraud label.
- Run mode: {metadata['training_mode']}
- Rows used: {metadata['train_rows'] + metadata['test_rows']:,}
- Holdout rows: {metadata['test_rows']:,}
- Event rate: {metadata['event_rate']:.2%}

## Architecture

- Stage 1: Isolation Forest fit on `TARGET=0` applications to learn normal behavior.
- Stage 2: HistGradientBoosting classifier trained on engineered application, bureau, previous-application, and anomaly-score features.
- Decisioning: APPROVE, REVIEW, DECLINE based on the tuned F2 threshold.

## Metrics

| Metric | Value |
| --- | ---: |
| ROC-AUC | {metrics['roc_auc']} |
| Average precision | {metrics['avg_precision']} |
| Brier score | {metrics['brier_score']} |
| F2 threshold | {metrics['threshold']} |

Confusion matrix at threshold {metrics['threshold']}:

```text
[[TN={matrix[0][0]}, FP={matrix[0][1]}],
 [FN={matrix[1][0]}, TP={matrix[1][1]}]]
```

## Top Permutation Importances

{top_features}

## Governance Notes

- `TARGET` is removed before training.
- `SK_ID_CURR` is only a join key.
- Raw Kaggle CSVs and trained binaries are not committed.
- A real production fraud model would require confirmed fraud labels, fairness review, adverse-action policy, monitoring, and human review workflows.
"""
    out_path = LOG_DIR / "model_card.md"
    out_path.write_text(content, encoding="utf-8")
    return out_path


def train() -> dict:
    logger.info("Validating Home Credit raw data.")
    validation_report = write_validation_report(RAW_DATA_DIR, LOG_DIR)
    logger.info("Validation report saved to %s", validation_report)

    X, y = load_modeling_data(RAW_DATA_DIR)
    sample_rows = int(os.getenv("TRAIN_SAMPLE_ROWS", "0"))
    training_mode = "full_dataset"
    if sample_rows and sample_rows < len(X):
        sampled = X.assign(_target=y).sample(sample_rows, random_state=RANDOM_STATE)
        y = sampled.pop("_target")
        X = sampled
        training_mode = f"sampled_{sample_rows}_rows"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X_train)
    X_train_matrix = preprocessor.fit_transform(X_train)
    X_test_matrix = preprocessor.transform(X_test)

    iso = IsolationForest(
        n_estimators=250,
        contamination=max(float(y_train.mean()), 0.01),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_train_matrix[y_train.to_numpy() == 0])
    train_anomaly = -iso.score_samples(X_train_matrix)
    test_anomaly = -iso.score_samples(X_test_matrix)

    X_train_enriched = X_train.assign(anomaly_score=train_anomaly)
    X_test_enriched = X_test.assign(anomaly_score=test_anomaly)

    classifier = Pipeline(
        steps=[
            ("prep", build_preprocessor(X_train_enriched)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    learning_rate=0.05,
                    l2_regularization=0.1,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    classifier.fit(X_train_enriched, y_train)
    y_prob = classifier.predict_proba(X_test_enriched)[:, 1]
    threshold, f2 = best_threshold(y_test, y_prob)
    metrics = evaluate(classifier, X_test_enriched, y_test, threshold)
    metrics["f2_score"] = round(f2, 4)

    plot_evaluation(classifier, X_test_enriched, y_test, "hist_gradient_boosting")
    importance = compute_importance(classifier, X_test_enriched, y_test)

    artifact = {
        "raw_preprocessor": preprocessor,
        "isolation_forest": iso,
        "classifier": classifier,
        "features": list(X.columns),
        "threshold": threshold,
    }

    buffer = io.BytesIO()
    joblib.dump(artifact, buffer)
    fingerprint = hashlib.sha256(buffer.getvalue()).hexdigest()
    joblib.dump(artifact, MODEL_DIR / "fraud_model.pkl")

    metadata = {
        "dataset": "Home Credit Default Risk",
        "label_note": "TARGET is a high-risk payment-difficulty event used as a proxy, not confirmed fraud.",
        "training_mode": training_mode,
        "trained_at": datetime.utcnow().isoformat(),
        "sha256": fingerprint,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "event_rate": round(float(y.mean()), 5),
        "stage1_anomaly_auc": round(roc_auc_score(y_test, test_anomaly), 4),
        "test_metrics": metrics,
        "top_permutation_importance": importance,
        "features": list(X.columns),
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    model_card = write_model_card(metadata, importance)
    logger.info("Model card saved to %s", model_card)
    logger.info("Training complete: ROC-AUC=%s AP=%s", metrics["roc_auc"], metrics["avg_precision"])
    return metadata


if __name__ == "__main__":
    train()
