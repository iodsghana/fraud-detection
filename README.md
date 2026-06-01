# Home Credit Application Fraud/Risk API

Production-style resume project for suspicious loan-application screening. It uses the Home Credit Default Risk Kaggle CSVs, engineers application, bureau, and previous-application features, trains a two-stage anomaly plus supervised model, and exposes scoring through FastAPI.

## Important Label Note

Home Credit does not provide confirmed fraud labels. The project uses `TARGET=1` as a high-risk payment-difficulty event and treats it as a fraud/risk proxy for portfolio engineering. This is intentional and documented because production fraud systems require verified fraud outcomes.

## Portfolio Case Study

**Business problem:** route suspicious or high-risk loan applications into APPROVE, REVIEW, or DECLINE decisions before underwriting.

**ML challenge:** the event rate is only about 8%, so accuracy is misleading. The project reports ROC-AUC, average precision, Brier score, F2 threshold behavior, anomaly scores, and permutation importance.

**Engineering objective:** demonstrate production ML habits: data validation, leakage controls, multi-table joins, anomaly detection, supervised ranking, explainability artifacts, model metadata, API contracts, Docker, CI, and tests.

## Dataset

Use the same Kaggle CSVs as the credit-risk project:

- `application_train.csv`: 307,511 applications with `TARGET`.
- `bureau.csv`: external credit bureau history joined on `SK_ID_CURR`.
- `previous_application.csv`: prior Home Credit application history joined on `SK_ID_CURR`.
- `HomeCredit_columns_description.csv`: data dictionary for feature interpretation.

Place them in `data/raw/`:

```text
data/raw/application_train.csv
data/raw/bureau.csv
data/raw/previous_application.csv
data/raw/HomeCredit_columns_description.csv
```

The raw CSV files are ignored by git because they are large.

## Architecture

```text
Raw Home Credit CSVs
  -> validation and leakage checks
  -> application + bureau + previous-application feature engineering
  -> Stage 1: Isolation Forest anomaly score fit on TARGET=0 applications
  -> Stage 2: HistGradientBoosting supervised classifier
  -> FastAPI APPROVE / REVIEW / DECLINE scoring
```

## Current Validation Snapshot

The local Kaggle files used during development contain:

| Check | Value |
| --- | ---: |
| Application rows | 307,511 |
| Bureau rows | 1,716,428 |
| Previous application rows | 1,670,214 |
| High-risk event rate | 8.07% |

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/data_validation.py
$env:TRAIN_SAMPLE_ROWS=20000
python src/train.py
uvicorn api.app:app --reload
```

API docs: `http://127.0.0.1:8000/docs`

## Example Request

```bash
curl -X POST http://localhost:8000/v1/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"AMT_INCOME_TOTAL\":162000,\"AMT_CREDIT\":406597.5,\"AMT_ANNUITY\":24700.5,\"AMT_GOODS_PRICE\":351000,\"DAYS_BIRTH\":-12005,\"DAYS_EMPLOYED\":-4542,\"DAYS_REGISTRATION\":-3648,\"DAYS_ID_PUBLISH\":-2120,\"EXT_SOURCE_2\":0.262949,\"EXT_SOURCE_3\":0.139376}"
```

Response:

```json
{
  "request_id": "generated-uuid",
  "fraud_risk_probability": 0.12,
  "decision": "REVIEW",
  "anomaly_score": 0.34,
  "model_version": "abc123def456",
  "latency_ms": 5.2
}
```

## Generated Artifacts

Training produces:

- `monitoring/data_validation_report.json`
- `monitoring/evaluation_curves_hist_gradient_boosting.png`
- `monitoring/feature_importance.json`
- `monitoring/model_card.md`
- `models/fraud_model.pkl`
- `models/model_metadata.json`

Model binaries and raw data are ignored by git; small reporting artifacts can be committed for reviewers.

## Governance

- `TARGET` is removed before model fitting.
- `SK_ID_CURR` is used only as a join key.
- Isolation Forest is fit only on `TARGET=0` rows to learn a normal-application boundary.
- The API returns model scores; real lending or fraud decisions require compliance, fairness, adverse-action policy, and human review.

## Tests

```bash
pytest tests/ -v
```

## Author

Isaac Asiedu  
Founder & CEO, Institute of Data Science (IODS) | Data Scientist & Mathematician
