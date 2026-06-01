import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))

from data_validation import validate_raw_files
from features import (
    HomeCreditDataError,
    add_application_features,
    build_bureau_features,
    build_previous_application_features,
    load_modeling_data,
)
from predict import decision


def payload() -> dict:
    return {
        "AMT_INCOME_TOTAL": 162000,
        "AMT_CREDIT": 406597.5,
        "AMT_ANNUITY": 24700.5,
        "AMT_GOODS_PRICE": 351000,
        "DAYS_BIRTH": -12005,
        "DAYS_EMPLOYED": -4542,
        "DAYS_REGISTRATION": -3648,
        "DAYS_ID_PUBLISH": -2120,
        "EXT_SOURCE_2": 0.262949,
        "EXT_SOURCE_3": 0.139376,
    }


def write_raw(raw: Path):
    pd.DataFrame(
        [
            {
                "SK_ID_CURR": 1,
                "TARGET": 0,
                "NAME_CONTRACT_TYPE": "Cash loans",
                "CODE_GENDER": "F",
                "FLAG_OWN_CAR": "N",
                "FLAG_OWN_REALTY": "Y",
                "CNT_CHILDREN": 0,
                "AMT_INCOME_TOTAL": 162000,
                "AMT_CREDIT": 406597.5,
                "AMT_ANNUITY": 24700.5,
                "AMT_GOODS_PRICE": 351000,
                "NAME_INCOME_TYPE": "Working",
                "NAME_EDUCATION_TYPE": "Secondary / secondary special",
                "NAME_FAMILY_STATUS": "Married",
                "NAME_HOUSING_TYPE": "House / apartment",
                "DAYS_BIRTH": -12005,
                "DAYS_EMPLOYED": -4542,
                "DAYS_REGISTRATION": -3648,
                "DAYS_ID_PUBLISH": -2120,
                "EXT_SOURCE_1": 0.1,
                "EXT_SOURCE_2": 0.2,
                "EXT_SOURCE_3": 0.3,
                "OBS_30_CNT_SOCIAL_CIRCLE": 1,
                "DEF_30_CNT_SOCIAL_CIRCLE": 0,
                "OBS_60_CNT_SOCIAL_CIRCLE": 1,
                "DEF_60_CNT_SOCIAL_CIRCLE": 0,
            },
            {
                "SK_ID_CURR": 2,
                "TARGET": 1,
                "NAME_CONTRACT_TYPE": "Cash loans",
                "CODE_GENDER": "M",
                "FLAG_OWN_CAR": "Y",
                "FLAG_OWN_REALTY": "N",
                "CNT_CHILDREN": 1,
                "AMT_INCOME_TOTAL": 90000,
                "AMT_CREDIT": 300000,
                "AMT_ANNUITY": 20000,
                "AMT_GOODS_PRICE": 280000,
                "NAME_INCOME_TYPE": "Working",
                "NAME_EDUCATION_TYPE": "Higher education",
                "NAME_FAMILY_STATUS": "Single / not married",
                "NAME_HOUSING_TYPE": "House / apartment",
                "DAYS_BIRTH": -9000,
                "DAYS_EMPLOYED": -100,
                "DAYS_REGISTRATION": -400,
                "DAYS_ID_PUBLISH": -900,
                "EXT_SOURCE_1": 0.2,
                "EXT_SOURCE_2": 0.3,
                "EXT_SOURCE_3": 0.4,
                "OBS_30_CNT_SOCIAL_CIRCLE": 2,
                "DEF_30_CNT_SOCIAL_CIRCLE": 1,
                "OBS_60_CNT_SOCIAL_CIRCLE": 2,
                "DEF_60_CNT_SOCIAL_CIRCLE": 1,
            },
        ]
    ).to_csv(raw / "application_train.csv", index=False)
    pd.DataFrame(
        [
            {
                "SK_ID_CURR": 1,
                "CREDIT_ACTIVE": "Active",
                "CREDIT_DAY_OVERDUE": 5,
                "AMT_CREDIT_SUM": 1000,
                "AMT_CREDIT_SUM_DEBT": 300,
                "AMT_CREDIT_SUM_OVERDUE": 20,
                "CNT_CREDIT_PROLONG": 1,
                "DAYS_CREDIT": -100,
            }
        ]
    ).to_csv(raw / "bureau.csv", index=False)
    pd.DataFrame(
        [
            {
                "SK_ID_CURR": 2,
                "NAME_CONTRACT_STATUS": "Refused",
                "AMT_CREDIT": 500,
                "AMT_APPLICATION": 700,
                "AMT_ANNUITY": 40,
                "AMT_DOWN_PAYMENT": 0,
                "DAYS_DECISION": -200,
            }
        ]
    ).to_csv(raw / "previous_application.csv", index=False)
    pd.DataFrame([{"Table": "application", "Row": "TARGET", "Description": "label"}]).to_csv(
        raw / "HomeCredit_columns_description.csv", index=False
    )


def test_application_features_include_fraud_risk_ratios():
    result = add_application_features(pd.DataFrame([payload()]))
    assert "external_score_mean" in result.columns
    assert "credit_to_income_ratio" in result.columns
    assert result["age_years"].iloc[0] > 18


def test_history_aggregations(tmp_path):
    write_raw(tmp_path)
    bureau = build_bureau_features(tmp_path)
    previous = build_previous_application_features(tmp_path)
    assert bureau.loc[0, "bureau_total_debt"] == 300
    assert previous.loc[0, "prev_refusal_rate"] == 1


def test_load_modeling_data_removes_leakage_columns(tmp_path):
    write_raw(tmp_path)
    X, y = load_modeling_data(tmp_path)
    assert y.tolist() == [0, 1]
    assert "TARGET" not in X.columns
    assert "SK_ID_CURR" not in X.columns
    assert "bureau_debt_to_credit_ratio" in X.columns


def test_validation_report(tmp_path):
    write_raw(tmp_path)
    report = validate_raw_files(tmp_path)
    assert report["files"]["application_train.csv"]["rows"] == 2
    assert report["target"]["event_rate"] == 0.5


def test_validation_fails_without_files(tmp_path):
    try:
        validate_raw_files(tmp_path)
    except HomeCreditDataError as exc:
        assert "Missing required raw files" in str(exc)
    else:
        raise AssertionError("Expected missing-file error")


def test_decision_tiers():
    assert decision(0.01, 0.2) == "APPROVE"
    assert decision(0.15, 0.2) == "REVIEW"
    assert decision(0.25, 0.2) == "DECLINE"


class TestFraudRiskAPI:
    def setup_method(self):
        from fastapi.testclient import TestClient
        from app import app

        mock_result = {
            "fraud_risk_probability": 0.12,
            "decision": "REVIEW",
            "anomaly_score": 0.34,
            "model_version": "abc123",
        }
        self.patches = [
            patch("app.predict", return_value=mock_result),
            patch("app.predict_batch", return_value=[mock_result]),
            patch("app.FraudModelRegistry.load", return_value=(MagicMock(), {"sha256": "abc123def456"})),
        ]
        for active_patch in self.patches:
            active_patch.start()
        self.client = TestClient(app)

    def teardown_method(self):
        for active_patch in self.patches:
            active_patch.stop()

    def test_root(self):
        response = self.client.get("/")
        assert response.status_code == 200
        assert "Fraud/Risk" in response.json()["service"]

    def test_predict(self):
        response = self.client.post("/v1/predict", json=payload())
        assert response.status_code == 200
        assert response.json()["decision"] == "REVIEW"

    def test_invalid_birth_date_rejected(self):
        data = payload()
        data["DAYS_BIRTH"] = 1
        response = self.client.post("/v1/predict", json=data)
        assert response.status_code == 422

    def test_batch(self):
        response = self.client.post("/v1/predict/batch", json={"applications": [payload()]})
        assert response.status_code == 200
        assert response.json()["count"] == 1
