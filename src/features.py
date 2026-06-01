"""
Home Credit application fraud/risk feature engineering.

This project uses the same Home Credit CSVs as the credit-risk project, but
frames the service as application risk screening: anomaly detection plus a
supervised model for the `TARGET` high-risk event.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT / "data" / "raw"

APPLICATION_FILE = "application_train.csv"
BUREAU_FILE = "bureau.csv"
PREVIOUS_APPLICATION_FILE = "previous_application.csv"
DICTIONARY_FILE = "HomeCredit_columns_description.csv"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"

APPLICATION_FEATURES = [
    ID_COL,
    TARGET,
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "CNT_CHILDREN",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "OCCUPATION_TYPE",
    "CNT_FAM_MEMBERS",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_DAY",
    "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
]


class HomeCreditDataError(ValueError):
    """Raised when required Home Credit files or columns are unavailable."""


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise HomeCreditDataError(f"Missing {path.name}. Put the Kaggle CSVs in {path.parent}.")
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)


def add_application_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    optional_defaults = {
        "EXT_SOURCE_1": np.nan,
        "EXT_SOURCE_2": np.nan,
        "EXT_SOURCE_3": np.nan,
        "OBS_30_CNT_SOCIAL_CIRCLE": np.nan,
        "DEF_30_CNT_SOCIAL_CIRCLE": np.nan,
        "OBS_60_CNT_SOCIAL_CIRCLE": np.nan,
        "DEF_60_CNT_SOCIAL_CIRCLE": np.nan,
        "DAYS_REGISTRATION": np.nan,
        "DAYS_ID_PUBLISH": np.nan,
    }
    for col, default in optional_defaults.items():
        if col not in df.columns:
            df[col] = default

    numeric_cols = [
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_REGISTRATION",
        "DAYS_ID_PUBLISH",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["age_years"] = (-df["DAYS_BIRTH"] / 365.25).clip(18, 100)
    df["employment_years"] = (-df["DAYS_EMPLOYED"].replace(365243, np.nan) / 365.25).clip(0, 60)
    df["registration_years"] = (-df["DAYS_REGISTRATION"] / 365.25).clip(0, 80)
    df["id_age_years"] = (-df["DAYS_ID_PUBLISH"] / 365.25).clip(0, 30)
    df["credit_to_income_ratio"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace({0: np.nan})
    df["annuity_to_income_ratio"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace({0: np.nan})
    df["goods_to_credit_ratio"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"].replace({0: np.nan})
    df["external_score_mean"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
    df["external_score_min"] = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].min(axis=1)
    df["social_default_rate_30"] = df["DEF_30_CNT_SOCIAL_CIRCLE"] / df["OBS_30_CNT_SOCIAL_CIRCLE"].replace({0: np.nan})
    df["social_default_rate_60"] = df["DEF_60_CNT_SOCIAL_CIRCLE"] / df["OBS_60_CNT_SOCIAL_CIRCLE"].replace({0: np.nan})
    return df


def build_bureau_features(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    path = raw_dir / BUREAU_FILE
    if not path.exists():
        logger.warning("bureau.csv missing; continuing without bureau aggregates.")
        return pd.DataFrame(columns=[ID_COL])

    bureau = read_csv(path)
    grouped = bureau.groupby(ID_COL)
    features = pd.DataFrame(index=grouped.size().index)
    features["bureau_credit_count"] = grouped.size()
    features["bureau_active_count"] = grouped["CREDIT_ACTIVE"].apply(lambda s: (s == "Active").sum())
    features["bureau_closed_count"] = grouped["CREDIT_ACTIVE"].apply(lambda s: (s == "Closed").sum())
    features["bureau_overdue_days_max"] = grouped["CREDIT_DAY_OVERDUE"].max()
    features["bureau_overdue_days_sum"] = grouped["CREDIT_DAY_OVERDUE"].sum()
    features["bureau_total_credit"] = grouped["AMT_CREDIT_SUM"].sum()
    features["bureau_total_debt"] = grouped["AMT_CREDIT_SUM_DEBT"].sum()
    features["bureau_total_overdue"] = grouped["AMT_CREDIT_SUM_OVERDUE"].sum()
    features["bureau_prolongations"] = grouped["CNT_CREDIT_PROLONG"].sum()
    features["bureau_recent_credit_days_mean"] = grouped["DAYS_CREDIT"].mean()
    features["bureau_debt_to_credit_ratio"] = (
        features["bureau_total_debt"] / features["bureau_total_credit"].replace({0: np.nan})
    )
    return features.reset_index()


def build_previous_application_features(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    path = raw_dir / PREVIOUS_APPLICATION_FILE
    if not path.exists():
        logger.warning("previous_application.csv missing; continuing without prior-application aggregates.")
        return pd.DataFrame(columns=[ID_COL])

    previous = read_csv(path)
    grouped = previous.groupby(ID_COL)
    features = pd.DataFrame(index=grouped.size().index)
    features["prev_application_count"] = grouped.size()
    features["prev_approved_count"] = grouped["NAME_CONTRACT_STATUS"].apply(lambda s: (s == "Approved").sum())
    features["prev_refused_count"] = grouped["NAME_CONTRACT_STATUS"].apply(lambda s: (s == "Refused").sum())
    features["prev_canceled_count"] = grouped["NAME_CONTRACT_STATUS"].apply(lambda s: (s == "Canceled").sum())
    features["prev_credit_total"] = grouped["AMT_CREDIT"].sum()
    features["prev_application_total"] = grouped["AMT_APPLICATION"].sum()
    features["prev_annuity_mean"] = grouped["AMT_ANNUITY"].mean()
    features["prev_down_payment_mean"] = grouped["AMT_DOWN_PAYMENT"].mean()
    features["prev_decision_days_mean"] = grouped["DAYS_DECISION"].mean()
    features["prev_refusal_rate"] = (
        features["prev_refused_count"] / features["prev_application_count"].replace({0: np.nan})
    )
    return features.reset_index()


def load_modeling_data(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.Series]:
    app = read_csv(raw_dir / APPLICATION_FILE, usecols=lambda col: col in APPLICATION_FEATURES)
    missing = {ID_COL, TARGET} - set(app.columns)
    if missing:
        raise HomeCreditDataError(f"{APPLICATION_FILE} missing required columns: {sorted(missing)}")

    df = add_application_features(app)
    df = df.merge(build_bureau_features(raw_dir), on=ID_COL, how="left")
    df = df.merge(build_previous_application_features(raw_dir), on=ID_COL, how="left")
    df = df.replace([np.inf, -np.inf], np.nan)

    y = df.pop(TARGET).astype(int)
    X = df.drop(columns=[ID_COL])
    return X, y


def align_to_training_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df.reindex(columns=features)
