"""
Validation report for the Home Credit fraud/risk screening project.
"""

from __future__ import annotations

import json
from pathlib import Path

from features import (
    APPLICATION_FILE,
    BUREAU_FILE,
    DICTIONARY_FILE,
    ID_COL,
    PREVIOUS_APPLICATION_FILE,
    RAW_DATA_DIR,
    TARGET,
    HomeCreditDataError,
    read_csv,
)

REQUIRED_FILES = [APPLICATION_FILE, BUREAU_FILE, PREVIOUS_APPLICATION_FILE, DICTIONARY_FILE]


def validate_raw_files(raw_dir: Path = RAW_DATA_DIR) -> dict:
    missing = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing:
        raise HomeCreditDataError(f"Missing required raw files: {missing}")

    app = read_csv(raw_dir / APPLICATION_FILE)
    bureau = read_csv(raw_dir / BUREAU_FILE)
    previous = read_csv(raw_dir / PREVIOUS_APPLICATION_FILE)
    dictionary = read_csv(raw_dir / DICTIONARY_FILE)

    required_app = {ID_COL, TARGET, "AMT_INCOME_TOTAL", "AMT_CREDIT", "DAYS_BIRTH", "EXT_SOURCE_2"}
    required_bureau = {ID_COL, "CREDIT_ACTIVE", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM_DEBT"}
    required_previous = {ID_COL, "NAME_CONTRACT_STATUS", "AMT_CREDIT", "DAYS_DECISION"}
    missing_cols = {
        APPLICATION_FILE: sorted(required_app - set(app.columns)),
        BUREAU_FILE: sorted(required_bureau - set(bureau.columns)),
        PREVIOUS_APPLICATION_FILE: sorted(required_previous - set(previous.columns)),
    }
    missing_cols = {name: cols for name, cols in missing_cols.items() if cols}
    if missing_cols:
        raise HomeCreditDataError(f"Missing required columns: {missing_cols}")

    app_ids = set(app[ID_COL])
    bureau_ids = set(bureau[ID_COL])
    previous_ids = set(previous[ID_COL])

    return {
        "dataset": "Home Credit Default Risk Kaggle CSVs",
        "label_note": "TARGET=1 is a high-risk payment-difficulty event, used here as a fraud/risk proxy.",
        "files": {
            APPLICATION_FILE: {"rows": int(len(app)), "columns": int(app.shape[1])},
            BUREAU_FILE: {"rows": int(len(bureau)), "columns": int(bureau.shape[1])},
            PREVIOUS_APPLICATION_FILE: {"rows": int(len(previous)), "columns": int(previous.shape[1])},
            DICTIONARY_FILE: {"rows": int(len(dictionary)), "columns": int(dictionary.shape[1])},
        },
        "target": {
            "event_rate": round(float(app[TARGET].mean()), 5),
            "class_counts": {str(k): int(v) for k, v in app[TARGET].value_counts().to_dict().items()},
        },
        "join_coverage": {
            "application_ids": int(len(app_ids)),
            "with_bureau_history": int(len(app_ids & bureau_ids)),
            "with_previous_application_history": int(len(app_ids & previous_ids)),
            "bureau_coverage_rate": round(len(app_ids & bureau_ids) / len(app_ids), 5),
            "previous_application_coverage_rate": round(len(app_ids & previous_ids) / len(app_ids), 5),
        },
        "missingness_top_10": app.isna().mean().sort_values(ascending=False).head(10).round(5).to_dict(),
        "leakage_guardrails": [
            "TARGET is removed before model fitting.",
            "SK_ID_CURR is used only as a join key and excluded from model features.",
            "Bureau and previous-application tables are aggregated before joining.",
            "Isolation Forest is fit on TARGET=0 rows only to learn a normal-application boundary.",
        ],
    }


def write_validation_report(raw_dir: Path = RAW_DATA_DIR, output_dir: Path | None = None) -> Path:
    output_dir = output_dir or Path(__file__).resolve().parents[1] / "monitoring"
    output_dir.mkdir(exist_ok=True)
    out_path = output_dir / "data_validation_report.json"
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(validate_raw_files(raw_dir), file, indent=2)
    return out_path


if __name__ == "__main__":
    path = write_validation_report()
    print(f"Wrote validation report to {path}")
