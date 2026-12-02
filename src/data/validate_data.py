"""Data validation module for the IBM Telco Customer Churn dataset using Pandera."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import yaml
from pandera.errors import SchemaErrors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file for dataset versioning and lineage."""
    sha256 = hashlib.sha256()
    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def build_telco_schema() -> pa.DataFrameSchema:
    """Define the Pandera DataFrameSchema for the Telco Customer Churn dataset."""
    yes_no = ["Yes", "No"]
    internet_dependent = ["Yes", "No", "No internet service"]

    return pa.DataFrameSchema(
        columns={
            "customerID": pa.Column(str, nullable=False, unique=True),
            "gender": pa.Column(str, pa.Check.isin(["Male", "Female"]), nullable=False),
            "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
            "Partner": pa.Column(str, pa.Check.isin(yes_no), nullable=False),
            "Dependents": pa.Column(str, pa.Check.isin(yes_no), nullable=False),
            "tenure": pa.Column(int, pa.Check.ge(0), nullable=False),
            "PhoneService": pa.Column(str, pa.Check.isin(yes_no), nullable=False),
            "MultipleLines": pa.Column(
                str, pa.Check.isin(["Yes", "No", "No phone service"]), nullable=False
            ),
            "InternetService": pa.Column(
                str, pa.Check.isin(["DSL", "Fiber optic", "No"]), nullable=False
            ),
            "OnlineSecurity": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "OnlineBackup": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "DeviceProtection": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "TechSupport": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "StreamingTV": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "StreamingMovies": pa.Column(
                str, pa.Check.isin(internet_dependent), nullable=False
            ),
            "Contract": pa.Column(
                str,
                pa.Check.isin(["Month-to-month", "One year", "Two year"]),
                nullable=False,
            ),
            "PaperlessBilling": pa.Column(str, pa.Check.isin(yes_no), nullable=False),
            "PaymentMethod": pa.Column(
                str,
                pa.Check.isin(
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ]
                ),
                nullable=False,
            ),
            "MonthlyCharges": pa.Column(float, pa.Check.ge(0.0), nullable=False),
            "TotalCharges": pa.Column(
                float, pa.Check.ge(0.0), nullable=True, coerce=True
            ),
            "Churn": pa.Column(str, pa.Check.isin(yes_no), nullable=False),
        },
        strict=True,
        coerce=False,
    )


def validate_dataset(
    raw_data_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Validate raw Telco Churn CSV against the Pandera schema and write a JSON report."""
    data_path = Path(raw_data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {data_path}. "
            "Download it from Kaggle and save it as data/raw/telco_churn.csv."
        )

    logger.info("Loading raw dataset from %s", data_path)
    df = pd.read_csv(data_path)

    # Convert blank strings in TotalCharges to NaN so Pandera validates numeric values
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )

    dataset_hash = compute_file_hash(data_path)
    schema = build_telco_schema()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path),
        "dataset_sha256": dataset_hash,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_values_per_column": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
        },
        "target_distribution": (
            df["Churn"].value_counts(normalize=True).round(4).to_dict()
            if "Churn" in df.columns
            else {}
        ),
        "status": "PASSED",
        "errors": [],
    }

    try:
        schema.validate(df, lazy=True)
        logger.info(
            "Validation PASSED | rows=%d | cols=%d | sha256=%s...",
            report["row_count"],
            report["column_count"],
            dataset_hash[:12],
        )
    except SchemaErrors as exc:
        report["status"] = "FAILED"
        report["errors"] = exc.failure_cases.head(20).to_dict(orient="records")
        logger.error("Validation FAILED with %d error(s).", len(exc.failure_cases))

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    logger.info("Validation report saved to %s", out_path)

    if report["status"] == "FAILED":
        raise ValueError(
            f"Dataset validation failed. Inspect {out_path} for failure details."
        )

    return report


def main() -> None:
    """CLI entry point for data validation."""
    try:
        config = load_config()
        validate_dataset(
            raw_data_path=config["data"]["raw_path"],
            report_path=config["data"]["validation_report_path"],
        )
    except Exception as exc:
        logger.exception("Data validation pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
