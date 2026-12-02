"""Feature engineering and Scikit-learn preprocessing pipeline for Telco Churn."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

NUMERIC_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "num_services",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "is_new_customer",
]

SERVICE_COLUMNS: list[str] = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom Scikit-learn transformer that creates domain features and drops IDs."""

    def __init__(self, id_col: str = "customerID") -> None:
        self.id_col = id_col

    def fit(self, X: pd.DataFrame, y: Any = None) -> ChurnFeatureEngineer:
        """Stateless transformer; returns self."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic feature engineering to input DataFrame."""
        df = X.copy()

        if self.id_col in df.columns:
            df = df.drop(columns=[self.id_col])

        # Ensure TotalCharges is numeric
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )

        # Domain feature 1: Historical average monthly spend
        df["avg_monthly_spend"] = df["TotalCharges"].fillna(0.0) / (df["tenure"] + 1.0)

        # Domain feature 2: Count of active add-on services
        df["num_services"] = (df[SERVICE_COLUMNS] == "Yes").sum(axis=1)

        # Domain feature 3: Early-tenure churn risk flag
        df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

        return df


def build_preprocessing_pipeline(id_col: str = "customerID") -> Pipeline:
    """Build the full leakage-free preprocessing Pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", ChurnFeatureEngineer(id_col=id_col)),
            ("column_transformer", column_transformer),
        ]
    )


if __name__ == "__main__":
    # Smoke test: verify pipeline fits on train and transforms test with zero NaNs
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df.drop(columns=["Churn"])
    X_test = test_df.drop(columns=["Churn"])

    preprocessor = build_preprocessing_pipeline()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    logger.info("X_train transformed shape: %s", X_train_transformed.shape)
    logger.info("X_test transformed shape: %s", X_test_transformed.shape)
    logger.info(
        "Any NaNs in train: %s | Any NaNs in test: %s",
        bool(np.isnan(X_train_transformed).any()),
        bool(np.isnan(X_test_transformed).any()),
    )
