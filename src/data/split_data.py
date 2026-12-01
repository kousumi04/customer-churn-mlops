"""Stratified train/test/benchmark data splitting for Telco Customer Churn."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def split_dataset(
    raw_path: str | Path,
    train_path: str | Path,
    test_path: str | Path,
    benchmark_path: str | Path,
    target_col: str = "Churn",
    test_size: float = 0.15,
    benchmark_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split raw dataset into stratified train, test, and fixed benchmark sets."""
    df = pd.read_csv(raw_path)

    # Coerce blank TotalCharges strings to NaN (imputed later inside Pipeline)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )

    # Encode target column to binary integers
    df[target_col] = df[target_col].map({"Yes": 1, "No": 0})
    if df[target_col].isna().any():
        raise ValueError(f"Unexpected values found in target column '{target_col}'.")

    # Step 1: Carve out the fixed benchmark set
    train_val_df, benchmark_df = train_test_split(
        df,
        test_size=benchmark_size,
        stratify=df[target_col],
        random_state=random_state,
    )

    # Step 2: Split remaining data into train and test
    relative_test_size = test_size / (1.0 - benchmark_size)
    train_df, test_df = train_test_split(
        train_val_df,
        test_size=relative_test_size,
        stratify=train_val_df[target_col],
        random_state=random_state,
    )

    # Save splits
    for path, split_df, name in [
        (Path(train_path), train_df, "train"),
        (Path(test_path), test_df, "test"),
        (Path(benchmark_path), benchmark_df, "benchmark"),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(path, index=False)
        churn_rate = split_df[target_col].mean()
        logger.info(
            "Saved %s split to %s | rows=%d | churn_rate=%.4f",
            name,
            path,
            len(split_df),
            churn_rate,
        )

    return train_df, test_df, benchmark_df


def main() -> None:
    """CLI entry point for data splitting."""
    try:
        config = load_config()
        data_cfg = config["data"]
        split_dataset(
            raw_path=data_cfg["raw_path"],
            train_path=data_cfg["train_path"],
            test_path=data_cfg["test_path"],
            benchmark_path=data_cfg["benchmark_path"],
            target_col=data_cfg["target_column"],
            test_size=data_cfg["test_size"],
            benchmark_size=data_cfg["benchmark_size"],
            random_state=config["project"]["random_state"],
        )
    except Exception as exc:
        logger.exception("Data splitting failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
    