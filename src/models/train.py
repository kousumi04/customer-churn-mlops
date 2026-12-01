"""Baseline model training and comparison for Telco Customer Churn."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessing_pipeline
from src.models.evaluate import (
    evaluate_classifier,
    save_classification_report,
    save_confusion_matrix_plot,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_model(
    model_name: str,
    params: dict[str, Any],
    y_train: pd.Series,
    random_state: int,
) -> Any:
    """Instantiate a classifier from configuration parameters."""
    resolved_params = dict(params)

    if model_name == "logistic_regression":
        return LogisticRegression(random_state=random_state, **resolved_params)

    if model_name == "random_forest":
        return RandomForestClassifier(random_state=random_state, **resolved_params)

    if model_name == "xgboost":
        if resolved_params.get("scale_pos_weight") == "auto":
            neg_count = int((y_train == 0).sum())
            pos_count = int((y_train == 1).sum())
            resolved_params["scale_pos_weight"] = round(neg_count / pos_count, 4)
        return XGBClassifier(random_state=random_state, **resolved_params)

    raise ValueError(f"Unsupported model name: {model_name}")


def train_and_evaluate_baselines(
    config_path: str | Path = "configs/config.yaml",
    model_config_path: str | Path = "configs/model_config.yaml",
) -> dict[str, Any]:
    """Train all enabled models, evaluate on test split, and save reports."""
    config = load_yaml(config_path)
    model_config = load_yaml(model_config_path)

    random_state = config["project"]["random_state"]
    target_col = config["data"]["target_column"]
    id_col = config["data"]["id_column"]

    train_df = pd.read_csv(config["data"]["train_path"])
    test_df = pd.read_csv(config["data"]["test_path"])

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    results: dict[str, Any] = {}

    for model_name, cfg in model_config["models"].items():
        if not cfg.get("enabled", True):
            continue

        logger.info("Training %s...", model_name)
        classifier = build_model(model_name, cfg["params"], y_train, random_state)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(id_col=id_col)),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)
        eval_output = evaluate_classifier(pipeline, X_test, y_test)

        # Save artifacts for inspection
        save_confusion_matrix_plot(
            eval_output["confusion_matrix"],
            model_name=model_name,
            output_path=f"reports/figures/{model_name}_confusion_matrix.png",
        )
        save_classification_report(
            eval_output["classification_report"],
            output_path=f"reports/evaluation/{model_name}_classification_report.txt",
        )

        results[model_name] = eval_output["metrics"]
        logger.info(
            "%s | F1=%.4f | Recall=%.4f | PR-AUC=%.4f | ROC-AUC=%.4f",
            model_name,
            eval_output["metrics"]["f1_score"],
            eval_output["metrics"]["recall"],
            eval_output["metrics"]["pr_auc"],
            eval_output["metrics"]["roc_auc"],
        )

    # Save comparison summary
    summary_path = Path("reports/evaluation/baseline_metrics.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print formatted comparison table
    comparison_df = pd.DataFrame(results).T
    print("\n=== Baseline Model Comparison (Test Set) ===")
    print(comparison_df.to_string())

    return results


def main() -> None:
    """CLI entry point for baseline training."""
    try:
        train_and_evaluate_baselines()
    except Exception as exc:
        logger.exception("Baseline training failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()