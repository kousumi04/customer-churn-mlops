"""Model training and MLflow experiment tracking for Telco Customer Churn."""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.validate_data import compute_file_hash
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


def configure_mlflow(config: dict[str, Any]) -> str:
    """Configure MLflow tracking/registry URIs and experiment (env vars override local config)."""
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"]
    )
    registry_uri = os.getenv("MLFLOW_REGISTRY_URI", tracking_uri)
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", config["mlflow"]["experiment_name"]
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)
    mlflow.set_experiment(experiment_name)
    logger.info(
        "MLflow configured | tracking_uri=%s | registry_uri=%s | experiment=%s",
        tracking_uri,
        registry_uri,
        experiment_name,
    )
    return tracking_uri


def build_model(
    model_name: str,
    params: dict[str, Any],
    y_train: pd.Series,
    random_state: int,
) -> tuple[Any, dict[str, Any]]:
    """Instantiate a classifier and return both the estimator and resolved params."""
    resolved_params = dict(params)

    if model_name == "logistic_regression":
        model = LogisticRegression(random_state=random_state, **resolved_params)
        return model, resolved_params

    if model_name == "random_forest":
        model = RandomForestClassifier(random_state=random_state, **resolved_params)
        return model, resolved_params

    if model_name == "xgboost":
        if resolved_params.get("scale_pos_weight") == "auto":
            neg_count = int((y_train == 0).sum())
            pos_count = int((y_train == 1).sum())
            resolved_params["scale_pos_weight"] = round(neg_count / pos_count, 4)
        model = XGBClassifier(random_state=random_state, **resolved_params)
        return model, resolved_params

    raise ValueError(f"Unsupported model name: {model_name}")


def train_and_track_models(
    config_path: str | Path = "configs/config.yaml",
    model_config_path: str | Path = "configs/model_config.yaml",
) -> dict[str, Any]:
    """Train all enabled models, log runs to MLflow, and return run summaries."""
    config = load_yaml(config_path)
    model_config = load_yaml(model_config_path)
    configure_mlflow(config)

    random_state = config["project"]["random_state"]
    target_col = config["data"]["target_column"]
    id_col = config["data"]["id_column"]
    raw_path = Path(config["data"]["raw_path"])

    dataset_hash = compute_file_hash(raw_path) if raw_path.exists() else "unknown"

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

        logger.info("Starting MLflow run for %s...", model_name)
        classifier, resolved_params = build_model(
            model_name, cfg["params"], y_train, random_state
        )

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(id_col=id_col)),
                ("classifier", classifier),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            pipeline.fit(X_train, y_train)
            eval_output = evaluate_classifier(pipeline, X_test, y_test)
            metrics = eval_output["metrics"]

            # Log training metadata as tags
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "dataset_sha256": dataset_hash,
                    "python_version": platform.python_version(),
                    "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )

            # Log parameters and sample counts
            mlflow.log_params(
                {
                    "model_type": model_name,
                    "random_state": random_state,
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                    **resolved_params,
                }
            )

            # Log evaluation metrics
            mlflow.log_metrics(metrics)

            # Save and log evaluation artifacts
            cm_path = save_confusion_matrix_plot(
                eval_output["confusion_matrix"],
                model_name=model_name,
                output_path=f"reports/figures/{model_name}_confusion_matrix.png",
            )
            report_path = save_classification_report(
                eval_output["classification_report"],
                output_path=f"reports/evaluation/{model_name}_classification_report.txt",
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            # Log the full Scikit-learn Pipeline with signature
            signature = infer_signature(X_train.head(5), pipeline.predict(X_train.head(5)))
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=X_train.head(3),
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            results[model_name] = {
                "run_id": run.info.run_id,
                **metrics,
            }
            logger.info(
                "Logged %s (run_id=%s) | F1=%.4f | Recall=%.4f | PR-AUC=%.4f",
                model_name,
                run.info.run_id[:8],
                metrics["f1_score"],
                metrics["recall"],
                metrics["pr_auc"],
            )

    summary_path = Path("reports/evaluation/mlflow_run_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    comparison_df = pd.DataFrame(results).T
    print("\n=== MLflow Tracked Runs (Test Set) ===")
    print(comparison_df.to_string())

    return results


def main() -> None:
    """CLI entry point for MLflow-tracked training."""
    try:
        train_and_track_models()
    except Exception as exc:
        logger.exception("MLflow training pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
