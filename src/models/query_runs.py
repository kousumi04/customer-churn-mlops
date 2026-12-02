"""Query past MLflow experiments and reproduce a tracked run."""

from __future__ import annotations

import logging
import sys

import mlflow
import mlflow.sklearn
import pandas as pd

from src.models.train import configure_mlflow, load_yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """List tracked runs and verify reproducibility of the best model artifact."""
    try:
        config = load_yaml("configs/config.yaml")
        configure_mlflow(config)
        experiment_name = config["mlflow"]["experiment_name"]

        runs_df = mlflow.search_runs(
            experiment_names=[experiment_name],
            order_by=["metrics.f1_score DESC"],
        )

        if runs_df.empty:
            logger.warning("No runs found for experiment '%s'.", experiment_name)
            return

        display_cols = [
            "run_id",
            "tags.mlflow.runName",
            "metrics.f1_score",
            "metrics.recall",
            "metrics.pr_auc",
            "metrics.roc_auc",
        ]
        available_cols = [c for c in display_cols if c in runs_df.columns]
        print("\n=== Ranked MLflow Runs ===")
        print(runs_df[available_cols].to_string(index=False))

        # Reproduce predictions from the top-ranked run
        best_run_id = runs_df.iloc[0]["run_id"]
        best_model_name = runs_df.iloc[0].get("tags.mlflow.runName", "unknown")
        model_uri = f"runs:/{best_run_id}/model"

        logger.info("Loading best model (%s) from %s", best_model_name, model_uri)
        loaded_pipeline = mlflow.sklearn.load_model(model_uri)

        test_df = pd.read_csv(config["data"]["test_path"])
        X_sample = test_df.drop(columns=[config["data"]["target_column"]]).head(5)
        preds = loaded_pipeline.predict(X_sample)
        logger.info("Reproduced sample predictions for first 5 test rows: %s", preds.tolist())
    except Exception as exc:
        logger.exception("Failed to query MLflow runs: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
