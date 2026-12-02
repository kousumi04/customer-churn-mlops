"""MLflow Model Registry management: registration, lineage, tags, and aliases."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.models.train import configure_mlflow, load_yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

CANDIDATE_ALIAS = "candidate"
CHAMPION_ALIAS = "champion"


def get_best_experiment_run(experiment_name: str, metric: str = "f1_score") -> pd.Series:
    """Retrieve the top-performing MLflow run from an experiment by a given metric."""
    runs_df = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{metric} DESC"],
    )
    if runs_df.empty:
        raise RuntimeError(f"No runs found in experiment '{experiment_name}'.")
    return runs_df.iloc[0]


def register_candidate_model(
    run_id: str,
    registered_model_name: str,
    model_type: str,
    dataset_sha256: str,
    metrics: dict[str, float],
) -> ModelVersion:
    """Register a tracked run's model artifact, attach metadata tags, and set 'candidate' alias."""
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"

    logger.info("Registering model from %s as '%s'...", model_uri, registered_model_name)
    mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    # Attach lineage and performance tags to this specific version
    tags = {
        "model_type": model_type,
        "dataset_sha256": dataset_sha256,
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_f1_score": str(metrics.get("f1_score", "")),
        "test_recall": str(metrics.get("recall", "")),
        "test_pr_auc": str(metrics.get("pr_auc", "")),
    }
    for key, value in tags.items():
        client.set_model_version_tag(
            name=registered_model_name,
            version=mv.version,
            key=key,
            value=value,
        )

    # Point the 'candidate' alias to this newly registered version
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=CANDIDATE_ALIAS,
        version=mv.version,
    )
    logger.info(
        "Registered %s v%s (run_id=%s) and assigned alias '@%s'.",
        registered_model_name,
        mv.version,
        run_id[:8],
        CANDIDATE_ALIAS,
    )
    return mv


def get_model_version_by_alias(
    registered_model_name: str,
    alias: str,
) -> ModelVersion | None:
    """Return the ModelVersion for an alias, or None if the model/alias does not exist."""
    client = MlflowClient()
    try:
        return client.get_model_version_by_alias(name=registered_model_name, alias=alias)
    except MlflowException:
        return None


def load_model_by_alias(
    registered_model_name: str,
    alias: str,
) -> tuple[ModelVersion | None, Any | None]:
    """Load both the ModelVersion metadata and fitted Scikit-learn Pipeline by alias."""
    mv = get_model_version_by_alias(registered_model_name, alias)
    if mv is None:
        return None, None

    model_uri = f"models:/{registered_model_name}@{alias}"
    logger.info("Loading model from %s (version=%s)...", model_uri, mv.version)
    pipeline = mlflow.sklearn.load_model(model_uri)
    return mv, pipeline


def promote_to_champion(
    registered_model_name: str,
    version: str,
    reason: str,
) -> None:
    """Assign the 'champion' alias to a verified model version and log promotion metadata."""
    client = MlflowClient()
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=CHAMPION_ALIAS,
        version=version,
    )
    client.set_model_version_tag(
        name=registered_model_name,
        version=version,
        key="promoted_to_champion_utc",
        value=datetime.now(timezone.utc).isoformat(),
    )
    client.set_model_version_tag(
        name=registered_model_name,
        version=version,
        key="promotion_reason",
        value=reason,
    )
    logger.info(
        "PROMOTED %s v%s to '@%s' | reason: %s",
        registered_model_name,
        version,
        CHAMPION_ALIAS,
        reason,
    )


def print_registry_summary(registered_model_name: str) -> None:
    """Print version history, lineage, and active aliases for a registered model."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    if not versions:
        logger.info("No registered versions found for '%s'.", registered_model_name)
        return

    rows = []
    for v in versions:
        mv_detail = client.get_model_version(registered_model_name, v.version)
        rows.append(
            {
                "version": mv_detail.version,
                "run_id": mv_detail.run_id[:8],
                "model_type": mv_detail.tags.get("model_type", "unknown"),
                "aliases": ", ".join(mv_detail.aliases) if mv_detail.aliases else "-",
                "test_f1": mv_detail.tags.get("test_f1_score", "-"),
                "test_recall": mv_detail.tags.get("test_recall", "-"),
            }
        )

    print(f"\n=== MLflow Model Registry: {registered_model_name} ===")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    """Register the best tracked run as 'candidate' and verify retrieval by alias."""
    try:
        config = load_yaml("configs/config.yaml")
        configure_mlflow(config)

        experiment_name = config["mlflow"]["experiment_name"]
        registered_model_name = config["mlflow"]["registered_model_name"]

        best_run = get_best_experiment_run(experiment_name, metric="f1_score")
        run_id = str(best_run["run_id"])
        model_type = str(best_run.get("tags.model_name", "unknown"))
        dataset_sha256 = str(best_run.get("tags.dataset_sha256", "unknown"))
        metrics = {
            "f1_score": float(best_run["metrics.f1_score"]),
            "recall": float(best_run["metrics.recall"]),
            "pr_auc": float(best_run["metrics.pr_auc"]),
        }

        register_candidate_model(
            run_id=run_id,
            registered_model_name=registered_model_name,
            model_type=model_type,
            dataset_sha256=dataset_sha256,
            metrics=metrics,
        )

        print_registry_summary(registered_model_name)

        # Verify model retrieval via the '@candidate' alias
        mv, pipeline = load_model_by_alias(registered_model_name, CANDIDATE_ALIAS)
        if mv is None or pipeline is None:
            raise RuntimeError("Failed to reload '@candidate' model from registry.")

        test_df = pd.read_csv(config["data"]["test_path"])
        X_sample = test_df.drop(columns=[config["data"]["target_column"]]).head(5)
        preds = pipeline.predict(X_sample)
        logger.info(
            "Verified '@%s' (v%s) inference on 5 test rows: %s",
            CANDIDATE_ALIAS,
            mv.version,
            preds.tolist(),
        )
    except Exception as exc:
        logger.exception("Model registration failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
