"""End-to-end Continuous Training (CT) pipeline orchestrator."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from src.data.split_data import split_dataset
from src.data.validate_data import compute_file_hash, validate_dataset
from src.models.promote import run_champion_vs_candidate_evaluation
from src.models.train import configure_mlflow, load_yaml, train_and_track_models
from src.monitoring.monitor import check_champion_performance
from src.registry.model_registry import register_candidate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_continuous_training(
    config_path: str | Path = "configs/config.yaml",
    model_config_path: str | Path = "configs/model_config.yaml",
    check_degradation_first: bool = False,
) -> dict[str, Any]:
    """Execute the full validate -> split -> train -> register -> evaluate -> promote pipeline."""
    config = load_yaml(config_path)
    data_cfg = config["data"]
    mlflow_cfg = config["mlflow"]

    # Optional Trigger C: Performance-based retraining gate
    if check_degradation_first:
        logger.info("Step 0: Checking @champion performance on incoming labeled batch...")
        monitor_report = check_champion_performance(config_path=config_path)
        if not monitor_report["retraining_required"]:
            logger.info("Champion is healthy. Skipping retraining.")
            return {"status": "SKIPPED_CHAMPION_HEALTHY", "monitoring": monitor_report}
        logger.warning("Performance degradation detected. Proceeding with retraining...")

    # Step 1: Data Validation (Pandera)
    logger.info("Step 1/5: Validating raw dataset...")
    validate_dataset(
        raw_data_path=data_cfg["raw_path"],
        report_path=data_cfg["validation_report_path"],
    )

    # Step 2: Stratified Train / Test / Benchmark Splitting
    logger.info("Step 2/5: Splitting dataset...")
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

    # Step 3: Model Training & MLflow Experiment Tracking
    logger.info("Step 3/5: Training models and logging to MLflow...")
    run_results = train_and_track_models(
        config_path=config_path,
        model_config_path=model_config_path,
    )

    # Select the best model from THIS training batch by test F1-score
    best_model_name, best_run_info = max(
        run_results.items(), key=lambda item: item[1]["f1_score"]
    )
    logger.info(
        "Best model from current CT run: %s (F1=%.4f, Recall=%.4f, run_id=%s)",
        best_model_name,
        best_run_info["f1_score"],
        best_run_info["recall"],
        best_run_info["run_id"][:8],
    )

    # Step 4: Register Best Model as '@candidate'
    logger.info("Step 4/5: Registering best model as '@candidate'...")
    configure_mlflow(config)
    dataset_hash = compute_file_hash(Path(data_cfg["raw_path"]))
    mv = register_candidate_model(
        run_id=best_run_info["run_id"],
        registered_model_name=mlflow_cfg["registered_model_name"],
        model_type=best_model_name,
        dataset_sha256=dataset_hash,
        metrics={
            "f1_score": best_run_info["f1_score"],
            "recall": best_run_info["recall"],
            "pr_auc": best_run_info["pr_auc"],
        },
    )

    # Step 5: Champion vs. Candidate Evaluation & Conditional Promotion
    logger.info("Step 5/5: Running Champion vs. Candidate evaluation...")
    decision = run_champion_vs_candidate_evaluation(config_path=config_path)

    logger.info(
        "Continuous Training completed | candidate=v%s | decision=%s",
        mv.version,
        decision["decision"],
    )
    return {
        "status": "COMPLETED",
        "best_model": best_model_name,
        "candidate_version": str(mv.version),
        "promotion_decision": decision,
    }


def main() -> None:
    """CLI entry point for the Continuous Training pipeline."""
    parser = argparse.ArgumentParser(description="Run end-to-end Continuous Training pipeline.")
    parser.add_argument(
        "--check-degradation",
        action="store_true",
        help="Only retrain if @champion degrades on the incoming labeled batch.",
    )
    args = parser.parse_args()

    try:
        run_continuous_training(check_degradation_first=args.check_degradation)
    except Exception as exc:
        logger.exception("Continuous Training pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
