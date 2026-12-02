"""Performance degradation monitoring and incoming data batch simulation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.evaluate import evaluate_classifier
from src.models.train import configure_mlflow, load_yaml
from src.registry.model_registry import CHAMPION_ALIAS, load_model_by_alias

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def simulate_incoming_batch(
    raw_path: str | Path,
    output_path: str | Path,
    sample_size: int = 500,
    inject_drift: bool = True,
    random_state: int = 99,
) -> Path:
    """Create a simulated labeled customer batch, optionally injecting distribution shift."""
    rng = np.random.default_rng(random_state)
    df = pd.read_csv(raw_path)

    batch = df.sample(n=min(sample_size, len(df)), random_state=random_state).copy()
    batch["customerID"] = [f"SIM-{random_state}-{i:05d}" for i in range(len(batch))]
    batch["TotalCharges"] = pd.to_numeric(
        batch["TotalCharges"].astype(str).str.strip(), errors="coerce"
    ).fillna(0.0)

    if inject_drift:
        # Simulate pricing hike and concept drift (higher churn on unexpected segments)
        batch["MonthlyCharges"] = (batch["MonthlyCharges"] * 1.25).round(2)
        batch["TotalCharges"] = (batch["TotalCharges"] * 1.15).round(2)

        # Flip 25% of non-churners to churners to simulate sudden behavioral shift
        no_churn_idx = batch[batch["Churn"] == "No"].index
        flip_count = int(len(no_churn_idx) * 0.25)
        flip_indices = rng.choice(no_churn_idx, size=flip_count, replace=False)
        batch.loc[flip_indices, "Churn"] = "Yes"
        logger.info(
            "Simulated DRIFTED batch | rows=%d | flipped_to_churn=%d",
            len(batch),
            flip_count,
        )
    else:
        logger.info("Simulated CLEAN batch (no drift) | rows=%d", len(batch))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(out, index=False)
    logger.info("Saved simulated batch to %s", out)
    return out


def check_champion_performance(
    config_path: str | Path = "configs/config.yaml",
    batch_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate @champion on a new labeled batch and decide if retraining is required."""
    config = load_yaml(config_path)
    configure_mlflow(config)

    mon_cfg = config["monitoring"]
    target_col = config["data"]["target_column"]
    registered_model_name = config["mlflow"]["registered_model_name"]
    eval_batch_path = Path(batch_path or mon_cfg["incoming_batch_path"])

    if not eval_batch_path.exists():
        raise FileNotFoundError(
            f"Incoming labeled batch not found at {eval_batch_path}. "
            "Run with --simulate-drift first or supply a labeled CSV."
        )

    champ_mv, champ_pipeline = load_model_by_alias(registered_model_name, CHAMPION_ALIAS)
    if champ_mv is None or champ_pipeline is None:
        raise RuntimeError(
            f"No '@{CHAMPION_ALIAS}' model found in registry '{registered_model_name}'."
        )

    df = pd.read_csv(eval_batch_path)
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    if df[target_col].dtype == object:
        df[target_col] = df[target_col].map({"Yes": 1, "No": 0})

    X_batch = df.drop(columns=[target_col])
    y_batch = df[target_col]

    eval_output = evaluate_classifier(champ_pipeline, X_batch, y_batch)
    metrics = eval_output["metrics"]

    f1_breach = metrics["f1_score"] < mon_cfg["min_f1_threshold"]
    recall_breach = metrics["recall"] < mon_cfg["min_recall_threshold"]
    retraining_required = f1_breach or recall_breach

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "champion_version": str(champ_mv.version),
        "batch_path": str(eval_batch_path),
        "batch_samples": int(len(df)),
        "metrics": metrics,
        "thresholds": {
            "min_f1_threshold": mon_cfg["min_f1_threshold"],
            "min_recall_threshold": mon_cfg["min_recall_threshold"],
        },
        "retraining_required": retraining_required,
        "status": "DEGRADED_RETRAIN_TRIGGERED" if retraining_required else "HEALTHY",
    }

    report_path = Path(mon_cfg["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Champion Performance Monitoring Report ===")
    print(f"Champion Version    : v{champ_mv.version}")
    print(f"Batch Samples       : {len(df)}")
    print(f"Batch F1-score      : {metrics['f1_score']:.4f} (min: {mon_cfg['min_f1_threshold']:.4f})")
    print(f"Batch Recall        : {metrics['recall']:.4f} (min: {mon_cfg['min_recall_threshold']:.4f})")
    print(f"Status              : {report['status']}")
    print(f"Retraining Required : {retraining_required}")

    return report


def main() -> None:
    """CLI entry point for batch simulation and champion performance monitoring."""
    parser = argparse.ArgumentParser(description="Simulate batches and monitor champion performance.")
    parser.add_argument("--simulate-drift", action="store_true", help="Generate a drifted labeled batch.")
    parser.add_argument("--simulate-clean", action="store_true", help="Generate a clean labeled batch.")
    parser.add_argument("--check-performance", action="store_true", help="Evaluate @champion on incoming batch.")
    args = parser.parse_args()

    try:
        config = load_yaml("configs/config.yaml")
        if args.simulate_drift:
            simulate_incoming_batch(
                raw_path=config["data"]["raw_path"],
                output_path=config["monitoring"]["incoming_batch_path"],
                inject_drift=True,
            )
        if args.simulate_clean:
            simulate_incoming_batch(
                raw_path=config["data"]["raw_path"],
                output_path=config["monitoring"]["incoming_batch_path"],
                inject_drift=False,
            )
        if args.check_performance:
            check_champion_performance()
    except Exception as exc:
        logger.exception("Monitoring execution failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
