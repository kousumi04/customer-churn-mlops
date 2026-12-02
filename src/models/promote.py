"""Automated Champion vs. Candidate evaluation and conditional promotion."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import os

import pandas as pd

from src.models.evaluate import evaluate_classifier
from src.models.train import configure_mlflow, load_yaml
from src.registry.model_registry import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    load_model_by_alias,
    print_registry_summary,
    promote_to_champion,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_promotion_gates(
    candidate_metrics: dict[str, float],
    champion_metrics: dict[str, float] | None,
    thresholds: dict[str, float],
) -> tuple[bool, str]:
    """Apply configurable quality gates to decide whether to promote a candidate."""
    min_f1 = thresholds["min_f1_score"]
    min_recall = thresholds["min_recall"]
    min_f1_improvement = thresholds["min_f1_improvement"]
    max_recall_regression = thresholds["max_recall_regression"]

    cand_f1 = candidate_metrics["f1_score"]
    cand_recall = candidate_metrics["recall"]

    # Gate 1: Absolute minimum F1 floor
    if cand_f1 < min_f1:
        return (
            False,
            f"Rejected: candidate F1 ({cand_f1:.4f}) is below minimum threshold ({min_f1:.4f}).",
        )

    # Gate 2: Absolute minimum Recall floor
    if cand_recall < min_recall:
        return (
            False,
            f"Rejected: candidate Recall ({cand_recall:.4f}) is below minimum threshold ({min_recall:.4f}).",
        )

    # Bootstrap case: no existing champion yet
    if champion_metrics is None:
        return (
            True,
            f"Promoted (initial champion): candidate passed minimum gates "
            f"(F1={cand_f1:.4f} >= {min_f1:.4f}, Recall={cand_recall:.4f} >= {min_recall:.4f}).",
        )

    champ_f1 = champion_metrics["f1_score"]
    champ_recall = champion_metrics["recall"]
    f1_delta = cand_f1 - champ_f1
    recall_drop = champ_recall - cand_recall

    # Gate 3: Minimum F1 improvement over existing champion
    if f1_delta < min_f1_improvement:
        return (
            False,
            f"Rejected: F1 improvement ({f1_delta:+.4f}) is below required minimum "
            f"({min_f1_improvement:+.4f}). Champion preserved.",
        )

    # Gate 4: Maximum acceptable Recall regression
    if recall_drop > max_recall_regression:
        return (
            False,
            f"Rejected: Recall regressed by {recall_drop:.4f}, exceeding max allowed "
            f"regression ({max_recall_regression:.4f}). Champion preserved.",
        )

    return (
        True,
        f"Promoted: candidate beat champion on benchmark "
        f"(F1 {champ_f1:.4f} -> {cand_f1:.4f} [{f1_delta:+.4f}], "
        f"Recall {champ_recall:.4f} -> {cand_recall:.4f}).",
    )


def run_champion_vs_candidate_evaluation(
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """Evaluate @candidate vs @champion on the fixed benchmark set and promote if eligible."""
    config = load_yaml(config_path)
    configure_mlflow(config)

    registered_model_name = os.getenv(
    "MLFLOW_REGISTERED_MODEL_NAME", config["mlflow"]["registered_model_name"]
    )
    target_col = config["data"]["target_column"]
    benchmark_path = Path(config["data"]["benchmark_path"])
    promo_cfg = config["promotion"]

    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {benchmark_path}")

    benchmark_df = pd.read_csv(benchmark_path)
    X_bench = benchmark_df.drop(columns=[target_col])
    y_bench = benchmark_df[target_col]

    # 1. Load candidate
    cand_mv, cand_pipeline = load_model_by_alias(registered_model_name, CANDIDATE_ALIAS)
    if cand_mv is None or cand_pipeline is None:
        raise RuntimeError(
            f"No '@{CANDIDATE_ALIAS}' model found in registry '{registered_model_name}'."
        )

    cand_eval = evaluate_classifier(cand_pipeline, X_bench, y_bench)
    cand_metrics = cand_eval["metrics"]

    # 2. Load existing champion (if present)
    champ_mv, champ_pipeline = load_model_by_alias(registered_model_name, CHAMPION_ALIAS)
    champ_metrics: dict[str, float] | None = None
    if champ_mv is not None and champ_pipeline is not None:
        champ_eval = evaluate_classifier(champ_pipeline, X_bench, y_bench)
        champ_metrics = champ_eval["metrics"]

    # 3. Apply promotion quality gates
    promoted, reason = evaluate_promotion_gates(
        candidate_metrics=cand_metrics,
        champion_metrics=champ_metrics,
        thresholds=promo_cfg,
    )

    # 4. Execute decision
    if promoted:
        promote_to_champion(
            registered_model_name=registered_model_name,
            version=str(cand_mv.version),
            reason=reason,
        )
    else:
        logger.warning(
            "CANDIDATE REJECTED (%s v%s) | %s",
            registered_model_name,
            cand_mv.version,
            reason,
        )

    # 5. Save structured promotion decision report
    decision_record: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "registered_model_name": registered_model_name,
        "benchmark_samples": int(len(benchmark_df)),
        "candidate_version": str(cand_mv.version),
        "candidate_run_id": cand_mv.run_id,
        "candidate_metrics": cand_metrics,
        "champion_version_before": str(champ_mv.version) if champ_mv else None,
        "champion_metrics_before": champ_metrics,
        "thresholds": {
            "min_f1_score": promo_cfg["min_f1_score"],
            "min_recall": promo_cfg["min_recall"],
            "min_f1_improvement": promo_cfg["min_f1_improvement"],
            "max_recall_regression": promo_cfg["max_recall_regression"],
        },
        "decision": "PROMOTED" if promoted else "REJECTED",
        "reason": reason,
    }

    report_path = Path(promo_cfg["decision_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(decision_record, indent=2), encoding="utf-8")
    logger.info("Promotion decision saved to %s", report_path)

    print("\n=== Champion vs. Candidate Evaluation (Benchmark Set) ===")
    print(f"Candidate (v{cand_mv.version}) : F1={cand_metrics['f1_score']:.4f} | Recall={cand_metrics['recall']:.4f} | PR-AUC={cand_metrics['pr_auc']:.4f}")
    if champ_metrics:
        print(f"Champion  (v{champ_mv.version}) : F1={champ_metrics['f1_score']:.4f} | Recall={champ_metrics['recall']:.4f} | PR-AUC={champ_metrics['pr_auc']:.4f}")
    else:
        print("Champion       : None (initial bootstrap)")
    print(f"Decision       : {decision_record['decision']}")
    print(f"Reason         : {reason}")

    print_registry_summary(registered_model_name)
    return decision_record


def main() -> None:
    """CLI entry point for Champion vs. Candidate evaluation."""
    try:
        run_champion_vs_candidate_evaluation()
    except Exception as exc:
        logger.exception("Promotion evaluation failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
