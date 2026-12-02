"""Reusable model evaluation and artifact generation for Telco Customer Churn."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def evaluate_classifier(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Evaluate a fitted classification pipeline and return all required metrics."""
    y_pred = pipeline.predict(X_eval)
    y_prob = pipeline.predict_proba(X_eval)[:, 1]

    cm = confusion_matrix(y_eval, y_pred)
    report_text = classification_report(
        y_eval, y_pred, target_names=["No Churn", "Churn"], digits=4
    )

    metrics = {
        "accuracy": float(round(accuracy_score(y_eval, y_pred), 4)),
        "precision": float(round(precision_score(y_eval, y_pred, zero_division=0), 4)),
        "recall": float(round(recall_score(y_eval, y_pred, zero_division=0), 4)),
        "f1_score": float(round(f1_score(y_eval, y_pred, zero_division=0), 4)),
        "roc_auc": float(round(roc_auc_score(y_eval, y_prob), 4)),
        "pr_auc": float(round(average_precision_score(y_eval, y_prob), 4)),
    }

    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_text,
    }


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    model_name: str,
    output_path: str | Path,
) -> Path:
    """Render and save a confusion matrix PNG figure."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm),
        display_labels=["No Churn", "Churn"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    logger.info("Saved confusion matrix plot to %s", out_path)
    return out_path


def save_classification_report(
    report_text: str,
    output_path: str | Path,
) -> Path:
    """Save text classification report to disk."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")
    logger.info("Saved classification report to %s", out_path)
    return out_path
