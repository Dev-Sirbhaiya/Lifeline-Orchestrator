"""
Core evaluation metrics for the Lifeline project.

This module wraps scikit‑learn's metrics into a small helper function that
returns a dictionary of the most relevant scores. It also provides a helper
to persist metrics to disk as JSON for offline analysis.
"""
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, confusion_matrix
import json


def compute_core_metrics(y_true, y_pred):
    """Compute a handful of key classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth labels.
    y_pred : array-like
        Predicted labels.

    Returns
    -------
    dict
        A dictionary containing balanced accuracy, macro F1 score, pathologic
        recall (recall on the high‑risk class 2) and the full confusion matrix.
    """
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "pathologic_recall": float(
            recall_score(y_true, y_pred, labels=[2], average="macro")
        )
        if 2 in set(y_true)
        else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save_metrics(path: str, metrics_obj: dict) -> None:
    """Persist metrics to a JSON file.

    Parameters
    ----------
    path : str
        File path where metrics should be written.
    metrics_obj : dict
        A dictionary of metrics as produced by ``compute_core_metrics``.
    """
    with open(path, "w") as f:
        json.dump(metrics_obj, f, indent=2)