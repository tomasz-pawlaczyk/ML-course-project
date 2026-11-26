"""
Metrics for the binary task "defect pattern (1) vs normal wafer (0)".
Collects every metric used in the paper in one place, so all models are compared the same way.

author: Tomasz Pawlaczyk
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             fbeta_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)


def evaluate_binary(y_true, y_pred, y_score=None):
    """y_score = predicted probability of class 1 (needed for PR AUC and ROC AUC)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if tn + fp else 0.0

    result = {
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "recall": recall,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "G-mean": np.sqrt(recall * specificity),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "PR_AUC": np.nan,
        "ROC_AUC": np.nan,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    # a constant score (e.g. "always 0") has no ranking, so the curves are undefined
    if y_score is not None and np.unique(y_score).size > 1:
        result["PR_AUC"] = average_precision_score(y_true, y_score)
        result["ROC_AUC"] = roc_auc_score(y_true, y_score)
    return result


def metrics_table(results):
    """results: {model name: dict from evaluate_binary} -> one comparison table."""
    table = pd.DataFrame(results).T
    counts = ["TP", "FN", "FP", "TN"]
    table[counts] = table[counts].astype(int)
    return table
