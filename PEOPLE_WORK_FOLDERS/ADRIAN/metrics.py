import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score
)

CLASSES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Random", "Scratch", "Near-full"
]

SCORING = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "matthews_corrcoef"
]


def summarize_results(results):
    summary = {}

    for metric in SCORING:
        scores = results[f"test_{metric}"]

        summary[f"{metric}_mean"] = float(np.mean(scores))
        summary[f"{metric}_std"] = float(np.std(scores))

    return summary


def evaluate_predictions(actual, predicted):
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    macro = {"labels": CLASSES, "average": "macro", "zero_division": 0}

    return {
        "metrics": {
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision_macro": float(precision_score(actual, predicted, **macro)),
            "recall_macro": float(recall_score(actual, predicted, **macro)),
            "f1_macro": float(f1_score(actual, predicted, **macro)),
            "matthews_corrcoef": float(matthews_corrcoef(actual, predicted)),
        },
        "confusion_matrix": matrix.tolist(),
    }