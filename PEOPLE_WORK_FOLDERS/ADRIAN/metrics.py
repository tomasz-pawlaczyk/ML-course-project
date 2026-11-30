SCORING = [
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "matthews_corrcoef"
]


def summarize_results(results):
    summary = {}

    for metric in SCORING:
        scores = results[f"test_{metric}"]

        summary[f"{metric}_mean"] = scores.mean()
        summary[f"{metric}_std"] = scores.std()

    return summary