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

        summary[f"{metric}_mean"] = float(f"{scores.mean():.4f}")
        summary[f"{metric}_std"] = float(f"{scores.std():.4f}")

    return summary