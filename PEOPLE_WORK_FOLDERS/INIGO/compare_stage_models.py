import pandas as pd
from sklearn.metrics import mean_squared_error

from wafer_yield import (
    PRODUCTION_STAGES,
    RESULTS_FOLDER,
    compare_models,
    load_data,
    load_model_comparisons,
    select_best_model,
)


def baseline_rmse(development):
    yield_values = development["yield"]
    folds = development["validation_fold"]
    mse_values = []

    for fold in sorted(folds.unique()):
        train_mean = yield_values[folds != fold].mean()
        validation_yield = yield_values[folds == fold]
        predictions = [train_mean] * len(validation_yield)
        mse_values.append(mean_squared_error(validation_yield, predictions))

    return (sum(mse_values) / len(mse_values)) ** 0.5


def main():
    development, _ = load_data()
    full_comparison = load_model_comparisons()
    comparisons = []
    best_models = []

    for stage, available in PRODUCTION_STAGES.items():
        if stage == "After electrical measurements":
            comparison = full_comparison.copy()
        else:
            comparison = pd.concat(
                [
                    compare_models(development, feature_set, available_features=available)
                    for feature_set in ("numeric", "numeric_and_categorical")
                ],
                ignore_index=True,
            )

        comparison.insert(0, "stage", stage)
        comparison["sqrt_mean_mse"] = comparison["mean_mse"] ** 0.5
        comparisons.append(comparison.sort_values("mean_mse"))
        best_models.append(select_best_model(comparison))

    all_results = pd.concat(comparisons, ignore_index=True)
    best_results = pd.DataFrame(best_models).reset_index(drop=True)
    best_results["baseline_sqrt_mean_mse"] = baseline_rmse(development)
    all_results.to_csv(RESULTS_FOLDER / "production_stage_comparison.csv", index=False)
    best_results.to_csv(RESULTS_FOLDER / "production_stages_best.csv", index=False)
    print(best_results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
