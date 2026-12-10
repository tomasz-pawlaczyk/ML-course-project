import pandas as pd
from sklearn.metrics import mean_squared_error

from wafer_yield import (
    PRODUCTION_STAGES,
    RESULTS_FOLDER,
    compare_models,
    load_data,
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


def compare_stages(development):
    comparisons = []
    best_models = []

    for stage, available in PRODUCTION_STAGES.items():
        numeric = compare_models(development, "numeric", available_features=available)
        mixed = compare_models(development, "numeric_and_categorical", available_features=available)
        comparison = pd.concat([numeric, mixed], ignore_index=True)
        comparison.insert(0, "stage", stage)
        comparisons.append(comparison.sort_values("mean_mse"))
        best_models.append(select_best_model(comparison))

    all_results = pd.concat(comparisons, ignore_index=True)
    best_results = pd.DataFrame(best_models).reset_index(drop=True)
    best_results["baseline_sqrt_mean_mse"] = baseline_rmse(development)

    # The fixed tree is one of the candidates already fitted at each stage.
    fixed_tree = all_results.loc[
        (all_results["model"] == "Regression tree")
        & (all_results["configuration"] == "max_depth=3")
        & (all_results["feature_set"] == "numeric"),
        ["stage", "n_features", "mean_mse", "mean_mae", "sqrt_mean_mse", "mean_r2"],
    ]
    fixed_tree.to_csv(RESULTS_FOLDER / "production_stages.csv", index=False)
    all_results.to_csv(RESULTS_FOLDER / "production_stage_comparison.csv", index=False)
    best_results.to_csv(RESULTS_FOLDER / "production_stages_best.csv", index=False)

    # The electrical stage includes all available predictors.
    full_comparison = all_results.loc[
        all_results["stage"] == "After electrical measurements"
    ].drop(columns="stage")
    numeric = full_comparison.loc[full_comparison["feature_set"] == "numeric"]
    mixed = full_comparison.loc[full_comparison["feature_set"] == "numeric_and_categorical"]
    numeric.to_csv(RESULTS_FOLDER / "model_comparison_numeric.csv", index=False)
    mixed.to_csv(RESULTS_FOLDER / "model_comparison_all_features.csv", index=False)

    print("Fixed depth-3 numeric tree by stage (development)")
    print(fixed_tree.round(5).to_string(index=False))
    print("\nBest configuration by stage (development)")
    print(best_results.round(5).to_string(index=False))
    return full_comparison


def main():
    development, _ = load_data()
    compare_stages(development)


if __name__ == "__main__":
    main()
