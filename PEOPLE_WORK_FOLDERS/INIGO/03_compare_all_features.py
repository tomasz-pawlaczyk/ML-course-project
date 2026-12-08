import pandas as pd

from wafer_yield import RESULTS_FOLDER, compare_models, load_data


def main():
    development, _ = load_data()
    numeric = pd.read_csv(RESULTS_FOLDER / "model_comparison_numeric.csv")
    comparison = compare_models(development, "numeric_and_categorical")
    comparison.to_csv(RESULTS_FOLDER / "model_comparison_all_features.csv", index=False)

    print("Best result with numeric predictors")
    print(numeric[["model", "configuration", "mean_mse", "mean_r2"]].head(1).round(5).to_string(index=False))
    print("\nNumeric and categorical predictors")
    print(comparison[["model", "configuration", "mean_mse", "mean_r2"]].round(5).to_string(index=False))
    print("Saved: results/model_comparison_all_features.csv")


if __name__ == "__main__":
    main()