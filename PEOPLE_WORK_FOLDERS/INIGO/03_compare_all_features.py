from wafer_yield import RESULTS_FOLDER, compare_models, load_data


def main():
    development, _ = load_data()
    comparison = compare_models(development, "numeric_and_categorical")
    comparison.to_csv(RESULTS_FOLDER / "model_comparison_all_features.csv", index=False)

    print("Development results with numeric and categorical predictors")
    print(comparison.round(5).to_string(index=False))
    print("Saved: results/model_comparison_all_features.csv")


if __name__ == "__main__":
    main()
