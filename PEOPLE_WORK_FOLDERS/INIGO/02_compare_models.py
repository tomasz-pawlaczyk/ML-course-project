from wafer_yield import RESULTS_FOLDER, compare_models, load_data


def main():
    development, _ = load_data()
    comparison = compare_models(development, "numeric")
    comparison.to_csv(RESULTS_FOLDER / "model_comparison_numeric.csv", index=False)

    print("Development wafers:", len(development))
    print(comparison[["model", "configuration", "mean_mse", "mean_r2"]].round(5).to_string(index=False))
    print("Saved: results/model_comparison_numeric.csv")


if __name__ == "__main__":
    main()