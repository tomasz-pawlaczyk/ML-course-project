import matplotlib.pyplot as plt

from wafer_yield import NUMERICAL_FEATURES, RESULTS_FOLDER, load_data


def main():
    development, _ = load_data()
    measurements = development[NUMERICAL_FEATURES + ["yield"]]
    summary = measurements.describe().T
    summary["pearson_correlation_with_yield"] = measurements.corr()["yield"]
    summary.to_csv(RESULTS_FOLDER / "development_summary.csv", index_label="feature")

    plt.switch_backend("Agg")
    figure, (histogram, scatter) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    yield_percent = 100 * development["yield"]

    histogram.hist(yield_percent, bins=20, color="#256970", edgecolor="white")
    histogram.set(title="Yield distribution", xlabel="Yield (%)", ylabel="Number of wafers")
    histogram.grid(axis="y", alpha=0.2)

    scatter.scatter(development["critical_dimension"], yield_percent, color="#256970", alpha=0.5, s=12)
    scatter.set(title="Yield and critical dimension", xlabel="Critical dimension", ylabel="Yield (%)")
    scatter.grid(alpha=0.2)

    n_lots = development["lot_id"].nunique()
    figure.suptitle(f"Development set ({len(development):,} wafers from {n_lots} lots)")
    figure.savefig(RESULTS_FOLDER / "yield_exploration.png", dpi=180)
    plt.close(figure)

    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
