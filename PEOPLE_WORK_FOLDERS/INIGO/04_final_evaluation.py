import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import export_text

from wafer_yield import (
    CATEGORICAL_FEATURES,
    PRODUCTION_STAGES,
    RESULTS_FOLDER,
    cross_validate_model,
    get_features,
    in_csv_order,
    load_data,
    load_model_comparisons,
    make_model,
    model_configurations,
    select_best_model,
)


def compare_production_stages(model, development, features):
    rows = []
    for stage, available in PRODUCTION_STAGES.items():
        stage_features = in_csv_order(development, set(features) & set(available))
        metrics = cross_validate_model(model, development, stage_features)
        rows.append({
            "stage": stage,
            "n_features": len(stage_features),
            **metrics,
            "sqrt_mean_mse": metrics["mean_mse"] ** 0.5,
        })

    return pd.DataFrame(rows)


def describe_model(pipeline, features):
    preprocessing = pipeline.steps[0][1]
    model = pipeline.steps[-1][1]
    categorical = [column for column in features if column in CATEGORICAL_FEATURES]
    source_features = [column for column in features if column not in CATEGORICAL_FEATURES]

    if categorical:
        encoder = preprocessing.named_transformers_["cat"]
        for name, categories in zip(categorical, encoder.categories_):
            source_features.extend([name] * len(categories))

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
        method = "tree_impurity_importance"
        tree_rules = export_text(
            model, feature_names=preprocessing.get_feature_names_out().tolist()
        )
        rules_text = "Numeric thresholds in the rules are standardized.\n"
        if not categorical and model.tree_.feature[0] >= 0:
            root_feature = model.tree_.feature[0]
            raw_threshold = (
                model.tree_.threshold[0] * preprocessing.scale_[root_feature]
                + preprocessing.mean_[root_feature]
            )
            rules_text += f"First split in original units: {features[root_feature]} <= {raw_threshold:.6g}\n"
        (RESULTS_FOLDER / "tree_rules.txt").write_text(rules_text + "\n" + tree_rules, encoding="utf-8")
    else:
        values = abs(model.coef_)
        method = "absolute_coefficient"

    importance = pd.DataFrame({"feature": source_features, "importance": values})
    importance = importance.groupby("feature", as_index=False)["importance"].sum()
    importance["method"] = method
    return importance.sort_values("importance", ascending=False)


def main():
    development, test = load_data()
    selected = select_best_model(load_model_comparisons())
    features = get_features(development, selected["feature_set"])
    model = model_configurations()[selected["model"], selected["configuration"]]

    stages = compare_production_stages(model, development, features)
    pipeline = make_model(model, features)
    pipeline.fit(development[features], development["yield"])
    importance = describe_model(pipeline, features)

    predictions = pipeline.predict(test[features])
    y_test = test["yield"]
    mse = mean_squared_error(y_test, predictions)

    final = pd.DataFrame([{
        "model": selected["model"],
        "configuration": selected["configuration"],
        "feature_set": selected["feature_set"],
        "n_features": len(features),
        "n_test_lots": test["lot_id"].nunique(),
        "n_test_wafers": len(test),
        "cv_mse": selected["mean_mse"],
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }])

    final.to_csv(RESULTS_FOLDER / "final_test.csv", index=False)
    stages.to_csv(RESULTS_FOLDER / "production_stages.csv", index=False)
    importance.to_csv(RESULTS_FOLDER / "feature_importance.csv", index=False)

    print("Final test")
    print(final.round(5).to_string(index=False))
    print("\nProduction stages (cross-validation)")
    print(stages.round(5).to_string(index=False))
    print("\nTop features")
    print(importance.head(5).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
