import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor, export_text

from compare_stage_models import compare_stages
from wafer_yield import (
    RESULTS_FOLDER,
    get_features,
    load_data,
    make_model,
    model_configurations,
    select_best_model,
)


def describe_model(pipeline, features):
    preprocessing = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]
    feature_names = features
    if preprocessing != "passthrough":
        feature_names = preprocessing.get_feature_names_out().tolist()

    rules_path = RESULTS_FOLDER / "tree_rules.txt"
    if isinstance(model, DecisionTreeRegressor):
        rules = export_text(model, feature_names=feature_names, decimals=5)
        rules_path.write_text(
            "Numeric thresholds use the original dataset units.\n\n" + rules, encoding="utf-8"
        )
        importance = pd.DataFrame({
            "feature": feature_names,
            "importance": model.feature_importances_,
            "method": "tree_impurity_importance",
        })
    else:
        importance = pd.DataFrame({
            "feature": feature_names,
            "importance": abs(model.coef_),
            "coefficient": model.coef_,
            "method": "absolute_coefficient_in_model_input_units",
        })
        rules_path.unlink(missing_ok=True)
    return importance.sort_values("importance", ascending=False)


def main():
    development, test = load_data()
    comparison = compare_stages(development)
    selected = select_best_model(comparison)
    features = get_features(development, selected["feature_set"])
    model = model_configurations()[selected["model"], selected["configuration"]]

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
    importance.to_csv(RESULTS_FOLDER / "feature_importance.csv", index=False)

    print("Final test")
    print(final.round(5).to_string(index=False))
    print("\nTop features")
    print(importance.head(5).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
