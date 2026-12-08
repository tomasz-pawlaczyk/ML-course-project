from pathlib import Path

import pandas as pd
from sklearn import linear_model
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


WORK_FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = WORK_FOLDER.parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "semiconductor_yield_forecasting_data.csv"
RESULTS_FOLDER = WORK_FOLDER / "results"
RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "product_type", "technology_node", "etch_tool", "litho_tool",
    "deposition_tool", "implant_tool",
]
PROCESS_FEATURES = [
    "etch_rate", "pressure", "temperature", "exposure_time", "focus_offset",
    "dose", "deposition_rate", "implant_energy", "tilt_angle",
]
INLINE_FEATURES = [
    "thickness_uniformity", "critical_dimension", "oxide_thickness",
    "resistivity", "defect_count", "defect_density",
]
ELECTRICAL_FEATURES = ["vth", "leakage_current", "resistance"]
NUMERICAL_FEATURES = PROCESS_FEATURES + INLINE_FEATURES + ELECTRICAL_FEATURES
PRODUCTION_STAGES = {
    "After processing": PROCESS_FEATURES + CATEGORICAL_FEATURES,
    "After inline measurements": PROCESS_FEATURES + INLINE_FEATURES + CATEGORICAL_FEATURES,
    "After electrical measurements": NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
}


def load_data():
    wafers = pd.read_csv(DATA_PATH)
    splits = pd.read_csv(RESULTS_FOLDER / "lot_splits.csv")

    if splits["lot_id"].duplicated().any() or set(wafers["lot_id"]) != set(splits["lot_id"]):
        raise ValueError("lot_splits.csv must contain one assignment per lot. Run 01_load_data.py.")

    data = wafers.merge(splits, on="lot_id", validate="many_to_one")
    development = data.loc[data["split"] == "development"]
    test = data.loc[data["split"] == "test"]
    if (
        development.empty or test.empty
        or development["validation_fold"].isna().any()
        or development["validation_fold"].nunique() != 4
        or test["validation_fold"].notna().any()
        or len(development) + len(test) != len(wafers)
    ):
        raise ValueError("Expected four development folds and a separate test set.")

    return development, test


def in_csv_order(data, features):
    return [column for column in data.columns if column in features]


def get_features(data, feature_set):
    features = NUMERICAL_FEATURES
    if feature_set == "numeric_and_categorical":
        features = features + CATEGORICAL_FEATURES
    return in_csv_order(data, features)


def model_configurations():
    models = {("Linear regression", "default"): linear_model.LinearRegression()}

    for alpha in (0.2, 1, 10):
        models["Ridge", f"alpha={alpha}"] = linear_model.Ridge(alpha=alpha)

    for epsilon in (1.35, 1.75, 1.9):
        models["Huber", f"epsilon={epsilon}"] = linear_model.HuberRegressor(
            alpha=0.0, epsilon=epsilon
        )

    for depth in (3, 5, 8):
        models["Regression tree", f"max_depth={depth}"] = DecisionTreeRegressor(
            max_depth=depth, random_state=RANDOM_STATE
        )

    return models


def make_model(model, features):
    categorical = [column for column in features if column in CATEGORICAL_FEATURES]
    numerical = [column for column in features if column not in CATEGORICAL_FEATURES]

    preprocessing = StandardScaler()
    if categorical:
        preprocessing = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numerical),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ]
        )

    return make_pipeline(preprocessing, clone(model))


def cross_validate_model(model, development, features):
    X = development[features]
    y = development["yield"]
    folds = development["validation_fold"]

    mse_values = []
    r2_values = []
    for fold in sorted(folds.unique()):
        train_rows = folds != fold
        val_rows = folds == fold
        pipeline = make_model(model, features)
        pipeline.fit(X.loc[train_rows], y.loc[train_rows])
        predictions = pipeline.predict(X.loc[val_rows])

        mse_values.append(mean_squared_error(y.loc[val_rows], predictions))
        r2_values.append(r2_score(y.loc[val_rows], predictions))

    return {
        "mean_mse": sum(mse_values) / len(mse_values),
        "mean_r2": sum(r2_values) / len(r2_values),
    }


def compare_models(development, feature_set, available_features=None):
    features = get_features(development, feature_set)
    if available_features is not None:
        features = [feature for feature in features if feature in available_features]

    rows = []
    for (name, configuration), model in model_configurations().items():
        rows.append({
            "model": name,
            "configuration": configuration,
            "feature_set": feature_set,
            "n_features": len(features),
            **cross_validate_model(model, development, features),
        })

    return pd.DataFrame(rows).sort_values("mean_mse")


def load_model_comparisons():
    numeric = pd.read_csv(RESULTS_FOLDER / "model_comparison_numeric.csv")
    full = pd.read_csv(RESULTS_FOLDER / "model_comparison_all_features.csv")
    return pd.concat([numeric, full], ignore_index=True)


def select_best_model(comparison):
    # Break numerical ties in favour of the smaller set of predictors.
    best_mse = comparison["mean_mse"].min()
    tied = comparison.loc[comparison["mean_mse"] <= best_mse + 1e-12]
    return tied.sort_values(["n_features", "mean_mse"]).iloc[0]
