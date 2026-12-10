from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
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
    columns = (
        ["lot_id", "wafer_id", "process_date", "yield"]
        + NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )
    missing_columns = set(columns) - set(wafers.columns)
    if missing_columns:
        raise ValueError(f"Missing wafer columns: {sorted(missing_columns)}")
    wafer_key = ["lot_id", "wafer_id"]
    if wafers[wafer_key].isna().any().any() or wafers.duplicated(wafer_key).any():
        raise ValueError("Each wafer must have a unique (lot_id, wafer_id) pair.")
    lot_sizes = wafers.groupby("lot_id").size()
    if len(lot_sizes) != 50 or not lot_sizes.eq(25).all():
        raise ValueError("Expected 50 lots with 25 wafers per lot.")

    split_path = RESULTS_FOLDER / "lot_splits.csv"
    if not split_path.is_file():
        raise FileNotFoundError("Restore the project's original results/lot_splits.csv.")
    splits = pd.read_csv(split_path)
    if splits["lot_id"].duplicated().any() or set(splits["lot_id"]) != set(lot_sizes.index):
        raise ValueError("lot_splits.csv must contain exactly one assignment per lot.")

    data = wafers.merge(splits, on="lot_id", validate="many_to_one")
    development = data.loc[data["split"] == "development"]
    test = data.loc[data["split"] == "test"]
    fold_sizes = development.groupby("validation_fold")["lot_id"].nunique().to_dict()
    if fold_sizes != {1: 10, 2: 10, 3: 10, 4: 10}:
        raise ValueError("Expected 10 development lots in each of folds 1 to 4.")
    if len(test) != 250 or test["validation_fold"].notna().any():
        raise ValueError("Expected 10 separate test lots without a validation fold.")
    return development, test


def get_features(data, feature_set):
    feature_sets = {
        "numeric": NUMERICAL_FEATURES,
        "numeric_and_categorical": NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
    }
    features = feature_sets[feature_set]
    return [column for column in data.columns if column in features]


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

    # Keep tree thresholds in the original measurement units.
    numeric_step = "passthrough" if isinstance(model, DecisionTreeRegressor) else StandardScaler()
    preprocessing = numeric_step
    if categorical:
        preprocessing = ColumnTransformer(
            transformers=[
                ("num", numeric_step, numerical),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ],
            verbose_feature_names_out=False,
        )

    return Pipeline([("preprocessing", preprocessing), ("model", clone(model))])


def cross_validate_model(model, development, features):
    X = development[features]
    y = development["yield"]
    folds = development["validation_fold"]

    mse_values = []
    mae_values = []
    r2_values = []
    for fold in sorted(folds.unique()):
        train_rows = folds != fold
        val_rows = folds == fold
        pipeline = make_model(model, features)
        pipeline.fit(X.loc[train_rows], y.loc[train_rows])
        predictions = pipeline.predict(X.loc[val_rows])

        mse_values.append(mean_squared_error(y.loc[val_rows], predictions))
        mae_values.append(mean_absolute_error(y.loc[val_rows], predictions))
        r2_values.append(r2_score(y.loc[val_rows], predictions))

    mean_mse = np.mean(mse_values)
    return {
        "mean_mse": mean_mse,
        "mean_mae": np.mean(mae_values),
        "sqrt_mean_mse": np.sqrt(mean_mse),
        "mean_r2": np.mean(r2_values),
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


def select_best_model(comparison):
    # Break numerical ties in favour of the smaller set of predictors.
    best_mse = comparison["mean_mse"].min()
    tied = comparison.loc[comparison["mean_mse"] <= best_mse + 1e-12]
    return tied.sort_values(["n_features", "mean_mse"]).iloc[0]
