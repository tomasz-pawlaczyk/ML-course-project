
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Dataset path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "WM-811k Wafermap"
    / "LSWMD_patterns.pkl"
)


def load_data():
    # Load the wafer defect dataset
    return pd.read_pickle(DATA_PATH)


def prepare_data():
    # Load the dataset
    df = load_data()

    # Select the extracted features
    feature_prefixes = (
        "dens_", "radon_", "geom_", "extra_"
    )

    feature_columns = [
        col for col in df.columns
        if col.startswith(feature_prefixes)
    ]

    # Split training and test data
    train_df = df[df["fold"].isin([1, 2, 3, 4])]
    test_df = df[df["fold"] == 0]

    # Select features and real defect labels
    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]

    y_train = train_df["failureType"]
    y_test = test_df["failureType"]

    # Standardize features using training data only
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "df": df,
        "feature_columns": feature_columns,
        "train_df": train_df,
        "test_df": test_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "scaler": scaler
    }
