"""
Shared loader for the cleaned WM-811K data: picks the feature columns, applies the common
fold split (fold 0 = final test, folds 1-4 = cross-validation) and builds model pipelines,
so every task uses exactly the same data and preprocessing.

author: Tomasz Pawlaczyk
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "WM-811k Wafermap"
FILES = {"binary": DATA_DIR / "LSWMD_labeled.pkl",
         "patterns": DATA_DIR / "LSWMD_patterns.pkl"}
TEST_FOLD = 0

PREFIXES = {"density": "dens_", "radon": "radon_", "geometry": "geom_", "extra": "extra_"}
META_COLUMNS = ["origIndex", "lotName", "fold", "failureType", "isPattern"]


@dataclass
class Split:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    cv: PredefinedSplit
    meta_train: pd.DataFrame
    meta_test: pd.DataFrame


def feature_columns(df, groups=("density", "radon", "geometry", "extra")):
    """Feature columns of the chosen groups, in file order. Without "extra" you get the 59-feature set."""
    prefixes = tuple(PREFIXES[g] for g in groups)
    return [col for col in df.columns if col.startswith(prefixes)]


def load_split(task="binary", groups=("density", "radon", "geometry", "extra")):
    """task="binary": all labeled wafers, y = 1 for a defect pattern, 0 for none.
    task="patterns": defect wafers only, y = defect type (8 classes)."""
    df = pd.read_pickle(FILES[task]).drop(columns="waferMap")
    features = feature_columns(df, groups)
    y = df["isPattern"].astype(int) if task == "binary" else df["failureType"]

    train = df["fold"] != TEST_FOLD
    test = ~train
    # each of folds 1-4 is used once as the validation part of cross-validation
    cv = PredefinedSplit(df.loc[train, "fold"].to_numpy())

    return Split(X_train=df.loc[train, features].reset_index(drop=True),
                 y_train=y[train].reset_index(drop=True),
                 X_test=df.loc[test, features].reset_index(drop=True),
                 y_test=y[test].reset_index(drop=True),
                 cv=cv,
                 meta_train=df.loc[train, META_COLUMNS].reset_index(drop=True),
                 meta_test=df.loc[test, META_COLUMNS].reset_index(drop=True))


def make_pipeline(model, scaler="standard", sampler=None):
    """Scaler (+ optional resampler) + model. Every step is fitted on training data only."""
    steps = []
    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler is not None:
        steps.append(("scaler", scaler))

    if sampler is None:
        return Pipeline(steps + [("model", model)])

    # resampling must live inside the pipeline, otherwise it would leak into validation folds
    from imblearn.pipeline import Pipeline as ImbPipeline
    return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
