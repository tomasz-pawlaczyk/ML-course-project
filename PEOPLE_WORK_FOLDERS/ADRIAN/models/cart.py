import sys
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    grids = [
        {"max_depth": [None], "min_samples_leaf": [1]},
        {"max_depth": [10, 12, 16, None], "min_samples_leaf": [3, 5, 10],
         "criterion": ["gini", "entropy"]},
        {"max_depth": [12, 16], "min_samples_leaf": [5], "criterion": ["entropy"],
         "class_weight": ["balanced"]},
    ]

    grids.append({"max_depth": [None], "min_samples_leaf": [3], "criterion": ["gini", "entropy"],
                  "ccp_alpha": [0.00005, 0.0002, 0.0005]})
    for params in ParameterGrid(grids):
        yield make_pipeline(DecisionTreeClassifier(random_state=42, **params), scaler=None)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()