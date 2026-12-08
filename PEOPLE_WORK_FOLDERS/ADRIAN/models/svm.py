import sys
from pathlib import Path

from sklearn.svm import SVC
from sklearn.model_selection import ParameterGrid
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, QuantileTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    raw = { "C": [1, 10, 100], 
            "gamma": ["scale"],
            "class_weight": [None, "balanced"]
        }
    
    for params in ParameterGrid(raw):
        yield make_pipeline(SVC(**params), scaler=None)

    for scaler in ("standard", QuantileTransformer(
            n_quantiles=256, output_distribution="normal", subsample=None, random_state=42)):

        grids = [
            {"C": [1, 10, 100], "gamma": [0.004, "scale", 0.06]},
            {"C": [1, 10], "gamma": ["scale"], "class_weight": ["balanced"]},
            {"C": [1], "kernel": ["linear"]},
        ]
        for params in ParameterGrid(grids):
            yield make_pipeline(SVC(**params), scaler=scaler)

    power_grid = {"C": [1, 10, 100], "gamma": [0.004, "scale"], "class_weight": [None]}
    for params in ParameterGrid(power_grid):
        yield make_pipeline(SVC(**params), scaler=PowerTransformer())

    for params in ParameterGrid({"C": [30, 100, 300], "gamma": [0.1, 0.65, 1.5]}):
        yield make_pipeline(SVC(**params), scaler=None)

    for params in ParameterGrid({"C": [10, 40, 100], "gamma": ["scale", 0.15]}):
        yield make_pipeline(SVC(**params), scaler=MinMaxScaler())

    for params in ParameterGrid({"C": [5, 15, 30], "gamma": [0.008, 0.016]}):
        yield make_pipeline(SVC(**params), scaler=PowerTransformer())

    widths = {"density": 13, "radon": 40, "geometry": 6, "extra": 2}
    for transform in (StandardScaler, PowerTransformer):
        for exponent in (0.25, 0.5):
            weights = {group: width ** -exponent for group, width in widths.items()}
            groups = [(group, transform(), make_column_selector(pattern=f"^{PREFIXES[group]}"))
                      for group in widths]
            scale_groups = ColumnTransformer(groups, transformer_weights=weights)
            for penalty in (3, 10, 30):
                yield make_pipeline(SVC(C=penalty), scaler=scale_groups)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()