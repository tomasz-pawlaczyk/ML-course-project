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
from wafer_load_and_scale import PREFIXES, make_pipeline


def configurations():
    for penalty in (1, 10, 100):
        yield make_pipeline(SVC(C=penalty), scaler=None)
    yield make_pipeline(SVC(C=100, class_weight="balanced"), scaler=None)
    yield make_pipeline(SVC(C=1, kernel="linear"), scaler="standard")
    yield make_pipeline(SVC(C=1), scaler="standard")
    yield make_pipeline(SVC(C=10), scaler="standard")
    yield make_pipeline(SVC(C=10, gamma=0.004), scaler="standard")

    widths = {"density": 13, "radon": 40, "geometry": 6, "extra": 2}
    weights = {group: width ** -0.5 for group, width in widths.items()}
    for transform in (StandardScaler, PowerTransformer):
        groups = [(group, transform(), make_column_selector(pattern=f"^{PREFIXES[group]}"))
                  for group in widths]
        scaler = ColumnTransformer(groups, transformer_weights=weights)
        yield make_pipeline(SVC(C=10), scaler=scaler)

def main():
    run_family(configurations())


if __name__ == "__main__":
    main()